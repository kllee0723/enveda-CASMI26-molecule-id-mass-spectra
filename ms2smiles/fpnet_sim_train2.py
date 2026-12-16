"""(v2 11-11: --mass_ppm, the precursor-error rule of the data-generation contract, on by default)
fpnet_sim_train.py (11-11): the public train_fpnet.py (casmi26-fold-safe-fpnet) with two changes for the simulated-spectra A/B (user 11-10):
  --no_sim   training uses real spectra only (lib != 11); without it real + simulated (work/ from fpnet_sim_prep.py). Pool and negatives are the same in both arms.
  eval       the hold structures (eval v4 groups A / B / C, never trained on), real spectra only, by group and vset; ranks in the full pool window and in the window
             without the simulated-only structures (pool src 4).
Original docstring: Fold-safe training of the public FPNet architecture (spectrum -> fingerprint logits, mass-window ranking loss).

The public packages ship the model (casmi/fpnet.py) and the data access (casmi/traindata.py) but no training loop;
this script supplies one so that the encoder can be refitted with chosen identities held out.

usage: python train_fpnet.py --code <casmi code dir> --run <run dir with work/> [--hours 4] [--bs 256] ...
"""
import argparse, json, math, os, sys, time
import multiprocessing as mp
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True); ap.add_argument('--run', required=True)
ap.add_argument('--hours', type=float, default=4.0); ap.add_argument('--max_steps', type=int, default=1000000000)
ap.add_argument('--resume', default='')   # (11-22) model weights + step from a *_last.pt (optimizer state is not saved -> LR re-warmed over --warmup steps)
ap.add_argument('--epochs', type=float, default=0.0)   # (11-22 user "5小时能改成按epoch吗？") > 0: length = epochs x training spectra / bs steps (LR schedule on steps), --hours ignored
ap.add_argument('--bs', type=int, default=256); ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--wd', type=float, default=0.01); ap.add_argument('--warmup', type=int, default=2000)
ap.add_argument('--merge_p', type=float, default=0.3); ap.add_argument('--w_bce', type=float, default=1.0)
ap.add_argument('--w_el', type=float, default=0.1); ap.add_argument('--workers', type=int, default=16)
ap.add_argument('--eval_every', type=int, default=5000); ap.add_argument('--eval_groups', type=int, default=3000)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--layers', type=int, default=8); ap.add_argument('--d', type=int, default=512)
ap.add_argument('--holdout', default='hold'); ap.add_argument('--tag', default='fpnet')
ap.add_argument('--bias_init', type=int, default=0); ap.add_argument('--no_sim', action='store_true')
ap.add_argument('--bce_share', type=float, default=0.0, help='(11-14) floor of the BCE share of rank + BCE: per step w = max(w_bce, share/(1-share) * rank/bce), detached (0 = fixed w_bce)')
ap.add_argument('--mass_ppm', type=float, default=50.0, help='data contract 11-11: real training spectra whose precursor m/z is further than this from the theoretical m/z of structure + adduct are dropped (0 = off)')
args = ap.parse_args()
sys.path.insert(0, args.code)
os.chdir(args.run)
import torch
import torch.nn.functional as F
from casmi import fpnet, traindata
from casmi.spectra import merge_spectra

G = {}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def worker(wid, q):
    torch.set_num_threads(1)
    D = G['D']
    D.rng = np.random.default_rng(args.seed * 1000 + wid + 1)
    while True:
        ids = D.sample_ids(args.bs)
        items = [D.item(int(i), args.merge_p, True) for i in ids]
        pos = D.sid2pid[D.sid[ids]]
        q.put((tuple(t.numpy() for t in fpnet.collate(items, 'cpu')), pos, D.negatives(pos)))


def eval_groups(D, fold_names, n, rng):
    """(sid, mode) groups of the given folds that have a pool entry; at most n of them."""
    ok = fold_names & (D.sid2pid[D.sid] >= 0) & (D.lib != 11)
    groups = {}
    for i in np.where(ok)[0]:
        groups.setdefault((int(D.sid[i]), int(D.mode[i])), []).append(int(i))
    keys = sorted(groups)
    if len(keys) > n:
        keys = [keys[i] for i in sorted(rng.choice(len(keys), n, replace=False))]
    return [groups[k][:8] for k in keys]


@torch.no_grad()
def window_eval(model, D, PFP, entries, dtype, bs=128):
    """Rank of the true structure in its +-10 ppm pool window by f.z, all spectra of a (structure, mode) group merged."""
    model.eval(); ranks, sizes, ranks2 = [], [], []
    for s in range(0, len(entries), bs):
        chunk = entries[s:s + bs]; items = []
        for idxs in chunk:
            i = idxs[0]
            if len(idxs) == 1:
                mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]; ce = D.ce[i]; nm = max(1, D.ce_n[i])
            else:
                mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
                nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
            pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
            items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]), ce=0.0 if np.isnan(ce) else float(ce),
                              ce_known=0.0 if np.isnan(ce) else 1.0, n_merged=min(nm, 8), mode=float(D.mode[i])))
        inp = fpnet.collate(items, 'cuda')
        with torch.autocast('cuda', dtype=dtype):
            z = model(*inp)[0].float()
        for r, idxs in enumerate(chunk):
            pid = D.sid2pid[D.sid[idxs[0]]]; m = D.pmass[pid]; tol = m * 10e-6
            lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
            sc = fpnet.unpack_gpu(PFP[lo:hi], D.nbits) @ z[r]; better = sc > sc[pid - lo]
            ranks.append(int(better.sum().item()) + 1); sizes.append(int(hi - lo)); ranks2.append(int((better & G['real'][lo:hi]).sum().item()) + 1)
    model.train()
    ranks = np.array(ranks); ranks2 = np.array(ranks2)
    return dict(n=len(ranks), mrr25=float(np.where(ranks <= 25, 1.0 / ranks, 0).mean()), top1=float((ranks == 1).mean()),
                top5=float((ranks <= 5).mean()), top25=float((ranks <= 25).mean()), median_window=float(np.median(sizes)),
                mrr25_nosim=float(np.where(ranks2 <= 25, 1.0 / ranks2, 0).mean()), top1_nosim=float((ranks2 == 1).mean()))


def main():
    hold = tuple(args.holdout.split(','))
    D = traindata.Data('cpu', seed=args.seed, holdout_folds=hold)
    G['D'] = D
    rng = np.random.default_rng(12345)
    import pandas as pd
    sp = pd.read_parquet('work/split.parquet'); grp = np.array([''] * len(D.fold), dtype=object); vs = np.array([''] * len(D.fold), dtype=object)
    grp[sp.sid.values] = sp.group.fillna('').values; vs[sp.sid.values] = sp.vset.fillna('').values; gS, vS = grp[D.sid], vs[D.sid]
    sets = {name: eval_groups(D, m, args.eval_groups, rng) for name, m in
            [(g, gS == g) for g in 'ABC'] + [(f'{g}_{v}', (gS == g) & (vS == v)) for g in 'AB' for v in sorted(set(vs) - {''})] + [('train', (D.fold[D.sid] == 'train') & (D.lib != 11))]}
    sets = {k: v for k, v in sets.items() if len(v) >= 20}
    # training rows and the (structure, mode) groups used for merging / structure-uniform sampling: real only with --no_sim
    use = np.ones(len(D.sid), bool) if not args.no_sim else D.lib != 11; rows = np.where(use)[0]; key = D.sid * 2 + (D.mode > 0)
    if args.mass_ppm > 0:      # data-generation contract (user 11-11): precursor error > 50 ppm = wrong adduct / structure label; real spectra only, unknown adducts and structures without a pool entry are kept
        from casmi import chem
        pid = D.sid2pid[D.sid]; okp = (pid >= 0) & (D.lib != 11); theo = np.full(len(D.sid), np.nan); ad = np.asarray(D.adduct)
        for ix, name in enumerate(chem.ADDUCT_LIST):
            if name in chem.ADDUCTS:
                m = okp & (ad == ix); n_, z_, d_, _ = chem.ADDUCTS[name]; theo[m] = (n_ * D.pmass[pid[m]] + d_) / z_
        ppm = np.abs(np.asarray(D.prec, float) - theo) / theo * 1e6; bad = np.nan_to_num(ppm, nan=0.0) > args.mass_ppm; intr = np.zeros(len(D.sid), bool); intr[D.tr] = True
        log('mass contract: real training spectra', int((intr & (D.lib != 11)).sum()), '| checked', int((intr & ~np.isnan(ppm)).sum()), '| dropped (>', args.mass_ppm, 'ppm)', int((intr & bad).sum()), '| 20-50 ppm kept', int((intr & (np.nan_to_num(ppm, nan=0.0) > 20) & ~bad).sum()))
        use &= ~bad; rows = np.where(use)[0]
    order = rows[np.argsort(key[rows], kind='mergesort')]; ks = key[order]; bounds = np.flatnonzero(np.diff(ks)) + 1
    D.grp_order = order; D.gs = np.concatenate([[0], bounds]); D.ge = np.concatenate([bounds, [len(ks)]]); D.gk = ks[D.gs]; D.key2g = dict(zip(D.gk.tolist(), range(len(D.gk))))
    D.tr = D.tr[use[D.tr]]; D.tr_groups = np.array([D.key2g[k] for k in np.unique(key[D.tr])])
    G['real'] = torch.as_tensor(pd.read_parquet('work/pool_meta.parquet', columns=['src']).src.values != 4, device='cuda')
    log('no_sim' if args.no_sim else 'with sims', '| train spectra', len(D.tr), 'simulated', int((D.lib[D.tr] == 11).sum()), 'groups', len(D.tr_groups))
    log({k: len(v) for k, v in sets.items()}, 'train spectra', len(D.tr))
    if args.epochs > 0:
        args.max_steps = int(math.ceil(args.epochs * len(D.tr) / args.bs)); args.hours = 1e9
        log(f'length by epochs: {args.epochs} x {len(D.tr):,} spectra / bs {args.bs} = {args.max_steps:,} steps')
    q = mp.get_context('fork').Queue(maxsize=64)
    procs = [mp.get_context('fork').Process(target=worker, args=(w, q), daemon=True) for w in range(args.workers)]
    for p in procs:
        p.start()
    dev = 'cuda'
    torch.manual_seed(args.seed)
    PFP = D.PFP.to(dev); ELEM = D.elem.to(dev)
    model = fpnet.FPNet(D.nbits, d=args.d, layers=args.layers).to(dev)
    step0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False); model.load_state_dict(ck['model']); step0 = int(ck['step']); log(f'resumed weights from {args.resume} at step {step0:,} (optimizer fresh, LR re-warmed)')
    # Optional: start the output bias at the log-odds of each fingerprint bit. With the raw f.z ranking loss this makes
    # the initial scores differ by hundreds between candidates, so it is off by default.
    freq = torch.zeros(D.nbits, device=dev)
    if args.bias_init:
        with torch.no_grad():
            pids = np.unique(D.sid2pid[D.sid[D.tr]]); pids = rng.choice(pids, min(40000, len(pids)), replace=False)
            for s in range(0, len(pids), 8000):
                freq += fpnet.unpack_gpu(PFP[torch.as_tensor(pids[s:s + 8000], device=dev)], D.nbits).sum(0)
            freq = (freq / len(pids)).clamp(1e-4, 1 - 1e-4)
            model.head[-1].bias.copy_(torch.log(freq / (1 - freq)))
    log('parameters', sum(p.numel() for p in model.parameters()), 'mean bit frequency', float(freq.mean()))
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]; no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)], lr=args.lr, betas=(0.9, 0.98))
    dtype = fpnet.autocast_dtype(dev)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    budget = args.hours * 3600.0; t0 = time.time(); step = step0; hist = []
    ema = {k: 0.0 for k in ('loss', 'rank', 'bce', 'el', 'acc', 'wb')}
    target = torch.zeros(args.bs, dtype=torch.long, device=dev)
    while True:
        prog = max(step / args.max_steps, (time.time() - t0) / budget)
        if prog >= 1.0:
            break
        lr = args.lr * min(1.0, (step - step0 + 1) / args.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g['lr'] = lr
        arrs, pos, negs = q.get()
        inp = tuple(torch.as_tensor(a, device=dev) for a in arrs)
        pos_t = torch.as_tensor(pos, device=dev)
        cand = torch.as_tensor(np.concatenate([pos[:, None], negs], 1), device=dev)
        with torch.autocast('cuda', dtype=dtype):
            z, el = model(*inp)
        z = z.float(); el = el.float()
        fp = fpnet.unpack_gpu(PFP[cand], D.nbits)
        sc = torch.einsum('bkn,bn->bk', fp, z)
        l_rank = F.cross_entropy(sc, target)
        l_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        l_el = F.smooth_l1_loss(el, ELEM[pos_t])
        w_b = args.w_bce
        if args.bce_share > 0:   # (11-14 user "指纹头正确性为主要目标，>50%"): the per-bit fingerprint loss is at least this share of rank + BCE
            w_b = max(w_b, args.bce_share / (1 - args.bce_share) * float(l_rank.detach()) / max(float(l_bce.detach()), 1e-6))
        loss = l_rank + w_b * l_bce + args.w_el * l_el
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        vals = dict(loss=loss.item(), rank=l_rank.item(), bce=l_bce.item(), el=l_el.item(), acc=(sc.argmax(1) == 0).float().mean().item(), wb=float(w_b))
        for k, v in vals.items():
            ema[k] = v if step == 1 else 0.98 * ema[k] + 0.02 * v
        if not math.isfinite(vals['loss']):
            log('non-finite loss at step', step); break
        if step % 200 == 0:
            log(f"step {step} lr {lr:.2e} " + ' '.join(f'{k} {v:.4f}' for k, v in ema.items()) + f" {step / (time.time() - t0):.2f} it/s queue {q.qsize()}")
        if step % args.eval_every == 0:
            ev = {name: window_eval(model, D, PFP, ent, dtype) for name, ent in sets.items()}
            hist.append(dict(step=step, hours=(time.time() - t0) / 3600, **{f'{n}_{k}': v for n, e in ev.items() for k, v in e.items()}))
            log('EVAL', json.dumps(hist[-1]))
            fpnet.save_ckpt(f'{args.tag}_last.pt', model, step, extra=dict(args=vars(args)))
            json.dump(hist, open(f'{args.tag}_history.json', 'w'), indent=1)
    ev = {name: window_eval(model, D, PFP, ent, dtype) for name, ent in sets.items()}
    hist.append(dict(step=step, hours=(time.time() - t0) / 3600, final=True, **{f'{n}_{k}': v for n, e in ev.items() for k, v in e.items()}))
    log('EVAL', json.dumps(hist[-1]))
    fpnet.save_ckpt(f'{args.tag}_final.pt', model, step, extra=dict(args=vars(args)))
    json.dump(hist, open(f'{args.tag}_history.json', 'w'), indent=1)
    log('ALL_DONE')
    for p in procs:
        p.terminate()


if __name__ == '__main__':
    main()
