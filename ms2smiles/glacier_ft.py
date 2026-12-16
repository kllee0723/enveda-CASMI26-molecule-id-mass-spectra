"""Fine-tune GLACIER (MassSpecGym weights, inference package code so the checkpoint loads strictly) on MAGMA-labelled enveda-180 spectra, plain AdamW loop, no Lightning trainer.
Cosine of predicted vs real sqrt spectra on eval v4 group A before and after, 0.01 Da match, peaks at the precursor left out. Fine-tuned model uses the instrument slot --instr (default Unknown); the baseline is shown for QTOF, Orbitrap and that slot.
  python ms2smiles/glacier_ft.py <data dir> --steps 1200 --lr 1e-5 [--bs 16]
"""
import argparse, importlib.util, json, math, os, random, sys, time, types
from pathlib import Path
import numpy as np
PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--steps', type=int, default=1200); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--instr', default='Unknown'); ap.add_argument('--eval_every', type=int, default=400); ap.add_argument('--test_limit', type=int, default=0); ap.add_argument('--extra_rep', type=int, default=0, help='also train on train_npex.jsonl, repeated this many times'); ap.add_argument('--out', default='glacier_ft.pt'); ap.add_argument('--seen_n', type=int, default=0, help='also report the cosine on this many training spectra')
ap.add_argument('--depth4', action='store_true', help='glacier_ext.depth4: fragments with up to 4 breakpoints (frag_card head 5 classes, LR x new_lr_mult); labels may then hold 4-breakpoint fragments'); ap.add_argument('--new_lr_mult', type=float, default=30.0, help='LR multiplier of the added layers and gates'); ap.add_argument('--plain_layers', action='store_true', help='added layers without a gate'); ap.add_argument('--gate_init', type=float, default=0.0, help='initial gate of the added layers (0 = identity, no gradient to the layers)'); ap.add_argument('--add_layers', type=int, default=0, help='gated extra intensity-encoder layers (glacier_ext.py)'); ap.add_argument('--init', default=None, help='start from this state dict instead of the public weights')
ap.add_argument('--ce_nan', action='store_true', help='training rows may have ce = NaN (no collision energy): freeze collision_embedder_denominators, whose gradient is NaN for such rows (sin(NaN) behind torch.where); the NaN embedding collision_embed_merged stays trainable')
ap.add_argument('--loss', default='cosine', choices=['cosine', 'entropy'], help='intensity loss (GLACIER inten_loss_fn)'); ap.add_argument('--tpow', type=float, default=1.0, help='train on raw ** tpow (raw = sqrt(I)): 0.5 = I^0.25; eval maps the output back with ** (1 / tpow)'); ap.add_argument('--adducts', default='', help='train only on these adducts (comma list)'); a = ap.parse_args(); d = Path(a.dir)
spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
log = print
pg = types.ModuleType('pygmtools')


def hungarian(s, backend='pytorch', n1=None, n2=None, **k):
    import torch
    from scipy.optimize import linear_sum_assignment as L
    # one device->host copy and one scatter per call (per-sample n2[b] reads and out[b, i, j] writes synced ~2B times a call)
    x = s.detach().float().cpu().numpy(); nn2 = None if n2 is None else (n2.cpu().numpy() if hasattr(n2, 'cpu') else np.asarray(n2))
    B, I, J = [], [], []
    for b in range(x.shape[0]):
        c = x[b] if nn2 is None else x[b][:, :int(nn2[b])]
        i, j = L(c, maximize=True); B.append(np.full(len(i), b)); I.append(i); J.append(j)
    out = torch.zeros_like(s)
    if B:
        ix = torch.from_numpy(np.stack([np.concatenate(B), np.concatenate(I), np.concatenate(J)])).to(s.device)
        out[ix[0], ix[1], ix[2]] = 1
    return out


pg.hungarian = hungarian; sys.modules['pygmtools'] = pg
gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), log)
import torch
from torch.utils.data import DataLoader, Dataset
import ms_pred.common as common
from ms_pred.glacier import dataset as gl_ds
print('instruments', common.instrument2onehot_pos, flush=True)
dev = 'cuda'; m = gl.load_model(PKG, dev, log)
import glacier_ext
if a.init:
    print('init', a.init, glacier_ext.load(m, a.init), flush=True)
if a.depth4:
    glacier_ext.depth4(m); m.to(dev); print('depth 4: frag_card head', tuple(m.frag_card_mapper.weight.shape), flush=True)
if a.add_layers:
    glacier_ext.add(m, a.add_layers, a.gate_init, a.plain_layers); m.to(dev); print('added', a.add_layers, 'plain' if a.plain_layers else f'gated (alpha {a.gate_init})', 'intensity-encoder layers', flush=True)
TP = gl_ds.TreeProcessor(pe_embed_k=m.pe_embed_k, root_encode='graphormer', embed_elem_group=m.embed_elem_group, multi_hop_max_dist=m.multi_hop_max_dist)
class Rows:
    """train.jsonl rows by byte offset (1.4M parsed rows would not fit beside the DataLoader workers) + rows kept in memory"""
    def __init__(self, fn, adducts=''):
        self.fn, self.fh, self.pid, off, pos = str(fn), None, None, [], 0
        keys = [f'"adduct": "{x}"'.encode() for x in adducts.split(',')] if adducts else None
        with open(fn, 'rb') as f:
            for l in f:
                if keys is None or any(k in l for k in keys):
                    off.append(pos)
                pos += len(l)
        self.off, self.mem = np.array(off, np.int64), []

    def __len__(self):
        return len(self.off) + len(self.mem)

    def __getitem__(self, i):
        if i >= len(self.off):
            return self.mem[i - len(self.off)]
        if self.pid != os.getpid():
            self.fh, self.pid = open(self.fn, 'rb'), os.getpid()
        self.fh.seek(int(self.off[i])); return json.loads(self.fh.readline())

    def __iadd__(self, rows):
        self.mem += list(rows); return self


R = Rows(d / 'train.jsonl', a.adducts); print('train spectra', len(R), ('of ' + a.adducts) if a.adducts else '', flush=True)
if a.extra_rep:
    X = [json.loads(l) for l in open(d / 'train_npex.jsonl')]; R += X * a.extra_rep; print('extra npex spectra', len(X), 'x', a.extra_rep, 'of', len(R), flush=True)
T = [json.loads(l) for l in open(d / 'test.jsonl')]
if a.test_limit:
    random.Random(1).shuffle(T); T = T[:a.test_limit]


class DS(Dataset):
    def __len__(self):
        return len(R)

    def __getitem__(self, i):
        r = R[i]; tree = dict(root_canonical_smiles=r['smiles'], adduct=r['adduct'], collision_energy=r['ce'], frags={str(k): {'frag': int(f)} for k, f in enumerate(r['frags'])}, raw_spec=r['raw'] if a.tpow == 1.0 else [[x, y ** a.tpow] for x, y in r['raw']])
        o = dict(name=r['name'], adduct=common.ion2onehot_pos[r['adduct']], precursor=r['prec'], instrument=common.instrument2onehot_pos[r.get('instr', a.instr)])
        try:
            o.update(TP.featurize_tree(tree)); return o
        except Exception:
            return None


def coll(b):
    b = [x for x in b if x is not None]
    return gl_ds.IntenDataset.collate_fn(b) if b else None


def cos(q, pmz, pit, prec):
    q = np.array(q); q = q[q[:, 0] < prec - 0.5]; k = pmz < prec - 0.5; pmz, pit = pmz[k], pit[k]
    if len(q) == 0 or len(pmz) == 0:
        return 0.0
    used = np.zeros(len(pmz), bool); dot = 0.0
    for mzq, iq in q[np.argsort(-q[:, 1])]:
        i = np.searchsorted(pmz, mzq); best = -1
        for j in (i - 2, i - 1, i, i + 1):
            if 0 <= j < len(pmz) and not used[j] and abs(pmz[j] - mzq) <= 0.01 and (best < 0 or pit[j] > pit[best]):
                best = j
        if best >= 0:
            used[best] = True; dot += iq * pit[best]
    return float(dot / (np.linalg.norm(q[:, 1]) * np.linalg.norm(pit) + 1e-9))


FZ = gl.Featurizer(m); TRAINED = False


def extra(q, u, v, prec):
    """predicted peaks >= 0.1% (sqrt >= 0.032, top 100 of post), share of real peaks (below the precursor) within 0.01 Da of one"""
    k = v >= 0.032; uu = np.sort(u[k]); q = np.array(q); q = q[q[:, 0] < prec - 0.5]
    if len(q) == 0 or len(uu) == 0:
        return int(k.sum()), 0.0
    j = np.clip(np.searchsorted(uu, q[:, 0]), 1, max(1, len(uu) - 1)); d = np.abs(uu[np.minimum(j, len(uu) - 1)] - q[:, 0])
    if len(uu) > 1:
        d = np.minimum(d, np.abs(uu[j - 1] - q[:, 0]))
    return int(k.sum()), float((d <= 0.01).mean())


def evaluate(instr):
    global EX
    m.eval(); out = np.zeros(len(T)); n_empty = 0; EX = np.zeros((len(T), 2))
    with torch.no_grad():
        for s in range(0, len(T), 32):
            items, idx = [], []
            for i, t in enumerate(T[s:s + 32]):
                try:
                    items.append(FZ.item(gl.canon(t['smiles']), t['adduct'], t['ce'], instr)); idx.append(s + i)
                except Exception:
                    pass
            if not items:
                continue
            raw = m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), dev))['spec']
            for i, sp in zip(idx, raw):
                u, v = gl.post(sp.float().cpu().numpy())
                if a.tpow != 1.0 and TRAINED:
                    v = v ** (1.0 / a.tpow)
                out[i] = cos(T[i]['raw'], u, v, T[i]['prec']); EX[i] = extra(T[i]['raw'], u, v, T[i]['prec'])
    vs = np.array([t['vset'] for t in T]); cl = np.array([t['cls'] for t in T])
    ad = np.array([t['adduct'] for t in T]); by = '' if len(set(ad)) == 1 else ' | ' + ' '.join(f'{k} {out[ad == k].mean():.3f}({(ad == k).sum()})' for k in sorted(set(ad), key=lambda x: -(ad == x).sum())) + (f' | npex by adduct ' + ' '.join(f'{k} {out[(ad == k) & (vs == "npex")].mean():.3f}' for k in sorted(set(ad[vs == 'npex']), key=lambda x: -(ad == x).sum())))
    ce = np.array([round(float(t['ce'])) if t.get('ce') == t.get('ce') and t.get('ce') is not None else -1 for t in T])   # 11-10 (user): cosine per collision energy (eV, n >= 20) for tims and npex
    by += ''.join(f' | {g} by CE ' + ' '.join(f'{e}:{out[(vs == g) & (ce == e)].mean():.3f}({((vs == g) & (ce == e)).sum()})' for e in sorted(set(ce[vs == g])) if ((vs == g) & (ce == e)).sum() >= 20) for g in ('tims', 'npex') if (vs == g).any())
    return out, ' '.join(f'{k} {out[vs == k].mean():.4f}' for k in ('tims', 'np', 'npex') if (vs == k).any()) + f' | peaks>=0.1% {np.median(EX[:, 0]):.0f} (mean {EX[:, 0].mean():.1f}) real covered {EX[:, 1].mean():.3f} | [M+H]+ cos {out[ad == "[M+H]+"].mean():.4f} peaks {np.median(EX[ad == "[M+H]+", 0]):.0f} covered {EX[ad == "[M+H]+", 1].mean():.3f}' + f' | class 1 {out[cl == 1].mean():.4f} class 2 {out[cl == 2].mean():.4f} | all {out.mean():.4f} (n={len(T)})' + by


SEEN = [R[i] for i in random.Random(3).sample(range(len(R)), min(a.seen_n, len(R)))]


def seen_line():
    global T
    keep, T = T, [dict(t, vset='tims', cls=2) for t in SEEN]
    o, _ = evaluate(a.instr); T = keep
    return f'training spectra {o.mean():.4f} (median {np.median(o):.3f}, n={len(o)})'


base = {}
for ins in ('QTOF', 'Orbitrap', a.instr):
    base[ins], line = evaluate(ins); print(f'before, {ins}: {line}', flush=True)
for p in m.parameters():
    p.requires_grad_(True)
if a.ce_nan: m.collision_embedder_denominators.requires_grad_(False)
m._predict_prepared = False; m.step = 74352; m.train(); TRAINED = True
if a.loss == 'entropy':
    m.inten_loss_fn = m.entropy_loss_sparse; print('loss: entropy', flush=True)
new = [p for n, p in m.named_parameters() if p.requires_grad and ('inten_encoder.extra.' in n or n.endswith('inten_encoder.alpha') or (a.depth4 and n.startswith('frag_card_mapper.')))]; ids = {id(p) for p in new}
old_ = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
opt = torch.optim.AdamW([{'params': old_, 'lr': a.lr}] + ([{'params': new, 'lr': a.lr * a.new_lr_mult}] if new else []), lr=a.lr, weight_decay=0.0)
print('optimizer:', len(old_), 'tensors at', a.lr, '|', len(new), 'new tensors at', a.lr * a.new_lr_mult if new else '-', flush=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, math.cos(math.pi / 2 * min(1.0, s / a.steps))))
dl = DataLoader(DS(), batch_size=a.bs, shuffle=True, num_workers=4, collate_fn=coll, persistent_workers=True, multiprocessing_context='fork', drop_last=True)
st, t0, skip, rl = 0, time.time(), 0, []
while st < a.steps:
    for b in dl:
        if b is None:
            continue
        try:
            loss = m._common_step(gl._batch_to_device(b, dev), 'train')['loss']
            opt.zero_grad(set_to_none=True); loss.backward()
            gs = [p.grad for p in m.parameters() if p.grad is not None]; bad = not bool(torch.isfinite(torch.nn.utils.get_total_norm(gs)))   # one sync (per-tensor checks synced ~300 times a step)
            if bad:
                skip += 1; continue
            if st == 0:
                print('params with grad', sum(p.grad is not None for p in m.parameters()), 'of', sum(1 for _ in m.parameters()), 'grad norm', float(torch.nn.utils.get_total_norm([p.grad for p in m.parameters() if p.grad is not None])), flush=True)
            torch.nn.utils.clip_grad_value_(m.parameters(), 5); opt.step(); sched.step(); st += 1; rl.append(float(loss))
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); skip += 1; continue
        if st % 50 == 0:
            print(f'step {st}/{a.steps} loss {np.mean(rl[-50:]):.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s skipped {skip} mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
        if st % a.eval_every == 0 or st == a.steps:
            o, line = evaluate(a.instr); print(f'step {st}, {a.instr}: {line}' + (' | ' + seen_line() if a.seen_n else ''), flush=True); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, d / (a.out + '.tmp')); os.replace(d / (a.out + '.tmp'), d / (a.out + '.latest')); m.train(); m._predict_prepared = False
            for p in m.parameters():
                p.requires_grad_(True)
            if a.ce_nan: m.collision_embedder_denominators.requires_grad_(False)
        if st >= a.steps:
            break
m.eval(); o, line = evaluate(a.instr); d0 = o - base[a.instr]; dq = o - base['QTOF']; rng = np.random.default_rng(1)
for n_, x in (('vs same slot before', d0), ('vs QTOF before', dq)):
    q = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]; print(f'{n_}: {x.mean():+.4f} CI [{np.percentile(q, 2.5):+.4f}, {np.percentile(q, 97.5):+.4f}] better {(x > 0).sum()} worse {(x < 0).sum()}')
torch.save({k: v.cpu() for k, v in m.state_dict().items()}, d / a.out); print('saved', flush=True)
