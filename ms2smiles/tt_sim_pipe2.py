"""Pipelined GLACIER simulation, three stages: --cpu DataLoader processes canonicalise, featurise and collate the batches of a
chunk -> one GPU process runs only the forward plus a batched top-K of the spectrum rows (one host transfer per batch; the
per-molecule .item()/.cpu() loop of predict_inten_frag_batch and the fragment tensors are skipped) -> --post processes merge
identical m/z, keep the top 100 (gl_runner.post) and build the JSON lines; the main process writes them in order. Output (shard_<k>.jsonl lines, shard_<k>.pos positions over
plan[k::n_workers]) is identical to tt_sim.py, so existing caches resume with the same --n_workers; several shards are done
one after the other in one process (model loaded once). Only the lines of the requested shards are read from the plan.
GPU batch failures fall back to gl_runner.Predictor._safe (split and retry, featurised in the main process).
  arc26 python: python ms2smiles/tt_sim_pipe.py --src plan.jsonl --weights ft.pt --out_dir D --n_workers 6 --shards 0,1,2,3,4,5 --cpu 14 [--adducts A] [--amp bf16]
"""
import argparse, importlib.util, json, os, sys, time, types
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import tt_sim as T   # PKG, SITE, NAME, peaks (module top: no heavy imports)

R = None


def runner():
    global R
    if R is None:
        spec = importlib.util.spec_from_file_location('gl_runner', f'{T.PKG}/gl_runner.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
        log = R.Log(quiet=True); pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
        R.setup_env(types.SimpleNamespace(pkg=T.PKG, site=T.SITE, any_rdkit=False, wheels=None), log)
    return R


class Chunks:
    """item c = chunk c of the shard: structure records + model-ready CPU batches (keys, collated tensors)"""
    def __init__(self, src, offs, start, chunk, adducts, bs, attrs):
        """offs: byte offsets of the shard's plan lines (a numpy array: forked workers share it without copying, unlike
        a list of dicts whose reference counts dirty every page they touch)"""
        self.src, self.offs, self.start, self.chunk, self.adducts, self.bs, self.attrs = src, offs, start, chunk, adducts, bs, attrs
        self.fz = None; self.fh = None

    def __len__(self):
        return max(0, (len(self.offs) - self.start + self.chunk - 1) // self.chunk)

    def lines(self, i, n):
        if self.fh is None:
            self.fh = open(self.src, 'rb')
        out = []
        for o in self.offs[i:i + n]:
            self.fh.seek(int(o)); out.append(json.loads(self.fh.readline()))
        return out

    def __getitem__(self, c):
        import torch
        torch.set_num_threads(1)
        Rm = runner()
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog('rdApp.*')
        if self.fz is None:
            self.fz = Rm.Featurizer(types.SimpleNamespace(**self.attrs), cache=16)   # features of big molecules hold N x N tensors: the default 512 entries grew workers to 3-10 GB
        i = self.start + c * self.chunk; part = self.lines(i, self.chunk); recs, keys = [], []
        for j, p in enumerate(part):
            m = Chem.MolFromSmiles(p['smiles']); cs = Rm.canon(p['smiles']) if m is not None else None
            if cs is None:
                recs.append(None); continue
            recs.append((Chem.MolToSmiles(m), Descriptors.ExactMolWt(m)))
            for lab, ce in p['spectra']:
                if not self.adducts or lab in self.adducts:
                    keys.append((cs, T.NAME.get(lab, lab), 'Unknown', float(ce), j, lab))
        keys.sort(key=lambda k: (len(k[0]), k[0])); batches = []; n = 0
        collate = None
        while n < len(keys):
            L = max(sum(ch.isalpha() for ch in k[0]) for k in keys[n:n + self.bs]); b = Rm.batch_size_for(L, self.bs, self.bs * Rm.ATOM_BUDGET_PER_BS)
            sub = keys[n:n + b]; n += len(sub)
            try:
                if collate is None:
                    from ms_pred.glacier import dataset as gl_ds
                    collate = gl_ds.IntenDataset.collate_fn
                batches.append((sub, collate([self.fz.item(k[0], k[1], k[3], k[2]) for k in sub])))
            except Exception:
                batches.append((sub, None))   # featurisation failure somewhere in the batch: the main process splits it
        return i, len(part), recs, batches


def gpu_topk(model, batch, k, amp):
    """forward + top-k rows by intensity per molecule on the GPU -> CPU numpy masses [B,k], intens [B,k], counts [B]"""
    import torch
    with torch.inference_mode(), torch.autocast('cuda', dtype=amp, enabled=amp is not None):
        pred = model.forward(batch['graphormer_input'], batch['num_atoms'], batch['adducts'], batch['collision_engs'], root_form_vecs=batch['root_form_vecs'],
                             masses=batch['masses'], adduct_mass_shifts=batch['adduct_mass_shifts'], atom_form_vecs=batch['atom_form_vecs'], adj_matrices=batch['adj_matrices'],
                             atom_hs=batch['atom_hs'], total_hs=batch['total_hs'], instruments=batch['instruments'] if model.embed_instrument else None)
    output = pred['inten_pred_end_to_end']['output'].float()
    num_rows = pred['frags_pred']['fragment_count'] * (batch['adduct_mass_shifts'].shape[1] * model.output_size)
    B, Rr, _ = output.shape; kk = min(k, Rr)
    valid = torch.arange(Rr, device=output.device).unsqueeze(0) < num_rows.unsqueeze(1)
    ti, idx = torch.topk(output[:, :, 1].masked_fill(~valid, float('-inf')), k=kk, dim=1)
    tm = torch.gather(output[:, :, 0], 1, idx); ti = torch.where(torch.isfinite(ti), ti, torch.zeros_like(ti))
    return tm.cpu().numpy(), ti.cpu().numpy(), torch.clamp(num_rows, max=kk).cpu().numpy()


def post_chunk(job):
    """CPU stage 3: (i, n_part, recs, items) -> (i, n_part, JSON lines, spectra, failed); items: ('raw', sub, masses, intens, counts) | ('done', sub, outs)"""
    import synth_frag as F
    Rm = runner(); i, n_part, recs, items = job; spec = [[] for _ in recs]; ns = nf = 0
    for it in items:
        sub = it[1]
        outs = [Rm.post(np.stack([it[2][b, :c], it[3][b, :c]], 1)) for b, c in enumerate(it[4])] if it[0] == 'raw' else it[2]
        for x, o in zip(sub, outs):
            ns += 1
            if o is not None and len(o[0]):
                spec[x[4]].append((x[5], x[3], o))
    lines = []
    for r, sp in zip(recs, spec):
        if r is None:
            nf += 1; continue
        smi, nm = r; S = []
        for lab, ce, o in sorted(sp, key=lambda x: (x[0], x[1])):
            pk = T.peaks(np.asarray(o[0], float), np.asarray(o[1], float))
            if pk:
                S.append({'adduct': lab, 'ce': ce, 'p': round(nm + F.ADDUCTS[lab][0], 4), 'pk': pk})
        if S:
            lines.append(json.dumps({'smiles': smi, 'nm': round(nm, 4), 'spectra': S}) + '\n')
        else:
            nf += 1
    return i, n_part, lines, ns, nf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--out_dir', required=True); ap.add_argument('--weights', required=True)
    ap.add_argument('--n_workers', type=int, default=1); ap.add_argument('--shards', default='0'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--chunk', type=int, default=256); ap.add_argument('--adducts', default='')
    ap.add_argument('--cpu', type=int, default=12, help='featurisation processes'); ap.add_argument('--prefetch', type=int, default=4)
    ap.add_argument('--post', type=int, default=6, help='post-processing processes'); ap.add_argument('--pin', action='store_true', help='pinned host memory (measured slower: the pin thread competes with the GPU loop)'); ap.add_argument('--topk', type=int, default=400, help='spectrum rows kept on the GPU before the merge / top 100')
    ap.add_argument('--amp', default='', choices=['', 'bf16', 'fp16'], help='autocast the GPU forward (check against fp32 first)'); ap.add_argument('--mode', default='', choices=['', 'C'])
    a = ap.parse_args()
    import torch
    Rm = runner(); log = Rm.Log(quiet=True)
    import synth_frag as F
    model = Rm.load_model(T.PKG, 'cuda', log); import glacier_ext
    if a.mode == 'C':   # user 11-12 19:10: merged-CE set-Transformer checkpoints (glacier_ft_mce.py --mode C); single energies = a one-token set
        import glacier_mce; glacier_mce.patch_c(model); sd = torch.load(a.weights, map_location='cpu')
        if sd['frag_card_mapper.weight'].shape[0] == 5: glacier_ext.depth4(model)
        res = model.load_state_dict(sd, strict=False); print('mode C load', a.weights, res, flush=True)
        assert not [k for k in res.missing_keys if 'mce' in k or 'collision' in k], res.missing_keys
        model.to('cuda')
    else:
        print(glacier_ext.load(model, a.weights), flush=True)   # tt_sim_pipe2 (11-11): depth-4 checkpoints (5-class card head) load through glacier_ext
    model.eval()
    attrs = dict(pe_embed_k=model.pe_embed_k, embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
    pred = Rm.Predictor(model, 'cuda', a.bs, log); adducts = set(a.adducts.split(',')) if a.adducts else set()
    shards = [int(x) for x in a.shards.split(',')]; out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    plans = {k: [] for k in shards}; off = 0
    with open(a.src, 'rb') as fh:
        for n, l in enumerate(fh):
            k = n % a.n_workers
            if k in plans:
                plans[k].append(off)
            off += len(l)
    plans = {k: np.asarray(v, np.int64) for k, v in plans.items()}
    amp = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(a.amp)
    for k in shards:
        plan = plans[k][:a.limit or None]; pos = out / f'shard_{k}.pos'; start = int(pos.read_text() or 0) if pos.exists() else 0
        if start >= len(plan):
            print(f'shard {k}: already complete ({len(plan)})', flush=True); continue
        dl = torch.utils.data.DataLoader(Chunks(a.src, plan, start, a.chunk, adducts, a.bs, attrs), batch_size=None, shuffle=False, num_workers=a.cpu,
                                         prefetch_factor=a.prefetch, persistent_workers=False, pin_memory=a.pin)
        import collections, multiprocessing as mp
        t0, ns, nf, t_fwd, t_wait = time.time(), 0, 0, 0.0, 0.0; tw = time.time(); pend = collections.deque(); ci = 0
        pool = mp.get_context('fork').Pool(a.post)
        def drain(block):
            nonlocal ns, nf
            while pend and (block or pend[0].ready()):
                i_, n_, lines, s_, f_ = pend.popleft().get(); ns += s_; nf += f_
                f.writelines(lines); f.flush(); pos.write_text(str(i_ + n_))
        cs = torch.cuda.Stream()   # host->device copies of the next chunk overlap the compute of the current one

        def to_gpu(chunk):
            i, n_part, recs, batches = chunk; g = []
            with torch.cuda.stream(cs):
                for sub, b in batches:
                    g.append((sub, Rm._batch_to_device(b, 'cuda') if b is not None else None))
            ev = torch.cuda.Event(); ev.record(cs)
            return i, n_part, recs, g, ev

        def keep(b):   # tensors made on the copy stream are used on the compute stream
            for v in b.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(torch.cuda.current_stream())
                elif isinstance(v, dict):
                    keep(v)

        def compute(c):
            nonlocal t_fwd
            i, n_part, recs, g, ev = c; torch.cuda.current_stream().wait_event(ev); items = []; tg = time.time()
            for sub, b in g:
                if b is None:
                    items.append(('done', sub, pred._safe([x[:4] for x in sub]))); continue
                keep(b)
                try:
                    items.append(('raw', sub) + gpu_topk(model, b, a.topk, amp))
                except Exception:
                    torch.cuda.empty_cache(); items.append(('done', sub, pred._safe([x[:4] for x in sub])))
            t_fwd += time.time() - tg
            pend.append(pool.apply_async(post_chunk, ((i, n_part, recs, items),)))
            while len(pend) > 2 * a.post:   # back-pressure: wait for the oldest chunk only
                pend[0].wait(); drain(False)
            drain(False)
            return i + n_part

        with open(out / f'shard_{k}.jsonl', 'a') as f:
            prev = None
            for chunk in dl:
                t_wait += time.time() - tw
                cur = to_gpu(chunk)
                if prev is not None:
                    done_to = compute(prev); ci += 1
                    if ci % 10 == 0:
                        dt = time.time() - t0
                        print(f'shard {k}: {done_to}/{len(plan)} structures, {ns} spectra, {nf} failed ({dt:.0f}s, {ns / max(dt, 1e-9):.0f}/s, waiting for CPU workers {t_wait / max(dt, 1e-9):.0%}, GPU stage {t_fwd / max(dt, 1e-9):.0%})', flush=True)
                prev = cur; tw = time.time()
            if prev is not None:
                compute(prev)
            drain(True)
        pool.close(); pool.join()
        print(f'shard {k} done: {len(plan)} structures, {ns} spectra, {nf} failed ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
