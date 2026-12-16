"""GLACIER merged-collision-energy fine-tune, mode A or B (glacier_mce.py), from e6 (user 11-11). Data: mce_make_data.py (rows with 'ces' and 'w').
Loop = glacier_ft.py (AdamW, warmup 100 + cosine, grad clip 5, ce_nan: denominators frozen). Mode A: merged rows are expanded to one item per energy,
intensity losses (end-to-end and MAGMA) on the weighted sum (combine_pred), fragment loss on all items (frag_targs is packed; a merged row's copies share the same fragment labels, so it counts n times there). Mode B: one item per row
with the set encoding (mce_bias at LR x new_lr_mult).
Eval (held-out eval.jsonl, sqrt cosine as glacier_ft, prediction >= 0.1% top 100, precursor out): singles; merged with w_fixed (test-time case 3)
and w_true (case 1, where singles exist); npex '20;50' equal; also the mean-CE single forward for reference.
  arc26 python ms2smiles/glacier_ft_mce.py <dir> --mode A|B --init e6.pt --steps 20000 --lr 1e-5 --bs 32 --out ft_A.pt"""
import argparse, importlib.util, json, math, os, random, sys, time, types, collections
from pathlib import Path
import numpy as np
PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--mode', required=True, choices=['A', 'B', 'C']); ap.add_argument('--init', required=True)
ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--new_lr_mult', type=float, default=10.0)
ap.add_argument('--eval_every', type=int, default=2500); ap.add_argument('--hours', type=float, default=0.0, help='time budget (user 11-12 02:30): cosine progress = max(step / steps, elapsed / budget), stop at the budget'); ap.add_argument('--eval_only', action='store_true'); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--out', default='ft.pt'); ap.add_argument('--instr', default='Unknown'); ap.add_argument('--tpow', type=float, default=1.0, help='train on raw ** tpow (raw = sqrt I; 0.5 = I^0.25, weak peaks weigh more); eval maps predictions back with ** (1 / tpow)'); ap.add_argument('--loss', default='cosine', choices=['cosine', 'entropy'])
ap.add_argument('--compile', action='store_true', help='(12-09 user "并行试一下torch.compile的训练") torch.compile(dynamic=True) of the TRAINING forward only; eval stays eager')
ap.add_argument('--fused_opt', action='store_true', help='(12-09) AdamW(fused=True): one kernel per parameter group instead of many small ones')
a = ap.parse_args(); d = Path(a.dir)
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
pg = types.ModuleType('pygmtools')
def hungarian(s, backend='pytorch', n1=None, n2=None, **k):
    import torch
    from scipy.optimize import linear_sum_assignment as L
    x = s.detach().float().cpu().numpy(); nn2 = None if n2 is None else (n2.cpu().numpy() if hasattr(n2, 'cpu') else np.asarray(n2)); B, I, J = [], [], []
    for b in range(x.shape[0]):
        c = x[b] if nn2 is None else x[b][:, :int(nn2[b])]; i, j = L(c, maximize=True); B.append(np.full(len(i), b)); I.append(i); J.append(j)
    out = torch.zeros_like(s)
    if B:
        ix = torch.from_numpy(np.stack([np.concatenate(B), np.concatenate(I), np.concatenate(J)])).to(s.device); out[ix[0], ix[1], ix[2]] = 1
    return out
pg.hungarian = hungarian; sys.modules['pygmtools'] = pg
gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), print)
import torch
from torch.utils.data import DataLoader, Dataset
import ms_pred.common as common
from ms_pred.glacier import dataset as gl_ds
import glacier_ext, glacier_mce
from ce_infer import cos
dev = os.environ.get('MCE_DEV', 'cuda'); m = gl.load_model(PKG, dev, print)   # MCE_DEV=cpu: eval beside a full GPU (user 11-12 00:35)
if a.mode == 'B': glacier_mce.patch_b(m)
if a.mode == 'C': glacier_mce.patch_c(m)
sd = torch.load(a.init, map_location='cpu')
if sd.get('frag_card_mapper.weight') is not None and sd['frag_card_mapper.weight'].shape[0] == 5: glacier_ext.depth4(m)
print('init', a.init, m.load_state_dict(sd, strict=False), flush=True); m.to(dev)
TP = gl_ds.TreeProcessor(pe_embed_k=m.pe_embed_k, root_encode='graphormer', embed_elem_group=m.embed_elem_group, multi_hop_max_dist=m.multi_hop_max_dist)
class Rows:
    def __init__(self, fn):
        self.fn, self.fh, self.pid, off, pos = str(fn), None, None, [], 0
        with open(fn, 'rb') as f:
            for l in f: off.append(pos); pos += len(l)
        self.off = np.array(off, np.int64); self.mem = []
    def __len__(self): return len(self.off) + len(self.mem)
    def __getitem__(self, i):
        if i >= len(self.off): return self.mem[i - len(self.off)]
        if self.pid != os.getpid(): self.fh, self.pid = open(self.fn, 'rb'), os.getpid()
        self.fh.seek(int(self.off[i])); return json.loads(self.fh.readline())
class Cat:
    def __init__(self, parts): self.parts = parts; self.cum = np.cumsum([0] + [len(p) for p in parts])
    def __len__(self): return int(self.cum[-1])
    def __getitem__(self, i):
        k = int(np.searchsorted(self.cum, i, side='right')) - 1; return self.parts[k][i - int(self.cum[k])]
R0 = Rows(d / 'train.jsonl'); R0.mem = [json.loads(l) for l in open(d / 'train_npex.jsonl')]
R = Cat([R0] + ([Rows(d / 'train_extra.jsonl')] if (d / 'train_extra.jsonl').exists() else []))   # train_extra: synthetic merged rows (mce_synth.py, user 11-11 23:00)
print('train rows', len(R), '(npex C once)', '| extra rows', len(R) - len(R0), flush=True)
class DS(Dataset):
    def __len__(self): return len(R)
    def __getitem__(self, i):
        r = R[i]; tree = dict(root_canonical_smiles=r['smiles'], adduct=r['adduct'], collision_energy=r['ce'], frags={str(k): {'frag': int(f)} for k, f in enumerate(r['frags'])}, raw_spec=r['raw'] if a.tpow == 1.0 else [[x, y ** a.tpow] for x, y in r['raw']])
        o = dict(name=r['name'], adduct=common.ion2onehot_pos[r['adduct']], precursor=r['prec'], instrument=common.instrument2onehot_pos[r.get('instr', a.instr)])
        try: o.update(TP.featurize_tree(tree))
        except Exception: return None
        ces, w = r.get('ces', [r['ce']]), r.get('w', [1.0])
        if a.mode in ('B', 'C') and len(ces) > 1: w = glacier_mce.wfix(ces, r.get('wsrc') == 'equal')   # user 11-11 22:30: B / C train with the fixed weights inference uses
        if a.mode == 'A' and len(ces) > 1: return [dict(o, collision_energy=float(e), _w=float(x)) for e, x in zip(ces, w)]
        return [dict(o, _ces=ces, _w=w, _w1=1.0)]
def coll(b):
    b = [x for x in b if x is not None]
    if not b: return None
    flat, g, w, first, ces, ws = [], [], [], [], [], []
    for gi, items in enumerate(b):
        first.append(len(flat))
        for it in items:
            flat.append(it); g.append(gi); w.append(it.get('_w1', it['_w']) if a.mode == 'A' else 1.0); ces.append(it.get('_ces')); ws.append(it.get('_w'))
    out = gl_ds.IntenDataset.collate_fn(flat); out['_g'] = torch.tensor(g); out['_w'] = torch.tensor(w, dtype=torch.float32); out['_first'] = torch.tensor(first); out['_G'] = len(b)
    if a.mode in ('B', 'C'): out['_ces'] = ces; out['_ws'] = ws
    return out
_train_fwd = m.forward   # (12-09) replaced by the compiled forward under --compile (set after the model is ready, below)
def train_loss(b):
    if a.mode in ('B', 'C'): glacier_mce.set_ctx(m, b['_ces'], b['_ws'], dev)
    bd = gl._batch_to_device({k: v for k, v in b.items() if not k.startswith('_')}, dev)
    pred = _train_fwd(graphormer_input=bd.get('graphormer_input'), num_atoms=bd['num_atoms'], adducts=bd['adducts'], collision_engs=bd['collision_engs'], root_form_vecs=bd['root_form_vecs'],
                     masses=bd['masses'], adduct_mass_shifts=bd['adduct_mass_shifts'], atom_form_vecs=bd['atom_form_vecs'], adj_matrices=bd['adj_matrices'], atom_hs=bd['atom_hs'], total_hs=bd['total_hs'],
                     instruments=bd['instruments'] if m.embed_instrument else None, include_magma=True, frag_targs=bd['frag_targs'], num_frag_targs=bd['num_frag_targs'])
    m._mce = None
    first = b['_first'].to(dev); g = b['_g'].to(dev); w = b['_w'].to(dev); G = b['_G']
    targ = bd['inten_targs'][first]; pm = bd['precursor_mzs'][first]
    pe, pmag = pred['inten_pred_end_to_end']['output'], pred['inten_pred_magma']['output']
    if a.mode == 'A' and len(g) > G: pe, pmag = glacier_mce.combine_pred(pe, g, w, G, first), glacier_mce.combine_pred(pmag, g, w, G, first)
    else: pe, pmag = pe[first], pmag[first]
    e2e = m.inten_loss_fn(pe, targ, parent_mass=pm)['loss'].mean(); mag = m.inten_loss_fn(pmag, targ, parent_mass=pm)['loss'].mean()
    bp = pred['breakpoints_pred']
    if m.enable_aux_loss:
        fl = sum(m.frag_loss(bp['frag_logits'][i], bp['frag_card_logits'][i], bd['frag_targs'], bd['num_frag_targs'], bd['num_atoms'], bd['adj_matrices']) * 0.9 ** (m.frag_decoder_layers - 1 - i) for i in range(m.frag_decoder_layers))
    else:
        fl = m.frag_loss(bp['frag_logits'][-1], bp['frag_card_logits'][-1], bd['frag_targs'], bd['num_frag_targs'], bd['num_atoms'], bd['adj_matrices'])
    m.step += 1; mw = m.magma_weight_scheduler()
    return m.inten_weight * mag + m.frag_weight * fl if mw == 1 else m.inten_weight * (mw * mag + (1 - mw) * e2e) + m.frag_weight * mw * fl
# ---------------- evaluation ----------------
EV = [json.loads(l) for l in open(d / 'eval.jsonl')]; FZ = gl.Featurizer(m)
def fwd(jobs, ctx=False):
    """jobs: list of (smiles, adduct, ce or (ces, w)); returns {job: (u, v)} post-processed (max-normalised sqrt, all peaks)"""
    out = {}
    with torch.no_grad():
        for s in range(0, len(jobs), 32):
            items, idx = [], []
            for j in jobs[s:s + 32]:
                try: items.append(FZ.item(gl.canon(j[0]), j[1], float(np.mean(j[2][0])) if ctx else j[2], 'Unknown')); idx.append(j)
                except Exception: pass
            if not items: continue
            if ctx: glacier_mce.set_ctx(m, [list(j[2][0]) for j in idx], [list(j[2][1]) for j in idx], dev)
            sp = m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), dev))['spec']; m._mce = None
            for j, x in zip(idx, sp):
                u, v = gl.post(x.float().cpu().numpy(), k=10 ** 9); v = v.astype(np.float64) ** (1.0 / a.tpow) if a.tpow != 1.0 else v; out[j] = (u.astype(np.float64), v.astype(np.float64) / max(float(np.max(v)), 1e-12))
    return out
def sumA(specs, ws):
    acc = collections.defaultdict(float)
    for (u, v), w in zip(specs, ws):
        for x, y in zip(np.round(u, 4), v): acc[x] += w * y * y
    u = np.array(sorted(acc)); l = np.array([acc[x] for x in u]); return u, np.sqrt(l / l.max())
def score(r, uv):
    u, v = uv; k = v >= 0.032; u, v = u[k], v[k]
    if len(u) > 100: q = np.argsort(-v)[:100]; q.sort(); u, v = u[q], v[q]
    p = np.array(r['peaks']); return cos(np.c_[p[:, 0], np.sqrt(p[:, 1])], u, v, r['prec'])
def evaluate(tag):
    m.eval(); m._predict_prepared = False
    single = sorted({(r['smiles'], r['adduct'], float(e)) for r in EV for e in r['ces']} | {(r['smiles'], r['adduct'], float(np.mean(r['ces']))) for r in EV})
    P = fwd(single); S = collections.defaultdict(list)
    if a.mode in ('B', 'C'):
        sets = sorted({(r['smiles'], r['adduct'], (tuple(r['ces']), tuple(r['w_fixed']))) for r in EV if len(r['ces']) > 1}); PB = fwd(sets, ctx=True)
    for r in EV:
        key = lambda e: (r['smiles'], r['adduct'], float(e)); grp = 'tims' if r['grp'] == 'tims' else 'npex'
        if len(r['ces']) == 1:
            if key(r['ces'][0]) in P:
                x = score(r, P[key(r['ces'][0])]); S[f'{grp} single'].append(x); S[f'{grp} single {int(round(r["ces"][0]))} eV'].append(x)   # per energy (user 11-11: check 35 / 50 / 80)
            continue
        kind = 'npex 20;50' if r['wsrc'] == 'equal' else f'{grp} merged ' + ','.join(str(int(round(e))) for e in r['ces'])
        if any(key(e) not in P for e in r['ces']) or key(np.mean(r['ces'])) not in P: continue
        S[f'{kind} | mean CE'].append(score(r, P[key(np.mean(r["ces"]))]))
        for wk in ('w_fixed', 'w_true'):
            if not r.get(wk) or (wk == 'w_true' and a.mode in ('B', 'C')): continue
            if a.mode == 'A': uv = sumA([P[key(e)] for e in r['ces']], r[wk])
            else:
                S[f'{kind} | Asum-of-{a.mode}-singles {wk}'].append(score(r, sumA([P[key(e)] for e in r['ces']], r[wk])))   # user 11-12 00:30: A-style sum with this model's single predictions
                j = (r['smiles'], r['adduct'], (tuple(r['ces']), tuple(r[wk])))
                if j not in PB: continue
                uv = PB[j]
            S[f'{kind} | {a.mode} {wk}'].append(score(r, uv))
    print(f'EVAL {tag} ' + ' | '.join(f'{k} {np.mean(v):.4f} (n={len(v)})' for k, v in sorted(S.items())), flush=True)
    json.dump({k: list(map(float, v)) for k, v in S.items()}, open(d / f'eval_{a.mode}_{tag}.json', 'w'))
evaluate('start')
if a.eval_only: sys.exit(0)
for p in m.parameters(): p.requires_grad_(True)
m.collision_embedder_denominators.requires_grad_(False); m.collision_embed_merged.requires_grad_(True)
m.step = 74352; m.train()
if a.loss == 'entropy': m.inten_loss_fn = m.entropy_loss_sparse; print('loss: entropy', flush=True)   # new parameters (B: mce_bias, C: mce_set) at LR x new_lr_mult
new = [m.mce_bias] if a.mode == 'B' else (list(m.mce_set.parameters()) if a.mode == 'C' else []); ids = {id(p) for p in new}; old_ = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
opt = torch.optim.AdamW([{'params': old_, 'lr': a.lr}] + ([{'params': new, 'lr': a.lr * a.new_lr_mult}] if new else []), lr=a.lr, weight_decay=0.0, **({'fused': True} if a.fused_opt else {}))
if a.compile:
    import torch._inductor.config as _ic
    if hasattr(_ic.triton, 'coalesce_tiling_analysis'): _ic.triton.coalesce_tiling_analysis = False   # (12-09) inductor tiling_utils assert with dynamic shapes
    _train_fwd = torch.compile(m.forward, dynamic=True); print('torch.compile: training forward compiled (dynamic=True); eval eager', flush=True)
if a.fused_opt: print('AdamW fused', flush=True)
T0 = time.time(); BUDGET = a.hours * 3600.0
def _prog(s): return min(1.0, max(s / a.steps, (time.time() - T0) / BUDGET if BUDGET > 0 else 0.0))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / int(os.environ.get('MCE_WARMUP', 100))) * max(0.0, math.cos(math.pi / 2 * _prog(s))))
dl = DataLoader(DS(), batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=coll, persistent_workers=True, multiprocessing_context='fork', drop_last=True)
st, t0, skip, rl = 0, time.time(), 0, []
while st < a.steps:
    for b in dl:
        if b is None: continue
        try:
            loss = train_loss(b); opt.zero_grad(set_to_none=True); loss.backward()
            gs = [p.grad for p in m.parameters() if p.grad is not None]
            if not bool(torch.isfinite(torch.nn.utils.get_total_norm(gs))): skip += 1; continue
            torch.nn.utils.clip_grad_value_(m.parameters(), 5); opt.step(); sched.step(); st += 1; rl.append(float(loss))
        except torch.OutOfMemoryError:
            m._mce = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); skip += 1; continue
        if st % 50 == 0:
            print(f'step {st}/{a.steps} loss {np.mean(rl[-50:]):.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s skipped {skip} mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
        if st % a.eval_every == 0 or st == a.steps:
            evaluate(f'step{st}'); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, d / (a.out + '.tmp')); os.replace(d / (a.out + '.tmp'), d / (a.out + '.latest'))
            m.train(); m._predict_prepared = False
            for p in m.parameters(): p.requires_grad_(True)
            m.collision_embedder_denominators.requires_grad_(False)
        if BUDGET > 0 and time.time() - T0 >= BUDGET and st < a.steps:
            print(f'time budget reached at step {st}', flush=True); evaluate(f'step{st}'); a.steps = st
        if st >= a.steps: break
torch.save({k: v.cpu() for k, v in m.state_dict().items()}, d / a.out); print('saved', flush=True)
