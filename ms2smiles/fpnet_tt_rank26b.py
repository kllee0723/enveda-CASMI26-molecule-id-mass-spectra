"""(11-21 v2 of fpnet_tt_rank26.py) Per-molecule FPNet test-time fine-tune with the RANKING loss (fpnet_tt_rank.py, V0003: rank 6 -> 2-3)
on the 26 low-confidence eval v3 molecules (lora_batch05; all fold 0 -> fold-0 FPNet never trained on them). Per molecule:
  candidates = every PubChem structure of the truth's formula (10k index formula ids; known-formula setting as the V0003 test), f . z scored
  top 200 by the fold-0 FPNet -> tt_fpnbr_real.py fingerprint neighbours (100 timsTOF library structures, the query's adducts; truth + local eval
  molecules excluded) -> their real spectra; each list = own structure + 200 random same-formula PubChem structures (truth never sampled)
  configs: rank loss full model LR 1e-5; rank loss head only LR 1e-4; 3 epochs; truth rank after each epoch.
Summary: MRR@25 over the 26 molecules (truth rank within the same-formula PubChem set) per config / epoch, molecules better / worse.
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/fpnet_tt_rank26.py OUT_DIR"""
import json, os, subprocess, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, torch
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles'); import infer_e2e as IE
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; FC = f'{C}/fpnet_cmp'; CODE = f'{FC}/v3/code'; sys.path.insert(0, CODE)
from casmi import fpnet, chem
FPI = f'{C}/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'; sys.path.insert(0, FPI); from fingerprint_index import FingerprintIndex
BITS = '/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/fp_bits.npy'
P = f'{C}/ms2smiles/lora_batch05'; out = sys.argv[1]; os.makedirs(out, exist_ok=True); BASE = os.environ.get('FPNET_BASE', f'{FC}/fs/fpnet_fold0.pt'); EPOCHS, BS = 3, 32
from rdkit import Chem, RDLogger; from rdkit.Chem.rdMolDescriptors import CalcMolFormula; RDLogger.DisableLog('rdApp.*')
fpi = FingerprintIndex(FPI, cache_parts=4); nb = len(np.load(BITS)); bo = fpi.spec['views']['public']['bitorder']; ik = np.load(f'{FPI}/pc_ik14.npy', mmap_mode='r')
t0 = time.time(); fid = np.concatenate([np.asarray(fpi._part(i)['formula_ids']).astype(np.int32) for i in range(len(fpi.parts))])
names = [x.decode() if isinstance(x, bytes) else str(x) for x in fpi._array(fpi.spec['formula_dictionary'])]; fname = {f: i for i, f in enumerate(names)}
off_ = np.zeros(len(names) + 1, np.int64); np.cumsum(np.bincount(fid, minlength=len(names)), out=off_[1:]); frows = np.argsort(fid, kind='stable').astype(np.int64); del fid
print(f'formula index ({time.time() - t0:.0f}s)', flush=True)
key_of = lambda r: (lambda v: v.decode() if isinstance(v, bytes) else str(v))(ik[r])


def formula_rows(f):
    return frows[off_[fname[f]]:off_[fname[f] + 1]] if f in fname else np.zeros(0, np.int64)


def bits_of(rows):
    rows = np.sort(np.asarray(rows, np.int64)); out_k, out_b = [], []
    for a in range(0, len(rows), 20000):
        pk, _, st = fpi.get(rows[a:a + 20000]); B = np.unpackbits(pk, axis=1, count=nb, bitorder=bo).astype(np.float32)
        for r, b, s0 in zip(rows[a:a + 20000], B, st):
            if s0 == 0: out_k.append(key_of(r)); out_b.append(b)
    return out_k, np.array(out_b, np.float32).reshape(-1, nb)


def item(mz, it, prec, adduct, ce, mode, cen=1):
    pmz, pit = fpnet.prep_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec)); ok = ce == ce and ce is not None
    return dict(mz=pmz, it=pit, prec=float(prec), adduct_ix=chem.adduct_index(adduct), ce=float(ce) if ok else 0.0, ce_known=float(ok), n_merged=min(max(1, cen), 8), mode=float(mode))


LIB = pq.read_table('/home/ri/Dev/CASMI/data/train.parquet', columns=['inchikey14', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode',
                                                                       'collision_energy_ev', 'instrument_type']).to_pandas()
LIB = LIB if os.environ.get('ALL_INSTR') == '1' else LIB[LIB.instrument_type == 'timsTOF']; print(f'library spectra (ALL_INSTR {os.environ.get("ALL_INSTR")}) {len(LIB):,} ({time.time() - t0:.0f}s)', flush=True)
import glob as _glob
EX = set()
for f_ in _glob.glob(f'{C}/local_eval/*/answers*.csv') + _glob.glob(f'{C}/local_eval/*/*/answers*.csv') + _glob.glob(f'{C}/local_eval/*/*/*/answers*.csv'):
    try: EX |= set(pd.read_csv(f_, usecols=['inchikey14']).inchikey14.dropna())
    except Exception: pass
LK = sorted(set(LIB.inchikey14) - EX); hit = np.flatnonzero(np.isin(ik, np.array(LK, dtype=ik.dtype))); lrow = {}
for r in hit: lrow.setdefault(key_of(r), int(r))
LKk = [k for k in LK if k in lrow]; srt = np.argsort([lrow[k] for k in LKk]); LKk = [LKk[i] for i in srt]
pkL, formL, stL = fpi.get(np.array([lrow[k] for k in LKk], np.int64)); okL = stL == 0
LKk = [k for k, o in zip(LKk, okL) if o]; FORM_L = np.array([f_.decode() if isinstance(f_, bytes) else str(f_) for f_, o in zip(formL, okL) if o])
XL = torch.as_tensor(np.unpackbits(pkL[okL], axis=1, count=nb, bitorder=bo), device='cuda', dtype=torch.float16); nL = XL.float().sum(1)
ADD_L = LIB[LIB.inchikey14.isin(set(LKk))].groupby('inchikey14').adduct.apply(set).to_dict(); LKi = {k: i for i, k in enumerate(LKk)}
print(f'library timsTOF structures (local eval excluded) {len(LKk):,} with 10k bits on the GPU ({time.time() - t0:.0f}s)', flush=True)


def neighbours(truth, fq, qad, refs_bits, K=100):
    """as tt_fpnbr_real.py: timsTOF structures with a spectrum of the query's adduct, truth / eval excluded; same formula first, then max Tanimoto to refs"""
    R = torch.as_tensor(refs_bits, device='cuda', dtype=torch.float16); nR = R.float().sum(1); best = torch.zeros(len(LKk), device='cuda')
    for a in range(0, len(LKk), 20000):
        it_ = (XL[a:a + 20000] @ R.T).float(); best[a:a + 20000] = (it_ / (nL[a:a + 20000, None] + nR[None] - it_ + 1e-9)).max(1).values
    best = best.cpu().numpy(); ok = np.array([bool(ADD_L.get(k, set()) & qad) and k != truth for k in LKk])
    order = np.lexsort((-best, ~(FORM_L == fq)))
    return [(LKk[i], FORM_L[i]) for i in order if ok[i]][:K]



# (11-21 user "改用3个分子式选会怎样？ / 再试一下26个分子微调一个共用的fpnet") candidates: known formula (truth's) vs the e2e top-3 prompt formulas
# (mix4fC debug, eval v3; truth not in the set -> RR 0); models: none / per-molecule TT (rank loss, full, 1e-5, 3 ep) / ONE shared FPNet trained
# on the pooled neighbour data of all molecules (rank loss, full, 1e-5, per-epoch eval). Neighbour lists kept on the CPU.
DBG = dict(pd.read_parquet(f'{C}/local_eval/dbopt/v3/mix4fC.debug.parquet')[['molecule_id', 'formulas']].values)
DECOY = os.environ.get('DECOY', 'pubchem')
FIDX = {}
for i_, f_ in enumerate(FORM_L): FIDX.setdefault(f_, []).append(i_)
print('decoys:', DECOY, flush=True)
MOLS = json.load(open(f'{P}/molecules.json')); MOLD, POOL, LISTS = [], [], {}
for x in MOLS:
    m, truth = x['m'], x['truth']; tm = time.time(); f = CalcMolFormula(Chem.MolFromSmiles(x['smiles']))
    t = pq.read_table(f'{P}/{m}/test.parquet').to_pandas(); t = t[t.molecule_id == m].reset_index(drop=True); tt = pa.Table.from_pandas(t)
    meta = t.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']).copy(); meta['ce'] = meta.collision_energy_ev.map(lambda a: float(np.mean(a)) if a is not None and len(a) else np.nan)
    meta['adduct'] = meta.adduct.fillna('unknown'); meta['positive'] = meta.ionization_mode.eq('positive'); rows_of = meta.groupby('molecule_id').indices
    sets = {}
    for sname, fl in (('known', [f]), ('top3', [q for q in str(DBG.get(m, '')).split(';') if q])):
        ks, bs = [], []
        for q in dict.fromkeys(fl):
            a, b = bits_of(formula_rows(q)); ks += a; bs.append(b)
        sets[sname] = (ks, torch.as_tensor(np.vstack(bs) if bs else np.zeros((0, nb), np.float32), dtype=torch.float16))
    z0 = IE.fpnet_logits([BASE], CODE, tt, meta, rows_of, [m])[m]
    ks, Bk = sets['known']
    if truth not in ks: print(f'{m}: truth not in PubChem -> skipped', flush=True); continue
    sc0 = (Bk.float() @ torch.as_tensor(z0, dtype=torch.float32)).numpy(); top200 = [ks[i] for i in np.argsort(-sc0)[:200]]
    rb200 = Bk[np.argsort(-sc0)[:200]].float().numpy()
    qad = set(t.adduct); NBR = neighbours(truth, f, qad, rb200); rngd = np.random.default_rng(1); LIST = {}
    if DECOY == 'lib':   # (11-21 user "互为反例") negatives from the in-memory library: same formula first, topped up with random library structures
        ti_ = LKi.get(truth)
        for k, nf in NBR:
            if k == truth: continue
            own = LKi[k]; same = [q for q in FIDX.get(nf, []) if q != own and q != ti_]
            if len(same) > 200: same = list(rngd.choice(same, 200, replace=False))
            if len(same) < 50: same += [q for q in rngd.choice(len(LKk), 50 - len(same) + 5, replace=False) if q != own and q != ti_][:50 - len(same)]
            LIST[(m, k)] = torch.as_tensor([own] + list(same), dtype=torch.long)
    else:
     for k, nf in NBR:
         if k == truth: continue
         rows = formula_rows(nf)
         if len(rows) > 400: rows = rngd.choice(rows, 400, replace=False)
         rk, rb = bits_of(rows); idx = [i for i, q in enumerate(rk) if q not in (k, truth)]
         own = XL[LKi[k]].float().cpu().numpy()
         if len(idx) > 200: idx = list(rngd.choice(idx, 200, replace=False))
         if len(idx) < 2: continue   # (fix) a list needs decoys: a 1-row list gave std NaN -> NaN weights (shared run: every rank 'first')
         LIST[(m, k)] = torch.as_tensor(np.vstack([own[None], rb[idx]]), dtype=torch.float16)
    NB = LIB[LIB.inchikey14.isin({k for _, k in LIST}) & LIB.adduct.isin(qad)]; data = []
    for r in NB.itertuples():
        ce = r.collision_energy_ev; ces = [float(q) for q in ce] if ce is not None and len(ce) else []
        data.append((item(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, float(np.mean(ces)) if ces else float('nan'),
                          1 if 'pos' in str(r.ionization_mode).lower() else -1, max(1, len(ces))), (m, r.inchikey14)))
    LISTS.update(LIST); POOL += data; MOLD.append(dict(m=m, truth=truth, tt=tt, meta=meta, rows_of=rows_of, sets=sets, data=data))
    print(f'{m}: known {len(sets["known"][0])} cands, top3 {len(sets["top3"][0])} (truth in top3 {truth in sets["top3"][0]}) | nbr spectra {len(data)} ({time.time() - tm:.0f}s)', flush=True)


def ranks(path, d):
    z = torch.as_tensor(IE.fpnet_logits([path], CODE, d['tt'], d['meta'], d['rows_of'], [d['m']])[d['m']], dtype=torch.float32); out = {}
    for sname, (ks, B) in d['sets'].items():
        if d['truth'] not in ks: out[sname] = 10 ** 6; continue
        sc = (B.float() @ z).numpy(); ts = sc[ks.index(d['truth'])]
        out[sname] = len(sc) if not np.isfinite(ts) else 1 + int((sc > ts).sum())   # (fix) NaN = last, not first
    return out


def train(data, lr, epochs, eval_fn):
    torch.manual_seed(0); rng = np.random.default_rng(0); model = fpnet.load_model(BASE, 'cuda').train(); dt = fpnet.autocast_dtype('cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01); hist = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(data))
        for s in range(0, len(order), BS):
            b = [data[i] for i in order[s:s + BS]]; args = fpnet.collate([q for q, _ in b], 'cuda')
            with torch.autocast('cuda', dtype=dt):
                zl, _ = model(*args)
            zl = zl.float(); ls = []
            for i, (_, key) in enumerate(b):
                Lk = LISTS[key]; Lm = XL[Lk.to('cuda')] if Lk.dtype == torch.long else Lk.to('cuda')
                sc = Lm.float() @ zl[i]; sc = (sc - sc.mean()) / (sc.std() + 1e-6) * 4.0
                ls.append(torch.nn.functional.cross_entropy(sc[None], torch.zeros(1, dtype=torch.long, device='cuda')))
            loss = torch.stack(ls).mean()
            if not torch.isfinite(loss): continue   # (fix) never step on a non-finite loss
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        cp = f'{out}/ft_shared.pt'; fpnet.save_ckpt(cp, model.eval(), ep); model.train(); hist.append(eval_fn(cp))
    return hist


rr = lambda r: 1 / r if r <= 25 else 0.0
RES = {d['m']: {'base': ranks(BASE, d)} for d in MOLD}
for d in MOLD:   # per-molecule TT (SKIP_TT=1: reuse res26b.json)
    if os.environ.get('SKIP_TT') == '1': RES[d['m']]['tt'] = json.load(open(f'{out}/res26b_tt.json'))[d['m']]['tt']; continue
    h = train(d['data'], 1e-5, EPOCHS, lambda cp: ranks(cp, d)); RES[d['m']]['tt'] = h
print(f'pooled shared data: {len(POOL)} spectra from {len(MOLD)} molecules', flush=True)
hs = train(POOL, 1e-5, 4, lambda cp: {d['m']: ranks(cp, d) for d in MOLD})
for ep, h in enumerate(hs):
    for m_, v in h.items(): RES[m_][f'shared{ep + 1}'] = v
json.dump(RES, open(f'{out}/res26b.json', 'w'), default=str)
if os.environ.get('SKIP_TT') != '1': json.dump(RES, open(f'{out}/res26b_tt.json', 'w'), default=str)
rng0 = np.random.default_rng(0)
for sname in ('known', 'top3'):
    base = np.array([rr(RES[m_]['base'][sname]) for m_ in RES]); print(f'\n=== candidates {sname}: {len(base)} molecules | base MRR@25 {base.mean():.4f} | rank-1 {(base == 1).sum()}')
    rows_ = [(f'per-molecule TT ep{e + 1}', [rr(RES[m_]['tt'][e][sname]) for m_ in RES]) for e in range(EPOCHS)] + [(f'shared ep{e + 1}', [rr(RES[m_][f'shared{e + 1}'][sname]) for m_ in RES]) for e in range(4)]
    for lab, v in rows_:
        v = np.array(v); d_ = v - base; ci = np.percentile([d_[rng0.integers(0, len(d_), len(d_))].mean() for _ in range(3000)], [2.5, 97.5])
        print(f'  {lab:22s} MRR@25 {v.mean():.4f} d {d_.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | rank-1 {(v == 1).sum()} | better {(d_ > 1e-9).sum()} worse {(d_ < -1e-9).sum()}')
