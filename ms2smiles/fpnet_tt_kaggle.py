"""(11-21 goal: FPNet online training for the e2e-alone line, submit on the 0.426 base) Shared test-time FPNet fine-tune with the ranking loss
(fpnet_tt_rank26b.py DECOY=lib: 26 molecules +0.136), standalone (Kaggle subprocess or local):
 1 library = data/train.parquet timsTOF spectra; their structures' 10k fingerprints from the cache (FingerprintIndex 'public' view = fp_bits order)
 2 per test molecule: candidates = the union csv (e2e top 25 + PubChem same-formula candidates; ';'-joined SMILES), fingerprints from the cache
   (computed with casmi.chem.raw_fingerprint[fp_bits] only for SMILES not in the index); base FPNet logits z; refs = its top 200 candidates by f . z
 3 neighbours = K library structures with a spectrum of the query's adducts: same formula as the query's formula 1 first, then max Tanimoto to refs
 4 ONE model (start --ckpt) trained on the pooled neighbour spectra of all molecules: each spectrum's list = own structure + up to 200 library
   structures of the same formula (random library top-up to 50); softmax CE over z-normalised f . z x 4; AdamW --lr, --epochs, BS 32
 5 output {molecule: {smiles: f . z of the tuned model}} for every candidate (--out json); --epochs 0 = the base model's scores
--exclude_ik14 (local evaluation only): library structures removed (the eval truths / local eval molecules), as the local tests.
  python fpnet_tt_kaggle.py --test T --union U.csv --train TRAIN --fpi DIR --bits fp_bits.npy --code CODE --ckpt C.pt --out O.json
         [--formulas F.json] [--epochs 3] [--lr 1e-5] [--k 100] [--deadline UNIX] [--lib_cache DIR] [--exclude_ik14 X.json]"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch

ap = argparse.ArgumentParser()
for k_ in ('test', 'union', 'train', 'fpi', 'bits', 'code', 'ckpt', 'out'): ap.add_argument('--' + k_, required=True)
ap.add_argument('--formulas'); ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--k', type=int, default=100)
ap.add_argument('--deadline', type=float, default=0); ap.add_argument('--shares'); ap.add_argument('--pseudo', type=float, default=0); ap.add_argument('--pseudo_w', type=int, default=3); ap.add_argument('--no_nbr', action='store_true'); ap.add_argument('--nbr_mode', default='refs'); ap.add_argument('--lib_cache'); ap.add_argument('--exclude_ik14'); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--neg', default='lib', help='(11-21) list negatives: lib = same-formula library structures | cands = the test molecule candidates | both = 100 + 100')
a = ap.parse_args(); t0 = time.time(); sys.path[:0] = [a.code, a.fpi]
from casmi import fpnet, chem
from casmi.spectra import merge_spectra
from fingerprint_index import FingerprintIndex
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*'); dev = 'cuda'
log = lambda *x: print(f'[fpnet-tt {time.time() - t0:.0f}s]', *x, flush=True)
fpi = FingerprintIndex(a.fpi, cache_parts=2); BITS = np.load(a.bits); nb = len(BITS); bo = fpi.spec['views']['public']['bitorder']
ik_all = np.load(os.path.join(a.fpi, 'pc_ik14.npy'), mmap_mode='r'); key_of = lambda r: (lambda v: v.decode() if isinstance(v, bytes) else str(v))(ik_all[r])


def ik14(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m is not None else None


def cache_bits(keys):
    """{ik14: (bits float32, formula)} for the keys found in the index (one sorted read)."""
    want = np.array(sorted(set(keys)), dtype=ik_all.dtype); row = {}
    for r in np.flatnonzero(np.isin(ik_all, want)): row.setdefault(key_of(r), int(r))
    ks = sorted(row, key=row.get); out = {}
    for s in range(0, len(ks), 50000):
        part = ks[s:s + 50000]; pk, form, st = fpi.get(np.array([row[k] for k in part], np.int64))
        B = np.unpackbits(pk, axis=1, count=nb, bitorder=bo)
        for k, b, f, s0 in zip(part, B, form, st):
            if s0 == 0: out[k] = (b, f.decode() if isinstance(f, bytes) else str(f))
    return out


def item(mz, it, prec, adduct, ce, mode, cen=1):
    pmz, pit = fpnet.prep_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec)); ok = ce == ce and ce is not None
    return dict(mz=pmz, it=pit, prec=float(prec), adduct_ix=chem.adduct_index(adduct), ce=float(ce) if ok else 0.0, ce_known=float(ok), n_merged=min(max(1, cen), 8), mode=float(mode))


def ce_of(v):
    c = [float(q) for q in v] if v is not None and len(v) else []; return (float(np.mean(c)) if c else float('nan')), max(1, len(c))


# ---------------------------------------------------------------- library
if a.epochs > 0:
    LIB = pq.read_table(a.train, columns=['inchikey14', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'instrument_type']).to_pandas()
    LIB = LIB[LIB.instrument_type == 'timsTOF'].reset_index(drop=True)
    if a.exclude_ik14: LIB = LIB[~LIB.inchikey14.isin(set(json.load(open(a.exclude_ik14))))].reset_index(drop=True)
    if a.lib_cache and os.path.exists(os.path.join(a.lib_cache, 'lib_keys.json')):
        LK = json.load(open(os.path.join(a.lib_cache, 'lib_keys.json'))); FORM_L = np.array(json.load(open(os.path.join(a.lib_cache, 'lib_forms.json'))))
        XP = np.load(os.path.join(a.lib_cache, 'lib_bits.npy')); _ls = set(LIB.inchikey14); keep = np.array([k in _ls for k in LK])
        LK = [k for k, o in zip(LK, keep) if o]; FORM_L = FORM_L[keep]; XL = torch.as_tensor(np.unpackbits(XP[keep], axis=1, count=nb), device=dev, dtype=torch.float16)
    else:
        cb = cache_bits(LIB.inchikey14.unique().tolist()); LK = sorted(cb); FORM_L = np.array([cb[k][1] for k in LK])
        Xb = np.stack([cb[k][0] for k in LK]); XL = torch.as_tensor(Xb, device=dev, dtype=torch.float16)
        if a.lib_cache and (not os.path.exists(a.lib_cache) or os.access(a.lib_cache, os.W_OK)):   # (Kaggle input dirs are read-only)
            os.makedirs(a.lib_cache, exist_ok=True); np.save(os.path.join(a.lib_cache, 'lib_bits.npy'), np.packbits(Xb, axis=1))
            json.dump(LK, open(os.path.join(a.lib_cache, 'lib_keys.json'), 'w')); json.dump(FORM_L.tolist(), open(os.path.join(a.lib_cache, 'lib_forms.json'), 'w'))
        del cb, Xb
    LKi = {k: i for i, k in enumerate(LK)}; nL = XL.sum(1, dtype=torch.float32); FIDX = {}   # (fix) no full fp32 copy (+7 GB; T4 has 16 GB)
    for i, f in enumerate(FORM_L): FIDX.setdefault(f, []).append(i)
    FIDX = {k: np.array(v) for k, v in FIDX.items()}
    LIB = LIB[LIB.inchikey14.isin(LKi)].reset_index(drop=True); ADD_L = LIB.groupby('inchikey14').adduct.apply(set).to_dict()
    log(f'library: {len(LIB):,} timsTOF spectra over {len(LK):,} structures with 10k bits')
# ---------------------------------------------------------------- test molecules, candidates
T = pq.read_table(a.test).to_pandas(); T = T.drop(columns=[c for c in T.columns if c.startswith('__')])
U = pd.read_csv(a.union, dtype=str, keep_default_na=False); CAND = {str(m): [s for s in str(v).split(';') if s and s != 'C'] for m, v in zip(U.molecule_id, U.smiles)}
FORM1 = json.load(open(a.formulas)) if a.formulas else {}
allsmi = sorted({s for v in CAND.values() for s in v}); SK = {s: ik14(s) for s in allsmi}
cbc = cache_bits([k for k in SK.values() if k]); log(f'candidates: {len(allsmi):,} SMILES, {len(cbc):,} keys from the cache')
code_bits = {}
for s, k in SK.items():
    if k and k not in cbc:
        try:
            r = chem.raw_fingerprint(s); code_bits[s] = None if r is None else np.asarray(r)[BITS].astype(np.uint8)
        except Exception: code_bits[s] = None


def cand_bits(s):
    k = SK.get(s)
    if k in cbc: return cbc[k][0]
    return code_bits.get(s)


def query_items(g):
    spec = []
    for r in g.itertuples():
        ce, cen = ce_of(r.collision_energy_ev)
        spec.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64), prec=float(r.precursor_mz),
                         adduct=str(r.adduct) if r.adduct else 'unknown', ce=ce, cen=cen, mode=1 if 'pos' in str(r.ionization_mode).lower() else -1))
    spec = spec[:16]; items_s = [item(s['mz'], s['it'], s['prec'], s['adduct'], s['ce'], s['mode'], s['cen']) for s in spec]; items_m = []
    for md in (1, -1):
        grp = [s for s in spec if s['mode'] == md]
        if not grp: continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp]); prec = float(np.median([s['prec'] for s in grp])); ces = [s['ce'] for s in grp if s['ce'] == s['ce']]
        ads = [s['adduct'] for s in grp]; pmz, pit = fpnet.prep_peaks(mm, ii, prec)
        items_m.append(dict(mz=pmz, it=pit, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)), ce=float(np.mean(ces)) if ces else 0.0,
                            ce_known=float(bool(ces)), n_merged=min(sum(s['cen'] for s in grp), 8), mode=float(md)))
    return items_s, items_m


@torch.no_grad()
def logits(model, items_s, items_m):
    dt = fpnet.autocast_dtype(dev); out = []
    for items in (items_s, items_m):
        args = fpnet.collate(items, dev)
        with torch.autocast('cuda', dtype=dt):
            z, _ = model(*args)
        out.append(z.float().mean(0))
    return 0.5 * (out[0] + out[1])


model = fpnet.load_model(a.ckpt, dev).eval(); MOL = []
for m, g in T.groupby('molecule_id', sort=False):
    m = str(m); cs = [s for s in CAND.get(m, []) if cand_bits(s) is not None]
    if not cs: continue
    B = torch.as_tensor(np.stack([cand_bits(s) for s in cs]), device=dev, dtype=torch.float16); qi = query_items(g); z = logits(model, *qi)
    MOL.append(dict(m=m, cs=cs, B=B, qi=qi, z0=z, adducts=set(g.adduct.dropna().astype(str))))
log(f'molecules with candidates: {len(MOL)}')
# ---------------------------------------------------------------- neighbours + pooled training data
rngd = np.random.default_rng(1); POOL, LISTS, CNEG = [], {}, {}
PSEUDO = []
if a.epochs > 0:
    for d in MOL:
        sc = (d['B'].float() @ d['z0']); top = d['B'][torch.argsort(-sc)[:200]]; nR = top.float().sum(1); best = torch.zeros(len(LK), device=dev)
        for s in range(0, len(LK), 20000):
            it_ = (XL[s:s + 20000] @ top.T).float(); best[s:s + 20000] = (it_ / (nL[s:s + 20000, None] + nR[None] - it_ + 1e-9)).max(1).values
        best = best.cpu().numpy(); fq = FORM1.get(d['m'])
        if not fq:
            fs = [cbc[SK[s]][1] for s in d['cs'] if SK.get(s) in cbc]; fq = max(set(fs), key=fs.count) if fs else None
        if a.nbr_mode == 'pred':   # (11-21) neighbours by the FPNet prediction of the query itself: library structures with the highest f . z
            best = (XL.float() @ d['z0']).cpu().numpy() if False else torch.cat([(XL[s_:s_ + 20000].float() @ d['z0']) for s_ in range(0, len(LK), 20000)]).cpu().numpy()
        ok = np.array([bool(ADD_L.get(k, set()) & d['adducts']) for k in LK]); order = np.lexsort((-best, ~(FORM_L == fq)))
        for i in [i for i in order if ok[i]][:a.k]:
            own = i; same = FIDX.get(FORM_L[i], np.zeros(0, int)); same = same[same != own]
            if len(same) > 200: same = rngd.choice(same, 200, replace=False)
            if len(same) < 50: same = np.concatenate([same, rngd.choice(len(LK), 50 - len(same), replace=False)])
            if a.neg == 'both' and len(same) > 100: same = rngd.choice(same, 100, replace=False)
            LISTS[(d['m'], LK[i])] = torch.as_tensor(np.concatenate([[own], same]), dtype=torch.long)
            if a.neg in ('cands', 'both'):   # (11-21) the molecule's own candidates (minus the neighbour structure itself) as negatives
                cm = np.array([SK.get(c_) != LK[i] for c_ in d['cs']])
                ci = np.flatnonzero(cm)
                if len(ci) > (100 if a.neg == 'both' else 200): ci = rngd.choice(ci, 100 if a.neg == 'both' else 200, replace=False)
                CNEG[(d['m'], LK[i])] = (d['B'], torch.as_tensor(ci, dtype=torch.long))
    NB = LIB[LIB.inchikey14.isin({k for _, k in LISTS})]; by = {}
    for r in NB.itertuples(): by.setdefault(r.inchikey14, []).append(r)
    for (m, k) in LISTS:
        adds = next(d['adducts'] for d in MOL if d['m'] == m)
        for r in by.get(k, []):
            if str(r.adduct) in adds: POOL.append((r, (m, k)))
    log(f'pooled neighbour spectra {len(POOL):,} over {len(LISTS):,} lists')
    if a.pseudo > 0 and a.shares:
        SH = json.load(open(a.shares))
        for d in MOL:
            sh = SH.get(d['m'], {}); cs = [s for s in d['cs'] if s in sh]
            if not cs: continue
            top = max(cs, key=lambda s: sh[s])
            if sh[top] < a.pseudo: continue
            ti = d['cs'].index(top); order_ = [ti] + [i for i in range(len(d['cs'])) if i != ti]
            PSEUDO.append((d['qi'][0], d['B'][order_]))
        log(f'pseudo-labelled molecules {len(PSEUDO)} (top share >= {a.pseudo}), weight x{a.pseudo_w} per epoch')
    if a.no_nbr: POOL = []
# ---------------------------------------------------------------- shared training
if a.epochs > 0 and (POOL or PSEUDO):
    torch.manual_seed(0); rng = np.random.default_rng(0); model.train(); dt = fpnet.autocast_dtype(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); stop = False
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(POOL))
        for s in range(0, len(order), a.bs):
            if a.deadline and time.time() > a.deadline: stop = True; break
            b = [POOL[i] for i in order[s:s + a.bs]]; items = []
            for r, _ in b:
                ce, cen = ce_of(r.collision_energy_ev)
                items.append(item(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, ce, 1 if 'pos' in str(r.ionization_mode).lower() else -1, cen))
            args = fpnet.collate(items, dev)
            with torch.autocast('cuda', dtype=dt):
                zl, _ = model(*args)
            zl = zl.float(); ls = []
            for j, (_, key) in enumerate(b):
                L_ = LISTS[key].to(dev)
                if a.neg == 'cands' and key in CNEG: Lm = torch.cat([XL[L_[:1]], CNEG[key][0][CNEG[key][1].to(dev)]]).float()
                elif a.neg == 'both' and key in CNEG: Lm = torch.cat([XL[L_], CNEG[key][0][CNEG[key][1].to(dev)]]).float()
                else: Lm = XL[L_].float()
                if len(Lm) < 2: continue
                sc = Lm @ zl[j]; sc = (sc - sc.mean()) / (sc.std() + 1e-6) * 4.0
                ls.append(torch.nn.functional.cross_entropy(sc[None], torch.zeros(1, dtype=torch.long, device=dev)))
            if not ls: continue
            loss = torch.stack(ls).mean()
            if not torch.isfinite(loss): continue
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        for _ in range(a.pseudo_w if PSEUDO else 0):   # pseudo-label passes: each confident molecule's single spectra, list = its candidates
            for j in rng.permutation(len(PSEUDO)):
                its, Bq = PSEUDO[j]; args = fpnet.collate(its, dev)
                with torch.autocast('cuda', dtype=dt):
                    zl, _ = model(*args)
                sc = Bq.float() @ zl.float().mean(0); sc = (sc - sc.mean()) / (sc.std() + 1e-6) * 4.0
                loss = torch.nn.functional.cross_entropy(sc[None], torch.zeros(1, dtype=torch.long, device=dev))
                if torch.isfinite(loss): opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        log(f'epoch {ep} done')
        if stop: log('deadline: training stopped'); break
    model.eval()
# ---------------------------------------------------------------- scores
OUT = {}
for d in MOL:
    z = logits(model, *d['qi']); sc = (d['B'].float() @ z).cpu().numpy(); OUT[d['m']] = {s: float(v) for s, v in zip(d['cs'], sc)}
json.dump(OUT, open(a.out, 'w')); log(f'scores written for {len(OUT)} molecules -> {a.out}')
