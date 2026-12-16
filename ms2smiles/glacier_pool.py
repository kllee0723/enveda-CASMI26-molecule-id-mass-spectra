"""GLACIER training pool from the depth-4 labels, after the two filter layers (GLACIER.md "标签筛选第 1 层 / 第 2 层", 11-10, user).
  build <dir>   every label row that passes -> <dir>/pool.jsonl (training-row format + lib, ic, ppm, ex) and <dir>/pool.parquet (one line per row: q, si, adduct, ce, lib, ic, prec, ex)
      layer 1 = logs/label_filter/layer1.parquet (sources); layer 2 = 10 ppm sets ex >= 0.6 and nex >= 3, 50 ppm sets ex >= 0.7 and nex >= 4; left60 >= 0.5; precursor m/z <= 1200; precursor m/z within 50 ppm of structure + adduct (data contract 11-11); eval molecules out.
      Row changes: fragments with > 4 breakpoints dropped (depth-4 model); external rows (not enveda-180 / npex): peaks below m/z 60 cut and renormalised (labelling rule 1);
      50 ppm rows: explained peaks moved to the theoretical ion m/z (rule 9; training aligns at 20 ppm). ce stays the library's nominal value (NaN if none); the CE policy is applied at draw time.
  draw <dir> <epoch> [cap=8]  -> <dir>/epoch<k>.jsonl: per structure x adduct at most cap rows, taken round-robin over the collision energies (random order within one energy, seed = epoch): a draw, not a deletion.
CPU only."""
import json, sys, random, collections, numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from rdkit import Chem, RDLogger
import label_filter_stats as S
RDLogger.DisableLog('rdApp.*')
mode, D = sys.argv[1], Path(sys.argv[2]); F = Path('logs/label_filter'); OK = {}; SLOT = {'Orbitrap': 'Orbitrap', 'QTOF': 'QTOF'}


def row(l):
    try:
        d = json.loads(l)
    except Exception:
        return None
    q = int(d['name'][1:]); k = OK.get(q)
    if k is None: return None
    lib, ic, ppm, ex = k; m = Chem.MolFromSmiles(d['smiles']); nb = [0] * m.GetNumAtoms()
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); nb[i] |= 1 << j; nb[j] |= 1 << i
    fr = []
    for f in d['frags']:
        x = int(f); c = 0; y = x; i = 0
        while y:
            if y & 1 and nb[i] & ~x: c += 1
            y >>= 1; i += 1
        if c <= 4: fr.append(f)
    if not fr: return None
    raw = np.array(d['raw'], float); ext = lib not in ('enveda-180', 'enveda-np-examples'); moved = 0
    if ext:
        raw = raw[raw[:, 0] >= 60]; raw[:, 1] /= raw[:, 1].max()
        if ppm == 50:
            am = np.array([S.PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * S.H for a in m.GetAtoms()]); n = len(am); ms = np.array([sum(am[i] for i in range(n) if (int(f) >> i) & 1) for f in fr]); a = d['adduct']
            c = [S.P if a.endswith('+') else -S.P] + ([S.CAR[a]] if a in S.CAR else []); ions = (ms[:, None, None] + np.array(c)[None, :, None] + np.arange(-3, 4)[None, None, :] * S.H).ravel(); ions.sort()
            mz = raw[:, 0]; j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1); near = np.where(np.abs(ions[j] - mz) < np.abs(ions[j - 1] - mz), ions[j], ions[j - 1]); hit = (np.abs(near - mz) <= np.maximum(mz * 5e-5, 0.002)) & (mz < d['prec'] - 0.5)
            raw[hit, 0] = near[hit]; moved = int(hit.sum())
    o = dict(name=d['name'], smiles=d['smiles'], adduct=d['adduct'], ce=d['ce'], prec=d['prec'], frags=fr, raw=[[round(float(a), 4), round(float(b), 4)] for a, b in raw], lib=lib, ic=ic, ppm=ppm, ex=round(ex, 3))
    if ext: o['instr'] = SLOT.get(ic, 'Unknown')
    return q, json.dumps(o) + '\n', len(d['frags']) - len(fr), moved


if mode == 'build':
    R = pd.read_parquet(F / 'rows.parquet').merge(pd.read_parquet(F / 'layer1.parquet'), on='q'); C = collections.Counter(); C['label rows'] = len(R)
    p = R.l1; C['after layer 1'] = int(p.sum()); t = np.where(R.ppm == 50, (R.ex >= 0.7) & (R.nex >= 4), (R.ex >= 0.6) & (R.nex >= 3)); p &= t; C['after ex / peaks'] = int(p.sum()); p &= R.left60 >= 0.5; C['after left60'] = int(p.sum())
    p &= R.prec <= 1200; C['after m/z <= 1200'] = int(p.sum()); import synth_frag as SF_; AL_ = {'[M+CHO2]-': '[M+CH2O2-H]-', '[M+H-2H2O]+': '[M-2H2O+H]+'}; th_ = pd.read_parquet('work/structs.parquet', columns=['exact_mass']).exact_mass.values[R.si.values] + R.adduct.map(lambda a: SF_.ADDUCTS[AL_.get(a, a)][0] if AL_.get(a, a) in SF_.ADDUCTS else np.nan).values
    p &= ~((R.prec.values - th_).__abs__() / th_ * 1e6 > 50); C['after precursor error <= 50 ppm (contract 11-11)'] = int(p.sum()); p &= ~R.evm; C['after eval molecules out'] = int(p.sum()); K = R[p].drop_duplicates('q'); OK.update({q: (a, b, int(c), float(e)) for q, a, b, c, e in zip(K.q, K.lib, K.ic, K.ppm, K.ex)})
    done = set()
    with open(D / 'pool.jsonl', 'w') as f, Pool(16) as pool:
        for name, (path, ppm, _) in S.SETS.items():
            for r in pool.imap(row, open(path), chunksize=2000):
                if r is None or r[0] in done: continue
                done.add(r[0]); f.write(r[1]); C['pool rows'] += 1; C['fragments dropped (> 4 breakpoints)'] += r[2]; C['peaks moved to theory (50 ppm rows)'] += r[3]
            print(name, C['pool rows'], flush=True)
    K = K[K.q.isin(done)][['q', 'si', 'adduct', 'ce', 'lib', 'ic', 'ppm', 'prec', 'ex']]; K.to_parquet(D / 'pool.parquet'); print(dict(C)); print('molecules', K.si.nunique(), '| per library', K.lib.value_counts().to_dict())
    g = K.groupby(['si', 'adduct']).size(); print('structure x adduct groups', len(g), '| rows per epoch at cap 8:', int(np.minimum(g, 8).sum()), '| groups over the cap', int((g > 8).sum()))
else:
    ep = int(sys.argv[3]); cap = int(sys.argv[4]) if len(sys.argv) > 4 else 8; K = pd.read_parquet(D / 'pool.parquet'); rng = random.Random(ep); take = set()
    for _, g in K.groupby(['si', 'adduct']):
        if len(g) <= cap: take.update(g.q); continue
        by = collections.defaultdict(list)
        for q, c in zip(g.q, g.ce): by[-1 if c != c else round(c)].append(q)
        ks = list(by); rng.shuffle(ks); [rng.shuffle(v) for v in by.values()]; n = 0
        while n < cap:
            for k in ks:
                if by[k] and n < cap: take.add(by[k].pop()); n += 1
    L = [l for l in open(D / 'pool.jsonl') if int(l[11:l.index('"', 11)]) in take]; rng.shuffle(L); open(D / f'epoch{ep}.jsonl', 'w').writelines(L); print('epoch', ep, len(L), 'rows')
