"""Statistics for the label filtering scheme (11-10, user approved): every depth-4 label file -> one line per spectrum (rows.parquet) and per-source tables.
Per spectrum (labelling rules: peaks below m/z 60 cut; intensity = raw^2 because raw holds sqrt): left60 = intensity share left after the m/z < 60 cut; ex = label-explained share of the
intensity below the precursor (check4 method of ce_infer_exp/build.py, extended to the adduct's own charge carriers; tolerance = the set's ppm, min 2 mDa); nex = explained peaks.
Layer 2 pass = ex >= 0.6 and nex >= 3 and left60 >= 0.5 and precursor m/z <= 1200. Then eval molecules (eval v4 A + npex B, InChIKey-14) out and <= 8 spectra per structure x adduct.
Source = library x instrument class x adduct; layer 1 compares its median ex with enveda-180 of the same adduct (within 0.15).
  python ms2smiles/label_filter_stats.py <out dir> [set ...]      CPU only."""
import json, sys, collections, numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; B3 = M + '/base3'; out = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
SETS = {'enveda': (B3 + '/part9/extra.jsonl', 10, None), 'p10_a10': (B3 + '/part10/a10/extra.jsonl', 10, B3 + '/part10/a10/missing.parquet'), 'p10_b50': (B3 + '/part10/b50/extra.jsonl', 50, B3 + '/part10/b50/missing.parquet'),
        'p11_npex': (B3 + '/part11/npex/extra.jsonl', 10, B3 + '/part11/npex/missing.parquet'), 'p11_b50': (B3 + '/part11/b50/extra.jsonl', 50, B3 + '/part11/b50/missing.parquet'),
        'p11_a10': (B3 + '/part11/a10_all.jsonl', 10, B3 + '/part11/a10/missing.parquet'), 'p11_rikenO': (B3 + '/part11/rikenO/extra.jsonl', 10, B3 + '/part11/rikenO/missing.parquet')}
PT = Chem.GetPeriodicTable(); H = 1.00782503; P = 1.00727646688
CAR = {'[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M+NH4]+': 18.033823, '[M+Cl]-': 34.969402, '[M+CH2O2-H]-': 44.998201}
PPM = 10


def one(l):
    try:
        d = json.loads(l)
    except Exception:
        return None
    m = Chem.MolFromSmiles(d['smiles']); q = int(d['name'][1:])
    if m is None or not d.get('frags'): return None
    raw = np.array(d['raw'], float); w0 = raw[:, 1] ** 2; k60 = raw[:, 0] >= 60; left = float(w0[k60].sum() / w0.sum()); mz = raw[k60, 0]; w = w0[k60]; k = mz < d['prec'] - 0.5
    if k.sum() == 0: return (q, left, 0.0, 0, int(k60.sum()), float(d['prec']))
    am = np.array([PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in m.GetAtoms()]); n = len(am)
    ms = np.array([sum(am[i] for i in range(n) if (int(f) >> i) & 1) for f in d['frags']]); a = d['adduct']; c = [P if a.endswith('+') else -P] + ([CAR[a]] if a in CAR else [])
    ions = (ms[:, None, None] + np.array(c)[None, :, None] + np.arange(-3, 4)[None, None, :] * H).ravel(); ions.sort(); j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
    e = np.minimum(np.abs(ions[j] - mz), np.abs(ions[j - 1] - mz)) <= np.maximum(mz * PPM * 1e-6, 0.002)
    return (q, left, float(w[e & k].sum() / w[k].sum()), int((e & k).sum()), int(k60.sum()), float(d['prec']))


def icls(s):
    s = str(s).lower()
    return 'timsTOF' if 'tims' in s else 'Orbitrap' if any(x in s for x in ('orbitrap', 'qft', 'exactive', 'hybrid ft')) else 'ion trap' if 'itft' in s or 'trap' in s or 'it' == s[-2:] else 'QTOF' if 'tof' in s else 'QqQ' if 'qq' in s else 'other'


def main():
    global PPM
    meta = pd.read_parquet('work/meta.parquet'); R = []
    for name in (sys.argv[2:] or list(SETS)):
        f, PPM, mi = SETS[name]; L = open(f).readlines()
        with Pool(16) as p:
            r = [x for x in p.imap(one, L, chunksize=2000) if x]
        d = pd.DataFrame(r, columns=['q', 'left60', 'ex', 'nex', 'npk', 'prec']).drop_duplicates('q'); d['set'] = name; d['ppm'] = PPM; d['asked'] = len(pd.read_parquet(mi)) if mi else len(d); R.append(d); print(name, len(L), 'lines', len(d), 'rows', flush=True)
        if mi:
            a = pd.read_parquet(mi); a['lab'] = a.index.isin(d.q); a['lib'] = meta.ingest_lib[a.index].values; a['ic'] = meta.instrument_type[a.index].map(icls).values
            g = a.groupby(['lib', 'ic', 'adduct']).lab.agg(['size', 'mean']); g = g[g['size'] >= 300].round(3); g.to_csv(out / f'labelled_rate_{name}.csv')
    d = pd.concat(R); x = meta.loc[d.q]; d['lib'] = x.ingest_lib.values; d['ic'] = x.instrument_type.map(icls).values; d['adduct'] = x.adduct.values; d['ce'] = x.ce.values; d['si'] = x.struct_idx.values; d['ik'] = x.inchikey14.values
    ev = set()
    for f in ('/base2/test.jsonl', '/ce80_test/test_B_npex.jsonl'):
        for l in open(M + f):
            m = Chem.MolFromSmiles(json.loads(l)['smiles'])
            if m: ev.add(Chem.MolToInchiKey(m)[:14])
    d = d.reset_index(drop=True); d['evm'] = d.ik.isin(ev); d['ceb'] = np.where(d.ce.isna(), 'none', np.where(d.ce < 15, '<15', np.where(d.ce < 30, '15-30', np.where(d.ce < 50, '30-50', '>=50'))))
    d['p2'] = (d.ex >= 0.6) & (d.nex >= 3) & (d.left60 >= 0.5) & (d.prec <= 1200); d = d.sort_values(['p2', 'ex'], ascending=False); d['rank'] = d[d.p2 & ~d.evm].groupby(['si', 'adduct']).cumcount(); d['keep'] = d.p2 & ~d.evm & (d['rank'] < 8)
    d.drop(columns='ik').to_parquet(out / 'rows.parquet')
    ref = d[d.lib == 'enveda-180'].groupby('adduct').ex.median()
    def tab(keys):
        g = d.groupby(keys); t = pd.DataFrame(dict(n=g.size(), mols=g.si.nunique(), ex_med=g.ex.median(), ex_p25=g.ex.quantile(.25), left60_med=g.left60.median(), ex06=g.ex.apply(lambda s: (s >= 0.6).mean()), nex3=g.nex.apply(lambda s: (s >= 3).mean()), left05=g.left60.apply(lambda s: (s >= 0.5).mean()),
                                           mz1200=g.prec.apply(lambda s: (s <= 1200).mean()), pass2=g.p2.mean(), eval_mol=g.evm.mean(), keep=g.keep.sum(), keep_mols=g.apply(lambda s: s.si[s.keep].nunique()))).reset_index()
        t['enveda_ex'] = t.adduct.map(ref); t['d_ex'] = t.ex_med - t.enveda_ex; t['layer1'] = np.where(t.enveda_ex.isna(), 'no ref', np.where(t.d_ex >= -0.15, 'ok', 'fail')); return t.round(3)
    t1 = tab(['lib', 'ic', 'adduct']); t1.to_csv(out / 'by_source.csv', index=False); t2 = tab(['lib', 'ic', 'adduct', 'ceb']); t2.to_csv(out / 'by_source_ce.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400); print(t1[t1.n >= 500].sort_values('n', ascending=False).to_string(index=False))
    print('\ntotal rows', len(d), 'pass layer 2', int(d.p2.sum()), 'keep', int(d.keep.sum()), 'molecules kept', d.si[d.keep].nunique())


if __name__ == '__main__':
    main()
