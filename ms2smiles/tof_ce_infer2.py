"""Fallback CE inference for the "ToF" rows (tof_ce_infer.py: only 1 row has an enveda partner of the same molecule + adduct).
Calibration on enveda-180 single-energy [M+H]+ / [M+Na]+ spectra: per (adduct, precursor m/z bin) the median of
  f = share of sqrt intensity within 0.02 Da of the precursor,  w = intensity-weighted mean fragment m/z / precursor m/z
at 20 / 40 / 60 eV. Each ToF row: effective CE = linear interpolation of its f on the bin's 20-40-60 curve (clipped 10..80; f is monotone in CE).
Library-level summary by GNPS library (from tof_ce_infer.parquet). .venv python: python ms2smiles/tof_ce_infer2.py"""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = Path('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ext_timstof_gnps')
t = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'instrument_type', 'adduct', 'precursor_mz', 'collision_energy_orig']).to_pandas()
AD = ['[M+H]+', '[M+Na]+']
rng = np.random.default_rng(0)
env = np.where((t.ingest_lib.values == 'enveda-180') & t.adduct.isin(AD).values & t.collision_energy_orig.astype(str).isin(['20', '40', '60']).values)[0]
env = np.sort(rng.choice(env, min(len(env), 150000), replace=False))
tof = np.where(t.instrument_type.values == 'ToF')[0]
pk = pq.read_table(ROOT / 'data/train.parquet', columns=['ms2_mzs', 'ms2_normalized_intensities'])
def feats(idx):
    mz = pk.column(0).take(idx).to_pylist(); it = pk.column(1).take(idx).to_pylist(); pm = t.precursor_mz.values[idx]; F = []
    for m, x, p in zip(mz, it, pm):
        m = np.asarray(m, float); x = np.sqrt(np.asarray(x, float)); s = x.sum() or 1.0
        near = np.abs(m - p) < 0.02; fr = x[~near]
        F.append((x[near].sum() / s, (m[~near] * fr).sum() / (fr.sum() or 1.0) / p if fr.size else 1.0))
    return np.array(F)
E = pd.DataFrame(feats(env), columns=['f', 'w']); E['adduct'] = t.adduct.values[env]; E['ce'] = t.collision_energy_orig.astype(str).values[env].astype(int)
BINS = [0, 200, 300, 400, 500, 700, 5000]
E['bin'] = pd.cut(t.precursor_mz.values[env], BINS, labels=False)
cal = E.groupby(['adduct', 'bin', 'ce']).f.median().unstack('ce')
print('enveda calibration: median precursor share f by (adduct, m/z bin) x CE\n', cal.round(3))
T = pd.DataFrame(feats(tof), columns=['f', 'w']); T['row'] = tof; T['adduct'] = t.adduct.values[tof]; T['bin'] = pd.cut(t.precursor_mz.values[tof], BINS, labels=False)
lib = pd.read_parquet(D / 'tof_ce_infer.parquet')[['row', 'lib']]; T = T.merge(lib, on='row')
def eff(r):
    if r.adduct not in AD or (r.adduct, r.bin) not in cal.index: return np.nan
    c = cal.loc[(r.adduct, r.bin)]; xs = np.array([20, 40, 60]); ys = c[xs].values   # f decreases with CE
    if r.f >= ys[0]: s = (ys[0] - ys[1]) / 20 or 1e-3; return max(10.0, 20 - (r.f - ys[0]) / s)
    if r.f <= ys[2]: s = (ys[1] - ys[2]) / 20 or 1e-3; return min(80.0, 60 + (ys[2] - r.f) / s)
    return float(np.interp(-r.f, -ys, xs))
T['ce_eff_f'] = T.apply(eff, axis=1)
calw = E.groupby(['adduct', 'bin', 'ce']).w.median().unstack('ce'); print('enveda calibration: median fragment centroid w (mean fragment m/z / precursor m/z)\n', calw.round(3))
def effw(r):   # w decreases with CE; linear extrapolation outside 20..60, clipped 0..100
    if r.adduct not in AD or (r.adduct, r.bin) not in calw.index: return np.nan
    ys = calw.loc[(r.adduct, r.bin)][[20, 40, 60]].values
    if np.isnan(ys).any(): return np.nan
    if r.w >= ys[1]: return float(np.clip(20 + (ys[0] - r.w) / ((ys[0] - ys[1]) / 20 or 1e-3), 0, 100))
    return float(np.clip(40 + (ys[1] - r.w) / ((ys[1] - ys[2]) / 20 or 1e-3), 0, 100))
T['ce_eff'] = T.apply(effw, axis=1)
Ev = E.copy(); Ev['row'] = -1; Ev['ce_eff'] = Ev.apply(effw, axis=1)
print('sanity: enveda own spectra, w-based CE_eff median by true CE', Ev.groupby('ce').ce_eff.median().round(1).to_dict(), '| IQR', Ev.groupby('ce').ce_eff.quantile(.75).sub(Ev.groupby('ce').ce_eff.quantile(.25)).round(1).to_dict())
T.to_parquet(D / 'tof_ce_infer2.parquet')
# (11-13 user "做") validation: enveda merged spectra "20,40" (and "20,40,60", "40,60", "20,60") through the same w-based estimator
for kind in ['20,40', '20,40,60', '40,60', '20,60']:
    mi = np.where((t.ingest_lib.values == 'enveda-180') & t.adduct.isin(AD).values & (t.collision_energy_orig.astype(str).values == kind))[0]
    if len(mi) > 20000: mi = np.sort(rng.choice(mi, 20000, replace=False))
    M = pd.DataFrame(feats(mi), columns=['f', 'w']); M['adduct'] = t.adduct.values[mi]; M['bin'] = pd.cut(t.precursor_mz.values[mi], BINS, labels=False)
    M['ce_eff'] = M.apply(effw, axis=1)
    for a, g in M[M.ce_eff.notna()].groupby('adduct'):
        print(f'enveda merged {kind:9s} {a:8s} n {len(g):6d} | CE_eff p10/25/50/75/90', g.ce_eff.quantile([.1, .25, .5, .75, .9]).round(1).tolist())
print('\nToF rows', len(T), 'with estimate', int(T.ce_eff.notna().sum()))
for (l, a), g in T[T.ce_eff.notna()].groupby(['lib', 'adduct']):
    q = g.ce_eff.quantile([.1, .25, .5, .75, .9]).round(1).tolist()
    print(f'{l:8s} {a:8s} n {len(g):6d} | f median {g.f.median():.3f} | CE_eff p10/25/50/75/90 {q}')
for b, g in T[(T.adduct == '[M+H]+') & T.ce_eff.notna()].groupby('bin'):
    print(f'[M+H]+ bin {BINS[int(b)]}-{BINS[int(b)+1]} n {len(g):5d} CE_eff median {g.ce_eff.median():.1f} | enveda f20/40/60 {cal.loc[("[M+H]+", b)].round(3).tolist()} | ToF f {g.f.median():.3f}')
