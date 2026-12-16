"""(12-07 user "改": e2e-alone rule 18) Pure library cosine search = the e2e-alone FALLBACK submission, written first, before e2e starts.
Per test molecule: train.parquet rows (same ion mode) within 10 ppm of the molecule's median neutral mass, scored by the verbatim apex-extlib
sqrt cosine (lib_overlay.cosine, 0.015 Da, one-to-one), structure score = max over query x library spectra; ranked by score, then padded to 25
with the structures nearest in neutral mass (whole library, same ion mode first). numpy / pyarrow only (no RDKit), identity = inchikey14.
  python lib_cosine_fallback.py --test TEST --train TRAIN --out submission.csv"""
import argparse, collections, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

AD = {'[M+H]+': -1.007276, '[M+NH4]+': -18.033823, '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M-H2O+H]+': -1.007276 + 18.010565,
      '[M+H-H2O]+': -1.007276 + 18.010565, '[M-2H2O+H]+': -1.007276 + 36.02113, '[M+H-2H2O]+': -1.007276 + 36.02113, '[M]+': 0.000549,
      '[M-H]-': 1.007276, '[M-H2O-H]-': 1.007276 + 18.010565, '[M-H-H2O]-': 1.007276 + 18.010565, '[M+CH2O2-H]-': 1.007276 - 46.005479,
      '[M+HCOO]-': 1.007276 - 46.005479, '[M+Cl]-': -34.969402, '[M+CH3COO]-': 1.007276 - 60.021129, '[M+C2H4O2-H]-': 1.007276 - 60.021129, '[M]-': -0.000549}


def nmass(prec, adduct):
    a = AD.get(str(adduct)); return float(prec) + a if a is not None else np.nan


def cosine(qm, qi, rm, ri, tol=0.015):   # verbatim apex-extlib calc_cosine (= lib_overlay.cosine)
    if len(qm) == 0 or len(rm) == 0: return 0.0
    qa, ra = np.sqrt(qi), np.sqrt(ri); qa = qa / (np.linalg.norm(qa) + 1e-12); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left'); j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs: return 0.0
    pairs.sort(reverse=True); ui, uj, s = set(), set(), 0.0
    for p, i, j in pairs:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += p
    return float(s)


def clean(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float); ok = (mz > 0) & (it > 0) & (mz <= prec + 0.5); o = np.argsort(mz[ok])
    return mz[ok][o], it[ok][o]


def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'train', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--ppm', type=float, default=10.0); ap.add_argument('--top', type=int, default=25)
    a = ap.parse_args(); t0 = time.time()
    te = pq.read_table(a.test).to_pandas(); ids = list(dict.fromkeys(te.molecule_id.astype(str)))
    Q = collections.defaultdict(list); NM = collections.defaultdict(list); MODE = {}
    for r in te.itertuples(index=False):
        m = str(r.molecule_id); mode = str(r.ionization_mode).lower()[:3]; nm = nmass(r.precursor_mz, r.adduct)
        Q[m].append((mode,) + clean(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz)))
        if np.isfinite(nm): NM[m].append(nm)
        MODE.setdefault(m, set()).add(mode)
    tg = {m: float(np.median(v)) for m, v in NM.items() if v}
    L = pq.read_table(a.train, columns=['inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode']).to_pandas()
    L['nm'] = [nmass(p, ad) for p, ad in zip(L.precursor_mz.values, L.adduct.values)]; L['row'] = np.arange(len(L))
    L['mode'] = L.ionization_mode.astype(str).str.lower().str[:3]; L = L[np.isfinite(L.nm.values) & L.normalized_smiles.notna()].sort_values('nm')
    nmv = L.nm.values; keep = np.zeros(len(L), bool); f = a.ppm * 1e-6
    for x in tg.values(): keep[np.searchsorted(nmv, x * (1 - f)):np.searchsorted(nmv, x * (1 + f), 'right')] = True
    W = L[keep]; WS = [None] * len(W); pos = {r: k for k, r in enumerate(W.row.values)}; pf = pq.ParquetFile(a.train); r0 = 0
    for g in range(pf.num_row_groups):   # peaks only from the row groups holding window rows (low memory)
        n = pf.metadata.row_group(g).num_rows; need = [r for r in range(r0, r0 + n) if r in pos] if n < 5_000_000 else []
        if need:
            pk = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities']).take([r - r0 for r in need]).to_pydict()
            for r, mz, it in zip(need, pk['ms2_mzs'], pk['ms2_normalized_intensities']): WS[pos[r]] = clean(mz, it, W.precursor_mz.values[pos[r]])
        r0 += n
    assert r0 == pf.metadata.num_rows and all(w is not None for w in WS)
    wnm, wik, wmode = W.nm.values, W.inchikey14.values, W['mode'].values
    # nearest-mass padding pool: one row per (ik14, mode), sorted by neutral mass
    U = L.drop_duplicates(['inchikey14', 'mode']); unm, uik, umode, usmi = U.nm.values, U.inchikey14.values, U['mode'].values, U.normalized_smiles.values
    SMI = dict(zip(L.inchikey14.values, L.normalized_smiles.values)); out, n_hit = [], 0
    for m in ids:
        best = {}
        if m in tg:
            x = tg[m]; lo, hi = np.searchsorted(wnm, x * (1 - f)), np.searchsorted(wnm, x * (1 + f), 'right')
            for j in range(lo, hi):
                for mode, qm, qi in Q[m]:
                    if mode != wmode[j]: continue
                    s = cosine(qm, qi, *WS[j])
                    if s > best.get(wik[j], -1.0): best[wik[j]] = s
        n_hit += bool(best); lst = [k for k, _ in sorted(best.items(), key=lambda kv: -kv[1])][:a.top]
        if len(lst) < a.top and m in tg:   # pad: nearest neutral mass, same ion mode first
            x = tg[m]; c = np.searchsorted(unm, x); lo, hi = max(0, c - 400), min(len(unm), c + 400); o = np.argsort(np.abs(unm[lo:hi] - x)) + lo
            for same in (True, False):
                for j in o:
                    if len(lst) >= a.top: break
                    if (umode[j] in MODE[m]) == same and uik[j] not in lst: lst.append(uik[j])
        out.append(';'.join(SMI[k] for k in lst) if lst else 'C')
    pd.DataFrame({'molecule_id': ids, 'smiles': out}).to_csv(a.out, index=False)
    print(f'library cosine fallback: {len(ids)} molecules, {n_hit} with mass-matched library spectra, {len(W):,} library rows in windows, '
          f'{time.time() - t0:.0f}s -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
