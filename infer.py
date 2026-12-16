"""Inference: test.parquet -> submission.csv.

For each molecule: predict a Morgan fingerprint from all of its spectra (FPNet); collect candidates within ±ppm
of the measured neutral mass from the pool (train + COCONUT) and, with --prior, from the PubChem tier (best-
documented rows of the window); rank them by z(fingerprint cosine) + prior_w * pop + pool_bonus * [in pool];
search the spectral library with entropy similarity and put pool candidates whose library score >= tau first.
When fewer than 25 candidates are found, the pool window is widened step by step.

Needs numpy, scipy, pandas, pyarrow and torch; RDKit only for the PubChem tier (pubchem.py).
Usage: python infer.py --assets <dir> --test test.parquet --out submission.csv [--prior <popularity-prior dir>]
"""
import argparse, json, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from pathlib import Path

from spectra import top_peaks, SpectrumMatrix, library_scores
from train_fp import FPNet, PeakBatcher, meta_features, neutral_mass, predict, PROTON

TOP_N = 25
WIDEN_PPM = (20.0, 50.0, 200.0, 1000.0)
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


class PackedPool:
    """Candidate structures sorted by exact mass, fingerprints kept bit-packed, documentation prior per row."""

    def __init__(self, path):
        z = np.load(path)
        self.ik, self.mass, self.fp = z['ik'], z['mass'], z['fp']
        self.pop = z['pop'] if 'pop' in z.files else np.zeros(len(self.mass), np.float32)
        self.norm = np.concatenate([np.sqrt(POPCOUNT[self.fp[i:i + 100_000]].sum(1))
                                    for i in range(0, len(self.fp), 100_000)])

    def window(self, m, ppm):
        lo, hi = np.searchsorted(self.mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        return int(lo), int(hi)

    def fp_scores(self, lo, hi, p):
        bits = np.unpackbits(self.fp[lo:hi], axis=1).astype(np.float32)
        return (bits @ p) / (np.linalg.norm(p) * self.norm[lo:hi] + 1e-9)


def cosine_packed(fp, p):
    bits = np.unpackbits(fp, axis=1).astype(np.float32)
    return (bits @ p) / (np.linalg.norm(p) * np.sqrt(bits.sum(1)) + 1e-9)


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9) if len(x) > 1 else np.zeros_like(x)


def load_test(path):
    t = pq.read_table(path)
    meta = t.drop(['ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    meta['ce'] = meta.collision_energy_ev.map(lambda a: float(np.mean(a)) if a is not None and len(a) else np.nan)
    indptr, mz, it = top_peaks(t['ms2_mzs'], t['ms2_normalized_intensities'], meta.precursor_mz.values.astype(np.float64))
    return meta, {'indptr': indptr, 'mz': mz, 'intensity': it}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--prior', default=None, help='popularity-prior dataset dir; enables PubChem tier candidates')
    ap.add_argument('--debug_out', default=None, help='optional parquet with predicted inchikey14 lists')
    args = ap.parse_args()
    t_start = time.time()
    A = Path(args.assets)
    mcfg = json.loads((A / 'model.json').read_text())
    icfg = json.loads((A / 'config.json').read_text())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    # test spectra, grouped by molecule
    meta, peaks = load_test(args.test)
    M = meta_features(meta)
    assert M.shape[1] == mcfg['n_meta'], (M.shape, mcfg)
    mol_codes, mol_ids = pd.factorize(meta.molecule_id)
    rows = np.argsort(mol_codes, kind='stable')
    gid = mol_codes[rows]
    print(f'test: {len(meta):,} spectra, {len(mol_ids):,} molecules | device {dev}', flush=True)

    # fingerprint prediction (spectra of a molecule pooled inside the model)
    model = FPNet(mcfg['n_meta'], mcfg['n_out'], mcfg['res'], mcfg['nl'], mcfg['hidden']).to(dev)
    model.load_state_dict({k: v.float() for k, v in torch.load(A / 'model.pt', map_location='cpu').items()})
    batcher = PeakBatcher(peaks, meta.precursor_mz.values)
    if mcfg['set_size'] > 1:
        prob = predict(model, batcher, M, rows, gid, dev)
    else:
        sp_prob = predict(model, batcher, M, rows, np.arange(len(rows)), dev)
        prob = np.zeros((len(mol_ids), sp_prob.shape[1]), np.float32)
        np.add.at(prob, gid, sp_prob)
        prob /= np.bincount(gid)[:, None]
    del model
    if dev == 'cuda':
        torch.cuda.empty_cache()

    # neutral mass per molecule (median over spectra); unknown adducts fall back to [M+H]+ / [M-H]-
    nm_row = neutral_mass(meta.precursor_mz.values, meta.adduct.values)
    fallback = meta.precursor_mz.values - np.where(meta.ionization_mode.eq('negative'), -PROTON, PROTON)
    nm_row = np.where(np.isnan(nm_row), fallback, nm_row)
    nmass = pd.Series(nm_row).groupby(mol_codes).median().values
    ppm, tau, sim = icfg['ppm'], icfg['tau'], icfg['sim']
    prior_w, pool_bonus = icfg.get('prior_w', 0.0), icfg.get('pool_bonus', 0.0)
    use_ranker = bool(icfg.get('ranker')) and bool(args.prior)

    # PubChem tier candidates (RDKit fingerprints, computed in parallel)
    tiers = None
    if args.prior:
        from multiprocessing import Pool as MPPool
        from pubchem import window_job
        t0 = time.time()
        jobs = [(args.prior, float(m), ppm, icfg.get('tier_top', 3000), use_ranker) for m in nmass]
        with MPPool(max(1, min(8, os.cpu_count() or 1))) as mp:
            tiers = mp.map(window_job, jobs, chunksize=2)
        n_t = [len(t['ik']) if isinstance(t, dict) else len(t[0]) for t in tiers]
        print(f'PubChem tier: median {np.median(n_t):.0f} candidates per molecule ({time.time() - t0:.0f}s)', flush=True)

    # candidate pool and spectral library
    pool = PackedPool(A / 'pool.npz')
    smiles = pd.read_parquet(A / 'pool_smiles.parquet').smiles.values
    lz = np.load(A / 'library.npz')
    lib_mass, lib_pidx = lz['nmass'], lz['pidx']
    lib = SpectrumMatrix({'indptr': lz['indptr'], 'mz': lz['mz'], 'intensity': lz['intensity']}, icfg['lib_floor'])
    lib_mats = lib.build(np.arange(len(lib_mass)))
    test_sm = SpectrumMatrix(peaks, icfg['lib_floor'])
    rows_of = pd.Series(np.arange(len(meta))).groupby(mol_codes).apply(np.asarray)
    print(f'pool {len(pool.mass):,} structures | library {len(lib_mass):,} spectra | setup {time.time() - t_start:.0f}s', flush=True)
    if use_ranker:
        import lightgbm as lgb
        from features import FEATURES, candidate_features, query_peaks
        booster = lgb.Booster(model_file=str(A / icfg['ranker']))
        pf = np.load(A / 'pool_feats.npz')
        pool_formula = pd.read_parquet(A / 'pool_smiles.parquet').formula.values
        positive = meta.ionization_mode.eq('positive').values

    def widen(picks_ik, picks_smi, p, m):
        """Fill a short list from wider pool windows, ordered by fingerprint cosine."""
        for wppm in WIDEN_PPM:
            if len(picks_ik) >= TOP_N:
                break
            wlo, whi = pool.window(m, wppm)
            s = pool.fp_scores(wlo, whi, p)
            for j in wlo + np.argsort(-s, kind='stable'):
                if pool.ik[j] not in picks_ik:
                    picks_ik.append(pool.ik[j]); picks_smi.append(smiles[j])
                if len(picks_ik) >= TOP_N:
                    break
        return picks_ik, picks_smi

    def rank_with_model(i, p, m):
        """v3: pool + tier candidates scored by the LightGBM ranker, library gate in front."""
        lo, hi = pool.window(m, ppm)
        lib_ent, lib_cos = np.zeros(hi - lo), np.zeros(hi - lo)
        llo, lhi = np.searchsorted(lib_mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        if lhi > llo:
            best = library_scores(test_sm.build(rows_of[i]), lib_mats, llo, lhi)
            for arr, key in ((lib_ent, 'ent_m3'), (lib_cos, 'cos')):
                per = pd.Series(best[key]).groupby(lib_pidx[llo:lhi]).max()
                idx = per.index.values - lo
                ok = (idx >= 0) & (idx < hi - lo)
                arr[idx[ok]] = per.values[ok]
        t = tiers[i]
        new = ~np.isin(t['ik'], pool.ik[lo:hi])
        n_t = int(new.sum())
        c = {'fp_cos': np.r_[pool.fp_scores(lo, hi, p), cosine_packed(t['fp'][new], p)],
             'cand_mass': np.r_[pool.mass[lo:hi], t['mass'][new]],
             'formula': np.r_[pool_formula[lo:hi], t['formula'][new]],
             'lib_ent': np.r_[lib_ent, np.zeros(n_t)], 'lib_cos': np.r_[lib_cos, np.zeros(n_t)],
             'has_lib': np.r_[pf['has_lib'][lo:hi], np.zeros(n_t, np.int8)]}
        for k in ('lsid', 'lpmid', 'lsyn', 'np_bits', 'src_lib', 'heavy', 'rings'):
            c[k] = np.r_[pf[k][lo:hi], t[k][new]]
        ik = np.r_[pool.ik[lo:hi].astype(object), t['ik'][new]]
        smi = np.r_[smiles[lo:hi], t['smiles'][new]]
        picks_ik, picks_smi = [], []
        if len(ik):
            rows = rows_of[i]
            mz, it = query_peaks(peaks['indptr'], peaks['mz'], peaks['intensity'], rows, m)
            d = candidate_features(c, m, mz, it, positive[rows].mean() >= 0.5, len(rows))
            s = booster.predict(d[FEATURES])
            s = (s - s.min()) / (s.max() - s.min() + 1e-12)
            key = np.where(c['lib_ent'] >= tau, 10 + c['lib_ent'], s)
            for j in np.argsort(-key, kind='stable'):
                if ik[j] not in picks_ik:
                    picks_ik.append(ik[j]); picks_smi.append(smi[j])
                if len(picks_ik) >= TOP_N:
                    break
        return widen(picks_ik, picks_smi, p, m)

    out_smiles, out_ik = [], []
    for i, (p, m) in enumerate(zip(prob, nmass)):
        if use_ranker:
            picks_ik, picks_smi = rank_with_model(i, p, m)
            out_smiles.append(';'.join(picks_smi) if picks_smi else 'C')
            out_ik.append(';'.join(picks_ik))
            continue
        lo, hi = pool.window(m, ppm)
        cos = pool.fp_scores(lo, hi, p)
        pop = pool.pop[lo:hi].astype(np.float32)
        ik, smi = pool.ik[lo:hi].astype(object), smiles[lo:hi]
        lib_score = np.zeros(hi - lo)
        llo, lhi = np.searchsorted(lib_mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        if lhi > llo:
            best = library_scores(test_sm.build(rows_of[i]), lib_mats, llo, lhi)[sim]
            per = pd.Series(best).groupby(lib_pidx[llo:lhi]).max()
            idx = per.index.values - lo
            ok = (idx >= 0) & (idx < hi - lo)
            lib_score[idx[ok]] = per.values[ok]
        in_pool = np.ones(hi - lo, np.float32)
        if tiers is not None:
            t_ik, t_smi, t_pop, t_fp = tiers[i]
            new = ~np.isin(t_ik, ik)
            if new.any():
                cos = np.r_[cos, cosine_packed(t_fp[new], p)]
                pop = np.r_[pop, t_pop[new]]
                ik, smi = np.r_[ik, t_ik[new]], np.r_[smi, t_smi[new]]
                lib_score = np.r_[lib_score, np.zeros(new.sum())]
                in_pool = np.r_[in_pool, np.zeros(new.sum(), np.float32)]
        fused = zscore(cos) + prior_w * pop + pool_bonus * in_pool
        key = (lib_score >= tau) * (10 + lib_score) + fused
        order = np.argsort(-key, kind='stable')
        picks_ik, picks_smi = [], []
        for j in order:
            if ik[j] not in picks_ik:
                picks_ik.append(ik[j]); picks_smi.append(smi[j])
            if len(picks_ik) >= TOP_N:
                break
        # widen the pool window when the candidate list is short
        for wppm in WIDEN_PPM:
            if len(picks_ik) >= TOP_N:
                break
            wlo, whi = pool.window(m, wppm)
            s = pool.fp_scores(wlo, whi, p)
            for j in wlo + np.argsort(-s, kind='stable'):
                if pool.ik[j] not in picks_ik:
                    picks_ik.append(pool.ik[j]); picks_smi.append(smiles[j])
                if len(picks_ik) >= TOP_N:
                    break
        out_smiles.append(';'.join(picks_smi) if picks_smi else 'C')
        out_ik.append(';'.join(picks_ik))

    sub = pd.DataFrame({'molecule_id': mol_ids, 'smiles': out_smiles})
    sub.to_csv(args.out, index=False)
    if args.debug_out:
        pd.DataFrame({'molecule_id': mol_ids, 'ik': out_ik, 'nmass': nmass}).to_parquet(args.debug_out)
    print(f'wrote {args.out}: {len(sub)} molecules, total {time.time() - t_start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
