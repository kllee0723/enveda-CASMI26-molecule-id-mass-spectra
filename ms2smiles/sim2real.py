"""Sim -> real timsTOF mapping: a per-peak LightGBM that predicts, for every ICEBERG peak, the sqrt intensity of the
matching real enveda-180 peak (0.01 Da; 0 if none), from the pairs of sim2real_pairs.py. Evaluated on fold-0
molecules by the sqrt-intensity cosine to the real spectrum: raw simulation, the current heuristic
(build_sim_rows.pick_peaks) and the mapped spectrum; the ceiling is the share of the real spectrum that any simulated
peak matches (missing fragments cannot be added by reweighting).
  python ms2smiles/sim2real.py          -> work/ms2smiles/sim2real_lgb.txt
"""
import pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.01
FEATURES = ['mz', 'mz_rel', 'nl', 'log_nl', 'it', 'log_it', 'rank', 'rank_rel', 'n_peaks', 'ce', 'p', 'mz_defect',
            'nl_defect', 'is_prec', 'cum_above', 'local_rank']


def features(sim, p, ce):
    """(n_peaks, len(FEATURES)) for one simulated spectrum (columns of sim: m/z, normalised intensity)."""
    mz, it = sim[:, 0], sim[:, 1]
    n = len(mz)
    order = np.argsort(-it)
    rank = np.empty(n); rank[order] = np.arange(n)
    nl = np.clip(p - mz, 0, None)
    cum = np.empty(n); cum[order] = (np.cumsum(it[order]) - it[order]) / it.sum()
    local = np.array([(it[np.abs(mz - x) < 15] > y).sum() for x, y in zip(mz, it)])  # rank within +-15 Da
    return np.column_stack([mz, mz / p, nl, np.log1p(nl), it, np.log(it), rank, rank / max(n - 1, 1), np.full(n, n),
                            np.full(n, ce), np.full(n, p), mz - np.round(mz), nl - np.round(nl),
                            (np.abs(mz - p) < TOL).astype(float), cum, local])


def match(sim_mz, real_mz, real_it):
    """Real intensity matched to each simulated peak (nearest within TOL, else 0)."""
    o = np.argsort(real_mz)
    rm, ri = real_mz[o], real_it[o]
    j = np.clip(np.searchsorted(rm, sim_mz), 1, len(rm) - 1)
    near = np.where(np.abs(rm[j - 1] - sim_mz) <= np.abs(rm[j] - sim_mz), j - 1, j)
    return np.where(np.abs(rm[near] - sim_mz) <= TOL, ri[near], 0.0)


def cosine(mz1, it1, mz2, it2):
    """sqrt-intensity cosine with greedy one-to-one matching within TOL."""
    if not len(mz1) or not len(mz2) or it1.max() <= 0 or it2.max() <= 0:
        return 0.0
    a, b = np.sqrt(it1 / it1.max()), np.sqrt(np.clip(it2, 0, None) / it2.max())
    d = np.abs(mz1[:, None] - mz2[None, :])
    ii, jj = np.nonzero(d <= TOL)
    dot, u1, u2 = 0.0, set(), set()
    for k in np.argsort(d[ii, jj]):
        i, j = ii[k], jj[k]
        if i not in u1 and j not in u2:
            u1.add(i); u2.add(j); dot += a[i] * b[j]
    return float(dot / (np.linalg.norm(a) * np.linalg.norm(b)))


def ceiling(sim_mz, real_mz, real_it):
    """Upper bound of the cosine reachable by reweighting simulated peaks: ||matched real|| / ||real||."""
    a = np.sqrt(real_it / real_it.max())
    hit = np.array([np.any(np.abs(sim_mz - x) <= TOL) for x in real_mz])
    return float(np.linalg.norm(a[hit]) / np.linalg.norm(a))


def main():
    import lightgbm as lgb
    sys.path.insert(0, str(ROOT / 'ms2smiles'))
    import build_sim_rows as B
    rows = pickle.load(open(ROOT / 'work/ms2smiles/sim2real_pairs.pkl', 'rb'))
    tr = [r for r in rows if r['split'] == 'train']
    ev = [r for r in rows if r['split'] == 'eval']
    X = np.vstack([features(r['sim'], r['p'], r['ce']) for r in tr])
    y = np.concatenate([np.sqrt(match(r['sim'][:, 0], r['real_mz'], r['real_it'])) for r in tr])
    print(f'{len(tr):,} train spectra, {len(X):,} peaks, {np.mean(y > 0):.1%} matched; {len(ev):,} eval spectra', flush=True)
    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    model.fit(X, y)
    model.booster_.save_model(str(ROOT / 'work/ms2smiles/sim2real_lgb.txt'))
    imp = sorted(zip(model.feature_importances_, FEATURES), reverse=True)
    print('feature importance:', ', '.join(f'{f} {v}' for v, f in imp[:8]), flush=True)

    B.COUNTS.update(B.real_peak_counts(str(ROOT / 'work/ms2smiles/train_fold0_v2.jsonl')))
    rng = np.random.default_rng(0)
    res = {k: [] for k in ('ceiling', 'raw', 'heuristic', 'mapped', 'mapped_top')}
    for r in ev:
        sim, rm, ri = r['sim'], r['real_mz'], r['real_it']
        res['ceiling'].append(ceiling(sim[:, 0], rm, ri))
        res['raw'].append(cosine(rm, ri, sim[:, 0], sim[:, 1]))
        pk = B.pick_peaks(sim.copy(), r['p'], '[M+H]+', r['ce'], rng)
        pk = np.array(pk if pk else [[0.0, 0.0]], float)
        res['heuristic'].append(cosine(rm, ri, pk[:, 0] - B.SHIFT, pk[:, 1]))
        q = np.clip(model.predict(features(sim, r['p'], r['ce'])), 0, None) ** 2
        res['mapped'].append(cosine(rm, ri, sim[:, 0], q))
        top = np.argsort(-q)[:int(rng.choice(B.COUNTS[('[M+H]+', min(B.REAL_CES, key=lambda c: abs(c - r['ce'])))]))]
        res['mapped_top'].append(cosine(rm, ri, sim[top, 0], q[top]))
    for k, v in res.items():
        print(f'{k:11s} mean cosine {np.mean(v):.3f}  median {np.median(v):.3f}')


if __name__ == '__main__':
    main()
