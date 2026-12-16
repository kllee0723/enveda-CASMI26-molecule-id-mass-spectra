"""Candidate features for the learned ranker, shared by inference (infer.py); mirrors ranker_data.process.

FEATURES is the column order the ranker was trained with (train_ranker.py).
"""
import re
from functools import lru_cache
import numpy as np, pandas as pd

FEATURES = ['fp_cos', 'fp_z', 'fp_rank', 'fp_gap', 'lsid', 'lpmid', 'lsyn', 'pop', 'pop_rank', 'np_bits', 'src_lib',
            'heavy', 'rings', 'mass_err_ppm', 'n_cand', 'formula_count', 'lib_ent', 'lib_cos', 'has_lib',
            'frag_expl', 'frag_expl_gap', 'n_query']
ELEM_MASS = {'C': 12.0, 'H': 1.00782503, 'N': 14.0030740, 'O': 15.9949146, 'P': 30.9737620, 'S': 31.9720707,
             'F': 18.9984032, 'Cl': 34.9688527, 'Br': 78.9183371, 'I': 126.904473}
PROTON = 1.007276
MAX_SUBFORMULAS = 3_000_000
FLOOR = 0.01


def parse_formula(f):
    counts = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


@lru_cache(maxsize=512)  # a large formula's table can be tens of MB; a bigger cache exhausted RAM
def subformula_masses(formula):
    """Sorted neutral masses of all subformulas (None if the formula has other elements or too many)."""
    c = parse_formula(formula)
    if not c or any(e not in ELEM_MASS for e in c):
        return None
    els = list(c)
    if np.prod([c[e] + 1 for e in els], dtype=float) > MAX_SUBFORMULAS:
        return None
    m = np.zeros(1)
    for e in els:
        m = (m[:, None] + np.arange(c[e] + 1) * ELEM_MASS[e]).ravel()
    return np.sort(m)


def explained_fraction(formula, mz, it, positive, tol_da=0.005, tol_ppm=10.0):
    """Intensity share of fragment peaks matching a protonated/deprotonated subformula of `formula`."""
    sub = subformula_masses(formula)
    if sub is None or not len(mz):
        return np.nan
    neutral = mz - PROTON if positive else mz + PROTON
    tol = np.maximum(tol_da, neutral * tol_ppm * 1e-6)
    i = np.searchsorted(sub, neutral)
    d = np.minimum(np.abs(sub[np.clip(i, 0, len(sub) - 1)] - neutral), np.abs(sub[np.clip(i - 1, 0, len(sub) - 1)] - neutral))
    return float(it[d <= tol].sum() / it.sum())


def rank_desc(x):
    return np.argsort(np.argsort(-x, kind='stable'), kind='stable') + 1


def query_peaks(indptr, mz, it, rows, m):
    """Merged fragment peaks of a molecule's spectra: >= FLOOR, below the precursor, sqrt intensity."""
    pm = np.concatenate([mz[indptr[r]:indptr[r + 1]] for r in rows])
    pi = np.concatenate([it[indptr[r]:indptr[r + 1]] for r in rows])
    keep = (pi >= FLOOR) & (pm < m - 0.5)
    return pm[keep], np.sqrt(pi[keep])


def candidate_features(c, m, mz, it, positive, n_query):
    """c: dict of per-candidate arrays (fp_cos, lsid, lpmid, lsyn, np_bits, src_lib, formula, heavy, rings,
    cand_mass, lib_ent, lib_cos, has_lib) -> DataFrame with FEATURES."""
    cos = np.asarray(c['fp_cos'], float)
    d = pd.DataFrame({k: c[k] for k in ('fp_cos', 'lsid', 'lpmid', 'lsyn', 'np_bits', 'src_lib', 'formula', 'heavy',
                                        'rings', 'lib_ent', 'lib_cos', 'has_lib')})
    d['pop'] = d.lsid + d.lpmid
    d['mass_err_ppm'] = (np.asarray(c['cand_mass']) - m) / m * 1e6
    d['fp_z'] = (cos - cos.mean()) / (cos.std() + 1e-9) if len(cos) > 1 else 0.0
    d['fp_rank'] = rank_desc(cos)
    d['pop_rank'] = rank_desc(d['pop'].values)
    d['fp_gap'] = cos.max() - cos
    d['n_cand'] = len(d)
    d['formula_count'] = d.groupby('formula').formula.transform('size')
    ef = {f: explained_fraction(f, mz, it, positive) for f in d.formula.unique()}
    d['frag_expl'] = d.formula.map(ef).astype(np.float32)
    d['frag_expl_gap'] = d.frag_expl.max() - d.frag_expl
    d['n_query'] = n_query
    return d
