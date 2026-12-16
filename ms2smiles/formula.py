"""Molecular-formula prediction from the neutral mass and fragment peaks (needed when no candidate list exists).

Candidates: every C/N/O/S/P/F/Cl/Br/I combination within ±ppm of the neutral mass, H solved from the remaining
mass; filtered by integer non-negative ring-plus-double-bond equivalents and element-ratio rules (after the
Seven Golden Rules). Score: share of fragment intensity explained by subformulas of the candidate
(features.explained_fraction) + w_prior * ln(1 + count of the formula among COCONUT and train structures).

Run directly to measure top-1/top-3 accuracy on an evaluation file of build_data.py prompts:
  python ms2smiles/formula.py work/ms2smiles/val_eval_fold0.jsonl
"""
import argparse, itertools, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import ELEM_MASS, MAX_SUBFORMULAS, PROTON, subformula_masses

H = ELEM_MASS['H']
HEAVY = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
MAX = {'C': 90, 'N': 10, 'O': 30, 'S': 4, 'P': 2, 'F': 6, 'Cl': 4, 'Br': 2, 'I': 1}
VALENCE = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'H': 1}
SPEC_RE = re.compile(r'<spec>(.*?)</spec>', re.DOTALL)
MASS_RE = re.compile(r'Neutral monoisotopic mass: ([\d.]+) Da \((\w+) mode\)')


def parse_formula(f):
    """'C10H12O3' -> {'C': 10, 'H': 12, 'O': 3}"""
    return {e: int(n) if n else 1 for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f)}


def formula_string(c):
    order = ['C', 'H'] + sorted(e for e in c if e not in ('C', 'H'))
    return ''.join(f'{e}{c[e] if c[e] > 1 else ""}' for e in order if c.get(e, 0) > 0)


def enumerate_formulas(m, ppm=5.0):
    """All formulas within ±ppm of neutral mass m passing RDBE and element-ratio rules -> list of dicts.
    The C/N/O grid is vectorised, the other elements looped over: the full 9-element grid takes ~5 GB of float64
    temporaries per call, which got formula workers OOM-killed on Kaggle (the Pool then waited forever). Same masses
    (same addition order) and output order as the full grid."""
    cno = np.meshgrid(*[np.arange(MAX[e] + 1) for e in HEAVY[:3]], indexing='ij', sparse=True)
    cno_mass = sum(g * ELEM_MASS[e] for g, e in zip(cno, HEAVY[:3]))
    tol = m * ppm * 1e-6
    hits = []
    for other in itertools.product(*[range(MAX[e] + 1) for e in HEAVY[3:]]):
        if sum(n * ELEM_MASS[e] for n, e in zip(other, HEAVY[3:])) > m + tol:
            continue
        heavy_mass = cno_mass
        for n, e in zip(other, HEAVY[3:]):
            heavy_mass = heavy_mass + n * ELEM_MASS[e]
        rest = m - heavy_mass
        h = np.rint(rest / H)
        ok = (h >= 0) & (np.abs(rest - h * H) <= tol)
        hits += [(*ix, *other, int(h[tuple(ix)])) for ix in np.argwhere(ok)]
    out = []
    for ix in sorted(hits):
        c = {e: int(ix[i]) for i, e in enumerate(HEAVY)}
        c['H'] = ix[-1]
        if c['C'] == 0:
            continue
        x = c['F'] + c['Cl'] + c['Br'] + c['I']
        rdbe2 = 2 * c['C'] + 2 + c['N'] + c['P'] - c['H'] - x  # 2 * RDBE
        if rdbe2 < 0 or rdbe2 % 2:
            continue
        if not (0.2 <= c['H'] / c['C'] <= 3.1) or c['N'] / c['C'] > 1.3 or c['O'] / c['C'] > 1.2 \
                or c['P'] / c['C'] > 0.3 or c['S'] / c['C'] > 0.8 or (c['F'] + c['Cl'] + c['Br'] + c['I']) / c['C'] > 1.0:
            continue
        # SENIOR: sum of valences even and at least 2 * (atoms - 1)
        n_atoms = sum(c.values())
        val = sum(VALENCE[e] * n for e, n in c.items())
        if val % 2 or val < 2 * (n_atoms - 1):
            continue
        out.append({k: v for k, v in c.items() if v})
    return out


def _explained(formula, mz, it, positive, tol_da=0.005, tol_ppm=10.0):
    """features.explained_fraction without its lru_cache of subformula tables."""
    sub = subformula_masses.__wrapped__(formula)
    if sub is None or not len(mz):
        return np.nan
    neutral = mz - PROTON if positive else mz + PROTON
    tol = np.maximum(tol_da, neutral * tol_ppm * 1e-6)
    i = np.searchsorted(sub, neutral)
    d = np.minimum(np.abs(sub[np.clip(i, 0, len(sub) - 1)] - neutral), np.abs(sub[np.clip(i - 1, 0, len(sub) - 1)] - neutral))
    return float(it[d <= tol].sum() / it.sum())


class FormulaPredictor:
    """Score = explained fraction + w_prior * ln(1 + prior count) + w_iso * isotope log-likelihood (isotope.py;
    0 when the spectra show no precursor + M+1 pair)."""

    def __init__(self, prior_counts=None, w_prior=0.1, ppm=5.0, w_iso=0.0, iso=None, budget=2e8):
        self.prior = prior_counts or Counter()
        self.w_prior, self.ppm, self.w_iso = w_prior, ppm, w_iso
        self.iso = iso
        self.budget = budget  # subformula masses per molecule (~1-2 s)

    def candidates(self, m, mz, it, positive, iso_obs=None):
        """(formula, explained fraction, ln(1 + prior count), isotope log-likelihood) for every candidate of mass m."""
        # a wider window only when the normal one has no candidate at all: on eval v4, 7 ppm for every molecule costs tims top-1 0.815 -> 0.743
        cs = enumerate_formulas(m, self.ppm) or enumerate_formulas(m, 2 * self.ppm)
        # explained fraction: one table of all subformula masses per candidate (features.subformula_masses, up to 3M
        # masses each). Its total size explodes with mass (~7e7 at 740 Da, 1.7e10 at 950 Da: hours of CPU, and the
        # lru_cache grew to ~12 GB, OOM-killing the Kaggle formula workers). So tables are built uncached, candidates
        # in order of prior count, while the per-molecule budget lasts; the rest score 0 like the > 3M ones.
        fs = [formula_string(c) for c in cs]
        size = [float(np.prod([n + 1 for n in c.values()])) for c in cs]
        # Formulas never seen (prior 0) are scored all or none: a partial fill favoured odd small-table ones (Br2Cl4...).
        ok = [i for i in range(len(cs)) if size[i] <= MAX_SUBFORMULAS]
        seen = sorted((i for i in ok if self.prior.get(fs[i], 0)), key=lambda i: -self.prior[fs[i]])
        todo, spent = [], 0.0
        for i in seen:
            if spent + size[i] > self.budget:
                break
            todo.append(i); spent += size[i]
        unseen = [i for i in ok if not self.prior.get(fs[i], 0)]
        if len(todo) == len(seen) and spent + sum(size[i] for i in unseen) <= self.budget:
            todo += unseen
        ef = {i: _explained(fs[i], mz, it, positive) for i in todo}
        out = []
        for i, c in enumerate(cs):
            f, e = fs[i], ef.get(i, np.nan)
            ll = self.iso.loglik(iso_obs, c) if self.iso is not None else 0.0
            out.append((f, 0.0 if e != e else e, float(np.log1p(self.prior.get(f, 0))), ll))
        return out

    def rank(self, m, mz, it, positive, cands=None, iso_obs=None):
        """Candidate formula strings sorted best first, with scores."""
        cands = cands if cands is not None else self.candidates(m, mz, it, positive, iso_obs)
        return sorted(((c[0], c[1] + self.w_prior * c[2] + self.w_iso * (c[3] if len(c) > 3 else 0.0)) for c in cands),
                      key=lambda x: -x[1])


def prompt_inputs(prompt):
    """Neutral mass, polarity and merged peaks (sqrt intensity, below precursor) from a build_data.py prompt."""
    mm = MASS_RE.search(prompt)
    m, positive = float(mm.group(1)), mm.group(2) == 'positive'
    mz, it = [], []
    for blk in SPEC_RE.findall(prompt):
        d = json.loads(blk)
        for a, b in d['pk']:
            if a < d['p'] - 0.5:
                mz.append(a); it.append(b ** 0.5)
    return m, positive, np.array(mz), np.array(it)


def load_prior(exclude_fold=None):
    """Formula counts over train structures (minus fold `exclude_fold`, for honest validation) and COCONUT."""
    import pandas as pd
    from train_fp import WORK
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    tag = 'all' if exclude_fold is None else f'nofold{exclude_fold}'
    path = WORK / f'formula_prior_{tag}.json'
    if path.exists():
        return Counter(json.loads(path.read_text()))
    s = pd.read_parquet(WORK / 'structs.parquet')
    if exclude_fold is not None:
        s = s[s.fold != exclude_fold]
    counts = Counter(s.formula)
    from multiprocessing import Pool
    smi = pd.read_parquet(WORK / 'coconut_smiles.parquet').smiles.tolist()
    with Pool(20) as p:
        forms = p.map(_formula_of, smi, chunksize=5000)
    counts.update(f for f in forms if f)
    path.write_text(json.dumps(counts))
    return counts


_FP = None


def _row_candidates(prompt):
    """multiprocessing helper: formula candidates for one build_data.py prompt (uses the forked _FP)."""
    m, pos, mz, it = prompt_inputs(prompt)
    return _FP.candidates(m, mz, it, pos)


def _formula_of(smi):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--w_prior', type=float, nargs='+', default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--fold', type=int, default=0, help='validation fold excluded from the prior')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--save', default=None, help='write the top-3 formulas per row (largest w_prior) to this JSON')
    args = ap.parse_args()
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    global _FP
    _FP = FormulaPredictor(load_prior(args.fold))
    fp = _FP
    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        all_cands = pool.map(_row_candidates, [r['messages'][1]['content'] for r in rows], chunksize=4)
    res = {w: [] for w in args.w_prior}
    n_cands, vsets = [], []
    for r, cands in zip(rows, all_cands):
        truth = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(r['messages'][-1]['content']))
        m, pos, mz, it = prompt_inputs(r['messages'][1]['content'])
        for w in args.w_prior:
            fp.w_prior = w
            ranked = [f for f, _ in fp.rank(m, mz, it, pos, cands)]
            res[w].append(ranked.index(truth) + 1 if truth in ranked else np.inf)
        n_cands.append(len(ranked)); vsets.append(r.get('vset'))
    vsets = np.array(vsets)
    if args.save:
        fp.w_prior = max(res, key=lambda w: (np.array(res[w]) <= 1).mean())  # best top-1 weight
        top = [[f for f, _ in fp.rank(None, None, None, None, c)[:3]] for c in all_cands]
        Path(args.save).write_text(json.dumps(top))
        print(f'saved top-3 formulas (w_prior={fp.w_prior}) to {args.save}')
    print(f'{len(rows)} molecules, median {np.median(n_cands):.0f} candidate formulas')
    for w, rk in res.items():
        rk = np.array(rk)
        parts = ' | '.join(f'{v}: top1 {(rk[vsets == v] <= 1).mean():.3f} top3 {(rk[vsets == v] <= 3).mean():.3f}'
                           for v in sorted(set(vsets)))
        print(f'w_prior={w:<5} all: top1 {(rk <= 1).mean():.3f} top3 {(rk <= 3).mean():.3f} '
              f'top10 {(rk <= 10).mean():.3f} in-list {np.isfinite(rk).mean():.3f} || {parts}')


if __name__ == '__main__':
    main()
