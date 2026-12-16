"""Synthetic pre-training rows for reading spectra: pick subformulas of a real molecular formula, draw them as peaks with random
intensities, and answer with the thinking-block peak assignments of the strong peaks. No chemistry is in these spectra: they only
teach reading m/z and doing the subformula arithmetic, with exact labels and for every adduct of the competition.

  prompt: the usual mass / formula / spectra lines, last line 'Annotate the peaks:' (separate from the SMILES modes)
  answer: <think>\nPeak assignments:\n<label>:\n<mz> <formula>[/<formula>...]\n...\n</think>\n\n<formula>
Each spectrum: 8-32 subformulas, m/z = subformula mass + charge carrier + noise (|noise| <= 3 mDa), base peak 1, listed lines are the
peaks >= --min_rel (strongest first, at most --max_lines per spectrum); the (at most 3) nearest subformulas within 10 ppm / 3 mDa of the written
m/z are listed; peaks start at m/z 50. '[M+Na]+' / '[M+K]+' fragments keep the metal half of the time (written in the formula).

  python ms2smiles/synth_think.py --src work/ms2smiles/train_fold0_v2.jsonl --n 200000 --out rows.jsonl
"""
import argparse, json, random, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
SYSTEM = 'You identify small molecules from tandem mass spectra. Answer with one SMILES string.'
LAST = 'Annotate the peaks:'
MASS = {'C': 12.0, 'H': 1.0078250319, 'N': 14.0030740052, 'O': 15.9949146221, 'F': 18.9984032, 'P': 30.97376151, 'S': 31.97207069,
        'Cl': 34.96885271, 'Br': 78.9183376, 'I': 126.904468, 'Na': 22.98976928, 'K': 38.96370668}
E_MASS, PROTON = 0.00054858, 1.00727646688
# adduct -> (precursor shift from the neutral mass, positive mode, share among the competition's ten adducts in train_fold0_v2)
ADDUCTS = {'[M+H]+': (PROTON, True, 83000), '[M-H]-': (-PROTON, False, 23719), '[M+Na]+': (MASS['Na'] - E_MASS, True, 3966),
           '[M+CH2O2-H]-': (46.00547931 - PROTON, False, 3595), '[M+NH4]+': (14.0030740052 + 3 * MASS['H'] + PROTON, True, 1792),
           '[M-H2O+H]+': (PROTON - 18.0105647, True, 1010), '[M+Cl]-': (MASS['Cl'] + E_MASS, False, 871),
           '[M+K]+': (MASS['K'] - E_MASS, True, 639), '[M-2H2O+H]+': (PROTON - 36.0211294, True, 134),
           '[M-H2O-H]-': (-PROTON - 18.0105647, False, 16)}
ORDER = ('C', 'H', 'Br', 'Cl', 'F', 'I', 'N', 'O', 'P', 'S')    # Hill order
MIN_MZ, MAX_CAND = 50.0, 3
CES = ['20 eV', '40 eV', '60 eV', 'CE unknown', '10 eV', '30 eV']
CE_P = [0.2, 0.45, 0.2, 0.1, 0.03, 0.02]


def parse_formula(f):
    c = Counter()
    for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        c[e] += int(n or 1)
    return c


def hill(c):
    return ''.join(e + (str(c[e]) if c[e] > 1 else '') for e in ORDER if c.get(e, 0) > 0)


def formula_text(f):
    c = parse_formula(f)
    return f"{f} ({', '.join(f'{e} {c[e]}' for e in ORDER if c.get(e, 0) > 0)})"


def enumerate_subformulas(parent, max_mass):
    """All subformulas (at least one heavy atom, unsaturation >= -0.5): element names, count matrix, masses, sorted by mass."""
    els = [e for e in ORDER if parent.get(e, 0) > 0 and e != 'H']
    grids = np.meshgrid(*[np.arange(parent[e] + 1, dtype=np.int16) for e in els], indexing='ij')
    heavy = np.stack([g.ravel() for g in grids], 1)
    heavy = heavy[heavy.sum(1) > 0]
    mh = heavy @ np.array([MASS[e] for e in els])
    keep = mh <= max_mass
    heavy, mh = heavy[keep], mh[keep]
    idx = {e: i for i, e in enumerate(els)}
    g = lambda e: heavy[:, idx[e]] if e in idx else np.zeros(len(heavy), np.int16)
    h_max = np.minimum(2 * g('C') + g('N') + g('P') + 3 - g('F') - g('Cl') - g('Br') - g('I'), parent.get('H', 0))
    h_max = np.minimum(h_max, np.floor((max_mass - mh) / MASS['H']).astype(np.int32))
    n = np.maximum(h_max + 1, 0)
    rows = np.repeat(np.arange(len(heavy)), n)
    h = np.concatenate([np.arange(x) for x in n]) if n.sum() else np.zeros(0, int)
    m = mh[rows] + h * MASS['H']
    order = np.argsort(m)
    return els, heavy[rows][order], h[order], m[order]


def name(els, row, h, metal=None):
    c = Counter({e: int(v) for e, v in zip(els, row)})
    c['H'] = int(h)
    return hill(c) + (metal or '')


def one_spectrum(rng, parent, label, shift, positive, neutral, min_rel, max_lines, tables):
    prec = neutral + shift
    max_m = prec - (PROTON if positive else -PROTON)
    if max_m <= 0:
        return None
    els, heavy, hs, ms = tables
    lo = np.searchsorted(ms, MIN_MZ)   # real spectra hold almost nothing below m/z 50
    k = np.searchsorted(ms, max_m, side='right')
    if k - lo < 8:
        return None
    metal = {'[M+Na]+': 'Na', '[M+K]+': 'K'}.get(label)
    carriers = [(PROTON if positive else -PROTON, None)]
    if metal:
        carriers = [carriers[0], (MASS[metal] - E_MASS, metal)]
    n = int(rng.integers(8, 33))
    pick = lo + rng.choice(k - lo, size=min(n, k - lo), replace=False)
    car = rng.integers(0, len(carriers), size=len(pick))
    raw = np.exp(rng.uniform(np.log(0.01), 0.0, size=len(pick)))
    raw = raw / raw.max()
    noise = np.clip(rng.normal(0, 0.001, size=len(pick)), -0.003, 0.003)
    mz = np.round(np.array([ms[p] + carriers[c][0] for p, c in zip(pick, car)]) + noise, 4)
    o = np.argsort(mz)
    pk = [[float(mz[i]), round(float(raw[i]), 3)] for i in o]
    lines = []
    for i in np.argsort(-raw):
        if raw[i] < min_rel or len(lines) >= max_lines:
            continue
        tol = max(10e-6 * mz[i], 0.003)
        cand = []
        for shift_c, m_name in carriers:
            a, b = np.searchsorted(ms[:k], [mz[i] - shift_c - tol, mz[i] - shift_c + tol])
            cand += [(abs(ms[j] + shift_c - mz[i]), name(els, heavy[j], hs[j], m_name)) for j in range(a, b)]
        cand.sort()
        lines.append(f"{mz[i]:.4f} " + '/'.join(list(dict.fromkeys(x[1] for x in cand))[:MAX_CAND]))
    payload = json.dumps({'p': round(float(prec), 4), 'pk': pk}, separators=(',', ':'))
    return payload, lines


def make_row(args):
    formula, seed, min_rel, max_lines = args
    rng = np.random.default_rng(seed)
    parent = parse_formula(formula)
    if set(parent) - set(ORDER) or 'C' not in parent:
        return None
    neutral = sum(MASS[e] * v for e, v in parent.items())
    labels, shares = zip(*[(a, v[2]) for a, v in ADDUCTS.items()])
    label = str(rng.choice(labels, p=np.array(shares) / sum(shares)))
    shift, positive, _ = ADDUCTS[label]
    tables = enumerate_subformulas(parent, neutral + 2)
    blocks, think = [], []
    for ce in rng.choice(CES, size=int(rng.integers(1, 3)), p=CE_P):
        r = one_spectrum(rng, parent, label, shift, positive, neutral, min_rel, max_lines, tables)
        if r is None:
            continue
        payload, lines = r
        tag = f'{label} {ce}'
        blocks.append(f'{tag}: <spec>{payload}</spec>')
        if lines:
            think += [f'{tag}:'] + lines
    if not blocks:
        return None
    user = '\n'.join([f"Neutral monoisotopic mass: {neutral:.4f} Da ({'positive' if positive else 'negative'} mode).",
                      f'Molecular formula: {formula_text(formula)}.', 'Spectra:'] + blocks + [LAST])
    body = '\n'.join(['Peak assignments:'] + think) if think else 'No confident peak assignments.'
    return json.dumps({'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
                                    {'role': 'assistant', 'content': f'<think>\n{body}\n</think>\n\n{formula}'}]}, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/ms2smiles/train_fold0_v2.jsonl', help='real rows (fold-0 free): their formulas are used')
    ap.add_argument('--n', type=int, default=200000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min_rel', type=float, default=0.1)
    ap.add_argument('--max_lines', type=int, default=5)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max_formula_mass', type=float, default=1200.0)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    forms = Counter()
    fre = re.compile(r'Molecular formula: ([A-Za-z0-9]+)')
    for l in open(a.src):
        m = fre.search(l)
        if m:
            forms[m.group(1)] += 1
    names = [f for f in forms if sum(MASS.get(e, 1e9) * v for e, v in parse_formula(f).items()) <= a.max_formula_mass]
    print(f'{len(names)} formulas from {a.src}', flush=True)
    rng = random.Random(a.seed)
    jobs = [(rng.choice(names), a.seed * 1000003 + i, a.min_rel, a.max_lines) for i in range(a.n)]
    n = bad = 0
    with Pool(a.workers) as p, open(a.out, 'w') as f:
        for r in p.imap_unordered(make_row, jobs, chunksize=200):
            if r is None:
                bad += 1
                continue
            f.write(r + '\n')
            n += 1
    print(f'{n} rows -> {a.out} ({bad} skipped)')


if __name__ == '__main__':
    main()
