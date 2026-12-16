"""SFT rows from raw ICEBERG simulations (sim_iceberg.py --raw shards), made to look like enveda-180 spectra.

Per structure (one row each, duplicates across shards dropped):
  - number of spectra drawn from the npex distribution (1: 12%, 2: 20%, 3: 11%, 4: 57%), spectra chosen at random
    among the simulated ones ([M+H]+ at 20/35/40/50/60/80 eV, [M+Na]+ at 35/60 eV for ~30% of structures)
  - peaks below a low-mass cutoff (~60, jittered) dropped: real enveda [M+H]+ spectra have 0.2% of peaks below m/z 60,
    the simulations 17%
  - [M+H]+ / derived [M-H2O+H]+: intensities from the sim -> real timsTOF mapping (sim2real.py), top N with N
    drawn from the real count distribution; [M+Na]+ (and --no_mapper): peak count drawn from the real enveda-180
    distribution of the same adduct and nearest CE (from the training
    rows); peaks kept by Gumbel top-k on log intensity, so weak peaks go first; base peak and precursor always kept
  - m/z and precursor shifted by +0.5 mDa (enveda positive-mode calibration offset), top 32 >= 1%, rounded as
    build_data.py; formula line half of the time, target SMILES randomized 80% of the time
  - --tims_ces: only 20 / 40 / 60 eV and a stepped spectrum, test-set spectrum counts (tims_spectra)
  - --policy: structures and [M+Na]+ spectra kept by functional groups and mass as in real timsTOF data (POLICY)
Usage: python ms2smiles/build_sim_rows.py --src_dir <sim2 dir> --out <rows.jsonl> [--policy <json>]
"""
import argparse, collections, glob, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_data import SYSTEM, MAX_PEAKS, FLOOR, formula_text

SHIFT, LOW_CUT, N_SPEC_P = 0.0005, 60.0, (0.12, 0.20, 0.11, 0.57)
# --tims_ces: spectra per molecule as in the test set (1 / 2 / 3 / >= 4 of 400 molecules: 55 / 97 / 99 / 149)
TEST_N_SPEC_P = (0.1375, 0.2425, 0.2475, 0.3725)
H2O = 18.010565
# adduct_check.py (2026-10-30): an [M-H2O+H]+ spectrum derived from the [M+H]+ prediction (precursor - H2O, peaks above
# it + 2 Da dropped) matches real ones far better (cosine 0.36) than ICEBERG's untrained slot (0.27); ICEBERG's
# [M+Na]+ is poor (0.20 vs 0.54 for [M+H]+), so those spectra are thinned. Set by main().
OPT = {'h2o_frac': 0.0, 'na_keep': 1.0, 'tims_ces': False}
# --policy (fit_adduct_policy.py, logistic regressions on real timsTOF molecules over adduct_features): a structure is
# kept with P(positive mode only | x) / max_x of it, as ICEBERG has no negative mode and acids in real data mostly come
# with [M-H]- (86% of carboxylic acids); its [M+Na]+ sims (made for a random NA_SIM share) stay with
# P([M+Na]+ | x) / NA_SIM. Replaces na_keep.
POLICY = {}
NA_SIM = 0.3
ADDUCT_SMARTS = dict(
    cooh='[CX3](=O)[OX2H1,OX1-]', phenol='c[OX2H1]', sulfonamide='S(=O)(=O)[NX3;H1,H2]', arom_n='[nX2]',
    amine='[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N=*);!$(N#*)]', amide='C(=O)N')


def adduct_features(m):
    """Features of the adduct policy: functional groups, no nitrogen, mass / 100 and its square."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    if 'pat' not in ADDUCT_SMARTS:
        ADDUCT_SMARTS['pat'] = [Chem.MolFromSmarts(s) for k, s in ADDUCT_SMARTS.items()]
    x = [float(m.HasSubstructMatch(p)) for p in ADDUCT_SMARTS['pat']]
    w = Descriptors.ExactMolWt(m) / 100
    return np.array(x + [float(not any(a.GetAtomicNum() == 7 for a in m.GetAtoms())), w, w * w])


def tims_spectra(spectra, nm, rng):
    """--tims_ces: the spectra a timsTOF molecule would have. enveda-180 acquires 20 / 40 / 60 eV plus a stepped
    '20,40,60' spectrum (written '40 eV', the mean, as build_data.py does); per molecule 40 and 60 eV are ~always there,
    the stepped one 93% of the time and 20 eV less often for heavier molecules (72% below 250 Da, 49% above 400 Da).
    The stepped spectrum is the sum of the max-normalized 20 / 40 / 60 eV sims; [M+Na]+ 35 eV sims are written 40 eV."""
    h = {s['ce']: s for s in spectra if s['adduct'] == '[M+H]+'}
    out = [h[ce] for ce in (40.0, 60.0) if ce in h]
    if 20.0 in h and rng.random() < np.clip(1.1675 - 0.0017 * nm, 0.4, 0.75):
        out.append(h[20.0])
    if all(ce in h for ce in REAL_CES) and rng.random() < 0.93:
        acc = collections.defaultdict(float)
        for ce in REAL_CES:
            pk = h[ce]['pk']
            top = max((x[1] for x in pk), default=0)
            for mz, it in pk:
                acc[round(mz, 4)] += it / top if top else 0
        out.append({'adduct': '[M+H]+', 'ce': 40.0, 'p': h[40.0]['p'], 'pk': sorted([mz, it] for mz, it in acc.items())})
    out += [dict(s, ce=40.0) if s['ce'] == 35.0 else s for s in spectra if s['adduct'] == '[M+Na]+']
    return out


def policy_prob(name, x):
    p = POLICY[name]
    return 1 / (1 + np.exp(-(p['b'] + x @ np.array(p['w']))))
REAL_CES = (20.0, 40.0, 60.0)
SPEC_RE = re.compile(r'(\[M[^\]]*\][+-]?) ([\d.]+) eV: <spec>(.*?)</spec>')
COUNTS = {}


def real_peak_counts(path):
    """{(adduct, ce): array of peak counts} of enveda-180 [M+H]+ / [M+Na]+ spectra in a build_data.py row file."""
    c = collections.defaultdict(list)
    for line in open(path):
        d = json.loads(line)
        if d.get('lib') != 'enveda-180':
            continue
        for ad, ce, blk in SPEC_RE.findall(d['messages'][1]['content']):
            if ad in ('[M+H]+', '[M+Na]+') and float(ce) in REAL_CES:
                c[(ad, float(ce))].append(blk.count('],[') + 1)
    return {k: np.array(v) for k, v in c.items()}


MAPPER = {}  # {'path': LightGBM model of sim2real.py, 'model': lazily loaded Booster}


def mapped_peaks(pk, prec, ce, rng):
    """[M+H]+-like spectra: intensities predicted by the sim -> real timsTOF mapping (sim2real.py; fold-0 cosine to real
    0.585 vs 0.521 for the Gumbel dropping below), then the top N with N from the real peak-count distribution."""
    if 'model' not in MAPPER:
        import lightgbm as lgb
        MAPPER['model'] = lgb.Booster(model_file=MAPPER['path'])
    from sim2real import features
    pk = pk[(pk[:, 0] >= LOW_CUT + rng.uniform(-5, 5)) | (np.abs(pk[:, 0] - prec) < 0.01)]  # as pick_peaks
    if not len(pk):
        return None
    # one thread: the row builder already runs one process per core
    q = np.clip(MAPPER['model'].predict(features(pk, prec, ce), num_threads=1), 0, None) ** 2
    if q.max() <= 0:
        return None
    q = q / q.max()
    ok = q >= FLOOR
    mz, it = pk[ok, 0], q[ok]
    ref = COUNTS[('[M+H]+', min(REAL_CES, key=lambda c: abs(c - ce)))]
    top = np.argsort(-it)[:min(int(rng.choice(ref)), MAX_PEAKS, len(mz))]
    mz, it = mz[top] + SHIFT, it[top] / it[top].max()
    o = np.argsort(mz)
    return [[round(float(a), 4), round(float(b), 3)] for a, b in zip(mz[o], it[o])]


def pick_peaks(pk, prec, adduct, ce, rng):
    if MAPPER.get('path') and adduct in ('[M+H]+', '[M-H2O+H]+') and len(pk):
        return mapped_peaks(pk, prec, ce, rng)
    mz, it = pk[:, 0], pk[:, 1]
    keep = mz >= LOW_CUT + rng.uniform(-5, 5)
    keep |= np.abs(mz - prec) < 0.01
    mz, it = mz[keep], it[keep]
    if not len(mz) or it.max() <= 0:
        return None
    it = it / it.max()
    ok = it >= FLOOR
    mz, it = mz[ok], it[ok]
    ref = COUNTS[('[M+Na]+' if adduct == '[M+Na]+' else '[M+H]+', min(REAL_CES, key=lambda c: abs(c - ce)))]
    n = min(int(rng.choice(ref)), MAX_PEAKS, len(mz))
    must = (it >= 1.0) | (np.abs(mz - prec) < 0.01)
    key = np.log(it) + rng.gumbel(size=len(it)) + np.where(must, 1e9, 0.0)
    top = np.argsort(-key)[:n]
    mz, it = mz[top] + SHIFT, it[top]
    o = np.argsort(mz)
    return [[round(float(a), 4), round(float(b), 3)] for a, b in zip(mz[o], it[o])]


def make_rows(args):
    lines, seed = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    rng = np.random.default_rng(seed)
    global OXYGEN
    OXYGEN = Chem.MolFromSmarts('[#8]')
    out = []
    for line in lines:
        d = json.loads(line)
        m = Chem.MolFromSmiles(d['smiles'])
        if m is None or not d['spectra']:
            continue
        spectra = d['spectra']
        if POLICY:
            x = adduct_features(m)
            if rng.random() >= policy_prob('pos_only', x) / POLICY['pos_only']['max']:
                continue
            na_keep = min(1.0, policy_prob('na', x) / NA_SIM)
        else:
            na_keep = OPT['na_keep']
        if any(s['adduct'] == '[M+Na]+' for s in spectra) and rng.random() >= na_keep:
            spectra = [s for s in spectra if s['adduct'] != '[M+Na]+']
        if OPT['tims_ces']:
            spectra = tims_spectra(spectra, d['nm'], rng)
            if not spectra:
                continue
        k = min(len(spectra), int(rng.choice(4, p=TEST_N_SPEC_P if OPT['tims_ces'] else N_SPEC_P)) + 1)
        chosen = [spectra[i] for i in rng.choice(len(spectra), k, replace=False)]
        fh = re.search(r'H(\d*)', rdMolDescriptors.CalcMolFormula(m))
        can_lose_water = m.HasSubstructMatch(OXYGEN) and fh is not None and int(fh.group(1) or 1) >= 2
        derived = []
        for s in chosen:
            if s['adduct'] == '[M+H]+' and can_lose_water and rng.random() < OPT['h2o_frac']:
                p = s['p'] - H2O
                s = {'adduct': '[M-H2O+H]+', 'ce': s['ce'], 'p': p, 'pk': [x for x in s['pk'] if x[0] <= p + 2.0]}
                if not s['pk']:
                    continue
            derived.append(s)
        chosen = derived
        parts = []
        for s in sorted(chosen, key=lambda s: (s['adduct'], s['ce'])):
            pk = pick_peaks(np.array(s['pk'], dtype=float), s['p'], s['adduct'], s['ce'], rng)
            if pk:
                blk = json.dumps({'p': round(s['p'] + SHIFT, 4), 'pk': pk}, separators=(',', ':'))
                parts.append(f'{s["adduct"]} {s["ce"]:g} eV: <spec>{blk}</spec>')
        if not parts:
            continue
        rows = [f'Neutral monoisotopic mass: {d["nm"]:.4f} Da (positive mode).']
        if rng.random() < 0.5:
            rows.append(f'Molecular formula: {formula_text(rdMolDescriptors.CalcMolFormula(m))}.')
        rows += ['Spectra:'] + parts + ['SMILES of the molecule:']
        target = Chem.MolToSmiles(m, doRandom=True, canonical=False) if rng.random() < 0.8 else Chem.MolToSmiles(m)
        out.append(json.dumps({'messages': [{'role': 'system', 'content': SYSTEM},
                                            {'role': 'user', 'content': '\n'.join(rows)},
                                            {'role': 'assistant', 'content': target}]}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--real', default='work/ms2smiles/train_fold0_v2.jsonl', help='rows with real enveda spectra')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--h2o_frac', type=float, default=0.05, help='[M+H]+ spectra turned into derived [M-H2O+H]+')
    ap.add_argument('--na_keep', type=float, default=0.5, help='share of molecules whose [M+Na]+ sims stay eligible')
    ap.add_argument('--mapper', default=str(Path(__file__).resolve().parents[1] / 'work/ms2smiles/sim2real_lgb.txt'),
                    help='sim -> real timsTOF peak model for [M+H]+ / [M-H2O+H]+ spectra')
    ap.add_argument('--no_mapper', action='store_true', help='Gumbel peak dropping for every adduct (v5 rows)')
    ap.add_argument('--policy', default=None, help='adduct policy json of fit_adduct_policy.py (replaces --na_keep)')
    ap.add_argument('--tims_ces', action='store_true', help='timsTOF collision energies and spectrum counts (tims_spectra)')
    args = ap.parse_args()
    OPT.update(h2o_frac=args.h2o_frac, na_keep=args.na_keep, tims_ces=args.tims_ces)
    if args.policy:
        POLICY.update(json.load(open(args.policy)))
    if not args.no_mapper:
        MAPPER['path'] = args.mapper
    COUNTS.update(real_peak_counts(args.real))
    print({k: (len(v), int(np.median(v))) for k, v in sorted(COUNTS.items())}, flush=True)

    seen, lines = set(), []
    for f in sorted(glob.glob(f'{args.src_dir}/shard_*.jsonl')):
        for line in open(f):
            smi = line[11:line.index('"', 11)]  # {"smiles":"...
            if smi not in seen:
                seen.add(smi); lines.append(line)
            if args.limit and len(lines) >= args.limit:
                break
    print(f'{len(lines):,} distinct structures', flush=True)
    chunks = [(lines[i:i + 2000], args.seed * 100003 + i) for i in range(0, len(lines), 2000)]
    n = 0
    with Pool(args.workers) as pool, open(args.out, 'w') as f:
        for rows in pool.imap(make_rows, chunks):
            f.write(''.join(r + '\n' for r in rows)); n += len(rows)
    print(f'wrote {n:,} rows -> {args.out}')


if __name__ == '__main__':
    main()
