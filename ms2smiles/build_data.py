"""Build ms-swift SFT data for an end-to-end spectrum -> SMILES model (SpectrumVisual + Qwen3.5-0.8B).

One example = one (structure, library) group: up to MAX_SPECTRA random spectra of the structure from that
library. Each spectrum becomes a `<spec>{"p": precursor_mz, "pk": [[mz, int], ...]}</spec>` block (top
MAX_PEAKS peaks >= 1% relative intensity, sorted by m/z), preceded by its adduct and collision energy; the
template turns every block into one image-token run, one token per peak. The prompt also gives the neutral
mass and polarity, and the molecular formula in half of the examples (so a trusted formula can be used at
inference). Train targets are randomized SMILES, validation targets canonical SMILES.

Split: fold-k structures and enveda-np-examples are held out of training. Validation = sampled fold-k
enveda-180 timsTOF groups, sampled fold-k NP-library groups and all enveda-np-examples molecules.
Usage: python ms2smiles/build_data.py --fold 0
"""
import argparse, json, re, sys
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool as MPPool
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_fp import neutral_mass, NP_EXAMPLES, ENVEDA, WORK

RDLogger.DisableLog('rdApp.*')
OUT = WORK / 'ms2smiles'
MAX_SPECTRA, MAX_PEAKS, FLOOR = 4, 32, 0.01
NP_LIBS = ['riken', 'gnps', 'massbank', 'mona', 'msdial', 'spectraverse', 'masaryk']
SYSTEM = 'You identify small molecules from tandem mass spectra. Answer with one SMILES string.'
ATOM_COUNTS = False  # set by --atom_counts (v2 data): formula followed by explicit per-element counts


def formula_text(formula):
    """'C15H10O5' -> 'C15H10O5 (C 15, H 10, O 5)': explicit atom counts are easier to follow than the string."""
    counts = [(el, int(n) if n else 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula)]
    return f'{formula} (' + ', '.join(f'{el} {n}' for el, n in counts) + ')'


def spectrum_block(peaks, r, precursor):
    ip, mz, it = peaks
    a, b = ip[r], ip[r + 1]
    m, i = mz[a:b], it[a:b]
    keep = i >= FLOOR
    m, i = m[keep], i[keep]
    if len(m) > MAX_PEAKS:
        top = np.argsort(-i, kind='stable')[:MAX_PEAKS]
        m, i = m[top], i[top]
    o = np.argsort(m, kind='stable')
    pk = [[round(float(x), 4), round(float(y), 3)] for x, y in zip(m[o], i[o])]
    return json.dumps({'p': round(float(precursor), 4), 'pk': pk}, separators=(',', ':')) if pk else None


def randomized(smi, rng):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, doRandom=True, canonical=False) if rng.random() < 0.8 else Chem.MolToSmiles(mol)


def canonical(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


def make_rows(args):
    """One SFT row per group: (group rows, smiles, formula, train flag, seed, meta columns)."""
    groups, train, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for rows, smi, formula, sid, lib in groups:
        rows = rng.permutation(rows)[:MAX_SPECTRA]
        parts = []
        for r in sorted(rows, key=lambda r: (G['adduct'][r], G['ce'][r])):
            blk = spectrum_block(G['peaks'], r, G['prec'][r])
            if blk is None:
                continue
            ce = G['ce'][r]
            ce_txt = G['ce_txt'][r] if G.get('ce_txt') is not None else (f'{ce:g} eV' if ce == ce else 'CE unknown')   # --ce_list (11-12)
            parts.append(f'{G["adduct"][r]} {ce_txt}: <spec>{blk}</spec>')
        if not parts:
            continue
        nm = float(np.nanmedian(G['nmass'][rows]))
        pol = 'positive' if G['positive'][rows].mean() >= 0.5 else 'negative'
        lines = [f'Neutral monoisotopic mass: {nm:.4f} Da ({pol} mode).']
        if (not train) or rng.random() < 0.5:
            lines.append(f'Molecular formula: {formula_text(formula) if ATOM_COUNTS else formula}.')
        lines += ['Spectra:'] + parts + ['SMILES of the molecule:']
        target = randomized(smi, rng) if train else canonical(smi)
        if target is None:
            continue
        out.append({'messages': [{'role': 'system', 'content': SYSTEM},
                                 {'role': 'user', 'content': '\n'.join(lines)},
                                 {'role': 'assistant', 'content': target}],
                    'struct_idx': int(sid), 'lib': lib, 'has_formula': lines[1].startswith('Molecular')})
    return out


G = {}


def ce_text(lst, mean=None):
    """(11-12) prompt text of a collision energy: a list of >1 distinct energies = merged spectrum -> '20,40,60 eV (merged)';
    one energy -> '40 eV'; none -> 'CE unknown'. Identical copies in infer_e2e.py and sim3_rows.py."""
    v = sorted({round(float(x), 1) for x in (lst if lst is not None else []) if x == x})
    if len(v) > 1:
        return ','.join(f'{x:g}' for x in v) + ' eV (merged)'
    if v:
        return f'{v[0]:g} eV'
    return f'{mean:g} eV' if mean is not None and mean == mean else 'CE unknown'
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']   # official data page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--n_val_tims', type=int, default=1000)
    ap.add_argument('--n_val_np', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--atom_counts', action='store_true', help='spell out per-element counts after the formula')
    ap.add_argument('--tag', default='', help='suffix of the output files, e.g. v2')
    ap.add_argument('--seed', type=int, default=0, help='changes the spectrum subsets and randomized SMILES')
    ap.add_argument('--train_only', action='store_true')
    ap.add_argument('--no_mass_filter', action='store_true', help='switch off the precursor-mass contract (default ON, user 2026-11-11): spectra whose neutral mass is > 50 ppm off the structure are dropped, 20-50 ppm ones stay but the prompt mass is the theoretical one')
    ap.add_argument('--test_adducts', action='store_true', help='keep only spectra with one of the 10 test adducts (user 2026-11-09), so the row slots go to test adducts')
    ap.add_argument('--ce_list', action='store_true', help='(user 2026-11-12 "提示词也需要改") merged collision energies written as their list: "[M+H]+ 20,40,60 eV (merged)" (single energies unchanged, "40 eV"); same text as ce_text() in infer_e2e.py / sim3_rows.py')
    ap.add_argument('--struct_file', help='json {"train": [struct_idx], "npex": [struct_idx]}: train on exactly these (other libraries; enveda-np-examples spectra for "npex") instead of the fold split')
    args = ap.parse_args()
    global ATOM_COUNTS
    ATOM_COUNTS = args.atom_counts
    k, rng = args.fold, np.random.default_rng(0)
    suffix = f'_{args.tag}' if args.tag else ''
    OUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(WORK / 'meta.parquet')
    structs = pd.read_parquet(WORK / 'structs.parquet')
    p = np.load(WORK / 'peaks.npz')
    nm = neutral_mass(meta.precursor_mz.values, meta.adduct.values)
    G.update(peaks=(p['indptr'], p['mz'], p['intensity']), prec=meta.precursor_mz.values, nmass=nm,
             adduct=meta.adduct.fillna('unknown').values, ce=meta.ce.values,
             positive=meta.ionization_mode.eq('positive').values)

    if args.ce_list:   # CE lists from data/train.parquet (meta.parquet holds only their mean; rows aligned, acq_plan3.py relies on the same)
        import pyarrow.parquet as _pq
        _L = _pq.read_table(Path(__file__).resolve().parents[1] / 'data' / 'train.parquet', columns=['collision_energy_ev']).column(0).to_pylist(); assert len(_L) == len(meta), (len(_L), len(meta))
        G['ce_txt'] = np.array([ce_text(l, c) for l, c in zip(_L, meta.ce.values)], dtype=object)
        print('ce_list: merged spectra', int(sum(t.endswith('(merged)') for t in G['ce_txt'])), 'of', len(meta), flush=True)
    ok = ~np.isnan(nm)
    # precursor-mass contract (user 2026-11-11, GLACIER.md "数据生成契约"): > 50 ppm = wrong adduct / structure label -> out; 20-50 ppm = instrument accuracy -> theoretical mass in the prompt
    if not args.no_mass_filter:
        true = structs.exact_mass.values[meta.struct_idx.values]; err = np.abs(nm - true) / true * 1e6; bad = ok & (err > 50); fix = ok & ~bad & (err > 20)
        ok &= ~bad; G['nmass'] = np.where(fix, true, nm)
        print(f'mass contract: {int(bad.sum()):,} spectra > 50 ppm dropped, {int(fix.sum()):,} spectra 20-50 ppm get the theoretical mass, {int(ok.sum()):,} kept', flush=True)
    if args.test_adducts:
        ok &= np.isin(G['adduct'], TEST_ADDUCTS); print(f'test adducts only: {int(ok.sum()):,} of {int((~np.isnan(nm)).sum()):,} spectra kept', flush=True)
    sid, lib = meta.struct_idx.values, meta.ingest_lib.values
    df = pd.DataFrame({'row': np.flatnonzero(ok), 's': sid[ok], 'lib': lib[ok]})
    grp = df.groupby(['s', 'lib']).row.apply(np.asarray).reset_index()
    grp['fold'] = structs.fold.values[grp.s]
    grp['smiles'] = structs.normalized_smiles.values[grp.s]
    grp['formula'] = structs.formula.values[grp.s]

    is_val_struct = grp.fold.eq(k)
    train = grp[~is_val_struct & grp.lib.ne(NP_EXAMPLES)]
    if args.struct_file:
        sf = json.load(open(args.struct_file))
        train = grp[(grp.s.isin(sf['train']) & grp.lib.ne(NP_EXAMPLES)) | (grp.s.isin(sf['npex']) & grp.lib.eq(NP_EXAMPLES))]
    tims = grp[is_val_struct & grp.lib.eq(ENVEDA)]
    nps = grp[is_val_struct & grp.lib.isin(NP_LIBS) & ~grp.s.isin(set(grp.s[grp.lib.eq(ENVEDA)]))]
    nps = nps.drop_duplicates('s')
    val = pd.concat([tims.sample(min(args.n_val_tims, len(tims)), random_state=0).assign(vset='tims'),
                     nps.sample(min(args.n_val_np, len(nps)), random_state=0).assign(vset='np'),
                     grp[grp.lib.eq(NP_EXAMPLES)].assign(vset='npex')])
    print(f'groups: train {len(train):,} | val {len(val):,} ({val.vset.value_counts().to_dict()})', flush=True)

    def to_jobs(d, is_train):
        items = list(zip(d.row, d.smiles, d.formula, d.s, d.lib))
        chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
        return [(c, is_train, 1000 * (k + 1) + i + 1_000_000 * args.seed) for i, c in enumerate(chunks)]

    with MPPool(args.workers) as mp:
        tr_rows = [r for part in mp.map(make_rows, to_jobs(train, True)) for r in part]
        va_rows = []
        for vset, d in ([] if args.train_only else val.groupby('vset')):
            for r in [r for part in mp.map(make_rows, to_jobs(d, False)) for r in part]:
                r['vset'] = vset
                r['clean'] = bool(structs.fold.values[r['struct_idx']] == k)
                va_rows.append(r)
    rng.shuffle(tr_rows)
    for name, rows in (('train', tr_rows),) + ((('val', va_rows),) if not args.train_only else ()):
        with open(OUT / f'{name}_fold{k}{suffix}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        n_tok = np.mean([r['messages'][1]['content'].count('],[') + r['messages'][1]['content'].count('<spec>') for r in rows[:2000]])
        print(f'{name}: {len(rows):,} rows, ~{n_tok:.0f} peaks per example', flush=True)


if __name__ == '__main__':
    main()
