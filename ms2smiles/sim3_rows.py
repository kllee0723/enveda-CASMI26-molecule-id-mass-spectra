"""e2e training rows for mix4 (user 11-12 23:40-23:58: mix3 base + 1 epoch, "B" = mix3 rules; merged spectra A-style; plan v5 (probe-aligned);
prompts with CE lists; 23:55 "全部用 C 版重新模拟": every simulated spectrum from GLACIER C production).
Input: sim3_v5_assemble.py output (final_<b>.jsonl.gz: per structure the plan-v5 spectra, singles + A-sum merged). One row per structure =
the body of cache_rows.row (at most 4 random spectra, peaks via tt_sim.draw, formula line half of the time, random SMILES); the CE text is
ce_text() of build_data.py / infer_e2e.py: "20,40,60 eV (merged)" for merged spectra, "40 eV" for single ones. Eval structures excluded.
  .venv python: python ms2smiles/sim3_rows.py <assembled dir> --out rows.jsonl --exclude_ik14 keys.json [--seed 1]"""
import argparse, collections, glob, gzip, json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent)]


def ce_text(lst, mean=None):
    """(11-12) prompt text of a collision energy: a list of >1 distinct energies = merged spectrum -> '20,40,60 eV (merged)';
    one energy -> '40 eV'; none -> 'CE unknown'. Identical copies in build_data.py and infer_e2e.py."""
    v = sorted({round(float(x), 1) for x in (lst if lst is not None else []) if x == x})
    if len(v) > 1:
        return ','.join(f'{x:g}' for x in v) + ' eV (merged)'
    if v:
        return f'{v[0]:g} eV'
    return f'{mean:g} eV' if mean is not None and mean == mean else 'CE unknown'


TEST_ADD = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('final'); ap.add_argument('--out', required=True); ap.add_argument('--exclude_ik14')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--part', default='0/1', help='(11-17) k/N: every N-th bucket from k (parallel runs, seed + k)'); ap.add_argument('--keep_ik14', help='(11-17) json list: only these structures'); ap.add_argument('--test_adducts', action='store_true', help='(11-17) the 10 test adducts only (12-layer rows, as cont12_sim.py)'); ap.add_argument('--instr', default='', help='(11-17) instrument line before Spectra: (12-layer rows: GLACIER)'); ap.add_argument('--floor', type=float, default=0.1); ap.add_argument('--maxp', type=int, default=32)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*')
    import synth_frag as F
    from build_data import SYSTEM
    from synth_think import formula_text
    from tt_sim import draw
    ex = set(json.load(open(a.exclude_ik14))) if a.exclude_ik14 else set()
    k_, n_ = map(int, a.part.split('/')); keep = set(json.load(open(a.keep_ik14))) if a.keep_ik14 else None
    rng = np.random.default_rng(a.seed + k_); S = collections.Counter()
    with open(a.out, 'w') as out:
        for f in sorted(glob.glob(f'{a.final}/final_*.jsonl.gz'), key=lambda x: int(x.split('_')[-1].split('.')[0]))[k_::n_]:
            for l in gzip.open(f, 'rt'):
                d = json.loads(l)
                if keep is not None:
                    m_ = Chem.MolFromSmiles(d['smiles'])
                    if m_ is None or Chem.MolToInchiKey(m_)[:14] not in keep: continue
                r = build(d, ex, rng, a, Chem, D, F, SYSTEM, formula_text, draw, S)
                if r: out.write(r + '\n')
            print(f.split('/')[-1], dict(S), flush=True)
    print('done:', dict(S), flush=True)


def build(d, ex, rng, a, Chem, D, F, SYSTEM, formula_text, draw, S):
    m = Chem.MolFromSmiles(d['smiles'])
    if m is None: S['bad smiles'] += 1; return None
    if Chem.MolToInchiKey(m)[:14] in ex: S['excluded (eval structure)'] += 1; return None
    sp = [dict(x, ce_txt=ce_text(x['ces'], x['ce'])) for x in d['spectra'] if not a.test_adducts or x['adduct'] in TEST_ADD]
    sp = [dict(x, pk=[[u, round(v * v, 3)] for u, v in draw(x['pk'], a.floor, a.maxp)]) for x in sp]; sp = [x for x in sp if len(x['pk']) >= 3]
    if not sp: S['dropped (no usable spectrum)'] += 1; return None
    if len(sp) > 4:
        sp = [sp[i] for i in rng.permutation(len(sp))[:4]]
    sp.sort(key=lambda x: (x['adduct'], float(x['ce'])))
    S['rows'] += 1; S['spectra'] += len(sp); S['merged spectra'] += sum(x['merged'] for x in sp)
    pos = np.mean([F.ADDUCTS[s['adduct']][1] for s in sp]) >= 0.5; head = [f'Neutral monoisotopic mass: {d["nm"]:.4f} Da ({"positive" if pos else "negative"} mode).']; has = rng.random() < 0.5
    if has:
        head.append(f'Molecular formula: {formula_text(D.CalcMolFormula(m))}.')
    blocks = [f'{s["adduct"]} {s["ce_txt"]}: <spec>' + json.dumps({'p': s['p'], 'pk': s['pk']}, separators=(',', ':')) + '</spec>' for s in sp]
    t = Chem.MolToSmiles(m, doRandom=True, canonical=False)
    return json.dumps({'messages': [dict(role='system', content=SYSTEM), dict(role='user', content='\n'.join(head + ([f'Instrument: {a.instr}.'] if a.instr else []) + ['Spectra:'] + blocks + ['SMILES of the molecule:'])), dict(role='assistant', content=t)], 'struct_idx': -1, 'lib': 'sim_npex_cache', 'has_formula': has})


if __name__ == '__main__':
    main()
