"""RECONSTRUCTED 12-11, see ms2smiles/REPRODUCE_E2E_MIX.md. Rebuilds the eval exclusion list of the mix2 / mix3 / mix4 data
(the lost v13g_mix2/exclude_ik14.json, 2,091 InChIKey first blocks), consumed by cache_rows.py / sim3_rows.py --exclude_ik14.

Recipe (recovered, not from the original script): union of
  - eval v3 structures: struct_idx of work/ms2smiles/val_eval_{predf,predf1,predf2,nof}_fold0_v3.jsonl + val_fold0_v3_500.jsonl,
    mapped to inchikey14 through work/structs.parquet (prep.py)                                    -> 994 keys
  - eval v4 holdout molecules (groups A/B/C): work/ms2smiles/eval_v4/holdout.parquet .inchikey14   -> 1,200 keys
Sources: task_archive_2026-11-19.md (v13g_npex05 "eval v3, eval v4 truths excluded"), logs/e2e_mix5/rows.out ("exclude keys 2091").
Check (12-11): the union equals, as a set, the surviving copy made for the same purpose two hours before mix2
(ms2smiles/v13g_npex05/exclude_ik14.json on the HDD, 2,091 keys): 0 missing, 0 extra. --check repeats that comparison.

  CASMI venv: python ms2smiles/repro/build_exclude_ik14_mix2.py --out <keys.json> [--check <reference.json>]
"""
import argparse, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'work' / 'ms2smiles'
V3 = ('val_eval_predf_fold0_v3', 'val_eval_predf1_fold0_v3', 'val_eval_predf2_fold0_v3', 'val_eval_nof_fold0_v3', 'val_fold0_v3_500')
REF = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v13g_npex05/exclude_ik14.json'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--check', nargs='?', const=REF)
    a = ap.parse_args()
    structs = pd.read_parquet(ROOT / 'work' / 'structs.parquet', columns=['inchikey14'])
    idx = set()
    for f in V3:
        with open(W / f'{f}.jsonl') as fh:
            idx |= {int(json.loads(l)['struct_idx']) for l in fh}
    k3 = {structs.inchikey14.iloc[i] for i in idx}
    k4 = set(pd.read_parquet(W / 'eval_v4' / 'holdout.parquet', columns=['inchikey14']).inchikey14)
    keys = sorted(k3 | k4)
    json.dump(keys, open(a.out, 'w'))
    print(f'eval v3 {len(k3)} + eval v4 {len(k4)} -> {len(keys)} keys -> {a.out}', flush=True)
    if a.check:
        ref = set(json.load(open(a.check)))
        print(f'check vs {a.check}: reference {len(ref)}, missing {len(ref - set(keys))}, extra {len(set(keys) - ref)}', flush=True)
        assert ref == set(keys), 'reconstruction differs from the reference list'


if __name__ == '__main__':
    main()
