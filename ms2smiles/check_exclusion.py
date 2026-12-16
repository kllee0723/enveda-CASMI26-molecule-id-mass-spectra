"""(11-22 user "更新契约，防止再错") Data contract rule 15: after building training rows / structure lists, check the 11-21 split exclusion.
Inputs (any mix): chat-format training rows (.jsonl with "messages"; the answer SMILES = last line of the last message), structure lists (.jsonl with
"ik14" or "smiles"), or JSON lists of ik14 keys (keep_*.json).
Checks: eval v4 A/B molecules = 0 and exclude_ab_v1 keys (A/B + neighbours: spectrum > 0.7 or 10k fingerprint T > 0.9) = 0 -> otherwise exit 1;
reports eval v4 C molecules and C neighbours (nbr_spec_C / nbr_fp_C / nbr_fp_pc_C) kept (they SHOULD be present: C stays in training).
  --ab_only      : (11-26) only the A/B molecules must be 0 (exclude_ab_v1 hits reported)
  --ab_invisible : (11-27) GLACIER.md 11-27 box: A/B molecules = 0 AND no A/B-derived npex-range structure without an A/B-independent source
  CASMI venv: python ms2smiles/check_exclusion.py [--ab_only | --ab_invisible] FILE [FILE ...]"""
import glob, json, os, sys
from multiprocessing import Pool
import pandas as pd
E = '/home/ri/Dev/CASMI/work/ms2smiles/eval_v4'


def ik(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s) if s else None
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None


def keys_of(path):
    if path.endswith('.json'): return set(json.load(open(path))), 'ik14 list'
    ks, smi = set(), []
    for l in open(path):
        d = json.loads(l)
        if 'ik14' in d: ks.add(d['ik14'])
        elif 'messages' in d: smi.append(d['messages'][-1]['content'].strip().split('\n')[-1])
        elif 'smiles' in d: smi.append(d['smiles'])
    if smi:
        with Pool(12) as p: ks |= {k for k in p.map(ik, list(dict.fromkeys(smi)), chunksize=2000) if k}
    return ks, 'rows / structures'


h = pd.read_parquet(f'{E}/holdout.parquet'); AB = set(h[h.group.isin(['A', 'B'])].inchikey14); C = set(h[h.group == 'C'].inchikey14)
EX = set(json.load(open(f'{E}/exclude_ab_v1.json')))
CN = set()
for f in ('nbr_spec_C', 'nbr_fp_C', 'nbr_fp_pc_C'):
    if os.path.exists(f'{E}/{f}.parquet'): CN |= set(pd.read_parquet(f'{E}/{f}.parquet', columns=['inchikey14']).inchikey14)
CN -= EX
AB_INV = '--ab_invisible' in sys.argv   # (11-27 user "假设看不到") A/B invisible: A/B molecules = 0 AND A/B-derived npex-range structures (ab_derived_v1.json) = 0; exclude_ab_v1 reported only
DER = set(json.load(open(f'{E}/ab_derived_v1.json'))) if AB_INV else set()
if AB_INV:   # (11-27 user "7") an A/B-derived key is fine when an A/B-independent source also holds it: COCONUT / COCONUT nbr / PubChem-NP stores
    #          (their A/B-invisible lists), the C-seed 0.40 pool (sim_c40/pool.parquet) or the real libraries (structs.parquet); only the rest fails
    _B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'; _ALLOW = set()
    for _st in ('coconut', 'alt_coconut', 'nbr', 'nbr07', 'nbr50', 'alt_nbr', 'alt_nbr07', 'pcnp'):
        _f = f'{_B}/ab_invisible_v1/{_st}.jsonl'
        if os.path.exists(_f) and os.path.getsize(_f): _ALLOW |= set(pd.read_json(_f, lines=True).ik14)
    _ALLOW |= set(pd.read_parquet(f'{_B}/sim_c40/pool.parquet', columns=['ik14']).ik14) | set(pd.read_parquet('/home/ri/Dev/CASMI/work/structs.parquet', columns=['inchikey14']).inchikey14)
    # (12-09 user "不依赖AB的原则呢？") LOTUS-seeded search (sim_lotus07: seeds = LOTUS minus A/B, neighbours from the PubChem tier) is an A/B-independent source too
    for _f in (f'{_B}/sim_lotus07/lotus_seeds.json', f'{_B}/sim_lotus07/structures_new_b.jsonl', f'{_B}/sim_lotus07r/structures_new_b.jsonl',
               f'{_B}/sim_lotus07/full/structures.jsonl'):   # (12-09) + the second pick; + the full LOTUS-seed search (seeds ∩ A/B = 0, 5 r5l keys only there)
        if os.path.exists(_f): _ALLOW |= set(json.load(open(_f))) if _f.endswith('.json') else set(pd.read_json(_f, lines=True).ik14)
    DER -= _ALLOW
AB_ONLY = '--ab_only' in sys.argv or AB_INV   # (11-26 user "不有意剔除ab") new data: only the A/B molecules themselves must be 0; exclude_ab_v1 hits reported, not failed
bad = 0
for path in [x for x in sys.argv[1:] if not x.startswith('--')]:
    ks, kind = keys_of(path); ab, ex, c, cn = len(ks & AB), len(ks & EX), len(ks & C), len(ks & CN)
    dv = len(ks & DER); flag = 'OK' if ab == 0 and dv == 0 and (AB_ONLY or ex == 0) else 'FAIL'; bad += flag == 'FAIL'
    print(f'{flag} {os.path.basename(path)} ({kind}): structures {len(ks):,} | A/B molecules {ab} | exclude_ab_v1 hits {ex} |' + (f' A/B-derived hits (no A/B-independent source) {dv:,} |' if AB_INV else '') + f' C molecules kept {c} / {len(C)} | C neighbours kept {cn:,} / {len(CN):,}', flush=True)
sys.exit(1 if bad else 0)
