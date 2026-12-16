"""Restore the mix3 simulation cache (ms2smiles/sim2/{npex,coconut}, deleted 11-27) from the FPNet pack.

Why this works (REPRO_PLAN.md §2.1 item 2, verified 12-15): `fpnet_sim2/work` was packed on 11-11 05:28 from exactly
those caches, before the 12:26 Na / formic-acid re-simulation and before mix3 started training at 06:30, and holds
6,764,323 simulated spectra (`lib == 11`) over the 10 test adducts. `fpnet_sim3` cannot be used instead: eight
adducts are identical row by row there, but [M+Na]+ and [M+CH2O2-H]- are newer spectra.

What the pack stores and how it is inverted
  pack:   it = (sqrt(I/max))**2 renormalised to max 1, float32; mz float32; peaks kept where it >= 1e-3 and
          mz <= precursor + 2 Da; spectra with fewer than 3 kept peaks dropped (fpnet_sim_prep_fix.py l.27-29)
  cache:  pk = [[round(mz, 4), round(sqrt(it), 4)], ...] sorted by m/z, one record per structure and adduct with
          every collision energy, `nm` from RDKit, `p` = precursor m/z (tt_sim.py peaks() / l.72)

Information lost, and why the training rows are unaffected
  - peaks below it 1e-3 are gone: sqrt(1e-3) = 0.032, far below cache_rows.py's draw() floor of 0.1 [I];
  - spectra with fewer than 3 peaks are gone: cache_rows.py drops those as well (`len(pk) >= 3`) [I].
Remaining differences, to be recorded as the delta of this rebuild
  - peaks above precursor + 2 Da were removed by the pack (rule 13 removes them later anyway, but not identically);
  - the FPNet hold-out set is 17 structures larger than mix3's exclusion table;
  - m/z is float32 in the pack, so the 4th decimal can differ by one unit;
  - one shard per adduct instead of six, so cache_rows.py's RNG stream (random SMILES, 4-spectra draw) differs.

Usage
  .venv/bin/python ms2smiles/repro/restore_sim2_from_fpnet.py --pack <fpnet_sim2/work> --plan logs/sim_plan_v2/plan_npex.jsonl \
      --out <cache dir>/npex [--count_only]
Then build the rows exactly as the original chain:
  ms2smiles/repro/build_mix3_data.sh with $OUT/sim2/{npex,coconut} already in place (no RESIM).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']   # = casmi.chem.ADDUCT_LIST[:10]


def canon_many(smis, procs=8):
    from multiprocessing import Pool
    with Pool(procs) as p:
        return p.map(_canon, smis, chunksize=4000)


def _canon(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True, help='fpnet_sim2/work directory')
    ap.add_argument('--plan', required=True, help='logs/sim_plan_v2/plan_{npex,coconut}.jsonl')
    ap.add_argument('--out', required=True, help='cache directory to write (adduct_*/shard_0.jsonl + plan_sorted.jsonl + structures.jsonl)')
    ap.add_argument('--count_only', action='store_true', help='report what would be written, write nothing')
    a = ap.parse_args()
    W = Path(a.pack)

    plan = [json.loads(l)['smiles'] for l in open(a.plan)]
    print(f'plan {len(plan):,} structures', flush=True)
    pc = canon_many(plan)
    raw_idx, canon_idx = {}, {}
    for i, (s, c) in enumerate(zip(plan, pc)):
        raw_idx.setdefault(s, i)
        if c is not None:
            canon_idx.setdefault(c, i)

    # train_structs.smiles is the plan spelling for ~93 % of the rows and a canonical one for the rest
    # (fpnet_sim_prep_fix.py matched the cache records the same way, raw first then canonical)
    st = pq.read_table(W / 'train_structs.parquet', columns=['sid', 'smiles']).to_pydict()
    sid2pi, sid2smi = {}, {}
    miss_sid, miss_smi = [], []
    for sid, smi in zip(st['sid'], st['smiles']):
        i = raw_idx.get(smi)
        if i is None:
            miss_sid.append(sid); miss_smi.append(smi); continue
        sid2pi[sid] = i
        sid2smi[sid] = smi
    if miss_smi:
        for sid, smi, c in zip(miss_sid, miss_smi, canon_many(miss_smi)):
            i = canon_idx.get(c) if c is not None else None
            if i is not None:
                sid2pi[sid] = i
                sid2smi[sid] = smi
    print(f'structures of this plan in the pack: {len(sid2pi):,}', flush=True)

    m = pq.read_table(W / 'spec_meta.parquet', columns=['lib', 'sid', 'adduct_ix', 'ce_mean', 'precursor_mz'])
    lib = m.column('lib').to_numpy()
    rows = np.flatnonzero(lib == 11)
    sid = m.column('sid').to_numpy()[rows]
    aix = m.column('adduct_ix').to_numpy()[rows]
    ce = m.column('ce_mean').to_numpy(zero_copy_only=False)[rows]
    prec = m.column('precursor_mz').to_numpy(zero_copy_only=False)[rows]
    pi = np.array([sid2pi.get(int(s), -1) for s in sid], np.int64)
    keep = pi >= 0
    print(f'simulated spectra {len(rows):,}, of this plan {int(keep.sum()):,}', flush=True)
    if a.count_only:
        for k in sorted(set(aix[keep].tolist())):
            n = int(((aix == k) & keep).sum())
            print(f'  adduct_ix {k:2d} {TEST_ADDUCTS[k] if k < 10 else "?":16s} {n:>9,}')
        return

    off = np.load(W / 'spec_off.npy', mmap_mode='r')
    mz = np.load(W / 'spec_mz.npy', mmap_mode='r')
    it = np.load(W / 'spec_it.npy', mmap_mode='r')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # plan_sorted.jsonl and structures.jsonl, as sim_cache2.py wrote them (cache_rows.py reads both)
    with open(out / 'plan_sorted.jsonl', 'w') as f:
        for s in plan:
            f.write(json.dumps({'smiles': s}) + '\n')
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    with open(out / 'structures.jsonl', 'w') as f:
        for s, c in zip(plan, pc):
            mol = Chem.MolFromSmiles(s)
            f.write(json.dumps({'smiles': s, 'ik14': Chem.MolToInchiKey(mol)[:14] if mol is not None else None}) + '\n')

    nm_cache = {}
    written = 0
    for k in sorted(set(aix[keep].tolist())):
        lab = TEST_ADDUCTS[k]
        sel = np.flatnonzero((aix == k) & keep)
        order = np.argsort(pi[sel], kind='stable')
        sel = sel[order]
        d = out / f'adduct_{lab}'
        d.mkdir(exist_ok=True)
        n_rec = 0
        with open(d / 'shard_0.jsonl', 'w') as f:
            cur_pi, cur = None, []
            def flush():
                nonlocal n_rec
                if not cur:
                    return
                s = sid2smi[int(sid[cur[0]])]
                if s not in nm_cache:
                    mol = Chem.MolFromSmiles(s)
                    nm_cache[s] = round(float(Descriptors.ExactMolWt(mol)), 4) if mol is not None else None
                if nm_cache[s] is None:
                    return
                S = []
                for r in sorted(cur, key=lambda r: float(ce[r])):
                    g = rows[r]
                    lo, hi = int(off[g]), int(off[g + 1])
                    pk = [[round(float(u), 4), round(float(np.sqrt(v)), 4)] for u, v in zip(mz[lo:hi], it[lo:hi])]
                    if len(pk) >= 3:
                        S.append({'adduct': lab, 'ce': float(ce[r]), 'p': round(float(prec[r]), 4), 'pk': pk})
                if S:
                    f.write(json.dumps({'smiles': s, 'nm': nm_cache[s], 'spectra': S}) + '\n')
                    n_rec += 1
            for r in sel:
                if pi[r] != cur_pi:
                    flush()
                    cur_pi, cur = pi[r], [r]
                else:
                    cur.append(r)
            flush()
        written += n_rec
        print(f'  {lab:16s} spectra {len(sel):>9,} -> records {n_rec:>9,}', flush=True)
    print(f'done: {written:,} cache records in {out}', flush=True)


if __name__ == '__main__':
    main()
