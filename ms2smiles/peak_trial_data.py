"""Peak-count trial from the base model: real spectra only, eval set v4 removed (drop_rows.npy), top 32 or 64 peaks per spectrum. Same seed, so both arms draw
the same structures, spectra, formula flags and SMILES spellings; only the peak cut differs.
  .venv/bin/python -W ignore ms2smiles/peak_trial_data.py <out dir> <max peaks> [intensity floor, default build_data.FLOOR]
Writes train_p<k>.jsonl and val_all_p<k>.jsonl (the 1,200 molecules, canonical target, true formula, holdout order).
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / 'ms2smiles'), str(ROOT)]
import build_data as bd
from train_fp import neutral_mass, WORK


def main():
    out, k = Path(sys.argv[1]), int(sys.argv[2]); bd.MAX_PEAKS = k; bd.ATOM_COUNTS = True
    if len(sys.argv) > 3:
        bd.FLOOR = float(sys.argv[3])
    meta = pd.read_parquet(WORK / 'meta.parquet'); st = pd.read_parquet(WORK / 'structs.parquet'); p = np.load(WORK / 'peaks.npz')
    nm = neutral_mass(meta.precursor_mz.values, meta.adduct.values)
    bd.G.update(peaks=(p['indptr'], p['mz'], p['intensity']), prec=meta.precursor_mz.values, nmass=nm, adduct=meta.adduct.fillna('unknown').values, ce=meta.ce.values, positive=meta.ionization_mode.eq('positive').values)
    if os.environ.get('PT_CE_LIST'):   # (11-13) merged collision energies as lists in the prompt (GLACIER.md rule 11), same rows otherwise
        import pyarrow.parquet as _pq
        _L = _pq.read_table(ROOT / 'data' / 'train.parquet', columns=['collision_energy_ev']).column(0).to_pylist(); assert len(_L) == len(meta)
        bd.G['ce_txt'] = np.array([bd.ce_text(l, c) for l, c in zip(_L, meta.ce.values)], dtype=object)
    ok = ~np.isnan(nm); keep = ok.copy()
    if not os.environ.get('PT_NO_DROP'):   # (11-27 user "DreaMS 编码器接 0.8B" + "从干净起点训") PT_NO_DROP=1: no eval-v4 drop (A/B/C); the A/B-invisible PT_STRUCT_FILE removes the A/B molecules only (GLACIER.md 11-27 box)
        keep[np.load(WORK / 'ms2smiles/eval_v4/drop_rows.npy')] = False
    if os.environ.get('PT_TEST_ADDUCTS'):   # (11-13 dreams_mix4) only the 10 test adducts in training rows (build_data --test_adducts); val unchanged
        keep &= np.isin(bd.G['adduct'], bd.TEST_ADDUCTS); print('PT_TEST_ADDUCTS: kept', int(keep.sum()), 'spectra', flush=True)
    df = pd.DataFrame({'row': np.flatnonzero(keep), 's': meta.struct_idx.values[keep], 'lib': meta.ingest_lib.values[keep]})
    grp = df.groupby(['s', 'lib']).row.apply(np.asarray).reset_index()
    if os.environ.get('PT_STRUCT_FILE'):   # (11-13 dreams_mix4) build_data --struct_file: train only on these structures (non-npex libs; npex list for enveda-np-examples)
        import json as _js; _sf = _js.load(open(os.environ['PT_STRUCT_FILE']))
        grp = grp[(grp.s.isin(_sf['train']) & grp.lib.ne('enveda-np-examples')) | (grp.s.isin(_sf['npex']) & grp.lib.eq('enveda-np-examples'))]; print('PT_STRUCT_FILE: groups', len(grp), flush=True)
    smi, form = st.normalized_smiles.values, st.formula.values
    items = list(zip(grp.row, smi[grp.s], form[grp.s], grp.s, grp.lib))
    jobs = [(items[i:i + 2000], True, 7000 + j + int(os.environ.get('PT_SEED', 0))) for j, i in enumerate(range(0, len(items), 2000))]  # PT_SEED: another draw of spectra and formula flags
    H = pd.read_parquet(WORK / 'ms2smiles/eval_v4/holdout.parquet'); sid, lib = meta.struct_idx.values, meta.ingest_lib.values
    by = {}
    for r in np.flatnonzero(ok):
        by.setdefault((int(sid[r]), lib[r]), []).append(r)
    vi = [(np.asarray(by[(r.struct_idx, r.query_lib)]), smi[r.struct_idx], form[r.struct_idx], r.struct_idx, r.query_lib) for r in H.itertuples()]
    with Pool(int(os.environ.get("PT_POOL", 20))) as mp:   # (12-01) PT_POOL: fewer workers for small builds (worker-memory-oom)
        tr = [x for part in mp.map(bd.make_rows, jobs) for x in part]
        va = [x for part in mp.map(bd.make_rows, [(vi[i:i + 100], False, 9000 + i) for i in range(0, len(vi), 100)]) for x in part]
    assert len(va) == len(H) and [x['struct_idx'] for x in va] == H.struct_idx.tolist()
    with open(out / f'train_p{k}.jsonl', 'w') as f:
        for x in tr:
            f.write(json.dumps(x) + '\n')
    with open(out / f'val_all_p{k}.jsonl', 'w') as f:
        for x, r in zip(va, H.itertuples()):
            x |= dict(vset=r.vset, cls=int(r.cls), group=r.group, clean=True); f.write(json.dumps(x) + '\n')
    n = [x['messages'][1]['content'].count('],[') + x['messages'][1]['content'].count('<spec>') for x in tr[:20000]]
    print(f'p{k}: train {len(tr):,} rows, val {len(va)}, peaks per row mean {np.mean(n):.0f} q99 {np.percentile(n, 99):.0f} max {max(n)}', flush=True)


if __name__ == '__main__':
    main()
