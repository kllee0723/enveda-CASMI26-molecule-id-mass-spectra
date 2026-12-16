"""Local test set v2 (user 11-12 10:50 "重建本地测试集，解决第二引擎 0.013 的问题"): molecules unseen by e2e mix3 (eval v3) and made as unseen as the
real test for BOTH engines. 60 tims (pool src 1 = training-only), 30 np src 1, 30 np src 3 (training + an external library -> stays findable,
class 2), 40 npex src 3. Their rows are removed from the training file (runtime library / engine-2 pool), and the src-1 entries of the prebuilt
main pool (casmi26-v2-pool pool_meta + pool_fp) are neutralised: structure / formula / fingerprint replaced by the mass-neighbour row (mass kept,
order kept, fragment arrays untouched); duplicates are dropped by the pipeline. -> local_eval/v2/{test.parquet, sample_submission.csv,
answers.csv, train_minus.parquet, pool_meta.parquet, pool_fp.npy}"""
import json, random, os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.dataset as ds, pyarrow.compute as pc
W = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval'; O = W + '/v2'; os.makedirs(O, exist_ok=True)
A = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool'
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
meta = pd.read_parquet(A + '/pool_meta.parquet'); src = dict(zip(meta.key, meta.src)); rng = random.Random(7)
def pick(g, s, n):
    ks = [k for k in json.load(open(f'{W}/eval_v3_{g}_ik14.json')) if src.get(k) == s]; rng.shuffle(ks); return [(k, g, s) for k in ks[:n]]
P = pick('tims', 1, 60) + pick('np', 1, 30) + pick('np', 3, 30) + pick('npex', 3, 40); keys = [k for k, _, _ in P]; info = {k: (g, s) for k, g, s in P}
d = ds.dataset('data/train.parquet')
t = d.to_table(filter=pc.field('inchikey14').isin(keys) & pc.field('adduct').isin(TEST_ADDUCTS)).to_pandas()
LIB = {'tims': ['enveda-180'], 'npex': ['enveda-np-examples']}
rows, ans = [], []
for i, (k, g) in enumerate(t.groupby('inchikey14')):
    grp, s = info[k]
    if grp in LIB: g = g[g.ingest_lib.isin(LIB[grp])]
    else: g = g[~g.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])]
    if not len(g): continue
    mid = f'V{i:04d}'; g = g.sample(frac=1, random_state=i).head(16)
    ans.append(dict(molecule_id=mid, inchikey14=k, smiles=g.normalized_smiles.iloc[0], group=grp, pool_src=s, n_spectra=len(g), libs=','.join(sorted(set(g.ingest_lib)))))
    for j, r in enumerate(g.itertuples()):
        rows.append(dict(molecule_id=mid, spectrum_id=f'{mid}_{j}', ms2_mzs=list(r.ms2_mzs), ms2_normalized_intensities=list(r.ms2_normalized_intensities), base_peak_intensity=r.base_peak_intensity,
                         adduct=r.adduct, ionization_mode=r.ionization_mode, instrument_type=r.instrument_type, precursor_mz=r.precursor_mz, collision_energy_orig=r.collision_energy_orig,
                         collision_energy_ev=list(r.collision_energy_ev) if r.collision_energy_ev is not None else None, collision_energy_orig_units=r.collision_energy_orig_units))
test = pd.DataFrame(rows); pq.write_table(pa.Table.from_pandas(test, schema=pq.read_schema('data/test.parquet'), preserve_index=False), O + '/test.parquet')
A_ = pd.DataFrame(ans); A_.to_csv(O + '/answers.csv', index=False)
pd.DataFrame(dict(molecule_id=A_.molecule_id, smiles=[';'.join(['CCO'] * 25)] * len(A_))).to_csv(O + '/sample_submission.csv', index=False)
print('molecules', len(A_), A_.groupby(['group', 'pool_src']).size().to_dict(), '| spectra', len(test), '| instruments', test.instrument_type.value_counts().head(5).to_dict(), flush=True)
# neutralise src-1 pool entries of the test molecules
fp = np.load(A + '/pool_fp.npy'); test_keys = set(A_.inchikey14); rows_ = meta.index[meta.key.isin(test_keys) & (meta.src == 1)].tolist(); bad = set(meta.index[meta.key.isin(test_keys)])
m2 = meta.copy(); n = 0
for i in rows_:
    j = next((x for x in (i - 1, i + 1, i - 2, i + 2, i - 3, i + 3) if 0 <= x < len(meta) and x not in bad), None)
    if j is None: continue
    for c in ('key', 'smiles', 'formula', 'n_heavy', 'src', 'train_sid', 'np_likeness'): m2.at[i, c] = meta.at[j, c]
    fp[i] = fp[j]; n += 1
m2.to_parquet(O + '/pool_meta.parquet', index=False); np.save(O + '/pool_fp.npy', fp)
print('pool rows neutralised', n, '| test keys still in pool:', int(m2.key.isin(test_keys).sum()), '(src 3 kept on purpose)', flush=True)
wr = None; n = 0; vs = pa.array(list(test_keys))
for b in d.to_batches(batch_size=50000):
    b = b.filter(pc.invert(pc.is_in(b.column('inchikey14'), value_set=vs)))
    if wr is None: wr = pq.ParquetWriter(O + '/train_minus.parquet', b.schema)
    wr.write_batch(b); n += b.num_rows
wr.close(); print('train_minus rows', n)
