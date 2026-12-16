"""(11-17 user "mix3 独有的…结构 > 用最新的glacier重新模拟，然后训v7" -> "mix3 见过的 233 万") Structure list for the GLACIER re-simulation of the PubChem-NP
structures mix3 trained on: the union of pubchem_np_sim_src (1M, v4's ICEBERG source) and pubchem_np_sim2_src (1.49M, v5's), SMILES from pubchem_np.parquet
(pubchem_np_filter.py: tier rows with RDKit NP-likeness >= 1.0), deduplicated by InChIKey-14, eval keys excluded (v13g_mix2/exclude_ik14.json +
pretrain_v1/exclude_keys.json, as ext3m_list.py). Output <out>/structures.jsonl {smiles, ik14} for acq_plan5.py.
  python ms2smiles/pcnp_list.py <out dir>"""
import json, os, sys
import pandas as pd
P = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np'; B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
keys = set(pd.read_parquet(P + '/pubchem_np_sim_src_meta.parquet', columns=['inchikey14']).inchikey14) | set(pd.read_parquet(P + '/pubchem_np_sim2_src_meta.parquet', columns=['inchikey14']).inchikey14)
a = pd.read_parquet(P + '/pubchem_np.parquet', columns=['inchikey14', 'smiles']); a = a[a.inchikey14.isin(keys)].drop_duplicates('inchikey14')
ex = set(json.load(open(f'{B}/v13g_mix2/exclude_ik14.json'))) | set(json.load(open(f'{B}/pretrain_v1/exclude_keys.json'))); n0 = len(a); a = a[~a.inchikey14.isin(ex)]
with open(out + '/structures.jsonl', 'w') as f:
    for r in a.itertuples(): f.write(json.dumps({'smiles': r.smiles, 'ik14': r.inchikey14}) + '\n')
print(f'source keys {len(keys):,} | in pubchem_np {n0:,} | after eval exclusion {len(a):,} -> {out}/structures.jsonl')
