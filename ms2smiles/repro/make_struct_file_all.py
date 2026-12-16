"""Regenerate struct_file_all.json: every structure of the competition train set plus all enveda-np-examples structures.

Input: work/structs.parquet and work/meta.parquet written by ms2smiles/prep.py from the competition train.parquet.
Output json {"train": [0 .. n_structs-1], "npex": sorted struct_idx of enveda-np-examples rows}; build_data.py --struct_file
then trains on all non-npex spectra of "train" and the npex spectra of "npex", i.e. on every spectrum (no fold held out).
Verified 12-15 identical (as JSON) to the list used for mix4prod / cont2prod (275,810 train, 250 npex)."""
import json, sys
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else 'struct_file_all.json'
n = len(pd.read_parquet('work/structs.parquet', columns=['formula']))
meta = pd.read_parquet('work/meta.parquet', columns=['struct_idx', 'ingest_lib'])
npex = sorted({int(x) for x in meta.struct_idx[meta.ingest_lib == 'enveda-np-examples']})
json.dump({'train': list(range(n)), 'npex': npex}, open(out, 'w'))
print(f'{out}: train {n:,}, npex {len(npex)}')
