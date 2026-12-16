#!/bin/bash
# raw GLACIER simulation of the 2.33M PubChem-NP structures (sim1raw + sim2 sources, deduplicated, no fold 0), added to the ICEBERG sims, then training rows in the v10 spec; rerun to resume
cd /home/ri/Dev/CASMI
for k in 0 1 2 3 4 5; do
  nice -n 5 /home/ri/Dev/arc26/.venv/bin/python ms2smiles/sim_glacier.py --worker $k --n_workers 6 --src /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier_raw/structures.jsonl --out_dir /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier_raw --seed 7 --na_frac 0.3 >> /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier_raw/worker_$k.log 2>&1 &
done
wait
echo "$(TZ=Asia/Tokyo date +%T) raw done: $(cat /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier_raw/shard_*.jsonl | wc -l) rows"
.venv/bin/python ms2smiles/build_sim_rows.py --src_dir /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier_raw --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier/pubchem_gl_s2.jsonl --workers 12 --no_mapper --h2o_frac 0 --na_keep 1.0 --policy work/ms2smiles/adduct_policy.json --tims_ces --seed 2 2>&1 | tail -1
echo "$(TZ=Asia/Tokyo date +%T) all done: $(wc -l < /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_pubchem_glacier/pubchem_gl_s2.jsonl) rows"
