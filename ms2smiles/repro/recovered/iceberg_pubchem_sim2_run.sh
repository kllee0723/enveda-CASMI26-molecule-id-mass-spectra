#!/bin/bash
# raw ICEBERG simulation of pubchem_np_sim2_src.jsonl (1,489,647 new NP-like PubChem structures); rerun this script to
# resume (each worker continues from its shard_<k>.pos; same src and n_workers required)
cd /home/ri/Dev/CASMI
H=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np
for k in 0 1 2 3 4 5; do
  /home/ri/Dev/arc26/.venv/bin/python ms2smiles/sim_iceberg.py --raw --worker $k --n_workers 6 \
    --src $H/pubchem_np_sim2_src.jsonl --out_dir $H/sim2 --seed 1 --na_frac 0.3 >> $H/sim2/worker_$k.log 2>&1 &
done
wait
echo "all workers exited $(date)" >> $H/sim2/run.log
