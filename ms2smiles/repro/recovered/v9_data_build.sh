#!/bin/bash
# v9 data: v7 rows (already formula-first) + sim2_rows_adp + sim1raw_rows_adp made formula-first, then 50:50 canonical / random
cd /home/ri/Dev/CASMI
set -e
.venv/bin/python ms2smiles/formula_first_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/sims_ff.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np/sim2_rows_adp.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np/sim1raw_rows_adp.jsonl
cat /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/train_v7_ff.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/sims_ff.jsonl > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/all_ff.jsonl
wc -l /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/sims_ff.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/all_ff.jsonl
.venv/bin/python ms2smiles/canon_mix.py build --src /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/v9_data/all_ff.jsonl --n 100000000 --seed 13 --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/train_v9_mix.jsonl
SMALL_VOCAB_OUT=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/small_vocab2 CUDA_VISIBLE_DEVICES= /home/ri/Dev/arc26/.venv/bin/python ms2smiles/small_vocab.py verify --workers 8 --rows 20000 --stride 100 --data /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/train_v9_mix.jsonl
echo "build done $(TZ=Asia/Tokyo date +%T)"
