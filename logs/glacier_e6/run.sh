#!/bin/bash
# GLACIER e6 (11-10, user: "开训 e6"): next base candidate. From e5 (base4_lr5e5/ft_b4lr5e5.pt, A 0.7436, depth 3) with the depth-4 head (head LR x10), on the filtered pool5
# (make_data.py: 2 epoch draws, Orbitrap ce = NaN, ion trap / unknown instruments out), LR 5e-5, batch 32, npex C x80, --ce_nan (rows without an energy). Base contract: no npex A/B.
# Then per-CE eval, paired against e5 (first weight), with e3d4 for reference. Several things change at once against e5 (depth 4, pool, filters, CE policy): this is a candidate, not an ablation.
M=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke; O=$M/e6; cd /home/ri/Dev/CASMI; PY="taskset -c 0-7 /home/ri/Dev/arc26/.venv/bin/python"
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "rows"; taskset -c 8-23 /home/ri/Dev/arc26/.venv/bin/python $O/make_data.py > $O/make_data.log 2>&1 || { stamp "rows failed"; exit 1; }; cat $O/make_data.log
N=$(wc -l < $O/train.jsonl); steps=$((N / 32)); stamp "train $N rows, $steps steps"
$PY -W ignore ms2smiles/glacier_ft.py $O --init $M/base4_lr5e5/ft_b4lr5e5.pt --depth4 --new_lr_mult 10 --ce_nan --steps $steps --lr 5e-5 --bs 32 --eval_every 5000 --extra_rep 80 --seen_n 1000 --out ft_e6.pt > $O/train.log 2>&1 || { stamp "train failed"; exit 1; }
stamp "eval by CE (baseline e5)"; $PY -W ignore ms2smiles/glacier_ce_eval.py $M/base4_lr5e5/ft_b4lr5e5.pt $O/ft_e6.pt $M/base4_lr5e3d4/ft_e3d4.pt > $O/ce_eval.log 2>&1; grep -v "Warn\|nested" $O/ce_eval.log
stamp "all done"
