#!/bin/bash
# GLACIER mode C production (user 11-12 17:50 "glacier 的 c 组，制作生产版"; rule 10): init mce4/ft_C.pt (base), npex A+B+C x20 + equal replay from mce4,
# LR 1e-5, bs 16, one pass (2,932 steps), eval (tims only) at start and end. Starts when the local GPU is free (after the v3 e2e run).
M=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke; D=$M/mce4/prod; W=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval
cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
until grep -q "e2e exit" $W/v3/e2e/run.out 2>/dev/null; do sleep 30; done; stamp "GPU free (v3 e2e done)"
N=$(( $(wc -l < $D/train.jsonl) / 16 )); stamp "train C production: $N steps"
taskset -c 0-7 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/glacier_ft_mce.py $D --mode C --init $M/mce4/ft_C.pt --steps $N --lr 1e-5 --bs 16 --eval_every $N --workers 6 --out ft_C_prod.pt > $D/train_C.log 2>&1
stamp "exit $?"; ls -la $D/ft_C_prod.pt; sha256sum $D/ft_C_prod.pt
