#!/bin/bash
# (11-22 user "先把base改成2epoch，这样可以和其它并行") base by EPOCHS (2 x training spectra / 256 steps) instead of 5 h wall time, resumed from the
# 5-h run's step-20000 weights (oldab5h_s20000.pt; optimizer fresh, LR re-warmed 2,000 steps); same data / settings otherwise. The hard-negative scan
# runs in parallel on the same GPU (hardneg_now.sh) -> epoch-based length keeps the model independent of the slowdown.
C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; F=$C/fpnet_oldsim_b; cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "base 2 epochs (resume step 20000)"; taskset -c 0-13 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/fpnet_sim_train2.py --code $C/fpnet_cmp/v3/code --run $F --epochs 2 --resume $F/oldab5h_s20000.pt \
  --eval_every 20000 --eval_groups 3000 --workers 12 --holdout hold,drop --tag oldab2ep > $F/train_oldab2ep.log 2>&1 || { stamp "train FAILED"; tail -5 $F/train_oldab2ep.log; exit 1; }
stamp "all done -> $F/oldab2ep_final.pt"
