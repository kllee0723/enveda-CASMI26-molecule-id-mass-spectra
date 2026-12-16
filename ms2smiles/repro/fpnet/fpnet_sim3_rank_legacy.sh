#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND.
#
# LEGACY lineage of wuliaokaola/casmi26-fpnet-rank / fpnet_rank_sim3_final.pt (e2e submissions 11-21 .. 11-24, fusions up to 11-25).
# The dataset is still ATTACHED to the current submissions, but no code path reads it any more (production_real replaced it on 11-24/25),
# see ms2smiles/REPRODUCE_FPNET.md section 2. Kept for completeness of historical submissions.
#
# Sources: $C/fpnet_sim3/prep.sh, $C/fpnet_sim3/train.sh (originals still on the HDD), and the rank command recovered from the
# 11-21 session transcript (logs/fpnet_rank_sim3.out = its output). Stage 0 (fpnet_sim2/work, the real-spectrum part) was built by
# ms2smiles/fpnet_sim_prep.py / fpnet_sim_prep2.py; its exact command was not recovered (gap).
set -euo pipefail
C=${C:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi}; AP=${AP:-/home/ri/Dev/arc26/.venv/bin/python}
RUN=${RUN:-$C/fpnet_sim3_rebuild}; OUT_RANK=${OUT_RANK:-$C/fpnet_rank_sim3_rebuild}; STAGE=${STAGE:-all}
cd /home/ri/Dev/CASMI; mkdir -p $RUN
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

# 1 data (orig. prep.sh 11-11): copy fpnet_sim2/work (real spectra) and rebuild the simulated part from sim2/{npex,coconut}
#   -> real 2,539,608 + simulated 6,786,541 spectra (1,594,221 structures). DEVIATION: needs $C/fpnet_sim2/work as input.
#   GAP (checked 12-11): $C/ms2smiles/sim2/{npex,coconut} no longer exist; $C/fpnet_sim3/work (the built result) still exists.
if want 1; then
  cp -r $C/fpnet_sim2/work $RUN/work
  taskset -c 8-23 nice -n 19 $AP -W ignore ms2smiles/fpnet_sim_prep_fix.py $RUN $C/fpnet_cmp/v3/code $C/ms2smiles/sim2/npex $C/ms2smiles/sim2/coconut > $RUN/prep_fix.log 2>&1
fi
# 2 base (orig. train.sh 11-11): 5 h wall clock (LR schedule tied to wall time -> not step-reproducible), default holdout 'hold'
#   (eval v4 A / B / C held out) -> full5h_final.pt (dataset wuliaokaola/casmi26-fpnet-sim3, standalone LB 0.371)
if want 2; then
  taskset -c 0-13 $AP -W ignore ms2smiles/fpnet_sim_train2.py --code $C/fpnet_cmp/v3/code --run $RUN --hours 5 --eval_every 20000 --eval_groups 3000 --workers 12 --tag full5h > $RUN/train_full5h.log 2>&1
fi
# 3 rank (11-21): 1 epoch ranking loss on the data/train.parquet timsTOF library (1,117,899 spectra / 177,186 structures, every local
#   eval molecule excluded), lists = own structure + <= 200 same-formula library structures (top-up 50), z-normalised f . z x 4,
#   LR 1e-5, BS 32 -> 34,935 steps -> fpnet_rank_final.pt (copied as fpnet_rank_sim3_final.pt)
if want 3; then
  mkdir -p $OUT_RANK
  FPNET_BASE=$RUN/full5h_final.pt PYTHONPATH=ms2smiles taskset -c 16-23 $AP -W ignore ms2smiles/fpnet_rank_offline.py $OUT_RANK > $OUT_RANK/fpnet_rank_sim3.out 2>&1
fi
