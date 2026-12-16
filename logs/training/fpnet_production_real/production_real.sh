#!/bin/bash
# (11-24 user "从rerank起训 production") production = continue from rerank_real (clean rerank + real 16/32, pubpool A 0.772 / B 0.756), ALL data (A/B and
# neighbours back in as positives and negatives), hard negatives NHARD 16 read by pread (HARDNEG_PREAD, no mmap page cache), priority rows = real spectra
# ∪ A/B + neighbour spectra (prio_real_ab_rows.npy, 2,539,784) 16 of every 32, 0.1 epoch, LR 1e-5. Runs alone on the GPU. No local eval (sees A/B).
cd /home/ri/Dev/CASMI; C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; F=$C/fpnet_oldsim_b; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "train"; ALL=1 FPW=$F HARDNEG=/home/ri/Dev/CASMI/work/ms2smiles/hardneg_oldab_prod NHARD=16 HARDNEG_MMAP=1 HARDNEG_PREAD=1 RANK_EPOCHS=0.1 PRIO_ROWS=$F/work/prio_real_ab_rows.npy PRIO_N=16 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7 $AP -W ignore ms2smiles/fpnet_rank_sim.py $F/production_real $F/rerank_real/fpnet_rank_final.pt > $F/production_real.log 2>&1 || { stamp "train FAILED"; tail -5 $F/production_real.log; exit 1; }
stamp "all done -> $F/production_real/fpnet_rank_final.pt"
