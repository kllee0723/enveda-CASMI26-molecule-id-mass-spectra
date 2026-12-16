#!/bin/bash
# (11-22 user "base，rerank，production，不要再多了" / "0.38 epoch，同意" / "production段可以优先从a，b近邻抽吗？") after hardneg_now.sh + base2ep.sh:
# (1) rerank = clean (hold / drop excluded as positives and negatives) + hard negatives (NHARD 16 of the nearest 32, bank memmap on the SSD), from oldab2ep_final.pt,
# 0.38 epoch, BS 32, LR 1e-5; (2) production = continue from (1), ALL data + same hard negatives + A/B + neighbour spectra (203k, prio_ab_rows.npy) 2 of every 32, 0.38 epoch. No npex fine-tune.
# DRAFT: runs only with START=1 (user approval).
[ "$START" = "1" ] || { echo "draft: set START=1 after the user approves"; exit 1; }
C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; F=$C/fpnet_oldsim_b; H=/home/ri/Dev/CASMI/work/ms2smiles/hardneg_oldab_prod; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }; cd /home/ri/Dev/CASMI
until grep -q "all done\|FAILED\|failed" $F/hardneg_now.out 2>/dev/null; do sleep 60; done
grep -q "all done" $F/hardneg_now.out || { stamp "hard-negative scan failed -> stop"; exit 1; }
until grep -q "all done\|FAILED" $F/base2ep.out 2>/dev/null; do sleep 60; done; grep -q "all done" $F/base2ep.out || { stamp "base 2ep failed -> stop"; exit 1; }
export FPW=$F HARDNEG=$H NHARD=16 HARDNEG_MMAP=1 RANK_EPOCHS=0.38 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp "1 rerank (clean + hard negatives)"; taskset -c 0-13 $AP -W ignore ms2smiles/fpnet_rank_sim.py $F/rerank $F/oldab2ep_final.pt 110000 > $F/rerank.log 2>&1 || { stamp "rerank FAILED"; tail -5 $F/rerank.log; exit 1; }
stamp "2 production (from rerank, ALL data + hard negatives, A/B + neighbour spectra 2 of 32 per batch)"; ALL=1 PRIO_ROWS=$F/work/prio_ab_rows.npy PRIO_N=2 taskset -c 0-13 $AP -W ignore ms2smiles/fpnet_rank_sim.py $F/production $F/rerank/fpnet_rank_final.pt 110000 > $F/production.log 2>&1 || { stamp "production FAILED"; tail -5 $F/production.log; exit 1; }
stamp "all done -> $F/production/fpnet_rank_final.pt"
