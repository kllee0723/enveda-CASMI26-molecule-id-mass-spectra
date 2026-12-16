#!/bin/bash
# (11-23 user "只在production段提高真实谱是否有效" -> "做") clean experiment: continue the clean rerank 0.1 epoch with 16 of every 32 lists from REAL
# spectra (prio_real_rows.npy, A/B hold / drop removed), hard negatives as the rerank (bank keys decoded -> A/B removed), then public-pool eval vs the rerank.
cd /home/ri/Dev/CASMI; C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; F=$C/fpnet_oldsim_b; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "train"; FPW=$F HARDNEG=/home/ri/Dev/CASMI/work/ms2smiles/hardneg_oldab_prod NHARD=16 HARDNEG_MMAP=1 RANK_EPOCHS=0.1 PRIO_ROWS=$F/work/prio_real_rows.npy PRIO_N=16 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 8-13 $AP -W ignore ms2smiles/fpnet_rank_sim.py $F/rerank_real $F/rerank/fpnet_rank_final.pt > $F/rerank_real.log 2>&1 || { stamp "train FAILED"; tail -5 $F/rerank_real.log; exit 1; }
stamp "eval"; MODELS="rerank + real 16/32 (0.1 ep)=$F/rerank_real/fpnet_rank_final.pt;rerank (clean)=$F/rerank/fpnet_rank_final.pt;old sim3 base (LB 0.371)=$C/fpnet_sim3/full5h_final.pt;old sim3 rerank (in e2e)=$C/kaggle_fpnet_rank/fpnet_rank_sim3_final.pt" \
  OUT_CSV=$F/eval_pubpool_rerank_real.csv taskset -c 14-21 $AP -W ignore ms2smiles/fpnet_pubpool_eval.py > $F/eval_pubpool_rerank_real.log 2>&1; tail -5 $F/eval_pubpool_rerank_real.log
stamp "all done"
