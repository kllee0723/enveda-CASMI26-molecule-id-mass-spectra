#!/bin/bash
# (11-22 user "production，从rerank版续训，加入全部数据,不剔除,难反例。可行？ / 准备排序版的数据") hard-negative table for the rank stage of the old-sim FPNet:
# ONE production scan (PROD=1: only the structure itself excluded) over all 6.35M work-dir structures, KEEP 32 nearest same-formula PubChem structures
# (the rank stage uses NHARD 16 of the nearest 32); the clean rank run removes hold / drop structures at load (fpnet_rank_sim.py EX filter).
# Bank on the SSD (HARDNEG_MMAP=1 reads rows per list). Starts after the base training (GPU) is done. Data only, no training.
C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; F=$C/fpnet_oldsim_b; O=/home/ri/Dev/CASMI/work/ms2smiles/hardneg_oldab_prod
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "hard-negative scan (parallel with base 2ep) (PROD, KEEP 32) -> $O"; cd /home/ri/Dev/CASMI
FPW=$F PROD=1 OUTDIR=$O TILE=8192 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 14-23 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/fpnet_hardneg_scan.py 32 > $F/hardneg.log 2>&1 || { stamp "scan FAILED"; tail -5 $F/hardneg.log; exit 1; }
tail -4 $F/hardneg.log; du -sh $O; stamp "all done"
