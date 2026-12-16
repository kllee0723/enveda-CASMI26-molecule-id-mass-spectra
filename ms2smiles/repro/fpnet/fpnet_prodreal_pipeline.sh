#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND.
#
# Rebuild of the shipped FPNet "production_real" checkpoint
#   wuliaokaola/casmi26-fpnet-prodreal / fpnet_rank_prodreal.pt  (sha256 f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2)
# = $C/fpnet_oldsim_b/production_real/fpnet_rank_final.pt (198,791,720 bytes), see ms2smiles/REPRODUCE_FPNET.md.
#
# Consolidated from the original per-stage scripts that still exist in $C/fpnet_oldsim_b/ (run_ab.sh, base2ep.sh, hardneg_now.sh,
# rank_prod.sh, rerank_real.sh, production_real.sh) plus the priority-row step that only exists as inline commands in a
# session transcript (make_prio_rows.py). Differences from the original run are marked "DEVIATION".
# GPU training is not bit-reproducible (cuDNN / atomics, DataLoader workers); expect a close model, not identical bytes.
#
# usage: STAGE=<n|all> bash ms2smiles/repro/fpnet/fpnet_prodreal_pipeline.sh
#   env: C (HDD root), RUN (output run dir, default a NEW dir so the originals are never overwritten), AP (python),
#        HN (hard-negative bank dir, ~46 GB, SSD recommended), CORES_TRAIN / CORES_CPU (taskset lists)
# stages: 1 prep data | 2 base (2 epochs) | 3 hard-negative scan | 4 clean rerank | 5 priority rows | 6 rerank_real |
#         7 production_real | 8 package (copy + sha256 + library cache)
set -euo pipefail
C=${C:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi}
RUN=${RUN:-$C/fpnet_rebuild_prodreal}          # original: $C/fpnet_oldsim_b
AP=${AP:-/home/ri/Dev/arc26/.venv/bin/python}  # original env: Python 3.12.13, torch 2.11.0+cu129, numpy 2.4.3, pandas 3.0.2, RDKit 2026.09.1
HN=${HN:-/home/ri/Dev/CASMI/work/ms2smiles/hardneg_rebuild_prod}   # original: work/ms2smiles/hardneg_oldab_prod
CODE=$C/fpnet_cmp/v3/code                      # byte-identical copy of the public ahmedberatozer/casmi26-v3-models code/ (casmi package)
S=$C/ms2smiles                                 # GLACIER ft_C_prod simulation stores (see ms2smiles/REPRODUCE_GLACIER.md)
CORES_TRAIN=${CORES_TRAIN:-0-13}; CORES_CPU=${CORES_CPU:-0-23}
STAGE=${STAGE:-all}
REPO=/home/ri/Dev/CASMI; cd $REPO; mkdir -p $RUN
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

# ---- 1 data prep (orig. run_ab.sh step 1, 11-22 21:43-22:06; log prep_ab.log)
#   real spectra = data/train.parquet (2,539,608 rows) + 11 old GLACIER (ft_C_prod, plan v5) stores = 6.12M structures, 29.17M sims.
#   hold = eval v4 A+B (812 keys), drop = rest of exclude_ab_v1 (12,739 keys) -> split.parquet. Reads work/ms2smiles/eval_v4/*.parquet.
#   DEVIATION: the original reused the RDKit structure cache already in its work dir (~1 min); a fresh dir recomputes it (~1.6 h)
#   unless STRUCT_CACHE_DIRS points at earlier work dirs with matching fp_bits (original value below).
if want 1; then
  stamp "1 prep"
  PREP_WORKERS=23 STRUCT_CACHE_DIRS=${STRUCT_CACHE_DIRS:-$C/fpnet_clean/work,$C/fpnet_sim3/work} taskset -c $CORES_CPU $AP -W ignore ms2smiles/fpnet_clean_prep.py $RUN $CODE \
    $S/sim3_v5final/npex $S/sim_ext2m/final $S/sim3_v5final/coconut $S/sim_coconut_nbr/final $S/sim_coconut_nbr07/final $S/sim_coconut_nbr50/final \
    $S/sim_pcnp/final_s0 $S/sim_pcnp/final_s1 $S/sim_pcnp/final_s2 $S/sim_pcnp/final_s3 $S/sim_ext3m/final > $RUN/prep_ab.log 2>&1
  tail -3 $RUN/prep_ab.log
fi

# ---- 2 base, 3-term loss (orig.: run_ab.sh step 2 "--hours 5 --tag oldab5h", stopped after ~31k steps; then base2ep.sh resumed
#   oldab5h_s20000.pt with --epochs 2 -> oldab2ep_final.pt, 245,823 steps, 11-22 22:46 -> 11-23 03:30).
#   DEVIATION: oldab5h_s20000.pt no longer exists; the first 20,000 steps (wall-clock LR schedule at ~peak) are replaced by a plain
#   --epochs 2 run from scratch (same total step count 245,823, warmup 2,000). Original resume command kept for reference:
#     fpnet_sim_train2.py --code $CODE --run $RUN --epochs 2 --resume $RUN/oldab5h_s20000.pt --eval_every 20000 --eval_groups 3000 --workers 12 --holdout hold,drop --tag oldab2ep
if want 2; then
  stamp "2 base 2 epochs"
  taskset -c $CORES_TRAIN $AP -W ignore ms2smiles/fpnet_sim_train2.py --code $CODE --run $RUN --epochs 2 \
    --eval_every 20000 --eval_groups 3000 --workers 12 --holdout hold,drop --tag oldab2ep > $RUN/train_oldab2ep.log 2>&1
fi

# ---- 3 hard-negative table (orig. hardneg_now.sh, 11-22 23:17 -> 11-23 00:02, ran in parallel with stage 2 on the same GPU)
#   PROD=1: for all 6.35M work-dir structures the 32 nearest same-formula PubChem structures by 10k Tanimoto (popularity-prior
#   FingerprintIndex, 105.9M rows); only the structure itself excluded. Output 46 GB (bank.npy 42.7 GB).
if want 3; then
  stamp "3 hard-negative scan"
  FPW=$RUN PROD=1 OUTDIR=$HN TILE=8192 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 14-23 $AP -W ignore ms2smiles/fpnet_hardneg_scan.py 32 > $RUN/hardneg.log 2>&1
  tail -4 $RUN/hardneg.log
fi

export FPW=$RUN HARDNEG=$HN NHARD=16 HARDNEG_MMAP=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---- 4 clean rerank (orig. rank_prod.sh step 1, 11-23 03:31 -> 06:17; 374,150 steps = 0.38 epoch, BS 32, LR 1e-5, ranking loss only)
#   DEVIATION: the original ran before the 11-23 bank-key decode fix in fpnet_rank_sim.py ("0 bank rows are hold / drop structures",
#   rerank.log) so ~A/B structures were NOT removed from its hard negatives; current code removes them (rerank_real.log: 5,510 rows).
#   Only affects how clean the local A/B evaluation of this stage is; the production stages use ALL=1 anyway.
if want 4; then
  stamp "4 rerank (clean + hard negatives)"
  RANK_EPOCHS=0.38 taskset -c $CORES_TRAIN $AP -W ignore ms2smiles/fpnet_rank_sim.py $RUN/rerank $RUN/oldab2ep_final.pt 110000 > $RUN/rerank.log 2>&1
fi

# ---- 5 priority rows (orig.: inline commands, 11-22 / 11-23 / 11-24)
if want 5; then
  stamp "5 priority rows"
  $AP ms2smiles/repro/fpnet/make_prio_rows.py $RUN
fi

# ---- 6 rerank_real (orig. rerank_real.sh, 11-24 16:13 -> 18:31): continue the clean rerank 0.1 epoch (98,461 steps),
#   16 of every 32 lists from REAL spectra (prio_real_rows, A/B hold / drop removed). Public-pool eval A 0.772 / B 0.756.
if want 6; then
  stamp "6 rerank_real"
  RANK_EPOCHS=0.1 PRIO_ROWS=$RUN/work/prio_real_rows.npy PRIO_N=16 taskset -c 8-13 $AP -W ignore ms2smiles/fpnet_rank_sim.py $RUN/rerank_real $RUN/rerank/fpnet_rank_final.pt > $RUN/rerank_real.log 2>&1
fi

# ---- 7 production_real (orig. production_real.sh, 11-24 20:30 -> 23:09): ALL=1 (A/B + neighbours back as positives and negatives),
#   99,100 steps = 0.1 epoch, priority rows = real ∪ A/B (+ neighbour) spectra 16 of 32, hard negatives read by pread. No local eval possible.
if want 7; then
  stamp "7 production_real"
  ALL=1 HARDNEG_PREAD=1 RANK_EPOCHS=0.1 PRIO_ROWS=$RUN/work/prio_real_ab_rows.npy PRIO_N=16 taskset -c 0-7 $AP -W ignore ms2smiles/fpnet_rank_sim.py $RUN/production_real $RUN/rerank_real/fpnet_rank_final.pt > $RUN/production_real.log 2>&1
fi

# ---- 8 package as the Kaggle dataset layout (orig.: manual copy 11-24 23:35 -> $C/kaggle_fpnet_prodreal; library cache added 11-26)
#   The library cache (lib_bits.npy / lib_keys.json / lib_forms.json = 10k fingerprints of the 178,234 timsTOF library structures of
#   data/train.parquet, from the popularity-prior FingerprintIndex) is NOT used for scoring at FP_EPOCHS 0, but the fusion notebook asserts
#   the three files exist. The shipped fpnet_tt_kaggle.py version (embedded in the notebooks) writes it with --lib_cache into a writable
#   dir even at --epochs 0; the repo HEAD version only loads the library when --epochs > 0 -> use the extracted shipped source
#   (extract_shipped_fpnet_src.py) for this step. Original inputs: evalA test / union files under $C/local_eval/evalA (any test file works).
if want 8; then
  stamp "8 package"
  PKG=${PKG:-$RUN/kaggle_fpnet_prodreal}; mkdir -p $PKG
  cp $RUN/production_real/fpnet_rank_final.pt $PKG/fpnet_rank_prodreal.pt
  sha256sum $PKG/fpnet_rank_prodreal.pt   # shipped: f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2 (a rebuild will differ)
  PB=$C/public_backup/datasets; V4G=$PB/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets; POP=$PB/dmitriigluzdov__casmi26-pubchem-popularity-prior
  TT=${TT_SRC:-$RUN/shipped_fpnet_tt_kaggle.py}; [ -f "$TT" ] || { echo "run extract_shipped_fpnet_src.py first (-> $TT)"; exit 1; }
  R=$C/local_eval/evalA/run_final_all
  OMP_NUM_THREADS=2 PYTHONHASHSEED=0 taskset -c 8-11 $AP -W ignore $TT --test $C/local_eval/evalA/test.parquet --union $R/fp_cands.csv --train data/train.parquet \
    --fpi $POP --bits $V4G/casmi26-v2-pool/fp_bits.npy --code $V4G/casmi26-v3-models/code --ckpt $PKG/fpnet_rank_prodreal.pt --lib_cache $PKG \
    --formulas $R/fp_f1.json --epochs 0 --lr 3e-6 --out $RUN/libcache_build.json
  echo '{"title": "casmi26-fpnet-prodreal", "id": "<owner>/casmi26-fpnet-prodreal", "licenses": [{"name": "CC0-1.0"}]}' > $PKG/dataset-metadata.json
  ls -la $PKG
fi
stamp "done (STAGE=$STAGE)"
