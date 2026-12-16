#!/bin/bash
# (11-17 user "准备mix5的训练脚本，并估算耗时") e2e 0.8B mix5 = mix3 base (checkpoint-78744, as mix4) + 1 epoch on v13g_mix5/train239.jsonl
# (rows.sh + recut.sh: GLACIER C production sims npex T>=0.5 + COCONUT + ext2m + ext3m, mix4 format, > 500 Da 30 % (11-17 user "用 30%和 (c)"), mix4 real draws v4g..v4j + 80 eV CE-fill blocks,
# formula-first, 50:50 canonical/random). mix4's settings: LR 1e-5, BS 24, fp32 + bf16, GC off. Eval as mix4 (eval v3, CE-list prompts).
# Estimate: 2,978,170 rows / 24 = 124,090 steps x 0.209 s (mix4 measured) = about 7.2 h + final eval about 6 min.
# Guard: runs only with START=1 (user approval), waits for v8 to finish (GPU), 40-step smoke first.
#   START=1 setsid nohup bash logs/e2e_mix5/run.sh > logs/e2e_mix5/run.out 2>&1 &
set -o pipefail
[ "$START" = 1 ] || { echo "not started: needs START=1 (user approval)"; exit 1; }
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/v13g_mix5; PY=.venv/bin/python; LOG=$O/mrr.log; R=work/ms2smiles
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR
set -e
until grep -qE "all done" logs/e2e_mix5/recut30.out; do sleep 30; done
until grep -qE "v8 eval done" logs/cont12_v8/eval.out 2>/dev/null; do sleep 60; done; stamp "v8 trained + evaluated -> GPU free"   # (user "a，先评测v8，再训mix5")
until [ -f logs/e2e_mix5/GO ]; do sleep 30; done; stamp "GO"   # (11-17) hold: mix4-like forgetting risk (no PubChem-NP rows) -> user decides the data first
TRAIN=$(cat logs/e2e_mix5/GO 2>/dev/null); [ -n "$TRAIN" ] || TRAIN=$O/train30.jsonl; stamp "data $TRAIN $(wc -l < $TRAIN) rows"   # (11-17 user "用 30%和 (c)"; train239 deleted)
CKPT=$B/v13g_mix3/out/v0-20261111-063013/checkpoint-78744
stamp "smoke (40 steps)"
MODEL=$CKPT TRAIN=$TRAIN VAL=$R/instr_v3ce/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20 EVAL_STEPS=20 MAX_STEPS=40 \
  OUT=$O/smoke DTYPE=float32 BF16=true bash ms2smiles/train.sh > $O/smoke.train.log 2>&1 || { stamp "smoke failed"; tail -20 $O/smoke.train.log; exit 1; }
stamp "smoke ok -> train"
MODEL=$CKPT TRAIN=$TRAIN VAL=$R/instr_v3ce/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 MAX_STEPS=-1 \
  OUT=$O/out DTYPE=float32 BF16=true bash ms2smiles/train.sh > $O/train.log 2>&1
d=$(ls -d $O/out/v*/checkpoint-* | sort -V | tail -1); stamp "final eval $d"
export EVAL_VDIR=/home/ri/Dev/CASMI/$R/instr_v3ce
$PY ms2smiles/eval_ff.py --ckpt $d --tag "mix5 final plain" --log $LOG --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $O/eval.log 2>&1
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "mix5 final" --log $LOG --gpu_mem 0.85 >> $O/eval.log 2>&1
stamp "$(tail -1 $LOG | cut -c1-400)"
stamp "all done"
