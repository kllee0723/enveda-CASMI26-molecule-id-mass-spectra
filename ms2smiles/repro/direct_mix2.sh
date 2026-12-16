#!/bin/bash
# =====================================================================================================================
# DIRECT mix2 (consolidated recipe, 12-15 user "直接从基模训到 mix2"): Qwen3.5-0.8B -> mix2-equivalent in two phases instead of
# the original 12-stage chain v4 .. v13g -> mix2 (1,042,971 steps, 17.5M rows, ~53 GPU h; REPRODUCE_E2E_MIX.md section 4).
# This is a RE-DERIVATION, not a replay of the original runs: it is validated by its measured delta against the original mix2
# (Kaggle wuliaokaola/casmi26-e2e-mix2), see ms2smiles/repro/DIRECT_MIX2.md.
#
#   0. base -> small vocabulary (the shipped 871-id tokenizer, $B/small_vocab2: identical tokenizer to every submitted model)
#   A. "history" phase: ONE shuffled pass over the union of the surviving fp32-era stage files
#      train_v9_mix + train_v10_mix + train_v11r_mix + train_v12f_mix + train_v13g_mix (8,156,466 rows; already formula-first and
#      50:50 canonical/random), eval-key filter (2,091-key mix2 list), fp32 + bf16, LR 3e-5, BS 24  -> ~339.9k steps, ~20 h
#      (the bf16-era stages v4..v7ff are dropped: their sources reappear in v9/v10/v13g as re-drawn rows of the same structures)
#   B. mix2 phase exactly as the original stage 13: build_mix2_data.sh, LR 1e-5, BS 24, 2-epoch cosine, stopped at step 129,000
#   E. evaluation of A-final, B (direct mix2) and the original mix2 with the same commands as chain3.sh (eval_ff + canon_mix eval)
#
# Usage: R=/new/dir bash ms2smiles/repro/direct_mix2.sh   (dry run: prints the commands)
#        GO=1 R=/new/dir [FROM=0|A|B|E] bash ms2smiles/repro/direct_mix2.sh
# GPU: one RTX 5090. CPU data steps pinned to E-cores 8-23. Never writes into original directories.
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; W=work/ms2smiles; PY=.venv/bin/python; APY=/home/ri/Dev/arc26/.venv/bin/python
R="${R:?set R to a new run directory}"; GO="${GO:-0}"; FROM="${FROM:-0}"
BASE_HF=/home/ri/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17
ORIG_MIX2=$B/repro_e2e/kaggle_mix2          # original mix2 checkpoint-129000 (Kaggle copy, reference only)
SEED_A="${SEED_A:-2026}"
TS="taskset -c 8-23"
case "$R" in "$B"/v13g_*|"$B"/small_vocab2*) echo "refusing to write into an original directory: $R"; exit 1;; esac
run() { echo "+ $*"; [ "$GO" = 1 ] && eval "$@" || true; }
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
step() { case "$FROM" in 0) return 0;; A) [ "$1" != 0 ];; B) [ "$1" = B ] || [ "$1" = E ];; E) [ "$1" = E ];; esac; }
[ "$GO" = 1 ] && mkdir -p "$R"
export MODELSCOPE_CACHE=$B/modelscope_cache HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp

# ---- 0. small-vocabulary base -----------------------------------------------------------------------------------------
if step 0; then
  stamp "0. base -> small vocabulary"
  run "SMALL_VOCAB_OUT=$B/small_vocab2 CUDA_VISIBLE_DEVICES= $APY ms2smiles/small_vocab.py convert --ckpt $BASE_HF --out $R/base_sv2"
  run "cmp $R/base_sv2/tokenizer.json $B/small_vocab2/q08b_v7ff_sv2/tokenizer.json && echo 'tokenizer identical to the shipped one'"
fi

# ---- A. history phase -------------------------------------------------------------------------------------------------
if step A; then
  stamp "A. data"
  run $PY ms2smiles/repro/build_exclude_ik14_mix2.py --out $R/exclude_ik14.json --check
  run "$TS $PY - $R $SEED_A $B <<'PYE'
import json, random, sys
from multiprocessing import Pool
def ik(l):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    a = json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]   # formula-first rows: '<formula>\n<SMILES>'
    m = Chem.MolFromSmiles(a)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None
R, seed, B = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ex = set(json.load(open(R + '/exclude_ik14.json')))
src = [B + f'/train_{t}_mix.jsonl' for t in ('v9', 'v10', 'v11r', 'v12f', 'v13g')]
rows, drop = [], 0
with Pool(12) as p:
    for f in src:
        L = [l if l.endswith('\n') else l + '\n' for l in open(f)]
        keep = [l for l, k in zip(L, p.imap(ik, L, chunksize=4000)) if k not in ex]
        drop += len(L) - len(keep); rows += keep
        print(f'{f}: {len(keep):,} of {len(L):,} rows', flush=True)
random.Random(seed).shuffle(rows)
open(R + '/phaseA.jsonl', 'w').writelines(rows)
print(f'phase A: {len(rows):,} rows, {drop} dropped by the eval-key list (expected 0), seed {seed}', flush=True)
PYE"
  stamp "A. train"
  run "MODEL=$R/base_sv2 TRAIN=$R/phaseA.jsonl VAL=$W/val_fold0_v3_500.jsonl EPOCHS=1 LR=3e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=20000 \
    OUT=$R/phaseA/out DTYPE=float32 BF16=true bash ms2smiles/train.sh > $R/phaseA/train.log 2>&1"
fi

# ---- B. mix2 phase (original stage 13) --------------------------------------------------------------------------------
if step B; then
  stamp "B. data (build_mix2_data.sh, COCONUT block = C-production substitute)"
  run "GO=1 OUT=$R/mix2_data bash ms2smiles/repro/build_mix2_data.sh > $R/mix2_data.log 2>&1"
  A_FINAL='$(ls -d '$R'/phaseA/out/v*/checkpoint-* | sort -V | tail -1)'
  stamp "B. train: 2-epoch cosine as the original (172,648 planned steps), stopped after checkpoint-129000 (SAVE_STEPS 21500 = 129000 / 6)"
  # checkpoint-129000 is hard-linked out as soon as it is complete (save_total_limit 2 would delete it later); the run is then stopped
  # by its own process group (setsid in a non-interactive script does not fork, so the PGID equals $! -- checked before any kill).
  run "mkdir -p $R/mix2; MODEL=$A_FINAL TRAIN=$R/mix2_data/train.jsonl VAL=$W/instr_v3/val_fold0_v3_500.jsonl EPOCHS=2 LR=1e-5 BS=24 GC=false SAVE_STEPS=21500 EVAL_STEPS=21500 \
    OUT=$R/mix2/out DTYPE=float32 BF16=true setsid bash ms2smiles/train.sh > $R/mix2/train.log 2>&1 & TP=\$!; \
    until c=\$(ls -d $R/mix2/out/v*/checkpoint-129000 2>/dev/null) && [ -s \$c/model.safetensors ]; do sleep 120; kill -0 \$TP 2>/dev/null || break; done; \
    sleep 120; c=\$(ls -d $R/mix2/out/v*/checkpoint-129000 2>/dev/null) && cp -al \$c $R/mix2/checkpoint-129000 && echo 'copied checkpoint-129000'; \
    G=\$(ps -o pgid= -p \$TP 2>/dev/null | tr -d ' '); if [ \"\$G\" = \"\$TP\" ]; then kill -- -\$G; echo \"stopped process group \$G\"; else echo \"PGID \$G != \$TP: not killed, waiting for the run\"; fi; wait \$TP || true"
fi

# ---- E. evaluation (same commands as chain3.sh) -----------------------------------------------------------------------
if step E; then
  export EVAL_VDIR=/home/ri/Dev/CASMI/$W/instr_v3
  for pair in "directA:\$(ls -d $R/phaseA/out/v*/checkpoint-* | sort -V | tail -1)" "direct_mix2:$R/mix2/checkpoint-129000" "orig_mix2:$ORIG_MIX2"; do
    tag=${pair%%:*}; ck=${pair#*:}
    run "d=\$(ls -d $ck | head -1); $PY ms2smiles/eval_ff.py --ckpt \$d --tag '$tag plain' --log $R/mrr.log --out_dir $R/eval_$tag --gpu_mem 0.85 --no_nof >> $R/eval.log 2>&1"
    run "d=\$(ls -d $ck | head -1); $PY ms2smiles/canon_mix.py eval --ckpt \$d --out_dir $R/eval_$tag --tag '$tag' --log $R/mrr.log --gpu_mem 0.85 >> $R/eval.log 2>&1"
  done
  run "tail -6 $R/mrr.log"
fi
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
