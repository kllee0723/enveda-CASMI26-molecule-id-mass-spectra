#!/bin/bash
# (12-03 user "重新随机打乱，开训") DreaMS 0.8B round-4 PRODUCTION: continue from the round-4 final checkpoint (145356) on the round-2 production data
# (e2e_dreams08b_prod/train.jsonl, 3,673,022 rows: A/B-derived sims + real draws incl. A/B + round-2 replay), RE-SHUFFLED with a seeded Python shuffle
# (the old builds used shuf with a repeating random source = non-uniform). Settings as r4: LR 1e-5, warmup 3 %, 1 epoch, BS 24, max length 2048, GC,
# fp32 weights + bf16. Val = val_a400_dreams (A is in this data -> monitoring only). P-cores 0-7. Stops below 15 GB free.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_dreams08b_r4prod
START=$B/e2e_dreams08b_r4/out/v0-20261202-031824/checkpoint-145356; VAL=$B/e2e_dreams08b_v1/val_a400_dreams.jsonl
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
mkdir -p $O; [ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }
a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 25 ] || { stamp "STOP: only ${a} GB free"; exit 1; }
if [ ! -f $O/shuffle.ok ]; then
  stamp "shuffle (seeded) $B/e2e_dreams08b_prod/train.jsonl"
  python3 - $B/e2e_dreams08b_prod/train.jsonl $O/train.jsonl <<'PY'
import random, sys
L = open(sys.argv[1], 'rb').readlines(); n = len(L); random.Random(20261203).shuffle(L)
with open(sys.argv[2], 'wb') as f: f.writelines(L)
print('rows', n, flush=True)
PY
  [ "$(wc -l < $O/train.jsonl)" = "3673022" ] || { stamp "STOP: row count mismatch"; exit 1; }
  touch $O/shuffle.ok; stamp "shuffled rows $(wc -l < $O/train.jsonl)"
fi
stamp "round-4 production training from $START"
export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "resume $LAST"; else RES=""; fi
env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1 || { stamp "FAILED training"; exit 1; }
stamp "all done"
