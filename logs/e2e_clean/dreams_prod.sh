#!/bin/bash
# (11-29 user "开始1，3") DreaMS 0.8B PRODUCTION version (rule 10: production = all data incl. A/B): from round 2 (checkpoint-138125), LR 1e-5, 1 epoch on
#   + A/B-derived neighbour sims (ab_derived_v1 structures from the existing npex / ext2m / ext3m stores; one row per structure, npex > ext2m > ext3m)
#   + 2 NEW real draws with EVERY structure incl. A/B (PT_NO_DROP=1, no struct file; seeds 3.1M / 3.2M), rule 13
#   + replay 1.5M rows of the round-2 train.jsonl
# Same row format as rounds 1/2 (64 peaks, floor 0.0316 sims, instrument line, noisify --timstof, formula-first, 50:50 SMILES, sqrt). A/B ARE in the data on
# purpose (production); group-A val loss is in-sample from here on (monitor only). No file is deleted. Data on the HDD.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_dreams08b_prod; T=$O/tmp
PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python; DER=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_derived_v1.json; R2=$B/e2e_dreams08b_c30
START=$R2/out/v0-20261129-031250/checkpoint-138125; VAL=$B/e2e_dreams08b_v1/val_a400_dreams.jsonl; REPLAY=${REPLAY:-1500000}
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
guard() { a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 15 ] || { stamp "STOP: only ${a} GB free"; exit 1; }; }
mkdir -p $O $T; [ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }
if [ ! -f $O/data.ok ]; then
  stamp "1 real draws (all structures incl. A/B) in the background"
  ( for d in 1 2; do D=$O/real$d; mkdir -p $D
      PT_NO_DROP=1 PT_SEED=$((3000000 + 100000 * d)) PT_CE_LIST=1 PT_TEST_ADDUCTS=1 taskset -c 0-7 $PY -W ignore ms2smiles/peak_trial_data.py $D 64 0.001 > $D/build.log 2>&1
      $PY ms2smiles/add_instr.py --src $D/train_p64.jsonl --out $D/train_i.jsonl > $D/instr.log 2>&1; taskset -c 0-7 $PY ms2smiles/mix5_ce80.py $D/train_i.jsonl $D/train_ce80.jsonl > $D/ce80.log 2>&1; done ) & PR=$!
  stamp "2 A/B-derived sim rows (npex / ext2m / ext3m stores, keep = ab_derived_v1)"; P=(); i=0
  for st in npex:sim3_v5final/npex ext2m:sim_ext2m/final ext3m:sim_ext3m/final; do n=${st%%:*}; src=${st#*:}
    for k in 0 1 2 3; do i=$((i + 1)); taskset -c $((8 + i % 16)) $PY -W ignore ms2smiles/sim3_rows.py $B/$src --out $T/rows_${n}_$k.jsonl --keep_ik14 $DER --part $k/4 --maxp 64 --floor 0.0316 --seed $((700 + i)) > $O/rows_${n}_$k.log 2>&1 & P+=($!); done; done
  for p in "${P[@]}"; do wait $p; done; for f in $O/rows_*.log; do echo "  $(basename $f): $(tail -1 $f | cut -c1-100)"; done
  stamp "3 one row per structure (npex > ext2m > ext3m)"
  T=$T taskset -c 8-23 $AP - <<'PYX'
import json, os, glob
from multiprocessing import Pool
from rdkit import Chem, RDLogger
T = os.environ['T']
def ik(l):
    RDLogger.DisableLog('rdApp.*'); s = json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]
    try: m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
seen = set(); n = d = 0
with open(f'{T}/sim_ab.jsonl', 'w') as fo:
    for st in ('npex', 'ext2m', 'ext3m'):
        for f in sorted(glob.glob(f'{T}/rows_{st}_*.jsonl')):
            L = open(f).readlines()
            with Pool(16) as p: K = p.map(ik, L, chunksize=2000)
            for l, k in zip(L, K):
                if k is None or k in seen: d += 1; continue
                seen.add(k); fo.write(l); n += 1
print('A/B-derived sim rows', n, '| duplicates / bad dropped', d, '| structures', len(seen), flush=True)
PYX
  guard; $PY ms2smiles/add_instr.py --src $T/sim_ab.jsonl --out $T/sim_i.jsonl --fixed GLACIER | tail -1
  taskset -c 14-23 $PY ms2smiles/noisify_rows.py $T/sim_i.jsonl $T/sim_x.jsonl --timstof; guard
  stamp "4 real rows: rule 13 only (A/B kept)"; wait $PR
  O=$O taskset -c 8-23 $PY - <<'PYX'
import json, os, re
O = os.environ['O']; rx = re.compile(r'^(.*: )<spec>(.*)</spec>$'); n = drop = dk = 0
with open(f'{O}/tmp/real_x.jsonl', 'w') as fo:
    for d in (1, 2):
        for l in open(f'{O}/real{d}/train_ce80.jsonl'):
            r = json.loads(l); lines = []
            for line in r['messages'][1]['content'].split('\n'):
                m = rx.match(line)
                if m:
                    s = json.loads(m.group(2)); pk = [q for q in s['pk'] if q[0] <= s['p'] + 2.0]; dk += len(s['pk']) - len(pk)
                    if not pk: continue
                    s['pk'] = pk; line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
                lines.append(line)
            if not any(x.endswith('</spec>') for x in lines): drop += 1; continue
            r['messages'][1]['content'] = '\n'.join(lines); fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('real rows', n, '| dropped (empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PYX
  guard; stamp "5 formula-first -> 50:50 SMILES -> sqrt"
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/ff.jsonl $T/sim_x.jsonl $T/real_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/ff.jsonl --n $N --seed 661 --out $T/mix.jsonl 2>&1 | tail -1
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $T/mix.jsonl $T/new.jsonl; guard
  stamp "6 replay $REPLAY rows of the round-2 train.jsonl + shuffle"
  shuf -n $REPLAY --random-source=<(yes 662) $R2/train.jsonl > $T/replay.jsonl
  cat $T/new.jsonl $T/replay.jsonl | shuf --random-source=<(yes 663) > $O/train.jsonl
  NT=$(wc -l < $O/train.jsonl); stamp "rows $NT (new $(wc -l < $T/new.jsonl) = sim $(wc -l < $T/sim_x.jsonl) + real $(wc -l < $T/real_x.jsonl), replay $(wc -l < $T/replay.jsonl)) | steps at bs 24 $((NT / 24))"
  stamp "7 checks: small_vocab2 verify; A/B count (expected > 0: production)"; QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 env CUDA_VISIBLE_DEVICES= $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -2
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py --ab_only $O/train.jsonl 2>&1 | tail -2 || true
  touch $O/data.ok; stamp "data ready"
fi
export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "8 training: RESUME $LAST"; else RES=""; stamp "8 training from $START (LR 1e-5)"; fi
env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
