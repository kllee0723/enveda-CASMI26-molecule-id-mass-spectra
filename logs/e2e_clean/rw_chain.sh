#!/bin/bash
# (11-30 user "结合mix4的lb，重新设计扩池方案" -> "不，从生产模型之前的ckpt出发" -> "统计" -> "开始") DreaMS round 3 "rw" = RE-WEIGHTED existing data, A/B-invisible.
# No new structures (NP >= 1 PubChem 99.9 % already simulated). Steps:
#   1 real rows: 3 NEW draws (seeds 4.1M / 4.2M / 4.3M; r1 0.8-1.0M, r2 2.1-2.3M), as c35_real.sh (every structure except A/B, CE lists, 10 test adducts,
#     64 peaks, instrument line, 80 eV CE-fill) + rule 13 + A/B molecules out (as c30_chain.sh 6b) + formula-first + 50:50 canonical + sqrt.
#   2 sim rows: rw_select.py re-samples N_SIM rows from the final-format A/B-invisible sim rows (DreaMS v1 train.jsonl + round-2 c35 new rows) so that
#     NP-likeness (< 0.5 / 0.5-1 / >= 1) x mass (< / >= 500 Da) matches the npex C group (+ other): pool NP >= 1 ~36 %, >= 500 Da ~39 % -> 64 % / 18 %.
#   3 shuffle -> train.jsonl; checks (small_vocab2 verify, check_exclusion --ab_only: A/B = 0).
#   4 train: continue from round-2 checkpoint-138125 (A/B-invisible), LR 1e-5, warmup 3 %, 1 epoch, BS 24, eval on val_a400_dreams (A only; B untouched).
# No file is deleted. Data on the HDD. Stops below 15 GB free.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
O=$B/e2e_dreams08b_rw; T=$O/tmp; O1=$B/e2e_dreams08b_v1; O2=$B/e2e_dreams08b_c30; VAL=$O1/val_a400_dreams.jsonl
START=$O2/out/v0-20261129-031250/checkpoint-138125; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python; RS=$B/e2e_abinv_v1/real_struct_file.json
N_SIM=${N_SIM:-2100000}; LR2=${LR2:-1e-5}
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
guard() { a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 15 ] || { stamp "STOP: only ${a} GB free"; exit 1; }; }
mkdir -p $O $T; [ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }

if [ ! -f $O/real.ok ]; then
  for d in 1 2 3; do D=$O/real$d; mkdir -p $D; stamp "1 real draw $d seed $((4000000 + 100000 * d))"; guard
    PT_NO_DROP=1 PT_STRUCT_FILE=$RS PT_SEED=$((4000000 + 100000 * d)) PT_CE_LIST=1 PT_TEST_ADDUCTS=1 taskset -c 8-23 $PY -W ignore ms2smiles/peak_trial_data.py $D 64 0.001 > $D/build.log 2>&1
    $PY ms2smiles/add_instr.py --src $D/train_p64.jsonl --out $D/train_i.jsonl > $D/instr.log 2>&1
    taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $D/train_i.jsonl $D/train_ce80.jsonl > $D/ce80.log 2>&1
    stamp "real draw $d rows $(wc -l < $D/train_ce80.jsonl)"; done
  O=$O taskset -c 8-23 $PY - <<'PY'
import json, os, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
O = os.environ['O']; EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
n = drop = dk = 0
with open(f'{O}/tmp/real_x.jsonl', 'w') as fo:
    for d in (1, 2, 3):
        L = open(f'{O}/real{d}/train_ce80.jsonl').readlines()
        with Pool(14) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
        for l, k in zip(L, K):
            if k is None or k in EX: drop += 1; continue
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
print('real rows', n, '| dropped (A/B / no key / empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
  guard
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/real_ff.jsonl $T/real_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/real_ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/real_ff.jsonl --n $N --seed 671 --out $T/real_mix.jsonl 2>&1 | tail -1
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $T/real_mix.jsonl $T/real_new.jsonl
  touch $O/real.ok; stamp "real rows final $(wc -l < $T/real_new.jsonl)"
fi

if [ ! -f $O/sim.ok ]; then
  stamp "2 re-weighted sim rows: N_SIM $N_SIM from v1 train.jsonl + round-2 new rows"; guard
  taskset -c 8-23 $PY -W ignore ms2smiles/rw_select.py $T/sim_rw.jsonl $N_SIM $O1/train.jsonl $O2/tmp/new.jsonl 2>&1 | grep -v "^model in"
  touch $O/sim.ok; stamp "sim rows $(wc -l < $T/sim_rw.jsonl)"
fi

if [ ! -f $O/checks.ok ]; then
  stamp "3 shuffle + checks"; guard
  cat $T/sim_rw.jsonl $T/real_new.jsonl | shuf --random-source=<(yes 673) > $O/train.jsonl
  NT=$(wc -l < $O/train.jsonl); stamp "rows $NT (sim $(wc -l < $T/sim_rw.jsonl) + real $(wc -l < $T/real_new.jsonl)) | steps at bs 24 $((NT / 24))"
  QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 env CUDA_VISIBLE_DEVICES= $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -2
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py --ab_only $O/train.jsonl
  touch $O/checks.ok; stamp "READY: $O/train.jsonl"
fi

export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "4 continue training: RESUME $LAST"; else RES=""; stamp "4 training from $START (LR $LR2)"; fi
env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=$LR2 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
