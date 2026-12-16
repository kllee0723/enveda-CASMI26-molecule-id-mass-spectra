#!/bin/bash
# (11-28 user "准备之前说的再不依赖AB的情况下，扩展数据集以覆盖a b的近邻") DRAFT — nothing runs without the stage switches below (user approval).
# Lower the A/B-invisible npex-range floor: pool = PubChem tier rows with T_vis = max(maxT_C, maxT_other) >= 0.30 (C + other npex seeds; A/B never seeds,
# never filters, never removes), NP >= 0, 157-1,159 Da, A/B molecules + COCONUT members out (c40_pool.py POOL_T=0.30 POOL_NP=0 POOL_OUT=sim_c30,
# logs/c30_pool.out). Already simulated structures (every store incl. sim_c40) are reused; only the new ones are simulated.
# A/B coverage (ab_cover_by_c2.out, A/B npex 166, share with a pool neighbour T >= 0.8): 0.40/-0.5 0.693 -> 0.35/0 0.759 -> 0.30/0 0.819.
# Stages (each needs its switch; re-running skips finished stages):
#   SIM=1   : select to_sim rows (SEL_T / SEL_NP, default 0.30 / 0) -> plan v5 -> singles -> GLACIER C production (mce4 prod, as c40; 4 shards, waits
#             for the DreaMS training PID 2739667 to exit) -> assemble -> sim_c30/final.   c40 reference: 912k structures 1.3 h, 16 GB.
#   DATA=1  : rows exactly as dreams08b_data.sh (64 peaks, floor 0.0316, instrument line GLACIER, noisify --timstof, formula-first, 50:50 SMILES, sqrt)
#             for the new structures + REPLAY rows sampled from e2e_dreams08b_v1/train.jsonl (already final format) -> shuffle -> $O/train.jsonl;
#             checks: check_exclusion --ab_only (rule 15), small_vocab2 verify.
#   TRAIN=1 : continue from the DreaMS final checkpoint (trained encoder restored from the checkpoint, model_spec._restore_encoder), LR 1e-5
#             (continue-training rule), warmup 3 %, 1 epoch over $O/train.jsonl, BS 24, eval on val_a400_dreams.jsonl every 10k (A only; B untouched).
# No file is deleted. Data on the HDD (user 11-27 "数据都放hdd"); stops below 15 GB free.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
E=$B/sim_c30; O=$B/e2e_dreams08b_c30; T=$O/tmp; O1=$B/e2e_dreams08b_v1; VAL=$O1/val_a400_dreams.jsonl
M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python; ABX=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json
SEL_T=${SEL_T:-0.30}; SEL_NP=${SEL_NP:-0}; REPLAY=${REPLAY:-auto}; LR2=${LR2:-1e-5}   # (11-29 user "模拟完后训第二轮，调低lr") replay auto = as many rows as the new data; LR 1e-5 (round 1 peak 3e-5); TRAIN_PID=2739667
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
guard() { a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 15 ] || { stamp "STOP: only ${a} GB free"; exit 1; }; }
mkdir -p $O $T
[ -s $E/to_sim.jsonl ] || { stamp "STOP: no $E/to_sim.jsonl (run the pool build first)"; exit 1; }

if { [ "${SIM:-0}" = 1 ] || [ "${PREP:-0}" = 1 ]; } && [ ! -f $E/prep.ok ]; then   # (11-28 user "0.35 / NP ≥ 0，先准备不需要gpu的部分") PREP=1: CPU steps 1-2 only
  stamp "1 select to_sim (t_vis >= $SEL_T, np >= $SEL_NP)"
  SEL_T=$SEL_T SEL_NP=$SEL_NP E=$E $PY - <<'P'
import json, os
E, t, n = os.environ['E'], float(os.environ['SEL_T']), float(os.environ['SEL_NP']); k = 0
with open(f'{E}/to_sim_sel.jsonl', 'w') as fo:
    for l in open(f'{E}/to_sim.jsonl'):
        r = json.loads(l)
        if r['t_vis'] >= t and r['np'] >= n: fo.write(l); k += 1
print('selected structures', k)
P
  guard; stamp "2 plan v5"; taskset -c 8-23 $PY -W ignore ms2smiles/acq_plan5.py $E/to_sim_sel.jsonl $E/plan_v5.jsonl > $E/plan_v5.log 2>&1; tail -3 $E/plan_v5.log
  E=$E python3 - <<'P'
import json, os
E = os.environ['E']; n = p = 0
with open(E + '/plan_singles.jsonl', 'w') as fo:
    for l in open(E + '/plan_v5.jsonl'):
        r = json.loads(l); s = sorted({(a, float(e)) for a, _, L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles': r['smiles'], 'spectra': [[a, e] for a, e in s]}) + '\n'); n += 1; p += len(s)
print('structures', n, 'single predictions', p)
P
  echo "SEL_T=$SEL_T SEL_NP=$SEL_NP" > $E/prep.ok; stamp "prep done (CPU): $E/plan_singles.jsonl"
fi
[ -f $E/prep.ok ] && ! grep -q "SEL_T=$SEL_T SEL_NP=$SEL_NP" $E/prep.ok && { stamp "STOP: prep.ok was made for $(cat $E/prep.ok), not SEL_T=$SEL_T SEL_NP=$SEL_NP"; exit 1; }
if [ "${SIM:-0}" = 1 ] && [ -f $E/prep.ok ] && [ ! -f $E/sim.ok ]; then
  stamp "3 wait for the DreaMS training (PID $TRAIN_PID) to release the GPU"; while kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
  guard; stamp "4 simulate (4 shards)"; P=()
  for s in 0 1 2 3; do c0=$(( 8 + 4 * s )); taskset -c $c0-$(( c0 + 3 )) $AP -W ignore ms2smiles/tt_sim_pipe2.py --src $E/plan_singles.jsonl --weights $M --mode C --out_dir $E/singles --n_workers 4 --shards $s --cpu 4 --prefetch 1 --chunk 32 > $E/sim_s$s.log 2>&1 & P+=($!); done
  for p in "${P[@]}"; do wait $p; done; for s in 0 1 2 3; do grep -a "done:" $E/sim_s$s.log | tail -1; done
  guard; stamp "5 assemble"; ASM_SRC="$E/singles/shard_*.jsonl" ASM_PLAN=$E/plan_v5.jsonl taskset -c 8-23 .venv479/bin/python ms2smiles/sim3_v5_assemble.py c30 $E/final 2>&1 | grep -v "^partition sim" | tail -3
  touch $E/sim.ok; stamp "sim done"
fi

if [ "${DATA:-0}" = 1 ] && [ -f $E/sim.ok ] && [ ! -f $O/checks.ok ]; then
  guard; stamp "6 sim rows (new c30 structures; A/B molecules out)"; P=()
  for k in 0 1 2 3; do taskset -c $((14 + k)) $PY -W ignore ms2smiles/sim3_rows.py $E/final --out $T/rows_c30_$k.jsonl --exclude_ik14 $ABX --part $k/4 --maxp 64 --floor 0.0316 --seed $((640 + k)) > $O/rows_c30_$k.log 2>&1 & P+=($!); done
  for p in "${P[@]}"; do wait $p; done; stamp "new sim rows $(cat $T/rows_c30_*.jsonl | wc -l)"
  guard; $PY ms2smiles/add_instr.py --src <(cat $T/rows_c30_*.jsonl) --out $T/sim_i.jsonl --fixed GLACIER | tail -1
  taskset -c 14-23 $PY ms2smiles/noisify_rows.py $T/sim_i.jsonl $T/sim_x.jsonl --timstof; guard
  stamp "6b real rows (new draws from c35_real.sh): wait for real.ok, rule 13 + A/B molecules out"
  until [ -f $O/real.ok ]; do grep -q FAILED logs/e2e_clean/c35_real.out 2>/dev/null && { stamp "STOP: real draws failed"; exit 1; }; sleep 60; done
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
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/ff.jsonl $T/sim_x.jsonl $T/real_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/ff.jsonl --n $N --seed 651 --out $T/mix.jsonl 2>&1 | tail -1
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $T/mix.jsonl $T/new.jsonl; guard
  [ "$REPLAY" = auto ] && REPLAY=$(wc -l < $T/sim_x.jsonl)   # (11-29) replay = as many rows as the new SIM rows; the new real draws come on top
  stamp "7 replay $REPLAY rows of the DreaMS v1 train.jsonl (final format) + shuffle"
  shuf -n $REPLAY --random-source=<(yes 652) $O1/train.jsonl > $T/replay.jsonl
  cat $T/new.jsonl $T/replay.jsonl | shuf --random-source=<(yes 653) > $O/train.jsonl
  NT=$(wc -l < $O/train.jsonl); stamp "rows $NT (new $(wc -l < $T/new.jsonl) = sim $(wc -l < $T/sim_x.jsonl) + real $(wc -l < $T/real_x.jsonl), replay $(wc -l < $T/replay.jsonl)) | steps at bs 24 $((NT / 24))"
  stamp "8 checks"; QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 env CUDA_VISIBLE_DEVICES= $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -2
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py --ab_only $O/train.jsonl
  touch $O/checks.ok; stamp "READY: $O/train.jsonl (training not started)"
fi

if [ "${TRAIN:-0}" = 1 ] && [ -f $O/checks.ok ]; then
  while kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
  START=$( (ls -d $O1/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
  LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "9 continue training: RESUME $LAST"; else RES=""; stamp "9 continue training from $START (LR $LR2)"; fi
  env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=$LR2 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
    OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
  stamp "all done"
fi
