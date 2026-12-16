#!/bin/bash
# cont2prod rebuild, kit sections 3-4 (mix + checks) and 3-5 (training: continue cont2, 1 epoch, LR 1e-5, BS 24, fp32 + bf16 autocast)
set -e
until grep -q "3-3 DONE" /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/logs/step33.log; do sleep 60; done
cd /home/ri/Dev/CASMI
PY=.venv/bin/python
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
stamp "3-4 mix"
$PY ms2smiles/formula_first_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/ff_sim.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_nt_701.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_nt_702.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_nt_703.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_nt.jsonl
$PY ms2smiles/canon_mix.py build --src /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/ff_sim.jsonl --n $(wc -l < /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/ff_sim.jsonl) --seed 142 --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/sim_prod.jsonl
cat /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/sim_prod.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/real_prod.jsonl | shuf --random-source=<(yes 43) > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/train_prod.jsonl
$PY - <<'PY'
import json, sys
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own'
ab = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json')))
n = gl = ff = real = abn = 0
for l in open(f'{C}/train_prod.jsonl'):
    r = json.loads(l); n += 1; t = json.dumps(r)
    gl += 'Instrument: GLACIER' in t
    real += 'GLACIER' not in t and '"sim"' not in t
    msgs = r.get('messages') or []
    ans = msgs[-1]['content'] if msgs else ''
    ff += ans.lstrip().startswith('Formula') or ('\n' in ans.strip())
    k = r.get('ik14') or r.get('key') or ''
    abn += k[:14] in ab
print(f'rows {n} | Instrument GLACIER rows {gl} | formula-first {ff / n:.3f} | A/B rows (by ik14 field) {abn}')
if gl: sys.exit('STOP: GLACIER instrument lines left')
PY
$PY ms2smiles/small_vocab.py verify --data /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/train_prod.jsonl
stamp "3-5 train"
MODEL=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/cont2_kaggle_dataset TRAIN=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/train_prod.jsonl VAL=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/val/val_ab_v1_500_instr.jsonl \
EPOCHS=1 LR=1e-5 WARMUP=0.01 BS=24 GC=true DTYPE=float32 BF16=true \
SAVE_STEPS=20000 EVAL_STEPS=10000 OUT=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/out_cont2prod bash ms2smiles/train.sh
stamp "3-5 DONE"
