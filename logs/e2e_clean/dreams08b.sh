#!/bin/bash
# (11-27 user "准备dreams+0.8b的训练脚本" -> "DreaMS 编码器接 0.8B" + "从干净起点训") DreaMS-encoder Qwen3.5-0.8B e2e, clean start, A/B-invisible data.
# DRAFT — runs only with START=1 (user approval). CLEAN=1 lets this chain delete ITS OWN intermediate files (guarded rm) once the next step has consumed
# them; without CLEAN=1 it stops when the HDD has < 40 GB free (full intermediates ~130 GB, final train.jsonl ~22 GB).
# Model : e2e_clean_v1/base_sv2 (Qwen3.5-0.8B pretrained weights, small_vocab2; no spectrum encoder) + CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1:
#         model_spec._restore_encoder loads the DreaMS SSL backbone (external/dreams/ssl_model.ckpt) and starts the 1024 -> hidden projection from scratch.
#         Nothing that has seen the npex-range sims (out2 / cont2 / mix4 / cont12_v7) is used.
# Data  : GLACIER.md 11-27 "A/B 看不到" box. Sims (existing assembled GLACIER C production spectra + sim_c40/final, c40_sim.sh):
#           npex-seeded = c40 pool (T_vis >= 0.40, NP >= -0.5, 157-1,159 Da; c40_pool.py) U the A/B-invisible kept lists of sim3 npex / ext2m / ext3m;
#           + COCONUT, COCONUT nbr / nbr07 / nbr50, PubChem-NP (A/B molecules only out) + sim_alt second patterns (ext2m / nbr / nbr07 / coconut);
#           no heavy cut (> 500 Da at the pool's natural ~29 %, user 11-27 "加大>500da的比例").
#         Real: peak_trial_data.py, PT_NO_DROP=1 + PT_STRUCT_FILE = every structure except A/B (C kept, no fold split), CE lists, 10 test adducts, NREAL draws.
#         DreaMS format as the 12-layer model (sft_e2e/dreams_mix4): 64 peaks, floor 0.0316 (sims) / 0.001 (real), sqrt intensities (peak_trial_sqrt.py),
#         precursor row added by spec_encoder; + 0.8B defaults: instrument line, noisify --timstof (sims), 80 eV blocks (real), rule 13, formula-first, 50:50 SMILES.
# (11-27) data built by dreams08b_data.sh (GT500 0.40, intermediates on SSD + HDD, no deletion): every data step below is skipped once $O/train.jsonl exists.
# Steps : 0 wait for sim_c40 assembly -> 1 keep lists -> 2 sim rows -> 3 real rows -> 4 merge / sqrt -> 5 small_vocab2 verify + rule 15 + A/B-derived check
#         -> 6 40-step smoke (loss falls, "DreaMS encoder: SSL weights loaded" in the log) -> 7 full run (EPOCHS, default 1 ~ 354k steps ~ 30 h; LR 3e-5,
#         warmup 3 %, BS 24, MAX_LENGTH 2048, fp32 + bf16, GC, full checkpoints every 10k, eval on val_a400_dreams.jsonl = all 400 group-A molecules, DreaMS format; user 11-27 'val loss改成只用a组的400': B is the untouched final check). Re-running resumes.
# Eval after training (not here): evalA_run.py --infer_args "--max_peaks 64 --floor 0.001 --sqrt_int" with CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1.
set -o pipefail; cd /home/ri/Dev/CASMI
[ "$START" = "1" ] || { echo "draft: set START=1 after the user approves"; exit 1; }
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_dreams08b_v1; I=$B/ab_invisible_v1; C40=$B/sim_c40; PY=.venv/bin/python
AP="env CUDA_VISIBLE_DEVICES= /home/ri/Dev/arc26/.venv/bin/python"; ABX=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json
VAL=$O/val_a400_dreams.jsonl; BASE=$B/e2e_clean_v1/base_sv2; NREAL=${NREAL:-3}; EPOCHS=${EPOCHS:-1}
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
free_gb() { df --output=avail -BG $B | tail -1 | tr -dc 0-9; }
done_with() { for f in "$@"; do if [ "$CLEAN" = 1 ]; then r=${f#"$B"/}; [ "$r" != "$f" ] && rm -f "${B:?}"/"${r:?}"; elif [ "$(free_gb)" -lt 40 ]; then stamp "STOP: < 40 GB free and CLEAN != 1"; exit 1; fi; done; }
mkdir -p $O
stamp "0 wait for the sim_c40 assembly (logs/e2e_clean/c40_sim.out 'all done')"; until grep -qE "all done|FAILED" logs/e2e_clean/c40_sim.out; do sleep 60; done
grep -q "all done" logs/e2e_clean/c40_sim.out || { stamp "STOP: c40 simulation failed"; exit 1; }
declare -A F=([npex]=sim3_v5final/npex [ext2m]=sim_ext2m/final [ext3m]=sim_ext3m/final [alt_ext2m]=sim_alt/ext2m/final [c40]=sim_c40/final
  [coconut]=sim3_v5final/coconut [alt_coconut]=sim_alt/coconut/final [nbr]=sim_coconut_nbr/final [nbr07]=sim_coconut_nbr07/final [nbr50]=sim_coconut_nbr50/final
  [alt_nbr]=sim_alt/nbr/final [alt_nbr07]=sim_alt/nbr07/final)
if [ ! -f $O/train.jsonl ] && [ ! -f $O/keep.ok ]; then stamp "1 keep lists"
  O=$O I=$I C40=$C40 $PY - <<'PY'
import json, os, pandas as pd
O, I, C40 = os.environ['O'], os.environ['I'], os.environ['C40']
rd = lambda st: set(pd.read_json(f'{I}/{st}.jsonl', lines=True).ik14) if os.path.getsize(f'{I}/{st}.jsonl') else set()
pool = set(pd.read_parquet(f'{C40}/pool.parquet', columns=['ik14']).ik14); st = {}
for s in ('npex', 'ext2m', 'ext3m', 'alt_ext2m'): k = rd(s) | pool; json.dump(sorted(k), open(f'{O}/keep_{s}.json', 'w')); st[s] = len(k)   # npex-seeded: A/B-invisible kept U c40 pool
json.dump(sorted(pool), open(f'{O}/keep_c40.json', 'w')); st['c40'] = len(pool)
for s in ('coconut', 'alt_coconut', 'nbr', 'nbr07', 'nbr50', 'alt_nbr', 'alt_nbr07', 'pcnp'): k = rd(s); json.dump(sorted(k), open(f'{O}/keep_{s}.json', 'w')); st[s] = len(k)
print('keep lists', st); open(f'{O}/keep.ok', 'w').write(json.dumps(st))
PY
fi
if [ ! -f $O/train.jsonl ] && [ ! -f $O/sim_x.jsonl ]; then stamp "2 sim rows (64 peaks, floor 0.0316)"; i=0; P=()
  for st in "${!F[@]}"; do i=$((i + 1)); taskset -c $((8 + i % 16)) $PY -W ignore ms2smiles/sim3_rows.py $B/${F[$st]} --out $O/rows_$st.jsonl --keep_ik14 $O/keep_$st.json --exclude_ik14 $ABX --maxp 64 --floor 0.0316 --seed $((600 + i)) > $O/rows_$st.log 2>&1 & P+=($!); done
  for k in 0 1 2 3; do taskset -c $((8 + k)) $PY -W ignore ms2smiles/sim3_rows.py $B/sim_pcnp/final_s$k --out $O/rows_pcnp_$k.jsonl --keep_ik14 $O/keep_pcnp.json --exclude_ik14 $ABX --maxp 64 --floor 0.0316 --seed $((620 + k)) > $O/rows_pcnp_$k.log 2>&1 & P+=($!); done
  for p in "${P[@]}"; do wait $p; done; for f in $O/rows_*.log; do echo "  $(basename $f): $(tail -1 $f | cut -c1-120)"; done
  cat $O/rows_*.jsonl > $O/sim_rows.jsonl; done_with $O/rows_*.jsonl; stamp "sim rows $(wc -l < $O/sim_rows.jsonl)"
  $PY ms2smiles/add_instr.py --src $O/sim_rows.jsonl --out $O/sim_i.jsonl --fixed GLACIER | tail -1; done_with $O/sim_rows.jsonl
  taskset -c 8-23 $PY ms2smiles/noisify_rows.py $O/sim_i.jsonl $O/sim_x.jsonl --timstof; done_with $O/sim_i.jsonl
fi
if [ ! -f $O/train.jsonl ] && [ ! -f $O/real_x.jsonl ]; then stamp "3 real rows ($NREAL draws; A/B molecules only out, C kept)"; RS=$B/e2e_abinv_v1/real_struct_file.json; [ -f $RS ] || { stamp "STOP: $RS missing (abinv_sample.py)"; exit 1; }
  for d in $(seq 1 $NREAL); do D=$O/real$d; mkdir -p $D
    PT_NO_DROP=1 PT_STRUCT_FILE=$RS PT_SEED=$((700000 + 100000 * d)) PT_CE_LIST=1 PT_TEST_ADDUCTS=1 taskset -c 8-23 $PY -W ignore ms2smiles/peak_trial_data.py $D 64 0.001 2>&1 | grep -v "^\s*$" | tail -2
    $PY ms2smiles/add_instr.py --src $D/train_p64.jsonl --out $D/train_i.jsonl | tail -1; taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $D/train_i.jsonl $D/train_ce80.jsonl; done_with $D/train_p64.jsonl $D/train_i.jsonl; done
  O=$O NREAL=$NREAL taskset -c 8-23 $PY - <<'PY'
import json, os, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
O = os.environ['O']; EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
n = drop = dk = 0
with open(f'{O}/real_x.jsonl', 'w') as fo:
    for d in range(1, int(os.environ['NREAL']) + 1):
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
  for d in $(seq 1 $NREAL); do done_with $O/real$d/train_ce80.jsonl; done
fi
if [ ! -f $O/train.jsonl ]; then stamp "4 formula-first + 50:50 SMILES + sqrt intensities + shuffle"
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff.jsonl $O/sim_x.jsonl $O/real_x.jsonl 2>&1 | tail -1; done_with $O/sim_x.jsonl $O/real_x.jsonl
  N=$(wc -l < $O/ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff.jsonl --n $N --seed 631 --out $O/mix.jsonl 2>&1 | tail -1; done_with $O/ff.jsonl
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $O/mix.jsonl $O/sq.jsonl; done_with $O/mix.jsonl
  shuf --random-source=<(yes 632) $O/sq.jsonl > $O/train.jsonl; done_with $O/sq.jsonl
fi
NT=$(wc -l < $O/train.jsonl); stamp "rows $NT | steps / epoch at bs 24 $((NT / 24)) | > 500 Da $(grep -oE 'Neutral monoisotopic mass: [0-9.]+' $O/train.jsonl | awk '{n++; if ($4>=500) h++} END {printf "%.3f", h/n}')"
if [ ! -f $O/checks.ok ]; then stamp "5 small_vocab2 verify + rule 15 + A/B-derived check"
  QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -2
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py --ab_only $O/train.jsonl
  O=$O C40=$C40 $PY - <<'PY'
import json, os, pandas as pd
O, C40 = os.environ['O'], os.environ['C40']; DER = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_derived_v1.json'))); pool = set(pd.read_parquet(f'{C40}/pool.parquet', columns=['ik14']).ik14)
bad = {s: len((set(json.load(open(f'{O}/keep_{s}.json'))) & DER) - pool) for s in ('npex', 'ext2m', 'ext3m', 'alt_ext2m', 'c40')}
print('A/B-derived (and not re-admitted by the C-seed 0.40 pool) in the npex-seeded keep lists:', bad); assert sum(bad.values()) == 0, bad
PY
  touch $O/checks.ok
fi
export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
if [ ! -f $O/smoke.ok ]; then stamp "6 smoke 40 steps (DreaMS encoder from SSL, projection from scratch)"
  MODEL=$BASE TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 MAX_STEPS=40 LR=3e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=100000 EVAL_STEPS=100000 \
    OUT=$O/smoke DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh > $O/smoke.log 2>&1
  grep -q "DreaMS encoder: SSL weights loaded" $O/smoke.log || { stamp "STOP: SSL weights were not loaded (see smoke.log)"; exit 1; }
  $PY - <<PY
import re
L = [float(x) for x in re.findall(r"'loss': '([0-9.]+)'", open('$O/smoke.log').read())]; print('smoke losses', L[:3], '...', L[-3:])
assert len(L) >= 3 and L[-1] < L[0], 'loss did not fall'   # (11-27) the 40-step smoke logs 3 losses
PY
  touch $O/smoke.ok
fi
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then stamp "7 full training: RESUME from $LAST (full state)"; RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; else stamp "7 full training ($EPOCHS epoch) from the clean base"; RES=""; fi
env $RES MODEL=$BASE TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=$EPOCHS LR=3e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
