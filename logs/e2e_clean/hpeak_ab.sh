#!/bin/bash
# (12-02 user "开始") precursor + 1.00783 Da simulation artifact: 10k-step continue-train A/B from the round-4 final checkpoint on the SAME first
# 240,000 rows of r4 train.jsonl (ms2smiles/hpeak_ab_data.py): ctrl = unchanged, fix = the peak removed from simulated rows. Settings as r4
# (LR 1e-5, warmup 3 %, BS 24, max length 2048, GC), eval loss every 2,500 steps on val_a400_dreams. Then A full pipeline (spelling fix ON) per arm.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/hpeak_ab; L=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval
START=$B/e2e_dreams08b_r4/out/v0-20261202-031824/checkpoint-145356; VAL=$B/e2e_dreams08b_v1/val_a400_dreams.jsonl; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
[ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }
export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
for ARM in ctrl fix; do
  if [ ! -f $O/train_$ARM.ok ]; then
    stamp "train $ARM ($(wc -l < $O/$ARM.jsonl) rows)"
    env MODEL=$START TRAIN=$O/$ARM.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=2500 SAVE_ONLY_MODEL=true \
      OUT=$O/out_$ARM DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh > $O/train_$ARM.log 2>&1 || { stamp "FAILED training $ARM"; exit 1; }
    touch $O/train_$ARM.ok
  fi
  grep -h eval_loss $O/out_$ARM/v*/logging.jsonl | grep -oE '"eval_loss": [0-9.]+|max_steps": "[0-9/]+' | paste - - | sed "s/^/  $ARM /"
done
for ARM in ctrl fix; do
  CK=$(ls -d $O/out_$ARM/v*/checkpoint-* | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2); D=$L/evalA/model_hpeak_$ARM; R=$L/evalA/run_hpeak_$ARM
  mkdir -p $D; for f in chat_template.jinja config.json generation_config.json model.safetensors preprocessor_config.json processor_config.json tokenizer_config.json tokenizer.json; do ln -f $CK/$f $D/$f; done
  cp $L/evalA/model_final/formula_prior.json $D/; stamp "A full pipeline $ARM ($CK)"
  E2E_PCF_SPELLFIX=1 CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1 E2E_INSTRUMENT=timsTOF PYTHONPATH=ms2smiles EVALA_LP_DTYPE=float32 EVAL_GROUP=A EVALA_CPUS=14-23 \
    $AP -W ignore ms2smiles/evalA_run.py --model $D --run $R --gpu_mem 0.5 --infer_args "--max_peaks 64 --floor 0.001 --sqrt_int" > $R.log 2>&1 || { stamp "FAILED eval $ARM"; exit 1; }
done
$AP - $L <<'PY'
import sys, pandas as pd
L = sys.argv[1]; a = pd.read_csv(f'{L}/evalA/answers.csv').set_index('molecule_id')
c = pd.read_csv(f'{L}/evalA/run_hpeak_ctrl/rr_lib.csv').set_index('molecule_id').rr; f = pd.read_csv(f'{L}/evalA/run_hpeak_fix/rr_lib.csv').set_index('molecule_id').rr
for g in ('all', 'npex', 'np', 'tims'):
    ms = [m for m in c.index if g == 'all' or a.vset[m] == g]
    print(f'{g:5s} n {len(ms)} | ctrl {c[ms].mean():.4f} | fix {f[ms].mean():.4f} ({f[ms].mean() - c[ms].mean():+.4f}) | better {sum(f[m] > c[m] + 1e-9 for m in ms)} worse {sum(f[m] < c[m] - 1e-9 for m in ms)}')
PY
stamp "all done"
