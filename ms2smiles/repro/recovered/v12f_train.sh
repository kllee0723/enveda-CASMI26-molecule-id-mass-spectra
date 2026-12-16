#!/bin/bash
# v12f: v11r final + 1 epoch of the fold-0 structures never used so far (tims + np, without eval v3 and the 500 val-loss rows) + the enveda-np-examples spectra of the 199 structures outside fold 0.
# build_data seed 5, tag v2f, formula-first, 50:50 canonical/random, small_vocab2, fp32 + bf16 autocast, LR 5e-6, BS 24. Eval set v3 stays clean (checked below).
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; D=$B/v12f_data; mkdir -p $D
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
OUT=$B/out/q08b_v12f; LOG=$B/v12f_mrr.log; PY=.venv/bin/python
echo "$(TZ=Asia/Tokyo date +%T) real rows"
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2f --seed 5 --train_only --struct_file $B/v12f_structs.json 2>&1 | tail -2
[ -s work/ms2smiles/train_fold0_v2f.jsonl ] || { echo "data failed: real"; exit 1; }
$PY - <<'P' || { echo "data failed: leak check"; exit 1; }
import json
ev = set()
for f in ('val_eval_predf_fold0_v3', 'val_eval_predf1_fold0_v3', 'val_eval_predf2_fold0_v3', 'val_eval_nof_fold0_v3', 'val_fold0_v3_500'):
    ev |= {int(json.loads(l)['struct_idx']) for l in open(f'work/ms2smiles/{f}.jsonl')}
tr = [int(json.loads(l)['struct_idx']) for l in open('work/ms2smiles/train_fold0_v2f.jsonl')]
n = len(set(tr) & ev); print('rows', len(tr), 'structs', len(set(tr)), 'eval/val structs in training', n); assert n == 0
P
$PY ms2smiles/formula_first_rows.py $D/all_ff.jsonl work/ms2smiles/train_fold0_v2f.jsonl 2>&1 | tail -1 || { echo "data failed: ff"; exit 1; }
N=$(wc -l < $D/all_ff.jsonl); echo "rows $N"
$PY ms2smiles/canon_mix.py build --src $D/all_ff.jsonl --n $N --seed 51 --out $B/train_v12f_mix.jsonl 2>&1 | tail -1 || { echo "data failed: mix"; exit 1; }
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$(ls -d $B/out/q08b_v11r/v*/checkpoint-* | sort -V | tail -1) TRAIN=$B/train_v12f_mix.jsonl VAL=work/ms2smiles/val_fold0_v3_500.jsonl EPOCHS=1 LR=5e-6 BS=24 SAVE_STEPS=100000 EVAL_STEPS=500 OUT=$OUT DTYPE=float32 BF16=true bash ms2smiles/train.sh > $B/train_q08b_v12f_fold0.log 2>&1 || { echo "train failed"; tail -3 $B/train_q08b_v12f_fold0.log | cut -c1-300; exit 1; }
d=$(ls -d $OUT/v*/checkpoint-* | sort -V | tail -1); echo "$(TZ=Asia/Tokyo date +%T) final eval $d"
$PY ms2smiles/eval_ff.py --ckpt $d --tag "v12f final plain" --log $LOG --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $d.eval.log 2>&1 || echo "eval_ff failed"
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "v12f final" --log $LOG --gpu_mem 0.85 >> $d.eval.log 2>&1 || echo "canon_mix failed"
echo "$(TZ=Asia/Tokyo date +%T) $(tail -1 $LOG | cut -c1-300)"
echo "$(TZ=Asia/Tokyo date +%T) all done"
