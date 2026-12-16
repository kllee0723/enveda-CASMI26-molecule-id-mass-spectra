#!/bin/bash
# Second small vocabulary: the census of small_vocab/run.sh + dual-mode rows (canonical prompt, canonical / random answers)
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
export SMALL_VOCAB_OUT=$B/small_vocab2
PY="nice -n 10 env CUDA_VISIBLE_DEVICES= /home/ri/Dev/arc26/.venv/bin/python"
F=$SMALL_VOCAB_OUT/train_v7_canonmix_full.jsonl
[ -f $F ] || .venv/bin/python ms2smiles/canon_mix.py build --src $B/train_v7_ff.jsonl --n 100000000 --seed 12 --out $F
D="$B/train_v6_ff.jsonl $B/train_v7_ff.jsonl $B/train_v8_think.jsonl work/ms2smiles/val_fold0_v2.jsonl work/ms2smiles/val_eval_predf_fold0_v2.jsonl work/ms2smiles/val_eval_nof_fold0_v2.jsonl work/ms2smiles/aux_coconut.jsonl $B/grpo_filt/grpo_prompts.jsonl $B/train_v7_canonmix.jsonl $F"
$PY ms2smiles/small_vocab.py census --workers 8 --data $D && $PY ms2smiles/small_vocab.py tokenizer && \
$PY ms2smiles/small_vocab.py verify --workers 8 --data $B/train_v7_canonmix.jsonl $F $B/train_v7_ff.jsonl work/ms2smiles/val_eval_predf_fold0_v2.jsonl && \
$PY ms2smiles/small_vocab.py convert --ckpt $B/eval_ckpts/q08b_v7ff_fold0_56397 --out $SMALL_VOCAB_OUT/q08b_v7ff_sv2 && \
$PY $B/small_vocab/check_logits.py $B/eval_ckpts/q08b_v7ff_fold0_56397 $SMALL_VOCAB_OUT/q08b_v7ff_sv2 $SMALL_VOCAB_OUT/new2old.json
echo "exit $?"
