#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (= $M/e6/run.sh + $M/e6/make_data.py with paths parameterised; syntax-checked only, never run).
# Stage 8 of ms2smiles/REPRODUCE_GLACIER.md: e6 = e5 + depth-4 head (LR x10) on two pool5 epoch draws, Orbitrap CE -> NaN, ion trap / unknown
# instruments and npex pool rows out (npex C comes in through train_npex.jsonl x80), LR 5e-5, bs 32, steps = rows / 32 (original 79,298).
# Original log: e6/make_data.log {'rows': 2537558, 'rows enveda': 1516392, 'rows external': 1021166, 'Orbitrap ce -> NaN': 921576, ...}.
# Needs 02 (e5) and 03 (pool5 epoch0/1). GPU on P-cores as the original.
. "$(dirname "$0")/00_env.sh"
O=$OUT_ROOT; D=$O/e6; mkdir -p $D
need $O/pool5/epoch0.jsonl $O/pool5/epoch1.jsonl $O/base4_lr5e5/ft_b4lr5e5.pt $O/ft_full/test.jsonl $O/ft_full/train_npex.jsonl
stamp "rows"
O=$O taskset -c 8-23 $PY_ARC - > $D/make_data.log 2>&1 <<'PY'
import json, os, collections
O = os.environ['O']; C = collections.Counter()
with open(O + '/e6/train.jsonl', 'w') as f:
    for ep in (0, 1):
        for l in open(f'{O}/pool5/epoch{ep}.jsonl'):
            d = json.loads(l); lib, ic = d.pop('lib'), d.pop('ic'); d.pop('ppm'); d.pop('ex'); C[f'epoch {ep} drawn'] += 1
            if lib == 'enveda-np-examples': C['npex left out'] += 1; continue
            if ic in ('ion trap', 'other'): C['ion trap / other left out'] += 1; continue
            if ic == 'Orbitrap': d['ce'] = float('nan'); C['Orbitrap ce -> NaN'] += 1
            elif lib != 'enveda-180' and d['ce'] != d['ce']: C['other rows without ce'] += 1
            C['rows'] += 1; C['rows ' + ('enveda' if lib == 'enveda-180' else 'external')] += 1; f.write(json.dumps(d) + '\n')
print(dict(C))
PY
cat $D/make_data.log
ln -sf $O/ft_full/test.jsonl $D/test.jsonl; ln -sf $O/ft_full/train_npex.jsonl $D/train_npex.jsonl
N=$(wc -l < $D/train.jsonl); stamp "train $N rows, $((N / 32)) steps"
taskset -c 0-7 $PY_ARC -W ignore ms2smiles/glacier_ft.py $D --init $O/base4_lr5e5/ft_b4lr5e5.pt --depth4 --new_lr_mult 10 --ce_nan \
  --steps $((N / 32)) --lr 5e-5 --bs 32 --eval_every 5000 --extra_rep 80 --seen_n 1000 --out ft_e6.pt > $D/train.log 2>&1
stamp "eval by CE vs e5 (optional, as the original)"
taskset -c 0-7 $PY_ARC -W ignore ms2smiles/glacier_ce_eval.py $O/base4_lr5e5/ft_b4lr5e5.pt $D/ft_e6.pt > $D/ce_eval.log 2>&1 || true
stamp "all done"
