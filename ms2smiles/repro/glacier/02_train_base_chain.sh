#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (chain of the original per-stage scripts; syntax-checked only, never run).
# GLACIER stages 1-7 of ms2smiles/REPRODUCE_GLACIER.md: public MassSpecGym glacier.pt -> ft_full -> base2 -> base3 -> base4 -> b4lr5 -> b4lr5e3 -> e5.
# Per stage (original source on the HDD, $M = casmi/ms2smiles/magma_smoke):
#   1 ft_full    ORIGINAL  $M/ft_full/run.sh            (51,000 steps, LR 3e-5, bs 16, npex C x80)
#   2 base2      RECONSTRUCTED from $M/base2/train.log  (init glacier_base.pt; 850,939 rows incl. npex x80; 53,183 steps = rows/16; LR 1.5e-5 from "step 50 lr 7.65e-06")
#   3 base3      ORIGINAL  $M/base3/train.sh            (data heredoc + 27,770 steps, LR 1e-5, bs 16)
#   4 base4      ORIGINAL  $M/base4/make_data.py + train_bs32.sh (43,889 steps, LR 1.4e-5, bs 32)
#   5 base4_lr5  RECONSTRUCTED from $M/base4_lr5/train.log (init base4; 43,889 steps; LR 5e-5 from "step 100 lr 5.00e-05"; evals every 2,500)
#   6 base4_lr5e3 ORIGINAL $M/base4_lr5e3/run.sh        (43,889 steps, LR 5e-5, bs 32)
#   7 base4_lr5e5 ORIGINAL $M/base4_lr5e5/run.sh        (2 epochs = 87,779 steps, LR 5e-5, bs 32; the original only ran it after a "still rising" check, which passed)
# Not bit-reproducible (gap G2: CUDA nondeterminism, no seed); compare the final "step N, Unknown: ... all X (n=1546)" lines with the originals:
#   ft_full 0.6934, base2 0.7021, base4 0.7161, b4lr5 0.7292, b4lr5e3 0.7355, e5 0.7436.
# Training is GPU (P-cores 0-7 as in the originals). Needs 01_magma_labels_d3.sh outputs.
. "$(dirname "$0")/00_env.sh"
O=$OUT_ROOT; PT="taskset -c 0-7 $PY_ARC -W ignore ms2smiles/glacier_ft.py"
need $O/ft_full/train.jsonl $O/ft_full2/train.jsonl $PKG/ckpt/glacier.pt

stamp "1 ft_full"
$PT $O/ft_full --steps 51000 --lr 3e-5 --bs 16 --eval_every 5000 --extra_rep 80 --seen_n 1000 --out ft_full.pt > $O/ft_full/train.log 2>&1

stamp "2 base2 (reconstructed)"
mkdir -p $O/base2; ln -sf $O/ft_full2/train.jsonl $O/base2/train.jsonl; ln -sf $O/ft_full/test.jsonl $O/base2/test.jsonl; ln -sf $O/ft_full/train_npex.jsonl $O/base2/train_npex.jsonl
$PT $O/base2 --init $O/ft_full/ft_full.pt --steps 53183 --lr 1.5e-5 --bs 16 --eval_every 5000 --extra_rep 80 --seen_n 1000 --out ft_base2.pt > $O/base2/train.log 2>&1

stamp "3 base3 rows (original heredoc of base3/train.sh, paths parameterised)"
mkdir -p $O/base3
O=$O $PY_VENV - <<'PYEOF'
import json, os, random, pandas as pd, collections
O = os.environ['O']
KEEP = {'[M+CHO2]-': {'pluskal_ms2/Orbitrap', 'massbank/QTOF'}, '[M+Cl]-': {'pluskal_ms2/Orbitrap'}, '[M+K]+': None, '[M+NH4]+': None,
        '[M+Na]+': {'massbank/Orbitrap', 'massbank/QTOF', 'msdial/Orbitrap', 'riken/Orbitrap', 'pluskal_ms2/Orbitrap', 'mona/Orbitrap'},
        '[M-H]-': {'pluskal_ms2/Orbitrap', 'massbank/Orbitrap', 'spectraverse/Orbitrap'}}
x = pd.concat([pd.read_parquet(f'{O}/base3/missing.parquet'), pd.read_parquet(f'{O}/base3/part2/missing.parquet')]); slot = x.slot.to_dict()
lib = pd.read_parquet('work/meta.parquet', columns=['ingest_lib']).ingest_lib.values; new = []; c = collections.Counter()
for f in (f'{O}/base3/extra.jsonl', f'{O}/base3/part2/extra.jsonl'):
    for l in open(f):
        try:
            d = json.loads(l)
        except Exception:
            continue
        i = int(d['name'][1:]); src = lib[i] + '/' + slot[i]; k = KEEP.get(d['adduct'], set())
        if k is None or src in k:
            d['instr'] = slot[i]; d['name'] = 'X' + d['name'][1:]; new.append(json.dumps(d) + '\n'); c[d['adduct']] += 1
old = open(f'{O}/base2/train.jsonl').readlines(); random.Random(7).shuffle(old); rows = new + old[:300000]; random.Random(8).shuffle(rows)
open(f'{O}/base3/train.jsonl', 'w').writelines(rows); print('new kept', len(new), dict(c), '| train', len(rows), flush=True)   # original: new kept 144,330 | train 444,330
PYEOF
ln -sf $O/base2/test.jsonl $O/base3/test.jsonl; ln -sf $O/base2/train_npex.jsonl $O/base3/train_npex.jsonl
N=$(wc -l < $O/base3/train.jsonl)
$PT $O/base3 --init $O/base2/ft_base2.pt --steps $((N / 16)) --lr 1e-5 --bs 16 --eval_every 5000 --extra_rep 80 --seen_n 1000 --out ft_base3.pt > $O/base3/train.log 2>&1

stamp "4 base4 rows (original base4/make_data.py, paths parameterised)"
mkdir -p $O/base4
O=$O $PY_VENV - <<'PYEOF'
import json, os, random, collections, pandas as pd
O = os.environ['O']
KEEP = {'[M+H]+': {'pluskal_ms2/Orbitrap', 'massbank/Orbitrap', 'mona/Orbitrap', 'msdial/Orbitrap'},
        '[M-H]-': {'pluskal_ms2/Orbitrap', 'massbank/Orbitrap', 'mona/Orbitrap'},
        '[M-H2O+H]+': {'pluskal_ms2/Orbitrap'}, '[M+H-2H2O]+': {'pluskal_ms2/Orbitrap'}}
lib = pd.read_parquet('work/meta.parquet', columns=['ingest_lib']).ingest_lib.values
rows, c = [], collections.Counter()
for l in open(f'{O}/base3/train.jsonl'):
    if l.startswith('{"name": "X'):
        rows.append(l); c['base3 new'] += 1
for part in ('part3', 'part4'):
    slot = pd.read_parquet(f'{O}/base3/{part}/missing.parquet').slot.to_dict()
    for l in open(f'{O}/base3/{part}/extra.jsonl'):
        try:
            d = json.loads(l)
        except Exception:
            continue
        i = int(d['name'][1:]); src = lib[i] + '/' + slot[i]
        if src in KEEP.get(d['adduct'], ()):
            d['instr'] = slot[i]; d['name'] = 'X' + d['name'][1:]; rows.append(json.dumps(d) + '\n'); c[part + ' ' + d['adduct']] += 1
n_new = len(rows)
for l in open(f'{O}/base2/train.jsonl'):
    rows.append(l); c['enveda'] += 1
random.Random(9).shuffle(rows)
open(f'{O}/base4/train.jsonl', 'w').writelines(rows)
print(dict(c), '| new', n_new, '| total', len(rows), flush=True)   # original: new 587,538 | total 1,404,477
PYEOF
ln -sf $O/base2/test.jsonl $O/base4/test.jsonl; ln -sf $O/base2/train_npex.jsonl $O/base4/train_npex.jsonl
N=$(wc -l < $O/base4/train.jsonl)
$PT $O/base4 --init $O/base3/ft_base3.pt --steps $((N / 32)) --lr 1.4e-5 --bs 32 --eval_every 2500 --extra_rep 80 --seen_n 1000 --out ft_base4.pt > $O/base4/train.log 2>&1

for s in "base4_lr5 base4/ft_base4.pt ft_b4lr5.pt 1" "base4_lr5e3 base4_lr5/ft_b4lr5.pt ft_b4lr5e3.pt 1" "base4_lr5e5 base4_lr5e3/ft_b4lr5e3.pt ft_b4lr5e5.pt 2"; do
  set -- $s; stamp "$1 (LR 5e-5, bs 32, $4 epoch(s); base4_lr5 reconstructed)"
  mkdir -p $O/$1; for f in train.jsonl test.jsonl train_npex.jsonl; do ln -sf $O/base4/$f $O/$1/$f; done
  N=$(wc -l < $O/base4/train.jsonl)
  $PT $O/$1 --init $O/$2 --steps $(($4 * N / 32)) --lr 5e-5 --bs 32 --eval_every $([ $4 = 2 ] && echo 5000 || echo 2500) --extra_rep 80 --seen_n 1000 --out $3 > $O/$1/train.log 2>&1
done
stamp "all done: e5 = $O/base4_lr5e5/ft_b4lr5e5.pt"
