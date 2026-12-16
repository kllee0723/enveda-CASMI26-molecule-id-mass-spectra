#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (assembled from the original per-stage scripts; syntax-checked only, never run).
# GLACIER stages 1-7 inputs: MAGMA depth-3 fragment labels (10 ppm) for ms2smiles/REPRODUCE_GLACIER.md section (b).
# Original sources (HDD, $M = casmi/ms2smiles/magma_smoke):
#   ft_full    : $M/ft_full/data.sh            (ORIGINAL command, paths parameterised)    -> 778,385 train / 425 npex C / 1,546 test rows
#   ft_full2   : glacier_ft_data2.py on $M/ft_full2/missing.parquet (command reconstructed; label.log "40317 spectra, 38554 labelled")
#                train.jsonl = cat ft_full/train.jsonl ft_full2/extra.jsonl  [byte sizes add up exactly: 1,034,963,032 + 42,009,890 = 1,076,972,922]
#   base3 part0: $M/base3/run.sh label step (ORIGINAL, 12 workers);  part2: $M/base3/label2.sh (20 workers);
#   part3/part4: $M/base3/part3/label3.sh, part4/label4.sh (ORIGINAL, 16 workers)
# GAP G4: the missing.parquet selectors were written inline and not saved -> this script COPIES the original missing.parquet files.
# CPU only; pin to the E-cores.
. "$(dirname "$0")/00_env.sh"
O=$OUT_ROOT; mkdir -p $O/ft_full $O/ft_full2 $O/base3/part2 $O/base3/part3 $O/base3/part4
need data/train.parquet work/meta.parquet work/structs.parquet work/peaks.npz work/ms2smiles/eval_v4/holdout.parquet "$MSPRED" "$PKG/shim" "$SITE"

stamp "ft_full: enveda-180 outside eval v4, 7 adducts, one spectrum per file, 10 ppm"
GL_ADDS='[M+H]+,[M-H]-,[M+CH2O2-H]-,[M+Na]+,[M+NH4]+,[M+Cl]-,[M+K]+' PYTHONPATH=$MAGMA_PYTHONPATH taskset -c 8-23 nice -n 10 \
  $PY_ARC -W ignore ms2smiles/glacier_ft_data.py "$MSPRED" $O/ft_full 999999 12 > $O/ft_full/data.log 2>&1
wc -l $O/ft_full/*.jsonl

stamp "ft_full2: molecules without [M+H]+ (original missing.parquet copied, gap G4)"
need $M/ft_full2/missing.parquet; cp $M/ft_full2/missing.parquet $O/ft_full2/
PYTHONPATH=$MAGMA_PYTHONPATH taskset -c 8-23 nice -n 10 $PY_ARC -W ignore ms2smiles/glacier_ft_data2.py "$MSPRED" $O/ft_full2 12 > $O/ft_full2/label.log 2>&1
cat $O/ft_full/train.jsonl $O/ft_full2/extra.jsonl > $O/ft_full2/train.jsonl
ln -sf $O/ft_full/test.jsonl $O/ft_full2/test.jsonl; ln -sf $O/ft_full/train_npex.jsonl $O/ft_full2/train_npex.jsonl

stamp "base3 labels: non-enveda train.parquet libraries (original missing.parquet files copied, gap G4)"
for p in "" part2 part3 part4; do
  d=$O/base3/$p; need $M/base3/$p/missing.parquet; cp $M/base3/$p/missing.parquet $d/
  w=16; [ -z "$p" ] && w=12; [ "$p" = part2 ] && w=20
  PYTHONPATH=$MAGMA_PYTHONPATH taskset -c 8-23 nice -n 10 $PY_ARC -W ignore ms2smiles/glacier_ft_data2.py "$MSPRED" $d $w > $d/label.log 2>&1
  stamp "base3 ${p:-part0}: $(tail -n 1 $d/label.log)"
done
stamp "all done"
