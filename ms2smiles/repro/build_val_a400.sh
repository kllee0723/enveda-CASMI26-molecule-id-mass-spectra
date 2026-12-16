#!/bin/bash
# Build of the group-A validation files (11-27), recovered from the session record (the files are present locally but
# are not shipped: they hold competition spectra of the 400 group-A molecules). Validation loss was only monitored;
# checkpoint choice was always the final or a fixed step, so these files do not affect any shipped weights.
#   GO=1 bash ms2smiles/repro/build_val_a400.sh
# Outputs: work/ms2smiles/val_ab/val_a400_instr.jsonl (own-encoder models: 32 peaks, floor 1 %, CE lists, instrument line)
#          $B/e2e_dreams08b_v1/val_a400_dreams.jsonl (DreaMS models: 64 peaks, sqrt intensities)
# Group A = eval_v4/holdout.parquet group 'A' (ms2smiles/make_holdout.py).
set -eu
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; D=$B/val_a400_build; PY=.venv/bin/python; GO=${GO:-0}
run() { echo "+ $1"; [ "$GO" = 1 ] && eval "$1"; return 0; }
run "mkdir -p $D"
run "PT_CE_LIST=1 $PY -W ignore ms2smiles/peak_trial_data.py $D 32 0.01"      # writes $D/val_all_p32.jsonl (all adducts)
run "$PY - <<'P'
import json, pandas as pd
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
D='$D'
H=pd.read_parquet('work/ms2smiles/eval_v4/holdout.parquet'); A=set(H[H.group=='A'].inchikey14)
key=lambda l: Chem.MolToInchiKey(Chem.MolFromSmiles(json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]))[:14]
L=[l for l in open(D+'/val_all_p32.jsonl') if key(l) in A]; open(D+'/val_a400_p32.jsonl','w').writelines(L); print('A rows', len(L))
P"
run "$PY ms2smiles/add_instr.py --src $D/val_a400_p32.jsonl --out work/ms2smiles/val_ab/val_a400_instr.jsonl"
# DreaMS format: the 64-peak A file val_a400_p64.jsonl was made the same way with 64 peaks (its exact command was not
# found in the records; assumed: peak_trial_data.py <dir> 64 0.001 + the same group-A filter).
run "$PY ms2smiles/add_instr.py --src $B/e2e_dreams08b_v1/val_a400_p64.jsonl --out $D/val_a400_p64_i.jsonl"
run "$PY ms2smiles/peak_trial_sqrt.py $D/val_a400_p64_i.jsonl $B/e2e_dreams08b_v1/val_a400_dreams.jsonl"
