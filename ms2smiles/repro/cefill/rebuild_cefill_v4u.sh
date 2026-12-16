#!/bin/bash
# Rebuild of the CE-fill model v4u (11-13/14) whose predicted 80 eV spectra fill the "80 eV CE-fill" blocks of
# mix5 / cont2 / cont2prod / DreaMS real rows. The checkpoint ($B/cefill/v4u/model.pt) and its logs were deleted on
# 11-28; the commands below were recovered from the session records of 11-13/14 (the code is unchanged since:
# ms2smiles/cefill_data.py, ms2smiles/cefill_train.py). Chain: v1 -> v3 -> v4u. GPU: one RTX 5090, about 3-4 h for v4u.
#   GO=1 bash ms2smiles/repro/cefill/rebuild_cefill_v4u.sh      # without GO=1 it only prints the commands
# Inputs: train.parquet-derived tables (prep.py) and the public DreaMS SSL checkpoint (ssl_model.ckpt, frozen except v4u).
# The output path W is hard-coded in cefill_train.py; edit it there if needed.
set -eu
cd "$(dirname "$0")/../../.."
PY=${PY:-/home/ri/Dev/arc26/.venv/bin/python}     # the arc26 env (env/requirements-casmi-train.lock.txt)
W=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/cefill
GO=${GO:-0}
run() { echo "+ $1"; [ "$GO" = 1 ] && eval "$1"; return 0; }
run "$PY -W ignore ms2smiles/cefill_data.py --v1"                       # groups for v1 (replicate / same-energy pairs)
run "$PY -W ignore ms2smiles/cefill_train.py --out $W/v1 --v1 --steps 30000 --bs 32 --eval_every 10000 > $W/v1.log 2>&1"
# v3 = v1 weights + one pass over v1's real targets + v2's timsTOF pseudo targets (35 / 50 eV by interpolation)
run "$PY -W ignore ms2smiles/cefill_train.py --v3 --init $W/v1/model.pt --lr 1e-4 --eval_every 10000 --out $W/v3 > $W/v3.log 2>&1"
run "$PY -W ignore ms2smiles/cefill_data.py --v4"                       # energy SETS per spectrum (real merged spectra)
# v4u = v4 with the DreaMS backbone fully unfrozen (backbone LR x 0.1), from v3; one pass, 75.7k steps
run "$PY -W ignore ms2smiles/cefill_train.py --v4 --unfreeze -1 --bb_lr_mult 0.1 --init $W/v3/model.pt --lr 1e-4 --eval_every 10000 --out $W/v4u > $W/v4u.log 2>&1"
# Reference result of the original v4u (session record 11-14): npex single-energy spectra (604), cosine
# GLACIER direct 0.741 / CE-fill from real inputs 0.786 / nearest energy 0.655 / geometric interpolation 0.614;
# 80 eV +0.143 over GLACIER. The 80 eV predictions themselves were then made by ms2smiles/ce80_glacier.py /
# the ce80_cefill pipeline (REPRODUCE_E2E_MIX.md, REPRODUCE_DREAMS.md G3).
