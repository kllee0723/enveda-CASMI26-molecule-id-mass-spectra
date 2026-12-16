#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND. Shared paths / interpreters for the GLACIER rebuild scripts in this directory
# (ms2smiles/REPRODUCE_GLACIER.md). Values copied from the original run.sh files under $M (see each script's header).
# Source it:  . ms2smiles/repro/glacier/00_env.sh
# Override any variable in the environment before sourcing to rebuild into a fresh tree (OUT_ROOT) instead of the original one.
set -euo pipefail
export REPO=${REPO:-/home/ri/Dev/CASMI}
export B=${B:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi}
# M = where the ORIGINAL artefacts live (read-only inputs such as missing.parquet, layer1.parquet, A/B label files)
export M=${M:-$B/ms2smiles/magma_smoke}
# OUT_ROOT = where a rebuild writes. Default: a separate tree, so the originals are never overwritten.
export OUT_ROOT=${OUT_ROOT:-$B/ms2smiles/repro_glacier}
export PKG=${PKG:-$B/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier}
export SITE=${SITE:-$B/iceberg/ice_site}
export MSPRED=${MSPRED:-$M/ms_pred_src/src}
export PY_ARC=${PY_ARC:-/home/ri/Dev/arc26/.venv/bin/python}     # torch 2.11 + CUDA: training, labelling, simulation
export PY_VENV=${PY_VENV:-$REPO/.venv/bin/python}              # data building
export PY_479=${PY_479:-$REPO/.venv479/bin/python}             # sim3_v5_assemble.py
# MAGMA labelling environment (ft_full/data.sh, part*/label*.sh)
export MAGMA_PYTHONPATH="$MSPRED:$PKG/shim:$SITE"
# Reference artefact: the shipped production weights
export FT_C_PROD_SHA256=4f347c4e1580e8c3bb3dc13bd22fbb8e1e8cb0c1237379a8b1ab2f2ddd087e7b
cd "$REPO"
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $*"; }
need() { for f in "$@"; do [ -e "$f" ] || { echo "missing input: $f" >&2; exit 1; }; done; }
