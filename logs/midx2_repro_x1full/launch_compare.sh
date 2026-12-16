#!/bin/bash
set -eu
cd /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/x1full
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 ARROW_NUM_THREADS=4
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" TORCH_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp"
exec taskset -c 8-11 /home/ri/Dev/CASMI/.venv479/bin/python -u compare.py
