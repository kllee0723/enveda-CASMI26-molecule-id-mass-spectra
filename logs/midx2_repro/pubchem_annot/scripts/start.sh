#!/bin/bash
cd /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_annot
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" NUMBA_CACHE_DIR="$PWD/tmp/numba" XDG_CACHE_HOME="$PWD/tmp/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POP_WORKERS=8
nohup taskset -c 12-19 /home/ri/Dev/CASMI/.venv479/bin/python "$PWD/scripts/controller.py" >> logs/controller.log 2>&1 < /dev/null &
nohup taskset -c 12-19 /home/ri/Dev/CASMI/.venv479/bin/python "$PWD/scripts/watchdog.py" >> logs/watchdog.log 2>&1 < /dev/null &
