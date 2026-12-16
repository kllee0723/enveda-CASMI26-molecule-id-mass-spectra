#!/bin/bash
# training pool after the two filter layers (11-10, user). CPU only, E-cores, nice 19.
cd /home/ri/Dev/CASMI; export PYTHONPATH=/home/ri/Dev/CASMI/ms2smiles
echo "$(TZ=Asia/Tokyo date +%T) build"; taskset -c 8-23 nice -n 19 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/glacier_pool.py build logs/glacier_pool5 && echo "$(TZ=Asia/Tokyo date +%T) all done" || echo "$(TZ=Asia/Tokyo date +%T) failed"
