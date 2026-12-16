#!/bin/bash
set -eu
if test -f work/supplements.done; then mv work/supplements.done work/supplements.previous.done; fi
scripts/run_python.sh -u scripts/supplements.py supplements > logs/supplements.log 2>&1
scripts/run_python.sh -u scripts/compare_supplements.py > logs/compare_supplements.log 2>&1
printf 'complete\n' > work/supplements.done
