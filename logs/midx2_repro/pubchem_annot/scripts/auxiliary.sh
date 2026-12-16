#!/bin/bash
set -eu
scripts/run_python.sh scripts/adapt_scripts.py > logs/adapt_scripts.log 2>&1
scripts/run_python.sh -u scripts/rebuild.py official_keys > logs/official_keys.log 2>&1
scripts/run_python.sh -u scripts/pool_standard.py > logs/pool_standard.log 2>&1
scripts/run_python.sh -u scripts/build_sources.py index --raw raw --base work/unverified_base_placeholder --work work/sources --out out > logs/source_index.log 2>&1
scripts/run_python.sh -u scripts/make_source_groups.py --catalogue raw/source_catalogue.json --source-names raw/Source-Names --inventory work/sources/source_inventory.csv --out out > logs/source_groups.log 2>&1
scripts/run_python.sh -u scripts/supplements.py supplement_inputs > logs/supplement_inputs.log 2>&1
scripts/run_python.sh -u scripts/verify_inputs.py > logs/verify_inputs.log 2>&1
printf 'complete\n' > work/auxiliary.done
