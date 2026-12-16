#!/bin/bash
set -eu
# Foreground only. Invoke after structures AND auxiliary stages have completed.
test -f work/auxiliary.done
scripts/run_python.sh -u scripts/extend.py queries_bins > logs/queries_bins.log 2>&1
for stage in shard tables map_tier map_pool cid_check; do
 scripts/run_python.sh -u scripts/rebuild.py "$stage" > "logs/$stage.log" 2>&1
done
scripts/run_python.sh -u scripts/annotations.py annotations > logs/annotations.log 2>&1
scripts/run_python.sh -u scripts/build_sources.py cids arrays --raw raw --base /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior --work work/sources --out out --cid-sid raw/CID-SID.gz --groups out/SOURCE_GROUPS.csv > logs/source_arrays.log 2>&1
if ! test -f work/supplements.done; then scripts/run_python.sh -u scripts/supplements.py supplements > logs/supplements.log 2>&1; fi
scripts/run_python.sh -u scripts/pool_csv.py > logs/pool_csv.log 2>&1
scripts/run_python.sh -u scripts/gap_audit.py > logs/gap_audit.log 2>&1
scripts/run_python.sh -u scripts/compare.py > logs/compare.log 2>&1
scripts/run_python.sh -u scripts/validate.py > logs/validate.log 2>&1
scripts/run_python.sh -u scripts/diagnostics.py > logs/diagnostics.log 2>&1
printf 'complete\n' > work/arrays_and_comparison.done
