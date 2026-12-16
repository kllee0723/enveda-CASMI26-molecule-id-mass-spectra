#!/bin/bash
# (12-12 22:4x, Claude) finish the codex rebuild: the 'structures' stage stopped at chunk 395 (cid 145.8M) when codex hit its
# usage limit; cid_h2.npy / invalid_stereo_source_cids.npy were derived from that partial table -> remove, then final stages.
cd /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_annot
rm -f work/rest.status
( set -e
  scripts/run_python.sh -u scripts/rebuild.py structures >> logs/structures.log 2>&1
  printf 'complete\n' > work/structures.done
  rm -f work/cid_h2.npy work/invalid_stereo_source_cids.npy
  rm -rf work/queries
  bash scripts/final_stages.sh
) && echo OK > work/rest.status || echo "FAIL $(date +%H:%M)" > work/rest.status
