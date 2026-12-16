#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (assembled from the original plan / list scripts; syntax-checked only, never run).
# Structure lists and acquisition plans for the GLACIER simulation stores (ms2smiles/REPRODUCE_GLACIER.md section (d)). CPU only.
# Original sources ($S = casmi/ms2smiles):
#   npex-range order : sim_cache.py prepare <dir> --source npex  (PubChem tier rows, max T >= 0.4 to any npex molecule, nearest first, COCONUT out)
#                      -> $S/sim_cache_npex/plan_sorted.jsonl  [deleted; GAP G5]  (needs $S/npex_range/maxT_*.npy, present)
#   COCONUT list     : sim_cache.py prepare <dir> --source coconut -> $S/sim_cache_coconut/plan_sorted.jsonl [deleted; GAP G5]
#   plan v2          : $S/sim_plan_v2/run.sh  ORIGINAL (acq_plan2.py; npex: first 1,018,503 lines + "small" = < 235 Da of the rest)
#   plan v3          : $S/sim_plan_v3/run.sh  ORIGINAL (acq_plan3.py on the v2 OUTPUT plans; v3 minus CE lists == v2 is checked there)
#   plan v5          : acq_plan5.py on the v2 plans -> $S/sim_plan_v5/plan_{npex,coconut}.jsonl  [command RECONSTRUCTED: plan_npex.log
#                      "structures 1214154 -> used 1214154" = the v2 npex plan size]
#   ext2m list       : ext2m_list.py $S/sim_ext2m (T 0.466..0.5)   ORIGINAL per sim_ext2m/run.sh header; ext3m: ext3m_list.py $E 0.445 (sim_ext3m/run.sh)
#   COCONUT nbrs     : coco_nbr_select.py (batch 1), NBR_TMIN=0.7 (nbr07), NBR_K=50 (nbr50)  per their run.sh headers
#   PubChem-NP       : pcnp_list.py $S/sim_pcnp  (needs v13g_mix2/exclude_ik14.json + pretrain_v1/exclude_keys.json, both deleted: GAP G7)
# The originals still exist for plans v2 / v3 / v5 and every structures.jsonl except pcnp; prefer copying them over regenerating
# (acq_plan* draw with fixed seeds, so a regeneration from the same input order should match line for line [I]).
. "$(dirname "$0")/00_env.sh"
S=$B/ms2smiles; O=$OUT_ROOT/sim; mkdir -p $O/cache_npex $O/cache_coconut $O/plan_v2 $O/plan_v3 $O/plan_v5
need $S/npex_range/maxT_A.npy $S/npex_range/maxT_other.npy

stamp "npex-range and COCONUT orders (sim_cache.py prepare; writes plan_sorted.jsonl into the given dir)"
taskset -c 8-23 $PY_VENV -W ignore ms2smiles/sim_cache.py prepare $O/cache_npex --source npex
taskset -c 8-23 $PY_VENV -W ignore ms2smiles/sim_cache.py prepare $O/cache_coconut --source coconut

stamp "plan v2 (original sim_plan_v2/run.sh)"
for k in "npex $O/cache_npex/plan_sorted.jsonl 1018503 small" "coconut $O/cache_coconut/plan_sorted.jsonl"; do set -- $k
  taskset -c 8-23 nice -n 19 $PY_VENV -W ignore ms2smiles/acq_plan2.py $2 $O/plan_v2/plan_$1.jsonl ${3:-} ${4:-} > $O/plan_v2/plan_$1.log 2>&1
done
stamp "plan v3 (original sim_plan_v3/run.sh: v2 output plans as input)"
for k in npex coconut; do
  taskset -c 8-23 nice -n 19 $PY_VENV -W ignore ms2smiles/acq_plan3.py $O/plan_v2/plan_$k.jsonl $O/plan_v3/plan_$k.jsonl > $O/plan_v3/plan_$k.log 2>&1
done
stamp "plan v5 (reconstructed command)"
for k in npex coconut; do
  taskset -c 8-23 $PY_VENV -W ignore ms2smiles/acq_plan5.py $O/plan_v2/plan_$k.jsonl $O/plan_v5/plan_$k.jsonl > $O/plan_v5/plan_$k.log 2>&1
  tail -3 $O/plan_v5/plan_$k.log
done

stamp "extension tiers (ext2m 0.466..0.5, ext3m 0.445..0.466): list + plan v5"
mkdir -p $O/ext2m $O/ext3m
taskset -c 8-23 $PY_VENV -W ignore ms2smiles/ext2m_list.py $O/ext2m 0.466
taskset -c 8-23 $PY_VENV -W ignore ms2smiles/ext3m_list.py $O/ext3m 0.445
for k in ext2m ext3m; do taskset -c 8-23 $PY_VENV -W ignore ms2smiles/acq_plan5.py $O/$k/structures.jsonl $O/$k/plan_v5.jsonl > $O/$k/plan_v5.log 2>&1; done

stamp "COCONUT neighbours (3 batches) + PubChem-NP: lists only; each run.sh then drops already-simulated SMILES and plans v5"
echo "coco_nbr_select.py writes into $S/sim_coconut_nbr* (hard-coded) -> run it from a copy with the output path rewritten, as in 03/05" >&2
stamp "all done (lists / plans)"
