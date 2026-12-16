#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (generalises the original sim_ext2m / sim_ext3m / sim_coconut_nbr run.sh; syntax-checked only, never run).
# Simulates every GLACIER store of ms2smiles/REPRODUCE_GLACIER.md section (d) with the shipped production weights ft_C_prod.pt (mode C).
# Per store, as in the original run.sh files ($S = casmi/ms2smiles):
#   plan_v5.jsonl -> plan_singles.jsonl (every distinct (adduct, single energy), merged lists expanded; ORIGINAL inline python)
#   -> tt_sim_pipe2.py --mode C --weights ft_C_prod.pt (ORIGINAL flags: --n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32; 2 workers for COCONUT nbrs)
#   -> sim3_v5_assemble.py <set> <out>/final with ASM_SRC / ASM_PLAN (A-sum of merged lists, glacier_mce.wfix weights) (ORIGINAL, .venv479)
# sim3_v5final/{npex,coconut} were originally assembled from THREE simulations with the same weights (sim3_mceA = plan-v3 merged expansions via
# sim3_expand.py, sim3_v5delta, sim3_v5rest; sim3_mceA was deleted 11-28, GAP G5). Rebuild here = all plan-v5 singles in ONE run, which needs no
# deleted input; expected difference = batch padding effects only (mean cosine ~0.9998 between batch sizes).
# Reference output sizes (original logs): ext2m 932,964 structures / 4.85M singles; ext3m 871,222 / 4.57M; coconut_nbr 332,412 / 1.75M.
# GPU (+ CPU 0-15 for the featurisation workers, as the originals). Needs 05 (or the shipped weights) and 06 (plans).
. "$(dirname "$0")/00_env.sh"
S=$B/ms2smiles; O=$OUT_ROOT/sim
W=${W:-$OUT_ROOT/mce4/prod/ft_C_prod.pt}
[ -e "$W" ] || W=$M/mce4/prod/ft_C_prod.pt     # fall back to the shipped weights (sha $FT_C_PROD_SHA256)
need "$W"; stamp "weights $W: $(sha256sum "$W" | cut -c1-16)…"

store() {  # store <set name> <dir> <plan_v5.jsonl> <gpu workers>
  local k=$1 E=$2 plan=$3 nw=$4; mkdir -p $E
  need $plan
  E=$E PLAN=$plan $PY_VENV - <<'P'
import json, os
E, plan = os.environ['E'], os.environ['PLAN']; n = p = 0
with open(E + '/plan_singles.jsonl', 'w') as fo:
    for l in open(plan):
        r = json.loads(l); s = sorted({(a, float(e)) for a, _, L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles': r['smiles'], 'spectra': [[a, e] for a, e in s]}) + '\n'); n += 1; p += len(s)
print('structures', n, 'single predictions', p)
P
  stamp "simulate $k"
  taskset -c 0-15 $PY_ARC -W ignore ms2smiles/tt_sim_pipe2.py --src $E/plan_singles.jsonl --weights "$W" --mode C --out_dir $E/singles \
    --n_workers $nw --shards $(seq -s, 0 $((nw - 1))) --cpu 8 --prefetch 1 --chunk 32 > $E/sim.log 2>&1
  grep -a "done:" $E/sim.log | tail -4
  stamp "assemble $k"
  ASM_SRC="$E/singles/shard_*.jsonl" ASM_PLAN=$plan taskset -c 8-23 $PY_479 ms2smiles/sim3_v5_assemble.py $k $E/final 2>&1 | grep -v "^partition sim" | tail -3
}

store npex        $O/v5final_npex    $O/plan_v5/plan_npex.jsonl    4   # = sim3_v5final/npex (G5: single run instead of three)
store coconut     $O/v5final_coconut $O/plan_v5/plan_coconut.jsonl 4   # = sim3_v5final/coconut
store ext2m       $O/ext2m           $O/ext2m/plan_v5.jsonl        4   # = sim_ext2m/final
store ext3m       $O/ext3m           $O/ext3m/plan_v5.jsonl        4   # = sim_ext3m/final
# COCONUT neighbours, COCONUT gap, PubChem-NP: original plans are on disk; reuse them (their list scripts write into $S, see 06):
store coconut_nbr $O/coconut_nbr     $S/sim_coconut_nbr/plan_v5.jsonl   2
store coconut_nbr07 $O/coconut_nbr07 $S/sim_coconut_nbr07/plan_v5.jsonl 2
store coconut_nbr50 $O/coconut_nbr50 $S/sim_coconut_nbr50/plan_v5.jsonl 2
store coconut_gap $O/coconut_gap     $S/sim_coconut_gap/plan_v5.jsonl   4
# sim_pcnp: plan not on disk (GAP G6) -> pcnp_list.py <dir> ; acq_plan5.py <dir>/structures.jsonl <dir>/plan_v5.jsonl ; then:
if [ -e $O/pcnp/plan_v5.jsonl ]; then store pcnp $O/pcnp $O/pcnp/plan_v5.jsonl 4; else echo "skip pcnp: build $O/pcnp/plan_v5.jsonl first (GAP G6/G7)" >&2; fi
stamp "all done"
