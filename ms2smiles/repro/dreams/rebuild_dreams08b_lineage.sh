#!/bin/bash
# RECONSTRUCTED, not the original command (written 2026-12-11 for ms2smiles/REPRODUCE_DREAMS.md; syntax-checked only, never run).
#
# Re-runs the DreaMS-encoder Qwen3.5-0.8B ("dreams08b" / "dreams24") lineage that produced the two shipped weights
#   r4prod  = e2e_dreams08b_r4prod checkpoint-153043   -> Kaggle wuliaokaola/casmi26-e2e-dreams08b-r4prod   (sha256 6b5dee93...)
#   r5lprod = e2e_dreams08b_r5lprod checkpoint-126863  -> Kaggle wuliaokaola/casmi26-e2e-dreams08b-r5lprod  (sha256 5d189d43...)
# by calling the ORIGINAL chain scripts in logs/e2e_clean/ (they hold the exact commands, seeds and hyper-parameters) on a COPY whose
# output root is rewritten to a fresh directory, so nothing of the original run is read-modified or resumed by accident
# (the originals keep *.ok markers and checkpoints in place: running them unchanged would SKIP data steps and RESUME old checkpoints).
#
# What this wrapper adds that was manual / interactive in the original run (sources: our internal work log and the local run output rw_chain.out, neither published):
#   * round 1 (dreams08b.sh) was stopped by hand after checkpoint-300000 of 313,530 steps (logs/e2e_clean/stop_at_300k.sh);
#   * the "production" round (dreams_prod.sh) was stopped after checkpoint-150000 of 153,043 (team lead: "stop at 150k steps");
#   * round 3 (rw_chain.sh) was stopped after checkpoint-120000 of 128,023 (team lead: "test at 120k");
#   the LR schedule of these three runs is the full-epoch cosine (num_train_epochs 1, max_steps -1 in args.json), so we must NOT pass
#   MAX_STEPS (that would compress the schedule); instead train normally and stop the process group once checkpoint-N is complete.
#   * val_a400_dreams.jsonl was built interactively (no script found) -> linked from the original run (preserved intermediate).
#   * c30 round-2 rows and r4prod rows were zstd-compressed after use; later scripts read the .zst names -> recreated with zstd -k.
#
# Inputs that are NOT rebuilt here (preserved intermediates, symlinked from the original HDD root; provenance in REPRODUCE_DREAMS.md /
# REPRODUCE_GLACIER.md): GLACIER "C production" simulation stores (sim3_v5final, sim_ext2m, sim_ext3m, sim_alt, sim_c40, sim_c30,
# sim_coconut_nbr*, sim_pcnp, sim_coconut_gap, sim_lotus07, sim_lotus07r), A/B-invisible keep lists (ab_invisible_v1), the real-structure
# file (e2e_abinv_v1/real_struct_file.json), the small-vocabulary base (e2e_clean_v1/base_sv2, small_vocab2), magma_smoke (CE-fill 80 eV
# store used by mix5_ce80.py). The DreaMS SSL weights are read from casmi/external/dreams/ssl_model.ckpt (spec_encoder.DREAMS_CKPT).
#
# Hardware / time of the original: 1x RTX 5090 (32 GB), ~3 it/s at BS 24; r1 ~28 h, r2 ~13.5 h, prod ~14 h, rw ~11 h, r4 ~14.5 h,
# r4prod ~14.7 h, r5l ~6.7 h, r5lprod ~11.7 h (train.log timestamps). Training is not bit-reproducible on GPU (bf16 autocast, flash-attn).
#
# Usage:  NEWB=/path/to/empty/dir STAGES="r1 r2 prod rw r4 r4prod r5l r5lprod" bash ms2smiles/repro/dreams/rebuild_dreams08b_lineage.sh
#   r4prod needs r4 + prod; r5l needs r4 + r2 (c30 rows); r5lprod needs r5l + r4prod + r2.  Each stage is skipped if its final checkpoint exists.
set -euo pipefail
REPO=/home/ri/Dev/CASMI
OLDB=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
NEWB=${NEWB:?set NEWB to a fresh output root}
STAGES=${STAGES:-"r1 r2 prod rw r4 r4prod r5l r5lprod"}
S=$NEWB/_scripts; L=$NEWB/_logs
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
[ "$NEWB" != "$OLDB" ] || { echo "NEWB must differ from the original root"; exit 1; }
mkdir -p "$NEWB" "$S" "$L" "$NEWB/tmp" "$NEWB/hf_datasets_cache"
cd "$REPO"

# 0 inputs: symlink the preserved intermediates into the new root (read-only use)
for d in sim3_v5final sim_ext2m sim_ext3m sim_alt sim_c40 sim_c30 sim_coconut_nbr sim_coconut_nbr07 sim_coconut_nbr50 sim_pcnp \
         sim_coconut_gap sim_lotus07 sim_lotus07r ab_invisible_v1 e2e_abinv_v1 e2e_clean_v1 small_vocab2 magma_smoke; do
  [ -e "$NEWB/$d" ] || ln -s "$OLDB/$d" "$NEWB/$d"
done

# copy an original chain script, point its B= root at NEWB and replace the original run-directory names by the rebuilt ones
ckpt() { ls -d "$NEWB/$1"/out/v*/checkpoint-"$2" 2>/dev/null | head -1; }
rundir() { basename "$(dirname "$(ckpt "$1" "$2")")"; }
prep() {   # prep SRC_NAME -> $S/SRC_NAME
  local src=logs/e2e_clean/$1 dst=$S/$1
  sed -e "s#B=$OLDB#B=$NEWB#g" -e 's#v0-20261202-\*#v*#g' "$src" > "$dst"
  [ -n "$(ckpt e2e_dreams08b_c30 138125)" ] && sed -i "s#v0-20261129-031250#$(rundir e2e_dreams08b_c30 138125)#g" "$dst"
  [ -n "$(ckpt e2e_dreams08b_rw 120000)" ] && sed -i "s#v0-20261130-105419#$(rundir e2e_dreams08b_rw 120000)#g" "$dst"
  [ -n "$(ckpt e2e_dreams08b_r4 145356)" ] && sed -i "s#v0-20261202-031824#$(rundir e2e_dreams08b_r4 145356)#g" "$dst"
  [ -n "$(ckpt e2e_dreams08b_r5l 71057)" ] && sed -i "s#v0-20261209-150036#$(rundir e2e_dreams08b_r5l 71057)#g" "$dst"
  if grep -q "$OLDB/e2e_dreams08b" "$dst"; then echo "WARNING: $1 still names an original e2e_dreams08b output path:"; grep -n "$OLDB/e2e_dreams08b" "$dst"; fi
  bash -n "$dst"
}
# run a training script and stop its process group once checkpoint-STEP is completely written (as logs/e2e_clean/stop_at_300k.sh did)
run_stop_at() {   # run_stop_at SCRIPT OUTDIR_NAME STEP [env ...]
  local scr=$1 od=$2 step=$3; shift 3
  local pf=$L/${scr%.sh}.pgid; rm -f "$pf"
  # the inner bash becomes the session / process-group leader and records its own PID (memory note: never trust setsid's $!)
  setsid bash -c 'echo $$ > "$0"; exec env "$@"' "$pf" "$@" bash "$S/$scr" > "$L/${scr%.sh}.out" 2>&1 &
  until [ -s "$pf" ]; do sleep 1; done
  local pid; pid=$(cat "$pf")
  until [ -s "$(ckpt "$od" "$step")/trainer_state.json" ]; do kill -0 $pid 2>/dev/null || { stamp "STOP: $scr exited before checkpoint-$step"; exit 1; }; sleep 30; done
  sleep 90; stamp "checkpoint-$step written -> SIGTERM process group $pid"; kill -TERM -- -$pid 2>/dev/null || true; sleep 60
  kill -KILL -- -$pid 2>/dev/null || true
}
run() { local scr=$1; shift; env "$@" bash "$S/$scr" > "$L/${scr%.sh}.out" 2>&1 || { stamp "FAILED $scr (see $L/${scr%.sh}.out)"; exit 1; }; }
has() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

if has r1 && [ -z "$(ckpt e2e_dreams08b_v1 300000)" ]; then
  stamp "r1: data (dreams08b_data.sh) + train from base_sv2 + DreaMS SSL, LR 3e-5, stop at 300k"
  mkdir -p "$NEWB/e2e_dreams08b_v1"; ln -sf "$OLDB/e2e_dreams08b_v1/val_a400_dreams.jsonl" "$NEWB/e2e_dreams08b_v1/val_a400_dreams.jsonl"
  prep dreams08b_data.sh; run dreams08b_data.sh
  prep dreams08b.sh; run_stop_at dreams08b.sh e2e_dreams08b_v1 300000 START=1
fi
if has r2 && [ -z "$(ckpt e2e_dreams08b_c30 138125)" ]; then
  stamp "r2: 3 new real draws (c35_real.sh) + c30 sim rows + equal replay, train from r1 ckpt-300000, LR 1e-5 (c30_chain.sh DATA=1 TRAIN=1)"
  prep c35_real.sh; run c35_real.sh
  prep c30_chain.sh; run c30_chain.sh SEL_T=0.35 SEL_NP=0 DATA=1 TRAIN=1 LR2=1e-5
fi
if has prod && [ -z "$(ckpt e2e_dreams08b_prod 150000)" ]; then
  stamp "prod: A/B-derived sims + real incl. A/B + 1.5M round-2 replay, train from r2 ckpt-138125, stop at 150k"
  prep dreams_prod.sh; run_stop_at dreams_prod.sh e2e_dreams08b_prod 150000
fi
if has rw && [ -z "$(ckpt e2e_dreams08b_rw 120000)" ]; then
  stamp "rw (round 3): re-weighted sims + 3 new real draws, train from r2 ckpt-138125, stop at 120k"
  prep rw_chain.sh; run_stop_at rw_chain.sh e2e_dreams08b_rw 120000
fi
if has r4 && [ -z "$(ckpt e2e_dreams08b_r4 145356)" ]; then
  stamp "r4 (clean): data r4_chain.sh, train from rw ckpt-120000 (r4_train.sh)"
  prep r4_chain.sh; run r4_chain.sh
  prep r4_train.sh; run r4_train.sh
fi
if has r4prod && [ -z "$(ckpt e2e_dreams08b_r4prod 153043)" ]; then
  stamp "r4prod (SHIPPED): prod train.jsonl re-shuffled (seed 20261203), train from r4 ckpt-145356"
  prep r4prod_train.sh; run r4prod_train.sh
fi
if has r5l && [ -z "$(ckpt e2e_dreams08b_r5l 71057)" ]; then
  stamp "r5l (clean, LOTUS): data + train from r4 ckpt-145356 (r5l_chain.sh)"
  [ -s "$NEWB/e2e_dreams08b_c30/tmp/new.jsonl.zst" ] || zstd -q -k "$NEWB/e2e_dreams08b_c30/tmp/new.jsonl"
  prep r5l_chain.sh; run r5l_chain.sh
fi
if has r5lprod && [ -z "$(ckpt e2e_dreams08b_r5lprod 126863)" ]; then
  stamp "r5lprod (SHIPPED): r4prod rows minus the round-2 replay + LOTUS redraw, train from r5l ckpt-71057"
  [ -s "$NEWB/e2e_dreams08b_c30/train.jsonl.zst" ] || zstd -q -k "$NEWB/e2e_dreams08b_c30/train.jsonl"
  [ -s "$NEWB/e2e_dreams08b_r4prod/train.jsonl.zst" ] || zstd -q -k "$NEWB/e2e_dreams08b_r4prod/train.jsonl"
  prep r5lprod_data.sh; run r5lprod_data.sh
  # r5lprod_train.sh waits for "compress done" in the ORIGINAL logs/e2e_clean/r5lprod_compress.out (present) -> no compression needed here
  prep r5lprod_train.sh; run r5lprod_train.sh
fi
stamp "done. Compare: $NEWB/e2e_dreams08b_r5lprod/out/v*/checkpoint-126863 (original val loss 0.3003) and r4prod checkpoint-153043 (0.3018);"
stamp "weights will not be bit-identical; stage the Kaggle dataset with ms2smiles/repro/dreams/stage_kaggle_dreams_dataset.sh (see REPRODUCE_DREAMS.md)."
