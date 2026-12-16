#!/bin/bash
# (11-26 user "先把真实谱那部分准备起来" -> "数据准备完后，开训") clean 0.8B continuation on NEW data only:
#   sim  = second acquisition pattern (sim_alt/{npex,coconut}/final, GLACIER C production) -> sim3_rows (one row per structure, <= 4 spectra, exclude_ab_v1)
#          -> > 500 Da kept at 18 % (heavy_cut2, as rows_old.sh) -> instrument GLACIER -> noisify_rows --timstof (noise + label timsTOF, as the 11-25 arm 3)
#          -> formula-first + 50:50 canonical / random -> rule 15
#   real = cont2/real_xyz.jsonl (new draws v4x/y/z, prepared, rule 15 OK)
#   train: from out2 checkpoint-288158 (continue-run start), 1 epoch, LR 1e-5 (as every mix-line stage), BS 24, fp32 + bf16, full checkpoints every
#          10,000 (resumable), eval loss every 10,000 (A/B val), P-cores 0-7 -> A and B 400 sampling of the final vs the start.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1; C=$O/cont2; L=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
until grep -qE "all done|FAILED" logs/sim_alt/run.out; do sleep 60; done
grep -q FAILED logs/sim_alt/run.out && { stamp "STOP: simulation failed"; exit 1; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e
stamp "1 sim rows"; i=1
for k in npex coconut; do
  taskset -c 0-7 $PY -W ignore ms2smiles/sim3_rows.py $B/sim_alt/$k/final --out $C/sim_${k}_rows.jsonl --exclude_ik14 /home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json --seed $((170 + i)) 2>&1 | tail -1
  $PY ms2smiles/heavy_cut2.py $C/sim_${k}_rows.jsonl $C/sim_${k}_c18.jsonl $((180 + i)) 0.18
  $PY ms2smiles/add_instr.py --src $C/sim_${k}_c18.jsonl --out $C/sim_${k}_i.jsonl --fixed GLACIER | tail -1
  taskset -c 0-7 $PY ms2smiles/noisify_rows.py $C/sim_${k}_i.jsonl $C/sim_${k}_nt.jsonl --timstof; i=$((i + 1)); done
stamp "2 formula-first + canonical / random"
taskset -c 0-7 $PY -W ignore ms2smiles/formula_first_rows.py $C/ff_sim.jsonl $C/sim_npex_nt.jsonl $C/sim_coconut_nt.jsonl 2>&1 | tail -1
N=$(wc -l < $C/ff_sim.jsonl); taskset -c 0-7 $PY -W ignore ms2smiles/canon_mix.py build --src $C/ff_sim.jsonl --n $N --seed 132 --out $C/sim_alt.jsonl 2>&1 | tail -1
stamp "3 rule 15"; taskset -c 0-7 $PY ms2smiles/check_exclusion.py $C/sim_alt.jsonl
stamp "4 train file"; cat $C/sim_alt.jsonl $C/real_xyz.jsonl | shuf --random-source=<(yes 41) > $C/train.jsonl
NT=$(wc -l < $C/train.jsonl); stamp "rows $NT (sim $(wc -l < $C/sim_alt.jsonl), real $(wc -l < $C/real_xyz.jsonl)) | GLACIER lines $(grep -c 'Instrument: GLACIER' $C/train.jsonl || true) | steps at bs 24 $((NT / 24))"
stamp "5 train"; C0=$(ls -d $O/out2/v0-*/checkpoint-288158 | head -1)
MODEL=$C0 TRAIN=$C/train.jsonl VAL=work/ms2smiles/val_ab/val_ab_v1_500_instr.jsonl EPOCHS=1 LR=1e-5 WARMUP=0.01 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$C/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh > $C/train.log 2>&1
grep -oE "'eval_loss': '[0-9.]+'[^}]*global_step/max_steps': '[0-9/]+" $C/train.log | sed -E "s/.*eval_loss': '([0-9.]+)'.*steps': '([0-9/]+)/\2 eval_loss \1/"
CK=$(ls -d $C/out/v*/checkpoint-* | sort -V | tail -1); stamp "6 A / B sampling of $CK"
for G in A B; do D=$L/eval$G/model_cont2; mkdir -p $D; for f in chat_template.jinja config.json generation_config.json model.safetensors preprocessor_config.json processor_config.json tokenizer_config.json tokenizer.json; do ln -f $CK/$f $D/$f; done; cp $L/evalA/model_final/formula_prior.json $D/
  EVAL_GROUP=$G EVALA_CPUS=14-23 $AP -W ignore ms2smiles/evalA_run.py --model $D --run $L/eval$G/run_cont2 --only_sample --gpu_mem 0.5 > $L/eval$G/run_cont2.log 2>&1; done
$AP - <<'PY'
import pandas as pd, numpy as np
L = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval'; rng = np.random.default_rng(0)
ci = lambda x: (lambda bs: f'{x.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')([x[rng.integers(0, len(x), len(x))].mean() for _ in range(3000)])
for G, gs in (('A', 'A'), ('B', 'B'), ('A+B', 'AB')):
    R = {k: pd.concat([pd.read_csv(f'{L}/eval{g}/{d}/rr_sample.csv') for g in gs]).set_index('molecule_id') for k, d in (('start', 'run_final_all'), ('noisy+timsTOF 10k', 'run_noise_noisy_ti'), ('cont2', 'run_cont2'))}
    b = R['start']; print(f'== {G} ({len(b)})')
    for k, r in R.items():
        r = r.reindex(b.index); print(f'{k:18s} all {r.rr.mean():.4f} top1 {(r.rr == 1).mean():.3f} | ' + ' '.join(f'{v} {r.rr[b.vset == v].mean():.4f}' for v in ('npex', 'np', 'tims')))
    d = (R['cont2'].rr.reindex(b.index) - b.rr).values; print(f'  cont2 - start {ci(d)} | ' + ' '.join(f'{v} {ci(d[(b.vset == v).values])}' for v in ('npex', 'np', 'tims')))
PY
stamp "all done"
