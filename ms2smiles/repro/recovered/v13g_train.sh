#!/bin/bash
# v13g: v12f final + 1 epoch of: real rows 2 fresh draws of all structures outside fold 0 (seeds 6, 7; v2g, v2h) and 2 of the fold-0 structures outside eval v3 (seeds 8, 9; v2i, v2j, v12f_structs.json),
# ICEBERG sims re-drawn (seed 3), new GLACIER sims (COCONUT 64k + PubChem-NP 1.44M, added, not replacing). Formula-first, 50:50 canonical/random, small_vocab2 (inherited), fp32 + bf16 autocast, LR 5e-6, BS 24.
# Eval v3 is NOT scaffold-clean for this model; judge it by e2e-only public LB against v12f 0.194.
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; H=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np; D=$B/v13g_data; mkdir -p $D
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
OUT=$B/out/q08b_v13g; LOG=$B/v13g_mrr.log; PY=.venv/bin/python
T="--no_mapper --h2o_frac 0 --na_keep 1.0 --policy work/ms2smiles/adduct_policy.json --tims_ces --seed 3"
evaluate() {  # <dir> <tag> <gpu_mem>
  $PY ms2smiles/eval_ff.py --ckpt $1 --tag "$2 plain" --log $LOG --out_dir $1/ff_eval --gpu_mem $3 --no_nof > $1.eval.log 2>&1 || echo "eval_ff failed $2"
  $PY ms2smiles/canon_mix.py eval --ckpt $1 --out_dir $1/ff_eval --tag "$2" --log $LOG --gpu_mem $3 >> $1.eval.log 2>&1 || echo "canon_mix failed $2"
  echo "$(TZ=Asia/Tokyo date +%T) $(tail -1 $LOG | cut -c1-300)"
}
echo "$(TZ=Asia/Tokyo date +%T) real rows"
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2g --seed 6 --train_only 2>&1 | tail -1
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2h --seed 7 --train_only 2>&1 | tail -1
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2i --seed 8 --train_only --struct_file $B/v12f_structs.json 2>&1 | tail -1
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2j --seed 9 --train_only --struct_file $B/v12f_structs.json 2>&1 | tail -1
for t in v2g v2h v2i v2j; do [ -s work/ms2smiles/train_fold0_$t.jsonl ] || { echo "data failed: real $t"; exit 1; }; done
echo "$(TZ=Asia/Tokyo date +%T) ICEBERG sim rows, seed 3"
$PY ms2smiles/build_sim_rows.py --src_dir $H/sim2 --out $D/sim2_s3.jsonl --workers 12 $T 2>&1 | tail -1
$PY ms2smiles/build_sim_rows.py --src_dir $H/sim1raw --out $D/sim1raw_s3.jsonl --workers 12 $T 2>&1 | tail -1
$PY ms2smiles/build_sim_rows.py --src_dir $B/sim_coconut_raw --out $D/coconut_s3.jsonl --workers 4 $T 2>&1 | tail -1
for f in sim2_s3 sim1raw_s3 coconut_s3; do [ -s $D/$f.jsonl ] || { echo "data failed: $f"; exit 1; }; done
echo "$(TZ=Asia/Tokyo date +%T) formula first"
$PY ms2smiles/formula_first_rows.py $D/all_ff.jsonl work/ms2smiles/train_fold0_v2g.jsonl work/ms2smiles/train_fold0_v2h.jsonl work/ms2smiles/train_fold0_v2i.jsonl work/ms2smiles/train_fold0_v2j.jsonl $D/coconut_s3.jsonl $D/sim2_s3.jsonl $D/sim1raw_s3.jsonl $B/sim_coconut_glacier/coconut_gl_s2.jsonl $B/sim_pubchem_glacier/pubchem_gl_s2.jsonl 2>&1 | tail -1 || { echo "data failed: ff"; exit 1; }
N=$(wc -l < $D/all_ff.jsonl); echo "rows $N"
echo "$(TZ=Asia/Tokyo date +%T) leak check"
$PY - "$D/all_ff.jsonl" <<'P' || { echo "data failed: leak check"; exit 1; }
import json, sys
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog('rdApp.*')
def keys(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    return Chem.MolToSmiles(m), MolToInchiKey(m)[:14]
def row(l):
    return keys(json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1])
if __name__ == '__main__':
    ev, smi = set(), set()
    for f in ('val_eval_predf_fold0_v3', 'val_eval_predf1_fold0_v3', 'val_eval_predf2_fold0_v3', 'val_eval_nof_fold0_v3', 'val_fold0_v3_500'):
        for l in open(f'work/ms2smiles/{f}.jsonl'):
            d = json.loads(l); ev.add(int(d['struct_idx'])); smi.add(d['messages'][-1]['content'].strip().split('\n')[-1])
    tr = set()
    for t in ('v2g', 'v2h', 'v2i', 'v2j'):
        tr |= {int(json.loads(l)['struct_idx']) for l in open(f'work/ms2smiles/train_fold0_{t}.jsonl')}
    n_idx = len(tr & ev)
    K = [keys(s) for s in smi]; can = {k[0] for k in K if k}; blk = {k[1] for k in K if k}
    n = exact = flat = 0
    with Pool(12) as p:
        for k in p.imap_unordered(row, open(sys.argv[1]), chunksize=2000):
            n += 1
            if k: exact += k[0] in can; flat += k[1] in blk
    print(f'rows {n}, real structs {len(tr)}, eval structs {len(ev)} ({len(can)} canonical), real struct_idx overlap {n_idx}, rows exact eval SMILES {exact}, rows same InChIKey block (stereo-flat) {flat}', flush=True)
    assert n_idx == 0 and exact == 0
P
$PY ms2smiles/canon_mix.py build --src $D/all_ff.jsonl --n $N --seed 61 --out $B/train_v13g_mix.jsonl 2>&1 | tail -1 || { echo "data failed: mix"; exit 1; }
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$(ls -d $B/out/q08b_v12f/v*/checkpoint-2799) TRAIN=$B/train_v13g_mix.jsonl VAL=work/ms2smiles/val_fold0_v3_500.jsonl EPOCHS=1 LR=5e-6 BS=24 SAVE_STEPS=50000 EVAL_STEPS=5000 OUT=$OUT DTYPE=float32 BF16=true bash ms2smiles/train.sh > $B/train_q08b_v13g_fold0.log 2>&1 &
TP=$!
done=" "
while kill -0 $TP 2>/dev/null; do
  for d in $(ls -d $OUT/v*/checkpoint-* 2>/dev/null | grep -v eval.log | sort -V); do
    s=${d##*-}; case "$done" in *" $s "*) continue;; esac
    [ -f "$d/trainer_state.json" ] && [ -f "$d/tokenizer.json" ] && [ -f "$d/processor_config.json" ] && [ -f "$d/model.safetensors" ] || continue
    sleep 60; kill -0 $TP 2>/dev/null || break
    K=$B/eval_ckpts/q08b_v13g_$s; mkdir -p $K
    for f in model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja preprocessor_config.json processor_config.json; do ln -f $d/$f $K/$f; done
    done="$done$s "; echo "$(TZ=Asia/Tokyo date +%T) eval step $s"; evaluate $K "v13g step $s" 0.3
  done
  sleep 60
done
wait $TP || { echo "train failed"; tail -3 $B/train_q08b_v13g_fold0.log | cut -c1-300; exit 1; }
d=$(ls -d $OUT/v*/checkpoint-* | grep -v eval.log | sort -V | tail -1); echo "$(TZ=Asia/Tokyo date +%T) final eval $d"; evaluate $d "v13g final $(basename $d)" 0.85
echo "$(TZ=Asia/Tokyo date +%T) all done"
