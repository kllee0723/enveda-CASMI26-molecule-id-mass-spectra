#!/bin/bash
# (11-20 user "测") does vLLM prefix caching speed up e2e SAMPLING? mix4 package, Kaggle arguments (split 160,64,32, vote 32, dual, ce_list, seed 0),
# npexab first 20 molecules (--limit 20), --prefix_cache off vs on; compare sampling time (after "vLLM engine ready") and the samples.
# Runs after the v10 65k eval; resume.sh waits for "prefix test done".
cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %T') $1"; }
C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; N=$C/local_eval/npexab; M4=$C/kaggle_e2e_mix4; O=$C/local_eval/prefix_test; mkdir -p $O
until grep -q "v10 65k eval done" logs/cont12_v10/eval65k.out 2>/dev/null; do sleep 30; done
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -eq 0 ]; do sleep 15; done
for v in off on; do
  X=""; [ $v = on ] && X="--prefix_cache"; stamp "sampling, prefix cache $v"
  E2E_INSTRUMENT=timsTOF PYTHONPATH=ms2smiles taskset -c 16-23 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/infer_e2e.py --model_dir $M4 --prior $M4/formula_prior.json \
    --dtype float16 --engine vllm --split 160,64,32 --vote 32 --dual --seed 0 --formula_source fused --gpu_mem 0.3 --workers 4 --ce_list --limit 20 $X \
    --test $N/test.parquet --dump_all $O/$v.all.jsonl --out $O/$v.csv > $O/$v.log 2>&1 || stamp "FAILED $v"
  grep -E "engine ready|wrote" $O/$v.log | tail -2
done
.venv/bin/python - <<PY
import json
def load(f): return {json.loads(l)['m']: json.loads(l)['rows'] for l in open(f)}
a, b = load('$O/off.all.jsonl'), load('$O/on.all.jsonl'); same = sum(sorted(map(str, a[m])) == sorted(map(str, b.get(m, []))) for m in a)
top = sum((a[m][0][1] if a[m] else None) == (b.get(m) or [[None, None]])[0][1] for m in a)
ov = [len({r[0] for r in a[m]} & {r[0] for r in b.get(m, [])}) / max(1, len({r[0] for r in a[m]} | {r[0] for r in b.get(m, [])})) for m in a]
print(f'molecules {len(a)} | identical sample sets {same} | same first row {top} | distinct-structure Jaccard mean {sum(ov) / len(ov):.3f}')
PY
stamp "prefix test done"
