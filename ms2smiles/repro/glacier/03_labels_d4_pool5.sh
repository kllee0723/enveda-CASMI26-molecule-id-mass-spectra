#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (assembled from the original label / pool scripts; syntax-checked only, never run).
# Depth-4 MAGMA labels + the two filter layers + pool5 (GLACIER.md "标签筛选第 1 层 / 第 2 层", "训练池 pool5"); inputs of stage 8 (e6) onwards.
# Original sources ($M = casmi/ms2smiles/magma_smoke):
#   part9  enveda-180 relabel, depth 4, 10 ppm  : $M/base3/part9/label9.sh   (glacier_ft_data4.py, Rust core, 16 workers)       ORIGINAL
#   part10 base4 non-enveda rows, a10 / b50      : $M/base3/part10/label10.sh (glacier_ft_data5.py, 16 workers)                 ORIGINAL
#   part11 npex / b50 / a10 / riken50            : $M/base3/part11/label11.sh (glacier_ft_data5.py)                              ORIGINAL
#          a10 rest (a10b, memory-guarded), a10_all = a10 + a10b deduplicated: part11/label_a10b.sh (glacier_ft_data6.py)        ORIGINAL
#          rikenO (riken Orbitrap at 10 ppm): part11/label_rikenO.sh (glacier_ft_data6.py)                                    ORIGINAL
#          envrest (enveda leftovers) : part11/label_envrest.sh + ms2smiles/envrest_merge.py -> pool5/envrest_ok.jsonl (1,988 rows) ORIGINAL
#   statistics  : ms2smiles/label_filter_stats.py logs/label_filter      -> rows.parquet (per-spectrum ex / nex / left60)
#   layer 1     : logs/label_filter/layer1.parquet = hand decision from by_source.csv + decoy stats (GAP G10: no script; COPIED here)
#   pool        : $M/pool5/run.sh  (glacier_pool.py build logs/glacier_pool5; logs/glacier_pool5 -> $M/pool5) ORIGINAL; draws epoch 0 and 1 (cap 8)
# The make_missing.py selectors of part10/part11 hard-code $M and would overwrite the originals, so this script COPIES the original missing.parquet
# files (all present on 12-11). label_filter_stats.py / glacier_pool.py / envrest_merge.py hard-code $M and logs/label_filter: they are copied into
# $OUT_ROOT/code with those paths rewritten, so the originals stay untouched.
# Expected (original logs): pool 1,438,288 rows / 252,156 molecules; 1,278,977 rows per epoch draw.
# CPU only, E-cores.
. "$(dirname "$0")/00_env.sh"
O=$OUT_ROOT; P3=$O/base3; LF=$O/label_filter; C=$O/code; mkdir -p $LF $C $O/pool5
need "$REPO/logs/label_filter/layer1.parquet"

lab() {  # lab <script> <dir> <ppm> <workers> [extra env]
  local s=$1 d=$2 ppm=$3 w=$4; shift 4
  env "$@" GL_DEPTH=4 GL_PPM=$ppm PYTHONPATH=$MAGMA_PYTHONPATH taskset -c 8-23 nice -n 19 $PY_ARC -W ignore ms2smiles/$s "$MSPRED" $d $w > $d/label.log 2>&1
  stamp "$(basename $d): $(tail -n 1 $d/label.log)"
}
for d in part9 part10/a10 part10/b50 part11/npex part11/b50 part11/a10 part11/a10b part11/riken50 part11/rikenO part11/envrest; do
  mkdir -p $P3/$d; need $M/base3/$d/missing.parquet; cp $M/base3/$d/missing.parquet $P3/$d/
done
stamp "part9 enveda depth 4";            lab glacier_ft_data4.py $P3/part9 10 16
stamp "part10 b50 / a10";                lab glacier_ft_data5.py $P3/part10/b50 50 16; lab glacier_ft_data5.py $P3/part10/a10 10 16
stamp "part11 npex / b50 / riken50";     lab glacier_ft_data5.py $P3/part11/npex 10 16; lab glacier_ft_data5.py $P3/part11/b50 50 16; lab glacier_ft_data5.py $P3/part11/riken50 50 16
# a10 was originally stopped half-way (one worker grew to 80 GB) and finished as a10b with data6; a rebuild can label the whole a10 set with data6
# (memory guard: 8 GB per worker, 120 s per molecule) and then a10b is empty. Kept as in the original for traceability:
stamp "part11 a10 (data6) + a10b";       lab glacier_ft_data6.py $P3/part11/a10 10 16 GL_MEM_GB=8; lab glacier_ft_data6.py $P3/part11/a10b 10 16 GL_MEM_GB=8
P=$P3/part11 $PY_VENV - <<'PY'
import json, os
P = os.environ['P']; seen = set(); n = 0
with open(f'{P}/a10_all.jsonl', 'w') as f:
    for k in ('a10', 'a10b'):
        for l in open(f'{P}/{k}/extra.jsonl'):
            try:
                x = json.loads(l)['name']
            except Exception:
                continue
            if x not in seen:
                seen.add(x); f.write(l if l.endswith('\n') else l + '\n'); n += 1
print(f'a10_all.jsonl: {n} rows')
PY
stamp "part11 rikenO / envrest";         lab glacier_ft_data6.py $P3/part11/rikenO 10 16 GL_MEM_GB=8; lab glacier_ft_data6.py $P3/part11/envrest 10 16 GL_MEM_GB=8

stamp "copy filter / pool code with the output paths rewritten"
for f in label_filter_stats.py glacier_pool.py envrest_merge.py synth_frag.py; do
  sed -e "s#/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke#$O#g" -e "s#Path('logs/label_filter')#Path('$LF')#g" \
      -e "s#sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')#sys.path.insert(0, '$C')#" ms2smiles/$f > $C/$f
done
for f in ms2smiles/*.py; do b=$(basename $f); [ -e $C/$b ] || ln -s $REPO/$f $C/$b; done
cp $REPO/logs/label_filter/layer1.parquet $LF/   # GAP G10: hand decision, reused as is

stamp "label statistics -> rows.parquet"
PYTHONPATH=$C taskset -c 8-23 nice -n 19 $PY_ARC -W ignore $C/label_filter_stats.py $LF > $LF/run.log 2>&1
stamp "pool5 build + epoch draws 0 / 1"
PYTHONPATH=$C taskset -c 8-23 nice -n 19 $PY_ARC -W ignore $C/glacier_pool.py build $O/pool5 > $O/pool5/run.log 2>&1; tail -3 $O/pool5/run.log
for ep in 0 1; do PYTHONPATH=$C taskset -c 8-23 nice -n 19 $PY_ARC -W ignore $C/glacier_pool.py draw $O/pool5 $ep 8 >> $O/pool5/run.log 2>&1; done
stamp "envrest -> pool5/envrest_ok.jsonl"
PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/envrest_merge.py >> $O/pool5/run.log 2>&1
stamp "all done"
