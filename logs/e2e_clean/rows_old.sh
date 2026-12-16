#!/bin/bash
# (11-22 user "新训的glacier…只是为了本地验证…不需要重模拟…0.8b也是") clean 0.8B rows from ALL OLD simulations (old GLACIER C production ft_C_prod, plan v5):
# npex range T>=0.5 (sim3_v5final/npex) + ext2m + COCONUT + COCONUT neighbours 1-3 + ext3m + PubChem-NP (sim_pcnp 4 parts); keep = store structures minus
# exclude_ab_v1 minus structures of earlier stores (one row per structure); real rows = e2e_clean_v1's cleaned 4 draws (rule 13 + A/B out).
# > 500 Da 18 %, instrument GLACIER, formula-first + 50:50 canonical / random, rule-15 check. CPU cores 8-23 nice 19 (training on 0-7). NO training.
set -o pipefail; cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; R=$B/e2e_clean_v1; PY=.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e
declare -A SRC=([npex]=$B/sim3_v5final/npex [ext2m]=$B/sim_ext2m/final [coconut]=$B/sim3_v5final/coconut [nbr]=$B/sim_coconut_nbr/final \
  [nbr07]=$B/sim_coconut_nbr07/final [nbr50]=$B/sim_coconut_nbr50/final [ext3m]=$B/sim_ext3m/final)
stamp "sim rows (7 stores x 2 parts + PubChem-NP 4 x 1), cores 8-23"
c=8; pids=()
for k in npex ext2m coconut nbr nbr07 nbr50 ext3m; do for p in 0 1; do
  taskset -c $c nice -n 19 $PY -W ignore ms2smiles/sim3_rows.py ${SRC[$k]} --out $O/${k}_rows_$p.jsonl --keep_ik14 $O/keep_$k.json --seed 61 --part $p/2 > $O/${k}_rows_$p.log 2>&1 &
  pids+=($!); c=$((c + 1)); [ $c -gt 23 ] && c=8; done; done
for s in 0 1 2 3; do
  taskset -c $c nice -n 19 $PY -W ignore ms2smiles/sim3_rows.py $B/sim_pcnp/final_s$s --out $O/pcnp_rows_s$s.jsonl --keep_ik14 $O/keep_pcnp.json --seed 62 > $O/pcnp_rows_s$s.log 2>&1 &
  pids+=($!); c=$((c + 1)); [ $c -gt 23 ] && c=8; done
for p in "${pids[@]}"; do wait $p; done
for k in npex ext2m coconut nbr nbr07 nbr50 ext3m; do cat $O/${k}_rows_[01].jsonl > $O/${k}_rows.jsonl; echo "$k: $(wc -l < $O/${k}_rows.jsonl) rows"; done
cat $O/pcnp_rows_s[0-3].jsonl > $O/pcnp_rows.jsonl; echo "pcnp: $(wc -l < $O/pcnp_rows.jsonl) rows"
stamp "heavy cut 0.18 + instrument line"
i=1; for k in npex ext2m coconut nbr nbr07 nbr50 ext3m pcnp; do
  $PY ms2smiles/heavy_cut2.py $O/${k}_rows.jsonl $O/${k}_c18.jsonl $((i + 70)) 0.18; i=$((i + 1))
  $PY ms2smiles/add_instr.py --src $O/${k}_c18.jsonl --out $O/${k}_i.jsonl --fixed GLACIER | tail -1; done
stamp "formula-first (8 sim stores + real)"
taskset -c 8-23 nice -n 19 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff.jsonl $O/npex_i.jsonl $O/ext2m_i.jsonl $O/coconut_i.jsonl $O/nbr_i.jsonl $O/nbr07_i.jsonl $O/nbr50_i.jsonl $O/ext3m_i.jsonl $O/pcnp_i.jsonl \
  $R/real_v4g_ce80_r13ab.jsonl $R/real_v4h_ce80_r13ab.jsonl $R/real_v4i_ce80_r13ab.jsonl $R/real_v4j_ce80_r13ab.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff.jsonl); taskset -c 8-23 nice -n 19 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff.jsonl --n $N --seed 98 --out $O/train.jsonl 2>&1 | tail -1
stamp "rows $N | merged-spectrum rows $(grep -c 'eV (merged)' $O/train.jsonl) | 80 eV blocks $(grep -c ' 80 eV: <spec>' $O/train.jsonl) | steps at bs 24 $((N / 24))"
stamp "rule 15 check"; taskset -c 8-23 $PY ms2smiles/check_exclusion.py $O/train.jsonl
stamp "all done"
