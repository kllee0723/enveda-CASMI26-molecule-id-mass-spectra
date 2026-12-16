#!/bin/bash
# (12-11 user "用d24的生产版配方+B ，大概200万？" -> "开始造数据") mix4 PRODUCTION training data, MIX4 ROW FORMAT (data only; training = separate approval,
# would continue from v13g_mix4 checkpoint-78556). Blocks (d24-prod recipe re-rendered in mix4 format: sim3_rows defaults = 32 peaks linear, GLACIER label, no noisify, no sqrt):
#   1 real: 2 full draws build_data --struct_file all (seeds 71/72), mix4 flags --atom_counts --test_adducts --ce_list, add_instr per row, rule 13
#   2 B: 2 more full draws (seeds 73/74) keep only structures mix4 never saw (not in its 4 real draws work/ms2smiles/train_fold0_v4g..v4j)
#   3 A/B-derived neighbour sims (npex > ext2m > ext3m stores, keep ab_derived_v1, one per structure), heavy 0.18, cap 700k
#   4 LOTUS self 2 draws + neighbours (r5l keep lists / prio, A/B excluded as r5lprod), heavy 1 (user 12-09 "不要压lotus"), nbr cap so block ~500k
#   5 COCONUT replay (sim3_v5final/coconut), heavy 0.18, cap 150k
#   sims: add_instr GLACIER + hpeak; all: formula-first -> 50:50 canonical/random -> shuffle; checks: small_vocab2, format, A/B count
# CPU only, cores 8-23. Stops below 15 GB free. Idempotent steps (*.ok).
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
O=$B/v13g_mix4prod; T=$O/tmp; R5=$B/e2e_dreams08b_r5l/tmp; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python
ABX=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json; DER=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_derived_v1.json
SF=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/lists/struct_file_all.json
W=/home/ri/Dev/CASMI/work/ms2smiles
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
guard() { a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 15 ] || { stamp "STOP: only ${a} GB free"; exit 1; }; }
mkdir -p $O $T

# ---------- 1+2 real draws in the background (cores 8-15) ----------
real_part() {
  for s in 71 72 73 74; do
    if [ ! -s $T/real_$s.jsonl ]; then
      taskset -c 8-15 $PY -W ignore ms2smiles/build_data.py --struct_file $SF --atom_counts --tag m4p$s --seed $s --train_only --test_adducts --ce_list --workers 8 > $T/build_$s.log 2>&1
      mv $W/train_fold0_m4p$s.jsonl $T/raw_$s.jsonl
      $PY ms2smiles/add_instr.py --src $T/raw_$s.jsonl --out $T/real_$s.tmp > $T/instr_$s.log 2>&1 && mv $T/real_$s.tmp $T/real_$s.jsonl; rm -f $T/raw_$s.jsonl
    fi
  done
  echo ok > $T/real_draws.ok
}
if [ ! -f $T/real_draws.ok ]; then real_part > $T/real_part.log 2>&1 & PR=$!; else PR=; fi

# ---------- 3 A/B-derived sims ----------
if [ ! -f $O/ab.ok ]; then
  stamp "3 A/B-derived sim rows (npex > ext2m > ext3m, keep ab_derived_v1)"; guard; P=(); i=0
  for st in npex:sim3_v5final/npex ext2m:sim_ext2m/final ext3m:sim_ext3m/final; do n=${st%%:*}; src=${st#*:}
    for k in 0 1 2 3; do i=$((i + 1)); taskset -c $((16 + i % 8)) $PY -W ignore ms2smiles/sim3_rows.py $B/$src --out $T/ab_${n}_$k.jsonl --keep_ik14 $DER --part $k/4 --seed $((7100 + i)) > $T/ab_${n}_$k.log 2>&1 & P+=($!); done; done
  for p in "${P[@]}"; do wait $p; done
  taskset -c 16-23 $PY ms2smiles/r5l_post.py select $T/ab_sel.jsonl $T/ab_npex_*.jsonl $T/ab_ext2m_*.jsonl $T/ab_ext3m_*.jsonl --heavy 0.18 --cap 700000 --seed 7111
  rm -f $T/ab_npex_*.jsonl $T/ab_ext2m_*.jsonl $T/ab_ext3m_*.jsonl
  touch $O/ab.ok; stamp "A/B-derived rows $(wc -l < $T/ab_sel.jsonl)"
fi

# ---------- 4 LOTUS ----------
if [ ! -f $O/lotus.ok ]; then
  stamp "4 LOTUS self x2 + neighbours"; guard
  declare -A F=([npex]=sim3_v5final/npex [ext2m]=sim_ext2m/final [ext3m]=sim_ext3m/final [alt_ext2m]=sim_alt/ext2m/final [c40]=sim_c40/final
    [coconut]=sim3_v5final/coconut [alt_coconut]=sim_alt/coconut/final [nbr]=sim_coconut_nbr/final [nbr07]=sim_coconut_nbr07/final [nbr50]=sim_coconut_nbr50/final
    [alt_nbr]=sim_alt/nbr/final [alt_nbr07]=sim_alt/nbr07/final [pcnp0]=sim_pcnp/final_s0 [pcnp1]=sim_pcnp/final_s1 [pcnp2]=sim_pcnp/final_s2 [pcnp3]=sim_pcnp/final_s3
    [gap]=sim_coconut_gap/final [lotus07]=sim_lotus07/final [lotus07x]=sim_lotus07/extra/final [lotus07r]=sim_lotus07r/final)
  rm -f $T/self_*.jsonl $T/nbr_*.jsonl; P=(); j=0
  for s in "${!F[@]}"; do
    if [ -s $R5/keep_self_$s.json ]; then for d in 1 2; do taskset -c $((16 + j % 8)) $PY -W ignore ms2smiles/sim3_rows.py $B/${F[$s]} --out $T/self_${s}_$d.jsonl --exclude_ik14 $ABX --keep_ik14 $R5/keep_self_$s.json --seed $((7280 + 10 * d + j)) > $T/self_${s}_$d.log 2>&1 & P+=($!); j=$((j + 1)); done; fi
    if [ -s $R5/keep_nbr_$s.json ]; then taskset -c $((16 + j % 8)) $PY -W ignore ms2smiles/sim3_rows.py $B/${F[$s]} --out $T/nbr_${s}.jsonl --exclude_ik14 $ABX --keep_ik14 $R5/keep_nbr_$s.json --seed $((7390 + j)) > $T/nbr_${s}.log 2>&1 & P+=($!); j=$((j + 1)); fi
    if [ ${#P[@]} -ge 8 ]; then for p in "${P[@]}"; do wait $p; done; P=(); fi
  done; for p in "${P[@]}"; do wait $p; done
  stamp "raw: self $(cat $T/self_*_1.jsonl | wc -l) / $(cat $T/self_*_2.jsonl | wc -l), nbr $(cat $T/nbr_*.jsonl | wc -l)"
  taskset -c 16-23 $PY ms2smiles/r5l_post.py select $T/self1_sel.jsonl $T/self_*_1.jsonl --heavy 1 --seed 7211
  taskset -c 16-23 $PY ms2smiles/r5l_post.py select $T/self2_sel.jsonl $T/self_*_2.jsonl --heavy 1 --seed 7212
  NCAP=$((500000 - $(wc -l < $T/self1_sel.jsonl) - $(wc -l < $T/self2_sel.jsonl)))
  taskset -c 16-23 $PY ms2smiles/r5l_post.py select $T/lnbr_sel.jsonl $T/nbr_*.jsonl --heavy 1 --cap $NCAP --prio $R5/lotus_nbr_prio.json --seed 7213
  rm -f $T/self_*.jsonl $T/nbr_*.jsonl
  cat $T/self1_sel.jsonl $T/self2_sel.jsonl $T/lnbr_sel.jsonl > $T/lot_sel.jsonl
  touch $O/lotus.ok; stamp "LOTUS rows $(wc -l < $T/lot_sel.jsonl) (self $(wc -l < $T/self1_sel.jsonl) + $(wc -l < $T/self2_sel.jsonl), nbr cap $NCAP -> $(wc -l < $T/lnbr_sel.jsonl))"
fi

# ---------- 5 COCONUT replay ----------
if [ ! -f $O/coco.ok ]; then
  stamp "5 COCONUT replay"; guard; P=()
  for k in 0 1 2 3; do taskset -c $((16 + 2 * k)),$((17 + 2 * k)) $PY -W ignore ms2smiles/sim3_rows.py $B/sim3_v5final/coconut --out $T/coco_$k.jsonl --part $k/4 --seed $((7500 + k)) > $T/coco_$k.log 2>&1 & P+=($!); done
  for p in "${P[@]}"; do wait $p; done
  taskset -c 16-23 $PY ms2smiles/r5l_post.py select $T/coco_sel.jsonl $T/coco_[0-3].jsonl --heavy 0.18 --cap 150000 --seed 7511; rm -f $T/coco_[0-3].jsonl
  touch $O/coco.ok; stamp "COCONUT rows $(wc -l < $T/coco_sel.jsonl)"
fi

# ---------- sims post: GLACIER label + hpeak ----------
if [ ! -f $O/sim.ok ]; then
  stamp "sims: GLACIER instrument line + hpeak"; guard
  cat $T/ab_sel.jsonl $T/lot_sel.jsonl $T/coco_sel.jsonl > $T/sim_raw.jsonl
  $PY ms2smiles/add_instr.py --src $T/sim_raw.jsonl --out $T/sim_i.jsonl --fixed GLACIER | tail -1; rm -f $T/sim_raw.jsonl
  $PY ms2smiles/r5l_post.py hpeak $T/sim_x.jsonl $T/sim_i.jsonl; rm -f $T/sim_i.jsonl
  touch $O/sim.ok; stamp "sim rows $(wc -l < $T/sim_x.jsonl)"
fi

# ---------- 1+2 real post ----------
if [ ! -f $O/real.ok ]; then
  stamp "waiting for real draws"; [ -n "$PR" ] && wait $PR; [ -f $T/real_draws.ok ] || { stamp "STOP: real draws failed (see $T/real_part.log)"; exit 1; }
  stamp "1+2 real: rule 13, B filter (structures not in mix4 v4g..v4j)"; guard
  T=$T W=$W taskset -c 8-23 $PY - <<'PYX'
import json, os, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
T, W = os.environ['T'], os.environ['W']
def ik(l):
    RDLogger.DisableLog('rdApp.*'); s = json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]
    try: m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
def keys(L):
    with Pool(16) as p: return p.map(ik, L, chunksize=2000)
seen = set()
for t in 'ghij': seen |= set(k for k in keys(open(f'{W}/train_fold0_v4{t}.jsonl').readlines()) if k)
print('mix4 real structures (v4g..v4j)', len(seen), flush=True)
rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def r13(l):
    r = json.loads(l); lines = []; dk = 0
    for line in r['messages'][1]['content'].split('\n'):
        m = rx.match(line)
        if m:
            s = json.loads(m.group(2)); pk = [q for q in s['pk'] if q[0] <= s['p'] + 2.0]; dk += len(s['pk']) - len(pk)
            if not pk: continue
            s['pk'] = pk; line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
        lines.append(line)
    if not any(x.endswith('</spec>') for x in lines): return None, dk
    r['messages'][1]['content'] = '\n'.join(lines); return json.dumps(r, ensure_ascii=False) + '\n', dk
n = {'full': 0, 'B': 0}; drop = dk = 0; newk = set()
with open(f'{T}/real_x.jsonl', 'w') as fo:
    for s in (71, 72, 73, 74):
        L = open(f'{T}/real_{s}.jsonl').readlines(); K = keys(L)
        for l, k in zip(L, K):
            if s in (73, 74) and (k is None or k in seen): continue
            if k is not None and k not in seen: newk.add(k)
            x, d = r13(l); dk += d
            if x is None: drop += 1; continue
            fo.write(x); n['full' if s in (71, 72) else 'B'] += 1
print('real rows', n, '| unseen-by-mix4 structures', len(newk), '| dropped empty', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PYX
  touch $O/real.ok; stamp "real rows $(wc -l < $T/real_x.jsonl)"
fi

# ---------- mix + shuffle ----------
if [ ! -f $O/mix.ok ]; then
  stamp "formula-first -> 50:50 SMILES -> shuffle"; guard
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/ff.jsonl $T/sim_x.jsonl $T/real_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/ff.jsonl --n $N --seed 7611 --out $T/mix.jsonl 2>&1 | tail -1; rm -f $T/ff.jsonl
  shuf --random-source=<(yes 7612) $T/mix.jsonl > $O/train.jsonl; rm -f $T/mix.jsonl
  NT=$(wc -l < $O/train.jsonl); touch $O/mix.ok
  stamp "rows $NT (sim $(wc -l < $T/sim_x.jsonl) = A/B-derived $(wc -l < $T/ab_sel.jsonl) + LOTUS $(wc -l < $T/lot_sel.jsonl) + COCONUT $(wc -l < $T/coco_sel.jsonl); real $(wc -l < $T/real_x.jsonl)) | steps at bs 24 $((NT / 24))"
fi

# ---------- checks ----------
if [ ! -f $O/checks.ok ]; then
  stamp "checks"
  QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 env CUDA_VISIBLE_DEVICES= $AP ms2smiles/small_vocab.py verify --workers 6 --data $O/train.jsonl 2>&1 | tail -2
  O=$O W=$W $PY - <<'PYX'
import json, os, re, collections
rx = re.compile(r'<spec>(.*?)</spec>')
def stat(f, nmax=200000):
    c = collections.Counter(); mp = collections.Counter(); lo = 0
    for i, l in enumerate(open(f)):
        if i >= nmax: break
        u = json.loads(l)['messages'][1]['content']; ins = re.search(r'Instrument: ([^.\n]+)', u); c[ins.group(1) if ins else 'none'] += 1
        for s in rx.findall(u):
            pk = json.loads(s)['pk']; mp[min(len(pk), 99) // 8 * 8] += 0; mp['max'] = max(mp['max'], len(pk)); lo += sum(q[1] < 0.01 for q in pk)
        c['merged'] += 'eV (merged)' in u; c['atom_counts'] += bool(re.search(r'\(C \d+', u))
    return dict(c), mp['max'], lo
print('new  (first 200k):', stat(os.environ['O'] + '/train.jsonl'))
print('mix4 v4g (ref)   :', stat(os.environ['W'] + '/train_fold0_v4g.jsonl'))
PYX
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py $O/train.jsonl 2>&1 | tail -2 || true   # production: A/B > 0 expected
  touch $O/checks.ok; stamp "READY: $O/train.jsonl"
fi
stamp "all done (data only; training needs approval)"
