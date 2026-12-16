#!/bin/bash
# (12-09 user "先训干净版：从干净 r4 起 的方案造数据") DreaMS 0.8B round 5 LOTUS (r5l), CLEAN version (A/B-invisible, GLACIER.md 11-27 box), then training
# (clean training approved in the same message; the production version is a later, separate step). Template: r4_chain.sh / r4_train.sh.
#   1 real: 1 NEW full draw (seed 4.7M; rounds 1-4 used others) + 2 LOTUS-only draws (seeds 4.8M / 4.9M; real_struct_file restricted to LOTUS structures),
#     exactly the r4 step 1 pipeline (CE lists, 10 test adducts, 64 peaks / floor 0.001, instrument line, 80 eV CE-fill, rule 13 + A/B out, formula-first,
#     50:50 canonical, sqrt)
#   2 LOTUS self: sim3_rows --keep_ik14 LOTUS over the stores NOT seeded by npex (COCONUT, COCONUT gap, COCONUT nbr x3, PubChem-NP x4, sim_lotus07),
#     2 draws (seeds), one row per structure per draw
#   3 LOTUS neighbours: sim3_rows --keep_ik14 (COCONUT-nbr structures whose seed is LOTUS + sim_lotus07 neighbours, minus LOTUS itself), 1 draw,
#     cap = 1,950,000 - other rows (user: total < 2M; highest T first; sim_lotus07b.sh simulated only the top 600k new by T); NO mass cut on LOTUS rows (12-09 user "不要压lotus，压回放数据")
#   2+3 then: add_instr GLACIER, noisify --timstof, formula-first, canonical mix, sqrt, + H peak removed (r5l_post.py hpeak = hpeak_ab_data.py code)
#   4 replay: rw_select.py RW_SEED 772 over the round-3 pool (as r4 step 3), 450,000 rows, LOTUS + LOTUS-neighbour structures excluded (RW_EXCLUDE);
#     >= 500 Da share (RW_HEAVY) back-computed so the whole set is 18 % >= 500 Da, floor 0, max 0.18 (runs after the LOTUS rows)
#   5 shuffle -> train.jsonl; small_vocab2 verify; check_exclusion --ab_invisible (A/B 0, A/B-derived 0) -> checks.ok
#   6 training: from clean r4 checkpoint-145356, LR 1e-5, warmup 3 %, 1 epoch, BS 24, val A400 every 10k steps, P-cores 0-7 (as r4_train.sh)
# Steps 2/3 wait for sim_lotus07 "all done". CPU steps on cores 8-23 (pools <= 6). No file is deleted. Stops below 15 GB free.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
O=$B/e2e_dreams08b_r5l; T=$O/tmp; O1=$B/e2e_dreams08b_v1; O2=$B/e2e_dreams08b_c30; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python
RS=$B/e2e_abinv_v1/real_struct_file.json; ABX=/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json; SL=$B/sim_lotus07
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
guard() { a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 15 ] || { stamp "STOP: only ${a} GB free"; exit 1; }; }
mkdir -p $O $T

# key lists: LOTUS (seeds of sim_lotus07) and the LOTUS-real struct file
if [ ! -f $T/lists.ok ]; then
  stamp "0 key lists"; $PY - <<P
import json, pandas as pd
T='$T'; lot=set(json.load(open('$SL/lotus_seeds.json'))); rs=json.load(open('$RS')); st=pd.read_parquet('work/structs.parquet')
ik=st.inchikey14.values; sub={k:[i for i in v if ik[i] in lot] for k,v in rs.items()}
json.dump(sub, open(T+'/real_struct_lotus.json','w')); json.dump(sorted(lot), open(T+'/lotus_ik14.json','w'))
print('LOTUS keys', len(lot), '| real struct file LOTUS subset', {k: len(v) for k, v in sub.items()})
P
  touch $T/lists.ok; fi

if [ ! -f $O/real.ok ]; then
  for d in 1 2 3; do D=$O/real$d; mkdir -p $D; SF=$RS; [ $d -gt 1 ] && SF=$T/real_struct_lotus.json
    stamp "1 real draw $d seed $((4600000 + 100000 * d)) struct file $(basename $SF)"; guard
    PT_POOL=6 PT_NO_DROP=1 PT_STRUCT_FILE=$SF PT_SEED=$((4600000 + 100000 * d)) PT_CE_LIST=1 PT_TEST_ADDUCTS=1 taskset -c 8-23 $PY -W ignore ms2smiles/peak_trial_data.py $D 64 0.001 > $D/build.log 2>&1
    $PY ms2smiles/add_instr.py --src $D/train_p64.jsonl --out $D/train_i.jsonl > $D/instr.log 2>&1
    taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $D/train_i.jsonl $D/train_ce80.jsonl > $D/ce80.log 2>&1
    stamp "real draw $d rows $(wc -l < $D/train_ce80.jsonl)"; done
  O=$O taskset -c 8-23 $PY - <<'PY'
import json, os, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
O = os.environ['O']; EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/ab_only.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
n = drop = dk = 0
with open(f'{O}/tmp/real_x.jsonl', 'w') as fo:
    for d in (1, 2, 3):
        L = open(f'{O}/real{d}/train_ce80.jsonl').readlines()
        with Pool(6) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
        for l, k in zip(L, K):
            if k is None or k in EX: drop += 1; continue
            r = json.loads(l); lines = []
            for line in r['messages'][1]['content'].split('\n'):
                m = rx.match(line)
                if m:
                    s = json.loads(m.group(2)); pk = [q for q in s['pk'] if q[0] <= s['p'] + 2.0]; dk += len(s['pk']) - len(pk)
                    if not pk: continue
                    s['pk'] = pk; line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
                lines.append(line)
            if not any(x.endswith('</spec>') for x in lines): drop += 1; continue
            r['messages'][1]['content'] = '\n'.join(lines); fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('real rows', n, '| dropped (A/B / no key / empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
  guard
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/real_ff.jsonl $T/real_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/real_ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/real_ff.jsonl --n $N --seed 781 --out $T/real_mix.jsonl 2>&1 | tail -1
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $T/real_mix.jsonl $T/real_new.jsonl
  touch $O/real.ok; stamp "real rows final $(wc -l < $T/real_new.jsonl)"
fi

if [ ! -f $O/lotus.ok ]; then
  # (12-09 rev 3) neighbour set = FULL LOTUS-seed search (sim_lotus07/full, earlier batches NOT excluded) U old COCONUT-nbr rows with a LOTUS seed U the new
  # sim_lotus07 neighbours; rows from EVERY store (incl. npex-seeded ones) restricted per store to its A/B-invisible list (ab_invisible_v1/<store>.jsonl,
  # npex-seeded stores also the C-seed c40 pool, as dreams08b_keep.py); COCONUT gap + sim_lotus07 (both A/B-independent / checked): A/B molecules out only
  stamp "2+3 LOTUS self + neighbours, no mass cut (waits for sim_lotus07 continuation 2 'all done' + the full neighbour search)"; guard
  # (12-09 user "换个种子重搜") also waits for the second pick (logs/sim_lotus07r.sh: full search rerun + NBR_RNG 1 pick + simulation)
  until grep -q "r all done" logs/sim_lotus07r.out 2>/dev/null; do
    grep -q "STOP" logs/sim_lotus07r.out 2>/dev/null && { stamp "STOP: sim_lotus07r stopped"; exit 1; }; sleep 120; done
  grep -q "exit 0" $SL/full/done && sed -n '/extra (sim_lotus07d.sh)/,$p' logs/sim_lotus07.out | grep -q "extra all done" || { stamp "STOP: full search / extra missing"; exit 1; }
  declare -A F=([npex]=sim3_v5final/npex [ext2m]=sim_ext2m/final [ext3m]=sim_ext3m/final [alt_ext2m]=sim_alt/ext2m/final [c40]=sim_c40/final
    [coconut]=sim3_v5final/coconut [alt_coconut]=sim_alt/coconut/final [nbr]=sim_coconut_nbr/final [nbr07]=sim_coconut_nbr07/final [nbr50]=sim_coconut_nbr50/final
    [alt_nbr]=sim_alt/nbr/final [alt_nbr07]=sim_alt/nbr07/final [pcnp0]=sim_pcnp/final_s0 [pcnp1]=sim_pcnp/final_s1 [pcnp2]=sim_pcnp/final_s2 [pcnp3]=sim_pcnp/final_s3
    [gap]=sim_coconut_gap/final [lotus07]=sim_lotus07/final [lotus07x]=sim_lotus07/extra/final [lotus07r]=sim_lotus07r/final)
  $PY - <<P
import json, os, pandas as pd
B='$B'; SL='$SL'; T='$T'; I=B+'/ab_invisible_v1'; lot=set(json.load(open(T+'/lotus_ik14.json'))); nb={}
def add(k, t):
    if k not in lot: nb[k] = max(nb.get(k, 0.0), float(t))
for st in ('sim_coconut_nbr','sim_coconut_nbr07','sim_coconut_nbr50'):
    for l in open(f'{B}/{st}/structures.jsonl'):
        r=json.loads(l)
        if r['seed_ik14'] in lot: add(r['ik14'], r['t'])
for f in (SL+'/structures_new_b.jsonl', SL+'/full/structures.jsonl', B+'/sim_lotus07r/structures_new_b.jsonl'):   # (12-09) _b = incl. the 747 A/B-independent ones (sim_lotus07/extra)
    for l in open(f):
        r=json.loads(l)
        if r.get('tier')!='self': add(r['ik14'], r['t'])
# (12-09 user "换个种子重搜") never-trained structures first under the row cap: newly simulated neighbours (sim_lotus07 + sim_lotus07r) get priority t + 1
NEW={json.loads(l)['ik14'] for f in (SL+'/structures_new_b.jsonl', B+'/sim_lotus07r/structures_new_b.jsonl') for l in open(f)}
nb={k: v + (1.0 if k in NEW else 0.0) for k, v in nb.items()}
print('neighbours never trained (new simulations):', sum(k in NEW for k in nb))
json.dump(nb, open(T+'/lotus_nbr_prio.json','w')); json.dump(sorted(lot|set(nb)), open(T+'/rw_exclude.json','w'))
c40=set(pd.read_parquet(B+'/sim_c40/pool.parquet', columns=['ik14']).ik14); rd=lambda s: set(pd.read_json(f'{I}/{s}.jsonl', lines=True).ik14)
allow={s: rd(s) | c40 for s in ('npex','ext2m','ext3m','alt_ext2m')}; allow['c40']=c40
for s in ('coconut','alt_coconut','nbr','nbr07','nbr50','alt_nbr','alt_nbr07'): allow[s]=rd(s)
allow['pcnp']=rd('pcnp'); NB=set(nb); st={}
for s in ('npex','ext2m','ext3m','alt_ext2m','c40','coconut','alt_coconut','nbr','nbr07','nbr50','alt_nbr','alt_nbr07','pcnp0','pcnp1','pcnp2','pcnp3','gap','lotus07','lotus07x','lotus07r'):
    a = allow.get(s[:4] if s.startswith('pcnp') else s)
    ks, kn = (lot, NB) if a is None else (lot & a, NB & a)
    json.dump(sorted(ks), open(f'{T}/keep_self_{s}.json','w')); json.dump(sorted(kn), open(f'{T}/keep_nbr_{s}.json','w')); st[s]=(len(ks), len(kn))
print('LOTUS neighbour structures', len(nb), '(prio >= 1 = new:', sum(v >= 1.0 for v in nb.values()), ') | replay exclusion keys', len(lot|set(nb)))
print('per store keep lists (self, nbr):', st)
P
  rm -f $T/self_*.jsonl $T/nbr_*.jsonl; P=(); j=0
  for s in "${!F[@]}"; do
    for d in 1 2; do taskset -c $((8 + j % 16)) $PY -W ignore ms2smiles/sim3_rows.py $B/${F[$s]} --out $T/self_${s}_$d.jsonl --exclude_ik14 $ABX --keep_ik14 $T/keep_self_$s.json --maxp 64 --floor 0.0316 --seed $((780 + 10 * d + j)) > $T/self_${s}_$d.log 2>&1 & P+=($!); j=$((j + 1)); done
    taskset -c $((8 + j % 16)) $PY -W ignore ms2smiles/sim3_rows.py $B/${F[$s]} --out $T/nbr_${s}.jsonl --exclude_ik14 $ABX --keep_ik14 $T/keep_nbr_$s.json --maxp 64 --floor 0.0316 --seed $((790 + j)) > $T/nbr_${s}.log 2>&1 & P+=($!); j=$((j + 1))
    if [ ${#P[@]} -ge 12 ]; then for p in "${P[@]}"; do wait $p; done; P=(); fi
  done; for p in "${P[@]}"; do wait $p; done
  # (12-09 user "不要压lotus，压回放数据") --heavy 1 = no mass cut on LOTUS rows
  taskset -c 8-23 $PY ms2smiles/r5l_post.py select $T/self1_sel.jsonl $T/self_*_1.jsonl --heavy 1 --seed 1
  taskset -c 8-23 $PY ms2smiles/r5l_post.py select $T/self2_sel.jsonl $T/self_*_2.jsonl --heavy 1 --seed 2
  # (12-09 user "训练集总量控制在200万行以下") neighbour cap = 1,950,000 - real - self1 - self2 - replay 450,000
  NCAP=$((1950000 - $(wc -l < $T/real_new.jsonl) - $(wc -l < $T/self1_sel.jsonl) - $(wc -l < $T/self2_sel.jsonl) - 450000)); stamp "neighbour row cap $NCAP"
  taskset -c 8-23 $PY ms2smiles/r5l_post.py select $T/lnbr_sel.jsonl $T/nbr_*.jsonl --heavy 1 --cap $NCAP --prio $T/lotus_nbr_prio.json --seed 3
  guard; cat $T/self1_sel.jsonl $T/self2_sel.jsonl $T/lnbr_sel.jsonl > $T/lot_raw.jsonl
  $PY ms2smiles/add_instr.py --src $T/lot_raw.jsonl --out $T/lot_i.jsonl --fixed GLACIER | tail -1
  taskset -c 14-23 $PY ms2smiles/noisify_rows.py $T/lot_i.jsonl $T/lot_x.jsonl --timstof
  taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $T/lot_ff.jsonl $T/lot_x.jsonl 2>&1 | tail -1
  N=$(wc -l < $T/lot_ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $T/lot_ff.jsonl --n $N --seed 782 --out $T/lot_mix.jsonl 2>&1 | tail -1
  taskset -c 8-23 $PY ms2smiles/peak_trial_sqrt.py $T/lot_mix.jsonl $T/lot_sqrt.jsonl
  $PY ms2smiles/r5l_post.py hpeak $T/lot_new.jsonl $T/lot_sqrt.jsonl
  touch $O/lotus.ok; stamp "LOTUS rows final $(wc -l < $T/lot_new.jsonl) (self1 $(wc -l < $T/self1_sel.jsonl) + self2 $(wc -l < $T/self2_sel.jsonl) + nbr $(wc -l < $T/lnbr_sel.jsonl))"
fi

if [ ! -f $O/sim.ok ]; then
  # (12-09 user "压回放数据") replay >= 500 Da share chosen so that ALL rows (real + LOTUS + replay 450,000) are 18 % >= 500 Da; floor 0
  HV=$(taskset -c 8-23 $PY - <<P
import json, re
from multiprocessing import Pool
RX = re.compile(r'Neutral monoisotopic mass: ([0-9.]+) Da')
def mass(l):
    x = RX.search(l)
    if x: return float(x.group(1))
    from rdkit import Chem, RDLogger; from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]); return ExactMolWt(m) if m else 0.0
n = h = 0
for f in ('$T/real_new.jsonl', '$T/lot_new.jsonl'):
    with Pool(6) as p: M = p.map(mass, open(f), chunksize=2000)
    k = sum(m >= 500 for m in M); n += len(M); h += k; print(f, len(M), 'rows, >= 500 Da', round(k / max(len(M), 1), 3), file=__import__('sys').stderr)
R = 450000; need = (0.18 * (n + R) - h) / R; print(round(min(max(need, 0.0), 0.18), 4))
P
)
  stamp "4 replay: rw_select RW_SEED 772, 450,000 rows, >= 500 Da share $HV, LOTUS + LOTUS neighbours excluded"; guard
  [ -s $T/c30_new.jsonl ] || zstd -dq $O2/tmp/new.jsonl.zst -o $T/c30_new.jsonl   # (round-2 rows were zst-compressed after round 4)
  RW_HEAVY=$HV RW_SEED=772 RW_EXCLUDE=$T/rw_exclude.json taskset -c 8-23 $PY -W ignore ms2smiles/rw_select.py $T/sim_rw.jsonl 450000 $O1/train.jsonl $T/c30_new.jsonl 2>&1 | grep -v "^model in"
  touch $O/sim.ok; stamp "replay rows $(wc -l < $T/sim_rw.jsonl)"
fi

if [ ! -f $O/checks.ok ]; then
  stamp "5 shuffle + checks"; guard
  cat $T/sim_rw.jsonl $T/lot_new.jsonl $T/real_new.jsonl | shuf --random-source=<(yes 783) > $O/train.jsonl
  NT=$(wc -l < $O/train.jsonl); stamp "rows $NT (replay $(wc -l < $T/sim_rw.jsonl) + LOTUS $(wc -l < $T/lot_new.jsonl) + real $(wc -l < $T/real_new.jsonl)) | steps at bs 24 $((NT / 24))"
  QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
  SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 env CUDA_VISIBLE_DEVICES= $AP ms2smiles/small_vocab.py verify --workers 6 --data $O/train.jsonl 2>&1 | tail -2
  taskset -c 8-23 $PY ms2smiles/check_exclusion.py --ab_invisible $O/train.jsonl
  touch $O/checks.ok; stamp "READY: $O/train.jsonl"
fi

# 6 training (clean, approved 12-09)
START=$B/e2e_dreams08b_r4/out/v0-20261202-*/checkpoint-145356; START=$(ls -d $START | head -1); VAL=$B/e2e_dreams08b_v1/val_a400_dreams.jsonl
[ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }
stamp "6 training from $START on $(wc -l < $O/train.jsonl) rows"
export CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "resume $LAST"; else RES=""; fi
env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 WARMUP=0.03 BS=24 MAX_LENGTH=2048 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
