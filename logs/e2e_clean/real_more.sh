#!/bin/bash
# (11-23 user "现有数据先训1epoch，同时追加抽取真实谱，下一个epoch时增加") two more FULL real-spectrum draws (as mix4's v4g / v4h: seeds 10 / 11, tags v4k / v4l,
# fold 0 train_only, 10 test adducts, CE lists) -> timsTOF instrument line (add_instr) -> 80 eV CE-fill blocks (mix5_ce80.py) -> rule 13 (peaks above
# precursor + 2 Da dropped) + exclude_ab_v1 (A/B + neighbours) out -> formula-first + 50:50 canonical / random -> rule 15 check ->
# epoch-2 data = e2e_oldsim_v1/train.jsonl + these rows, shuffled (train_ep2.jsonl). CPU only (cores 14-23).
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; R=work/ms2smiles; PY=".venv/bin/python"
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
stamp "1 draws v4k (seed 10) / v4l (seed 11)"
taskset -c 14-18 $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v4k --seed 10 --train_only --test_adducts --ce_list --workers 5 > $O/real_v4k.build.log 2>&1 &
p1=$!; taskset -c 19-23 $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v4l --seed 11 --train_only --test_adducts --ce_list --workers 5 > $O/real_v4l.build.log 2>&1 &
p2=$!; wait $p1; wait $p2; tail -1 $O/real_v4k.build.log; tail -1 $O/real_v4l.build.log
stamp "2 instrument lines + 80 eV blocks"
for t in v4k v4l; do taskset -c 14-23 $PY ms2smiles/add_instr.py --src $R/train_fold0_$t.jsonl --out $O/real_$t.jsonl | tail -1; done
for t in v4k v4l; do taskset -c 14-23 $PY ms2smiles/mix5_ce80.py $O/real_$t.jsonl $O/real_${t}_ce80.jsonl & done; wait
stamp "3 rule 13 + exclude_ab_v1"
taskset -c 14-23 $PY - <<'PY'
import json, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
O = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1'
EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
for t in ('v4k', 'v4l'):
    L = open(f'{O}/real_{t}_ce80.jsonl').readlines()
    with Pool(10) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
    n = dk = drop = 0
    with open(f'{O}/real_{t}_ce80_r13ab.jsonl', 'w') as fo:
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
    print(t, 'rows', n, '| dropped (exclude_ab_v1 / no key / empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
stamp "4 formula-first + canonical / random"
taskset -c 14-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff_more.jsonl $O/real_v4k_ce80_r13ab.jsonl $O/real_v4l_ce80_r13ab.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff_more.jsonl); taskset -c 14-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff_more.jsonl --n $N --seed 99 --out $O/more.jsonl 2>&1 | tail -1
stamp "5 rule 15"; taskset -c 14-23 $PY ms2smiles/check_exclusion.py $O/more.jsonl
stamp "6 epoch-2 data"; cat $O/train.jsonl $O/more.jsonl | shuf --random-source=<(yes 23) > $O/train_ep2.jsonl
stamp "rows: epoch 1 $(wc -l < $O/train.jsonl) | added $(wc -l < $O/more.jsonl) | epoch 2 $(wc -l < $O/train_ep2.jsonl)"
stamp "all done"
