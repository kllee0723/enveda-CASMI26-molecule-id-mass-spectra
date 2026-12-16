#!/bin/bash
# (11-25) after redraw.sh: two more real draws v4y / v4z (seeds 32 / 33, same pipeline) so that groups repeated in raw.jsonl (50,342 rows in groups
# seen 2-5 times) get different spectra per occurrence -> splice again with v4x / v4y / v4z -> rule 15. CPU cores 8-23, NO training.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; RD=$O/redraw; R=work/ms2smiles; PY=.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
until grep -qE "all done|FAILED" logs/e2e_clean/redraw.out; do sleep 60; done
grep -q FAILED logs/e2e_clean/redraw.out && { stamp "STOP: redraw.sh failed"; exit 1; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e
stamp "1 real draws v4y (seed 32) / v4z (seed 33)"
taskset -c 8-15 $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v4y --seed 32 --train_only --test_adducts --ce_list --workers 8 > $RD/real_v4y.build.log 2>&1 &
p1=$!; taskset -c 16-23 $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v4z --seed 33 --train_only --test_adducts --ce_list --workers 8 > $RD/real_v4z.build.log 2>&1 &
p2=$!; wait $p1; wait $p2; tail -1 $RD/real_v4y.build.log; tail -1 $RD/real_v4z.build.log
stamp "2 instrument line + 80 eV blocks + rule 13 / exclude_ab_v1"
for t in v4y v4z; do taskset -c 8-23 $PY ms2smiles/add_instr.py --src $R/train_fold0_$t.jsonl --out $RD/real_$t.jsonl | tail -1; done
for t in v4y v4z; do taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $RD/real_$t.jsonl $RD/real_${t}_ce80.jsonl & done; wait
taskset -c 8-23 $PY - <<'PY'
import json, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RD = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1/redraw'
EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
for t in ('v4y', 'v4z'):
    L = open(f'{RD}/real_{t}_ce80.jsonl').readlines()
    with Pool(14) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
    n = dk = drop = 0
    with open(f'{RD}/real_{t}_ce80_r13ab.jsonl', 'w') as fo:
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
    print(t, 'rows', n, '| dropped', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
stamp "3 splice (v4x / v4y / v4z)"; mv $O/noise_ab/redraw.jsonl $O/noise_ab/redraw_1draw.jsonl; mv $RD/splice_stats.json $RD/splice_stats_1draw.json
taskset -c 8-23 $PY -W ignore ms2smiles/redraw_splice.py splice
stamp "4 rule 15"; taskset -c 8-23 $PY ms2smiles/check_exclusion.py $O/noise_ab/redraw.jsonl
stamp "all done"
