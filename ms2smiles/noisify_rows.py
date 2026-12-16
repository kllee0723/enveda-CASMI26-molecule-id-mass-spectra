"""(11-25 user "先训重抽+加噪 + timsTOF，同样1万步") Apply the simulated-spectrum noise of build_noise_ab.py to an existing row file (same rule:
rows with "Instrument: GLACIER." get every <spec> block through sim_noise.noisify(mode full) with seed = row index, as noisy.jsonl), optionally
rewriting their instrument line GLACIER -> timsTOF (as noisy_ti.jsonl). Real rows untouched. Row order kept.
  python ms2smiles/noisify_rows.py IN.jsonl OUT.jsonl [--timstof]"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_noise import noisify
src, dst = sys.argv[1:3]; NS = int(os.environ.get('NOISE_SEED', '0')); TI = '--timstof' in sys.argv; BLK = re.compile(r'<spec>(\{.*?\})</spec>'); st = dict(rows=0, sim=0, blocks=0, empty_after=0)
with open(src) as f, open(dst, 'w') as fo:
    for k, l in enumerate(f):
        st['rows'] += 1
        if 'Instrument: GLACIER.' not in l: fo.write(l); continue
        d = json.loads(l); nr = np.random.default_rng([k, NS] if NS else k)   # (12-04) NOISE_SEED: another noise draw (round 5); unset = old seed = row index
        def rep(m):
            s = json.loads(m.group(1)); pk = noisify(s['pk'], s['p'], nr, 'full'); st['blocks'] += 1
            if len(pk) < 1: st['empty_after'] += 1; pk = s['pk']
            return '<spec>' + json.dumps({'p': s['p'], 'pk': pk}, separators=(',', ':')) + '</spec>'
        u = BLK.sub(rep, d['messages'][1]['content'])
        if TI: u = u.replace('Instrument: GLACIER.', 'Instrument: timsTOF.', 1)
        d['messages'][1]['content'] = u; fo.write(json.dumps(d, ensure_ascii=False) + '\n'); st['sim'] += 1
print(st, flush=True)
