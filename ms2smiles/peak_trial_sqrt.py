"""Rows with every spectrum intensity replaced by its square root (3 decimals): the encoder's byte (round(255 * value)) then separates weak peaks, 0.1% -> 8 instead of 0.
No model code changes; the encoder's sqrt and log features act on sqrt(I). Row order and everything else stay.
  .venv/bin/python ms2smiles/peak_trial_sqrt.py <in.jsonl> <out.jsonl>
"""
import json, math, re, sys
from multiprocessing import Pool
SPEC = re.compile(r'<spec>(.*?)</spec>', re.S)


def sub(m):
    d = json.loads(m.group(1)); d['pk'] = [[x, round(math.sqrt(y), 3)] for x, y in d['pk']]
    return '<spec>' + json.dumps(d, separators=(',', ':')) + '</spec>'


def conv(l):
    r = json.loads(l); r['messages'][1]['content'] = SPEC.sub(sub, r['messages'][1]['content'])
    return json.dumps(r) + '\n'


if __name__ == '__main__':
    with Pool(12) as p, open(sys.argv[2], 'w') as f:
        for x in p.imap(conv, open(sys.argv[1]), chunksize=2000):
            f.write(x)
