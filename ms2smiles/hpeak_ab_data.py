"""(12-02 user "开始": Yamada's note "模擬スペクトルのピーク偏り [M-H]- precursor + 1.0078 Da") Short continue-train A/B on the simulation artifact:
simulated rows carry a peak at precursor + 1.00783 Da (sims [M-H]- 17-21 %, real 2.4 %; the 13C isotope at + 1.00336 kept) and since 11-25 they are
labelled timsTOF like the real ones. From round 4's train.jsonl, the first N rows -> two files with the SAME rows / order:
  ctrl.jsonl  unchanged
  fix.jsonl   simulated rows only: peaks within 0.002 Da of precursor + 1.00783 removed, intensities re-normalised to max 1 (real rows untouched)
Simulated = the line is not in round 4's real_new.jsonl (train.jsonl = cat + shuf of the sources, lines byte-identical).
  python ms2smiles/hpeak_ab_data.py OUT_DIR [N=240000]"""
import hashlib, json, os, re, sys
R4 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_dreams08b_r4'
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 240000; os.makedirs(out, exist_ok=True)
h = lambda l: hashlib.md5(l.rstrip('\n').encode()).digest()
REAL = set()
with open(f'{R4}/tmp/real_new.jsonl') as f:
    for l in f: REAL.add(h(l))
print('real rows hashed', len(REAL), flush=True)
rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
n = sim = spec = drop = 0
with open(f'{R4}/train.jsonl') as f, open(f'{out}/ctrl.jsonl', 'w') as fc, open(f'{out}/fix.jsonl', 'w') as ff:
    for l in f:
        if n >= N: break
        n += 1; fc.write(l)
        if h(l) in REAL: ff.write(l); continue
        sim += 1; r = json.loads(l); lines = []
        for line in r['messages'][1]['content'].split('\n'):
            m = rx.match(line)
            if m:
                s = json.loads(m.group(2)); p = s['p']; spec += 1
                pk = [q for q in s['pk'] if abs(q[0] - (p + 1.00783)) > 0.002]
                if len(pk) < len(s['pk']):
                    drop += 1; mx = max((q[1] for q in pk), default=1.0) or 1.0
                    s['pk'] = [[q[0], round(q[1] / mx, 3)] for q in pk] if mx < 1.0 else pk
                    line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
            lines.append(line)
        r['messages'][1]['content'] = '\n'.join(lines); ff.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'rows {n} | simulated {sim} ({sim / n * 100:.1f} %) | their spectra {spec} | spectra with the + 1.00783 peak removed {drop} ({drop / max(spec, 1) * 100:.1f} %)', flush=True)
