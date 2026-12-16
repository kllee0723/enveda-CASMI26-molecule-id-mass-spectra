"""Synthetic merged spectra for the GLACIER merged-CE test, round 2 (user 11-11 23:00 "加合成数据"). Data contract: rows come from the e6 pool
(pool5, already filtered: ppm, eval molecules out, rule 6); npex: only C rows (e6/train_npex.jsonl; A/B never). Merge rule verified on enveda-180
(cos 1.000): merged = sum of the single spectra on the absolute scale (normalised intensity x base_peak_intensity).
Per molecule + adduct with real single 20 / 40 / 60 eV rows (enveda) -> [20,40], [20,60], [40,60]; npex C singles -> every combination of
its available energies with 2+ members that contains 80 or 35 or is not present in the data. Peaks: raw is sqrt(I), top 50 -> linear, x bp, sum,
peaks within 0.005 Da merged, top 50 by intensity, sqrt, max-normalised; frags = union of the singles' frags. Sanity: synthesised [20,40,60] vs the
real merged row of the same molecule + adduct (cosine, sqrt, 0.01 Da).
  python ms2smiles/mce_synth.py [n_enveda_rows]"""
import json, sys, os, random, itertools, collections, numpy as np, pyarrow.parquet as pq
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; O = os.environ.get('SYNTH_OUT', M + '/mce3')
bp = pq.read_table('data/train.parquet', columns=['base_peak_intensity', 'ingest_lib', 'collision_energy_ev']).to_pandas()
BP = bp.base_peak_intensity.values; LIB = bp.ingest_lib.values; CES = bp.collision_energy_ev.values
G = collections.defaultdict(dict); MERGED = {}; seen = set(); C = collections.Counter()
def add(r, src):
    q = int(r['name'][1:])
    if q in seen: return
    seen.add(q); ces = [round(float(x)) for x in CES[q]] if CES[q] is not None else []
    if LIB[q] not in ('enveda-180', 'enveda-np-examples') or not (BP[q] == BP[q] and BP[q] > 0): return
    key = (r['smiles'], r['adduct'], src)
    if len(ces) == 1: G[key].setdefault(ces[0], (r, float(BP[q])))
    elif ces == [20, 40, 60]: MERGED[key] = r
for l in open(M + '/e6/train.jsonl'): add(json.loads(l), 'enveda')
for l in open(M + '/e6/train_npex.jsonl'): add(json.loads(l), 'npexC')
print('groups', collections.Counter(k[2] for k in G), '| real [20,40,60] rows', len(MERGED), flush=True)
def synth(parts):
    pk = []
    for r, b in parts:
        for m, v in r['raw']: pk.append((m, v * v * b))
    pk.sort(); out = []
    for m, i in pk:
        if out and m - out[-1][0] <= 0.005:
            if i > out[-1][2]: out[-1][0] = m; out[-1][2] = i
            out[-1][1] += i
        else: out.append([m, i, i])
    out = sorted(out, key=lambda x: -x[1])[:50]; mx = out[0][1]
    return [[round(m, 4), round(float(np.sqrt(i / mx)), 4)] for m, i, _ in out]
def cosr(a, b):
    a = sorted(a); b = sorted(b); bm = np.array([x[0] for x in b]); used = set(); dot = 0.0
    for m, v in sorted(a, key=lambda x: -x[1]):
        j = int(np.searchsorted(bm, m)); best = None
        for k in (j - 1, j):
            if 0 <= k < len(b) and k not in used and abs(b[k][0] - m) <= 0.01 and (best is None or b[k][1] > b[best][1]): best = k
        if best is not None: used.add(best); dot += v * b[best][1]
    return dot / (np.sqrt(sum(v * v for _, v in a)) * np.sqrt(sum(v * v for _, v in b)) + 1e-12)
san = []
for key, r in list(MERGED.items())[:3000]:
    g = G.get(key, {})
    if all(e in g for e in (20, 40, 60)): san.append(cosr(synth([g[e] for e in (20, 40, 60)]), r['raw']))
print(f'sanity: synthesised [20,40,60] vs real merged rows: n={len(san)} median {np.median(san):.3f} p10 {np.quantile(san, .1):.3f} mean {np.mean(san):.3f}', flush=True)
def row(key, es, g):
    parts = [g[e] for e in es]; r0 = parts[0][0]; fr = list(dict.fromkeys(f for r, _ in parts for f in r['frags']))
    return dict(name='S' + '_'.join(p[0]['name'][1:] for p in parts), smiles=key[0], adduct=key[1], ce=float(np.mean(es)), prec=r0['prec'], frags=fr, raw=synth(parts),
                ces=[float(e) for e in es], w=None, wsrc='synth', instr=r0.get('instr', 'Unknown'))
rng = random.Random(7); rows = []
env = [k for k in G if k[2] == 'enveda' and all(e in G[k] for e in (20, 40, 60))]; rng.shuffle(env)
per = N // 3
for es in ((20, 40), (20, 60), (40, 60)):
    for k in env[:per]: rows.append(row(k, es, G[k])); C[f'enveda {list(es)}'] += 1
    rng.shuffle(env)
for k in [k for k in G if k[2] == 'npexC']:
    av = sorted(G[k])
    for n in range(2, len(av) + 1):
        for es in itertools.combinations(av, n):
            rows.append(row(k, es, G[k])); C[f'npexC {list(es)}'] += 1
for r in rows:
    s = sum(x for x in [1.0] * len(r['ces'])); r['w'] = [1.0 / len(r['ces'])] * len(r['ces'])   # placeholder; B / C replace it with glacier_mce.wfix
rng.shuffle(rows)
with open(O + '/synth.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
print('synthetic rows', len(rows), dict(C))
