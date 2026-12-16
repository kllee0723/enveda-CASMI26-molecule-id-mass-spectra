"""(11-25 user "同样的1万步数据，只保留smiles，谱全部重新抽，先准备数据") Re-drawn spectra for the rows of noise_ab/raw.jsonl: every row keeps its
prompt header (neutral mass / polarity, formula line, instrument line) and its answer; only the spectrum lines between "Spectra:" and
"SMILES of the molecule:" are replaced by those of a NEW draw of the same structure with the same pipeline:
  real rows (instrument timsTOF / Orbitrap / ...): key (struct_idx, lib) -> new full real draws v4x / v4y / v4z (build_data.py seeds 31 / 32 / 33; the k-th
                occurrence of a group in raw.jsonl takes draw k mod 3, so repeated groups get different spectra) -> add_instr ->
                mix5_ce80 -> rule 13 + exclude_ab_v1 = redraw/real_v4x_ce80_r13ab.jsonl)
  sim rows ("Instrument: GLACIER."): key = InChIKey-14 of the answer SMILES -> sim3_rows.py seed 161 on the structure's own store (keep_<store>.json
                of e2e_oldsim_v1), only the needed structures (redraw/keep_<store>.json) -> redraw/<store>_rows.jsonl
  prep:   python redraw_splice.py prep    -> redraw/keep_<store>.json, redraw/needed.json
  splice: python redraw_splice.py splice  -> noise_ab/redraw.jsonl (same order as raw.jsonl) + redraw/splice_stats.json"""
import json, os, re, sys, collections
from multiprocessing import Pool
O = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1'; N = f'{O}/noise_ab'; RD = f'{O}/redraw'; os.makedirs(RD, exist_ok=True)
STORES = ['npex', 'ext2m', 'coconut', 'nbr', 'nbr07', 'nbr50', 'ext3m', 'pcnp']
SPEC = re.compile(r'^.*: <spec>.*</spec>$')


def ik(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None


def answer_smiles(d): return d['messages'][-1]['content'].strip().split('\n')[-1]


def spec_lines(u):
    L = u.split('\n'); i = L.index('Spectra:'); j = next(k for k in range(i + 1, len(L)) if L[k].endswith('SMILES of the molecule:'))   # also 'Canonical SMILES of the molecule:' (canon_mix)
    return L[:i + 1], L[i + 1:j], L[j:]


if sys.argv[1] == 'prep':
    rows = [json.loads(l) for l in open(f'{N}/raw.jsonl')]
    sim = [k for k, d in enumerate(rows) if 'Instrument: GLACIER.' in d['messages'][1]['content']]
    with Pool(14) as p: K = p.map(ik, [answer_smiles(rows[k]) for k in sim], chunksize=2000)
    store = {}
    for s in STORES:
        for k in json.load(open(f'{O}/keep_{s}.json')): store.setdefault(k, s)
    need = collections.defaultdict(set); miss = 0
    for k in K:
        if k in store: need[store[k]].add(k)
        else: miss += 1
    for s in STORES: json.dump(sorted(need[s]), open(f'{RD}/keep_{s}.json', 'w'))
    S = set(sim); real = sorted({(rows[k]['struct_idx'], rows[k]['lib']) for k in range(len(rows)) if k not in S})   # (set built once: rebuilding it per row was O(n^2))
    json.dump(dict(sim_rows=len(sim), sim_keys={s: len(need[s]) for s in STORES}, sim_without_store=miss, real_groups=len(real)), open(f'{RD}/needed.json', 'w'), indent=1)
    print(json.load(open(f'{RD}/needed.json')), flush=True)

elif sys.argv[1] == 'splice':
    DRAWS = [t for t in ('v4x', 'v4y', 'v4z') if os.path.exists(f'{RD}/real_{t}_ce80_r13ab.jsonl')]   # (11-25) k-th occurrence of a (struct, lib) group -> draw k mod len
    NEW_RS = []
    for t in DRAWS:
        D_ = {}
        for l in open(f'{RD}/real_{t}_ce80_r13ab.jsonl'):
            d = json.loads(l); D_[(d['struct_idx'], d['lib'])] = spec_lines(d['messages'][1]['content'])[1]
        NEW_RS.append(D_)
    print('real draws', DRAWS, flush=True); OCC = collections.Counter()
    NEW_S = {}; src = []
    for s in STORES:
        p = f'{RD}/{s}_rows.jsonl'
        if not os.path.exists(p): continue
        for l in open(p):
            d = json.loads(l); src.append((answer_smiles(d), spec_lines(d['messages'][1]['content'])[1]))
    with Pool(14) as p: KS = p.map(ik, [a for a, _ in src], chunksize=2000)
    for k, (_, sp) in zip(KS, src):
        if k: NEW_S[k] = sp
    rows = open(f'{N}/raw.jsonl').readlines(); sim = ['Instrument: GLACIER.' in l for l in rows]
    with Pool(14) as p: KR = p.map(ik, [answer_smiles(json.loads(l)) if s else '' for l, s in zip(rows, sim)], chunksize=2000)
    st = collections.Counter()
    with open(f'{N}/redraw.jsonl', 'w') as fo:
        for l, s, k in zip(rows, sim, KR):
            d = json.loads(l); u = d['messages'][1]['content']; head, old, tail = spec_lines(u)
            if s: new = NEW_S.get(k)
            else: g_ = (d['struct_idx'], d['lib']); new = NEW_RS[OCC[g_] % len(NEW_RS)].get(g_); OCC[g_] += 1
            t = 'sim' if s else 'real'
            if not new: st[t + ' kept (no new draw)'] += 1; fo.write(l); continue
            st[t + (' same spectra' if sorted(new) == sorted(old) else ' re-drawn')] += 1
            d['messages'][1]['content'] = '\n'.join(head + new + tail); fo.write(json.dumps(d, ensure_ascii=False) + '\n')
    json.dump(dict(st), open(f'{RD}/splice_stats.json', 'w'), indent=1); print(dict(st), flush=True)
