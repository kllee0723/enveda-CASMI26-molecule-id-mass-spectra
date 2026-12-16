"""e2e-only post-pass: all distinct structures of every molecule (infer_e2e.py --dump_all) are reordered with database membership before the cut to 25.
One scan of the databases for all molecules, since 106M keys cannot be searched per molecule on the fly. Member = PubChem (tier + delta + growth), COCONUT
or the public pool. Order: tier (mass + formula match) first, as rank_samples, then score + bonus * member + pop_w * (pc_lsid + pc_lpmid).
Local replay and numbers: ms2smiles/e2e_db_128.py (v13g, 128 + 128 samples, tims: 0.2651 -> 0.5070 at bonus 2, popularity 0.25).
(11-17 user "相同方法改进优化查库流程。最大化查库mrr") per-source bonuses: rerank(..., src_bonus=(b_pc, b_co, b_pool)) = score + b_pc inPubChem +
b_co inCOCONUT + b_pool inPool + pop_w popularity. dbopt_eval.py (mix3, fused dual-prior formulas, class 3 simulated, weighted 27/26/11/36):
mix3 (1, 2, 0.5) pop 0.5 = 0.515 vs one bonus 2 / pop 0.25 = 0.504 (+0.012, 95% CI [+0.005, +0.019]), no database 0.476. Over v7 / mix3 / mix4 the
best common setting was (0.5, 2, 0.5) pop 0.25. SUPERSEDED (11-17 dbcal_eval.py / dbtune_far.py): that environment did not match LB (v4ab seen by the
0.8B models, eval v3 near molecules too easy). In the LB-calibrated env (eval v3 far60, 0.54 in DB + 0.46 class 3) one bonus 2 / pop 0.25 = 0.446
(mix3 / mix4 mean), per-source best 0.448, (0.5, 2, 0.5) / 0.25 = 0.419, no database 0.344.
"""
import glob, json
import numpy as np
import pandas as pd


def first(name):
    p = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True), key=len)
    return p[0] if p else None


SRC_BONUS, SRC_POP = (2.0, 1.0, 0.25), 0.5   # (11-17, LB-calibrated env dbtune_far.py) per-source optimum, = one bonus 2 / pop 0.25 within 0.002:
# KEEP the shipped one bonus 2 / 0.25. The earlier dbopt choice (0.5, 2, 0.5) / 0.25 is -0.027 in the calibrated env (its v4ab groups were seen in training).


def lookup(keys, members=None):
    """{ik14: popularity} for the keys in a database (0.0 outside PubChem), and the source counts. members (dict): filled with
    {'pc': set, 'co': set, 'pool': set} per source."""
    if members is not None:
        members.update(pc=set(), co=set(), pool=set())
    K = np.array(sorted(k for k in keys if k and len(k) == 14), dtype='S14'); found, src = {}, {}
    if not len(K):
        return found, src
    for pre in ('pc_', 'delta_pc_', 'growth_pc_'):
        path = first(pre + 'ik14.npy')
        if path is None:
            continue
        ik = np.load(path, mmap_mode='r'); ls = np.load(path.replace('ik14', 'lsid'), mmap_mode='r'); lp = np.load(path.replace('ik14', 'lpmid'), mmap_mode='r'); n = 0
        for s in range(0, len(ik), 10_000_000):
            c = np.asarray(ik[s:s + 10_000_000]); j = np.minimum(np.searchsorted(K, c), len(K) - 1)
            for h in np.where(K[j] == c)[0]:
                k = c[h].decode(); found[k] = max(found.get(k, 0.0), float(ls[s + h]) + float(lp[s + h])); n += 1
                if members is not None: members['pc'].add(k)
        src[pre] = n
    path = first('pool_meta.parquet')
    if path:
        pk = set(pd.read_parquet(path, columns=['key']).key.astype(str))
        hit = [k.decode() for k in K if k.decode() in pk]; src['pool'] = len(hit)
        if members is not None: members['pool'].update(hit)
        for k in hit:
            found.setdefault(k, 0.0)
    path = first('coco_meta.pkl')
    if path:
        ck = coconut_keys(path); hit = [k.decode() for k in K if k.decode() in ck]; src['coconut'] = len(hit)
        if members is not None: members['co'].update(hit)
        for k in hit:
            found.setdefault(k, 0.0)
    return found, src


def coconut_keys(path):
    d = pd.read_pickle(path)
    for name in ('keys', 'key', 'ik14', 'inchikey14', 'ik'):
        if name in d:
            return {x.decode() if isinstance(x, bytes) else str(x) for x in d[name]}
    raise KeyError('no key column in coco_meta.pkl')


def rerank(rows, bonus, pop_w, top=25, src_bonus=None):
    """rows: {molecule: [[ik, smiles, tier, score], ...]} -> {molecule: 'smiles;...'}, stats. src_bonus (b_pc, b_co, b_pool): per-source
    bonuses instead of one bonus for any database (bonus is then ignored)."""
    M = {}
    db, src = lookup({r[0] for v in rows.values() for r in v}, M)
    if src_bonus is not None:
        bpc, bco, bpo = src_bonus
        add = lambda k: bpc * (k in M['pc']) + bco * (k in M['co']) + bpo * (k in M['pool'])
    else:
        add = lambda k: bonus * (k in db)
    out, moved, mem = {}, 0, []
    for m, v in rows.items():
        order = sorted(v, key=lambda r: (r[2], -(r[3] + add(r[0]) + pop_w * db.get(r[0], 0.0))))[:top]
        base = sorted(v, key=lambda r: (r[2], -r[3]))[:top]
        moved += bool(order and base and order[0][0] != base[0][0]); mem.append(sum(r[0] in db for r in v))
        out[m] = ';'.join(r[1] for r in order)
    n = sum(len(v) for v in rows.values())
    return out, dict(molecules=len(rows), distinct=n, distinct_per_molecule=round(n / max(len(rows), 1), 1), keys_in_db=len(db), members_per_molecule=round(float(np.mean(mem)) if mem else 0, 2), new_top1=moved, sources=src)


def load_dumps(paths):
    rows = {}
    for p in paths:
        for l in open(p):
            d = json.loads(l); rows[d['m']] = d['rows']
    return rows
