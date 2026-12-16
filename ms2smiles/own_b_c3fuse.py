"""(11-18 user "继续准备0.394和mix的融合") Node B (LB 0.394: FPNet sim3 + pool UNION PubChem, z(f.z) + 0.5 in-pool + library bonus) fused with an e2e
model, on local_eval/v4ab (FPNet sim3 holds it out; e2e stand-in = v7, also unseen there; mix4 saw 269/306 of it).
Two e2e uses:  (1) fingerprint term lam * z(e_v7) inside B (own_v4ab_e2efp.py: +0.033);  (2) class-3 insertion: when the e2e top 1 (sample share
>= TAU) is NOT among B's candidates (pool UNION PubChem 10 ppm), insert the first K e2e candidates that are not B candidates at rank P.
Scenarios: in DB = as is (groups class 1 / COCONUT / PubChem-only, fitted LB mix 0.27 / 0.26 / 0.11); class 3 = truth removed from B's candidates
(e2e unchanged). Proxy = sum mix * in-DB + 0.36 * 0.5 * class 3 (class-3 share 0.36, halved: probe 0.053 vs predicted 0.11). Paired bootstrap vs B.
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/own_b_c3fuse.py"""
import json, pickle, itertools
import numpy as np, pandas as pd
O = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/v4ab'
MIX = dict(c1=0.27, coco=0.26, pc=0.11); W3 = 0.36 * 0.5
A = pd.read_csv(O + '/answers.csv'); M = pickle.load(open(O + '/e2efp_cache.pkl', 'rb')); LB = pickle.load(open(O + '/lib_cache.pkl', 'rb'))
present = dict(zip(A.molecule_id, (A.cls == 1) | A.in_coconut)); grp = {m: ('c1' if c == 1 else 'coco' if co else 'pc') for m, c, co in zip(A.molecule_id, A.cls, A.in_coconut)}
D = {}
for l in open(O + '/v7.all.jsonl'):
    r = json.loads(l); rows = sorted(r['rows'], key=lambda x: (x[2], -float(x[3])))   # dump order = first sampled: rank as infer_e2e
    w = np.array([x[3] for x in rows], float); w = w / w.sum() if len(w) and w.sum() > 0 else w
    D[r['m']] = [(x[0], float(s)) for x, s in zip(rows, w)]
zz = lambda v: (v - v.mean()) / (v.std() + 1e-9)
PRE = []
for r in A.itertuples():
    c = M.get(r.molecule_id); lb = LB.get(r.molecule_id, {})
    if not c or r.molecule_id not in D: continue
    c = {k: e for k, e in c.items() if not (k == r.inchikey14 and e[5] == 0 and not present[r.molecule_id])}     # as own_v4ab_e2efp.grid
    c = {k: (e if not (k == r.inchikey14 and not present[r.molecule_id]) else e[:4] + [0, e[5]]) for k, e in c.items()}
    ks = np.array(list(c)); E = np.array(list(c.values()), np.float64)
    ls = np.clip(np.array([lb.get(k, 0.0) for k in ks]), 0, 1); srt = np.sort(ls)[::-1]; lead = srt[0] - (srt[1] if len(srt) > 1 else 0)
    bonus = np.zeros(len(ks)); li = int(np.argmax(ls))
    if lead >= 0.05: bonus[li] = 5 * max(ls[li] - 0.7, 0)
    base = zz(E[:, 0]) + 0.5 * E[:, 4] + bonus; ev = zz(E[:, 2])
    PRE.append((r.molecule_id, r.inchikey14, grp[r.molecule_id], ks, base, ev, D[r.molecule_id]))

def rank(ks, s, t, e2e, tau, K, P, drop_truth):
    keep = ks != t if drop_truth else np.ones(len(ks), bool)
    ks2, s2 = ks[keep], s[keep]; k_ = min(25, len(s2)); o = np.argpartition(-s2, k_ - 1)[:k_]; o = o[np.argsort(-s2[o], kind='stable')]
    lst = list(ks2[o]); cand = set(ks2.tolist())
    if K and e2e and e2e[0][1] >= tau and e2e[0][0] not in cand:
        new = [k for k, _ in e2e if k not in cand][:K]
        lst = (lst[:P - 1] + new + [x for x in lst[P - 1:] if x not in new])[:25]
    return 1 / (lst.index(t) + 1) if t in lst else 0.0

cfgs = [(lam, tau, K, P) for lam in (0.0, 0.5) for tau, K, P in [(0, 0, 1)] + list(itertools.product((0.05, 0.1, 0.2, 0.3), (1, 3), (1, 2, 3, 5)))]
res = {}
for lam, tau, K, P in cfgs:
    ri = np.array([rank(ks, b + lam * ev, t, e2e, tau, K, P, False) for _, t, g, ks, b, ev, e2e in PRE])
    r3 = np.array([rank(ks, b + lam * ev, t, e2e, tau, K, P, True) for _, t, g, ks, b, ev, e2e in PRE])
    res[(lam, tau, K, P)] = (ri, r3)
G = np.array([p[2] for p in PRE]); B0 = res[(0.0, 0, 0, 1)]; rng = np.random.default_rng(0)
idx = {g: np.flatnonzero(G == g) for g in MIX}
def proxy(ri, r3, sel=None):
    return sum(MIX[g] * ri[idx[g] if sel is None else sel[g]].mean() for g in MIX) + W3 * r3.mean()
BS = [{g: rng.choice(idx[g], len(idx[g])) for g in MIX} for _ in range(1000)]
BS3 = [rng.integers(0, len(PRE), len(PRE)) for _ in range(1000)]
out = []
for k, (ri, r3) in res.items():
    d = [sum(MIX[g] * (ri[s[g]].mean() - B0[0][s[g]].mean()) for g in MIX) + W3 * (r3[s3].mean() - B0[1][s3].mean()) for s, s3 in zip(BS, BS3)]
    out.append(dict(lam=k[0], tau=k[1], K=k[2], P=k[3], c1=ri[idx['c1']].mean(), coco=ri[idx['coco']].mean(), pc=ri[idx['pc']].mean(), class3=r3.mean(),
                    proxy=proxy(ri, r3), d=proxy(ri, r3) - proxy(*B0), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
T = pd.DataFrame(out).sort_values('d', ascending=False); T.to_csv(O + '/b_c3fuse.csv', index=False); pd.set_option('display.width', 200)
print(f'n {len(PRE)} (c1 {len(idx["c1"])}, coco {len(idx["coco"])}, pc {len(idx["pc"])}); B baseline proxy {proxy(*B0):.3f}, class 3 {B0[1].mean():.3f}')
print(T.head(15).round(3).to_string(index=False)); print(T[(T.K == 0)].round(3).to_string(index=False))
