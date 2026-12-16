"""(11-18 user "在改进 1 和 node D 的本地评估里试按置信度分段设置权重") node D (own_b_c3fuse.py: B + W_E2E z(e) + class-3 insertion tau 0.20, K 1, rank 1)
with W_E2E per confidence band of the e2e (v7 stand-in) list: top-1 sample share <= 0.05 / <= 0.2 / > 0.2. Grid W in {0, 0.25, 0.5, 1} per band.
Selection on even molecule positions of v4ab, check on odd ones (and all). Proxy as own_b_c3fuse (fitted mix + 0.36 * 0.5 class 3), which
over-predicted node D on LB ~3x (0.460 vs 0.414): read relative differences only.
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/own_b_conf_eval.py"""
import io, contextlib, itertools, sys
import numpy as np
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
with contextlib.redirect_stdout(io.StringIO()): import own_b_c3fuse as F
GRID = (0.0, 0.25, 0.5, 1.0); BANDS = (0.05, 0.2); TAU, K, POS = 0.20, 1, 1
PRE = F.PRE; band = np.array([0 if (e[0][1] if e else 0) <= BANDS[0] else 1 if e[0][1] <= BANDS[1] else 2 for *_, e in PRE])
G = np.array([p[2] for p in PRE]); n = len(PRE)
def score(W):
    ri = np.array([F.rank(ks, b + W[band[i]] * ev, t, e, TAU, K, POS, False) for i, (_, t, g, ks, b, ev, e) in enumerate(PRE)])
    r3 = np.array([F.rank(ks, b + W[band[i]] * ev, t, e, TAU, K, POS, True) for i, (_, t, g, ks, b, ev, e) in enumerate(PRE)])
    return ri, r3
def proxy(ri, r3, sel):
    return sum(F.MIX[g] * ri[sel & (G == g)].mean() for g in F.MIX) + F.W3 * r3[sel].mean()
even = np.arange(n) % 2 == 0; odd = ~even; allm = np.ones(n, bool)
S = {W: score(W) for W in itertools.product(GRID, repeat=3)}
print(f'bands (v7 top-1 share <= {BANDS[0]} / <= {BANDS[1]} / >): {np.bincount(band, minlength=3).tolist()} of {n}')
u = S[(0.5, 0.5, 0.5)]
best = max(S, key=lambda W: proxy(*S[W], even))
rng = np.random.default_rng(0)
def ci(W, sel):
    idx = np.flatnonzero(sel); d = []
    for _ in range(1000):
        s = np.zeros(n, bool); s[rng.choice(idx, len(idx))] = True
        d.append(proxy(*S[W], s) - proxy(*u, s))
    return np.percentile(d, [2.5, 97.5])
print(f'uniform W 0.5 (submitted node D): even {proxy(*u, even):.4f} odd {proxy(*u, odd):.4f} all {proxy(*u, allm):.4f}')
for W in sorted(S, key=lambda W: -proxy(*S[W], even))[:8]:
    print(f'  W {W}: even {proxy(*S[W], even) - proxy(*u, even):+.4f} | odd {proxy(*S[W], odd) - proxy(*u, odd):+.4f} | all {proxy(*S[W], allm) - proxy(*u, allm):+.4f}')
c = ci(best, odd); print(f'best on even {best}: odd-half gain vs uniform {proxy(*S[best], odd) - proxy(*u, odd):+.4f} [{c[0]:+.4f},{c[1]:+.4f}]')
