"""(11-21 user "模拟出一个大概0.452的mrr，然后扫谱库覆盖的方法和参数") lib_rule_eval.py with the base WEAKENED to the LB level: per molecule the truth
is re-placed in the v18 replay list (rank 1 / 2-5 / 6-25 / absent with probabilities P, other candidates keep their order), P tuned so the base
MRR is ~0.452; 20 random draws, averaged. Rules swept on top: hard lock (LOCK, soft step at 0.87), margin lock (d), continuous score (b, gate G),
library-only. LIB (npex spectra vs the other libraries) cached in the scratchpad.
  arc26 python, PYTHONPATH=ms2smiles: python ms2smiles/lib_rule_sweep.py"""
import os, sys, pickle, numpy as np
CACHE = '/tmp/claude-1000/-home-ri-Dev-CASMI/3a8a81a8-1a14-435f-81b3-3cbc815643c1/scratchpad/lib_rule_LIB.pkl'
src = open('/home/ri/Dev/CASMI/ms2smiles/lib_rule_eval.py').read()
head, rest = src.split('# ---------------------------------------------------------------- library similarities')
exec(head)
if os.path.exists(CACHE): LIB = pickle.load(open(CACHE, 'rb'))
else:
    exec(rest.split("rr = lambda o, m:")[0]); pickle.dump(LIB, open(CACHE, 'wb'))
rr = lambda o, m: 1 / (o.index(truth[m]) + 1) if truth[m] in o[:25] else 0.0
ms = [m for m in M if m in LIB]
P = (0.37, 0.15, 0.12)   # rank 1 / ranks 2-5 / ranks 6-25; rest absent


def weaken(seed):
    rng = np.random.default_rng(seed); out = {}
    for m in ms:
        o = [k for k in BASE[m] if k != truth[m]]; u = rng.random()
        if u < P[0]: r = 1
        elif u < P[0] + P[1]: r = int(rng.integers(2, 6))
        elif u < sum(P): r = int(rng.integers(6, 26))
        else: r = None
        if r is not None: o.insert(r - 1, truth[m])
        out[m] = o[:25]
    return out


def soft(o, lb):
    return o[:1] + sorted(o[1:], key=lambda k: -(1 / (3 + o.index(k)) + 0.05 * (k in lb)))


def apply(B, m, rule, par):
    o = list(B[m]); lb = LIB.get(m, {}); lmax = max(lb.values(), default=0.0)
    if rule == 'none': return o
    if rule == 'libonly': return sorted(lb, key=lambda k: -lb[k])[:25] if lmax >= 0.87 else o
    bk = max(lb, key=lb.get) if lb else None; second = max((v for k, v in lb.items() if k != bk), default=0.0)
    if rule == 'lock':   # par = LOCK threshold (current = 0.90)
        if lmax >= min(0.87, par): o = soft(o, lb)
        if lmax >= par: o = [bk] + [k for k in o if k != bk]
        return o[:25]
    if rule == 'margin':   # par = d
        if lmax >= 0.87: o = soft(o, lb)
        if lmax >= 0.90 and lmax - second >= par: o = [bk] + [k for k in o if k != bk]
        return o[:25]
    if rule == 'cont':   # par = (b, gate)
        b, g = par
        if lmax < g: return o
        cand = list(dict.fromkeys(o + [k for k, v in lb.items() if v >= 0.6]))
        sc = {k: (1 / (3 + o.index(k)) if k in o else 0.0) + b * lb.get(k, 0.0) for k in cand}
        return sorted(cand, key=lambda k: -sc[k])[:25]


DRAWS = [weaken(s) for s in range(20)]
b0 = np.mean([np.mean([rr(B[m], m) for m in ms]) for B in DRAWS])
trig = [m for m in ms if max(LIB[m].values(), default=0) >= 0.87]
print(f'molecules {len(ms)} | weakened base MRR {b0:.4f} (20 draws) | lib_max >= 0.87 on {len(trig)}')
CFG = [('none', 'none', None)] + [(f'lock {t}', 'lock', t) for t in (0.85, 0.87, 0.90, 0.93)] + [(f'margin {d}', 'margin', d) for d in (0.0, 0.01, 0.02, 0.05, 0.10)] \
    + [(f'cont b {b} gate {g}', 'cont', (b, g)) for g in (0.80, 0.87) for b in (0.25, 0.5, 1.0, 2.0, 4.0)] + [('library only', 'libonly', None)]
for name, rule, par in CFG:
    v = []; bet = wor = 0
    for B in DRAWS:
        x = np.array([rr(apply(B, m, rule, par), m) for m in ms]); y = np.array([rr(B[m], m) for m in ms]); v.append(x.mean()); bet += (x > y).sum(); wor += (x < y).sum()
    print(f'{name:22s} | MRR {np.mean(v):.4f} ({np.mean(v) - b0:+.4f}) | per draw better {bet / 20:.1f} worse {wor / 20:.1f}', flush=True)

# (non-class-1 control) the truth's own library spectra removed -> any library action can only hurt; LB-weighted net = 0.16 x class-1 gain + 0.84 x this
LIB1 = LIB; LIB = {m: {k: v for k, v in d.items() if k != truth[m]} for m, d in LIB1.items()}
trig0 = [m for m in ms if max(LIB[m].values(), default=0) >= 0.87]
print(f'--- truth removed from the library (class 2/3 stand-in): lib_max >= 0.87 still on {len(trig0)} molecules, >= 0.80 on {sum(max(LIB[m].values(), default=0) >= 0.80 for m in ms)}')
RES = {}
for name, rule, par in CFG:
    v1 = []; v0 = []
    for B in DRAWS:
        LIB = LIB1; v1.append(np.mean([rr(apply(B, m, rule, par), m) for m in ms]))
        LIB = {m: {k: v for k, v in d.items() if k != truth[m]} for m, d in LIB1.items()}; v0.append(np.mean([rr(apply(B, m, rule, par), m) for m in ms]))
    g1, g0 = np.mean(v1) - b0, np.mean(v0) - b0
    print(f'{name:22s} | class-1 gain {g1:+.4f} | non-class-1 change {g0:+.4f} | LB-weighted (0.16 / 0.84) {0.16 * g1 + 0.84 * g0:+.4f}', flush=True)

# (calibration) class-1 molecules get a STRONGER base than the rest: find the class-1 base strength at which the current rule (lock 0.90)
# gives the LB-observed +0.003, then rank the rules there. Non-class-1 control keeps the 0.42 base.
def weaken_p(seed, p):
    global P
    old = P; P = p; out = weaken(seed); P = old; return out
D0 = DRAWS
for p1 in ((0.60, 0.12, 0.08), (0.75, 0.10, 0.05), (0.85, 0.07, 0.03), (0.92, 0.04, 0.02)):
    D1 = [weaken_p(s, p1) for s in range(20)]
    LIB = LIB1; b1 = np.mean([np.mean([rr(B[m], m) for m in ms]) for B in D1])
    out = []
    for name, rule, par in CFG:
        LIB = LIB1; g1 = np.mean([np.mean([rr(apply(B, m, rule, par), m) for m in ms]) for B in D1]) - b1
        LIB = {m: {k: v for k, v in d.items() if k != truth[m]} for m, d in LIB1.items()}; g0 = np.mean([np.mean([rr(apply(B, m, rule, par), m) for m in ms]) for B in D0]) - b0
        out.append((name, 0.16 * g1 + 0.84 * g0, g1, g0))
    cur = [o for o in out if o[0] == 'lock 0.9'][0]
    print(f'class-1 base MRR {b1:.3f}: current rule LB-weighted {cur[1]:+.4f} | best: ' + ' ; '.join(f'{n} {w:+.4f}' for n, w, _, _ in sorted(out, key=lambda o: -o[1])[:5]), flush=True)

# (user 11-21 "超过阈值给少量加分应该更有效吧？") thresholded small bonus: every candidate (base top 25 + library structures) scored 1/(3 + rank)
# (0 if not in the base list) + delta x [library similarity >= T]; no lock. Rank 1 can change only when the bonus outweighs the rank gap.
def bonus(B, m, T, delta):
    o = list(B[m]); lb = LIB.get(m, {})
    hit = [k for k, v in lb.items() if v >= T]
    if not hit: return o
    cand = list(dict.fromkeys(o + hit))
    sc = {k: (1 / (3 + o.index(k)) if k in o else 0.0) + delta * (lb.get(k, 0.0) >= T) for k in cand}
    return sorted(cand, key=lambda k: -sc[k])[:25]
print('--- thresholded bonus, LB-weighted (0.16 class 1 / 0.84 rest) at three class-1 base strengths')
for p1 in ((0.60, 0.12, 0.08), (0.68, 0.11, 0.07), (0.75, 0.10, 0.05)):
    D1 = [weaken_p(s, p1) for s in range(20)]; LIB = LIB1; b1 = np.mean([np.mean([rr(B[m], m) for m in ms]) for B in D1])
    def lbw(fn):
        global LIB
        LIB = LIB1; g1 = np.mean([np.mean([rr(fn(B, m), m) for m in ms]) for B in D1]) - b1
        LIB = {m: {k: v for k, v in d.items() if k != truth[m]} for m, d in LIB1.items()}; g0 = np.mean([np.mean([rr(fn(B, m), m) for m in ms]) for B in D0]) - b0
        LIB = LIB1; return 0.16 * g1 + 0.84 * g0, g1, g0
    rows = [('lock 0.90 (current)', lbw(lambda B, m: apply(B, m, 'lock', 0.90))), ('lock 0.87', lbw(lambda B, m: apply(B, m, 'lock', 0.87)))]
    for T in (0.85, 0.87, 0.90):
        for dl in (0.03, 0.05, 0.1, 0.2, 0.5):
            rows.append((f'bonus T {T} d {dl}', lbw(lambda B, m, T=T, dl=dl: bonus(B, m, T, dl))))
    print(f'class-1 base {b1:.3f}: ' + ' | '.join(f'{n} {r[0]:+.4f}' for n, r in sorted(rows, key=lambda x: -x[1][0])[:6]))
    print('      current', f"{rows[0][1][0]:+.4f}", '| non-class-1 harm of the top 3:', ' '.join(f'{n} {r[2]:+.4f}' for n, r in sorted(rows, key=lambda x: -x[1][0])[:3]), flush=True)
