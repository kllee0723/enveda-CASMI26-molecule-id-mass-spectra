"""(11-21 user "重训校准评估体系") Refit the local -> LB calibration on the new evaluation mix (npex A+B 166 as npex, far60 np 28 / tims 77;
weights npex 0.5 / np 0.3 / tims 0.2; LB-model scenarios as fptt_grid.lbm: SCALE x (0.54 in-DB + W3 class 3)).
Configurations reproduced locally (e2e mix4 dumps, fptt_grid candidate pools):
  nodb   : e2e samples only, key = 10 share                                   (LB 0.241, mix4-nodb)
  db     : + 2 [in DB] + 0.25 pop                                             (LB 0.306 / 0.308)
  imp1   : + PubChem 10k candidates + 3 z(log P)                              (LB 0.368)
  v16    : imp1 (+ GLACIER 0.5 on npex A+B) + 1.5 z(FPNet online) gate 0.3   (LB 0.423; reference v3 0.426 = same without the FPNet term)
  v18    : union candidates + 1.0 z(FPNet) gate 0.3                           (LB 0.452)
Per transition and molecule the gain is split by where the truth sits in the NEW configuration: S = sampled by e2e, P = in the candidates only
through PubChem (10k / union), N = not in the candidates; predicted LB delta = sum_g w_g x mean(c_S d_S + c_P d_P) (N contributes 0).
Fit c_S, c_P (least squares, no intercept) on the transitions; print predicted vs actual and the leave-one-out error.
  CASMI venv: python ms2smiles/lb_calib_fit.py"""
import os, sys, json, numpy as np
SP = '/tmp/claude-1000/-home-ri-Dev-CASMI/3a8a81a8-1a14-435f-81b3-3cbc815643c1/scratchpad/fptt'
W = {'npex': 0.5, 'np': 0.3, 'tims': 0.2}
NS = {}
for SET in ('npexab', 'far60'):
    for c in ('10k', 'union'):
        os.environ['CANDS'] = c; sys.argv = ['x', SET]; ns = {'__name__': 'x'}
        src = open('/home/ri/Dev/CASMI/ms2smiles/fptt_grid.py').read(); exec(src[:src.index('rng = np.random.default_rng(0)')], ns); NS[(SET, c)] = ns


def rr_cfg(SET, cfg, FP=None, w=0.0, gate=0.3):
    """per molecule LB-model RR (SCALE x (0.54 indb + W3 c3)) and the truth position class (S / P / N) in this configuration"""
    ns = NS[(SET, 'union' if cfg == 'v18' else '10k')]; A, P, M, SMI, TOPSH, z, fill = ns['A'], ns['P'], ns['M'], ns['SMI'], ns['TOPSH'], ns['z'], ns['fill']
    beta = 0.5 if (SET == 'npexab' and cfg in ('v16', 'v18', 'v3')) else 0.0; out, cls, grp = [], [], []
    for m in M:
        ks, X0 = P[m]; t = A.loc[m].inchikey14; v = []
        if cfg in ('nodb', 'db'): keep0 = X0[:, 5] == 1
        else: keep0 = np.ones(len(ks), bool)
        ks0, X0 = ks[keep0], X0[keep0]; ti0 = ks0 == t
        cls.append('S' if (ti0 & (X0[:, 5] == 1)).any() else ('P' if ti0.any() else 'N'))
        for scen in ('indb', 'c3'):
            X = X0.copy(); ti = ti0.copy(); kk = ks0
            fpv = np.array([(FP or {}).get(m, {}).get(SMI[m].get(k, ''), np.nan) for k in kk], float)
            if scen == 'c3': keep = ~(ti & (X[:, 5] == 0)); X, ti, fpv = X[keep], ti[keep], fpv[keep]; X[ti, 2] = 0; X[ti, 3] = 0
            else: X[ti, 2] = 1
            key = 10 * X[:, 0]
            if cfg != 'nodb': key = key + 2 * X[:, 2] + 0.25 * X[:, 3]
            if cfg not in ('nodb', 'db'): key = key + 3 * z(fill(X[:, 4])) + (beta * z(fill(X[:, 6])) if beta and np.isfinite(X[:, 6]).any() else 0)
            if w and np.isfinite(fpv).any() and TOPSH[m] <= gate: key = key + w * z(fill(fpv))
            o = np.lexsort((-key, X[:, 1]))[:25]; h = [j for j, i in enumerate(o) if ti[i]]; v.append(1 / (h[0] + 1) if h else 0.0)
        out.append(ns['SCALE'] * (0.54 * v[0] + ns['W3'] * v[1])); grp.append('npex' if SET == 'npexab' else A.loc[m].group)
    return np.array(out), np.array(cls), np.array(grp), M


def fp_scores(SET, name):
    FP = json.load(open(f'{SP}/{SET}_{name}.json'))
    if name.endswith('on3lo') or name.endswith('off'):
        ns = NS[(SET, 'union')]
        if 'FS' in ns:
            for m_, v in ns['FS'].items():
                for k_, s_, sc_ in v: FP.setdefault(m_, {}).setdefault(s_, sc_)
    return FP


CFG = {'nodb': {}, 'db': {}, 'imp1': {}, 'v3': {}, 'v16': {'fp': 'all_on3lo', 'w': 1.5}, 'v18': {'fp': 'all_on3lo', 'w': 1.0}}
R = {}
for cfg, o in CFG.items():
    parts = [rr_cfg(SET, cfg, fp_scores(SET, o['fp']) if 'fp' in o else None, o.get('w', 0.0)) for SET in ('npexab', 'far60')]
    R[cfg] = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
wmean = lambda v, g: sum(W[k] * v[g == k].mean() for k in W)
print('local (weighted LB model):', {k: round(wmean(v[0], v[2]), 4) for k, v in R.items()})
print('truth class shares (S sampled / P PubChem only / N missing):', {k: {c: round(float((v[1] == c).mean()), 3) for c in 'SPN'} for k, v in R.items()})
TR = [('nodb', 'db', 0.306 - 0.241), ('db', 'imp1', 0.368 - 0.308), ('v3', 'v16', 0.423 - 0.426), ('v16', 'v18', 0.452 - 0.423)]
rows = []
for a, b, lb in TR:
    d = R[b][0] - R[a][0]; cls, g = R[b][1], R[b][2]
    dS = sum(W[k] * np.where(cls == 'S', d, 0)[g == k].mean() for k in W); dP = sum(W[k] * np.where(cls == 'P', d, 0)[g == k].mean() for k in W)
    rows.append((a, b, dS, dP, lb)); print(f'{a:5s} -> {b:5s} | local total {dS + dP:+.4f} (S {dS:+.4f}, P {dP:+.4f}) | LB {lb:+.3f}')
X = np.array([[r[2], r[3]] for r in rows]); y = np.array([r[4] for r in rows])
c, *_ = np.linalg.lstsq(X, y, rcond=None); pred = X @ c
print(f'fit: c_S {c[0]:.2f}, c_P {c[1]:.2f} | RMSE {np.sqrt(np.mean((pred - y) ** 2)):.4f}')
for r, p_ in zip(rows, pred): print(f'   {r[0]:5s} -> {r[1]:5s}: predicted {p_:+.4f} vs LB {r[4]:+.4f}')
for i in range(len(rows)):
    k = [j for j in range(len(rows)) if j != i]; ci, *_ = np.linalg.lstsq(X[k], y[k], rcond=None)
    print(f'   leave out {rows[i][0]}->{rows[i][1]}: c {np.round(ci, 2).tolist()} predicts {X[i] @ ci:+.4f} vs LB {y[i]:+.4f}')

# per-group local deltas vs LB (which local group moves like the LB?)
print('per-group local deltas:')
G_ = R['v18'][2]
for a, b, lb in TR:
    d = R[b][0] - R[a][0]
    print(f'   {a:5s} -> {b:5s} | LB {lb:+.3f} | ' + ' '.join(f'{k} {d[G_ == k].mean():+.4f}' for k in W))
