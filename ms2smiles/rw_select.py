"""(11-30 user "结合mix4的lb，重新设计扩池方案" -> "统计" -> "开始") Re-weighted DreaMS round-3 sim rows: NO new structures (NP >= 1 PubChem is 99.9 %
already simulated), only re-sampling of the existing A/B-invisible final-format sim rows (DreaMS v1 train.jsonl + round-2 c35 new rows) so that the
mass and NP-likeness distribution of the selected rows matches the npex C group (+ 'other'; A/B never used, not even as a target distribution).
Cells = NP-likeness (< 0.5 / 0.5-1 / >= 1, RDKit Contrib NP_Score as pubchem_np_filter.py) x mass (< 500 / >= 500 Da); target share of a cell = product of
the C-group marginals; each row is drawn without replacement with probability ~ target / pool share (Efraimidis-Spirakis keys, seed fixed); a cell that has
too few rows is taken whole. Real rows are built elsewhere (rw_chain.sh) and are not touched here.
  .venv python: python ms2smiles/rw_select.py OUT.jsonl N_SIM SRC1 [SRC2 ...]  -> OUT.jsonl (sim rows, final format) + OUT.summary.json"""
import json, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*'); sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score')); import npscorer
OUT, N_SIM, SRC = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
RX = re.compile(r'Neutral monoisotopic mass: ([0-9.]+) Da'); _M = {}
NPB, MB = [-99, 0.5, 1.0, 99], [0, 500.0, 1e9]


def init():
    _M['m'] = npscorer.readNPModel()
    _M['ex'] = set(json.load(open(os.environ['RW_EXCLUDE']))) if os.environ.get('RW_EXCLUDE') else None   # (12-02 round 4) structures kept out of the pool (all COCONUT, added whole elsewhere)


def feat(line):
    if '"lib": "sim_npex_cache"' not in line: return None
    r = json.loads(line); smi = r['messages'][-1]['content'].strip().split('\n')[-1]; m = Chem.MolFromSmiles(smi)
    if m is None: return (np.nan, np.nan)
    if _M.get('ex') is not None:
        try:
            if Chem.MolToInchiKey(m)[:14] in _M['ex']: return (np.nan, np.nan)
        except Exception: pass
    x = RX.search(r['messages'][1]['content']); mass = float(x.group(1)) if x else Descriptors.ExactMolWt(m)
    try: return (float(npscorer.scoreMol(m, _M['m'])), mass)
    except Exception: return (np.nan, mass)


def lines(f):
    with open(f) as h:
        for l in h: yield l


if __name__ == '__main__':
    N = pd.read_parquet('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/npex_range/npex.parquet'); N = N[N.group.isin(['C', 'other'])]
    init(); mols = [Chem.MolFromSmiles(s) for s in N.smiles]
    tnp = np.histogram([npscorer.scoreMol(m, _M['m']) for m in mols], NPB)[0] / len(mols); tm = np.histogram([Descriptors.ExactMolWt(m) for m in mols], MB)[0] / len(mols)
    if os.environ.get('RW_HEAVY'): tm = np.array([1 - float(os.environ['RW_HEAVY']), float(os.environ['RW_HEAVY'])])   # (12-09 user "压回放数据") >= 500 Da share of the replay set explicitly (default: C-group marginal)
    target = np.outer(tnp, tm); print('target (C + other, n', len(mols), ') NP bins', tnp.round(3), 'mass bins', tm.round(3), flush=True)
    F, IDX = [], []
    with Pool(16, initializer=init) as p:
        for fi, f in enumerate(SRC):
            k = 0
            for i, x in enumerate(p.imap(feat, lines(f), chunksize=4000)):
                if x is not None: F.append(x); IDX.append((fi, i)); k += 1
            print(f, 'sim rows', k, flush=True)
    F = np.array(F, dtype=np.float64); IDX = np.array(IDX, dtype=np.int64); ok = np.isfinite(F).all(1)
    ci = np.where(ok, np.digitize(F[:, 0], NPB[1:-1]) * 2 + np.digitize(F[:, 1], MB[1:-1]), -1)
    pool = np.array([(ci == c).sum() for c in range(6)]); want = target.ravel() * N_SIM
    rate = np.minimum(want / np.maximum(pool, 1), 1.0); print('pool cells', pool.tolist(), '| want', want.round().astype(int).tolist(), '| rate', rate.round(3).tolist(), flush=True)
    rng = np.random.default_rng(int(os.environ.get('RW_SEED', '661'))); sel = np.zeros(len(F), bool)   # (12-02) RW_SEED: another draw (round 4)
    for c in range(6):
        ii = np.flatnonzero(ci == c); k = min(len(ii), int(round(want[c])))
        if k: sel[rng.choice(ii, k, replace=False)] = True
    S = {fi: set(IDX[sel & (IDX[:, 0] == fi), 1].tolist()) for fi in range(len(SRC))}; n = 0
    with open(OUT, 'w') as fo:
        for fi, f in enumerate(SRC):
            for i, l in enumerate(lines(f)):
                if i in S[fi]: fo.write(l); n += 1
    def share(mask):
        v = F[mask & ok]; return dict(n=int(len(v)), np_ge1=round(float((v[:, 0] >= 1).mean()), 3), np_lt05=round(float((v[:, 0] < 0.5).mean()), 3),
                                    np_median=round(float(np.median(v[:, 0])), 2), mass_ge500=round(float((v[:, 1] >= 500).mean()), 3), mass_median=round(float(np.median(v[:, 1])), 1))
    st = dict(target_np=tnp.round(3).tolist(), target_mass=tm.round(3).tolist(), pool=share(np.ones(len(F), bool)), selected=share(sel), written=n,
              no_mol=int((~ok).sum()), pool_cells=pool.tolist(), want=want.round().astype(int).tolist())
    json.dump(st, open(OUT + '.summary.json', 'w'), indent=1); print(json.dumps(st), flush=True)
