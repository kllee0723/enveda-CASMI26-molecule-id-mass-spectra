"""Is the m/z error of the riken library systematic (11-10, user: try to calibrate riken)? Sample [M+H]+ / [M-H]- spectra per instrument type, match every peak (>= 1% of base, m/z < 300) to the subformulae of the molecule
(any H count), keep peaks with exactly one candidate within 100 ppm, and look at the signed error: global, per spectrum (median = offset), residual after removing the per-spectrum offset or a per-spectrum line in m/z.
Control: enveda. CPU only.   python ms2smiles/riken_calib.py <out dir> [n per group]"""
import itertools, sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*'); import re
out = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; W = Path('work'); rng = np.random.default_rng(0)
MS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.99491461956, S=31.972071, P=30.97376163, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213, Na=22.9897692809, K=38.96370668); EL = 0.00054857990946
m = pd.read_parquet(W / 'meta.parquet'); st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles']); p = np.load(W / 'peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']
m = m[m.adduct.isin(['[M+H]+', '[M-H]-'])]; rk = m[m.ingest_lib.str.contains('riken', case=False)]
G = {f'riken {k}': rk[rk.instrument_type == k] for k in rk.instrument_type.value_counts().index[:6]}; G['enveda (control)'] = m[m.ingest_lib.str.contains('enveda', case=False)]


def subs(smi):
    f = CalcMolFormula(Chem.MolFromSmiles(smi)); c = {a: int(b or 1) for a, b in re.findall(r'([A-Z][a-z]?)(\d*)', f.split('+')[0].split('-')[0])}
    if any(a not in MS for a in c): return None
    c['H'] = c.get('H', 0) + 1; heavy = [a for a in c if a != 'H']; n = np.prod([c[a] + 1 for a in heavy])
    if n > 400000: return None
    g = np.zeros(1)
    for a in heavy: g = (g[:, None] + MS[a] * np.arange(c[a] + 1)[None]).ravel()
    g = (g[:, None] + MS['H'] * np.arange(c['H'] + 1)[None]).ravel(); g = np.unique(np.round(g[(g > 20) & (g < 301)], 6)); return g


R = []
for name, g in G.items():
    if len(g) < 200: continue
    rows = rng.choice(g.index.values, min(N, len(g)), replace=False); E = []; dec = []; perr = []
    for q in rows:
        s = subs(st.normalized_smiles.values[m.struct_idx[q]])
        if s is None: continue
        a, b = mz[ip[q]:ip[q + 1]].astype(float), it[ip[q]:ip[q + 1]].astype(float)
        if not len(a): continue
        dec += [len(f'{x:.6f}'.rstrip('0').split('.')[1]) for x in a[:5]]
        k = (b >= 0.01 * b.max()) & (a < 300) & (a > 50); a = a[k]; t = s - EL if m.adduct[q] == '[M+H]+' else s + EL
        j = np.searchsorted(t, a); j = np.clip(j, 1, len(t) - 1); lo, hi = t[j - 1], t[j]; near = np.where(np.abs(a - lo) < np.abs(a - hi), lo, hi); far = np.where(np.abs(a - lo) < np.abs(a - hi), hi, lo)
        e = (a - near) / near * 1e6; u = (np.abs(e) < 100) & (np.abs(a - far) / a * 1e6 > 100)
        if u.sum() >= 4: E.append((a[u], e[u]))
    if not E: continue
    al = np.concatenate([e for _, e in E]); med = np.array([np.median(e) for _, e in E]); r1 = np.concatenate([e - np.median(e) for _, e in E])
    r2 = np.concatenate([e - np.polyval(np.polyfit(a, e, 1), a) if len(a) >= 6 else e - np.median(e) for a, e in E]); da = np.concatenate([e * a * 1e-6 for a, e in E]); r3 = np.concatenate([(e * a * 1e-6 - np.median(e * a * 1e-6)) / a * 1e6 for a, e in E])
    w = lambda x, t: float((np.abs(x) <= t).mean())
    R.append(dict(group=name, spectra=len(E), peaks=len(al), decimals=float(np.median(dec)), med_ppm=np.median(al), p5=np.percentile(al, 5), p95=np.percentile(al, 95), in10_raw=w(al, 10), in20_raw=w(al, 20), in50_raw=w(al, 50), offset_sd=np.std(med), offset_p5=np.percentile(med, 5), offset_p95=np.percentile(med, 95),
                  in10_offs=w(r1, 10), in10_line=w(r2, 10), in10_da_offs=w(r3, 10), med_mDa=np.median(da) * 1e3, sd_mDa=np.std(da) * 1e3, spectra_all_in10=float(np.mean([np.abs(e).max() <= 10 for _, e in E])), spectra_med_in10=float(np.mean([np.percentile(np.abs(e), 80) <= 10 for _, e in E]))))
    np.save(out / f'err_{name.replace(" ", "_").replace("(", "").replace(")", "")}.npy', np.stack([np.concatenate([a for a, _ in E]), al]))
    print(R[-1], flush=True)
d = pd.DataFrame(R); d.to_csv(out / 'summary.csv', index=False); pd.set_option('display.width', 250); print(d.round(3).T.to_string())
