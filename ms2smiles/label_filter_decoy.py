"""Decoy control for the label filtering table (11-10, user): 300 labelled spectra per source (library x instrument class x adduct, n >= 1000), relabelled with every peak m/z shifted
(+100 ppm for the 10 ppm sets, +300 ppm for the 50 ppm sets; glacier_ft_data6.py GL_SHIFT_PPM), same depth / tolerance. Explained intensity of the shifted spectra = what chance matches give.
  python ms2smiles/label_filter_decoy.py pick <dir>     -> <dir>/d10/missing.parquet, <dir>/d50/missing.parquet
  python ms2smiles/label_filter_decoy.py stat <dir>     -> <dir>/decoy_by_source.csv     (after labelling both)"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
import label_filter_stats as S
mode, D = sys.argv[1], Path(sys.argv[2]); R = pd.read_parquet(D.parent / 'rows.parquet'); K = ['lib', 'ic', 'adduct']
if mode == 'pick':
    g = R.groupby(K + ['ppm']); n = g.q.transform('size'); x = R[n >= 1000].groupby(K + ['ppm']).sample(n=300, random_state=0)
    for ppm in (10, 50):
        y = x[x.ppm == ppm]; pd.DataFrame(dict(struct_idx=y.si.values, adduct=y.adduct.values, ce=y.ce.values), index=y.q.values).to_parquet(D / f'd{ppm}/missing.parquet'); print(ppm, len(y), y.groupby(K).ngroups)
else:
    from multiprocessing import Pool
    T = []
    for ppm in (10, 50):
        S.PPM = ppm; a = pd.read_parquet(D / f'd{ppm}/missing.parquet'); L = open(D / f'd{ppm}/extra.jsonl').readlines()
        with Pool(8) as p:   # fork: workers see S.PPM
            r = [v for v in p.imap(S.one, L, chunksize=500) if v]
        d = pd.DataFrame(r, columns=['q', 'left60', 'dex', 'dnex', 'npk', 'prec']).set_index('q'); t = R[(R.ppm == ppm) & R.q.isin(a.index)].set_index('q'); t['dex'] = d.dex.reindex(t.index).fillna(0).values; t['dnex'] = d.dnex.reindex(t.index).fillna(0).values; T.append(t)
    t = pd.concat(T); t['dp2'] = (t.dex >= 0.6) & (t.dnex >= 3); t['tp2'] = (t.ex >= 0.6) & (t.nex >= 3); g = t.groupby(K + ['ppm'])
    o = pd.DataFrame(dict(n=g.size(), ex_med=g.ex.median(), ex_mean=g.ex.mean(), decoy_med=g.dex.median(), decoy_mean=g.dex.mean(), nex_med=g.nex.median(), decoy_nex_med=g.dnex.median(), true_pass=g.tp2.mean(), decoy_pass=g.dp2.mean())).reset_index()
    o['excess'] = o.ex_mean - o.decoy_mean; o = o.round(3); o.to_csv(D / 'decoy_by_source.csv', index=False); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); print(o.sort_values(['ppm', 'lib', 'ic']).to_string(index=False))
    print(t.groupby('ppm')[['ex', 'dex', 'tp2', 'dp2']].mean().round(3).to_string())
