"""CE-fill pairs (user 11-13 "用 dreams 生成缺少的 35，50，80": inputs = several real spectra of one molecule with adduct + collision energy, plus a
target collision energy -> the spectrum at that energy). Groups = (struct_idx, adduct, ingest_lib, instrument_type) with >= 2 distinct
SINGLE-energy real spectra (CE list of one value; merged spectra are not used as single energies, GLACIER.md rule 11); one spectrum per energy
(most peaks). Output cefill/groups.pkl: list of {sid, adduct, lib, inst, formula, prec, ces: [..], rows: [row index in train.parquet / peaks.npz]}.
Split by molecule: test = crc32(inchikey14) % 10 == 0.
Candidate m/z of a target spectrum (cands()): every input peak + every sub-formula of (formula + adduct atoms) as an ion (RDBE >= -0.5, m/z >= 50).
  .venv python: python ms2smiles/cefill_data.py            -> groups.pkl + coverage statistics of the candidates on 3,000 random targets"""
import collections, pickle, re, sys, zlib, itertools
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]; OUT = Path('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/cefill')
MASS = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.972071, 'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268,
        'Br': 78.9183371, 'I': 126.904473, 'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
VAL = {'C': 2, 'H': -1, 'N': 1, 'O': 0, 'S': 0, 'P': 1, 'F': -1, 'Cl': -1, 'Br': -1, 'I': -1, 'Na': -1, 'K': -1, 'Si': 2, 'B': 1, 'Se': 0}   # RDBE = 1 + sum(n * VAL) / 2
ME = 0.00054857990946
EVEN = True; GAP = 0.002   # candidates closer than GAP are one query (input peaks kept)
# adduct -> (atoms added to the neutral formula for the pool of ion sub-formulas, charge sign); positive pools get one extra H (protonated fragments)
ADD = {'[M+H]+': ({'H': 1}, 1), '[M+Na]+': ({'Na': 1, 'H': 1}, 1), '[M+NH4]+': ({'N': 1, 'H': 4}, 1), '[M+K]+': ({'K': 1, 'H': 1}, 1), '[M-H2O+H]+': ({'H': 1}, 1),
       '[M+H-H2O]+': ({'H': 1}, 1), '[M]+': ({}, 1), '[M-H]-': ({}, -1), '[M+Cl]-': ({'Cl': 1}, -1), '[M+HCOO]-': ({'C': 1, 'H': 2, 'O': 2}, -1),
       '[M+FA-H]-': ({'C': 1, 'H': 2, 'O': 2}, -1), '[M+CH3COO]-': ({'C': 2, 'H': 4, 'O': 2}, -1), '[M-H2O-H]-': ({}, -1), '[M+CH2O2-H]-': ({'C': 1, 'H': 2, 'O': 2}, -1), '[M+C2H4O2-H]-': ({'C': 2, 'H': 4, 'O': 2}, -1), '[M-2H2O+H]+': ({'H': 1}, 1), '[M+H-2H2O]+': ({'H': 1}, 1)}   # dimers ([2M+..]) : no sub-formula pool (inputs only)
RXF = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse(f):
    d = collections.Counter()
    for e, n in RXF.findall(f or ''): d[e] += int(n or 1)
    return d


def subions(formula, adduct, pmz):
    """m/z of every ion sub-formula (sorted, unique at 1e-4)."""
    a = ADD.get(adduct)
    if a is None: return None
    d = parse(formula)
    if not d or any(e not in MASS for e in d): return None
    for e, n in a[0].items(): d[e] += n
    els = sorted(d, key=lambda e: -d[e]); m = np.zeros(1); r = np.zeros(1)
    for e in els:
        k = np.arange(d[e] + 1); m = (m[:, None] + k[None] * MASS[e]).ravel(); r = (r[:, None] + k[None] * VAL[e]).ravel()
        ok = m <= pmz + 0.5
        m, r = m[ok], r[ok]
    rd = 1 + r / 2; ok = (rd >= -0.5) & (m >= 50)
    if EVEN: ok &= np.abs(rd * 2 % 2 - 1) < 0.01   # even-electron ions only (half-integer RDBE)
    return np.unique(np.round(m[ok] - a[1] * ME, 4))


def cands(in_mz, formula, adduct, pmz):
    s = subions(formula, adduct, pmz); im = np.unique(np.round(np.asarray(in_mz, float), 4))
    if len(im) > 1: im = im[np.concatenate([[True], np.diff(im) > GAP])]
    if s is not None and len(s):
        if len(s) > 1: s = s[np.concatenate([[True], np.diff(s) > GAP])]
        if len(im):
            i = np.clip(np.searchsorted(im, s), 1, max(1, len(im) - 1)); d = np.minimum(np.abs(s - im[i - 1]), np.abs(s - im[min(len(im) - 1, 0) if len(im) == 1 else i]))
            s = s[d > GAP]
        c = np.sort(np.concatenate([im, s])); isin = np.isin(c, im)
    else: c, isin = im, np.ones(len(im), bool)
    return c, isin, s is not None


def main():
    t = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'instrument_type', 'adduct', 'precursor_mz', 'collision_energy_ev', 'num_peaks']).to_pandas()
    meta = pd.read_parquet(ROOT / 'work/meta.parquet', columns=['struct_idx']); t['sid'] = meta.struct_idx.values; t['row'] = np.arange(len(t))
    L = t.collision_energy_ev.map(lambda l: sorted({round(float(x), 1) for x in l if x == x}) if l is not None else [])
    t['ce1'] = [l[0] if len(l) == 1 else np.nan for l in L]
    s = t[t.ce1.notna() & (t.num_peaks >= 3) & t.molecular_formula.notna()].sort_values('num_peaks', ascending=False)
    s = s.drop_duplicates(['sid', 'adduct', 'ingest_lib', 'instrument_type', 'ce1'])
    G = []
    for (sid, ad, lib, inst), g in s.groupby(['sid', 'adduct', 'ingest_lib', 'instrument_type'], dropna=False):
        if len(g) < 2: continue
        g = g.sort_values('ce1')
        G.append({'sid': int(sid), 'adduct': ad, 'lib': lib, 'inst': inst, 'formula': g.molecular_formula.iloc[0], 'prec': float(g.precursor_mz.iloc[0]), 'ik': g.inchikey14.iloc[0],
                  'ces': g.ce1.tolist(), 'rows': g.row.tolist(), 'test': zlib.crc32(str(g.inchikey14.iloc[0]).encode()) % 10 == 0})
    if '--stats' not in sys.argv: pickle.dump(G, open(OUT / 'groups.pkl', 'wb'))
    print('groups', len(G), '| molecules', len({g['sid'] for g in G}), '| spectra', sum(len(g['ces']) for g in G), '| test groups', sum(g['test'] for g in G))
    print('by lib', collections.Counter(g['lib'] for g in G).most_common(8)); print('n energies', sorted(collections.Counter(len(g['ces']) for g in G).items())[:10])
    print('adducts', collections.Counter(g['adduct'] for g in G).most_common(12))
    for X in (35.0, 50.0, 80.0): print(f'target {X:g} eV available: groups', sum(X in g['ces'] for g in G), '| test', sum(X in g['ces'] and g['test'] for g in G), '| enveda', sum(X in g['ces'] and 'enveda' in str(g['lib']) for g in G))
    # coverage of the target peaks by the candidates
    p = np.load(ROOT / 'work/peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']
    rng = np.random.default_rng(0); R = collections.defaultdict(list)
    for gi in rng.permutation(len(G))[:3000]:
        g = G[gi]; j = int(rng.integers(len(g['ces']))); r = g['rows'][j]; tm, ti = mz[ip[r]:ip[r + 1]], it[ip[r]:ip[r + 1]].astype(float)
        keep = tm < g['prec'] - 1.5; im = np.concatenate([mz[ip[q]:ip[q + 1]] for k, q in enumerate(g['rows']) if k != j])   # precursor region apart
        def cov(c):
            if len(c) == 0 or keep.sum() == 0: return 0.0
            c = np.sort(c); i = np.clip(np.searchsorted(c, tm), 1, len(c) - 1); dd = np.minimum(np.abs(tm - c[i - 1]), np.abs(tm - c[i]))
            hit = dd <= np.maximum(0.003, tm * 10e-6); w = ti ** 2
            return float((w * hit * keep).sum() / (w * keep).sum())
        sub = subions(g['formula'], g['adduct'], g['prec']); c_all, _isin, ok = cands(im, g['formula'], g['adduct'], g['prec'])
        R['inputs only'].append(cov(im)); R['sub-formulas only'].append(cov(sub) if sub is not None else np.nan); R['inputs + sub-formulas'].append(cov(c_all))
        oc = [c for k, c in enumerate(g['ces']) if k != j]; pos = 'above all inputs' if g['ces'][j] > max(oc) else 'below all inputs' if g['ces'][j] < min(oc) else 'between inputs'
        R['inputs only | ' + pos].append(cov(im)); R['inputs + sub | ' + pos].append(cov(c_all))
        R['n candidates'].append(len(c_all)); R['n sub-formulas'].append(len(sub) if sub is not None else np.nan); R['adduct known'].append(ok)
    for k, v in R.items(): v = np.array(v, float); print(f'{k:24s} mean {np.nanmean(v):.3f} | median {np.nanmedian(v):.3f} | q90 {np.nanquantile(v, 0.9):.1f} | max {np.nanmax(v):.0f}')


def main_v1():
    """(11-13 15:50, user "按这 4 点开始做 v1") groups_v1.pkl: every single-energy spectrum with >= 3 cleaned peaks is kept, replicates included
    (at most 4 per group and energy, most peaks first); a group needs >= 2 spectra, which may share one energy (35 -> 35 pairs; molecules with
    one energy but several spectra come in)."""
    t = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'instrument_type', 'adduct', 'precursor_mz', 'collision_energy_ev']).to_pandas()
    meta = pd.read_parquet(ROOT / 'work/meta.parquet', columns=['struct_idx']); t['sid'] = meta.struct_idx.values; t['row'] = np.arange(len(t)); t['n'] = np.diff(np.load(ROOT / 'work/peaks.npz')['indptr'])
    L = t.collision_energy_ev.map(lambda l: sorted({round(float(x), 1) for x in l if x == x}) if l is not None else [])
    t['ce1'] = [l[0] if len(l) == 1 else np.nan for l in L]
    s = t[t.ce1.notna() & (t.n >= 3) & t.molecular_formula.notna()].sort_values('n', ascending=False)
    s = s[s.groupby(['sid', 'adduct', 'ingest_lib', 'instrument_type', 'ce1'], dropna=False).cumcount() < 4]
    G = []
    for (sid, ad, lib, inst), g in s.groupby(['sid', 'adduct', 'ingest_lib', 'instrument_type'], dropna=False):
        if len(g) < 2: continue
        g = g.sort_values('ce1')
        G.append({'sid': int(sid), 'adduct': ad, 'lib': lib, 'inst': inst, 'formula': g.molecular_formula.iloc[0], 'prec': float(g.precursor_mz.iloc[0]), 'ik': g.inchikey14.iloc[0],
                  'ces': g.ce1.tolist(), 'rows': g.row.tolist(), 'test': zlib.crc32(str(g.inchikey14.iloc[0]).encode()) % 50 == 0})
    pickle.dump(G, open(OUT / 'groups_v1.pkl', 'wb'))
    print('v1 groups', len(G), '| molecules', len({g['sid'] for g in G}), '| spectra', sum(len(g['ces']) for g in G), '| groups with one energy only', sum(len(set(g['ces'])) == 1 for g in G))
    for X in (35.0, 50.0, 80.0): print(f'{X:g} eV spectra in groups', sum(g['ces'].count(X) for g in G), '| in groups with a same-energy replicate', sum(g['ces'].count(X) for g in G if g['ces'].count(X) > 1))


def main_v4():
    """(11-14 user "改模型，冒烟，准备数据，只追加真实复合谱即可") groups_v4.pkl = the v1 rule (cleaned peaks >= 3, at most 4 spectra per group and
    energy SET, most peaks first, a group needs >= 2 spectra) applied to single-energy AND real merged spectra (CE list of > 1 value, e.g. enveda-180
    [20, 40, 60]); no synthetic merged spectra. Per spectrum 'cs' = the energy set (tuple, at most 8 values: longer lists keep 8 evenly spaced),
    'ces' = its mean (scalar features: nearest / neighbours / weighted mean energy)."""
    t = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'instrument_type', 'adduct', 'precursor_mz', 'collision_energy_ev']).to_pandas()
    meta = pd.read_parquet(ROOT / 'work/meta.parquet', columns=['struct_idx']); t['sid'] = meta.struct_idx.values; t['row'] = np.arange(len(t)); t['n'] = np.diff(np.load(ROOT / 'work/peaks.npz')['indptr'])
    def cs(l):
        v = sorted({round(float(x), 1) for x in l if x == x}) if l is not None else []
        return tuple(v if len(v) <= 8 else [v[int(round(i))] for i in np.linspace(0, len(v) - 1, 8)])
    t['cs'] = t.collision_energy_ev.map(cs); t = t[t.cs.map(len) > 0]; t['ce'] = t.cs.map(lambda c: float(np.mean(c))); t['key'] = t.cs.map(lambda c: ','.join(f'{x:g}' for x in c))
    s = t[(t.n >= 3) & t.molecular_formula.notna()].sort_values('n', ascending=False)
    s = s[s.groupby(['sid', 'adduct', 'ingest_lib', 'instrument_type', 'key'], dropna=False).cumcount() < 4]
    G = []
    for (sid, ad, lib, inst), g in s.groupby(['sid', 'adduct', 'ingest_lib', 'instrument_type'], dropna=False):
        if len(g) < 2: continue
        g = g.sort_values(['ce', 'key'])
        G.append({'sid': int(sid), 'adduct': ad, 'lib': lib, 'inst': inst, 'formula': g.molecular_formula.iloc[0], 'prec': float(g.precursor_mz.iloc[0]), 'ik': g.inchikey14.iloc[0],
                  'ces': g.ce.tolist(), 'cs': g.cs.tolist(), 'rows': g.row.tolist(), 'test': zlib.crc32(str(g.inchikey14.iloc[0]).encode()) % 50 == 0})
    pickle.dump(G, open(OUT / 'groups_v4.pkl', 'wb'))
    nm = [sum(len(c) > 1 for c in g['cs']) for g in G]
    print('v4 groups', len(G), '| molecules', len({g['sid'] for g in G}), '| spectra', sum(len(g['cs']) for g in G), '| merged spectra', sum(nm), '| groups with a merged spectrum', sum(x > 0 for x in nm),
          '| merged-only groups', sum(x == len(g['cs']) for x, g in zip(nm, G)))
    print('merged sets', collections.Counter(c for g in G for c in g['cs'] if len(c) > 1).most_common(6))
    print('by library (merged spectra)', collections.Counter(g['lib'] for g, x in zip(G, nm) for _ in range(x)).most_common(6))


if __name__ == '__main__': main_v4() if '--v4' in sys.argv else main_v1() if '--v1' in sys.argv else main()
