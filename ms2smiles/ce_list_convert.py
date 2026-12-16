"""Rewrite the collision-energy text of existing prompt rows with ce_text() (user 11-12 "提示词也需要改": merged spectra as
"[M+H]+ 20,40,60 eV (merged)"), keeping molecules, spectra and peaks identical (eval files of mix3 -> the same eval set for mix4).
Each spectrum block is matched back to its train.parquet row: candidates = rows of the row's struct_idx with that adduct and mean CE;
one distinct CE list among them -> that list; several (e.g. single 40 eV and merged [20,40,60] of one molecule) -> the candidate whose
build_data.spectrum_block() text equals the block (exact peaks), else the candidate with the nearest precursor and peak count (counted).
  .venv python: python ms2smiles/ce_list_convert.py IN.jsonl OUT.jsonl"""
import collections, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import build_data as BD
from build_data import ce_text

ROOT = Path(__file__).resolve().parents[1]
src, dst = sys.argv[1:3]
meta = pd.read_parquet(ROOT / 'work/meta.parquet', columns=['struct_idx', 'adduct', 'ce', 'precursor_mz'])
L = pq.read_table(ROOT / 'data/train.parquet', columns=['collision_energy_ev']).column(0).to_pylist()
p = np.load(BD.WORK / 'peaks.npz')
import os as _os   # (11-13) CLC_MAXP / CLC_FLOOR: peak cut of the rows being converted (12-layer rows: 64, 0.001); ambiguous blocks are matched on their m/z list (sqrt intensities change I only)
if _os.environ.get('CLC_MAXP'): BD.MAX_PEAKS = int(_os.environ['CLC_MAXP'])
if _os.environ.get('CLC_FLOOR'): BD.FLOOR = float(_os.environ['CLC_FLOOR'])
MZ_ONLY = bool(_os.environ.get('CLC_MAXP') or _os.environ.get('CLC_FLOOR'))
def _mzs(b): return [round(x[0], 4) for x in json.loads(b)['pk']] if b else None
def _same(i, blk):
    c = BD.spectrum_block(peaks, i, meta.precursor_mz.values[i])
    return (c is not None and _mzs(c) == _mzs(blk)) if MZ_ONLY else (c == blk)
peaks = (p['indptr'], p['mz'], p['intensity'])
by = collections.defaultdict(list)
for i, (s, a, c) in enumerate(zip(meta.struct_idx.values, meta.adduct.values, meta.ce.values)):
    if c == c: by[(int(s), a, round(float(c), 1))].append(i)
BYP = collections.defaultdict(list)   # (11-13) rows without struct_idx (MAGMA aux rows): global index (adduct, precursor m/z 2 dp, mean CE)
for i, (a, c, pm) in enumerate(zip(meta.adduct.values, meta.ce.values, meta.precursor_mz.values)):
    if c == c and pm == pm: BYP[(a, round(float(pm), 2), round(float(c), 1))].append(i)
RX = re.compile(r'^(\S+) ([0-9.]+) eV: <spec>(.*)</spec>$')
C = collections.Counter()
with open(src) as f, open(dst, 'w') as fo:
    for l in f:
        r = json.loads(l); msg = r['messages'][1]; lines = msg['content'].split('\n'); sid = int(r['struct_idx']) if 'struct_idx' in r else None
        for j, t in enumerate(lines):
            m = RX.match(t)
            if not m: continue
            a, ce, blk = m.group(1), float(m.group(2)), m.group(3)
            cand = by.get((sid, a, round(ce, 1)), []) if sid is not None else BYP.get((a, round(float(json.loads(blk)['p']), 2), round(ce, 1)), [])
            lists = {ce_text(L[i], ce) for i in cand}
            if not cand: C['block without train row (kept)'] += 1; continue
            if len(lists) == 1: txt = lists.pop(); C['unique'] += 1
            else:
                hit = [i for i in cand if _same(i, blk)]
                if hit and len({ce_text(L[i], ce) for i in hit}) == 1: txt = ce_text(L[hit[0]], ce); C['matched by peaks'] += 1
                else:
                    js = json.loads(blk); n = len(js['pk']); i = min(cand, key=lambda i: (abs(meta.precursor_mz.values[i] - js['p']), abs(int(peaks[0][i + 1] - peaks[0][i]) - n)))
                    txt = ce_text(L[i], ce); C['nearest (ambiguous)'] += 1
            C['merged' if txt.endswith('(merged)') else 'single'] += 1
            lines[j] = f'{a} {txt}: <spec>{blk}</spec>'
        msg['content'] = '\n'.join(lines); fo.write(json.dumps(r) + '\n'); C['rows'] += 1
print(src, '->', dst, dict(C))
