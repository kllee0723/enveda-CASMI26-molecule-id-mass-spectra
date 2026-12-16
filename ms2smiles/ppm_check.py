"""Precursor-mass consistency of the training rows (11-11, user): the official precursor_error_ppm column is not used anywhere, so measure it on the rows themselves.
  e2e:     prompt "Neutral monoisotopic mass" vs the exact mass of the answer SMILES (real rows of mix3, real_v3*.jsonl)
  glacier: row precursor m/z vs exact mass + adduct shift (pool5/pool.jsonl)
usage (.venv python): ppm_check.py e2e|glacier <out csv> <file> [<file> ...]"""
import json, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
RX = re.compile(r'Neutral monoisotopic mass: ([0-9.]+) Da'); RI = re.compile(r'Instrument: ([^.\n]+)')
def mass(s):
    from rdkit import Chem, RDLogger; from rdkit.Chem import Descriptors as D; RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s); return D.ExactMolWt(m) if m is not None else float('nan')
def e2e(l):
    d = json.loads(l); u = d['messages'][1]['content']; i = RI.search(u)
    return d.get('lib', ''), i.group(1) if i else '', float(RX.search(u).group(1)), mass(d['messages'][2]['content']), u.count('<spec>')
def gla(l):
    import synth_frag as F
    d = json.loads(l); a = d['adduct']; a = {'[M+CHO2]-': '[M+CH2O2-H]-', '[M+H-2H2O]+': '[M-2H2O+H]+'}.get(a, a)
    return d.get('lib', ''), a, float(d['prec']), mass(d['smiles']) + F.ADDUCTS[a][0] if a in F.ADDUCTS else float('nan'), d.get('ic', '')
if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]; L = [l for f in sys.argv[3:] for l in open(f)]
    with Pool(12) as p: R = p.map(e2e if mode == 'e2e' else gla, L, chunksize=5000)
    d = pd.DataFrame(R, columns=['lib', 'instr', 'given', 'true', 'nspec'] if mode == 'e2e' else ['lib', 'adduct', 'given', 'true', 'ic']); d['ppm'] = (d.given - d.true).abs() / d.true * 1e6; d.to_parquet(out.replace('.csv', '.parquet'))
    def tab(g): return pd.Series({'rows': len(g), 'nan': g.ppm.isna().mean(), '>10': (g.ppm > 10).mean(), '>20': (g.ppm > 20).mean(), '>50': (g.ppm > 50).mean(), '>1000': (g.ppm > 1000).mean()})
    t = pd.concat([d.groupby('lib').apply(tab), pd.DataFrame({'ALL': tab(d)}).T]).round(4); t.to_csv(out); print(mode, len(d), 'rows'); print(t.to_string())
    if mode == 'e2e': print(d.groupby('instr').apply(tab).round(4).to_string())
    else: print(d.groupby('ic').apply(tab).round(4).to_string())
