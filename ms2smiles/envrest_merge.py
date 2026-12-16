"""Merge of the enveda leftover labels (base3/part11/envrest/extra.jsonl, 3,857 rows, depth 4, 10 ppm) into training data (11-11, user: "质量满足要求的话就并入").
Same criteria as pool5 for a 10 ppm enveda row (label_filter_stats.one + glacier_pool.py): explained intensity >= 0.6, >= 3 explained peaks, >= 50% of the intensity above m/z 60,
precursor m/z <= 1200, eval molecules (eval v4 A + npex B) out, precursor m/z within 50 ppm of structure + adduct (contract rule 1), fragments with <= 4 breakpoints.
-> pool5/envrest_ok.jsonl (pool row format: lib enveda-180, ic timsTOF, ppm 10, ex). The next pool build has to include this file (or put envrest into label_filter_stats.SETS).
  .venv python: envrest_merge.py"""
import json, sys, collections
import numpy as np
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles'); import label_filter_stats as S, synth_frag as F
from rdkit import Chem, RDLogger; from rdkit.Chem import Descriptors as D; RDLogger.DisableLog('rdApp.*')
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; S.PPM = 10; AL = {'[M+CHO2]-': '[M+CH2O2-H]-', '[M+H-2H2O]+': '[M-2H2O+H]+'}
ev = set()
for f in ('/base2/test.jsonl', '/ce80_test/test_B_npex.jsonl'):
    for l in open(M + f):
        m = Chem.MolFromSmiles(json.loads(l)['smiles'])
        if m: ev.add(Chem.MolToInchiKey(m)[:14])
C = collections.Counter(); A = collections.Counter(); out = []
for l in open(M + '/base3/part11/envrest/extra.jsonl'):
    C['rows'] += 1; r = S.one(l)
    if r is None: C['no label'] += 1; continue
    q, left, ex, nex, npk, prec = r; d = json.loads(l); m = Chem.MolFromSmiles(d['smiles'])
    if Chem.MolToInchiKey(m)[:14] in ev: C['eval molecule'] += 1; continue
    if not (ex >= 0.6 and nex >= 3): C['explained intensity < 0.6 or < 3 explained peaks'] += 1; continue
    if left < 0.5: C['< 50% intensity above m/z 60'] += 1; continue
    if prec > 1200: C['m/z > 1200'] += 1; continue
    a = AL.get(d['adduct'], d['adduct']); th = D.ExactMolWt(m) + F.ADDUCTS[a][0]
    if abs(prec - th) / th * 1e6 > 50: C['precursor error > 50 ppm'] += 1; continue
    nb = [0] * m.GetNumAtoms()
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); nb[i] |= 1 << j; nb[j] |= 1 << i
    fr = [f for f in d['frags'] if sum(1 for i in range(m.GetNumAtoms()) if (int(f) >> i) & 1 and nb[i] & ~int(f)) <= 4]
    if not fr: C['no fragment left'] += 1; continue
    C['ok'] += 1; A[d['adduct']] += 1; out.append(json.dumps(dict(name=d['name'], smiles=d['smiles'], adduct=d['adduct'], ce=d['ce'], prec=d['prec'], frags=fr, raw=d['raw'], lib='enveda-180', ic='timsTOF', ppm=10, ex=round(ex, 3))) + '\n')
open(M + '/pool5/envrest_ok.jsonl', 'w').writelines(out); print(dict(C)); print('ok by adduct', dict(A))
