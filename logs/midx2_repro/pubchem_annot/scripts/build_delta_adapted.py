"""PubChem tier delta: compounds of PubChem Extras 2026-09-27 whose InChIKey connectivity block is absent from the
casmi26-pubchem-tier although they pass its filters (neutral, one component, C/H/N/O/P/S + halogens, 157-1159 Da;
CIDs from pubchem_gap.py). Same row format as the tier (stereo-stripped PubChem SMILES, mass-sorted float64 masses,
int64 offsets, uint8 SMILES buffer) and the same popularity definition as casmi26-pubchem-popularity-prior
(build_pop.py: SID records and distinct PMIDs per CID, summed over the CIDs sharing the stripped SMILES, log1p, float16).

usage: python build_delta.py <gap dir with clean_missing_cids.npy> <out dir>
"""
import gzip, json, os, re, sys, time
import numpy as np, pandas as pd

P = os.environ.get('CASMI_ROOT', '.')   # project root holding data/pubchem-extras-20260927 and the popularity arrays
EX = '/home/ri/Dev/CASMI/data/external/pubchem'
GAP, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
_BR = re.compile(r'\[(Cl|Br|B|C|N|O|P|S|F|I)(H\d?)?\]')
t0 = time.time()
log = lambda *x: print(time.strftime('%H:%M:%S'), *x, f'{time.time()-t0:.0f}s', flush=True)


def strip_stereo(s):
    return _BR.sub(lambda m: m.group(1), re.sub(r'[@/\\]', '', s))


cids = set(np.load(os.path.join(GAP, 'clean_missing_cids.npy')).tolist())
smi = {}
with gzip.open(f'{EX}/CID-SMILES.gz', 'rt', encoding='ascii', errors='replace') as fh:
    for line in fh:
        c, _, s = line.rstrip('\n').partition('\t')
        c = int(c)
        if c in cids:
            smi[c] = s
log('smiles', len(smi))
# Adaptation: use the shared streamed counts; PMID is the PCLID->PMID join.
WORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work')
sid_array = np.load(os.path.join(WORK, 'cid_sid.npy'), mmap_mode='r')
pmid_array = np.load(os.path.join(WORK, 'cid_pmid.npy'), mmap_mode='r')
sid = {c: int(sid_array[c]) for c in cids}
pm = {c: int(pmid_array[c]) for c in cids}
log('cached public SID/PMID counts', len(cids))

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
D = pd.DataFrame({'cid': list(smi), 'smiles': [strip_stereo(smi[c]) for c in smi]})
D['sid'] = D.cid.map(sid); D['pmid'] = D.cid.map(pm)
G = D.sort_values(['smiles', 'sid', 'cid'], ascending=[True, False, True]).groupby('smiles', sort=False).agg(
    cid=('cid', 'first'), sid=('sid', 'sum'), pmid=('pmid', 'sum'), n_cids=('cid', 'size')).reset_index()
mass, ik = [], []
for s in G.smiles:
    m = Chem.MolFromSmiles(s)
    if m is None:
        mass.append(np.nan); ik.append(''); continue
    mass.append(ExactMolWt(m)); ik.append(Chem.MolToInchiKey(m)[:14])
G['mass'] = mass; G['ik14'] = ik
n0 = len(G)
G = G[G.mass.between(float(os.environ.get('BUILD_MASS_MIN', '157')), float(os.environ.get('BUILD_MASS_MAX', '1159')))].sort_values(['mass', 'smiles'], kind='stable').reset_index(drop=True)
log('rows', n0, '->', len(G), 'after RDKit parse and mass filter')
raw = [s.encode('ascii') for s in G.smiles]
off = np.zeros(len(raw) + 1, np.int64); off[1:] = np.cumsum([len(b) for b in raw])
np.save(f'{OUT}/pc_mass.npy', G.mass.values.astype(np.float64))
np.save(f'{OUT}/pc_off.npy', off)
np.save(f'{OUT}/pc_smiles.npy', np.frombuffer(b''.join(raw), np.uint8))
np.save(f'{OUT}/pc_lsid.npy', np.log1p(G.sid.values.astype(np.float64)).astype(np.float16))
np.save(f'{OUT}/pc_lpmid.npy', np.log1p(G.pmid.values.astype(np.float64)).astype(np.float16))
np.save(f'{OUT}/pc_cid.npy', G.cid.values.astype(np.int32))
np.save(f'{OUT}/pc_ik14.npy', G.ik14.values.astype('S14'))
G[['cid', 'smiles', 'mass', 'ik14', 'sid', 'pmid', 'n_cids']].to_csv(f'{OUT}/pubchem_tier_delta.csv', index=False)
rep = dict(source='CID-SMILES 2026-10-27; SID and adapted literature PMID 2026-12-12; fixed published cohort', rows=int(len(G)),
           cids=int(G.n_cids.sum()), mass_range=[float(G.mass.min()), float(G.mass.max())],
           sid_ge2=int((G.sid >= 2).sum()), pmid_ge1=int((G.pmid >= 1).sum()),
           cid_quantiles={q: int(np.percentile(G.cid, q)) for q in (5, 25, 50, 75, 95)}, secs=round(time.time() - t0))
json.dump(rep, open(f'{OUT}/delta_meta.json', 'w'), indent=1)
print(json.dumps(rep, indent=1))
