"""(12-09 user "先开始模拟，T ≥ 0.7") LOTUS structures for the LOTUS-weighted e2e continue round.
LOTUS = PubChem tier (+ delta / growth) rows with the LOTUS bit (np & 2), neutral mass 157-1,159 Da, A/B molecules out (GLACIER.md 11-27 box: public seeds,
no similarity removal). Writes <out>/lotus_seeds.json (ik14 list, the neighbour-search seeds) and <out>/lotus_self.jsonl {smiles, ik14, t: 1.0, seed_ik14, tier: 'self'}
for LOTUS structures not yet in any simulation store (DreaMS keep union of all stores + the three COCONUT-neighbour lists, by ik14).
  CASMI venv: python ms2smiles/lotus_sim_prep.py OUT_DIR"""
import glob, json, sys, numpy as np, pandas as pd
out = sys.argv[1]; D = '/kaggle/input/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior'; C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'
KD = f'{C}/ms2smiles/e2e_dreams08b_v1'; B = f'{C}/ms2smiles'
ab = set()
for G in 'AB':
    a = pd.read_csv(f'/home/ri/Dev/CASMI/logs/local_eval/eval{G}/answers.csv', dtype=str, keep_default_na=False); ab |= set(a.inchikey14) | {k for x in a.mask_keys for k in x.split(';')}
sim = set()
for f in glob.glob(f'{KD}/keep_*.json'):
    if 'summary' not in f: sim |= set(json.load(open(f)))
for st in ('sim_coconut_nbr', 'sim_coconut_nbr07', 'sim_coconut_nbr50'):
    sim |= {json.loads(l)['ik14'] for l in open(f'{B}/{st}/structures.jsonl')}
rows = []
for pre, msf, smdir in (('pc_', f'{D}/casmi26-pubchem-tier/pc_mass.npy', f'{D}/casmi26-pubchem-tier/pc_'), ('delta_pc_', f'{D}/delta_pc_mass.npy', f'{D}/delta_pc_'), ('growth_pc_', f'{D}/growth_pc_mass.npy', f'{D}/growth_pc_')):
    ik = np.load(f'{D}/{pre}ik14.npy', mmap_mode='r'); nb = np.load(f'{D}/{pre}np.npy', mmap_mode='r'); ms = np.load(msf, mmap_mode='r')
    off = np.load(f'{smdir}off.npy', mmap_mode='r'); sm = np.load(f'{smdir}smiles.npy', mmap_mode='r')
    for s0 in range(0, len(ik), 10_000_000):
        b = np.asarray(nb[s0:s0 + 10_000_000]); m = np.asarray(ms[s0:s0 + 10_000_000])
        for i in np.flatnonzero(((b & 2) > 0) & (m >= 157) & (m <= 1159)):
            r = s0 + i; rows.append((bytes(ik[r]).decode(), r, pre, smdir))
d = pd.DataFrame(rows, columns=['ik14', 'row', 'pre', 'smdir']).drop_duplicates('ik14'); n0 = len(d); d = d[~d.ik14.isin(ab)]
json.dump(sorted(d.ik14), open(f'{out}/lotus_seeds.json', 'w'))
new = d[~d.ik14.isin(sim)]; offs = {}
with open(f'{out}/lotus_self.jsonl', 'w') as f:
    for r in new.itertuples():
        if r.smdir not in offs: offs[r.smdir] = (np.load(f'{r.smdir}off.npy', mmap_mode='r'), np.load(f'{r.smdir}smiles.npy', mmap_mode='r'))
        o, s = offs[r.smdir]; smi = bytes(s[int(o[r.row]):int(o[r.row + 1])]).decode()
        f.write(json.dumps({'smiles': smi, 'ik14': r.ik14, 't': 1.0, 'seed_ik14': r.ik14, 'tier': 'self'}) + '\n')
print(f'LOTUS rows 157-1159 Da {n0:,} | A/B out {len(d):,} -> seeds | not yet simulated {len(new):,} -> lotus_self.jsonl', flush=True)
