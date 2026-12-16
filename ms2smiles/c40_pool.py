"""(11-27 user "建议：阈值 0.40 + NP ≥ −0.5 + 质量 157–1159 Da，池子约 400 万" -> "建池，模拟") A/B-invisible npex-range pool grown from the C (+ other)
npex seeds: PubChem tier rows with T_vis = max(maxT_C, maxT_other) >= 0.40 (npex_range, 10k midx Tanimoto), NP-likeness >= -0.5 (pubchem_np/pc_npscore.npy),
mass 157-1,159 Da (pubchem_tier__pc_mass); A/B molecules out (ik14), COCONUT members out (simulated in the COCONUT store, as every npex-range list), ik14 dedup.
Split: already simulated (any existing store: sim3 npex / ext2m / ext3m incl. structures that the 0.466 cut called A/B-derived but that pass 0.40 with
C seeds, COCONUT nbr batches, PubChem-NP) -> reused, NOT re-simulated; the rest -> to_sim.jsonl {smiles, ik14, t_vis, np} for plan v5 + GLACIER.
Out <C>/ms2smiles/sim_c40/: pool.parquet (ik14, row, t_vis, np, mass, simulated_in), to_sim.jsonl, summary.json
  .venv python: python ms2smiles/c40_pool.py
(11-28 user "准备…扩展数据集以覆盖a b的近邻") env POOL_T / POOL_NP / POOL_OUT (defaults = the c40 build): e.g. POOL_T=0.30 POOL_NP=0 POOL_OUT=sim_c30 -> the
same rules at a lower T_vis floor; the c40 store (sim_c40/final) then counts as already simulated, so to_sim.jsonl = only the new structures."""
import glob, gzip, json, os, time
from multiprocessing import Pool
import numpy as np, pandas as pd
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; B = f'{C}/ms2smiles'; R = f'{B}/npex_range'; O = f'{B}/' + os.environ.get('POOL_OUT', 'sim_c40'); os.makedirs(O, exist_ok=True)
PR = f'{C}/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'; TI = f'{C}/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
T_MIN, NP_MIN, M_LO, M_HI = float(os.environ.get('POOL_T', 0.40)), float(os.environ.get('POOL_NP', -0.5)), 157.0, 1159.0
STORES = {'npex': 'sim3_v5final/npex', 'ext2m': 'sim_ext2m/final', 'ext3m': 'sim_ext3m/final', 'nbr': 'sim_coconut_nbr/final', 'nbr07': 'sim_coconut_nbr07/final',
          'nbr50': 'sim_coconut_nbr50/final', 'pcnp': 'sim_pcnp/final_s*'}
if os.environ.get('POOL_OUT', 'sim_c40') != 'sim_c40': STORES['c40'] = 'sim_c40/final'   # (11-28) lower-floor builds reuse the c40 simulations
t0 = time.time(); log = lambda *x: print(f'[{time.time() - t0:.0f}s]', *x, flush=True)


def smiles_of(path):
    out = []
    with gzip.open(path, 'rt') if path.endswith('.gz') else open(path) as f:
        for l in f:
            i = l.find('"smiles": "')
            if i >= 0: j = l.index('"', i + 11); out.append(l[i + 11:j])
    return out


def ik(s):
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None


if __name__ == '__main__':
    tv = np.maximum(np.load(f'{R}/maxT_C.npy'), np.load(f'{R}/maxT_other.npy')).astype(np.float32)
    nps = np.load(f'{C}/pubchem_np/pc_npscore.npy', mmap_mode='r'); mass = np.load(f'{TI}/pubchem_tier__pc_mass.npy', mmap_mode='r')
    rows = np.flatnonzero(tv >= T_MIN); log(f'T_vis >= {T_MIN}', len(rows))
    n_, m_ = np.asarray(nps[rows]).astype(np.float32), np.asarray(mass[rows]).astype(np.float32)
    keep = (n_ >= NP_MIN) & (m_ >= M_LO) & (m_ <= M_HI); rows, n_, m_ = rows[keep], n_[keep], m_[keep]; log(f'+ NP >= {NP_MIN} + 157-1159 Da', len(rows))
    ikarr = np.load(f'{PR}/pc_ik14.npy', mmap_mode='r'); keys = np.array([bytes(ikarr[r]).decode() for r in rows])
    H = pd.read_parquet('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/holdout.parquet'); AB = set(H[H.group.isin(['A', 'B'])].inchikey14)
    c = pd.read_pickle(TI + '/coconut-casmi26-candidates/coco_meta.pkl'); coco = {k.decode() if isinstance(k, bytes) else str(k) for k in c['keys']}
    P = pd.DataFrame({'ik14': keys, 'row': rows, 't_vis': tv[rows], 'np': n_, 'mass': m_})
    n0 = len(P); P = P[~P.ik14.isin(AB)]; n_ab = n0 - len(P); n1 = len(P); P = P[~P.ik14.isin(coco)]; n_co = n1 - len(P)
    P = P.sort_values('t_vis', ascending=False, kind='stable').drop_duplicates('ik14').reset_index(drop=True)
    log(f'A/B molecules out {n_ab} | COCONUT members out {n_co} | pool (ik14 dedup) {len(P)}')
    sim = {}
    with Pool(16) as p:
        for name, rel in STORES.items():
            files = sorted(f for d in glob.glob(f'{B}/{rel}') for f in glob.glob(f'{d}/*.jsonl*'))
            S = list(dict.fromkeys(s for L in p.map(smiles_of, files) for s in L)); K = p.map(ik, S, chunksize=2000)
            for k in K:
                if k and k not in sim: sim[k] = name
            log(name, 'simulated structures', len(S))
    P['simulated_in'] = P.ik14.map(sim).fillna('')
    T = P[P.simulated_in == '']; off = np.load(f'{TI}/pubchem_tier__pc_off.npy', mmap_mode='r'); sm = np.load(f'{TI}/pubchem_tier__pc_smiles.npy', mmap_mode='r')
    with open(f'{O}/to_sim.jsonl', 'w') as f:
        for r in T.itertuples(): f.write(json.dumps({'smiles': bytes(sm[int(off[r.row]):int(off[r.row + 1])]).decode(), 'ik14': r.ik14, 't_vis': round(float(r.t_vis), 4), 'np': round(float(r.np), 2)}) + '\n')
    P.to_parquet(f'{O}/pool.parquet')
    st = dict(pool=len(P), already_simulated=int((P.simulated_in != '').sum()), by_store=P.simulated_in[P.simulated_in != ''].value_counts().to_dict(), to_simulate=len(T),
              ab_molecules_out=n_ab, coconut_out=n_co, t_vis_bands=pd.cut(P.t_vis, sorted({T_MIN, 0.35, 0.4, 0.42, 0.45, 0.466, 0.5, 0.6, 1.01} - {x for x in (0.35, 0.4) if x < T_MIN}), right=False).value_counts().sort_index().astype(int).rename(str).to_dict(),
              to_sim_mass_gt500=round(float((T.mass >= 500).mean()), 3))
    json.dump(st, open(f'{O}/summary.json', 'w'), indent=1); log(st)
