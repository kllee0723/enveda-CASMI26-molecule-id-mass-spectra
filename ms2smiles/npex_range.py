"""Distance of every PubChem tier row to the npex molecules (midx Tanimoto), stored for later filtering of offline training:
per row the max T to the npex of eval v4 group A, B, C and to the npex outside eval v4, and the index of the nearest npex
overall. Arrays are aligned with the tier rows (popularity-prior fingerprint index order); rows without a valid fingerprint
get -1.
  arc26 python: python ms2smiles/npex_range.py <out dir>
Out: maxT_A.npy, maxT_B.npy, maxT_C.npy, maxT_other.npy (float16), nearest.npy (int16, row of npex.parquet), npex.parquet, table.txt
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt_pipe as T
AS = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
PR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
W = Path('/home/ri/Dev/CASMI/work')


def main():
    o = Path(sys.argv[1]); o.mkdir(parents=True, exist_ok=True); t0 = time.time(); dev = 'cuda'
    m = pd.read_parquet(W / 'meta.parquet', columns=['ingest_lib', 'struct_idx']); st = pd.read_parquet(W / 'structs.parquet', columns=['inchikey14', 'normalized_smiles'])
    s = sorted(set(m[m.ingest_lib == 'enveda-np-examples'].struct_idx)); H = pd.read_parquet(W / 'ms2smiles/eval_v4/holdout.parquet')
    grp = dict(zip(H.inchikey14, H.group.astype(str)))
    P = pd.DataFrame({'struct_idx': s, 'inchikey14': st.inchikey14.values[s], 'smiles': st.normalized_smiles.values[s]}); P['group'] = [grp.get(k, 'other') for k in P.inchikey14]
    F = T.midx_seeds(list(P.smiles), f'{AS}/casmi26-v3-models/code', f'{AS}/casmi26-v2-pool/fp_bits.npy', PR); ok = [f is not None for f in F]
    P = P[ok].reset_index(drop=True); P.to_parquet(o / 'npex.parquet'); print('npex seeds', len(P), P.group.value_counts().to_dict(), flush=True)
    S = torch.tensor(np.stack([f for f in F if f is not None]), device=dev).half(); ns = S.sum(1, dtype=torch.float32)
    G = {g: torch.tensor(np.flatnonzero(P.group.values == g), device=dev) for g in ('A', 'B', 'C', 'other')}
    sp, parts = T.midx_parts(PR); n = sp['rows']; out = {g: np.full(n, -1, np.float16) for g in G}; near = np.full(n, -1, np.int16)
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    for pi, (st0, nr, arr) in enumerate(parts):
        dense, okm = T.midx_decode(arr, nr, sp['packed_bytes'], dev)
        for i in range(0, nr, 65536):
            k = okm[i:i + 65536]; d_ = dense[i:i + 65536][k]
            x = ((d_[:, :, None] >> sh) & 1).reshape(d_.shape[0], -1)[:, :sp['bits']].half(); nx = x.sum(1, dtype=torch.float32)
            t = (x @ S.T).float(); t = t / (nx[:, None] + ns[None, :] - t + 1e-9)
            rows = (st0 + i + torch.nonzero(k).squeeze(1)).cpu().numpy()
            for g, idx in G.items():
                if len(idx):
                    out[g][rows] = t[:, idx].max(1).values.cpu().numpy().astype(np.float16)
            near[rows] = t.argmax(1).cpu().numpy().astype(np.int16)
            del x, t
        if pi % 20 == 0:
            print(f'part {pi + 1}/{len(parts)} ({time.time() - t0:.0f}s)', flush=True)
    for g, a in out.items():
        np.save(o / f'maxT_{g}.npy', a)
    np.save(o / 'nearest.npy', near)
    allm = np.maximum.reduce([out[g] for g in G]); v = allm >= 0; lines = [f'PubChem rows {n:,}, valid {v.sum():,}']
    for thr in (0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9):
        lines.append(f'max T to any npex >= {thr}: {(allm >= thr).sum():>12,} rows ({(allm >= thr).sum() / v.sum():.2%})')
    open(o / 'table.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines), f'\ndone ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
