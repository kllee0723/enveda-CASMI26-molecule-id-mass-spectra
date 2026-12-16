"""(SUPERSEDED 11-21 by exclude_ab_v1, see GLACIER.md "当前剔除口径"; refuses to run without --legacy_rule12)
(11-18 user "生成训练数据时，排除本地评估及其近邻") Remove local-evaluation molecules AND their neighbours from a structure list before it becomes
training data. Neighbour = midx Tanimoto (10,226-bit public fingerprint, as npex_range / coco_nbr_select) >= T_EX to any evaluation molecule
(default 0.6: eval v3 far60 is defined as max T < 0.6 to training, so anything at >= 0.6 would turn far molecules into near ones).
Evaluation molecules = every local_eval/*/answers.csv (v3, v4ab, v4f0, v2, v2mini, simtest, pcnptest(_old), npexdef, npex250, mix100(b), ext3m100,
hold, formchk) + work/ms2smiles/eval_v4/holdout.parquet. npex (npex250 = all 250) is reported separately (flag col): the existing npex-range sims
were built FROM npex neighbours, so the user decides whether npex neighbours are removed too.
In: a structures.jsonl {smiles, ik14, ...}. Out: <in>.evalT.npy (max T to non-npex eval, max T to npex), <in stem>_noeval.jsonl (max T to all eval
< T_EX, npex included unless --keep_npex), report.
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/eval_nbr_filter.py STRUCTURES.jsonl [--t 0.6] [--keep_npex]"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
C0 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'
AS = f'{C0}/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'; CODE = f'{C0}/fpnet_cmp/v3/code'
_G = {}


def init():
    sys.path.insert(0, CODE); from casmi import chem
    _G.update(chem=chem, bits=np.load(f'{AS}/casmi26-v2-pool/fp_bits.npy'))


def fp(s):
    f = _G['chem'].raw_fingerprint(s) if isinstance(s, str) else None
    return np.packbits(np.asarray(f, np.uint8)[_G['bits']]) if f is not None else None


def eval_sets():
    out = {}
    for f in sorted(glob.glob(f'{C0}/local_eval/*/answers.csv')):
        a = pd.read_csv(f); name = f.split('/')[-2]
        if 'smiles' in a: out[name] = dict(zip(a.inchikey14, a.smiles))
    W = '/home/ri/Dev/CASMI/work'; h = pd.read_parquet(f'{W}/ms2smiles/eval_v4/holdout.parquet'); st = pd.read_parquet(f'{W}/structs.parquet', columns=['normalized_smiles'])
    out['eval_v4_holdout'] = dict(zip(h.inchikey14, st.normalized_smiles.values[h.struct_idx.values]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('structures'); ap.add_argument('--t', type=float, default=0.6); ap.add_argument('--keep_npex', action='store_true'); ap.add_argument('--keep_npex_c', action='store_true', help='(11-19 user "只排除A、B组（评估用）的近邻，保留C组的近邻") npex C (npex250 minus npexab) is not an evaluation molecule in any set')
    ap.add_argument('--legacy_rule12', action='store_true', help='(11-22) run the superseded rule-12 filter anyway')
    a = ap.parse_args(); t0 = time.time(); dev = 'cuda'
    if not a.legacy_rule12:   # (11-22 user "更新契约，防止再错") the 11-21 split replaced rule 12 (GLACIER.md "当前剔除口径")
        sys.exit('eval_nbr_filter.py is SUPERSEDED (11-21 split): filter training data with work/ms2smiles/eval_v4/exclude_ab_v1.json only '
                 '(A/B + neighbours, npex C kept), then run ms2smiles/check_exclusion.py. Use --legacy_rule12 only on explicit user request.')
    E = eval_sets()
    if a.keep_npex_c:
        CK = set(E.get('npex250', {})) - set(E.get('npexab', {}))
        E = {n: {k: v for k, v in d.items() if k not in CK} for n, d in E.items()}; print(f'npex C ({len(CK)}) removed from every evaluation set', flush=True)
    npex = set(E.get('npex250', {})); allk = {}
    for name, d in E.items(): allk.update(d)
    keys = list(allk); setof = {k: [n for n, d in E.items() if k in d] for k in keys}
    S = [json.loads(l) for l in open(a.structures)]; smi = [r['smiles'] for r in S]
    with Pool(8, initializer=init) as p:
        Fe = p.map(fp, [allk[k] for k in keys], chunksize=50); Fs = p.map(fp, smi, chunksize=2000)
    ok_e = [i for i, f in enumerate(Fe) if f is not None]; keys = [keys[i] for i in ok_e]; Fe = np.stack([Fe[i] for i in ok_e])
    isnp = torch.tensor([k in npex for k in keys], device=dev)
    print(f'eval molecules {len(keys):,} ({len(E)} sets; npex {int(isnp.sum())}) | structures {len(S):,} ({time.time() - t0:.0f}s)', flush=True)
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8); up = lambda x: ((x[:, :, None] >> sh) & 1).reshape(x.shape[0], -1)[:, :10226].half()
    Eg = up(torch.from_numpy(Fe).to(dev)); ne = Eg.sum(1, dtype=torch.float32)
    okS = np.array([f is not None for f in Fs]); Z = np.zeros(1279, np.uint8); Fs = np.stack([f if f is not None else Z for f in Fs])
    mo, mn, arg = np.zeros(len(S), np.float32), np.zeros(len(S), np.float32), np.zeros(len(S), np.int64)
    for i in range(0, len(S), 32768):
        x = up(torch.from_numpy(Fs[i:i + 32768]).to(dev)); nx = x.sum(1, dtype=torch.float32)
        inter = (x @ Eg.T).float(); t = inter / (nx[:, None] + ne[None, :] - inter + 1e-9)
        mo[i:i + 32768] = t.masked_fill(isnp[None, :], 0).max(1).values.cpu().numpy(); mn[i:i + 32768] = t.masked_fill(~isnp[None, :], 0).max(1).values.cpu().numpy()
        arg[i:i + 32768] = t.argmax(1).cpu().numpy(); del x, inter, t
    np.save(a.structures + '.evalT.npy', np.stack([mo, mn], 1).astype(np.float16))
    print(f'unparsable for the fingerprint: {(~okS).sum():,} (dropped)')
    for thr in (0.6, 0.7, 0.8):
        print(f'  T >= {thr}: to non-npex eval {(mo >= thr).sum():,} | to npex {(mn >= thr).sum():,} | either {((mo >= thr) | (mn >= thr)).sum():,} of {len(S):,}')
    hit = mo >= a.t; per = {}
    for j in arg[hit]:
        for n in setof[keys[j]]: per[n] = per.get(n, 0) + 1
    print(f'  removed at T >= {a.t} (non-npex), by the nearest eval molecule\'s set:', dict(sorted(per.items(), key=lambda kv: -kv[1])))
    drop = (mo >= a.t) | (~okS) | ((mn >= a.t) if not a.keep_npex else False)
    out = os.path.splitext(a.structures)[0] + ('_noeval_keepnpex.jsonl' if a.keep_npex else '_noevalC.jsonl' if a.keep_npex_c else '_noeval.jsonl')
    with open(out, 'w') as f:
        for r, d in zip(S, drop):
            if not d: f.write(json.dumps(r) + '\n')
    print(f'written {out}: {int((~drop).sum()):,} of {len(S):,} (T_EX {a.t}, npex neighbours {"kept" if a.keep_npex else "removed"}) ({time.time() - t0:.0f}s)')
