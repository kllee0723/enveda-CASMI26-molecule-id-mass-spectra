"""Raw simulated spectra from GLACIER (ms-pred JointModel, MassSpecGym weights, as casmi26-glacier/gl_runner.py), in the sim_iceberg.py --raw format, so that build_sim_rows.py builds training rows from either:
every structure gets [M+H]+ at 20/35/40/50/60/80 eV and, for a random --na_frac, [M+Na]+ at 35/60 eV; instrument token QTOF; peaks >= 1% of the base, strongest 64, unshifted.
One process per worker; resumes from <out_dir>/shard_<k>.pos.
  /home/ri/Dev/arc26/.venv/bin/python ms2smiles/sim_glacier.py --worker 0 --n_workers 4 --src rows.jsonl --out_dir dir [--limit N]
"""
import argparse, importlib.util, json, os, time, types
from pathlib import Path
import numpy as np

PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
RAW_CES, NA_CES, FLOOR, RAW_MAX_PEAKS, PROTON, SODIUM = (20.0, 35.0, 40.0, 50.0, 60.0, 80.0), (35.0, 60.0), 0.01, 64, 1.007276, 22.989221


def raw_peaks(pmz, pit):
    keep = pit >= FLOOR
    mz, it = pmz[keep].astype(float), pit[keep].astype(float)
    top = np.argsort(-it)[:RAW_MAX_PEAKS]
    mz, it = mz[top], it[top] / it[top].max()
    o = np.argsort(mz)
    return [[round(float(a), 5), round(float(b), 4)] for a, b in zip(mz[o], it[o])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--out_dir', required=True); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n_workers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=3); ap.add_argument('--na_frac', type=float, default=0.3); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--mol_chunk', type=int, default=64)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py')
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    log = R.Log(quiet=True)
    R.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, any_rdkit=False, wheels=None), log)
    import torch
    torch.set_num_threads(1)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    smis = [json.loads(l)['messages'][-1]['content'].split()[-1] for l in open(a.src)][a.worker::a.n_workers]
    if a.limit:
        smis = smis[:a.limit]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); pos = out / f'shard_{a.worker}.pos'
    start = int(pos.read_text()) if pos.exists() else 0
    pred = R.Predictor(R.load_model(PKG, 'cuda', log), 'cuda', a.bs, log)
    t0, nf, ns = time.time(), 0, 0
    with open(out / f'shard_{a.worker}.jsonl', 'a') as f:
        for i in range(start, len(smis), a.mol_chunk):
            chunk = smis[i:i + a.mol_chunk]; recs = []; keys = []
            for j, s in enumerate(chunk):
                rng = np.random.default_rng(a.seed * 1000003 + a.worker * 100003 + i + j)
                m = Chem.MolFromSmiles(s); c = R.canon(s) if m is not None else None
                if c is None:
                    nf += 1; recs.append(None); continue
                recs.append((m, []))
                keys += [(c, '[M+H]+', 'QTOF', ce, j) for ce in RAW_CES]
                if rng.random() < a.na_frac:
                    keys += [(c, '[M+Na]+', 'QTOF', ce, j) for ce in NA_CES]
            keys.sort(key=lambda k: (len(k[0]), k[0]))
            n = 0
            while n < len(keys):
                L = max(sum(ch.isalpha() for ch in k[0]) for k in keys[n:n + a.bs])
                b = R.batch_size_for(L, a.bs, a.bs * R.ATOM_BUDGET_PER_BS)
                sub = keys[n:n + b]; n += len(sub)
                for k, o in zip(sub, pred._safe([x[:4] for x in sub])):
                    ns += 1
                    if o is not None and len(o[0]):
                        recs[k[4]][1].append((k[1], k[3], o))
            for r in recs:
                if r is None:
                    continue
                m, sp = r
                if not sp:
                    nf += 1; continue
                nm = Descriptors.ExactMolWt(m); ion = {'[M+H]+': PROTON, '[M+Na]+': SODIUM}
                sp.sort(key=lambda x: (x[0], x[1]))
                f.write(json.dumps({'smiles': Chem.MolToSmiles(m), 'nm': round(nm, 5), 'spectra': [{'adduct': ad, 'ce': ce, 'p': round(nm + ion[ad], 5), 'pk': raw_peaks(np.asarray(o[0]), np.asarray(o[1]))} for ad, ce, o in sp]}, separators=(',', ':')) + '\n')
            f.flush(); pos.write_text(str(i + len(chunk)))
            if (i // a.mol_chunk) % 10 == 0:
                print(f'worker {a.worker}: {i + len(chunk)}/{len(smis)} structures, {ns} spectra, {nf} failed ({time.time() - t0:.0f}s, {ns / (time.time() - t0):.0f}/s, feature fails {pred.n_feat_fail})', flush=True)
    print(f'worker {a.worker} done: {len(smis)} structures, {ns} spectra, {nf} failed ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
