"""F2 fingerprint prediction per test molecule for the e2e reranking (infer_e2e.py --fp_npz), with the model and code
of the casmi26-fp-libsearch dataset (the v2 notebook's fingerprint step: spectra of a molecule pooled in the model).
Run with that dataset first on PYTHONPATH:
  python fp_predict.py --assets <casmi26-fp-libsearch dir> --test test.parquet --out fp.npz
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch

from infer import load_test
from train_fp import FPNet, PeakBatcher, meta_features, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    t0 = time.time()
    A = Path(args.assets)
    mcfg = json.loads((A / 'model.json').read_text())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    meta, peaks = load_test(args.test)
    M = meta_features(meta)
    assert M.shape[1] == mcfg['n_meta'], (M.shape, mcfg)
    mol_codes, mol_ids = pd.factorize(meta.molecule_id)
    rows = np.argsort(mol_codes, kind='stable')
    gid = mol_codes[rows]
    model = FPNet(mcfg['n_meta'], mcfg['n_out'], mcfg['res'], mcfg['nl'], mcfg['hidden']).to(dev)
    model.load_state_dict({k: v.float() for k, v in torch.load(A / 'model.pt', map_location='cpu').items()})
    batcher = PeakBatcher(peaks, meta.precursor_mz.values)
    if mcfg['set_size'] > 1:
        prob = predict(model, batcher, M, rows, gid, dev)
    else:
        sp_prob = predict(model, batcher, M, rows, np.arange(len(rows)), dev)
        prob = np.zeros((len(mol_ids), sp_prob.shape[1]), np.float32)
        np.add.at(prob, gid, sp_prob)
        prob /= np.bincount(gid)[:, None]
    np.savez(args.out, molecule_id=np.asarray(mol_ids, dtype=str), prob=prob.astype(np.float32))
    print(f'F2 fingerprints for {len(mol_ids)} molecules on {dev} ({time.time() - t0:.0f}s) -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
