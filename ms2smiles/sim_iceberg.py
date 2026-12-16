"""Simulated-spectrum SFT rows: ICEBERG (MassSpecGym msg_all weights, ahmedberatozer/casmi26-iceberg package with its
DGL shim) predicts [M+H]+ spectra of structure-only rows, written in the build_data.py training format.

Each structure of the input jsonl (default: aux_coconut.jsonl, mass + formula -> SMILES rows) gets one spectrum per
collision energy in CES (enveda-180 acquires 20 / 40 / 60 eV), instrument QTOF (the package's token for timsTOF).
Peaks: >= 1% of the base peak, the 32 strongest (as build_data.py), m/z and precursor shifted by +0.5 mDa (the
enveda-180 positive-mode calibration offset). Prompt as build_data.py train rows: mass line with polarity, formula
(with atom counts) half of the time, spectra, target SMILES randomized 80% of the time.

Run one process per worker (each loads its own model, 1 CPU thread; the GPU is shared), then merge:
  python ms2smiles/sim_iceberg.py --worker 0 --n_workers 6 &  ...  --worker 5 --n_workers 6 &  wait
  python ms2smiles/sim_iceberg.py --merge --n_workers 6
Workers append to <out_dir>/shard_<k>.jsonl and resume after the structures already written.
"""
import argparse, json, re, sys, time, types, importlib.util
from pathlib import Path
import numpy as np

PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/kaggle_ahmedberatozer'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
OUT_DIR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_coconut'
SYSTEM = 'You identify small molecules from tandem mass spectra. Answer with one SMILES string.'
CES = (20.0, 40.0, 60.0)
PROTON, SHIFT, FLOOR, MAX_PEAKS, BS = 1.007276, 0.0005, 0.01, 32, 128
# --raw: every structure gets [M+H]+ at RAW_CES and, for a random --na_frac of structures, [M+Na]+ at NA_CES; spectra
# are stored unformatted (unshifted m/z, top RAW_MAX_PEAKS >= FLOOR) so that the training-row builder can draw
# random subsets of spectra and peaks
RAW_CES, NA_CES, RAW_MAX_PEAKS, SODIUM = (20.0, 35.0, 40.0, 50.0, 60.0, 80.0), (35.0, 60.0), 64, 22.989221


def formula_text(formula):
    counts = [(el, int(n) if n else 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula)]
    return f'{formula} (' + ', '.join(f'{el} {n}' for el, n in counts) + ')'


def peaks(pmz, pit):
    keep = pit >= FLOOR
    mz, it = pmz[keep].astype(float), pit[keep].astype(float)
    top = np.argsort(-it)[:MAX_PEAKS]
    mz, it = mz[top] + SHIFT, it[top] / it[top].max()
    o = np.argsort(mz)
    return [[round(float(a), 4), round(float(b), 3)] for a, b in zip(mz[o], it[o])]


def raw_peaks(pmz, pit):
    keep = pit >= FLOOR
    mz, it = pmz[keep].astype(float), pit[keep].astype(float)
    top = np.argsort(-it)[:RAW_MAX_PEAKS]
    mz, it = mz[top], it[top] / it[top].max()
    o = np.argsort(mz)
    return [[round(float(a), 5), round(float(b), 4)] for a, b in zip(mz[o], it[o])]


def raw_batch(pred, batch, rng, na_frac):
    """Spectra of one batch: list (per structure) of [(adduct, ce, (mz, it)), ...]."""
    out = [[] for _ in batch]
    for ce in RAW_CES:
        for j, s in enumerate(pred._safe(batch, ('[M+H]+', 'QTOF', ce))):
            if s is not None and len(s[0]):
                out[j].append(('[M+H]+', ce, s))
    na = [j for j in range(len(batch)) if rng.random() < na_frac]
    if na:
        for ce in NA_CES:
            for j, s in zip(na, pred._safe([batch[j] for j in na], ('[M+Na]+', 'QTOF', ce))):
                if s is not None and len(s[0]):
                    out[j].append(('[M+Na]+', ce, s))
    return out


def worker(k, n_workers, src, out_dir, seed, raw=False, na_frac=0.3, limit=0):
    spec = importlib.util.spec_from_file_location('ice_runner', f'{PKG}/ice_runner.py')
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    log = R.Log(quiet=True)
    R.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, any_rdkit=False), log)
    import torch
    torch.set_num_threads(1)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')

    smis = [json.loads(l)['messages'][2]['content'] for l in open(src)][k::n_workers]
    if limit:
        smis = smis[:limit]
    out = Path(out_dir) / f'shard_{k}.jsonl'
    start = int(open(out.with_suffix('.pos')).read()) if out.with_suffix('.pos').exists() else 0
    pred = R.Predictor(R.load_model(PKG, 'cuda', log), 'cuda', BS, log)
    rng = np.random.default_rng(seed + k)
    t0, n_fail = time.time(), 0
    with open(out, 'a') as f:
        for i in range(start, len(smis), BS):
            batch = smis[i:i + BS]
            if raw:
                for smi, sp in zip(batch, raw_batch(pred, batch, rng, na_frac)):
                    m = Chem.MolFromSmiles(smi)
                    if m is None or not sp:
                        n_fail += 1
                        continue
                    nm = Descriptors.ExactMolWt(m)
                    ion = {'[M+H]+': PROTON, '[M+Na]+': SODIUM}
                    f.write(json.dumps({'smiles': Chem.MolToSmiles(m), 'nm': round(nm, 5), 'spectra': [
                        {'adduct': a, 'ce': ce, 'p': round(nm + ion[a], 5), 'pk': raw_peaks(pmz, pit)}
                        for a, ce, (pmz, pit) in sp]}, separators=(',', ':')) + '\n')
                f.flush()
                out.with_suffix('.pos').write_text(str(i + len(batch)))
                if (i // BS) % 20 == 0:
                    print(f'worker {k}: {i + len(batch)}/{len(smis)} structures, {n_fail} failed ({time.time() - t0:.0f}s)', flush=True)
                continue
            spectra = [pred._safe(batch, ('[M+H]+', 'QTOF', ce)) for ce in CES]
            for j, smi in enumerate(batch):
                m = Chem.MolFromSmiles(smi)
                blocks = [(ce, s[j]) for ce, s in zip(CES, spectra) if s[j] is not None and len(s[j][0])]
                if m is None or not blocks:
                    n_fail += 1
                    continue
                nm = Descriptors.ExactMolWt(m)
                lines = [f'Neutral monoisotopic mass: {nm:.4f} Da (positive mode).']
                if rng.random() < 0.5:
                    lines.append(f'Molecular formula: {formula_text(rdMolDescriptors.CalcMolFormula(m))}.')
                lines.append('Spectra:')
                for ce, (pmz, pit) in blocks:
                    pk = peaks(pmz, pit)
                    if pk:
                        lines.append(f'[M+H]+ {ce:g} eV: <spec>' + json.dumps({'p': round(nm + PROTON + SHIFT, 4), 'pk': pk},
                                                                             separators=(',', ':')) + '</spec>')
                lines.append('SMILES of the molecule:')
                target = Chem.MolToSmiles(m, doRandom=True, canonical=False) if rng.random() < 0.8 else Chem.MolToSmiles(m)
                f.write(json.dumps({'messages': [{'role': 'system', 'content': SYSTEM},
                                                 {'role': 'user', 'content': '\n'.join(lines)},
                                                 {'role': 'assistant', 'content': target}]}) + '\n')
            f.flush()
            out.with_suffix('.pos').write_text(str(i + len(batch)))
            if (i // BS) % 20 == 0:
                print(f'worker {k}: {i + len(batch)}/{len(smis)} structures, {n_fail} failed ({time.time() - t0:.0f}s)', flush=True)
    print(f'worker {k} done: {len(smis)} structures, {n_fail} failed ({time.time() - t0:.0f}s)', flush=True)


def merge(n_workers, out_dir, dest):
    n = 0
    with open(dest, 'w') as f:
        for k in range(n_workers):
            for line in open(Path(out_dir) / f'shard_{k}.jsonl'):
                f.write(line); n += 1
    print(f'merged {n} rows -> {dest}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/ri/Dev/CASMI/work/ms2smiles/aux_coconut.jsonl')
    ap.add_argument('--out_dir', default=OUT_DIR)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--n_workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--raw', action='store_true', help='store all spectra unformatted (see RAW_CES)')
    ap.add_argument('--na_frac', type=float, default=0.3)
    ap.add_argument('--limit', type=int, default=0, help='first N structures of the shard only (timing tests)')
    ap.add_argument('--dest', default=f'{OUT_DIR}/aux_coconut_sim.jsonl')
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(args.n_workers, args.out_dir, args.dest)
    else:
        worker(args.worker, args.n_workers, args.src, args.out_dir, args.seed, args.raw, args.na_frac, args.limit)


if __name__ == '__main__':
    main()
