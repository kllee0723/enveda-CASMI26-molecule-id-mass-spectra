"""(11-18 user "清洗本地评估集") Apply the hidden test's cleaning to every local evaluation set (non-destructive: writes *_clean copies next to
the originals). Official cleaning (data page): spectra inconsistent with structure + adduct dropped; peaks above precursor + 2 Da removed;
base peak < 1,000 raw counts dropped (NOT reproducible: base_peak_intensity is 46% missing -> skipped).
  1 spectrum dropped when |neutral mass from precursor_mz and adduct (train_fp.neutral_mass) - truth monoisotopic mass| > PPM (20 ppm: npex,
    same pipeline as the test, has 99.9% <= 12 ppm and max 21 ppm; enveda-180 max 5.7 ppm)
  2 peaks with m/z > precursor_mz + 2.0 removed (spectra left without peaks dropped)
  3 molecules without spectra removed from the answers
Per set dir with test.parquet + answers*.csv (smiles column): test_clean.parquet, answers*_clean.csv, clean_report.json.
  CASMI venv: python ms2smiles/clean_eval_sets.py [PPM=20]"""
import glob, json, os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, '/home/ri/Dev/CASMI')
from train_fp import neutral_mass
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
LE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval'; PPM = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
_W = {}


def mono(s):
    if s not in _W:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None; _W[s] = ExactMolWt(m) if m else np.nan
    return _W[s]


summary = {}
for tp in sorted(glob.glob(f'{LE}/**/test.parquet', recursive=True)):
    d = os.path.dirname(tp); ans = [a for a in sorted(glob.glob(f'{d}/answers*.csv')) if not a.endswith('_clean.csv')]
    A = next((pd.read_csv(a) for a in ans if 'smiles' in pd.read_csv(a, nrows=1)), None)
    if A is None: continue
    W = {m: mono(s) for m, s in zip(A.molecule_id, A.smiles)}
    t = pq.read_table(tp); df = t.select(['molecule_id', 'adduct', 'precursor_mz']).to_pandas()
    w = df.molecule_id.map(W).values.astype(float); nm = neutral_mass(df.precursor_mz.values, df.adduct.values)
    ppm = np.abs(nm - w) / w * 1e6; bad_mass = ~(ppm <= PPM)   # NaN (unknown adduct / truth) counts as inconsistent only if the truth is known
    bad_mass &= np.isfinite(w)
    mz = t.column('ms2_mzs').to_pylist(); it = t.column('ms2_normalized_intensities').to_pylist(); prec = df.precursor_mz.values
    new_mz, new_it, n_peaks_cut, empty = [], [], 0, np.zeros(len(df), bool)
    for i, (a, b) in enumerate(zip(mz, it)):
        a = np.asarray(a if a is not None else [], float); b = np.asarray(b if b is not None else [], float); k = a <= prec[i] + 2.0
        n_peaks_cut += int((~k).sum()); empty[i] = not k.any(); new_mz.append(a[k].tolist()); new_it.append(b[k].tolist())
    keep = ~bad_mass & ~empty
    t2 = t.set_column(t.schema.get_field_index('ms2_mzs'), 'ms2_mzs', pa.array(new_mz, type=t.schema.field('ms2_mzs').type))
    t2 = t2.set_column(t2.schema.get_field_index('ms2_normalized_intensities'), 'ms2_normalized_intensities', pa.array(new_it, type=t.schema.field('ms2_normalized_intensities').type))
    t2 = t2.filter(pa.array(keep)); pq.write_table(t2, f'{d}/test_clean.parquet')
    left = set(df.molecule_id.values[keep])
    for a in ans:
        x = pd.read_csv(a); x[x.molecule_id.isin(left)].to_csv(a[:-4] + '_clean.csv', index=False)
    mols = set(df.molecule_id); rep = dict(spectra=len(df), dropped_mass=int(bad_mass.sum()), dropped_no_peaks=int((empty & ~bad_mass).sum()), kept=int(keep.sum()),
                                           peaks_above_prec2_removed=n_peaks_cut, molecules=len(mols), molecules_removed=len(mols - left),
                                           removed_ids=sorted(mols - left), ppm=PPM)
    json.dump(rep, open(f'{d}/clean_report.json', 'w'), indent=1); summary[os.path.relpath(d, LE)] = {k: v for k, v in rep.items() if k != 'removed_ids'}
    print(f'{os.path.relpath(d, LE):16s} spectra {rep["spectra"]:5d} -> {rep["kept"]:5d} (mass {rep["dropped_mass"]}, no peaks {rep["dropped_no_peaks"]}) | peaks cut {n_peaks_cut} | '
          f'molecules {rep["molecules"]} -> {rep["molecules"] - rep["molecules_removed"]}', flush=True)
json.dump(summary, open(f'{LE}/clean_summary.json', 'w'), indent=1)
