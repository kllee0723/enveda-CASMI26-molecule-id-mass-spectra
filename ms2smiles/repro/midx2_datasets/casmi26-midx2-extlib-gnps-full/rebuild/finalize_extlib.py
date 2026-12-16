"""(12-12 midx2) Final own version of taeyangg4/casmi26-extlib-gnps-full from the public-source rebuild (midx2_repro/extlib/build_extlib.py):
keep only rows whose peaks the rebuild took from a public spectrum (GNPS MULTIPLEX partitions / GNPS community libraries / MassBank), drop
NIST-derived rows (source_library containing 'NIST', e.g. GNPS-NIST14-MATCHES; host ruling 750330) and rows without a public source.
Writes OUT/{ext_meta.parquet, ext_mz.npy, ext_in.npy, BUILD.json} in the original format (float32 [N,128], m/z ascending, sqrt(I/max), zero padded).
  python finalize_extlib.py REBUILD_OUT_DIR OUT_DIR"""
import json, os, sys
import numpy as np, pandas as pd
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
meta = pd.read_parquet(os.path.join(src, 'ext_meta.parquet'))
mz = np.load(os.path.join(src, 'ext_mz.npy')); it = np.load(os.path.join(src, 'ext_in.npy'))
has_peaks = (mz != 0).any(1)
nist = meta.source_library.astype(str).str.contains('NIST', case=False).to_numpy()
keep = has_peaks & ~nist
m2 = meta[keep].reset_index(drop=True)
m2.to_parquet(os.path.join(out, 'ext_meta.parquet'), index=False)
np.save(os.path.join(out, 'ext_mz.npy'), np.ascontiguousarray(mz[keep])); np.save(os.path.join(out, 'ext_in.npy'), np.ascontiguousarray(it[keep]))
lib = m2.source_library.astype(str).str.replace(r'-PARTITION-\d+$', '', regex=True)
b = dict(variant='midx2 public-source rebuild', rows=int(keep.sum()), structures=int(m2.inchikey14.nunique()),
         dropped_nist=int((nist & has_peaks).sum() + (nist & ~has_peaks).sum()), dropped_no_public_source=int((~has_peaks & ~nist).sum()),
         original_rows=int(len(meta)), by_library=lib.value_counts().to_dict(),
         format='ext_mz/ext_in float32 [N,128], m/z ascending, sqrt(intensity/max), zero padded (rule: drop I=0 peaks, top-128 by intensity, '
                'sort by m/z, float32 before sqrt normalisation)')
json.dump(b, open(os.path.join(out, 'BUILD.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in b.items() if k != 'by_library'}))
