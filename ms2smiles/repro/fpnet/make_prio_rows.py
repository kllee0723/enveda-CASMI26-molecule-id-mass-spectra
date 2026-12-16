"""RECONSTRUCTED, NOT THE ORIGINAL COMMAND.

Builds the three "priority row" index files that fpnet_rank_sim.py reads through PRIO_ROWS for the FPNet rank stages:
  prio_ab_rows.npy       rows of spec_meta whose structure sid is in split.parquet (eval v4 A/B 'hold' + exclude_ab_v1 'drop')
                         (11-22; used by the discarded 'production' run, kept for completeness)
  prio_real_rows.npy     real spectra (lib < 11) whose sid is NOT in split.parquet (input of the clean 'rerank_real' stage, 11-23)
  prio_real_ab_rows.npy  union of the two above (input of the shipped 'production_real' stage, 11-24)

The originals were one-off inline Python heredocs typed in a Claude Code session (transcript
~/.claude/projects/-home-ri-Dev-CASMI/3a8a81a8-...jsonl, 11-22 / 11-23 / 11-24); this file reproduces their logic
in one script. The originals still exist in <run>/work/ (fpnet_oldsim_b/work/prio_*_rows.npy), so this is only needed
for a rebuild from scratch. Expected sizes of the originals (from file sizes, 128-byte .npy header, int64):
prio_ab_rows 203,377 rows (1,627,144 bytes), prio_real_rows 2,336,407 rows (18,691,384 bytes),
prio_real_ab_rows 2,539,784 rows (20,318,400 bytes; production_real.log: "prioritised rows: 2,539,784").

  python ms2smiles/repro/fpnet/make_prio_rows.py <run dir>   (e.g. $C/fpnet_oldsim_b; writes into <run dir>/work/)
"""
import sys
import numpy as np
import pandas as pd

W = sys.argv[1].rstrip('/') + '/work'
m = pd.read_parquet(W + '/spec_meta.parquet', columns=['sid', 'lib'])
sp = pd.read_parquet(W + '/split.parquet')
in_split = m.sid.isin(sp.sid).values

ab = np.flatnonzero(in_split).astype(np.int64)                       # original 11-22 command: m.sid.isin(sp.sid)
real = np.flatnonzero((m.lib < 11).values & ~in_split).astype(np.int64)   # original 11-23 command: (m.lib<11) & ~m.sid.isin(sp.sid)
both = np.union1d(real, ab)                                          # original 11-24 command: np.union1d(a, b)

np.save(W + '/prio_ab_rows.npy', ab)
np.save(W + '/prio_real_rows.npy', real)
np.save(W + '/prio_real_ab_rows.npy', both)
print('prio_ab_rows', len(ab), '| prio_real_rows', len(real), '| all real', int((m.lib < 11).sum()), '| prio_real_ab_rows', len(both))
