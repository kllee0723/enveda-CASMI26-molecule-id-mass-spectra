"""Benchmark the two kernels on the same frozen Engine 2 query and index data."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from numba import set_num_threads

PARSER = argparse.ArgumentParser()
PARSER.add_argument('library')
PARSER.add_argument('test')
PARSER.add_argument('--engine', default='/kaggle/fork_snapshot/eng')
PARSER.add_argument('--limit', type=int, default=40)
PARSER.add_argument('--workers', type=int, default=1)
PARSER.add_argument('--mode', choices=['compare', 'numba', 'rust', 'channels_numba', 'channels_rust'], default='compare')
PARSER.add_argument('--output')
ARGS = PARSER.parse_args()
sys.path[:0] = [ARGS.engine, str(Path(__file__).resolve().parents[2]/'ms2smiles')]
import casmi_engine as E
import eng2_ana
import midx_eng2_anafast as af

def setup():
    with open(ARGS.library, 'rb') as f:
        library, indices = pickle.load(f)
    for name in ('all', 'pos', 'neg'):
        idx = indices[name]
        idx['SB'] = af.rep_entropy(idx['roff'], idx['rit'])
        idx['maxlen'] = int(np.diff(idx['roff']).max())
        if ARGS.mode not in ('numba', 'channels_numba'):
            idx['prepared'] = eng2_ana.prepare(idx['roff'],idx['rit'])
    queries = []
    for mid, group in pd.read_parquet(ARGS.test).groupby('molecule_id', sort=True):
        rows = list(group.itertuples())
        specs = []
        for row in rows:
            mz = np.asarray(row.ms2_mzs, np.float32)
            intensity = np.asarray(row.ms2_normalized_intensities, np.float32)
            keep = mz <= float(row.precursor_mz)+2
            mz, intensity = mz[keep], intensity[keep]
            if len(intensity) and intensity.max()>0:
                intensity = intensity/intensity.max()
            specs.append((mz,intensity))
        mass = E.pv.neutral_mass(group.precursor_mz.to_numpy(dtype=np.float64), group.adduct.astype(str).values)
        mass = mass[np.isfinite(mass)]
        if len(mass):
            queries.append((str(mid), specs, group.precursor_mz.to_numpy(dtype=np.float64),
                            np.where(group.ionization_mode.astype(str).eq('positive'),1.,-1.), float(np.median(mass))))
    return library, indices, queries[:ARGS.limit]

def run(job):
    if job is None:
        return
    mid, specs, precs, pol, target = job
    set_num_threads(1)
    if ARGS.mode.startswith('channels'):
        values = E.molecule_channels(L, I, specs, precs, pol, target)
        return mid, values
    queries = [E.clean(*s) for s in specs]
    queries = [q for q in queries if len(q[0])]
    stats = dict(different=0,elements=0,max_abs=0.,top_differences=0,numba_seconds=0.,rust_seconds=0.)
    for name in ('all','pos','neg'):
        x = I[name]
        lo,hi=np.searchsorted(x['rep_nm'],[target-E.CFG.ANALOG_WIN,target+E.CFG.ANALOG_WIN],side='left')
        hi=np.searchsorted(x['rep_nm'],target+E.CFG.ANALOG_WIN,side='right')
        shift=(target-x['rep_nm'][lo:hi]).astype(np.float32)
        args=(lo,hi,x['roff'],x['rmz'],x['rit'],E.CFG.MZ_TOL,shift,x['SB'],x['maxlen'])
        combined = [np.zeros(hi-lo,np.float32) for _ in range(2)]
        for q in queries:
            for i, fun in enumerate((af.search_shift_pre2,eng2_ana.search_shift_pre2)):
                if ARGS.mode == ('rust' if i==0 else 'numba'):
                    continue
                t=perf_counter()
                a=fun(*q,*args,*((x['prepared'],) if i else ()))
                stats['numba_seconds' if i==0 else 'rust_seconds']+=perf_counter()-t
                combined[i]=np.maximum(combined[i],a)
                if i==0:
                    numba=a
                elif ARGS.mode=='compare':
                    stats['different']+=np.count_nonzero(numba.view('u4')!=a.view('u4'))
                    stats['elements']+=len(a)
                    stats['max_abs']=max(stats['max_abs'],float(np.max(abs(numba-a),initial=0.)))
            if ARGS.mode=='compare':
                if not np.array_equal(numba,a) and np.array_equal(numba.view('u4'),a.view('u4')):
                    raise AssertionError('non-finite discrepancy')
        if ARGS.mode=='compare':
            p=x['rep_p'][lo:hi]
            stats['top_differences']+=E.top_analogs(p,combined[0])!=E.top_analogs(p,combined[1])
    return stats

if __name__=='__main__':
    L, I, jobs = setup()
    print('prepared', len(jobs),'positive',sum(np.any(j[3]>0) for j in jobs),
          'negative',sum(np.any(j[3]<0) for j in jobs),'multi',sum(len(j[1])>1 for j in jobs),flush=True)
    if ARGS.mode == 'channels_rust':
        af.install(E,kernel=eng2_ana.search_shift_pre2,prepare=eng2_ana.prepare)
    elif ARGS.mode == 'channels_numba':
        af.install(E)
    t=perf_counter()
    if ARGS.workers>1:
        with mp.get_context('fork').Pool(ARGS.workers) as workers:
            out=workers.map(run,jobs,chunksize=1)
    else:
        out=list(map(run,jobs))
    elapsed=perf_counter()-t
    if ARGS.output:
        with open(ARGS.output,'wb') as f:
            pickle.dump(out,f)
    stats={'mode':ARGS.mode,'workers':ARGS.workers,'seconds':elapsed}
    if not ARGS.mode.startswith('channels'):
        for name in out[0]:
            stats[name]=float((max if name=='max_abs' else sum)(x[name] for x in out))
    print(json.dumps(stats),flush=True)
