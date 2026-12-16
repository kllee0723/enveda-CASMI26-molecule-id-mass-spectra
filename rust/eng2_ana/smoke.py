"""Exercise edge behavior and parent-call-then-fork semantics."""
import multiprocessing as mp
import os
import sys

import numpy as np

import eng2_ana

def check():
    mz=np.array([100.,120.],np.float32)
    p=np.array([.5,.5],np.float32)
    offsets=np.array([0,0,2,4],np.int64)
    m=np.array([99.,119.,100.,120.],np.float32)
    intensity=np.array([.5,.5,0.,0.],np.float32)
    shift=np.array([0.,1.,.0009],np.float32)
    entropy=np.array([0.,np.log(2),0.],np.float64)
    args=(mz,p,0,3,offsets,m,intensity,.01,shift,entropy,2)
    expected=np.array([0.,1.,.5],np.float32)
    result=eng2_ana.search_shift_pre2(*args)
    assert np.array_equal(result,expected),result
    prepared=eng2_ana.prepare(offsets,intensity)
    assert np.array_equal(eng2_ana.search_shift_pre2(*args,prepared), expected)
    zeros=np.zeros(2,np.float32)
    assert eng2_ana.search_shift_pre2(mz,zeros,2,3,offsets,m,intensity,.01,shift[2:],entropy,2)[0]==0

    size=1024
    many_offsets=np.arange(size+1,dtype=np.int64)*2
    many_m=np.tile(mz,size)
    many_p=np.tile(p,size)
    many_entropy=np.tile(np.log(2),size)
    many_shift=np.zeros(size,np.float32)
    result=eng2_ana.search_shift_pre2(mz,p,0,size,many_offsets,many_m,many_p,.01,many_shift,many_entropy,2)
    assert np.array_equal(result,np.ones(size,np.float32)), result
    return os.getpid()

def child(queue):
    queue.put(check())

if __name__=='__main__':
    parent=check()
    ctx=mp.get_context('fork')
    queue=ctx.Queue()
    workers=[ctx.Process(target=child,args=(queue,)) for _ in range(3)]
    for w in workers:
        w.start()
    results=[queue.get(timeout=10) for _ in workers]
    for w in workers:
        w.join(timeout=10)
        assert w.exitcode==0, (w.pid,w.exitcode)
    assert set(results)=={w.pid for w in workers} and parent not in results
    print(f'boundary and parent/fork OK, threads={eng2_ana.thread_count()}')
