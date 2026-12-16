"""(12-07 midx goal, midx-opt H; local check: 40 molecules analog lists identical, 26.2 -> 19.0 s on 4 cores) Engine 2 analog search without per-call allocation and with entropies hoisted: SA once per query,
SB once per representative (same loop code), merge buffers allocated once per chunk. Must reproduce pv.search_shift_pre exactly."""
import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True)
def _ent(p):
    S = 0.0
    for x in range(len(p)):
        if p[x] > 0: S -= p[x] * np.log(p[x])
    return S


@njit(cache=True, fastmath=True)
def rep_entropy(roff, rit):   # serial: it runs in the parent before the fork pool (parallel numba there = OpenMP, fork unsafe)
    n = len(roff) - 1; out = np.zeros(n, np.float64)
    for k in range(n):
        out[k] = _ent(rit[roff[k]:roff[k + 1]])
    return out


@njit(cache=True, fastmath=True)
def _esim(qmz, qp, SA, cmz, cp, SB, tol, buf):
    i = 0; j = 0; n = len(qmz); m = len(cmz)
    SAB = 0.0; tot = 0.0; b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol: buf[b] = qp[i]; i += 1; b += 1
        elif d > tol: buf[b] = cp[j]; j += 1; b += 1
        else: buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1
    while i < n: buf[b] = qp[i]; i += 1; b += 1
    while j < m: buf[b] = cp[j]; j += 1; b += 1
    for x in range(b): tot += buf[x]
    if tot <= 0: return 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0: SAB -= v * np.log(v)
    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)


@njit(cache=True, fastmath=True, parallel=True)
def search_shift_pre2(qmz, qp, lo, hi, roff, rmz, rit, tol, shift, SB, maxlen):
    nk = hi - lo; out = np.zeros(nk, np.float32); SA = _ent(qp); CH = 256; nch = (nk + CH - 1) // CH
    for t in prange(nch):
        buf = np.empty(len(qmz) + maxlen, np.float64); sm = np.empty(maxlen, np.float32)
        for k in range(t * CH, min(nk, (t + 1) * CH)):
            a = roff[lo + k]; b = roff[lo + k + 1]
            if b <= a: continue
            cmz = rmz[a:b]; cp = rit[a:b]; sb = SB[lo + k]
            x = _esim(qmz, qp, SA, cmz, cp, sb, tol, buf)
            sh = shift[k]
            if not (sh > -0.001 and sh < 0.001):
                for i in range(b - a): sm[i] = cmz[i] + sh
                y = _esim(qmz, qp, SA, sm[:b - a], cp, sb, tol, buf)
                if not (x > y): x = y
            out[k] = x
    return out


def install(E, kernel=None, prepare=None):
    """Replace E.analog_search; representatives get 'SB' / 'maxlen' lazily (computed once per index)."""
    if kernel is None:
        kernel = search_shift_pre2

    def prepare_index(R):
        if prepare is not None:
            R["_eng2_rs_prepared"] = prepare(R["roff"], R["rit"])

    def analog_search(R, Q, target):
        lo = np.searchsorted(R["rep_nm"], target - E.CFG.ANALOG_WIN, "left")
        hi = np.searchsorted(R["rep_nm"], target + E.CFG.ANALOG_WIN, "right")
        asim = np.zeros(hi - lo, np.float32)
        if hi > lo and Q:
            if "SB" not in R:
                R["SB"] = rep_entropy(R["roff"], R["rit"]); R["maxlen"] = int(np.diff(R["roff"]).max()) if len(R["roff"]) > 1 else 1
            shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
            if prepare is not None and "_eng2_rs_prepared" not in R:
                prepare_index(R)
            extra = (R["_eng2_rs_prepared"],) if prepare is not None else ()
            for qm, qp in Q:
                asim = np.maximum(asim, kernel(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], E.CFG.MZ_TOL, shift, R["SB"], R["maxlen"], *extra))
        return R["rep_p"][lo:hi], asim
    E.analog_search = analog_search
    _bi = E.build_index
    def build_index(L):   # representatives' entropies once, in the parent (fork workers inherit them)
        I = _bi(L)
        for n in ("all", "pos", "neg"):
            R = I[n]; R["SB"] = rep_entropy(R["roff"], R["rit"]); R["maxlen"] = int(np.diff(R["roff"]).max()) if len(R["roff"]) > 1 else 1
            prepare_index(R)
        return I
    E.build_index = build_index


if __name__ == '__main__':   # wrapper: python midx_eng2_anafast.py <eng2_fast.py args...>; env ENG2_REAL = the dataset's eng2_fast.py
    import os, runpy, sys
    sys.path.insert(0, sys.argv[1]); import casmi_engine as _E; install(_E); print('ENG2 analog fast kernel installed', flush=True)
    real = os.environ['ENG2_REAL']; sys.argv = [real] + sys.argv[1:]
    runpy.run_path(real, run_name='__main__')
