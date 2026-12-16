"""Spectrum preprocessing and library-search similarities shared by training, evaluation and inference.

Kept free of RDKit so the inference notebook only needs numpy, scipy, pandas, pyarrow and torch.
"""
import numpy as np, pyarrow as pa, pyarrow.compute as pc, scipy.sparse as sp

MAX_MZ, MIN_INT, TOP_K, ABOVE_PREC = 1500.0, 0.001, 200, 2.0
BIN_WIDTH = 0.02
OFFSETS = (0.0, BIN_WIDTH / 2)
SIMS = ('cos', 'ent', 'ent_m3')


def top_peaks(mzs: pa.ChunkedArray, ints: pa.ChunkedArray, precursor_mz: np.ndarray, top_k=TOP_K):
    """List columns -> (indptr, mz, intensity): drop weak peaks and peaks above precursor + 2 Da (as in the
    test set), keep the top_k most intense per spectrum, sorted by m/z."""
    mzs, ints = mzs.combine_chunks(), ints.combine_chunks()
    lens = pc.list_value_length(mzs).fill_null(0).to_numpy()
    row = np.repeat(np.arange(len(lens)), lens)
    mz = pc.list_flatten(mzs).to_numpy()
    it = pc.list_flatten(ints).to_numpy()
    keep = (it >= MIN_INT) & (mz > 0) & (mz < MAX_MZ) & (mz <= precursor_mz[row] + ABOVE_PREC)
    row, mz, it = row[keep], mz[keep], it[keep]
    order = np.lexsort((-it, row))
    row, mz, it = row[order], mz[order], it[order]
    start = np.r_[0, np.cumsum(np.bincount(row, minlength=len(lens)))[:-1]]
    keep = (np.arange(len(row)) - start[row]) < top_k
    row, mz, it = row[keep], mz[keep], it[keep]
    order = np.lexsort((mz, row))
    row, mz, it = row[order], mz[order], it[order]
    indptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(lens)))]
    return indptr, mz.astype(np.float32), it.astype(np.float32)


def entropy_weight(m):
    """Normalize rows to sum 1 and apply the low-entropy intensity weighting of Li et al. (2021)."""
    m = sp.diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1e-12)) @ m
    row = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    s = np.zeros(m.shape[0])
    np.add.at(s, row, -m.data * np.log(np.maximum(m.data, 1e-300)))
    w = np.where(s < 3, 0.25 + 0.25 * s, 1.0)
    m.data = m.data ** w[row]
    return sp.diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1e-12)) @ m


class SpectrumMatrix:
    """Binned spectra at two bin offsets, prepared for cosine (L2, sqrt) and entropy (sum 1, weighted)."""

    def __init__(self, peaks, floor):
        self.indptr, self.mz, self.it = peaks['indptr'], peaks['mz'], peaks['intensity']
        self.floor = floor
        self.ncol = int(MAX_MZ / BIN_WIDTH) + 2

    def build(self, rows):
        starts, lens = self.indptr[rows], self.indptr[rows + 1] - self.indptr[rows]
        pos = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        r = np.repeat(np.arange(len(rows)), lens)
        mz, it = self.mz[pos], self.it[pos].astype(np.float64)
        k = it >= self.floor
        r, mz, it = r[k], mz[k], it[k]
        out = {'cos': [], 'ent': []}
        for offset in OFFSETS:
            m = sp.csr_matrix((it, (r, ((mz + offset) / BIN_WIDTH).astype(np.int64))), shape=(len(rows), self.ncol))
            c = m.sqrt()
            norm = np.sqrt(np.asarray(c.multiply(c).sum(1)).ravel())
            out['cos'].append(sp.diags(1 / np.maximum(norm, 1e-12)) @ c)
            out['ent'].append(entropy_weight(m))
        return out


def entropy_sim(q, L):
    """Entropy similarity and matched-bin count of one query row (dense) against CSR rows L."""
    qv = q[L.indices]
    match = qv > 0
    a, b = qv[match], L.data[match]
    h = (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
    row = np.repeat(np.arange(L.shape[0]), np.diff(L.indptr))[match]
    sim, cnt = np.zeros(L.shape[0]), np.zeros(L.shape[0], int)
    np.add.at(sim, row, h / np.log(4))
    np.add.at(cnt, row, 1)
    return sim, cnt


def library_scores(q, lib, lo, hi):
    """Best similarity of each library row in [lo, hi) against any query spectrum, per similarity type."""
    best = {s: np.zeros(hi - lo) for s in SIMS}
    for o in range(len(OFFSETS)):
        cos = (q['cos'][o] @ lib['cos'][o][lo:hi].T).toarray().max(0)
        best['cos'] = np.maximum(best['cos'], cos)
        L = lib['ent'][o][lo:hi]
        Q = q['ent'][o]
        for i in range(Q.shape[0]):
            ent, cnt = entropy_sim(Q[i].toarray().ravel(), L)
            best['ent'] = np.maximum(best['ent'], ent)
            best['ent_m3'] = np.maximum(best['ent_m3'], np.where(cnt >= 3, ent, 0.0))
    return best
