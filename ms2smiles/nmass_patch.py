"""(12-02 user "1": SUBMISSION.md next-submission item) Neutral-mass guard for infer_e2e.molecule_prompts: when the neutral masses of the CHOSEN
spectra spread over more than 10 ppm (mislabelled / mixed adducts: A0372 480.345 / 479.34 -> median 479.842), use the median of the largest 10-ppm
cluster over ALL the molecule's spectra (ties: a cluster holding [M+H]+ / [M-H]-, then the smaller spread; nmass_check.py clus) instead of the median of
the chosen ones. Molecules whose chosen masses agree keep the old value byte for byte. patch(src) -> src (local and embedded infer_e2e.py)."""


def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)


OLD = "    nm = float(np.nanmedian(meta.nmass.values[chosen]))\n"
NEW = """    nm = float(np.nanmedian(meta.nmass.values[chosen]))
    _v = meta.nmass.values[chosen]; _v = _v[np.isfinite(_v)]
    if len(_v) > 1 and (_v.max() - _v.min()) / _v.min() * 1e6 > 10.0:   # (12-02 nmass_patch) chosen spectra disagree -> largest 10-ppm cluster over all
        _a = np.asarray(meta.nmass.values[rows], float); _d = np.asarray(meta.adduct.values[rows]); _k = np.isfinite(_a); _a, _d = _a[_k], _d[_k]; _best = None
        for _c in _a:
            _mem = np.abs(_a - _c) / _c * 1e6 <= 10.0; _key = (int(_mem.sum()), any(x in ('[M+H]+', '[M-H]-') for x in _d[_mem]), -float(np.ptp(_a[_mem])))
            if _best is None or _key > _best[0]: _best = (_key, float(np.median(_a[_mem])))
        nm = _best[1]
"""


def patch(src):
    return rep(src, OLD, NEW)


if __name__ == '__main__':
    import sys
    out = patch(open(sys.argv[1]).read()); open(sys.argv[2], 'w').write(out); print('patched ->', sys.argv[2])
