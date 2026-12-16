"""Runtime shim, loaded via PYTHONPATH, that keeps build_np.py's big np.isin call
under the 12 GB RSS budget.  The build_np.py file itself is not modified.

np.isin(hc, want) with hc = 200,000,000 uint64 allocates large temporaries.
`want` has ~154k entries, so the result can be computed in chunks with an
identical boolean result.
"""
import numpy as np

_orig_isin = np.isin


def _chunked_isin(element, test_elements, assume_unique=False, invert=False, **kw):
    el = np.asarray(element)
    te = np.asarray(test_elements)
    if el.ndim == 1 and el.size > 20_000_000 and te.size < 5_000_000:
        out = np.empty(el.size, dtype=bool)
        step = 20_000_000
        for a in range(0, el.size, step):
            out[a:a + step] = _orig_isin(el[a:a + step], te, assume_unique=assume_unique,
                                         invert=invert)
        return out
    return _orig_isin(element, test_elements, assume_unique=assume_unique, invert=invert, **kw)


np.isin = _chunked_isin
