"""PubChem channel (cell 34) with precomputed fingerprints (user 11-12 16:45 "自动推进"; T4: cell 34 holds all 4 CPUs > 20 min).
probe_core2.probe_one parses EVERY structure of the +-10 ppm PubChem-tier window and computes ECFP4 (pass 1), then the full raw
fingerprint of the top PC_N1 (pass 2). The popularity-prior dataset ships the tier's fingerprints (fingerprints-*.bin, 69 GB, 'public'
view = raw_fingerprint(smiles)[fp_bits], 10,226 bits; checked: 300 random rows bit-identical for pass 1 and pass 2). This patch makes the
final probe_one read the window's tier rows (contiguous: the tier is mass-sorted) from there; delta / growth supplement rows and
any row the index marks invalid are computed live as before. Outputs must stay byte-identical (verified by pc_fast_check.sh).
  python pc_fast_patch.py probe_core2.py probe_core2_fast.py"""
import sys

src = open(sys.argv[1]).read()

PASS1 = """    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
"""
PASS1_NEW = """    _pre = _fast_tier_rows(float(target), n)     # (positions in smis, packed public fingerprints, status) for the tier part
    _live = np.ones(n, bool)
    if _pre is not None:
        _pos, _pk, _st = _pre
        for _c in range(0, len(_pos), 4096):
            _u = np.unpackbits(_pk[_c:_c + 4096], axis=1, count=len(_W['bits']))
            _ok = _st[_c:_c + 4096] == 0
            _p = _pos[_c:_c + 4096]
            E[_p[_ok]] = _u[_ok][:, _W['sel_e']]; ok[_p[_ok]] = True
        _live[_pos[_st == 0]] = False
        _W['_pre_row'] = {int(p): j for j, p in enumerate(_pos)}; _W['_pre_pk'] = _pk; _W['_pre_st'] = _st
    else:
        _W['_pre_row'] = {}
    for i, s in enumerate(smis):
        if not _live[i]:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
"""
PASS2 = """    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
"""
PASS2_NEW = """    for i in top1:
        _j = _W['_pre_row'].get(int(i))
        if _j is not None and _W['_pre_st'][_j] == 0:
            fz.append(float(np.unpackbits(_W['_pre_pk'][_j], count=len(bits)).astype(np.float32) @ z)); idx.append(int(i))
            continue
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
"""
HELPER = '''

# ---- precomputed tier fingerprints (pc_fast_patch.py, 11-12) ----
def _fast_tier_rows(target, n):
    """The tier store comes first in _window_bundle: its rows a..b are smis[0:b-a]. Returns (positions, packed public fps, status)."""
    if '_fpi' not in _W:
        import glob as _g, sys as _s
        _d = os.environ.get('PC_FP_DIR') or (_POP_DIR if _POP_DIR and os.path.isfile(os.path.join(_POP_DIR, 'INDEX.json')) else None)
        if not _d or not os.path.isfile(os.path.join(_d, 'INDEX.json')):
            _W['_fpi'] = None
        else:
            _s.path.insert(0, _d)
            from fingerprint_index import FingerprintIndex
            _W['_fpi'] = FingerprintIndex(_d, cache_parts=8)
            assert _W['_fpi'].spec['rows'] == len(_W['pc_stores'][0]['mass']), 'fingerprint rows != tier rows'
            print('[pc_fast] precomputed tier fingerprints:', _d, flush=True)
    fpi = _W['_fpi']
    if fpi is None:
        return None
    base = _W['pc_stores'][0]; tol = target * PPM * 1e-6
    a = int(np.searchsorted(base['mass'], target - tol, 'left')); b = int(np.searchsorted(base['mass'], target + tol, 'right'))
    assert b - a == _W['last_window_counts'].get(base['name'], 0) and b - a <= n, 'tier window mismatch'
    if b <= a:
        return None
    pk, _form, st = fpi.get(np.arange(a, b, dtype=np.int64), view='public')
    return np.arange(b - a), pk, st
'''
i1 = src.rfind(PASS1); i2 = src.rfind(PASS2)
assert i1 > 0 and i2 > i1, (i1, i2)
out = src[:i1] + PASS1_NEW + src[i1 + len(PASS1):i2] + PASS2_NEW + src[i2 + len(PASS2):] + HELPER
open(sys.argv[2], 'w').write(out)
print('patched', sys.argv[2], len(src), '->', len(out))
