"""(12-11 user "把两边的缓存目录统一 / 先在本地做，不用冒烟") fusion: use the SAME vLLM compile cache location as e2e-alone, so the cache captured on
Kaggle by the e2e-alone notebook (casmi26-vllm-compile-cache/compile_cache_e2e.tgz, members root/.cache/vllm/...) hits in the fusion too.
Root cause of the misses (12-11): vLLM's compile key (config_hash) includes its env factors, and VLLM_XLA_CACHE_PATH defaults to
$VLLM_CACHE_ROOT/xla_cache. The fusion set VLLM_CACHE_ROOT / TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR to /tmp/compile_cache/*, e2e-alone
keeps the defaults (/root/.cache/vllm) -> different keys although every engine's printed config is identical (6/6 engines checked:
AWS fusion full_m0531vt2 vs Kaggle e2e-alone r18r-lp v2 logs) and code_hash / compiler_hash are equal.
Change (cell 3, inside its b85+lzma pinned source): the 11-25 block that extracted compile_cache.tgz into /tmp and set the three env vars is
replaced by extracting compile_cache_e2e.tgz into / (root/.cache/vllm only) with NO env override -> defaults = e2e-alone. A missing tarball
prints 'COMPILE CACHE MISSING' (fresh compile, as before). Nothing else changes. Anchor counts asserted.
  python ms2smiles/patch_nb_fusion_ccache.py IN_DIR OUT_DIR NEW_SLUG"""
import base64, json, lzma, os, re, sys

OLD = """# (11-25) vLLM / inductor / Triton compile cache built on T4 by casmi26-vllm-cache (torch.compile ~40 s per engine start -> cache load)
try:
    import glob as _gcc, os as _occ, tarfile as _tcc, time as _ttc
    _t0c = _ttc.time(); _ccz = _gcc.glob('/kaggle/input/**/compile_cache.tgz', recursive=True)
    assert len(_ccz) == 1, _ccz
    with _tcc.open(_ccz[0]) as _tf: _tf.extractall('/tmp')
    for _kc, _dc in (('VLLM_CACHE_ROOT', 'vllm'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')):
        _occ.makedirs(f'/tmp/compile_cache/{_dc}', exist_ok=True); _occ.environ[_kc] = f'/tmp/compile_cache/{_dc}'
    print('compile cache:', _ccz[0], '-> /tmp/compile_cache', {_dc: sum(len(f) for _, _, f in _occ.walk(f'/tmp/compile_cache/{_dc}')) for _dc in ('vllm', 'inductor', 'triton')}, f'({_ttc.time() - _t0c:.0f}s)', flush=True)
except Exception as _ec:
    print('compile cache: NOT used:', repr(_ec), flush=True)
"""
NEW = """# (12-11 patch_nb_fusion_ccache.py) vLLM compile cache in the DEFAULT location (/root/.cache/vllm), same as e2e-alone: the cache key includes
# VLLM_XLA_CACHE_PATH (= $VLLM_CACHE_ROOT/xla_cache), so the old /tmp/compile_cache root never matched. No env override here.
import glob as _ccg, tarfile as _cct, time as _ttc
_t0c = _ttc.time(); _ccf = sorted(_ccg.glob('/kaggle/input/**/casmi26-vllm-compile-cache/compile_cache_e2e.tgz', recursive=True))
try:
    with _cct.open(_ccf[0]) as _cc: _ccm = [m for m in _cc.getmembers() if m.name.startswith('root/.cache/vllm/')]; _cc.extractall('/', members=_ccm)
    print(f'COMPILE CACHE EXTRACTED {len(_ccm)} files from {_ccf[0]} ({_ttc.time() - _t0c:.0f}s)', flush=True)
except Exception as _e:
    print(f'COMPILE CACHE MISSING ({_ccf} {_e!r:.200}): engines compile fresh | mounted: {_ccg.glob("/kaggle/input/**/casmi26-vllm-compile-cache/*", recursive=True)}', flush=True)
"""
DONE = []


def walk(t):
    if OLD in t:
        assert t.count(OLD) == 1; DONE.append(1); return t.replace(OLD, NEW)
    def b85(m):
        code = lzma.decompress(base64.b85decode(m.group(2))).decode(); n = walk(code)
        return m.group(0) if n == code else m.group(1) + base64.b85encode(lzma.compress(n.encode())).decode() + m.group(3)
    return re.sub(r"(b85decode\(')([^']{1000,})(')", b85, t)


if __name__ == '__main__':
    src, out, slug = sys.argv[1:4]
    md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))
    for j, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); n = walk(s)
        if n != s: compile(n, f'cell{j}', 'exec'); c['source'] = n; print('patched cell', j)
    assert len(DONE) == 1, f'blocks patched {len(DONE)}'
    for c in nb['cells']:
        if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
    CS = 'wuliaokaola/casmi26-vllm-compile-cache'
    ds = md['dataset_sources'] + ([] if CS in md['dataset_sources'] else [CS])
    code = slug.split('/')[-1] + '.ipynb'
    md2 = dict(md, id=slug, title=slug.split('/')[-1], code_file=code, dataset_sources=ds)
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(f'{out}/{code}', 'w'), ensure_ascii=False, indent=1); json.dump(md2, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
    print('built', out, slug, '| cache dataset already attached:', CS in md['dataset_sources'])
