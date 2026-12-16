"""(11-24 user "做一个notebook只保存vllm缓存？" -> "3 同意") T4 compile-cache builder: the e2e v6b-nott + mix5 smoke notebook (kaggle_tt/nb_e2e_mix5add_smoke:
every vLLM start of the pipeline with the production arguments: 12-layer vote, mix5 vote, mix4 sampling, 12-layer score_only, on both GPUs) with
  1 SMOKE_N 10 -> 1 molecule (only the engine starts matter),
  2 first cell: VLLM_CACHE_ROOT / TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR under /kaggle/working/compile_cache (inherited by every subprocess),
  3 last cell: the cache directory packed into /kaggle/working/compile_cache.tgz + the vLLM compile lines of every log (cache hits / compile seconds).
The output becomes a dataset; later notebooks copy it to a writable place and point the same three variables at it (torch.compile 40-45 s per
engine start -> cache load). Own slug casmi26-vllm-cache; nothing is submitted.
  python ms2smiles/make_nb_vllm_cache.py OUT_DIR"""
import json, os, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; SRC = f'{K}/nb_e2e_mix5add_smoke'; SLUG = 'casmi26-vllm-cache'
out = sys.argv[1]
nb = json.load(open(f'{SRC}/casmi26-e2e-v6-smoke.ipynb')); meta = json.load(open(f'{SRC}/kernel-metadata.json'))
src = lambda i: ''.join(nb['cells'][i]['source'])
c3 = src(3); assert c3.count('SMOKE_N = 10') == 1; nb['cells'][3]['source'] = c3.replace('SMOKE_N = 10', 'SMOKE_N = 1')
ENV = ("import os as _o0\n_CC = '/kaggle/working/compile_cache'   # (vllm-cache) every compile / autotune cache of the vLLM subprocesses lands here\n"
       "for _k, _d in (('VLLM_CACHE_ROOT', 'vllm'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')):\n"
       "    _o0.makedirs(f'{_CC}/{_d}', exist_ok=True); _o0.environ[_k] = f'{_CC}/{_d}'\n"
       "print('compile caches ->', _CC, flush=True)\n")
nb['cells'][1]['source'] = ENV + src(1)
PACK = r"""# (vllm-cache) pack the caches and show what every vLLM start did (compile seconds / cache loads)
import glob, os, re, subprocess, tarfile
_CC = '/kaggle/working/compile_cache'
for _d in sorted(os.listdir(_CC)):
    _n = sum(len(f) for _, _, f in os.walk(f'{_CC}/{_d}')); _b = sum(os.path.getsize(os.path.join(r, x)) for r, _, f in os.walk(f'{_CC}/{_d}') for x in f)
    print(f'{_d}: {_n} files, {_b / 1e6:.1f} MB', flush=True)
with tarfile.open('/kaggle/working/compile_cache.tgz', 'w:gz') as _t: _t.add(_CC, arcname='compile_cache')
print('compile_cache.tgz', round(os.path.getsize('/kaggle/working/compile_cache.tgz') / 1e6, 1), 'MB', flush=True)
for _f in sorted(glob.glob('/kaggle/working/e2e*/*.log')):
    _l = [x for x in open(_f, errors='replace').read().splitlines() if re.search(r'torch.compile|compiled graph|from the cache|Compiling a graph|init engine', x)]
    if _l: print('---', _f); print('\n'.join(x[-170:] for x in _l[:6]), flush=True)
"""
nb['cells'].append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': PACK})
H = src(0).split('\n')
H[0] = '# CASMI 2026 · vLLM 编译缓存生成（不提交）：e2e v6b-nott + mix5 冒烟流程只跑 1 个分子，打包 torch.compile / inductor / Triton 缓存'
nb['cells'][0]['source'] = '\n'.join(H[:1] + ['', '- 用途：各模型按正式参数各启动一次 vLLM，生成 T4 上的编译缓存；输出 compile_cache.tgz 做成数据集，之后的提交载入它，省掉每次启动约 40–45 s 的 torch.compile。', '- 与 e2e +mix5 冒烟版的差别：冒烟分子 10 → 1；第 1 格开头把三个缓存目录指向 /kaggle/working/compile_cache；末尾加打包格。', ''] + H[1:])
meta.update(id=f'wuliaokaola/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb'); meta.pop('id_no', None)
os.makedirs(out, exist_ok=True); json.dump(nb, open(f'{out}/{SLUG}.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(''.join(c['source']), f'c{i}', 'exec')
print('built', out, SLUG, os.path.getsize(f'{out}/{SLUG}.ipynb'))
