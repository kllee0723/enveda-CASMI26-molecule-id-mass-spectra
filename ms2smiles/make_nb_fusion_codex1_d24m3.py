"""(12-07 user "换d24m3" + "尽可能优化，9小时不是目标") fusion codex1-d24m3 = codex1-fast (CODEX1 v2 0.556 + fast2 midx speed-ups,
make_nb_fusion_codex1_fast.py) with the e2e driver replaced by the WHOLE e2e-alone d24m3 notebook (kaggle_tt/nb_e2e_d24m3, LB 0.528: dreams24 main
+ mix4 / cont2 top-ups x0.5, share 12.5, votes / log P of 4 models, GLACIER 1.5, FPNet, DB, library overlay) converted into run_e2e18.py the same way
make_nb_fusion_v6b.py converted v6b:
  - cells 1-6 joined; TEST from E2E18_TEST; FAST_STOP False; outputs /kaggle/working/e2e -> /kaggle/working/e2e18 (submission + shard*.all.jsonl read by
    the wlock fusion cell); train.parquet from the competition dir (the smoke test file is a subset elsewhere)
  - the driver sees only GPU 1 (N_GPU = 1, every molecule in one shard); every child process on E2E18_GPU, GLACIER shard 0 on GPU 0 once midx is done
    (_late_gpu, midx_done marker written by the fusion cell)
  - CPU affinity {2, 3} as in 0.556
FIRST VERSION for timing (scheduling is decided after the per-stage profile, user 12-07). midx, the wlock fusion cell: unchanged.
  --e2e_2gpu[=MEM] (12-07 scheduling: GPU 0 sits at 3 % during midx): the driver sees GPUs 0 and 1 (N_GPU = 2, two shards as in
  e2e-alone), the shard loops keep CUDA_VISIBLE_DEVICES = str(k), vLLM on GPU 0 gets --gpu_mem MEM (default 0.35 since the 12-07 session test: midx ICE /
  GLACIER hold ~7 GB of GPU 0 for ~40 min at 400; infer_e2e waits <= 1200 s for gpu_mem x total + 0.3 GiB free before starting vLLM), GPU 1 keeps 0.85; single-GPU steps stay on GPU 1, GLACIER shard 0 on GPU 0 after midx as before.
  python ms2smiles/make_nb_fusion_codex1_d24m3.py OUT_DIR [--slug=KERNEL] [--e2e_smoke] [--e2e=nb_e2e_d24m3polint (default, 12-07) | nb_e2e_d24m3]   (--e2e_smoke: the commit run also starts e2e on its 12 molecules)"""
import ast, base64, glob, json, lzma, os, re, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
KS = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--slug=')), 'casmi26-fusion-codex1-d24m3'); SMOKE = '--e2e_smoke' in sys.argv
TWO = next((x.split('=', 1)[1] if '=' in x else '0.35' for x in sys.argv if x.startswith('--e2e_2gpu')), None)
BASE = f'{K}/nb_fusion_codex1_d24m3_dev'   # codex1-fast + d24m3 datasets (make_nb_fusion_codex1_fast.py --d24m3_deps)
nb = json.load(open(glob.glob(f'{BASE}/*.ipynb')[0])); meta = json.load(open(f'{BASE}/kernel-metadata.json'))
E2E = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--e2e=')), 'nb_e2e_d24m3polint')   # (12-07 polint LB 0.536 > d24m3 0.528; user "d24m3polint 也一起更新")
e = json.load(open(f'{K}/{E2E}/casmi26-e2e-v4.ipynb')); print('e2e base', E2E)


def rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:120]); return s.replace(old, new)


# ── d24m3 notebook -> one background script ──
code = '\n\n'.join(''.join(e['cells'][i]['source']) for i in range(1, 7))
code = rep(code, "TEST = [p for p in glob.glob('/kaggle/input/**/test.parquet', recursive=True)", "TEST = os.environ.get('E2E18_TEST') or [p for p in glob.glob('/kaggle/input/**/test.parquet', recursive=True)")
code = rep(code, "FAST_STOP = False   # (12-03) SMOKE build: the commit run executes on the smoke molecules", "FAST_STOP = False   # (fusion) started only when the fusion notebook wants it")
code = code.replace('/kaggle/working/submission.csv', '/kaggle/working/e2e18/submission.csv').replace('/kaggle/working/e2e/', '/kaggle/working/e2e18/')
code = code.replace("'/kaggle/working/e2e'", "'/kaggle/working/e2e18'").replace('/tmp/e2e_site', '/tmp/e2e18_site').replace('/tmp/fp_', '/tmp/e2e18_fp_')
code = rep(code, "os.path.dirname(TEST), 'train.parquet'", "E2E18_COMP, 'train.parquet'", 2)
assert '/kaggle/working/e2e/' not in code and "'/kaggle/working/submission.csv'" not in code and "'/kaggle/working/e2e'" not in code
n_gl = code.count("'CUDA_VISIBLE_DEVICES': str(min(_k, N_GPU - 1))"); assert n_gl >= 1, n_gl
code = code.replace("'CUDA_VISIBLE_DEVICES': str(min(_k, N_GPU - 1))", "'CUDA_VISIBLE_DEVICES': (_late_gpu() if _k == 0 else os.environ['E2E18_GPU'])")
if TWO:   # (12-07 --e2e_2gpu) vLLM memory share per shard GPU; the shard loops keep str(k)
    nv = code.count("'--engine', 'vllm'"); assert nv == 6, nv
    code = code.replace("'--engine', 'vllm'", "'--engine', 'vllm', '--gpu_mem', E2E18_MEM(k)")
    # (12-07 session test) midx ICE/GLACIER hold ~7 GB of GPU 0 for ~40 min at 400 molecules (vLLM 0.6 failed its free-memory check):
    # infer_e2e waits (<= E2E_WAIT_FREE_S) until gpu_mem x total + 0.3 GiB is free before building the in-process engine
    _ia = "_s = open('/kaggle/working/e2e18/infer_e2e.py').read(); assert '--ce_list' in _s"
    _il = next(l for l in code.split('\n') if l.startswith(_ia)); assert code.count(_il) == 1
    _W = ("        _wf = float(os.environ.get('E2E_WAIT_FREE_S', '0') or 0)\n"
          "        if _wf > 0:   # (12-07 fusion 2-GPU) GPU 0 is shared with midx ICE/GLACIER\n"
          "            import torch as _tw\n"
          "            _need, _tw1 = args.gpu_mem * _tw.cuda.mem_get_info()[1] + 0.3 * 2 ** 30, time.time()\n"
          "            while _tw.cuda.mem_get_info()[0] < _need and time.time() - _tw1 < _wf: time.sleep(10)\n"
          "            print(f'vLLM free-memory wait {time.time() - _tw1:.0f}s (free {_tw.cuda.mem_get_info()[0] / 2 ** 30:.2f} GiB, need {_need / 2 ** 30:.2f})', flush=True)\n")
    code = code.replace(_il, _il + "\n_s = open('/kaggle/working/e2e18/infer_e2e.py').read(); _a = '        llm = LLM(model=args.model_dir'; assert _s.count(_a) == 1, _s.count(_a)\n"
                        "open('/kaggle/working/e2e18/infer_e2e.py', 'w').write(_s.replace(_a, " + repr(_W) + " + _a))   # (12-07) vLLM waits for free GPU memory")
# (12-07 user "把e2e各阶段的超时都删除，或者改成默认关闭。只在最外层加一个是否超过8.5小时的检查。超了就回退，没超就正常写文件"; SUBMISSION.md
# rule 18) every e2e stage deadline / timeout goes through E2E18_STAGE_DL (env, default off): absolute T_START + x -> _E2E18_DL(x),
# relative time.time() + x -> _E2E18_DLR(x), subprocess timeouts -> _E2E18_TO(s), STALL_S -> 1e9; off = 1e7 s away / None
_n = len(re.findall(r"T_START \+ [0-9.]+ \* (?:60|3600)", code)); assert _n == 24, _n
code = re.sub(r"T_START \+ ([0-9.]+ \* (?:60|3600))", r"_E2E18_DL(\1)", code)
_n = len(re.findall(r"time\.time\(\) \+ [0-9.]+ \* (?:60|3600)", code)); assert _n == 4, _n
code = re.sub(r"time\.time\(\) \+ ([0-9.]+ \* (?:60|3600))", r"_E2E18_DLR(\1)", code)
for _a, _b in (('timeout=1800)', 'timeout=_E2E18_TO(1800))'), ('timeout=1200)', 'timeout=_E2E18_TO(1200))'), ('q.wait(timeout=900)', 'q.wait(timeout=_E2E18_TO(900))'),
               ('STALL_S = 180  #', 'STALL_S = 180 if E2E18_STAGE_DL else 1e9  #')):
    assert code.count(_a) == 1, (_a, code.count(_a)); code = code.replace(_a, _b)
assert 'T_START + ' not in code.replace('T_START + x', ''), [m.group(0) for m in re.finditer(r'T_START \+ [^,)]{0,30}', code)][:5]
for pat in ("'CUDA_VISIBLE_DEVICES': '0'",) + (() if TWO else ("'CUDA_VISIBLE_DEVICES': str(k)",)) + ("'CUDA_VISIBLE_DEVICES': str(min(1, N_GPU - 1))",):   # children stay on the e2e GPU
    code = code.replace(pat, "'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU']")
    code = code.replace(pat.replace("'", "\\'"), "\\'CUDA_VISIBLE_DEVICES\\': os.environ[\\'E2E18_GPU\\']")
left = [m.group(0) for m in re.finditer(r"CUDA_VISIBLE_DEVICES\\?'?: [^,}]{0,50}", code) if 'E2E18_GPU' not in m.group(0) and not (TWO and m.group(0).endswith('str(k)'))]
assert not left, left
code = ("import os, glob as _g0\nos.makedirs('/kaggle/working/e2e18', exist_ok=True)\n"
        "E2E18_COMP = os.path.dirname([p for p in _g0.glob('/kaggle/input/**/test.parquet', recursive=True) if 'enveda' in p.lower()][0])   # competition dir (train.parquet)\n"
        "try:\n    os.sched_setaffinity(0, {2, 3})   # (0.556 sched) two cores for the e2e side, midx on the others\nexcept Exception as _e:\n    print('affinity not set:', _e, flush=True)\n"
        + (f"def E2E18_MEM(k):   # (12-07 --e2e_2gpu) vLLM memory share: GPU 0 is shared with midx\n    return '{TWO}' if str(k) == '0' else '0.85'\n" if TWO else '') +
        "E2E18_STAGE_DL = os.environ.get('E2E18_STAGE_DL', '0') == '1'   # (12-07 rule 18) stage deadlines / timeouts: default OFF\n"
        "def _E2E18_DL(x):   # absolute stage deadline T_START + x; off -> 1e6 s away (12-08: 1e7 overflowed poll)\n    return T_START + (x if E2E18_STAGE_DL else 1e6)\n"
        "def _E2E18_DLR(x):   # relative stage deadline now + x; off -> 1e6 s away\n    import time as _t18; return _t18.time() + (x if E2E18_STAGE_DL else 1e6)\n"
        "def _E2E18_TO(x):   # subprocess timeout; off -> None\n    return x if E2E18_STAGE_DL else None\n"
        "def _late_gpu():   # GPU 0 once midx has finished (marker from the fusion cell), else the e2e GPU\n"
        "    return '0' if os.path.exists('/kaggle/working/e2e18/midx_done') else os.environ['E2E18_GPU']\n") + code
compile(code, 'run_e2e18', 'exec')

# ── launcher (cell 2, lzma blob): swap run_e2e18.py and the e2e label; everything else (compile cache, sha checks, smoke switch) as codex1-fast ──
CI = [i for i, c in enumerate(nb['cells']) if 'run_e2e18.py' in ''.join(c['source']) or '_lz.decompress(_b64.b85decode(' in ''.join(c['source'])[:3000]]
ci = next(i for i in CI if "_lz.decompress(_b64.b85decode('" in ''.join(nb['cells'][i]['source']) and 'contract rules 3 / 7' in ''.join(nb['cells'][i]['source']))
c2 = ''.join(nb['cells'][ci]['source'])
m = re.search(r"_lz\.decompress\(_b64\.b85decode\('(.*?)'\)\)", c2, re.S); assert m and c2.count('_lz.decompress(_b64.b85decode(') == 1
L = lzma.decompress(base64.b85decode(m.group(1))).decode()
Ls = L.split('\n'); wi = [i for i, l in enumerate(Ls) if l.startswith("open('/kaggle/working/e2e18/run_e2e18.py', 'w').write(")]; assert len(wi) == 1
Ls[wi[0]] = f"open('/kaggle/working/e2e18/run_e2e18.py', 'w').write({code!r})   # (12-07) e2e = d24m3 (LB 0.528)"
L2 = '\n'.join(Ls)
if SMOKE: L2 = rep(L2, 'E2E_SMOKE = False\n', 'E2E_SMOKE = True   # (12-07 dev) e2e on the 12 commit molecules too\n')
if TWO: L2 = rep(L2, "env={**_os.environ, 'CUDA_VISIBLE_DEVICES': '1', 'E2E18_GPU': '1', 'E2E18_TEST': E2E_TEST}",
                 "env={**_os.environ, 'CUDA_VISIBLE_DEVICES': '0,1', 'E2E18_GPU': '1', 'E2E18_TEST': E2E_TEST, 'E2E_WAIT_FREE_S': '1200'}")   # (12-07 --e2e_2gpu) two shards
compile(L2, 'launcher', 'exec')
FU = [i for i, c in enumerate(nb['cells']) if 'E2E_T0 + 8.4 * 3600' in ''.join(c['source'])]; assert len(FU) == 1, FU
_fs = ''.join(nb['cells'][FU[0]]['source'])
_o1 = ("    while E2E_PROC is not None and E2E_PROC.poll() is None and _time.time() < E2E_T0 + 8.4 * 3600:\n        _time.sleep(30)\n"
       "    if E2E_PROC is not None and E2E_PROC.poll() is None:\n        E2E_PROC.kill(); print('e2e v18 killed at 8.4 h: using its latest written list', flush=True)\n")
_n1 = ("    # (12-07 rule 18) the ONLY e2e time check: not finished at 8.5 h (or driver exit != 0) -> midx-only submission, no partial e2e\n"
       "    _E2E_FALLBACK = None\n"
       "    while E2E_PROC is not None and E2E_PROC.poll() is None and _time.time() < E2E_T0 + 8.5 * 3600:\n        _time.sleep(30)\n"
       "    if E2E_PROC is not None and E2E_PROC.poll() is None:\n        E2E_PROC.kill(); _E2E_FALLBACK = 'e2e not finished at 8.5 h'\n"
       "    elif E2E_PROC is not None and E2E_PROC.returncode != 0:\n        _E2E_FALLBACK = f'e2e driver exit {E2E_PROC.returncode}'\n"
       "    print(('E2E FALLBACK -> midx-only submission: ' + _E2E_FALLBACK) if _E2E_FALLBACK else 'e2e finished: fusion', flush=True)\n")
assert _fs.count(_o1) == 1, _fs.count(_o1); _fs = _fs.replace(_o1, _n1)
_o2 = "        _e = dict(_pd.read_csv(_f, dtype=str, keep_default_na=False).values) if _os.path.exists(_f) else {}\n"
assert _fs.count(_o2) == 1, _fs.count(_o2)
_fs = _fs.replace(_o2, "        _e = dict(_pd.read_csv(_f, dtype=str, keep_default_na=False).values) if (_os.path.exists(_f) and not _E2E_FALLBACK) else {}   # (rule 18)\n")
compile(_fs, 'fusion', 'exec'); nb['cells'][FU[0]]['source'] = _fs
blob = base64.b85encode(lzma.compress(L2.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
nb['cells'][ci]['source'] = c2[:m.start(1)] + blob + c2[m.end(1):]
H = ''.join(nb['cells'][0]['source']).split('\n'); H[0] = '# CASMI 2026 — 融合 codex1-d24m3 = codex1-fast（0.556 + fast2）+ e2e 换成 d24m3（12-07，计时初版）'
nb['cells'][0]['source'] = '\n'.join(H) + ('\n## e2e 换 d24m3（12-07）\n- 第 %d 格 e2e 驱动 = d24m3 单独版（LB 0.528）整份转换：只见 GPU 1（400 分子一个分片），GLACIER 分片 0 在 midx 完成后用 GPU 0；'
                                          'CPU 亲和 {2, 3}。调度待逐格计时后统一安排。\n' % ci)
for i, cc in enumerate(nb['cells']):
    if cc['cell_type'] == 'code': compile(''.join(cc['source']), f'c{i}', 'exec'); cc['outputs'] = []; cc['execution_count'] = None
assert len(json.dumps(nb, ensure_ascii=False).encode()) < 1_000_000, 'Kaggle source limit'
meta['id'] = f'wuliaokaola/{KS}'; meta['title'] = KS; meta['code_file'] = f'{KS}.ipynb'; meta.pop('id_no', None)
json.dump(nb, open(f'{out}/{KS}.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
open(f'{out}/run_e2e18.py', 'w').write(code)   # for local inspection / the interactive session
print('e2e two GPUs:', TWO, '| stage deadlines off by default, outer 8.5 h fallback in cell', FU[0]); print('built', out, meta['id'], '| launcher cell', ci, '| driver chars', len(code), '| GLACIER late-GPU sites', n_gl, '| e2e smoke', SMOKE,
      '| size', os.path.getsize(f'{out}/{KS}.ipynb'))
