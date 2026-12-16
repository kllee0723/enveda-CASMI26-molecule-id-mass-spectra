"""(12-01 user "公开notebook已经有0.515了，看看有没有什么可取的" -> "开始") Fusion on the NEW public midx base: dennis6886/casmi26-parent-spectrum-reranking
(LB 0.515 = ozertuu 0.511 virtual-NP tier + parent spectra + ICEBERG/GLACIER isomer fusion + NPX/NLC + dennis' corroborated-NP challenger rule) instead
of the 0.505 notebook, with OUR e2e side and fusion cell of casmi26-fusion-505-sched2 (LB 0.549; wlock fusion: midx rank 1 locked + adaptive w).
Cells: header (ours) | dennis md cells 0-3 | e2e launcher (sched2 cell 1) | dennis code cells 4-34 | fusion (sched2 last cell).
Edits beyond the swap (both keep each side's ORIGINAL environment, since the two notebooks attach different datasets):
  1 e2e launcher: casmi26-glacier/gl_runner.py prefers the v4g-assets copy (the 0.515 side attaches ahmedberatozer/casmi26-glacier too; glob order is
    arbitrary)  2 dennis cell 19 (APEX extlib): ext_meta.parquet ignores takumuhata/casmi26-extlib (attached for our e2e only; the 0.515 run did not
    have it and picks the shortest path)  3 dennis cell 8 (530 KB) shipped lzma+base85 like the 0.505 pinned-sources cell (source byte-identical).
Datasets = union; docker image = ours (vLLM wheels); --smoke: e2e + midx on the commit molecules (COMMIT_MODE 'smoke'), kernel ...-smoke.
  python ms2smiles/make_nb_fusion515.py OUT_DIR [--smoke]"""
import ast, base64, json, lzma, os, re, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; out = sys.argv[1]; os.makedirs(out, exist_ok=True); SMOKE = '--smoke' in sys.argv
IL = '--il' in sys.argv   # (12-02 user "准备一个0.534的纯交替融合，midx在前") pure interleave midx-first instead of wlock
KS = ('casmi26-fusion-515-il' if IL else 'casmi26-fusion-515-sched2') + ('-smoke' if SMOKE else '')
S = f'{K}/kaggle_tt/nb_fusion_sched2'; w = json.load(open(f'{S}/submission.ipynb')); wm = json.load(open(f'{S}/kernel-metadata.json'))
PD = f'{K}/public_nb_1201/casmi26-parent-spectrum-reranking'; d = json.load(open(f'{PD}/casmi26-parent-spectrum-reranking.ipynb')); dm = json.load(open(f'{PD}/kernel-metadata.json'))
src = lambda c: ''.join(c['source'])
def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90]); return s.replace(a, b)
assert len(d['cells']) == 35 and [c['cell_type'] for c in d['cells'][:4]] == ['markdown'] * 4 and d['cells'][4]['cell_type'] == 'code'
# 1 launcher
c1 = src(w['cells'][1]); m = re.search(r"_lz\.decompress\(_b64\.b85decode\('(.*?)'\)\)", c1, re.S); assert m and c1.count('_lz.decompress(_b64.b85decode(') == 1
L = lzma.decompress(base64.b85decode(m.group(1))).decode()
for pre in ('glob.glob(', '_gg.glob('):
    a = pre + "\\'/kaggle/input/**/casmi26-glacier/gl_runner.py\\', recursive=True)[0]"
    L = rep(L, a, 'sorted(' + pre + "\\'/kaggle/input/**/casmi26-glacier/gl_runner.py\\', recursive=True), key=lambda _p: (\\'attributed-v4g\\' not in _p, len(_p)))[0]")
if SMOKE: L = rep(L, 'E2E_SMOKE = False\n', 'E2E_SMOKE = True   # (fusion-515 smoke) e2e on the commit molecules too\n')
# 4 (12-01 SUBMISSION.md "下次提交顺手做") GLACIER speed-up of the e2e side: embedded gl_cos_kaggle.py + gl_speed_patch (vectorised _cos + GL_PIPE
#   DataLoader featurisation; local 30 molecules 117 s -> 62 s, 9,390 scores bit-identical at OMP 1) and GL_PIPE=2 in its two shard processes
import zlib as _zl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gl_speed_patch
_g = re.findall(r"_wf\(\\'gl_cos_kaggle\.py\\', \\'([A-Za-z0-9+/=]+)\\'\)", L); assert len(_g) == 1
_gs = gl_speed_patch.patch(_zl.decompress(base64.b64decode(_g[0])).decode()); compile(_gs, 'gl_cos_kaggle', 'exec')
L = rep(L, _g[0], base64.b64encode(_zl.compress(_gs.encode(), 9)).decode())
L = rep(L, "\\'CUDA_VISIBLE_DEVICES\\': (_late_gpu() if _k == 0 else os.environ[\\'E2E18_GPU\\']), \\'OMP_NUM_THREADS\\': \\'1\\'}",
        "\\'CUDA_VISIBLE_DEVICES\\': (_late_gpu() if _k == 0 else os.environ[\\'E2E18_GPU\\']), \\'OMP_NUM_THREADS\\': \\'1\\', \\'GL_PIPE\\': \\'2\\'}")
t = ast.parse(L); n_inner = 0
for node in ast.walk(t):   # the edited globs sit inside the e2e driver source written by the launcher: compile every string that holds them
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'attributed-v4g' in node.value:
        compile(node.value, 'inner', 'exec'); n_inner += 1
assert n_inner >= 1, 'edited driver source not found'
blob = base64.b85encode(lzma.compress(L.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
c1 = c1[:m.start(1)] + blob + c1[m.end(1):]
# 2 dennis cells
dc = [dict(c) for c in d['cells']]
c19 = src(dc[19]); dc[19]['source'] = rep(c19, "meta_hits = sorted(glob.glob(inp + '/**/ext_meta.parquet', recursive=True), key=len)",
                                          "meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if 'takumuhata' not in p], key=len)   # (fusion-515) as the 0.515 run: takumuhata/casmi26-extlib is attached for our e2e only")
c8 = src(dc[8]); assert len(c8) > 400_000
z8 = base64.b85encode(lzma.compress(c8.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in z8
dc[8]['source'] = ("# (fusion-515) cell '" + c8.split('\n')[0][:60].replace("'", '') + "' (source byte-identical), shipped lzma+base85 (Kaggle 1 MB source limit)\n"
                   "import base64 as _b64, lzma as _lz\nexec(compile(_lz.decompress(_b64.b85decode('" + z8 + "')).decode(), 'pinned_sources', 'exec'))\n")
if SMOKE: dc[4]['source'] = rep(src(dc[4]), "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
for c in dc:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
# 3 assemble
hdr = ('# CASMI 2026 · 融合：新 midx 底座（公开 0.515，dennis6886/casmi26-parent-spectrum-reranking）× e2e sched2 + wlock 融合（' + KS + '）\n\n'
       '## 1. 流程\n- **e2e（启动格，后台）**：与 casmi26-fusion-505-sched2（LB 0.549）逐字相同（v31 四模型 + 查库 + PubChem 候选 + log P + GLACIER + FPNet；midx 期间 GPU 0 串行链）。\n'
       '- **midx（公开 0.515 的 31 个代码格，原样）**：0.511 虚拟天然产物层（kmax 1）+ 父离子谱 + ICEBERG 2.1/GLACIER 同分子式异构体重排 + NPX 0.38 + NLC + dennis 的"天然产物证据印证才提前"规则。\n'
       '- **融合（最后一格，与 sched2 相同）**：第 1 名锁定 midx，第 2–25 名 s = 1/i^w + 1/j，w = 1 + 0.1·min(g1,6) + 1.5·n1·min(share1/0.3,1)。\n\n'
       '## 2. 相对 sched2 的改动\n- midx 底座 0.505 → 0.515 公开 notebook（35 格）。\n'
       '- 为保持两侧各自原环境（两边挂的数据集不同）：① e2e 的 casmi26-glacier/gl_runner.py 优先取 v4g 资产里的那份（新挂的 ahmedberatozer/casmi26-glacier 同名）；'
       '② 0.515 的 APEX 外部谱库格忽略 takumuhata/casmi26-extlib（只为 e2e 挂，0.515 原跑没有它，且按最短路径选）；③ 0.515 的 530 KB 源码格压缩嵌入（内容逐字节不变）。\n'
       '- 数据集 = 两边并集；镜像 = 我们的（vLLM wheels）。\n\n'
       '## 3. 公式与参数\n- 全部沿用两侧原值（见上）。\n\n'
       '## 4. 风险\n- 0.515 侧新增虚拟层（CPU 全核，预算 ≤ 6000 s）与 ICEBERG/GLACIER（GPU，≤ 1500 s）→ midx 结束、GPU 0 交给 e2e 的时间推后；e2e 最迟 8.4 h 用已写出列表。\n\n'
       '## 5. 预期 LB\n- sched2 0.549；midx 单独 0.505 → 0.515（+0.010），第 1 名锁定 midx → 传导 40–80 % → **0.552–0.557**。\n')
# 5 (12-01 user "截断了就回退到midx分数。这样可以感知到") the fusion uses e2e ONLY when the whole e2e side finished in time and intact: killed at
#   8.4 h, non-zero exit, or any time-skip / deadline / stall / failure marker in its logs -> e2e lists dropped -> midx-only submission, a score
#   visibly below the fusion (detectable on the LB) instead of a silently weakened fusion
F = src(w['cells'][-1])
F = rep(F, "        E2E_PROC.kill(); print('e2e v18 killed at 8.4 h: using its latest written list', flush=True)\n",
        "        E2E_PROC.kill(); _E2E_KILLED = True; print('e2e v18 killed at 8.4 h', flush=True)\n")
F = rep(F, "    while E2E_PROC is not None and E2E_PROC.poll() is None and _time.time() < E2E_T0 + 8.4 * 3600:\n",
        "    _E2E_KILLED = False\n    while E2E_PROC is not None and E2E_PROC.poll() is None and _time.time() < E2E_T0 + 8.4 * 3600:\n")
F = rep(F, "    import traceback as _tb, json as _json\n",
        "    import traceback as _tb, json as _json\n"
        "    _MARK = ('pcf skipped', 'library overlay skipped', 'PCF FAILED', 'LIBRARY FAILED', 'log P skipped', 'FPNet TT skipped', 'pcf GLACIER skipped',\n"
        "             'DEADLINE: stopped', 'union: DEADLINE', 'union: no public lists', 'STOPPED at the deadline', 'STALL:', 'Traceback')\n"
        "    _bad = ['killed at 8.4 h'] if _E2E_KILLED else []\n"
        "    if E2E_PROC is not None and not _E2E_KILLED and E2E_PROC.returncode != 0: _bad.append(f'e2e exit {E2E_PROC.returncode}')\n"
        "    for _lp in sorted(_glob.glob('/kaggle/working/e2e18/*.log') + _glob.glob('/kaggle/working/e2e12*/*.log')):\n"
        "        _lt = open(_lp, errors='replace').read()\n"
        "        _bad += [f'{_os.path.basename(_lp)}: {_k}' for _k in _MARK if _k in _lt]\n"
        "    _E2E_BAD = bool(_bad) and E2E_PROC is not None\n"
        "    print(('E2E DEGRADED -> midx-only submission (fallback by design, visible on the LB): ' + '; '.join(_bad[:20])) if _E2E_BAD else 'e2e complete and intact: fusion', flush=True)\n")
F = rep(F, "        _e = dict(_pd.read_csv(_f, dtype=str, keep_default_na=False).values) if _os.path.exists(_f) else {}\n",
        "        _e = dict(_pd.read_csv(_f, dtype=str, keep_default_na=False).values) if _os.path.exists(_f) and not _E2E_BAD else {}   # (fusion-515) degraded e2e -> midx only\n")
if IL:
    F = rep(F, "    FUSE_MODE = 'w'", "    FUSE_MODE = 'il'   # (fusion-515-il) pure interleave, midx first: midx 1, e2e 1, midx 2, e2e 2, ... (dedupe by key)")
    hdr = (hdr.replace('× e2e sched2 + wlock 融合（', '× e2e sched2 + 纯交替融合（midx 在前）（')
           .replace('- **融合（最后一格，与 sched2 相同）**：第 1 名锁定 midx，第 2–25 名 s = 1/i^w + 1/j，w = 1 + 0.1·min(g1,6) + 1.5·n1·min(share1/0.3,1)。',
                    '- **融合（最后一格）**：纯交替，midx 在前：midx 1、e2e 1、midx 2、e2e 2 …，按 InChIKey 去重，取前 25（FUSE_MODE il；不用 wlock 的自适应 w）。')
           .replace('## 3. 公式与参数\n- 全部沿用两侧原值（见上）。',
                    '## 3. 公式与参数\n- 两侧原值不变；只把融合方式 wlock → il。与 fusion-515（0.534）其余逐字相同（含 e2e 截断/降级 → 只交 midx 的回退）。')
           .replace('## 5. 预期 LB\n- sched2 0.549；midx 单独 0.505 → 0.515（+0.010），第 1 名锁定 midx → 传导 40–80 % → **0.552–0.557**。',
                    '## 5. 预期 LB\n- fusion-515 wlock 0.534。0.515 的 VT 层在 midx 前 25 里塞了约 8 个不在库结构（本地平均前 13 名内 5.1 个），wlock 的 g1 饱和让 w ≥ 1.6、midx 尾部被压后；'
                          '纯交替不看 g1，midx 第 2–13 名照原序进入。旧底座上交替 0.548 vs wlock 0.549（差 0.001）。预期 **0.53–0.55**；≥ 0.549 才说明 515 底座可用。'))
    assert 'FUSE_MODE = \'il\'' in F and '纯交替融合' in hdr and '0.53–0.55' in hdr and 'wlock 的自适应 w' in hdr
compile(F, 'fusion', 'exec')
cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': hdr}] + dc[:4] + [dict(w['cells'][1], source=c1, outputs=[], execution_count=None)] + dc[4:] + [dict(w['cells'][-1], source=F)]
nb = dict(d, cells=cells)
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(src(c), f'c{i}', 'exec')
meta = dict(wm); meta.update(id=f'wuliaokaola/{KS}', title=KS, code_file='submission.ipynb')
meta['dataset_sources'] = sorted(set(wm['dataset_sources']) | set(dm['dataset_sources'])); meta['kernel_sources'] = sorted(set(wm['kernel_sources']) | set(dm['kernel_sources'])); meta.pop('id_no', None)
json.dump(nb, open(f'{out}/submission.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
sz = os.path.getsize(f'{out}/submission.ipynb'); big = max(len(src(c)) for c in nb['cells'])
print('built', out, meta['id'], '| cells', len(cells), '| size', sz // 1024, 'KB, largest cell', big // 1024, 'KB | datasets', len(meta['dataset_sources']), '| kernels', meta['kernel_sources'])
