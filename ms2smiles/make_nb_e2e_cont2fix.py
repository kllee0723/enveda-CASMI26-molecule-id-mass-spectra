"""(11-27 user "clean4（v30）+ 这两天的修复 … + cont2") e2e-alone = nb_e2e_cont2swap (v30 with the 4th model cont2 + GLACIER query sqrt) plus
the remaining fixes of the fusion build (all smoke-validated there, same code in the e2e driver cell):
  1 GLACIER shards: one install dir per shard ('GL_SITE': f'/tmp/gl_site_{_k}'; race seen 1 / 13 smokes: one shard dies, half the molecules silently
    without GLACIER)
  2 FPNet subprocesses (query z, scoring): PYTHONHASHSEED=0 (otherwise scores differ run to run: hash randomization)
  3 methane placeholder: embedded lib_overlay.py drops the e2e placeholder 'C' (nb_libc.py)
Every other cell verbatim. Rule 15 header: section 4 gets this version's bullet; expected LB updated.
  python ms2smiles/make_nb_e2e_cont2fix.py OUT_DIR"""
import glob, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import nb_libc, nb_glsqrt
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
S = f'{K}/nb_e2e_cont2swap'; P = glob.glob(f'{S}/*.ipynb'); assert len(P) == 1, P
nb = json.load(open(P[0])); meta = json.load(open(f'{S}/kernel-metadata.json')); assert meta['id'] == 'wuliaokaola/casmi26-e2e-v4', meta['id']
src = lambda i: ''.join(nb['cells'][i]['source'])
def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, b)
ci = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and "'GL_SITE': '/tmp/gl_site'" in ''.join(c['source'])]; assert len(ci) == 1, ci
c = src(ci[0])
c = rep(c, "'GL_SITE': '/tmp/gl_site'", "'GL_SITE': f'/tmp/gl_site_{_k}'")
c = rep(c, "'CUDA_VISIBLE_DEVICES': str(min(1, N_GPU - 1)), 'OMP_NUM_THREADS': '2'}", "'CUDA_VISIBLE_DEVICES': str(min(1, N_GPU - 1)), 'OMP_NUM_THREADS': '2', 'PYTHONHASHSEED': '0'}", n=2)
nb['cells'][ci[0]]['source'] = c
n = nb_libc.patch_nb(nb); t, ok = nb_libc.check_nb(nb); assert n == 1 and t == ok == 1, (n, t, ok)
assert nb_glsqrt.patch_nb(nb) == 0   # query sqrt already in cont2swap
H = src(0); a = '## 4. 本版修改点（对比 casmi26-e2e-v4 v30 = v29 + 干净 0.8B 第 4 模型，ref 58914062，LB 0.509）\n'; assert H.count(a) == 1
B = ('- **（本版，11-27）在 cont2 版（第 4 模型 cont2 + GLACIER 查询谱开方，见下条）上再加融合版已冒烟验证的三项修复：'
     '① GLACIER 两分片各用自己的安装目录（GL_SITE = /tmp/gl_site_{分片}；原先共用目录偶发一个分片装依赖失败退出 → 一半分子悄悄没有 GLACIER 分）；'
     '② FPNet 两个子进程（查询指纹 z、打分）固定 PYTHONHASHSEED=0（原先同输入每次运行分数不同）；'
     '③ 谱库加分 lib_overlay.py 去掉 e2e 未出结果时填的占位符 "C"（甲烷，原先排在谱库命中之前占第 1 名）。其余逐字同 cont2 版**\n')
H = H.replace(a, a + B, 1)
i5 = H.find('## 5.'); assert i5 > 0
H = H[:i5] + '## 5. 预期 LB\n- 基准 v30 0.509。cont2 单独 0.253 > 干净 0.8B 0.244（+0.009）、修复项本地中性 / 去随机 → 预期 0.505–0.520。\n' + (H[H.find('\n## ', i5 + 5):] if H.find('\n## ', i5 + 5) > 0 else '')
nb['cells'][0]['source'] = H
for i, cc in enumerate(nb['cells']):
    if cc['cell_type'] == 'code': compile(''.join(cc['source']), f'c{i}', 'exec')
json.dump(nb, open(f'{out}/{os.path.basename(P[0])}', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
print('built', out, meta['id'], os.path.getsize(f'{out}/{os.path.basename(P[0])}'))
