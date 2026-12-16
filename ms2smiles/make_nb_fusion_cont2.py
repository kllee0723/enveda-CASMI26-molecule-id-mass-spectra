"""(11-26 user "提交midx在前和e2e在前各一个") Fusion submission: midx 0.505 x e2e side = nb_e2e_cont2swap (e2e-alone v30 0.509 configuration with the 4th
model cont2 + GLACIER query sqrt), new task schedule (fusion_sched_patch.py: 4th-model votes / log P on GPU 0, e2e 2 cores until midx is done,
FPNet PYTHONHASHSEED=0), FPNet library cache (casmi26-fpnet-prodreal version with lib_*), vLLM compile cache; plain interleave with
  --order midx : midx 1, e2e 1, midx 2, ...   (as every fusion so far)
  --order e2e  : e2e 1, midx 1, e2e 2, ...   (only the order of the interleave loop swapped)
Smoke-validated layout: casmi26-fusion-505-smoke v5 (same build with --smoke + monitor). Contract: rules 3 / 7 checks in the first code cell
(4th model cont2 found + sha256, FPNet production_real sha256 + the three library cache files), rule 15 header.
  python ms2smiles/make_nb_fusion_cont2.py OUT_DIR --order midx|e2e"""
import base64, json, lzma, os, re, subprocess, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import nb_glsqrt
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; out = sys.argv[1]
ORDER = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--order=')), None) or sys.argv[sys.argv.index('--order') + 1]
assert ORDER in ('midx', 'e2e', 'w'), ORDER   # (11-27 user "基于v9的w融合") w = v9 (midx-first build) with the w formula of v7 / 0.519 / 0.510
SHA_C2 = '6271d5a95094bbe7c4ba381ad063e16f2423be3a9a2a87cd919d5d9146b7fc4e'; SHA_FP = 'f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2'
SMOKE = '--smoke' in sys.argv; KS = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--kslug=')), 'casmi26-fusion-505')   # (11-26 user "两版都冒烟通过后，比较是否真的交换了")
subprocess.run([sys.executable, os.path.join(HERE, 'make_nb_fusion505.py'), out, '--ccache', '--sched', f'--e2e_dir={K}/nb_e2e_cont2swap', f'--kslug={KS}'] + (['--mode=w', '--wbase=1.0'] if ORDER == 'w' else []) + (['--smoke'] if SMOKE else []), check=True)
nb = json.load(open(f'{out}/submission.ipynb')); meta = json.load(open(f'{out}/kernel-metadata.json'))
src = lambda i: ''.join(nb['cells'][i]['source'])
assert meta['id'] == f'wuliaokaola/{KS}', meta['id']
# fusion order
fc = len(nb['cells']) - 1; f = src(fc); assert (("FUSE_MODE = 'w'" in f and 'w = 1.0 + 0.1 * min(g1, 6)' in f) if ORDER == 'w' else "FUSE_MODE = 'il'" in f), ORDER
if ORDER == 'e2e':
    f = f.replace("for lst in (a, b):", "for lst in (b, a):   # (11-26 user \"e2e在前\") e2e 1, midx 1, e2e 2, ...", 1); assert "for lst in (b, a):" in f
nb['cells'][fc]['source'] = f
# rules 3 / 7 at the start of the launcher cell
li = min(i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code')
CHK = f'''# (11-26) contract rules 3 / 7: files this version needs -> find + sha256 / existence (any mismatch stops the run)
import glob as _gck, hashlib as _hck, os as _ock
def _sha(_p):
    _h = _hck.sha256()
    with open(_p, 'rb') as _f:
        for _b in iter(lambda: _f.read(1 << 24), b''): _h.update(_b)
    return _h.hexdigest()
_m4 = [p for p in _gck.glob('/kaggle/input/**/model.safetensors', recursive=True) if 'casmi26-e2e-cont2-08b' in p]
assert len(_m4) == 1, _m4
_h4 = _sha(_m4[0]); print('4th model cont2:', _m4[0], 'sha256', _h4, flush=True); assert _h4 == '{SHA_C2}', _h4
_fp = _gck.glob('/kaggle/input/**/casmi26-fpnet-prodreal/fpnet_rank_prodreal.pt', recursive=True); assert len(_fp) == 1, _fp
_hf = _sha(_fp[0]); _lc = [x for x in ('lib_bits.npy', 'lib_keys.json', 'lib_forms.json') if _ock.path.exists(_ock.path.join(_ock.path.dirname(_fp[0]), x))]
print('FPNet production_real:', _fp[0], 'sha256', _hf, '| FPNet library cache files:', len(_lc), _lc, flush=True); assert _hf == '{SHA_FP}' and len(_lc) == 3, (_hf, _lc)
'''
nb['cells'][li]['source'] = CHK + src(li)
# GLACIER query sqrt present in every embedded gl_cos_kaggle.py
n = nb_glsqrt.patch_nb(nb); assert n == 0, n
# (11-27 user "第 1 名是甲烷 \"C\" 的问题能修的话，下次提交时修一下") e2e placeholder 'C' dropped in the embedded lib_overlay.py
import nb_libc; nb_libc.patch_nb(nb); _t, _ok = nb_libc.check_nb(nb); assert _t >= 1 and _ok == _t, (_t, _ok)
ok = []
for c in nb['cells']:
    for m in re.finditer(r"_b64\.b85decode\('([^']+)'\)", ''.join(c['source'])):
        t = lzma.decompress(base64.b85decode(m.group(1))).decode()
        for w in nb_glsqrt.WF.finditer(t): ok.append(nb_glsqrt.MARK in zlib.decompress(base64.b64decode(w.group(2))).decode())
        if 'run_e2e18.py' in t:
            for k in ('sched_setaffinity(0, {2, 3})', "clean 0.8B log P started on GPU 0", 'PYTHONHASHSEED', 'FPNet library cache:', SHA_C2, 'E2E_SMOKE = True' if SMOKE else 'E2E_SMOKE = False'): assert k in t, k
assert ok and all(ok), ok
FIRST = 'midx 第 1、e2e 第 1、midx 第 2、e2e 第 2……' if ORDER == 'midx' else '**e2e 第 1、midx 第 1、e2e 第 2、midx 第 2……**'
W_TXT = 'w 公式（同 v7 / 0.519 / 0.510）：s = 1/i^w + 1/j（i = midx 名次，j = e2e 名次，缺失记 0），取前 25；w = 1.0 + 0.1·min(g1, 6) + 1.5·n1·min(share1/0.3, 1)，平分时 e2e 在前当 (n1 且 share1 ≥ 0.10) 或 g1 ≥ 3'
H = f"""# CASMI 2026 · 融合：新 midx（公开 CASMI26 LB[0.505]）× e2e（0.509 配置 + 第 4 模型 cont2），纯交替 {'midx 在前' if ORDER == 'midx' else 'e2e 在前'}（casmi26-fusion-505）

## 1. 推理流程
1. **e2e（第 1 格起后台，GPU 1 + CPU 2 核；midx 结束后另得 GPU 0 与全部 CPU 核）**：= e2e 单独版 casmi26-e2e-v4 v30（LB 0.509）的整套流程，第 4 模型换成 cont2：
   分子式投票 = mix4 32 样本 + 12 层 DreaMS 32 × 0.7 + mix5 32 × 1 + 第 4 模型 cont2 32 × 0.7（**cont2 投票一开始就在 GPU 0 上与 12 层 / mix5 投票并行**）→ 前 3 个分子式 → mix4 vLLM 主采样（160/64/32 + 投票 32，双提示）
   → 数据库重排 → PubChem 同分子式候选（万位指纹前 100 ∪ FPNet f·z 前 300）→ log P：mix4 / mix5 平均、12 层、**cont2（候选生成后在 GPU 0 并行；midx 已完时退回原串行）**
   → FPNet 生产版打分（**谱库读预建缓存；PYTHONHASHSEED=0 → 每次运行结果相同**）→ GLACIER C 生产版余弦（**查询谱 sqrt(I/max)**，前 100）→ 最终 key → 谱库加分（lib_overlay）。
2. **midx（各格）**：公开 notebook CASMI26 LB[0.505] 原样运行（冻结 0.465 流程 + 神经打分 + 合并层 + 质量规则 + N-1c + APEX + P5 + FR3-25 + APRIOR + UNIQ + NPX + E180X）。
3. **融合（最后一格）**：写 midx_done 标记、e2e 进程放到全部 CPU 核；等 e2e（最迟 8.4 h，之后用其最后写出的列表）；**纯交替：{FIRST}**，InChIKey 前 14 位去重，取前 25。

## 2. 关键打分公式
- 融合：交替，无参数（顺序见上）。
- e2e 内部：key = 10·share′ + 2·[在数据库] + 0.25·pop + 3·z(log P mix4/mix5) + 1.5·z(log P 12 层) + 1.5·z(log P cont2) + 1.5·z(GLACIER cos) + 1.0·z(FPNet)（仅 e2e 第 1 名得票率 ≤ 0.3）；库内采样占比压平 0.5。
- midx 内部：与公开 0.505 notebook 逐字相同。

## 3. 参数
| 项 | 值 |
|---|---|
| e2e 模型 | mix4（主）、12 层 DreaMS v10、mix5、**cont2**（数据集 casmi26-e2e-cont2-08b，sha256 6271d5a9…） |
| FPNet | 生产版 production_real（sha256 f825a0db…）+ 谱库缓存（lib_bits / lib_keys / lib_forms，同数据集新版本） |
| GLACIER | ft_C_prod.pt，β 1.5，查询谱开方 |
| 时间保护 | e2e 8.4 h 截止；12 层 / cont2 log P 7.6 h 截止 |

## 4. 本版修改点（对比 casmi26-fusion-505 v6，ref 58869439，LB 0.543；最佳融合 v5 0.545）
- **e2e 侧换成 e2e 单独版 v30 配置（0.509 > 原 e2e 侧 0.497）+ 第 4 模型 cont2**（cont2 单独 0.253 > 干净 0.8B 0.244）：新增 mix5 投票 / log P、第 4 模型投票 / log P。
- **新排期**（资源监控冒烟 v3–v5）：第 4 模型投票 / log P 放到 GPU 0 并行；e2e 侧 CPU 1 → 2 核；FPNet 谱库读缓存（冒烟：建库 1,966 s → 41 s，e2e 侧 1.01 h → 0.49 h）；FPNet 固定 PYTHONHASHSEED（原先同输入两次运行分数不同）。
- **GLACIER 查询谱开方**（11-26 起每次提交必做；本地中性）。
- **e2e 占位符甲烷 "C" 不再占第 1 名**（11-27）：e2e 未出结果的分子原先被填 "C"，谱库加分后仍排在命中结构之前；嵌入的 lib_overlay.py 读入时去掉 "C"（冒烟输入本地回放：10/12 不变，2/12 第 1 名由甲烷改为谱库命中）。
- **{'交替顺序不变：midx 在前' if ORDER == 'midx' else '交替顺序改为 e2e 在前（与同日 midx 在前版配对，检验哪边第 1 名更准）'}**。

## 5. 预期 LB
- 基准 0.545（v5）/ 0.543（v6）。e2e 单独版 0.497 → 0.509（+0.012），过去 e2e 单独版的增益只有一部分传到融合（FPNet 那次 +0.017 → 融合 −0.002）。{'预期 0.545–0.555（±1 个分子）。' if ORDER == 'midx' else '交换顺序只影响两边第 1 名不同的分子（e2e 单独 0.509 ≈ midx 单独 0.505），预期 0.535–0.560，方向未知。'}
- 运行时长：冒烟显示加第 4 模型后 e2e 侧更短（缓存省 ~30 min）；预计仍在 7–7.7 h（< 9 h）。
"""
if ORDER == 'w':   # (11-27) header of the w variant
    H = H.replace('纯交替 e2e 在前', 'w 公式（基于 v9 = 纯交替 midx 在前版，只换融合格）', 1)
    H = H.replace('**纯交替：' + FIRST + '**', W_TXT, 1)
    H = H.replace('- 融合：交替，无参数（顺序见上）。', '- 融合：' + W_TXT, 1)
    H = H.replace('**交替顺序改为 e2e 在前（与同日 midx 在前版配对，检验哪边第 1 名更准）**', '**只把融合格换成 w 公式（v7 的同一格）；其余与 v9（ref 58955163）逐字相同 → 干净检验 w vs 纯交替（v7 0.528 时 FPNet 未固定种子、GLACIER 分片共用安装目录，e2e 侧有随机性）**', 1)
    H = H.replace('交换顺序只影响两边第 1 名不同的分子（e2e 单独 0.509 ≈ midx 单独 0.505），预期 0.535–0.560，方向未知。', '以 v9 的分数为基准：过去 3 次 w − 纯交替 = −0.001 / −0.002 / −0.015；预期 v9 −0.01 ~ +0.005。', 1)
    assert 'w 公式（基于 v9' in H and W_TXT in H and '干净检验 w vs 纯交替' in H and '以 v9 的分数为基准' in H, 'w header'
nb['cells'][0]['source'] = H
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(''.join(c['source']), f'c{i}', 'exec')
json.dump(nb, open(f'{out}/submission.ipynb', 'w'), ensure_ascii=False, indent=1)
assert os.path.getsize(f'{out}/submission.ipynb') < 1_000_000, os.path.getsize(f'{out}/submission.ipynb')
print('built', out, meta['id'], ORDER, os.path.getsize(f'{out}/submission.ipynb'), '| datasets', len(meta['dataset_sources']))
