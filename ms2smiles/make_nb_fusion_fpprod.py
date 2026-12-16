"""(11-25 user "准备4，但等glacier 1.5的结果。1.5好就用1.5, 否则用1") Fusion-505 notebook with ONLY the e2e side's FPNet weights swapped:
casmi26-fpnet-rank/fpnet_rank_sim3_final.pt (sim3 ranking version) -> casmi26-fpnet-prodreal/fpnet_rank_prodreal.pt (FPNet production_real,
sha f825a0db…; e2e-alone v24 0.474 -> v27 0.491). Base = an already submitted fusion-505 notebook dir: nb_fusion505_b1 (v4, GLACIER 1, LB 0.542)
or nb_fusion505_b15 (v5, GLACIER 1.5). The path sits twice in the lzma+base85 embedded run_e2e18.py (cell 1: PubChem f·z top 300 and the FPNet
score, as in the e2e-alone notebook): blob decompressed, path replaced, recompressed; the decompressed text must differ from the base only there.
Cell 1 start: find + sha256 assert + print of the new file (contract rules 3 / 7). Dataset wuliaokaola/casmi26-fpnet-prodreal added.
  python ms2smiles/make_nb_fusion_fpprod.py BASE_DIR OUT_DIR BASE_TAG BASE_DESC BASE_LB [--cc]   (--cc: base built with --ccache over a no-cache BASE_TAG)
  e.g. ... nb_fusion505_b1 nb_fusion505_b1_fpprod v4 "casmi26-fusion-505 v4，ref 58797514，GLACIER 1" 0.542"""
import base64, json, lzma, os, re, sys
base, out, tag, desc, lb = sys.argv[1:6]
OLD, NEW = 'casmi26-fpnet-rank/fpnet_rank_sim3_final.pt', 'casmi26-fpnet-prodreal/fpnet_rank_prodreal.pt'
SHA = 'f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2'
nb = json.load(open(f'{base}/submission.ipynb')); meta = json.load(open(f'{base}/kernel-metadata.json'))
src = lambda i: ''.join(nb['cells'][i]['source'])
B85 = re.compile(r"_b64\.b85decode\('([^']+)'\)")
tot = 0
for i, c in enumerate(nb['cells']):
    s = src(i); n_plain = s.count(OLD)
    assert n_plain == 0, (i, 'plain path outside the blobs')
    def sub(m):
        global tot
        t = lzma.decompress(base64.b85decode(m.group(1))).decode(); k = t.count(OLD)
        if not k: return m.group(0)
        t2 = t.replace(OLD, NEW); tot += k
        assert t2.replace(NEW, OLD) == t and lzma.decompress(base64.b85decode(base64.b85encode(lzma.compress(t2.encode())))).decode() == t2
        return "_b64.b85decode('" + base64.b85encode(lzma.compress(t2.encode())).decode() + "')"
    s2 = B85.sub(sub, s)
    if s2 != s: nb['cells'][i]['source'] = s2; ci = i
assert tot == 2, tot
CHK = f"""# (11-25 fusion + FPNet production_real) the FPNet file the e2e side loads (run_e2e18.py, 2 uses): find + sha256 (contract rules 3 / 7)
import glob as _gfp, hashlib as _hfp
_fpp = _gfp.glob('/kaggle/input/**/{NEW}', recursive=True)
assert len(_fpp) == 1, _fpp
_fph = _hfp.sha256(open(_fpp[0], 'rb').read()).hexdigest(); print('FPNet production_real:', _fpp[0], 'sha256', _fph, flush=True)
assert _fph == '{SHA}', _fph
"""
nb['cells'][ci]['source'] = CHK + src(ci)
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(''.join(c['source']), f'c{i}', 'exec')
H = src(0)
H = H.replace('（本版', f'（{tag}')   # the base's own change notes become "({tag} ...)"
L = H.split('\n'); L[0] = L[0].rstrip() + ' + FPNet 生产版'; H = '\n'.join(L)
assert H.count('FPNet f·z 前 300 →') == 1; H = H.replace('FPNet f·z 前 300 →', 'FPNet f·z 前 300（本版：FPNet 生产版 production_real）→', 1)
a = 'FPNet 在线训练 0 轮，'; assert H.count(a) == 1
H = H.replace(a, f'FPNet 在线训练 0 轮，**FPNet = casmi26-fpnet-prodreal / fpnet_rank_prodreal.pt（生产版 production_real，sha {SHA[:8]}…）**，', 1)
m = re.search(r'## 4\. 本版修改点（[^\n]*\n', H); assert m
H = H[:m.start()] + (f'## 4. 本版修改点（对比 {desc}，LB {lb}；其下各条沿用）\n'
                     f'- **（本版，11-25）e2e 侧只换 FPNet 权重：fpnet_rank_sim3_final.pt（sim3 排序版）→ FPNet 生产版 production_real（数据集 wuliaokaola/casmi26-fpnet-prodreal，fpnet_rank_prodreal.pt，sha256 {SHA[:8]}…；e2e 单独版 v24 0.474 → v27 0.491，+0.017）；内嵌 run_e2e18.py 两处（PubChem f·z 前 300 并集、FPNet 打分）改读新文件；第 1 格开头查找 + sha256 断言。其余逐字同 {tag}**\n') + H[m.end():]
H = H.replace('## 5. 预期 LB\n', f'## 5. 预期 LB\n- **（本版）基准 {lb}（{tag}）。FPNet 生产版在 e2e 单独版上 +0.017（约 2 个分子）；e2e 改进传到融合以往约一半（交替融合里 e2e 占第 2、4、6… 位）→ 预期 +0.005–0.01，即 {float(lb) + 0.005:.3f}–{float(lb) + 0.01:.3f}（若基准未出分，按出分后重建）；耗时同 {tag}**\n', 1) if lb.replace('.', '').isdigit() else H.replace('## 5. 预期 LB\n', f'## 5. 预期 LB\n- **（本版）基准 = {tag} 的 LB（{lb}）。FPNet 生产版在 e2e 单独版上 +0.017；融合传导约一半 → 预期基准 +0.005–0.01；耗时同 {tag}**\n', 1)
if '--cc' in sys.argv:   # (11-25 user "0.545换fpnet，提交。带上vllm缓存") base built with --ccache on top of a no-cache base version: the cache is THIS version's change
    H = H.replace(' + FPNet 生产版', ' + FPNet 生产版 + vLLM 编译缓存', 1)
    a_ = f'- **（{tag}，11-25）e2e 侧加 vLLM 编译缓存**'; assert H.count(a_) == 1; H = H.replace(a_, '- **（本版，11-25）e2e 侧加 vLLM 编译缓存**', 1)
    a_ = '只改速度，不改结果'; assert H.count(a_) == 1
    H = H.replace(a_, '冒烟（11-25，casmi26-fusion-505-smoke v1，对比 0.542 版冒烟）：引擎初始化合计 681 s → 294 s（约省 6.5 min）；12 层输出逐字节相同，主模型 10 个分子中 4 个各差约 1 个样本（缓存里的 kernel 与现场编译不同 → 浮点末位差异 → 采样偶尔不同），第 1 名全部不变 → 结果与不带缓存不逐位相同（噪声级）', 1)
    a_ = f'其余逐字同 {tag}**'; assert H.count(a_) == 1; H = H.replace(a_, f'与下一条（编译缓存）之外逐字同 {tag}**', 1)
    H = H.replace('；缓存只省时间（约 4–6 min）**', '**', 1)
    a_ = f'；耗时同 {tag}**'; assert H.count(a_) == 1; H = H.replace(a_, f'；编译缓存约省 6.5 min，并带来少量采样差异（噪声级）；耗时比 {tag} 略短**', 1)
for k in ('+ FPNet 生产版', '（本版：FPNet 生产版 production_real）', '**FPNet = casmi26-fpnet-prodreal', '（本版，11-25）e2e 侧只换 FPNet 权重', '（本版）基准'):
    assert k in H, k
nb['cells'][0]['source'] = H
meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'wuliaokaola/casmi26-fpnet-prodreal'})
os.makedirs(out, exist_ok=True); json.dump(nb, open(f'{out}/submission.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
assert os.path.getsize(f'{out}/submission.ipynb') < 1_000_000
print('built', out, meta['id'], '| FPNet paths swapped', tot, '| check in cell', ci, '| size', os.path.getsize(f'{out}/submission.ipynb'))
