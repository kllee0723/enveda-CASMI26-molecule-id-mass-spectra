"""(11-24 user "fpnet提交用casmi26-e2e-v4 v24？") e2e-alone v24 (v6b-nott + mix5, LB 0.474, log P 3) with ONLY the FPNet weights swapped:
fpnet_rank_sim3_final.pt (casmi26-fpnet-rank) -> FPNet production_real (fpnet_oldsim_b/production_real/fpnet_rank_final.pt: old-sim base 2 ep ->
clean rerank + hard negatives -> + real spectra 16/32 -> production ALL data + real ∪ A/B-neighbour rows 16/32, 0.1 epoch), new dataset
wuliaokaola/casmi26-fpnet-prodreal (fpnet_rank_prodreal.pt, sha f825a0db…). Both uses in cell 5 (PubChem f·z top 300 union and the FPNet score)
take the new file; cell 2 end: find + sha256 assert + print (contract rules 3 / 7). casmi26-fpnet-rank stays attached (other files of it).
  python ms2smiles/make_nb_e2e_fpprod.py OUT_DIR"""
import json, os, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; SRC = f'{K}/nb_e2e_mix5add'; out = sys.argv[1]
SHA = 'f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2'
OLD, NEW = 'casmi26-fpnet-rank/fpnet_rank_sim3_final.pt', 'casmi26-fpnet-prodreal/fpnet_rank_prodreal.pt'
nb = json.load(open(f'{SRC}/casmi26-e2e-v4.ipynb')); meta = json.load(open(f'{SRC}/kernel-metadata.json'))
src = lambda i: ''.join(nb['cells'][i]['source'])
c5 = src(5); assert c5.count(OLD) == 2; nb['cells'][5]['source'] = c5.replace(OLD, NEW)
CHK = f"""
# (11-24 FPNet production_real) the FPNet file both cell-5 uses load: find + sha256 (contract rules 3 / 7)
_fpp = [p for p in glob.glob('/kaggle/input/**/{NEW}', recursive=True)]
assert len(_fpp) == 1, _fpp
import hashlib as _hl; _hf = _hl.sha256(open(_fpp[0], 'rb').read()).hexdigest()
print('FPNet production_real:', _fpp[0], 'sha256', _hf, flush=True); assert _hf == '{SHA}', _hf
"""
nb['cells'][2]['source'] = src(2) + CHK
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(''.join(c['source']), f'c{i}', 'exec')
H = src(0)
H = H.replace('# CASMI 2026 · e2e 单独版 v6b-nott + mix5：分子式投票与 log P 加入 mix5（casmi26-e2e-v4）',
              '# CASMI 2026 · e2e 单独版 v6b-nott + mix5 + FPNet 生产版（production_real）（casmi26-e2e-v4）', 1)
H = H.replace('② FPNet（排序版 sim3，离线）', '② FPNet（生产版 production_real，离线）', 1)
H = H.replace('排序版 FPNet（sim3 + 排序阶段，离线）', 'FPNet 生产版 production_real（离线）', 1)
H = H.replace('FPNet f·z 前 300（fpnet_rank_sim3_final.pt，', 'FPNet f·z 前 300（casmi26-fpnet-prodreal / fpnet_rank_prodreal.pt，sha f825a0db…，', 1)
H = H.replace('| FPNet | 起点 casmi26-fpnet-rank，', '| FPNet | casmi26-fpnet-prodreal（production_real：旧模拟 base 2 ep → 干净 rerank + 难反例 → + 真实谱 16/32 → 全量数据 + 真实谱 ∪ A/B 近邻谱 16/32 续 0.1 epoch，难反例 16），', 1)
H = H.replace('## 4. 本版修改点（对比 casmi26-e2e-v4 v23 = v6b-nott，ref 58739332，LB 0.472）',
              '## 4. 本版修改点（对比 casmi26-e2e-v4 v24 = v6b-nott + mix5，ref 58775957，LB 0.474）\n'
              '- **（本版，11-24）只换 FPNet 权重：fpnet_rank_sim3_final.pt（sim3 排序版）→ FPNet 生产版 production_real（新数据集 wuliaokaola/casmi26-fpnet-prodreal，fpnet_rank_prodreal.pt，sha256 f825a0db…）；第 5 格两处（PubChem f·z 前 300 并集、FPNet 打分）都读新文件；第 2 格末尾找文件 + sha 核对。其余逐字同 v24**\n\n以下为 v24 相对 v23 的修改（沿用）：', 1)
H = H.replace('## 5. 预期 LB',
              '## 5. 预期 LB\n- **（本版）基准 0.474（v24）。本地 A/B 800（无泄漏，干净 0.8B 环境）：FPNet rerank + 真实谱 vs 干净 rerank 在 GLACIER β0.5 时 +0.007 [+0.002, +0.013]，β1.5 时 +0.003（不显著）；本版 GLACIER β 0.5 → 取前者；公开池评估 npex 比 sim3 排序版高 +0.05–0.08。生产版另见过 A/B（无本地评估）。预期 0.47–0.49，最可能 +0.005 左右（≤ 1 个分子，噪声级）；耗时同 v24**\n- （以下为 v24 原说明）', 1)
for k in ('production_real（离线）', 'casmi26-fpnet-prodreal / fpnet_rank_prodreal.pt', '| FPNet | casmi26-fpnet-prodreal', '（本版，11-24）只换 FPNet 权重', '（本版）基准 0.474（v24）'):
    assert k in H, k
nb['cells'][0]['source'] = H
meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'wuliaokaola/casmi26-fpnet-prodreal'})
os.makedirs(out, exist_ok=True); json.dump(nb, open(f'{out}/casmi26-e2e-v4.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
assert os.path.getsize(f'{out}/casmi26-e2e-v4.ipynb') < 1_000_000
print('built', out, meta['id'], os.path.getsize(f'{out}/casmi26-e2e-v4.ipynb'))
