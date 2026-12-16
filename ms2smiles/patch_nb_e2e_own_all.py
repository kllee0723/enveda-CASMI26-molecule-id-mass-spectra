"""(12-14 23:xx user "r18r-r5m4pgfc-own 再重新检查一下") The e2e-alone "own" build (casmi26-e2e-r18r-r5m4pgfc-own, 12-13) swapped only
MassBank + gnps-full; it still mounted 4 non-own datasets. Swap them to the own versions the fusion ownnmr9 (LB 0.551) uses:
  dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets -> wuliaokaola/casmi26-midx2-v4g      (files kept under the original folder name)
  dmitriigluzdov/casmi26-pubchem-popularity-prior           -> wuliaokaola/casmi26-pubchem-popularity-prior
  metric/rdkit-2026-3-3-wheel                                -> wuliaokaola/casmi26-rdkit-2026-3-3-wheel   (same 4 PyPI wheels, byte-identical)
  beaachcities/casmi26-e2e-cont2prod-08b                     -> wuliaokaola/casmi26-e2e-cont2prod-08b     (our retrain): the driver's sha pin
      6502cd04 -> fe62305d (plain text inside the run_e2e.py literal of the e2e cell; exactly one occurrence asserted)
Notebook code otherwise unchanged.
  python ms2smiles/patch_nb_e2e_own_all.py SRC_DIR OUT_DIR SLUG      (SLUG with owner)
"""
import json, os, sys

SWAP = {'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets': 'wuliaokaola/casmi26-midx2-v4g',
        'dmitriigluzdov/casmi26-pubchem-popularity-prior': 'wuliaokaola/casmi26-pubchem-popularity-prior',
        'metric/rdkit-2026-3-3-wheel': 'wuliaokaola/casmi26-rdkit-2026-3-3-wheel',
        'beaachcities/casmi26-e2e-cont2prod-08b': 'wuliaokaola/casmi26-e2e-cont2prod-08b'}
OLD, NEW = '6502cd049eb43c9a3c47f86a392aec6657d4de42aebdfbde215a02f66b189a10', 'fe62305de304d5987a9015bca6a4a595ca99c476ab6f6493dbdd1e7a3a7a4655'

src, out, slug = sys.argv[1:4]
md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))
ds = list(md['dataset_sources'])
for o, n in SWAP.items():
    assert ds.count(o) == 1 and n not in ds, (o, n); ds[ds.index(o)] = n
# (12-14 23:3x own2 v2 smoke: pcf GLACIER IndexError) the original v4g carried casmi26-glacier/gl_runner.py (e2e GLACIER package);
# our v4g has no casmi26-glacier folder -> mount our glacier copy (as the fusion ownnmr9 does; gl_runner.py same size / MANIFEST)
ADD = ['wuliaokaola/casmi26-midx2-glacier']
for a in ADD:
    assert a not in ds; ds.append(a)
assert all(d.startswith('wuliaokaola/') for d in ds), [d for d in ds if not d.startswith('wuliaokaola/')]
hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and OLD in ''.join(c['source'])]
assert len(hits) == 1, hits
s = ''.join(nb['cells'][hits[0]]['source']); assert s.count(OLD) == 1 and NEW not in s
s = s.replace(OLD, NEW); compile(s, 'e2e', 'exec'); nb['cells'][hits[0]]['source'] = s
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code': compile(''.join(c['source']), f'c{i}', 'exec')
h = ''.join(nb['cells'][0]['source'])
if nb['cells'][0]['cell_type'] == 'markdown':
    nb['cells'][0]['source'] = ('**(12-14 own2) 全部挂载自有化**：v4g → wuliaokaola/casmi26-midx2-v4g，popularity-prior → wuliaokaola 自有重建版，'
                                'rdkit wheel → 自有逐字节副本，cont2prod → 我们按配方重训版（sha 固定 6502cd04 → fe62305d）；加挂 wuliaokaola/casmi26-midx2-glacier（自有 v4g 不含 casmi26-glacier/gl_runner.py）；代码其余不变。'
                                '融合 ownnmr9（0.551）用的就是这些自有版。\n\n' + h)
os.makedirs(out, exist_ok=True)
code = slug.split('/')[-1] + '.ipynb'
json.dump(nb, open(f'{out}/{code}', 'w'), ensure_ascii=False, indent=1)
json.dump(dict(md, id=slug, title=slug.split('/')[-1], code_file=code, dataset_sources=ds), open(f'{out}/kernel-metadata.json', 'w'), indent=1)
print('own2:', out, '| datasets', len(ds), 'all wuliaokaola | cont2prod pin -> fe62305d in cell', hits[0], '| kernels', md.get('kernel_sources'))
