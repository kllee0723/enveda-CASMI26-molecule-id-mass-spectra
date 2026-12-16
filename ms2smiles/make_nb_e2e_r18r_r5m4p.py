"""(12-11 user "改0.536, r4->r5l，mix4->生产版") e2e-alone r18r-r5m4p = d24m3polint-r18r (LB 0.536) with two weight swaps, nothing else:
  main model (MODEL12, dreams24 slot): wuliaokaola/casmi26-e2e-dreams08b-r4prod (sha 6b5dee93) -> wuliaokaola/casmi26-e2e-dreams08b-r5lprod (sha 5d189d43);
      the two datasets are identical except model.safetensors (config, code, tokenizer, formula_prior byte-equal, checked 12-11)
  mix4 -> mix4 production weights (patch_nb_mix4prod.py: wuliaokaola/casmi26-e2e-mix4prod copied over the mix4 files, sha a2dc0cb9)
  python ms2smiles/make_nb_e2e_r18r_r5m4p.py R18R_DIR OUT_DIR"""
import json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_nb_e2e18_retry import string_after

src, out = sys.argv[1:3]
SLUG = 'wuliaokaola/casmi26-e2e-r18r-r5m4p'
R4, R5 = 'casmi26-e2e-dreams08b-r4prod', 'casmi26-e2e-dreams08b-r5lprod'
SHA4 = '6b5dee93a01e69ea745df6e585e3a98d7748ed0dab5c819847024969d7dbcd28'
SHA5 = '5d189d43bb6c16e7f5d52c969faa61deff53f25a6e777156599fbd36c76d0e17'
SHAM = 'a2dc0cb9323c00c50f6ca8f5ad3b47fe0c1f48f4330639812e7a762812ab7673'
md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))
cell = ''.join(nb['cells'][2]['source'])
i = cell.find(".write(", cell.find("open('/kaggle/working/run_e2e.py', 'w')")); assert i > 0
s0, e0, d = string_after(cell, i + len('.write('))
E = [(f"if '{R4}' in p][0]); MODEL12 = '/tmp/e2e_model12'", f"if '{R5}' in p][0]); MODEL12 = '/tmp/e2e_model12'   # (12-11) r4prod -> r5lprod (main model)"),
     (f"assert h.hexdigest() == '{SHA4}', 'stale 12-layer dataset version mounted'", f"assert h.hexdigest() == '{SHA5}', 'r5lprod weights changed / not mounted'"),
     ("'r4prod dataset lacks the code files", "'r5lprod dataset lacks the code files")]
for o, n in E:
    assert d.count(o) == 1, (o[:90], d.count(o)); d = d.replace(o, n)
assert d.count(SHA4) == 0 and d.count(R5) == 1
compile(d, 'run_e2e', 'exec')
cell = cell[:s0] + repr(d) + cell[e0:]; compile(cell, 'cell2', 'exec'); nb['cells'][2]['source'] = cell
assert sum(R4 in ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and c is not nb['cells'][2]) == 0
tmp = tempfile.mkdtemp(prefix='r5m4p_')
code = md['code_file']; json.dump(nb, open(f'{tmp}/{code}', 'w'), ensure_ascii=False, indent=1)
md2 = dict(md); md2['dataset_sources'] = [R5 if x.endswith('/' + R4) else x for x in md['dataset_sources']]
md2['dataset_sources'] = ['wuliaokaola/' + R5 if x == R5 else x for x in md2['dataset_sources']]
assert 'wuliaokaola/' + R5 in md2['dataset_sources'] and not any(R4 in x for x in md2['dataset_sources'])
json.dump(md2, open(f'{tmp}/kernel-metadata.json', 'w'), indent=1)
hdr = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'headers/e2e_r18r_r5m4p.md')).read()
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'patch_nb_mix4prod.py'), tmp, out, SLUG, SHAM, '--header', hdr], check=True)
shutil.rmtree(tmp)
