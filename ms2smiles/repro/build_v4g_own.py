"""(12-12 22:xx) Own casmi26-midx2-v4g: the original v4g bundle (hard links) with every TRAINED part we retrained swapped in, and the
casmi26-v4b-models MANIFEST.json re-pinned (frozen cell 26 checks every file of that MANIFEST before the pipeline runs).

Swapped (our rebuilds, same formats):
  v4b-models: fe_A.pt / fpnet_0.pt = FPNet A, fe_B.pt = FPNet B (scripts/06_train_fpnet.py, midx2_repro/fpfull1),
              fe_D.pt = DreamsFP step-20k EMA (midx2_repro/feD, extract_step20k_ema.py),
              ranker_v4b.pkl (README 2.3, midx2_repro/v4b_ranker: sim1x 15,701 queries -> build_feats -> train_v4_ranker),
              code/fe_v4/res/* (README 2.6 tables the ranker features were computed with; parity_fixture.pkl kept: never read)
  v3-models:  fpnet_0.pt = FPNet A, fpnet_1.pt = FPNet B
  fpnet-full1: fpnet_full1.pt (scripts/06_train_fpnet.py full1 run, midx2_repro/fpfull1)
Kept as original files (reproduction evidence elsewhere; row-aligned data or a consumer trained on them):
  fp-models-v2 (our rank_train rebuild used these features), v2-pool, coconut / ChEBI+LMSD / PubChemLite tables, iceberg copy.
  python ms2smiles/repro/build_v4g_own.py SRC_STAGING OUT_STAGING
"""
import hashlib, json, os, shutil, sys

src, out = sys.argv[1:3]
H = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro'
TOP = 'casmi26-attributed-v4g-reproduction-assets'
V4 = f'{TOP}/casmi26-v4b-models'
SWAP = {
    f'{V4}/fe_A.pt': f'{H}/fpfull1/work/fpnet_a.pt',
    f'{V4}/fpnet_0.pt': f'{H}/fpfull1/work/fpnet_a.pt',
    f'{V4}/fe_B.pt': f'{H}/fpfull1/work/fpnet_b.pt',
    f'{V4}/fe_D.pt': f'{H}/feD/work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt',
    f'{V4}/ranker_v4b.pkl': f'{H}/v4b_ranker/work/analysis/v1fe/ranker_v4b.pkl',
    f'{TOP}/casmi26-v3-models/fpnet_0.pt': f'{H}/fpfull1/work/fpnet_a.pt',
    f'{TOP}/casmi26-v3-models/fpnet_1.pt': f'{H}/fpfull1/work/fpnet_b.pt',
    f'{TOP}/casmi26-fpnet-full1/fpnet_full1.pt': f'{H}/fpfull1/work/fpnet_full1.pt',
}
RES = f'{H}/v4b_ranker/work/analysis/fe_v4/res'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


assert not os.path.exists(out), out
shutil.copytree(src, out, copy_function=os.link)          # hard links: original bytes, no extra space
# (12-13) the 127-file staging was cut to the files an strace run OPENED: it missed files that are only located by path
# (v3-models code/casmi/engine.py, ranker_0.pkl) and files opened by subprocesses (v3 code for pc_runner, pool frag arrays,
# train_fp_sel.npy, ...). The folders the pipeline uses are now copied WHOLE from the original bundle (hard links).
ORIG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
# (12-13) + rdkit-wheels: frozen cell 26 simulator_rdkit_wheel() globs /kaggle/input/**/rdkit-2025.3.6-*.whl and needs the cp313 wheel
# on Kaggle (Python 3.13; locally .venv479 is 3.12 so the bundled cp312 .ice wheel matched and the gap was invisible; Kaggle smoke
# ownGTM 12-13 07:31 failed). The 3 wheels are the official PyPI files (sha256 checked against pypi.org JSON, PYPI_SHA below).
PYPI_SHA = {'rdkit-2025.3.6-cp313-cp313-manylinux_2_28_x86_64.whl': '8bb52f5fc9f1a93817264dffc0ac8b20cea71091f9b8a253ebd288aeae26032f',
            'numpy-2.5.3-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl': 'a5fa86b80fd24bcd1aff83ad23be44ea323de3f787be8f8b15d4a65621e25321',
            'pillow-12.3.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl': '0847a763afefb695bc912d7c131e7e0632d4edc1d8698f58ddabec8e46b8b6d3'}
for sub in ('casmi26-v3-models', 'casmi26-v2-pool', 'casmi-chebi-lmsd-structures', 'coconut-casmi26-candidates', 'rdkit-wheels'):
    for dp, dn, fn in os.walk(f'{ORIG}/{sub}'):
        dn[:] = [d for d in dn if d != '__pycache__']
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), ORIG); dst = f'{out}/{TOP}/{rel}'
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True); os.link(os.path.join(dp, f), dst)
# (12-13) + the 3 top-level pubchem_tier__pc_{mass,off,smiles}.npy: the e2e pcf stage (embedded run_e2e18) locates them by name
# (db_rerank.first) -> without them pcf fails -> E2E STEP FAILED (Kaggle full smoke ownGTMF 12-13 09:13). Byte-identical to
# casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/pc_{mass,off,smiles}.npy (cmp checked).
for _x in ('mass', 'off', 'smiles'):
    _s, _d = f'{ORIG}/pubchem_tier__pc_{_x}.npy', f'{out}/{TOP}/pubchem_tier__pc_{_x}.npy'
    if not os.path.exists(_d): os.link(os.path.realpath(_s), _d)
for _w, _h in PYPI_SHA.items():
    assert sha(f'{out}/{TOP}/rdkit-wheels/{_w}') == _h, _w
man_p = f'{out}/{V4}/MANIFEST.json'; man = json.load(open(man_p))
for rel in man['files']:                                   # res tables of the ranker features
    if rel.startswith('code/fe_v4/res/') and not rel.endswith('parity_fixture.pkl'):
        SWAP[f'{V4}/{rel}'] = f'{RES}/{rel[len("code/fe_v4/res/"):]}'
log = []
for rel, new in sorted(SWAP.items()):
    dst = f'{out}/{rel}'; assert os.path.exists(dst), rel; assert os.path.exists(new), new
    old = sha(dst); os.remove(dst); shutil.copyfile(os.path.realpath(new), dst); nh = sha(dst)
    log.append(dict(file=rel, source=os.path.realpath(new), sha256_original=old, sha256_ours=nh, changed=old != nh))
    if rel.startswith(V4 + '/'):
        key = rel[len(V4) + 1:]
        if key in man['files']: man['files'][key] = nh
os.remove(man_p)                                           # it is a hard link to the original: write a new file
json.dump(man, open(man_p, 'w'), indent=1)
json.dump(log, open(f'{out}/REPLACED_FILES.json', 'w'), indent=1)
bad = [r for r, h in man['files'].items() if sha(f'{out}/{V4}/{r}') != h]
assert not bad, bad
print(f'{len(log)} files swapped ({sum(x["changed"] for x in log)} changed bytes); MANIFEST re-pinned, all {len(man["files"])} entries verified -> {out}')
