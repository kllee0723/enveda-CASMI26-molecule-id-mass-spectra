"""(12-11 goal "训mix4生产版") Swap mix4 -> mix4 PRODUCTION weights in an e2e notebook built on casmi26-e2e-mix4 (e.g. nb_e2e_d24m3pi_r5l).
The old dataset casmi26-e2e-mix4 stays attached (code files, wheels, formula_prior.json, tokenizer); a weights-only dataset
casmi26-e2e-mix4prod (model.safetensors + config.json of v13g_mix4prod checkpoint) is attached and copied OVER /tmp/e2e_model
right after the mix4 copy; the sha256 pin becomes the production one. Every replacement asserts its anchor count (== 1).
  python ms2smiles/patch_nb_mix4prod.py SRC_DIR OUT_DIR NEW_SLUG SHA256 [--header "markdown text"]
"""
import argparse, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_nb_e2e18_retry import string_after

OLD_SHA = '26c63d37643f87884e2b0f85c60082f16a687732b8d149e4f9c12f92ecc39b44'
DS = 'wuliaokaola/casmi26-e2e-mix4prod'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('slug'); ap.add_argument('sha'); ap.add_argument('--header', default='')
    a = ap.parse_args(); assert len(a.sha) == 64 and a.sha != OLD_SHA
    md = json.load(open(f'{a.src}/kernel-metadata.json')); nbf = f'{a.src}/{md["code_file"]}'; nb = json.load(open(nbf))
    cell = ''.join(nb['cells'][2]['source'])
    i = cell.find(".write(", cell.find("open('/kaggle/working/run_e2e.py', 'w')")); assert i > 0 and cell.count("open('/kaggle/working/run_e2e.py', 'w')") == 1
    s0, e0, c2 = string_after(cell, i + len('.write('))   # the rule-18 driver run_e2e.py, embedded as a string literal
    anchor = "shutil.copytree(D, MODEL, ignore=shutil.ignore_patterns('*.whl', '*.py'), dirs_exist_ok=True)\n"
    assert c2.count(anchor) == 1, c2.count(anchor)
    add = ("# (12-11 mix4prod) mix4 PRODUCTION weights (v13g_mix4prod: mix4 ckpt-78556 + 1 epoch on all real spectra incl. A/B + A/B-derived / LOTUS / COCONUT sims)\n"
           "# copied over the mix4 files (same architecture, tokenizer, code); the old dataset still provides code / wheels / formula_prior.json\n"
           "DM4P = os.path.dirname([p for p in glob.glob('/kaggle/input/**/model.safetensors', recursive=True) if 'casmi26-e2e-mix4prod' in p][0])\n"
           "for _f in ('model.safetensors', 'config.json'): shutil.copy2(os.path.join(DM4P, _f), os.path.join(MODEL, _f))\n"
           "print(f'mix4prod weights copied over mix4 from {DM4P}', flush=True)\n")
    c2 = c2.replace(anchor, anchor + add)
    assert c2.count(OLD_SHA) == 1, c2.count(OLD_SHA)
    c2 = c2.replace(OLD_SHA, a.sha)
    old_msg = "'stale dataset version mounted: wrong model weights'"
    assert c2.count(old_msg) == 1
    c2 = c2.replace(old_msg, "'mix4prod weights changed / not mounted'")
    # the formula_prior / test.parquet globs must not pick the new dataset up (it holds neither); model.safetensors globs by other slugs only
    assert c2.count("'casmi26-e2e-mix4' in p") == 1
    compile(c2, 'run_e2e', 'exec')
    cell = cell[:s0] + repr(c2) + cell[e0:]; compile(cell, 'cell2', 'exec'); nb['cells'][2]['source'] = cell
    if a.header:
        h = ''.join(nb['cells'][0]['source']); nb['cells'][0]['source'] = a.header.rstrip('\n') + '\n\n' + h
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.src):
        if f not in (md['code_file'], 'kernel-metadata.json', 'run_e2e.py') and os.path.isfile(f'{a.src}/{f}'): shutil.copy2(f'{a.src}/{f}', f'{a.out}/{f}')
    open(f'{a.out}/run_e2e.py', 'w').write(c2)   # local copy of the patched driver
    code = a.slug.split('/')[-1] + '.ipynb'
    json.dump(nb, open(f'{a.out}/{code}', 'w'), ensure_ascii=False, indent=1)
    md2 = dict(md, id=a.slug, title=a.slug.split('/')[-1], code_file=code)
    assert DS not in md2['dataset_sources']; md2['dataset_sources'] = md2['dataset_sources'] + [DS]
    json.dump(md2, open(f'{a.out}/kernel-metadata.json', 'w'), indent=1)
    print('built', a.out, '| slug', a.slug, '| datasets', len(md2['dataset_sources']), '| sha', a.sha[:8])


if __name__ == '__main__':
    main()
