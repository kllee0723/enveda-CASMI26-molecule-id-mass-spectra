"""(12-12 goal: every external dependency rebuilt / checked and replaced by our own dataset) Swap the dataset_sources of a midx2 build to the
wuliaokaola/casmi26-midx2-* own datasets that are finished. Each own dataset keeps one folder named after the original dataset
(`<own>/<original slug>/...`), because the notebook locates files by `**/<original slug>/<file>` / dataset_dir(<original slug>, marker),
so only kernel-metadata changes; notebook code is untouched, EXCEPT (12-12) the frozen cell 26 sha pin of fpnet_fold0.pt when the
fold-safe FPNet is swapped (our fold0 retrain has a new sha; the pin is moved to it, FROZEN_SHA256 re-pinned).
  python ms2smiles/make_nb_midx2_own.py IN_DIR OUT_DIR NEW_SLUG [--header=MD]"""
import ast, base64, hashlib, json, lzma, os, re, shutil, sys

OWN = {   # original -> own (finished and uploaded; see midx2_deps.md)
    'samartalwar/casmi-2026-spectral-library-massbankharmonized': 'wuliaokaola/casmi26-midx2-massbankharmonized',
    'sanpier/casmi-spectrum-model-v1': 'wuliaokaola/casmi26-midx2-spectrum-model-v1',
    'bgunshui/casmi26-scorer-v2-model': 'wuliaokaola/casmi26-midx2-scorer-v2',
    'ahmedberatozer/casmi26-glacier': 'wuliaokaola/casmi26-midx2-glacier',
    'ahmedberatozer/casmi26-iceberg': 'wuliaokaola/casmi26-midx2-iceberg',
    'ishankarnick/casmi26-vt0': 'wuliaokaola/casmi26-midx2-vt0',
    'ishankarnick/casmi-scorer-x1full': 'wuliaokaola/casmi26-midx2-x1full',
    'taeyangg4/casmi26-extlib-gnps-full': 'wuliaokaola/casmi26-midx2-extlib-gnps-full',
    'dmitriigluzdov/casmi26-natural-product-knowledge-table': 'wuliaokaola/casmi26-midx2-np-knowledge-table',   # 12-12 15:2x NP table rebuilt (scoring columns identical, published row order)
    'beaachcities/casmi26-e2e-cont2prod-08b': 'wuliaokaola/casmi26-e2e-cont2prod-08b',   # 12-13 cont2 production retrained by us from the 11-30 kit (private; e2e driver sha pin moved)
    'dmitriigluzdov/casmi26-pubchem-popularity-prior': 'wuliaokaola/casmi26-pubchem-popularity-prior',   # 12-13 annotation arrays rebuilt on the 12-12 PubChem (user option B); tier / CID maps original
    'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets': 'wuliaokaola/casmi26-midx2-v4g',   # 12-12 21:58 retrained FPNet A/B, fe_D, full1, ranker_v4b + res tables; MANIFEST re-pinned
    'dmitriigluzdov/casmi26-fold-safe-fpnet': 'wuliaokaola/casmi26-midx2-fold-safe-fpnet',   # 12-12 fold0 retrained (hold MRR 0.7875 vs 0.7898)
}
src, out, slug = sys.argv[1:4]
hdr = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--header=')), None)
md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))
ds = list(md['dataset_sources']); swapped = []
for i, d in enumerate(ds):
    if d in OWN: ds[i] = OWN[d]; swapped.append(d)
assert len(set(ds)) == len(ds)
FS_OLD, FS_NEW = 'ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0', 'dd158c28006325b6173bc6e994104eac1b2370f501c88803ef3ebf3f7424733b'
if 'dmitriigluzdov/casmi26-fold-safe-fpnet' in swapped:   # frozen 26: assert sha256(fpnet_fold0.pt) == pin -> our retrained checkpoint
    B85 = re.compile(r"_v66ag_b64\.b85decode\('([^']+)'\)")
    HSH = re.compile(r"_v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")
    hit = []
    for i, c in enumerate(nb['cells']):
        t = ''.join(c['source']); m = B85.search(t)
        if c['cell_type'] == 'code' and m and t.count('_v66ag_b64.b85decode(') == 1:
            body = lzma.decompress(base64.b85decode(m.group(1))).decode()
            if 'FROZEN_B64 = ' in body: hit.append((i, t, m, body))
    assert len(hit) == 1
    ci, t, m, body = hit[0]
    fl = [l for l in body.split('\n') if l.startswith('FROZEN_B64 = ')]; assert len(fl) == 1
    raw = base64.b64decode(ast.literal_eval(fl[0][len('FROZEN_B64 = '):]))
    old_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'", body, re.M).group(1); assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw); f26 = ''.join(fz['cells'][26]['source'])
    assert f26.count(FS_OLD) == 1 and sum(''.join(c['source']).count(FS_OLD) for c in fz['cells']) == 1
    fz['cells'][26]['source'] = f26.replace(FS_OLD, FS_NEW) + "   # (midx2 own) wuliaokaola/casmi26-midx2-fold-safe-fpnet: our fold0 retrain\n"
    compile(''.join(fz['cells'][26]['source']), 'frozen26', 'exec')
    # frozen 54 (V43 receipt) asserts every slug of V43_DATASET_SOURCES is mounted: swapped originals -> their own slugs
    f54 = ''.join(fz['cells'][54]['source']); n54 = 0
    for o in swapped:
        if f"'{o}'" in f54:
            assert f54.count(f"'{o}'") == 1; f54 = f54.replace(f"'{o}'", f"'{OWN[o]}'"); n54 += 1
    assert n54 >= 1; compile(f54, 'frozen54', 'exec'); fz['cells'][54]['source'] = f54
    print(f'frozen 54 V43 receipt: {n54} slug(s) swapped to own datasets')
    new_raw = json.dumps(fz, ensure_ascii=False).encode(); new_sha = hashlib.sha256(new_raw).hexdigest()
    body = body.replace(fl[0], 'FROZEN_B64 = ' + repr(base64.b64encode(new_raw).decode()), 1)
    body = re.sub(r"^(FROZEN_SHA256 = )'[0-9a-f]{64}'(.*)$",
                  lambda q: f"{q.group(1)}'{new_sha}'{q.group(2) + ';' if '#' in q.group(2) else '   #'} (midx2 own) fold-safe pin, was {old_sha[:12]}",
                  body, count=1, flags=re.M)
    compile(body, f'cell{ci}', 'exec')
    t2 = t[:m.start(1)] + base64.b85encode(lzma.compress(body.encode(), preset=9 | lzma.PRESET_EXTREME)).decode() + t[m.end(1):]
    h = HSH.search(t).group(1); assert t2.count(h) == 1
    nb['cells'][ci]['source'] = t2.replace(h, hashlib.sha256(body.encode()).hexdigest())
    print(f'fold-safe pin moved: frozen {old_sha[:12]} -> {new_sha[:12]}')
C2P_OLD, C2P_NEW = '6502cd049eb43c9a3c47f86a392aec6657d4de42aebdfbde215a02f66b189a10', 'fe62305de304d5987a9015bca6a4a595ca99c476ab6f6493dbdd1e7a3a7a4655'
if 'beaachcities/casmi26-e2e-cont2prod-08b' in swapped:   # e2e driver (cell 3 lzma blob -> run_e2e18.py literal) asserts the cont2prod weights' sha256
    import re as _re
    _hit = []
    for i, c in enumerate(nb['cells']):
        t = ''.join(c['source'])
        if c['cell_type'] != 'code': continue
        for mm in _re.finditer(r"b85decode\('([^']+)'\)", t):
            bb = lzma.decompress(base64.b85decode(mm.group(1))).decode()
            if C2P_OLD in bb: _hit.append((i, t, mm, bb))
    assert len(_hit) == 1, len(_hit)
    i, t, mm, bb = _hit[0]; assert bb.count(C2P_OLD) == 1
    bb = bb.replace(C2P_OLD, C2P_NEW); compile(bb, 'cell3', 'exec')
    blob = base64.b85encode(lzma.compress(bb.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
    nb['cells'][i]['source'] = t[:mm.start(1)] + blob + t[mm.end(1):]
    print('cont2prod sha pin moved: 6502cd04 -> fe62305d (cell', i, ')')
md.update(dataset_sources=ds, id='wuliaokaola/' + slug, title=slug, code_file=slug + '.ipynb')
if hdr:
    assert nb['cells'][0]['cell_type'] == 'markdown'; nb['cells'][0]['source'] = open(hdr).read()
os.makedirs(out, exist_ok=True)
json.dump(nb, open(f'{out}/{md["code_file"]}', 'w'), ensure_ascii=False, indent=1)
json.dump(md, open(f'{out}/kernel-metadata.json', 'w'), indent=2)
print('swapped', len(swapped), 'of', len(ds), 'datasets:', swapped)
print('still original:', [d for d in ds if not d.startswith('wuliaokaola/')])
