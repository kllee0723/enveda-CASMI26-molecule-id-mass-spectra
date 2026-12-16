"""(12-10 vlv smoke v1/v4 failed in cell 1) Make owner-based dataset selectors work under both Kaggle mount layouts.

Kaggle mounted vlv's inputs flat (/kaggle/input/<slug>/, no owner), while earlier kernels saw /kaggle/input/datasets/<owner>/<slug>/.
Two selectors depended on the owner being in the path:
  1. cell 1 assert: "taeyangg4" in filename and "casmi26-extlib-gnps-full" in filename -> fails (smoke error)
  2. V66AG cell 16 (lzma+b85 layer), APEX Source A: '/takumuhata/casmi26-extlib/' not in p -> silently stops excluding
     takumuhata extlib, whose shorter path then wins the key=len sort (midx would no longer be 0.531's)
Fix: drop the owner part ('/casmi26-extlib/' still excludes only takumuhata's extlib: gnps-full's dir is casmi26-extlib-gnps-full).
Slug collisions under the flat layout: none among the 43 sources (checked 12-10).

Usage: python ms2smiles/patch_nb_flat_layout.py NB.ipynb   (in place)
"""
import base64, hashlib, json, lzma, re, sys

S = lambda c: ''.join(c['source'])


def rep(s, old, new, n=1):
    assert s.count(old) == n, (old[:80], s.count(old))
    return s.replace(old, new)


def main(path):
    nb = json.load(open(path)); cells = nb['cells']
    # 1. cell-1 assert
    hit = [i for i, c in enumerate(cells) if '"taeyangg4" in filename and "casmi26-extlib-gnps-full" in filename' in S(c)]
    assert len(hit) == 1, hit
    c = cells[hit[0]]
    s = rep(S(c), '"taeyangg4" in filename and "casmi26-extlib-gnps-full" in filename',
            '"/casmi26-extlib-gnps-full/" in filename   # (12-10) owner not in the path under the flat mount layout')
    c['source'] = s.splitlines(keepends=True)
    # 2. V66AG cell 16 layer
    hit = [i for i, c in enumerate(cells) if S(c).startswith('# Upstream V66AG code cell 16')]
    assert len(hit) == 1, hit
    c = cells[hit[0]]; s = S(c)
    mb = re.search(r"b85decode\('([^']+)'\)", s)
    bb0 = lzma.decompress(base64.b85decode(mb.group(1)))
    old_sha = hashlib.sha256(bb0).hexdigest()
    body = rep(bb0.decode(), "'/takumuhata/casmi26-extlib/' not in p", "'/casmi26-extlib/' not in p", 3)
    compile(body, 'v66ag16', 'exec')
    bb = body.encode(); enc = base64.b85encode(lzma.compress(bb, preset=9 | lzma.PRESET_EXTREME)).decode()
    assert "'" not in enc
    s = s[:mb.start(1)] + enc + s[mb.end(1):]
    s = rep(s, f"'{old_sha}'", f"'{hashlib.sha256(bb).hexdigest()}'")
    s = rep(s, '# (m0531) APEX Source A globs skip takumuhata/casmi26-extlib',
            '# (12-10) owner-free path test, works under both mount layouts\n'
            '# (m0531) APEX Source A globs skip takumuhata/casmi26-extlib')
    c['source'] = s.splitlines(keepends=True)
    for c in cells:
        if c['cell_type'] == 'code':
            compile(S(c).replace('\n!', '\n#!').replace('\n%', '\n#%'), 'cell', 'exec')
    json.dump(nb, open(path, 'w'), indent=1, ensure_ascii=False)
    print('patched', path)


if __name__ == '__main__':
    main(sys.argv[1])
