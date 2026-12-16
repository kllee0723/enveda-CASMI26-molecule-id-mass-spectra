"""(12-12 user: "为什么要把代码编码后嵌入notebook ... 根本无法阅读" -> "按这个顺序来") Readable copy of a built Kaggle notebook.

Every encoded layer is unpacked into plain .py files so a build can be read and diffed:
  cNN.py              notebook code cell NN as it runs (a `_midx_cell(n, blob)` wrapper is replaced by the cell body)
  cNN_inner_K.py      V66AG lossless blobs (lzma + base85) inside cell NN, decoded
  frozen/fNN.py       cells of the frozen pipeline notebook (FROZEN_B64, run by runner.py in a subprocess)
  e2e/run_e2e18.py    the e2e driver written by cell 3
  e2e/<name>.py       zlib+base64 modules the driver writes (named after their target file when it can be read from the
                      code, otherwise after line/column)
  e160.py             the zlib-embedded e160 cell
  INDEX.md            what is where, with sha256 of each file
Nothing is executed. Output is deterministic: the same notebook gives the same files.

  python ms2smiles/decode_nb.py NOTEBOOK_DIR_OR_IPYNB OUT_DIR
"""
import ast, base64, glob, hashlib, json, lzma, os, re, sys, zlib

src, out = sys.argv[1:3]
ipynb = src if src.endswith('.ipynb') else glob.glob(os.path.join(src, '*.ipynb'))[0]
nb = json.load(open(ipynb))
os.makedirs(out, exist_ok=True)
index = []


def save(rel, text, what):
    p = os.path.join(out, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(text)
    index.append((rel, what, hashlib.sha256(text.encode()).hexdigest()[:12], text.count('\n') + 1))


def zlib_modules(text, prefix, where):
    """zlib+base64 literals ('eN...') inside text -> files; name from `open(<...>/name, 'w').write(...)` or a dict key."""
    n = 0
    for m in re.finditer(r"'(eN[A-Za-z0-9+/=]{800,})'", text):
        try:
            body = zlib.decompress(base64.b64decode(m.group(1))).decode()
        except Exception:
            continue
        before = text[max(0, m.start() - 300):m.start()]
        names = re.findall(r"([A-Za-z0-9_]+\.(?:py|json))", before)
        name = names[-1] if names else f'L{text.count(chr(10), 0, m.start()) + 1}_C{m.start()}.py'
        rel = f'{prefix}/{name}'
        k = 2
        while any(r == rel for r, *_ in index):
            rel = f'{prefix}/{os.path.splitext(name)[0]}_{k}{os.path.splitext(name)[1]}'; k += 1
        save(rel, body, f'zlib module in {where}'); n += 1
    return n


for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    m = re.search(r"_midx_cell\((\d+), '([^']+)'", s)
    if m:
        s = lzma.decompress(base64.b85decode(m.group(2))).decode()
    save(f'c{i:02d}.py', s, 'notebook cell' + (' (midx strict wrapper body)' if m else ''))
    for k, mm in enumerate(re.finditer(r"b85decode\('([^']+)'\)", s)):
        try:
            b = lzma.decompress(base64.b85decode(mm.group(1))).decode()
        except Exception:
            continue
        fl = [l for l in b.split('\n') if l.startswith('FROZEN_B64 = ')]
        if fl:
            fz = json.loads(base64.b64decode(ast.literal_eval(fl[0][len('FROZEN_B64 = '):])))
            for j, fc in enumerate(fz['cells']):
                if fc['cell_type'] == 'code':
                    save(f'frozen/f{j:02d}.py', ''.join(fc['source']), f'frozen pipeline cell {j} (in cell {i})')
            b = b.replace(fl[0], "FROZEN_B64 = '...'   # decoded into frozen/")
        save(f'c{i:02d}_inner_{k}.py', b, f'lzma blob {k} in cell {i}')
        for node in ast.walk(ast.parse(b)):   # the e2e driver: open('.../run_e2e18.py', 'w').write('<source>')
            if (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'write' and node.args
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and len(node.args[0].value) > 50000):
                drv = node.args[0].value
                save('e2e/run_e2e18.py', drv, f'e2e driver written by cell {i}')
                zlib_modules(drv, 'e2e', 'e2e driver')
    z = re.search(r"_E160_CELL35_Z = '([^']+)'", s)
    if z:
        save('e160.py', zlib.decompress(base64.b64decode(z.group(1))).decode(), f'e160 cell embedded in cell {i}')
    if not m:
        zlib_modules(s, f'c{i:02d}_modules', f'cell {i}')

with open(os.path.join(out, 'INDEX.md'), 'w') as f:
    f.write(f'# Decoded {os.path.basename(ipynb)}\n\nsha256 of the notebook: {hashlib.sha256(open(ipynb, "rb").read()).hexdigest()}\n\n')
    f.write('| file | what | sha256[:12] | lines |\n|---|---|---|---|\n')
    for rel, what, h, n in index:
        f.write(f'| {rel} | {what} | {h} | {n} |\n')
print(f'{len(index)} files -> {out}')
