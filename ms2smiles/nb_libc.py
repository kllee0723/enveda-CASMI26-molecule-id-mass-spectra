"""(11-27 user "第 1 名是甲烷 "C" 的问题能修的话，下次提交时修一下") methane placeholder fix for every submission notebook from now on.
infer_e2e.py fills molecules without an e2e result with 'C' (reindex(...).fillna('C')); the embedded lib_overlay.py (--mode bonus) keeps that 'C'
at index 0 (score 1/3) above the library hit (0 + bonus_d 0.05) -> e2e lists 'C;<library hit>': rank 1 = methane (16 Da, never an answer:
test mass 157-1,159 Da). Seen in every smoke (molecules outside the smoke subset); in a scoring run it hits every molecule e2e did not finish.
Patch of the embedded lib_overlay.py (two edits, both asserted):
  1 L0 = [s for s in str(v).split(';') if s and s != 'C']     (placeholder dropped before re-ranking)
  2 out.append(';'.join(top[:25]) or 'C')                      (x2; an empty list stays the old 'C' placeholder)
Finds open('/tmp/lib_overlay.py', 'w').write(_zl.decompress(_b64.b64decode('<zlib+b64>'))) directly in a cell (e2e-alone) or inside lzma+base85
blobs with escaped quotes (fusion run_e2e18.py), recursively.
  python ms2smiles/nb_libc.py IN.ipynb OUT.ipynb   or: import nb_libc; n = nb_libc.patch_nb(nb_dict)"""
import base64, json, lzma, re, sys, zlib
MARK = '(11-27 methane placeholder fix)'
A1, B1 = "L0 = [s for s in str(v).split(';') if s]; lb =", "L0 = [s for s in str(v).split(';') if s and s != 'C']; lb ="
A2, B2 = "out.append(';'.join(top[:25]))", "out.append(';'.join(top[:25]) or 'C')"
WF = re.compile(r"open\((\\?)'/tmp/lib_overlay\.py\1', \1'w\1'\)\.write\(_zl\.decompress\(_b64\.b64decode\(\1'([A-Za-z0-9+/=]+)\1'\)\)")
B85 = re.compile(r"_b64\.b85decode\('([^']+)'\)")
HEAD = ('- **（11-27 起所有提交）e2e 占位符甲烷 "C" 不再占第 1 名**：嵌入的 lib_overlay.py 读入时去掉 e2e 未出结果时填的 "C"'
        '（原先 bonus 模式下 "C" 得 1/3 分，排在谱库命中之前），列表为空时仍写 "C"')


def fix_script(t):
    if MARK in t: return t, 0
    assert t.count(A1) == 1 and t.count(A2) == 2, (t.count(A1), t.count(A2))
    lines = t.split('\n'); k = [i for i, l in enumerate(lines) if A1 in l][0]; ind = len(lines[k]) - len(lines[k].lstrip())
    lines.insert(k, ' ' * ind + f"# {MARK} drop the e2e placeholder 'C' (methane) before re-ranking; an empty list is written as 'C'")
    out = '\n'.join(lines).replace(A1, B1).replace(A2, B2)
    assert out.count(B1) == 1 and out.count(B2) == 2
    compile(out, 'lib_overlay', 'exec'); return out, 1


def fix_text(s):
    n = 0
    def wf(m):
        nonlocal n
        q = m.group(1); t = zlib.decompress(base64.b64decode(m.group(2))).decode(); t2, k = fix_script(t); n += k
        if not k: return m.group(0)
        enc = base64.b64encode(zlib.compress(t2.encode(), 9)).decode(); assert zlib.decompress(base64.b64decode(enc)).decode() == t2
        return m.group(0).replace(m.group(2), enc)
    s = WF.sub(wf, s)
    def b85(m):
        nonlocal n
        t = lzma.decompress(base64.b85decode(m.group(1))).decode(); t2, k = fix_text(t); n += k
        if not k: return m.group(0)
        enc = base64.b85encode(lzma.compress(t2.encode())).decode(); assert lzma.decompress(base64.b85decode(enc)).decode() == t2
        return "_b64.b85decode('" + enc + "')"
    s = B85.sub(b85, s)
    return s, n


def check_nb(nb):
    """number of embedded lib_overlay.py copies and how many carry the fix"""
    tot = ok = 0
    def walk(s):
        nonlocal tot, ok
        for m in WF.finditer(s):
            t = zlib.decompress(base64.b64decode(m.group(2))).decode(); tot += 1; ok += MARK in t and B1 in t and t.count(B2) == 2
        for m in B85.finditer(s): walk(lzma.decompress(base64.b85decode(m.group(1))).decode())
    for c in nb['cells']:
        if c['cell_type'] == 'code': walk(''.join(c['source']))
    return tot, ok


def patch_nb(nb):
    tot = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); s2, k = fix_text(s)
        if k: c['source'] = s2; tot += k; compile(s2, 'cell', 'exec')
    return tot


if __name__ == '__main__':
    nb = json.load(open(sys.argv[1])); n = patch_nb(nb); t, ok = check_nb(nb); assert t >= 1 and ok == t, (n, t, ok)
    h = ''.join(nb['cells'][0]['source']); i = h.find('## 4.')
    if i >= 0 and n:
        j = h.find('\n', i); nb['cells'][0]['source'] = h[:j + 1] + HEAD + '\n' + h[j + 1:]
    json.dump(nb, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1); print('patched', n, 'embedded copies ->', sys.argv[2])
