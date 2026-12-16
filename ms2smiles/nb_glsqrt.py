"""(11-26 user "即使不换模型，下次提交起开方问题也是要修正的") GLACIER cosine query-scale fix for every submission notebook from now on:
the embedded gl_cos_kaggle.py compared the sqrt-scale GLACIER prediction with LINEAR query intensities (training / GLACIER eval / rank-ft all use
sqrt(I / max)). Patch = ONE line in the embedded script, after the query arrays are built:
    if len(ri) and ri.max() > 0: ri = np.sqrt(ri / ri.max())
(unconditional, no env; the rest of the embedded script unchanged -- the current repo gl_cos_kaggle.py is NOT embedded, it needs glacier_mce).
Finds _wf('gl_cos_kaggle.py', '<zlib+base64>') directly in a cell (e2e-alone notebooks) or inside lzma+base85 blobs (_b64.b85decode, fusion
notebooks: run_e2e18.py), recursively. Asserts exactly one patch site per embedded copy and that the decoded text differs only by that line.
Local A+B 800 (gl_cos_kaggle GL_QSQRT=1 = same line): beta 1.5 sqrt vs linear -0.0012 [-0.007, +0.005], npex +0.003, np +0.005, tims -0.005 -> keep beta 1.5.
  python ms2smiles/nb_glsqrt.py IN.ipynb OUT.ipynb   (also adds a header bullet under '## 4.' if present)
  or: import nb_glsqrt; n = nb_glsqrt.patch_nb(nb_dict)"""
import base64, json, lzma, re, sys, zlib
ANCHOR = "ri = np.asarray(r.ms2_normalized_intensities, float)[o]"
LINE = "    if len(ri) and ri.max() > 0: ri = np.sqrt(ri / ri.max())   # (11-26 query-scale fix) query on the sqrt scale like the GLACIER prediction"
MARK = '(11-26 query-scale fix)'
WF = re.compile(r"_wf\((\\?)'gl_cos_kaggle\.py\1', \1'([A-Za-z0-9+/=]+)\1'\)")   # plain, or inside a string literal with escaped quotes (fusion run_e2e18.py)
B85 = re.compile(r"_b64\.b85decode\('([^']+)'\)")
HEAD = ('- **（11-26 起所有提交）GLACIER 查询谱开方**：嵌入的 gl_cos_kaggle.py 查询强度改为 sqrt(I / max)，与 GLACIER 预测 / 训练口径一致'
        '（原为线性）；本地 A+B 800 β1.5 −0.001 [−0.007, +0.005]，npex +0.003；β 仍 1.5')


def fix_script(t):
    if MARK in t: return t, 0
    lines = t.split('\n'); k = [i for i, l in enumerate(lines) if ANCHOR in l]
    assert len(k) == 1, f'anchor found {len(k)}x'
    assert lines[k[0]].rstrip().endswith(ANCHOR), lines[k[0]]   # the anchor statement ends its line: the new line goes right after it
    ind = len(lines[k[0]]) - len(lines[k[0]].lstrip()); new = ' ' * ind + LINE.lstrip()
    out = '\n'.join(lines[:k[0] + 1] + [new] + lines[k[0] + 1:])
    assert out.replace(new + '\n', '', 1) == t
    return out, 1


def fix_text(s):
    n = 0
    def wf(m):
        nonlocal n
        q = m.group(1); t = zlib.decompress(base64.b64decode(m.group(2))).decode(); t2, k = fix_script(t); n += k
        if not k: return m.group(0)
        enc = base64.b64encode(zlib.compress(t2.encode(), 9)).decode(); assert zlib.decompress(base64.b64decode(enc)).decode() == t2
        return f"_wf({q}'gl_cos_kaggle.py{q}', {q}'{enc}{q}')"
    s = WF.sub(wf, s)
    def b85(m):
        nonlocal n
        t = lzma.decompress(base64.b85decode(m.group(1))).decode(); t2, k = fix_text(t); n += k
        if not k: return m.group(0)
        enc = base64.b85encode(lzma.compress(t2.encode())).decode(); assert lzma.decompress(base64.b85decode(enc)).decode() == t2
        return "_b64.b85decode('" + enc + "')"
    s = B85.sub(b85, s)
    return s, n


def patch_nb(nb):
    tot = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); s2, k = fix_text(s)
        if k: c['source'] = s2; tot += k; compile(s2, 'cell', 'exec')
    return tot


if __name__ == '__main__':
    nb = json.load(open(sys.argv[1])); n = patch_nb(nb); assert n >= 1, 'no embedded gl_cos_kaggle.py found'
    h = ''.join(nb['cells'][0]['source']); i = h.find('## 4.')
    if i >= 0:
        j = h.find('\n', i); nb['cells'][0]['source'] = h[:j + 1] + HEAD + '\n' + h[j + 1:]
    json.dump(nb, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1); print('patched', n, 'embedded copies ->', sys.argv[2])
