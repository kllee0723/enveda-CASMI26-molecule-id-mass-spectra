"""(12-10 user "更正槽位名") Runtime labels of two e2e model slots named after models they no longer hold.

  slot MODEL12 / E2E12 / pcf12 / LP12_W   label "12-layer"   holds casmi26-e2e-dreams08b-r4prod = the dreams24 MAIN model (sha 6b5dee93)
  slot MODELC / votesc / LPC_W            label "clean 0.8B" holds the cont2 production weights (sha 6502cd04)
Only printed labels / step names change (logs, E2E STEP FAILED messages); identifiers, file names, weights and logic stay as they are
(they cross several encoded layers). Works on the e2e-alone driver (run_e2e.py) and the fusion driver (run_e2e18.py), at any nesting depth:
the labels contain no quotes, so they read the same inside the nested exec(compile('...')) literals.
  python ms2smiles/patch_nb_slot_labels.py IN.ipynb OUT.ipynb"""
import base64, json, lzma, re, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from patch_nb_e2e18_retry import string_after

# (old, new) applied in order; longer labels first so the generic ones only catch what is left
LABELS = [('12-layer model copied', 'dreams24 r4prod (slot MODEL12) model copied'),
          ('12-layer HF log P shard', 'dreams24 r4prod HF log P shard'),
          ('12-layer log P (HF)', 'dreams24 r4prod log P (HF)'),
          ('12-layer log P', 'dreams24 r4prod log P'),
          ('clean 0.8B model copied', 'cont2 prod (slot MODELC) model copied'),
          ('clean 0.8B vote shard', 'cont2 prod vote shard'),
          ('clean 0.8B hf shard', 'cont2 prod hf shard'),
          ('clean 0.8B log P', 'cont2 prod log P')]
DONE = []


def patch_driver(d):
    n = {}
    for o, w in LABELS:
        n[o] = d.count(o); d = d.replace(o, w)
    print('  labels replaced:', n)
    assert n['12-layer model copied'] >= 1 and n['12-layer HF log P shard'] >= 1 and n['clean 0.8B model copied'] >= 1, n
    compile(d, 'driver', 'exec'); DONE.append(n); return d


def walk(t):
    def b85(m):
        code = lzma.decompress(base64.b85decode(m.group(2))).decode(); new = walk(code)
        return m.group(0) if new == code else m.group(1) + base64.b85encode(lzma.compress(new.encode())).decode() + m.group(3)
    t = re.sub(r"(b85decode\(')([^']{1000,})(')", b85, t)
    mm = re.search(r"run_e2e(18)?\.py', 'w'\)", t)
    if mm and '12-layer model copied' in t:
        i = t.find(".write(", mm.start()); assert i > 0
        s, e, v = string_after(t, i + len('.write('))
        t = t[:s] + repr(patch_driver(v)) + t[e:]
    return t


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]; nb = json.load(open(src))
    for j, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); new = walk(s)
        if new != s: compile(new, f'cell{j}', 'exec'); c['source'] = new; print('driver in cell', j)
    assert len(DONE) == 1, DONE
    json.dump(nb, open(dst, 'w'), ensure_ascii=False, indent=1); print('wrote', dst)
