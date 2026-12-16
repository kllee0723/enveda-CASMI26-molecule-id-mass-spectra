"""Extract the FPNet inference sources exactly as shipped inside the e2e driver of a built notebook.

The two FPNet scripts that run on Kaggle are embedded as string constants in run_e2e.py / run_e2e18.py:
  FPTT_SRC -> fpnet_tt_kaggle.py (scores every candidate with f . z; --epochs 0 in all current submissions)
  FPZ_SRC  -> fp_query_z.py      (query z for the PubChem f . z top-300 candidate arm)
The embedded FPTT_SRC is NOT byte-identical to ms2smiles/fpnet_tt_kaggle.py at repo HEAD (HEAD gates the library load on --epochs > 0 and
has a --neg option); FPZ_SRC is identical to ms2smiles/fp_query_z.py. Checked 12-11: the e2e-alone r18r-r5m4p run_e2e.py and the fusion
m0531vlv notebook (lzma+base85 payload, 2 levels deep) carry the same two strings (sha256 equal).

  python ms2smiles/repro/fpnet/extract_shipped_fpnet_src.py <run_e2e.py> <out dir>
  (e.g. $C/kaggle_tt/nb_e2e_r18r_r5m4p/run_e2e.py -> writes <out>/shipped_fpnet_tt_kaggle.py, <out>/shipped_fp_query_z.py)
Not an original command; a helper written 12-11 for the reproducibility doc.
"""
import ast
import hashlib
import os
import sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
names = {'FPTT_SRC': 'shipped_fpnet_tt_kaggle.py', 'FPZ_SRC': 'shipped_fp_query_z.py'}
found = {}
for node in ast.walk(ast.parse(open(src).read())):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], 'id', None) in names:
        found[node.targets[0].id] = ast.literal_eval(node.value)
assert set(found) == set(names), f'missing: {set(names) - set(found)}'
for k, text in found.items():
    p = os.path.join(out, names[k])
    with open(p, 'w') as f:
        f.write(text)
    compile(text, p, 'exec')
    print(p, len(text), 'bytes, sha256', hashlib.sha256(text.encode()).hexdigest())
