"""(12-12 midx2) Local midx-only copy of an m0531-line fusion notebook (as the 12-08 nb_m0531_local/m0531_gpu.ipynb):
  cell 2: the 2-GPU assert -> >= 1 (one local GPU);
  cell 3: e2e file checks / compile cache / e2e launcher / CPU affinity -> a stub, e2e never started (E2E_PROC None:
          the fusion cell keeps the midx lists, no driver.pid: every GPU-lend code path stays inactive).
Everything else (midx cells 4-47, fusion cell 48 incl. its final check) runs unchanged.
  python ms2smiles/local_midx_harness.py IN.ipynb OUT.ipynb"""
import json, sys

src, dst = sys.argv[1:3]
nb = json.load(open(src)); c = nb['cells']
s2 = ''.join(c[2]['source']); assert c[2]['cell_type'] == 'code' and s2.count('cuda.device_count() == 2') == 1, 'cell 2'
c[2]['source'] = s2.replace('cuda.device_count() == 2', 'cuda.device_count() >= 1')
s3 = ''.join(c[3]['source'])
import base64, lzma, re
_b3 = ''.join(lzma.decompress(base64.b85decode(m.group(1))).decode() for m in re.finditer(r"b85decode\('([^']+)'\)", s3))
assert c[3]['cell_type'] == 'code' and 'E2E_T0' in s3 + _b3 and 'E2E_RERUN' in s3 + _b3, 'cell 3 is not the e2e launcher cell'
c[3]['source'] = ("# (local midx-only harness) cell 3 (e2e checks, compile cache, e2e launcher, CPU affinity) replaced: e2e never started\n"
                  "import time as _time, os as _os\n"
                  "E2E_T0 = _time.time(); FAST_STOP = False; E2E_PROC = None; E2E_SMOKE = False; E2E_RERUN = True\n"
                  "_os.makedirs('/kaggle/working/e2e18', exist_ok=True); open('/kaggle/working/e2e18/driver.log', 'w').close()\n"
                  "E2E_LOG = open(_os.devnull, 'w')   # fusion cell 48 flushes it and prints driver.log outside its try block\n")
for i, x in enumerate(c):
    if x['cell_type'] == 'code':
        compile(''.join(x['source']), f'c{i}', 'exec')
json.dump(nb, open(dst, 'w'), ensure_ascii=False, indent=1)
print('local midx-only harness ->', dst)
