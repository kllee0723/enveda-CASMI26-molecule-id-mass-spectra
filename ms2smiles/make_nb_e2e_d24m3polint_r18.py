"""(12-07 user "改": e2e-alone under SUBMISSION.md rule 18) d24m3polint with
  cell 1: pure library cosine search (lib_cosine_fallback.py, embedded) -> /kaggle/working/submission.csv FIRST (the fallback, ~1 min, CPU);
  cell 2: d24m3polint cells 1-6 converted into /kaggle/working/run_e2e.py (byte-identical code apart from: every stage deadline / timeout
          through E2E18_STAGE_DL, default OFF, as make_nb_fusion_codex1_d24m3.py; its submission.csv -> /kaggle/working/e2e/final_submission.csv),
          started as a background process group, log streamed into the notebook;
  the ONLY time check: not finished at T_START + 8.5 h -> process group killed, fallback kept; exit != 0 or invalid output -> fallback kept;
  else final_submission.csv (all molecule ids, non-empty) copied over submission.csv. No partial e2e (rule 17).
SMOKE build (as d24m3polint), kernel casmi26-e2e-d24m3polint-r18.  python ms2smiles/make_nb_e2e_d24m3polint_r18.py OUT_DIR [--base=DIR] [--slug=KS] [--header=MD]"""
import glob, json, os, re, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
arg = lambda k, d=None: next((x.split('=', 1)[1] for x in sys.argv[2:] if x.startswith(f'--{k}=')), d)   # (12-08) optional --base=DIR --slug=KS --header=MD
KS = arg('slug', 'casmi26-e2e-d24m3polint-r18')
S = arg('base', f'{K}/nb_e2e_d24m3polint'); P = glob.glob(f'{S}/*.ipynb'); assert len(P) == 1, P
nb = json.load(open(P[0])); meta = json.load(open(f'{S}/kernel-metadata.json')); assert len(nb['cells']) == 7, len(nb['cells'])


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:80], s.count(a)); return s.replace(a, b)


code = '\n\n'.join(''.join(nb['cells'][i]['source']) for i in range(1, 7))
assert code.count('/kaggle/working/submission.csv') == 8, code.count('/kaggle/working/submission.csv')   # 6 plain + 2 inside exec strings
assert 'final_submission' not in code
code = code.replace('/kaggle/working/submission.csv', '/kaggle/working/e2e/final_submission.csv')
# rule 18 transforms (same anchors / counts as the fusion driver: cell 3 3 abs + 4 rel, cell 5 19 abs, cell 6 2 abs)
_n = len(re.findall(r"T_START \+ [0-9.]+ \* (?:60|3600)", code)); assert _n == 24, _n
code = re.sub(r"T_START \+ ([0-9.]+ \* (?:60|3600))", r"_E2E18_DL(\1)", code)
_n = len(re.findall(r"time\.time\(\) \+ [0-9.]+ \* (?:60|3600)", code)); assert _n == 4, _n
code = re.sub(r"time\.time\(\) \+ ([0-9.]+ \* (?:60|3600))", r"_E2E18_DLR(\1)", code)
for _a, _b in (('timeout=1800)', 'timeout=_E2E18_TO(1800))'), ('timeout=1200)', 'timeout=_E2E18_TO(1200))'), ('q.wait(timeout=900)', 'q.wait(timeout=_E2E18_TO(900))'),
               ('STALL_S = 180  #', 'STALL_S = 180 if E2E18_STAGE_DL else 1e9  #')):
    code = rep(code, _a, _b)
assert 'T_START + ' not in code, [m.group(0) for m in re.finditer(r'T_START \+ [^,)]{0,30}', code)][:5]
code = ("import os\nos.makedirs('/kaggle/working/e2e', exist_ok=True)\n"
        "E2E18_STAGE_DL = os.environ.get('E2E18_STAGE_DL', '0') == '1'   # (12-07 rule 18) stage deadlines / timeouts: default OFF\n"
        "def _E2E18_DL(x):   # absolute stage deadline T_START + x; off -> 1e6 s away (12-08: 1e7 overflowed poll)\n    return T_START + (x if E2E18_STAGE_DL else 1e6)\n"
        "def _E2E18_DLR(x):   # relative stage deadline now + x; off -> 1e6 s away\n    import time as _t18; return _t18.time() + (x if E2E18_STAGE_DL else 1e6)\n"
        "def _E2E18_TO(x):   # subprocess timeout; off -> None\n    return x if E2E18_STAGE_DL else None\n") + code
compile(code, 'run_e2e', 'exec')

FB = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib_cosine_fallback.py')).read(); compile(FB, 'fb', 'exec')
C1 = ("# (12-07 rule 18) FALLBACK first: pure library cosine search over the competition train.parquet -> submission.csv (~1 min, CPU)\n"
      "import glob, os, subprocess, sys, time\nimport pandas as pd\nT_START = time.time()\n"
      "TEST = [p for p in glob.glob('/kaggle/input/**/test.parquet', recursive=True) if 'enveda' in p.lower()][0]\n"
      "TRAIN = os.path.join(os.path.dirname(TEST), 'train.parquet'); assert os.path.exists(TRAIN), TRAIN\n"
      f"open('/kaggle/working/lib_cosine_fallback.py', 'w').write({FB!r})\n"
      "_ids = list(dict.fromkeys(pd.read_parquet(TEST, columns=['molecule_id']).molecule_id.astype(str)))\n"
      "try:\n"
      "    r = subprocess.run([sys.executable, '/kaggle/working/lib_cosine_fallback.py', '--test', TEST, '--train', TRAIN, '--out', '/kaggle/working/submission.csv'],\n"
      "                       capture_output=True, text=True)\n"
      "    print(r.stdout[-2000:], r.stderr[-3000:], flush=True); assert r.returncode == 0, r.returncode\n"
      "    _fb = pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False); assert list(_fb.molecule_id) == _ids\n"
      "except Exception as _ex:   # never leave the notebook without a submission\n"
      "    print('LIBRARY FALLBACK FAILED:', repr(_ex), '-> placeholder C', flush=True)\n"
      "    pd.DataFrame({'molecule_id': _ids, 'smiles': ['C'] * len(_ids)}).to_csv('/kaggle/working/submission.csv', index=False)\n"
      "print(f'fallback submission written at {(time.time() - T_START) / 60:.1f} min', flush=True)\n")
compile(C1, 'c1', 'exec')
C2 = ("# (12-07 rule 18) e2e = d24m3polint cells 1-6 as a background process; the ONLY time check is T_START + 8.5 h\n"
      f"open('/kaggle/working/run_e2e.py', 'w').write({code!r})\n"
      "import shutil, signal, threading\n"
      "if os.path.exists('/kaggle/working/e2e/final_submission.csv'): os.remove('/kaggle/working/e2e/final_submission.csv')\n"
      "E2E_LOG = open('/kaggle/working/e2e_run.log', 'w')\n"
      "E2E_PROC = subprocess.Popen([sys.executable, '-u', '/kaggle/working/run_e2e.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n"
      "                            bufsize=1, start_new_session=True)\n"
      "def _pump():\n"
      "    for _l in E2E_PROC.stdout:\n"
      "        E2E_LOG.write(_l); E2E_LOG.flush(); print(_l, end='', flush=True)\n"
      "_th = threading.Thread(target=_pump, daemon=True); _th.start()\n"
      "while E2E_PROC.poll() is None and time.time() < T_START + 8.5 * 3600:\n    time.sleep(30)\n"
      "E2E_FALLBACK = None\n"
      "if E2E_PROC.poll() is None:\n"
      "    os.killpg(E2E_PROC.pid, signal.SIGKILL); E2E_PROC.wait(); E2E_FALLBACK = 'e2e not finished at 8.5 h'\n"
      "elif E2E_PROC.returncode != 0:\n    E2E_FALLBACK = f'e2e driver exit {E2E_PROC.returncode}'\n"
      "_th.join(timeout=60)\n"
      "if not E2E_FALLBACK:\n"
      "    try:\n"
      "        _e = pd.read_csv('/kaggle/working/e2e/final_submission.csv', dtype=str, keep_default_na=False)\n"
      "        assert list(_e.columns) == ['molecule_id', 'smiles'] and list(_e.molecule_id) == _ids and (_e.smiles.str.len() > 0).all()\n"
      "    except Exception as _ex:\n        E2E_FALLBACK = f'e2e output invalid: {_ex!r}'\n"
      "if E2E_FALLBACK:\n    print('E2E FALLBACK -> library-cosine submission:', E2E_FALLBACK, flush=True)\n"
      "else:\n    shutil.copy('/kaggle/working/e2e/final_submission.csv', '/kaggle/working/submission.csv'); print('e2e finished: e2e submission', flush=True)\n"
      "print(f'done at {(time.time() - T_START) / 3600:.2f} h', flush=True)\n")
compile(C2, 'c2', 'exec')
H = ''.join(nb['cells'][0]['source']).split('\n')
H[0] = '# CASMI 2026 — e2e 单独版 d24m3polint-r18 = d24m3polint + 提交契约规则 18（阶段超时默认关闭，8.5 h 外层检查，谱库余弦检索回退）（12-07）'
H.insert(1, '\n## 规则 18（12-07）\n- 第 1 格：先跑纯谱库余弦检索（train.parquet，同电离模式、中性质量 10 ppm 内，sqrt 余弦取最大，不足 25 个按质量最近补齐），写 submission.csv 作为回退。\n'
            '- 第 2 格：原第 1–6 格整份转成后台脚本 run_e2e.py，阶段截止/超时全部默认关闭（E2E18_STAGE_DL=0）。e2e 结果写 e2e/final_submission.csv。\n'
            '- 唯一时间检查：T_START + 8.5 h 未结束 → 杀掉进程组，保留检索回退；退出码 ≠ 0 或输出不全 → 同样回退；否则用 e2e 结果覆盖。不写部分 e2e（规则 17）。\n'
            '- 预期 LB：e2e 正常完成时与 d24m3polint 相同（0.536，同一代码、同一种子）；回退时 ≈ 谱库检索水平。\n')
nb['cells'] = [nb['cells'][0], {'cell_type': 'code', 'metadata': {}, 'source': C1, 'outputs': [], 'execution_count': None},
               {'cell_type': 'code', 'metadata': {}, 'source': C2, 'outputs': [], 'execution_count': None}]
nb['cells'][0]['source'] = open(arg('header')).read() if arg('header') else '\n'.join(H)   # (12-08) --header: rule-15 header replaces cell 0
assert len(json.dumps(nb, ensure_ascii=False).encode()) < 1_000_000, 'Kaggle source limit'
meta['id'] = f'wuliaokaola/{KS}'; meta['title'] = KS; meta['code_file'] = f'{KS}.ipynb'; meta.pop('id_no', None)
json.dump(nb, open(f'{out}/{KS}.ipynb', 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
open(f'{out}/run_e2e.py', 'w').write(code)   # for local inspection
print('built', out, 'size', len(json.dumps(nb, ensure_ascii=False).encode()))
