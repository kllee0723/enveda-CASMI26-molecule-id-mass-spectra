"""(11-26 user "加fpnet缓存，按建议的新排期重新冒烟") New task schedule for the fusion e2e side, from the resource-monitor smokes (v2 / v3):
GPU 0 is idle during midx except its ~2 min GLACIER + ICEBERG forward-model stage (30 %, peak 7.1 GB), GPU 1 runs the whole e2e chain serially,
CPU (4 cores) 25-84 % busy. Patches applied to the e2e driver script (run_e2e18.py) inside the launcher cell of make_nb_fusion505.py:
  1 the FOURTH model's vote run (clean 0.8B; clean4 cell 3) starts at the very beginning on GPU 0 (vLLM gpu_mem 0.45 ~6.8 GB, + midx peak 7.1 GB
    < 15 GB), in parallel with the 12-layer / mix5 votes on the e2e GPU; at its old place the driver only waits for it (same deadline logic);
  2 the fourth model's HF log P starts right after the PubChem candidate union on GPU 0 in parallel with the mix4 / 12-layer / mix5 log P — only
    while midx is still running (after midx the 12-layer log P takes GPU 0 with vLLM 0.85 -> keep the old serial run then); collected at its
    old place (same 7.6 h cut);
  3 e2e CPU affinity: one core {3} -> two cores {2, 3} until midx is done (then all cores, unchanged);
  4 FPNet scoring subprocesses get PYTHONHASHSEED=0 (fpnet_tt_kaggle.py is otherwise non-deterministic run to run: Python set order; two runs with
    the seed are byte-identical); the library cache comes from the casmi26-fpnet-prodreal dataset (lib_* files next to the checkpoint).
patch(launcher) -> launcher; every edit asserts its anchor count."""
import re


def _rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:100]); return s.replace(old, new)


def _cell3(c):
    # 1: early 4th-model votes on GPU 0
    a = "# (11-26 clean4) clean 0.8B vote samples (32 per molecule)"; assert c.count(a) == 1
    blk = c[c.index(a):]; i0 = blk.index("    for k in range(N_GPU):\n"); i1 = blk.index("        pc.append(")
    i1 = blk.index('\n', i1) + 1; loop = blk[i0:i1]
    early = loop.replace("'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU']", "'CUDA_VISIBLE_DEVICES': '0'").replace("pc.append(", "_PCE.append(")
    early = _rep(early, "'--adaptive_vote', '0']", "'--adaptive_vote', '0', '--gpu_mem', '0.45']")
    early = early.replace("votec_{k}.log", "votec_{k}.log")
    head = ("# (11-26 sched) 4th model (clean 0.8B) votes on GPU 0 from the start, in parallel with the 12-layer / mix5 votes on the e2e GPU\n"
            "_PCE = []; _dlc = T_START + 75 * 60\nif CLEAN_VOTE:\n" + early + "    print('clean 0.8B votes started on GPU 0 (parallel)', flush=True)\n")
    c = _rep(c, "# (v6) 12-layer vote samples", head + "# (v6) 12-layer vote samples")
    c = _rep(c, "    _dlc = time.time() + 60 * 60\n    for k in range(N_GPU):\n", "    pc = list(_PCE)   # (11-26 sched) started on GPU 0 at the beginning\n    for k in ([] if _PCE else range(N_GPU)):\n")
    return c


def _driver(code):
    code = _rep(code, "os.sched_setaffinity(0, {3})", "os.sched_setaffinity(0, {2, 3})   # (11-26 sched) two cores")
    # cell 3 is exec'd from a string literal
    m = [l for l in code.split('\n') if l.startswith('    exec(compile("# Save & commit runs')]; assert len(m) == 1
    lit = re.match(r'    exec\(compile\((".*?"), ', m[0]).group(1); c3 = eval(lit); c3n = _cell3(c3)
    code = code.replace(lit, repr(c3n), 1); assert repr(c3n) in code
    # 2: early 4th-model log P on GPU 0 (midx still running only)
    a = "        print(f'pcf: candidates {sum(len(v) for v in _C.values())} for {len(_C)} molecules ({time.time() - _t0:.0f}s)', flush=True)\n"
    early = a + '''        _HCE = []   # (11-26 sched) 4th-model log P on GPU 0 right after the candidate union, parallel to the e2e-GPU log P runs (midx still running only)
        try:
            if CLEAN_LP and _late_gpu() != '0' and T_START + 7.5 * 3600 - time.time() > 15 * 60 and all(os.path.exists(f'/kaggle/working/e2e18/prompts{k}.json') for k in range(N_GPU)):
                for k in range(N_GPU):
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e18', D]), 'PYTHONUNBUFFERED': '1'}
                    cmd = [sys.executable, '-W', 'ignore', '/kaggle/working/e2e18/hf_prefix_score.py', '--model_dir', MODELC, '--prompts', f'/kaggle/working/e2e18/prompts{k}.json',
                           '--cands', '/kaggle/working/e2e18/pcf_union.csv', '--mode', 'prefix', '--dtype', 'float16', '--bs', '64', '--device', 'cuda',
                           '--out', f'/kaggle/working/e2e18/pcfc_{k}.csv.lp.json', '--deadline', str(T_START + 7.55 * 3600)]
                    _HCE.append(subprocess.Popen(cmd, env=env, stdout=open(f'/kaggle/working/e2e18/hfc_{k}.log', 'w'), stderr=subprocess.STDOUT))
                print('clean 0.8B log P started on GPU 0 (parallel)', flush=True)
        except Exception as _e:
            print('clean 0.8B early log P not started:', repr(_e), flush=True); _HCE = []
'''
    code = _rep(code, a, early)
    code = _rep(code, "                _tc = time.time(); _hc = []\n                for k in range(N_GPU):\n                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU'], 'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e18', D]), 'PYTHONUNBUFFERED': '1'}\n                    cmd = [sys.executable, '-W', 'ignore', '/kaggle/working/e2e18/hf_prefix_score.py', '--model_dir', MODELC,",
                "                _tc = time.time(); _hc = list(_HCE)   # (11-26 sched) already running on GPU 0 when _HCE\n                for k in ([] if _HCE else range(N_GPU)):\n                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU'], 'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e18', D]), 'PYTHONUNBUFFERED': '1'}\n                    cmd = [sys.executable, '-W', 'ignore', '/kaggle/working/e2e18/hf_prefix_score.py', '--model_dir', MODELC,")
    code = _rep(code, "if CLEAN_LP and _lp and _lc > 15 * 60:", "if _HCE or (CLEAN_LP and _lp and _lc > 15 * 60):")
    # 5 (11-26 user "1,2"): show whether the FPNet library cache is mounted next to the checkpoint (the v4 smoke built the library: 1,966 s)
    code = _rep(code, "print('FPNet TT: start', _ck, flush=True)",
                "print('FPNet TT: start', _ck, flush=True); _lcf = [f for f in ('lib_bits.npy', 'lib_keys.json', 'lib_forms.json') if os.path.exists(os.path.join(os.path.dirname(_ck), f))]; "
                "print('FPNet library cache:', 'FOUND ' + str(_lcf) if len(_lcf) == 3 else 'MISSING (library built from the index, ~20-30 min) ' + str(_lcf), flush=True)")
    # 6 (11-26 smoke pair: GL shard 1 "pip install failed ... No such file: /tmp/gl_site/.wheels/einops...") the two GLACIER shards installed their
    #   wheels into ONE site dir at the same time (race: the first cleans .wheels while the second installs -> that shard dies, half the molecules
    #   silently without GLACIER) -> one site dir per shard
    code = _rep(code, "'GL_SITE': '/tmp/gl_site'", "'GL_SITE': f'/tmp/gl_site_{_k}'")
    # 4: deterministic FPNet scoring
    code = _rep(code, "env={**os.environ, 'PYTHONPATH': SITE, 'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU'], 'OMP_NUM_THREADS': '2'}",
                "env={**os.environ, 'PYTHONPATH': SITE, 'CUDA_VISIBLE_DEVICES': os.environ['E2E18_GPU'], 'OMP_NUM_THREADS': '2', 'PYTHONHASHSEED': '0'}", n=2)
    compile(code, 'run_e2e18', 'exec'); compile(c3n, 'cell3', 'exec')
    return code


def patch(launcher):
    m = re.search(r"open\('/kaggle/working/e2e18/run_e2e18.py', 'w'\)\.write\((.*?)\)\n_comp", launcher, re.S); assert m
    code = eval(m.group(1)); new = _driver(code)
    out = launcher[:m.start(1)] + repr(new) + launcher[m.end(1):]
    compile(out, 'launcher', 'exec'); return out
