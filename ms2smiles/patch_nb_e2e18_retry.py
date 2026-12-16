"""(12-08 user "改") retry-once rule for the rule-18 e2e driver (run_e2e.py, embedded in the e2e-alone and the fusion notebooks).
Every step that used to "fail -> skip / keep going" now:
  - subprocess steps (vote / main / top-up sampling shards, F2 fingerprints, FPNet query z, 12-layer / mix4 / mix5 / cont2 log P,
    Qwen prompt rebuild, vLLM union scoring, GLACIER shards, FPNet TT, library overlay): failure = non-zero exit, killed, or a missing
    output file. The failed shards (only those) run once more after their partial outputs are deleted, printing a fixed line
    'RETRY <step> ...' (the smoke check treats RETRY as an error). The retry runs only when the time left before T_START + 8.4 h
    covers 1.2 x the first attempt; a second failure, or no time -> 'E2E STEP FAILED: <step>' + SystemExit.
  - in-process steps (top-up merge, DB rerank, the pcf body, FPNet TT read): deterministic on the same inputs and partly not
    idempotent (files renamed in place) -> no retry, E2E STEP FAILED + SystemExit at once.
  - time/config skips of a weighted term (12-layer / mix5 / cont2 log P, FPNet TT, GLACIER, pcf, library) -> E2E STEP FAILED.
SystemExit is a BaseException: it passes every `except Exception` of the driver -> run_e2e.py exits non-zero -> the rule-18 wrapper keeps
the fallback (e2e-alone: library cosine; fusion: midx only). Kept as they are: the SCORE MANIFEST (diagnostic, no score effect), the
designed substitutes 'pcf HF coverage < 90 % -> vLLM fallback' and 'mix4 log P (FALLBACK ...)' (logged, computed, not skipped).
Walks cell text, b85+lzma pinned sources, zlib+b64 files and string literals; asserts the anchor counts.
  python ms2smiles/patch_nb_e2e18_retry.py NOTEBOOK.ipynb"""
import ast, base64, io, json, lzma, re, sys, tokenize, zlib

MARK = 'PCF FAILED or skipped: lists kept'
DONE = []

HELPERS = r'''
# (12-08 user "改") retry-once rule (ms2smiles/patch_nb_e2e18_retry.py): a failed step prints 'RETRY <step>' and its failed shards run once
# more when the time left covers 1.2 x the first attempt; a second failure / no time -> 'E2E STEP FAILED' + SystemExit = the whole e2e fails
# (SystemExit passes every `except Exception`; the rule-18 wrapper keeps the fallback)
import shlex as _shl18
_E2E18_END = T_START + float(os.environ.get('E2E18_END_H', '8.4')) * 3600
def _e2e18_fail(step, why):
    print(f'E2E STEP FAILED: {step}: {why}', flush=True); raise SystemExit(f'E2E STEP FAILED: {step}: {why}')
def _e2e18_popen(cmd, env=None, log=None):
    q = subprocess.Popen(cmd, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT); q._r18 = (cmd, env, log, time.time()); return q
def _e2e18_clean(cmd, env):   # partial outputs of a failed attempt (infer_e2e appends to its dumps): --out and dump files, <out stem>.*; logs kept
    t = _shl18.split(cmd[2]) if list(cmd[:2]) == ['bash', '-c'] else [str(x) for x in cmd]
    outs = [t[i + 1] for i, a in enumerate(t[:-1]) if a in ('--out', '--dump_all', '--dump_plan', '--dump_prompts', '--ll_dump', '--debug_out')]
    outs += [(env or {}).get('E2E_VOTE_DUMP')] if (env or {}).get('E2E_VOTE_DUMP') else []
    for o in outs:
        for f in set(glob.glob(o) + glob.glob(o + '.*') + (glob.glob(o[:-4] + '.*') if o.endswith('.csv') else [])):
            if not f.endswith('.log') and os.path.isfile(f): os.remove(f)
def _e2e18_check(step, procs, need=None):
    """procs: list of _e2e18_popen processes or (k, process); need(k) -> files a good run leaves. Failed shards re-run once (in place in procs)."""
    for a in (1, 2):
        bad = []
        for j, it in enumerate(procs):
            k, q = it if isinstance(it, tuple) else (j, it)
            if q.poll() is None: q.kill()
            q.wait(); miss = [f for f in (need(k) if need else []) if not os.path.exists(f)]
            if q.returncode != 0 or miss: bad.append((j, k, q, f'exit {q.returncode}' + (f', missing {miss}' if miss else '')))
        if not bad: return procs
        if a == 2: _e2e18_fail(step, '; '.join(f'shard {k} {w}' for _, k, _, w in bad) + ' (after the retry)')
        for j, k, q, w in bad:
            cmd, env, log, t0 = q._r18; el = time.time() - t0
            print(f'RETRY {step} shard {k}: {w} | first attempt {el:.0f}s, time left {_E2E18_END - time.time():.0f}s | log tail:',
                  open(log, errors='replace').read()[-600:], flush=True)
            if time.time() + 1.2 * el > _E2E18_END: _e2e18_fail(step, f'shard {k} {w}; no time for a retry')
            _e2e18_clean(cmd, env); open(log, 'a').write(f'\n===== RETRY {step} shard {k} =====\n')
            q2 = subprocess.Popen(cmd, env=env, stdout=open(log, 'a'), stderr=subprocess.STDOUT); q2._r18 = (cmd, env, log, time.time())
            procs[j] = (k, q2) if isinstance(procs[j], tuple) else q2
        while any((it[1] if isinstance(it, tuple) else it).poll() is None for it in procs) and time.time() < _E2E18_END: time.sleep(10)
def _e2e18_run(step, cmd, need=(), **kw):   # need='out': the file after --out
    need = [cmd[cmd.index('--out') + 1]] if need == 'out' else need
    for a in (1, 2):
        t0 = time.time(); r = None
        try:
            r = subprocess.run(cmd, **kw); miss = [f for f in need if not os.path.exists(f)]
            why = (f'exit {r.returncode}' + (f', missing {miss}' if miss else '')) if r.returncode != 0 or miss else ''
        except Exception as e:
            why = repr(e)[:300]
        if not why: return r
        if r is not None and kw.get('capture_output'): print(str(r.stdout)[-1200:], str(r.stderr)[-1500:], flush=True)
        if a == 2: _e2e18_fail(step, why + ' (after the retry)')
        el = time.time() - t0
        print(f'RETRY {step}: {why} | first attempt {el:.0f}s, time left {_E2E18_END - time.time():.0f}s', flush=True)
        if time.time() + 1.2 * el > _E2E18_END: _e2e18_fail(step, why + '; no time for a retry')
        _e2e18_clean(cmd, kw.get('env'))
'''

L = "open(f'/kaggle/working/e2e/{0}', 'w'), stderr=subprocess.STDOUT"
# (old, new, count) on the driver's top level (pcf + library stages)
TOP = [
    ("T_START = time.time()\n", "T_START = time.time()\n" + HELPERS, 1),
    # FPNet query z
    ("_zr = subprocess.run([sys.executable, '-W', 'ignore', '/tmp/", "_zr = _e2e18_run('FPNet query z', [sys.executable, '-W', 'ignore', '/tmp/", 1),
    ("'OMP_NUM_THREADS': '2', 'PYTHONHASHSEED': '0'}, capture_output=True, text=True, timeout=_E2E18_TO",
     "'OMP_NUM_THREADS': '2', 'PYTHONHASHSEED': '0'}, need='out', capture_output=True, text=True, timeout=_E2E18_TO", 1),
    ("print('pcf: FPNet query z FAILED (v4 candidates):', repr(_e), flush=True); _FPZ = None",
     "print('pcf: FPNet query z FAILED (v4 candidates):', repr(_e), flush=True); _FPZ = None; _e2e18_fail('FPNet query z', repr(_e))", 1),
    # vLLM union scoring (fallback path)
    ("_procs.append(subprocess.Popen(cmd, env=env, stdout=_logs[-1], stderr=subprocess.STDOUT))",
     "_procs.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/{tag}{k}.log'))", 1),
    ("            for q in _procs:\n                if q.poll() is None: q.kill()\n",
     "            for q in _procs:\n                if q.poll() is None: q.kill()\n            _e2e18_check(f'vLLM scoring {tag}', _procs)\n", 1),
    # mix4 HF log P
    ("_hp.append((subprocess.Popen(cmd, env=env, stdout=" + L.format('hf{k}.log') + "), k))", "_hp.append((_e2e18_popen(cmd, env, f'/kaggle/working/e2e/hf{k}.log'), k))", 1),
    ("                print(f'hf shard {k} exit {q.returncode}:', open(f'/kaggle/working/e2e/hf{k}.log', errors='replace').read()[-500:], flush=True)\n",
     "                print(f'hf shard {k} exit {q.returncode}:', open(f'/kaggle/working/e2e/hf{k}.log', errors='replace').read()[-500:], flush=True)\n"
     "            _e2e18_check('mix4 HF log P', [(k, q) for q, k in _hp], need=lambda k: [f'/kaggle/working/e2e/pcf{k}.csv.lp.json'])\n", 1),
    # 12-layer (dreams24 main) HF log P
    ("_p12.append(subprocess.Popen(['bash', '-c', _sh], env=env, stdout=open(f'{E2E12}/pcf12_{k}.log', 'w'), stderr=subprocess.STDOUT))",
     "_p12.append(_e2e18_popen(['bash', '-c', _sh], env, f'{E2E12}/pcf12_{k}.log'))", 1),
    ("                for q in _p12:\n                    if q.poll() is None: q.kill()\n",
     "                for q in _p12:\n                    if q.poll() is None: q.kill()\n"
     "                _e2e18_check('12-layer log P', _p12, need=lambda k: [f'{E2E12}/pcf12_{k}.csv.lp.json'])\n", 1),
    ("                print('12-layer log P skipped', flush=True)\n",
     "                print('12-layer log P skipped', flush=True)\n                if LP12_W: _e2e18_fail('12-layer log P', 'skipped (time / main prompts missing)')\n", 1),
    ("print('12-layer log P FAILED (v18 key):', repr(_e), flush=True); _LP12 = {}",
     "print('12-layer log P FAILED (v18 key):', repr(_e), flush=True); _LP12 = {}; _e2e18_fail('12-layer log P', repr(_e))", 1),
    # Qwen prompt rebuild
    ("_pq.append(subprocess.Popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e12h/infer_e2e.py'",
     "_pq.append(_e2e18_popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e12h/infer_e2e.py'", 1),
    ("+ LIMIT, env=env, stdout=" + L.format('promptsq{k}.log') + "))", "+ LIMIT, env, f'/kaggle/working/e2e/promptsq{k}.log'))", 1),
    ("                for q in _pq: q.wait(timeout=_E2E18_TO(900))\n",
     "                for q in _pq: q.wait(timeout=_E2E18_TO(900))\n"
     "                _e2e18_check('Qwen prompts', _pq, need=lambda k: [f'/kaggle/working/e2e/promptsq{k}.json'])\n", 1),
    ("print('Qwen prompt rebuild FAILED:', repr(_e), flush=True)",
     "print('Qwen prompt rebuild FAILED:', repr(_e), flush=True); _e2e18_fail('Qwen prompts', repr(_e))", 1),
    # mix5 / cont2 log P
    ("_h5.append(subprocess.Popen(cmd, env=env, stdout=" + L.format('hf5_{k}.log') + "))", "_h5.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/hf5_{k}.log'))", 1),
    ("while any(q.poll() is None for q in _h5) and time.time() < _E2E18_DL(7.45 * 3600): time.sleep(10)\n",
     "while any(q.poll() is None for q in _h5) and time.time() < _E2E18_DL(7.45 * 3600): time.sleep(10)\n"
     "                _e2e18_check('mix5 log P', _h5, need=lambda k: [f'/kaggle/working/e2e/pcf5_{k}.csv.lp.json'])\n", 1),
    ("                print('mix5 log P skipped', flush=True)\n",
     "                print('mix5 log P skipped', flush=True)\n                if MIX5_LP: _e2e18_fail('mix5 log P', 'skipped (time / no mix4 log P)')\n", 1),
    ("print('mix5 log P FAILED (mix4 log P only):', repr(_e), flush=True)",
     "print('mix5 log P FAILED (mix4 log P only):', repr(_e), flush=True); _e2e18_fail('mix5 log P', repr(_e))", 1),
    ("_hc.append(subprocess.Popen(cmd, env=env, stdout=" + L.format('hfc_{k}.log') + "))", "_hc.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/hfc_{k}.log'))", 1),
    ("while any(q.poll() is None for q in _hc) and time.time() < _E2E18_DL(7.6 * 3600): time.sleep(10)\n",
     "while any(q.poll() is None for q in _hc) and time.time() < _E2E18_DL(7.6 * 3600): time.sleep(10)\n"
     "                _e2e18_check('cont2 log P', _hc, need=lambda k: [f'/kaggle/working/e2e/pcfc_{k}.csv.lp.json'])\n", 1),
    ("                print('clean 0.8B log P skipped', flush=True)\n",
     "                print('clean 0.8B log P skipped', flush=True)\n                if CLEAN_LP: _e2e18_fail('cont2 log P', 'skipped (time / no mix4 log P)')\n", 1),
    ("print('clean 0.8B log P FAILED (no clean log P term):', repr(_e), flush=True)",
     "print('clean 0.8B log P FAILED (no clean log P term):', repr(_e), flush=True); _e2e18_fail('cont2 log P', repr(_e))", 1),
    # FPNet TT
    ("_fpp = subprocess.Popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e/fpnet_tt_kaggle.py'",
     "_fpp = _e2e18_popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e/fpnet_tt_kaggle.py'", 1),
    ("stdout=open('/kaggle/working/e2e/fp_tt.log', 'w'), stderr=subprocess.STDOUT)", "log='/kaggle/working/e2e/fp_tt.log')", 1),
    ("                print('FPNet TT skipped', flush=True)\n",
     "                print('FPNet TT skipped', flush=True)\n                if FP_W: _e2e18_fail('FPNet TT', 'skipped (time / 10k fingerprint files missing)')\n", 1),
    ("print('FPNet TT launch FAILED:', repr(_e), flush=True); _fpp = None",
     "print('FPNet TT launch FAILED:', repr(_e), flush=True); _fpp = None; _e2e18_fail('FPNet TT', repr(_e))", 1),
    ("            except Exception:\n                _fpp.kill()\n",
     "            except Exception:\n                _fpp.kill()\n            _fpp = _e2e18_check('FPNet TT', [_fpp], need=lambda k: ['/kaggle/working/e2e/fp_tt.json'])[0]\n", 1),
    ("print('FPNet TT read FAILED:', repr(_e), flush=True); _FP = {}",
     "print('FPNet TT read FAILED:', repr(_e), flush=True); _FP = {}; _e2e18_fail('FPNet TT read', repr(_e))", 1),
    # GLACIER
    ("_gp.append(subprocess.Popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e/gl_cos_kaggle.py'",
     "_gp.append(_e2e18_popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e/gl_cos_kaggle.py'", 1),
    ("stdout=open(f'/kaggle/working/e2e/gl_cos_{_k}.log', 'w'), stderr=subprocess.STDOUT))", "log=f'/kaggle/working/e2e/gl_cos_{_k}.log'))", 1),
    ("                print('GL cos merged: molecules', len(_GL), flush=True)\n",
     "                _e2e18_check('pcf GLACIER', _gp, need=lambda k: [f'/kaggle/working/e2e/gl_cos_{k}.json'])\n"
     "                for _k in range(2): _GL.update(json.load(open(f'/kaggle/working/e2e/gl_cos_{_k}.json')))\n"
     "                print('GL cos merged: molecules', len(_GL), flush=True)\n", 1),
    ("                print('pcf GLACIER skipped (time)', flush=True)\n",
     "                print('pcf GLACIER skipped (time)', flush=True)\n                if GL_BETA: _e2e18_fail('pcf GLACIER', 'skipped (time)')\n", 1),
    ("print('pcf GLACIER FAILED (improvement 1 unchanged):', repr(_e), flush=True); _GL = {}",
     "print('pcf GLACIER FAILED (improvement 1 unchanged):', repr(_e), flush=True); _GL = {}; _e2e18_fail('pcf GLACIER', repr(_e))", 1),
    # pcf stage as a whole (in-process errors, the 7.9 h start check)
    ("traceback.print_exc(); print('PCF FAILED or skipped: lists kept', flush=True)",
     "traceback.print_exc(); print('PCF FAILED or skipped: lists kept', flush=True); _e2e18_fail('pcf', 'exception above')", 1),
    # library overlay
    ("_r = _sp.run([sys.executable, '-W', 'ignore', '/tmp/lib_overlay.py'", "_r = _e2e18_run('library overlay', [sys.executable, '-W', 'ignore', '/tmp/lib_overlay.py'", 1),
    ("env={**os.environ, 'PYTHONPATH': SITE, 'OMP_NUM_THREADS': '1'}, capture_output=True, text=True, timeout=max(60, _E2E18_DL(8.85 * 3600) - time.time()))",
     "env={**os.environ, 'PYTHONPATH': SITE, 'OMP_NUM_THREADS': '1'}, need=['/tmp/sub_lib.csv'], capture_output=True, text=True, timeout=max(60, _E2E18_DL(8.85 * 3600) - time.time()))", 1),
    ("traceback.print_exc(); print('LIBRARY FAILED or skipped: submission.csv unchanged', flush=True)",
     "traceback.print_exc(); print('LIBRARY FAILED or skipped: submission.csv unchanged', flush=True); _e2e18_fail('library overlay', 'exception above')", 1),
]
# exec'd cell 3 (sampling): F2 fingerprints, 3 vote runs, main dreams24 run, 2 top-ups, top-up merge
CELL3 = [
    ("    r = subprocess.run([sys.executable, '/kaggle/working/e2e/fp_predict.py'", "    r = _e2e18_run('F2 fingerprints', [sys.executable, '/kaggle/working/e2e/fp_predict.py'", 1),
    ("capture_output=True, text=True, timeout=_E2E18_TO(1800))", "need=[FP_NPZ], capture_output=True, text=True, timeout=_E2E18_TO(1800))", 1),
    ("p4.append(subprocess.Popen(cmd, env=env, stdout=" + L.format('vote4m_{k}.log') + "))", "p4.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/vote4m_{k}.log'))", 1),
    ("for q in p4:\n    if q.poll() is None: q.kill()\n", "for q in p4:\n    if q.poll() is None: q.kill()\n_e2e18_check('mix4 vote', p4)\n", 1),
    ("p5.append(subprocess.Popen(cmd, env=env, stdout=" + L.format('vote5_{k}.log') + "))", "p5.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/vote5_{k}.log'))", 1),
    ("    for q in p5:\n        if q.poll() is None: q.kill()\n", "    for q in p5:\n        if q.poll() is None: q.kill()\n    _e2e18_check('mix5 vote', p5)\n", 1),
    ("pc.append(subprocess.Popen(cmd, env=env, stdout=" + L.format('votec_{k}.log') + "))", "pc.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/votec_{k}.log'))", 1),
    ("    for q in pc:\n        if q.poll() is None: q.kill()\n", "    for q in pc:\n        if q.poll() is None: q.kill()\n    _e2e18_check('cont2 vote', pc)\n", 1),
    ("    logs.append(open(f'/kaggle/working/e2e/shard{k}.log', 'w'))\n    procs.append(subprocess.Popen(cmd, env=env, stdout=logs[-1], stderr=subprocess.STDOUT))\n",
     "    procs.append(_e2e18_popen(cmd, env, f'/kaggle/working/e2e/shard{k}.log'))\n", 1),
    ("codes = [p.wait() for p in procs]\n",
     "codes = [p.wait() for p in procs]\n_e2e18_check('dreams24 sampling', procs, need=lambda k: [f'/kaggle/working/e2e/shard{k}.csv']); codes = [p.returncode for p in procs]\n", 1),
    ("            if not os.path.exists(f'/kaggle/working/e2e/shard{k}.plan.jsonl'): continue\n",
     "            if not os.path.exists(f'/kaggle/working/e2e/shard{k}.plan.jsonl'): _e2e18_fail(f'{_tag} top-up', f'shard{k}.plan.jsonl missing')\n", 1),
    ("_ptu.append((k, subprocess.Popen(cmd, env=env, stdout=" + L.format('topup_{_tag}{k}.log') + ")))",
     "_ptu.append((k, _e2e18_popen(cmd, env, f'/kaggle/working/e2e/topup_{_tag}{k}.log')))", 1),
    ("        print(f'{_tag} top-up sampling done ({time.time() - tt:.0f}s)', flush=True)\n",
     "        _e2e18_check(f'{_tag} top-up', _ptu, need=lambda k: [f'/kaggle/working/e2e/topup_{_tag}{k}.all.jsonl'])\n"
     "        print(f'{_tag} top-up sampling done ({time.time() - tt:.0f}s)', flush=True)\n", 1),
    ("print(f'{_tag} top-up FAILED (contributes nothing):', repr(_e), flush=True)",
     "print(f'{_tag} top-up FAILED (contributes nothing):', repr(_e), flush=True); _e2e18_fail(f'{_tag} top-up', repr(_e))", 1),
    ("        if not (os.path.exists(_fa) and os.path.exists(_fp) and _fbs): continue\n",
     "        if not (os.path.exists(_fa) and os.path.exists(_fp) and len(_fbs) == len(_TOPUPS)): _e2e18_fail('top-up merge', f'shard {k} inputs missing')\n", 1),
    ("print('top-up merge FAILED (dreams24 lists unchanged):', repr(_e), flush=True)",
     "print('top-up merge FAILED (dreams24 lists unchanged):', repr(_e), flush=True); _e2e18_fail('top-up merge', repr(_e))", 1),
]
CELL4 = [
    ("    print('DB RERANK FAILED, order kept:', repr(ex), flush=True)", "    print('DB RERANK FAILED, order kept:', repr(ex), flush=True); _e2e18_fail('DB rerank', repr(ex))", 1),
    ("    rows = db_rerank.load_dumps([f'/kaggle/working/e2e/shard{k}.all.jsonl' for k in range(N_GPU) if os.path.exists(f'/kaggle/working/e2e/shard{k}.all.jsonl')])",
     "    assert all(os.path.exists(f'/kaggle/working/e2e/shard{k}.all.jsonl') for k in range(N_GPU)), 'shard*.all.jsonl missing'\n"
     "    rows = db_rerank.load_dumps([f'/kaggle/working/e2e/shard{k}.all.jsonl' for k in range(N_GPU) if os.path.exists(f'/kaggle/working/e2e/shard{k}.all.jsonl')])", 1),
]


def apply(t, edits, tag, w='/kaggle/working/e2e'):   # w: the driver's work dir (fusion: /kaggle/working/e2e18)
    for o, n, c in edits:
        o, n = o.replace('/kaggle/working/e2e/', w + '/'), n.replace('/kaggle/working/e2e/', w + '/')
        assert t.count(o) == c, (tag, t.count(o), o[:120])
        t = t.replace(o, n)
    return t


def string_after(t, pos):
    """(start, end, value) of the first string token at or after pos"""
    for tok in tokenize.generate_tokens(io.StringIO(t[pos:]).readline):
        if tok.type == tokenize.STRING:
            lines = t[pos:].split('\n'); off = lambda r, c: pos + sum(len(x) + 1 for x in lines[:r - 1]) + c
            return off(*tok.start), off(*tok.end), ast.literal_eval(tok.string)
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT):
            raise AssertionError(('no string after', t[pos:pos + 80]))


def patch_driver(d):
    assert '_e2e18_check' not in d and d.count(MARK) == 1
    ex = [m.end() for m in re.finditer(r'exec\(compile\(', d)]; assert len(ex) == 2, len(ex)
    parts = []
    for p in ex:
        s, e, v = string_after(d, p); parts.append((s, e, v))
    (s3, e3, c3), (s4, e4, c4) = parts
    assert 'top-up merge FAILED' in c3 and 'DB RERANK FAILED' in c4
    w = '/kaggle/working/e2e18' if "os.makedirs('/kaggle/working/e2e18'" in d[:300] else '/kaggle/working/e2e'; print('driver work dir', w)
    c3, c4 = apply(c3, CELL3, 'cell3', w), apply(c4, CELL4, 'cell4', w)
    compile(c3, 'cell3', 'exec'); compile(c4, 'cell4', 'exec')
    d = d[:s3] + repr(c3) + d[e3:s4] + repr(c4) + d[e4:]
    d = apply(d, TOP, 'top', w); compile(d, 'run_e2e', 'exec'); DONE.append(d); return d


def walk(t):
    if t.startswith('import os') and MARK in t:   # the driver itself (e2e-alone run_e2e.py / fusion run_e2e18.py)
        return patch_driver(t)
    def b85(m):
        code = lzma.decompress(base64.b85decode(m.group(2))).decode(); new = walk(code)
        return m.group(0) if new == code else m.group(1) + base64.b85encode(lzma.compress(new.encode())).decode() + m.group(3)
    t = re.sub(r"(b85decode\(')([^']{1000,})(')", b85, t)
    if MARK in t and re.search(r"run_e2e(18)?\.py', 'w'\)", t):   # the driver as a string literal written to run_e2e(18).py
        i = t.find(".write(", re.search(r"run_e2e(18)?\.py', 'w'\)", t).start()); assert i > 0
        s, e, v = string_after(t, i + len('.write('))
        assert MARK in v; t = t[:s] + repr(patch_driver(v)) + t[e:]
    return t


if __name__ == '__main__':
    p = sys.argv[1]; nb = json.load(open(p))
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); new = walk(s)
        if new != s: compile(new, 'cell', 'exec'); c['source'] = new
    assert len(DONE) == 1, len(DONE)
    json.dump(nb, open(p, 'w'), ensure_ascii=False, indent=1)
    open(p + '.run_e2e.py', 'w').write(DONE[0]); print('patched', p, '| driver copy', p + '.run_e2e.py')
