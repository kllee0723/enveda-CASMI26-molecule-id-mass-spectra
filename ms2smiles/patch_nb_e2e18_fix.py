"""(12-08 opt6 v5 smoke, user "两个都修，两份都重推") post-build fix for rule-18 notebooks (fusion d24m3pi-opt and e2e-alone d24m3pi-hm-r18):
  1. stage deadlines OFF returned T_START + 1e7 s; `timeout=max(60, _E2E18_DL(..) - time.time())` then passed ~1e7 s to subprocess.run /
     Popen.wait -> poll() in ms overflows ("OverflowError: timeout is too large") -> the library overlay was skipped (opt6 v5 smoke).
     Fix: 'else 1e7)' -> 'else 1e6)' (11.6 days; 1e9 ms fits poll's int).
  2. vLLM start-up race on a shared GPU: "AssertionError: Error in memory profiling" (another process freed memory during vLLM's profiling)
     killed one cont2 vote shard. Fix: every embedded infer_e2e.py re-execs itself (os.execv, same PID / stdout) after 30 s, at most twice,
     when main() raises that error; anything else re-raises unchanged.
Works through every layer (cell text, b85+lzma pinned sources, zlib+b64 embedded files), asserts the expected anchor counts.
  python ms2smiles/patch_nb_e2e18_fix.py NOTEBOOK.ipynb N_1E7 N_INFER"""
import base64, json, lzma, re, sys, zlib

GUARD = "if __name__ == '__main__':\n    main()\n"
NEW_GUARD = ("if __name__ == '__main__':\n"
             "    try:\n"
             "        main()\n"
             "    except Exception as _e18:   # (12-08) vLLM start-up memory-profiling race on a shared GPU: re-exec (same PID / stdout) after 30 s, at most twice\n"
             "        _n18 = int(os.environ.get('E2E_VLLM_REEXEC', '0'))\n"
             "        if 'Error in memory profiling' in repr(_e18) and _n18 < 2:\n"
             "            print(f'vLLM memory-profiling race -> re-exec {_n18 + 1}/2 in 30 s:', repr(_e18)[:300], flush=True)\n"
             "            time.sleep(30); os.environ['E2E_VLLM_REEXEC'] = str(_n18 + 1); sys.stdout.flush(); sys.stderr.flush()\n"
             "            os.execv(sys.executable, [sys.executable] + sys.argv)\n"
             "        raise\n")
CNT = dict(e7=0, infer=0)


def fix_infer(code):
    assert code.count(GUARD) == 1 and code.rstrip().endswith('main()') and 'E2E_VLLM_REEXEC' not in code
    assert re.search(r'^import [^\n]*\bos\b', code, re.M) and re.search(r'^import [^\n]*\bsys\b', code, re.M) and re.search(r'^import [^\n]*\btime\b', code, re.M)
    code = code.replace(GUARD, NEW_GUARD); compile(code, 'infer_e2e', 'exec'); CNT['infer'] += 1; return code


def walk(t):
    n = t.count('else 1e7)'); CNT['e7'] += n; t = t.replace('else 1e7)', 'else 1e6)')
    def b64(m):   # zlib + b64 embedded files (may sit inside escaped string literals: the b64 alphabet never needs escaping)
        try: code = zlib.decompress(base64.b64decode(m.group(0))).decode()
        except Exception: return m.group(0)
        if 'CasmiSpecQwen3_5' in code and GUARD in code:
            return base64.b64encode(zlib.compress(fix_infer(code).encode(), 9)).decode()
        new = walk(code)
        return m.group(0) if new == code else base64.b64encode(zlib.compress(new.encode(), 9)).decode()
    t = re.sub(r'[A-Za-z0-9+/]{20000,}={0,2}', b64, t)
    def b85(m):   # lzma + b85 pinned sources (unpinned: exec'd directly)
        code = lzma.decompress(base64.b85decode(m.group(2))).decode(); new = walk(code)
        return m.group(0) if new == code else m.group(1) + base64.b85encode(lzma.compress(new.encode())).decode() + m.group(3)
    return re.sub(r"(b85decode\(')([^']{1000,})(')", b85, t)


if __name__ == '__main__':
    p, n7, ni = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    nb = json.load(open(p))
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); assert '_v66ag_hash' not in s or 'else 1e7)' not in s
        new = walk(s)
        if new != s: compile(new, 'cell', 'exec'); c['source'] = new
    assert (CNT['e7'], CNT['infer']) == (n7, ni), CNT
    json.dump(nb, open(p, 'w'), ensure_ascii=False, indent=1); print('patched', p, CNT)
