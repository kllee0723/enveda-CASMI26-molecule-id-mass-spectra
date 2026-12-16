"""(12-11 user "接受这个差异,放到下次提交测试" / audit follow-up) m0531 fusion line (vlv / vsp), applied AFTER patch_nb_lend_early.py:

  R  frozen cell 32 Engine 2 analog kernel: Rust wheel (eng2_ana, dataset casmi26-eng2-rs) through midx_eng2_rs.py, Numba fallback
     if the wheel is missing / fails (v172: 2.7-3.0x on the 40-molecule channels replay, eng_lists identical; raw float32 scores
     not bitwise equal, max |diff| 3e-8 -> user accepted 12-11).
  P  frozen cell 37 GPU-0 take-back prologue skipped when CUDA_VISIBLE_DEVICES == '' (= the cell-24 P5 tail rerun after the
     early lend runs on CPU): without this the P5 rerun re-wrote midx_gpu and waited up to 7200 s for e2e steps on GPU 0
     (audit 12-11, point 6). The main run (cell 8) is unchanged (CUDA_VISIBLE_DEVICES set there).
     -> FROZEN_SHA256 re-pinned in cell 10 (cells 11 / 24 read the variable).
  J  cell 42 (e160) ICE: candidates frozen cell 41 already scored (same molecule, identical spectra input, same SMILES, non-null)
     are taken from /kaggle/working/ice_work/ice_out.json, only the rest is predicted (midx-opt J, 12-08, on the opt6 line).
     ICE_CACHE_VERIFY=1 (harness only) also predicts everything and prints the max |diff| / order flips.
  V  cell 48: final check before the write (molecule ids = midx submission, unique, every row 1-25 unique non-empty SMILES),
     atomic write (tmp + os.replace); a failed check raises -> the existing 'fusion FAILED: midx lists kept' path, midx
     submission.csv untouched. Logs full / partial / midx-only coverage.

  python ms2smiles/patch_nb_speed1212.py IN_DIR OUT_DIR NEW_SLUG [--rs_ana_dataset=OWNER/SLUG] [--header=HEADER_MD]
"""
import ast, base64, hashlib, json, lzma, os, re, sys, zlib

src, out, slug = sys.argv[1:4]
arg = lambda k, d=None: next((x.split('=', 1)[1] for x in sys.argv if x.startswith(f'--{k}=')), d)
RS_DS = arg('rs_ana_dataset', 'wuliaokaola/casmi26-eng2-rs')
HERE = os.path.dirname(os.path.abspath(__file__))
md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))


def rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:140]); return s.replace(old, new)


B85 = re.compile(r"_v66ag_b64\.b85decode\('([^']+)'\)")
HSH = re.compile(r"_v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")
src_of = lambda i: ''.join(nb['cells'][i]['source'])
codes = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
assert all('ICE CACHE (cell 41 -> 42)' not in src_of(i) for i in codes), 'already patched'

# ── R + P: frozen notebook (cell 10 holds FROZEN_B64 / FROZEN_SHA256) ──
hit = []
for i in codes:
    c = src_of(i); m = B85.search(c)
    if m and c.count('_v66ag_b64.b85decode(') == 1:
        body = lzma.decompress(base64.b85decode(m.group(1))).decode()
        if 'FROZEN_B64 = ' in body: hit.append((i, c, m, body))
assert len(hit) == 1, [h[0] for h in hit]
ci, c, m, body = hit[0]
assert hashlib.sha256(body.encode()).hexdigest() == HSH.search(c).group(1)
fl = [l for l in body.split('\n') if l.startswith('FROZEN_B64 = ')]; assert len(fl) == 1
raw = base64.b64decode(ast.literal_eval(fl[0][len('FROZEN_B64 = '):]))
old_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'", body, re.M).group(1); assert hashlib.sha256(raw).hexdigest() == old_sha
fz = json.loads(raw)

s32 = ''.join(fz['cells'][32]['source'])
anchor = "try:\n    _t0 = time.time()\n    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, 'midx_eng2_anafast.py'), ENG_DIR,"
assert 'midx_eng2_rs' not in s32
rs = open(os.path.join(HERE, 'midx_eng2_rs.py')).read()
install_rs = (
    "# (12-11 R) Engine 2 analog kernel in Rust (eng2_ana wheel); midx_eng2_rs.py falls back to the Numba kernel if it does not import\n"
    "import glob as _eng2_glob\n"
    f"_rs_owner, _rs_slug = {RS_DS.split('/')!r}\n"
    "_rs_mounts = (os.path.join('/kaggle/input/datasets', _rs_owner, _rs_slug), os.path.join('/kaggle/input', _rs_slug))\n"
    "_rs_wheels = sorted({os.path.realpath(p) for d in _rs_mounts for p in _eng2_glob.glob(os.path.join(d, 'eng2_ana-*.whl'))})\n"
    "print('ENG2 Rust wheels:', _rs_wheels, flush=True)\n"
    "if len(_rs_wheels) == 1:\n"
    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', _rs_wheels[0]], check=False)\n"
    f"open(os.path.join(ENG_DIR, 'midx_eng2_rs.py'), 'w').write({rs!r})\n")
# midx_eng2_rs.py needs the CURRENT midx_eng2_anafast.py (install(E, kernel=, prepare=); kernel=None = the old behaviour):
# the frozen 32 still embedded the 12-07 version -> 12-11 g4dn B: TypeError, Engine 2 failed (fixed here)
mw = re.search(r"open\(os\.path\.join\(ENG_DIR, 'midx_eng2_anafast\.py'\), 'w'\)\.write\(('(?:[^'\\]|\\.)*')\)\n", s32)
assert mw and s32.count("open(os.path.join(ENG_DIR, 'midx_eng2_anafast.py'), 'w').write(") == 1
AF = open(os.path.join(HERE, 'midx_eng2_anafast.py')).read(); assert 'def install(E, kernel=None, prepare=None):' in AF
s32 = s32[:mw.start(1)] + repr(AF) + s32[mw.end(1):]
# the Rust path: any non-zero exit (not only a missing wheel) -> one rerun on the Numba kernel (same command, anafast script)
mc = re.search(r"    rr = (subprocess\.run\(\[sys\.executable, os\.path\.join\(ENG_DIR, 'midx_eng2_anafast\.py'\), ENG_DIR,.*?\}\))(   # speed-up \(11-12\): identical output\n)"
               r"(    print\(rr\.stdout\[-3000:\]\); print\(rr\.stderr\[-3000:\]\)\n)", s32, re.S)
assert mc
call = mc.group(1).replace("os.path.join(ENG_DIR, 'midx_eng2_anafast.py')", "os.path.join(ENG_DIR, _eng2_script)")
assert call.count('_eng2_script') == 1
new = ("    _eng2_call = lambda _eng2_script: " + call + mc.group(2) +
       "    rr = _eng2_call('midx_eng2_rs.py')\n" + mc.group(3) +
       "    if rr.returncode != 0:   # (12-11 R) Rust path failed -> Numba kernel, same inputs\n"
       "        print('ENG2 Rust path exit', rr.returncode, '-> Numba anafast rerun', flush=True)\n"
       "        rr = _eng2_call('midx_eng2_anafast.py')\n" + mc.group(3).replace('    print', '        print', 1))
s32 = s32[:mc.start()] + new + s32[mc.end():]
s32 = rep(s32, anchor.split('\n')[0] + "\n    _t0 = time.time()\n    _eng2_call", install_rs + anchor.split('\n')[0] + "\n    _t0 = time.time()\n    _eng2_call")
compile(s32, 'frozen32', 'exec'); fz['cells'][32]['source'] = s32

P5SKIP = '--p5skip' in sys.argv   # (12-11) off by default: the lend moved to cell 25 (patch_nb_lend_c25.py), P5 keeps the GPU
tags = ['R Rust Engine 2']
if P5SKIP:
  tags.append('P frozen 37 CPU-rerun skip')
  s37 = ''.join(fz['cells'][37]['source'])
  s37 = rep(s37, "if _osr.path.exists('/kaggle/working/e2e18/driver.pid'):\n",
          "# (12-11 P) the cell-24 P5 tail rerun after the early lend runs with CUDA_VISIBLE_DEVICES='' (CPU): no GPU-0 take-back there\n"
          "if _osr.path.exists('/kaggle/working/e2e18/driver.pid') and _osr.environ.get('CUDA_VISIBLE_DEVICES') == '':\n"
          "    print('GPU0 take-back skipped (frozen 37, CPU rerun after the early lend)', flush=True)\n"
          "if _osr.path.exists('/kaggle/working/e2e18/driver.pid') and _osr.environ.get('CUDA_VISIBLE_DEVICES') != '':\n")
  compile(s37, 'frozen37', 'exec'); fz['cells'][37]['source'] = s37

new_raw = json.dumps(fz, ensure_ascii=False).encode(); new_sha = hashlib.sha256(new_raw).hexdigest()
body = body.replace(fl[0], 'FROZEN_B64 = ' + repr(base64.b64encode(new_raw).decode()), 1)
body = re.sub(r"^FROZEN_SHA256 = '[0-9a-f]{64}'.*$", f"FROZEN_SHA256 = '{new_sha}'   # (12-11) {' + '.join(tags)}, was {old_sha[:12]}",
              body, count=1, flags=re.M)
compile(body, f'cell{ci}', 'exec')
blob = base64.b85encode(lzma.compress(body.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
cn = c[:m.start(1)] + blob + c[m.end(1):]
cn = rep(cn, HSH.search(c).group(1), hashlib.sha256(body.encode()).hexdigest())
nb['cells'][ci]['source'] = cn
assert lzma.decompress(base64.b85decode(B85.search(cn).group(1))).decode() == body

# ── J: cell 42 (e160) ICE reuses frozen cell 41's scores ──
FN = r'''
def _fw_ice_cached(run, items, cache_dir, pkg):
    """(12-11 J) e160 ICE: reuse frozen cell 41's scores. An ICE score is ONE candidate's predicted spectra vs the molecule's
    query spectra (independent of the other candidates), so a candidate cell 41 scored (same molecule, identical spectra input,
    same SMILES string, non-null) is taken from ice_out.json; only the rest is predicted. Guards (any failure -> full run, no
    reuse): the ICE package must be the one frozen cell 41 used (the only casmi26-iceberg/**/ice_runner.py dir); the run on the
    rest must report the same rdkit / torch / device as cell 41's meta; nothing to predict -> full run (no meta to compare).
    Must run BEFORE run_ice (which replaces ice_out.json). ICE_CACHE_VERIFY=1 (tests): also predict everything, compare tables."""
    import glob as _gb, json as _js, os as _os
    st = dict(items=len(items), cands=sum(len(it['cands']) for it in items), reused=0, cache='none')
    _env = lambda: {k: _m.get(k) for k in ('rdkit', 'torch', 'device')} if (_m := _js.load(open(_os.path.join(cache_dir, 'ice_out.json.meta.json')))) else {}
    try:
        import hashlib as _hl
        def _man(d):   # file contents of an ICE package (dotfiles such as .done ignored)
            r = {}
            for _dp, _dn, _fn in _os.walk(d):
                _dn[:] = sorted(x for x in _dn if not x.startswith('.') and x != '__pycache__')
                for f in sorted(_fn):
                    if f.startswith('.') or f.endswith('.pyc'): continue
                    h = _hl.sha256()
                    with open(_os.path.join(_dp, f), 'rb') as fh:
                        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
                    r[_os.path.relpath(_os.path.join(_dp, f), d)] = h.hexdigest()
            return r
        # cell 41 took a casmi26-iceberg/**/ice_runner.py dir: every such dir must hold the same files as e160's package
        _fp = sorted({_os.path.realpath(_os.path.dirname(x)) for x in _gb.glob('/kaggle/input/**/casmi26-iceberg/**/ice_runner.py', recursive=True)})
        _m0 = _man(pkg); assert _fp and _m0 and all(_man(d) == _m0 for d in _fp), ('ICE package contents differ from cell 41', _fp, pkg)
        st['pkg'] = f'{len(_fp)} casmi26-iceberg dir(s) == e160 package ({len(_m0)} files)'
        _cin = {str(it['mid']): it for it in _js.load(open(_os.path.join(cache_dir, 'ice_in.json')))}
        _cout = _js.load(open(_os.path.join(cache_dir, 'ice_out.json'))); _cenv = _env()
        st['cache'] = f'cell 41: {len(_cin)} molecules {_cenv}'
    except Exception as e:
        _cin, _cout, _cenv = {}, {}, None; st['cache'] = f'none ({repr(e)[:160]})'
    known, todo = {}, []
    for it in items:
        m = str(it['mid']); c = _cin.get(m); o = _cout.get(m) or {}
        k = {s: o[s] for s in it['cands'] if c is not None and c.get('spectra') == it.get('spectra') and o.get(s) is not None}
        if k: known[m] = k
        rest = [s for s in it['cands'] if s not in k]
        if rest: todo.append(dict(it, cands=rest))
    st['reused'] = sum(len(v) for v in known.values()); st['predicted'] = sum(len(it['cands']) for it in todo)
    if not known or not todo:
        st['mode'] = 'full run (nothing reusable)' if not known else 'full run (nothing left to predict: no meta to compare)'
        print('ICE CACHE (cell 41 -> 42):', st, flush=True); return run(items)
    new = run(todo)
    if not isinstance(new, dict): new = {}
    try: _nenv = _env()
    except Exception as e: _nenv = repr(e)[:80]
    if _nenv != _cenv:
        st['mode'] = f'full run (environment differs: cell 41 {_cenv} vs now {_nenv})'
        print('ICE CACHE (cell 41 -> 42):', st, flush=True); return run(items)
    out = {}
    for it in items:
        m = str(it['mid']); d = dict(new.get(m) or {}); d.update(known.get(m, {}))
        if m in new or m in known: out[m] = {s: d[s] for s in it['cands'] if s in d}
    st['mode'] = 'reuse'
    print('ICE CACHE (cell 41 -> 42):', st, flush=True)
    if _os.environ.get('ICE_CACHE_VERIFY') == '1':   # whole table: cached+new vs a full prediction
        full = run(items) or {}; d_max, flips, ties, miss, n = 0.0, 0, 0, 0, 0
        for it in items:
            m = str(it['mid']); a, b = out.get(m) or {}, full.get(m) or {}
            for s in it['cands']:
                if (a.get(s) is None) != (b.get(s) is None): miss += 1
                elif a.get(s) is not None: n += 1; d_max = max(d_max, abs(float(a[s]) - float(b[s])))
            ks = [s for s in it['cands'] if a.get(s) is not None and b.get(s) is not None]
            for x in range(len(ks)):
                for y in range(x + 1, len(ks)):
                    da, db = a[ks[x]] - a[ks[y]], b[ks[x]] - b[ks[y]]
                    flips += da * db < 0; ties += (da == 0) != (db == 0)
        print('ICE CACHE VERIFY (whole table):', dict(scored=n, max_abs_diff=d_max, pair_flips=flips, tie_changes=ties, null_mismatch=miss), flush=True)
    return out
'''
i42 = [i for i in codes if src_of(i).count("_E160_CELL35_Z = '") == 1]; assert len(i42) == 1, i42
c42 = src_of(i42[0]); mz = re.search(r"_E160_CELL35_Z = '([^']+)'", c42)
e160 = zlib.decompress(base64.b64decode(mz.group(1))).decode('utf-8')
O1 = "_ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)"
O2 = "_ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)"
e160 = rep(e160, O1, "_ice_out = _fw_ice_cached(lambda _its: _ice_fuse.run_ice(_ice_pkg, _its, workdir=str(_root / 'ice_work'), device=_dev, "
                     "budget_s=_bgt, site=_site_dir), _items, str(_root / 'ice_work'), _ice_pkg)   # (12-11 J)")
assert e160.count(O2) == 1   # the compat path (no .ice_site_ok: staged package, other args) keeps the full run
e160 = FN.lstrip('\n') + e160
compile(e160, 'e160', 'exec')
c42n = c42[:mz.start(1)] + base64.b64encode(zlib.compress(e160.encode('utf-8'), 9)).decode() + c42[mz.end(1):]
compile(c42n, 'cell42', 'exec'); nb['cells'][i42[0]]['source'] = c42n

# ── V: cell 48 final check + atomic write ──
i48 = [i for i in codes if 'fusion FAILED: midx lists kept' in src_of(i)]; assert len(i48) == 1, i48
s48 = src_of(i48[0])
OE = "        _e = dict(_pd.read_csv(_f, dtype=str, keep_default_na=False).values) if (_os.path.exists(_f) and not _E2E_FALLBACK) else {}   # (rule 18)\n"
s48 = rep(s48, OE,
          "        _e = {}\n"
          "        if _os.path.exists(_f) and not _E2E_FALLBACK:   # (rule 18; 12-11 V) e2e ids unique and = the midx ids, else midx-only\n"
          "            _ed = _pd.read_csv(_f, dtype=str, keep_default_na=False)\n"
          "            if list(_ed.columns[:2]) == ['molecule_id', 'smiles'] and _ed.molecule_id.is_unique and set(_ed.molecule_id) == set(_sub.molecule_id):\n"
          "                _e = dict(_ed[['molecule_id', 'smiles']].values)\n"
          "            else:\n"
          "                print('E2E CHECK FAILED -> midx-only submission: e2e ids', len(_ed), 'unique', _ed.molecule_id.nunique(), 'vs midx', len(_sub), flush=True)\n")
s48 = rep(s48, "        _sub['smiles'] = _out; _sub.to_csv('/kaggle/working/submission.csv', index=False)\n",
          "        # (12-11 V) final check before the write; a failure raises -> 'fusion FAILED: midx lists kept' (file untouched)\n"
          "        assert len(_out) == len(_sub) and _sub.molecule_id.is_unique, ('fusion check: rows / ids', len(_out), len(_sub))\n"
          "        for _m, _o in zip(_sub.molecule_id, _out):\n"
          "            _xs = _o.split(';')\n"
          "            assert 1 <= len(_xs) <= 25 and all(_xs) and len(set(_xs)) == len(_xs), ('fusion check: row', _m, len(_xs))\n"
          "        _cov = 'midx-only' if _st['with_e2e'] == 0 else ('full' if _st['with_e2e'] == len(_sub) else 'partial')\n"
          "        print('fusion check OK:', len(_out), 'rows, e2e coverage', _cov, f\"({_st['with_e2e']}/{len(_sub)})\", flush=True)\n"
          "        _new = _sub.copy(); _new['smiles'] = _out\n"
          "        _new.to_csv('/kaggle/working/submission.csv.tmp', index=False)\n"
          "        _chk = _pd.read_csv('/kaggle/working/submission.csv.tmp', dtype=str, keep_default_na=False)\n"
          "        assert list(_chk.molecule_id) == list(_sub.molecule_id) and list(_chk.smiles) == _out, 'fusion check: re-read differs'\n"
          "        _os.replace('/kaggle/working/submission.csv.tmp', '/kaggle/working/submission.csv'); _sub = _new\n")
compile(s48, 'cell48', 'exec'); nb['cells'][i48[0]]['source'] = s48

# ── metadata / header ──
md = dict(md); md['id'] = 'wuliaokaola/' + slug; md['title'] = slug   # (12-11) the ccache step leaves an owner-less id
if RS_DS not in md.get('dataset_sources', []):
    md.setdefault('dataset_sources', []).append(RS_DS)
if arg('header'):
    assert nb['cells'][0]['cell_type'] == 'markdown'; nb['cells'][0]['source'] = open(arg('header')).read()
os.makedirs(out, exist_ok=True)
md['code_file'] = slug + '.ipynb'
json.dump(nb, open(f'{out}/{md["code_file"]}', 'w'), ensure_ascii=False, indent=1)
json.dump(md, open(f'{out}/kernel-metadata.json', 'w'), indent=2)
print(' + '.join(tags), 'frozen', old_sha[:12], '->', new_sha[:12], '| J cell', i42[0], '| V cell', i48[0], '| ->', out)
