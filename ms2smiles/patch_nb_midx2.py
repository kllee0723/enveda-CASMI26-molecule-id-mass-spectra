"""(12-12 goal "在本地对midx进行逐个环节复现，优化，剔除不合规的。命名为midx2") midx2 = the m0531 midx side with the parts that cannot
be reproduced from public code + permitted data removed (see midx.md "附：合规表"; host rulings 756893 / 762314 / 764288):

  E  Engine 2 (frozen cell 32): the 'ours' ranker is dropped. Its training rows megayak/casmi26-simulated-ranker-rows
     (sim_rank_rows_nofp.npz, mounted inside dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) have no public generator.
     Engine 2 = prvsiyan ranker only (w_pv 0.88 -> 1.0, 'ours' scores 0); the file is never read. Done in a generated copy of
     eng2_fast.py (ENG_DIR/eng2_fast_midx2.py) that the frozen cell runs instead of the dataset's one. FROZEN_SHA256 re-pinned.
  A  Analog channel (cell 38): ANALOG_ON False. analog_ranker3.txt (V66AG LightGBM) has no public training code. Without its
     dump (analog_cands.json) the e160 AN2 rank-2 insert is off as well.
  J  e160 (cell 42): jnliang's scorers (v7-crossphys, v7-xinst, v9, v10, v11; no public training code) are not loaded; the
     same-formula fusion uses ICEBERG + GLACIER only (both 0.5; one present 1.0; neither -> order kept). Step 4 (catalogue
     formula consensus, w_spec 0.0) is unchanged: it never used the jnliang z-scores. The five jnliang datasets are unmounted.
  F  (opt-in --F, 12-12 ablation) FR 3-25 off: ENABLE_FR325 False (cell 5; the stage returns before touching its assets) and
     taeyangg4/casmi26-fr3to25-clean unmounted. Its training script is public but 3 derived inputs are not (forum 746430).

  R  (opt-in --R, needs E; 12-12 ablation) Engine 2 without ANY learned ranker: the prvsiyan ranker's rows (rank_train.npz) are 🟡
     (historical cache writers / FP-logit caches unresolved). Candidates scored by an unlearned equal-weight sum of within-molecule
     z-scores of 4 of its own features (pv.rank_features columns: library match lv, analogue ap, FP-model logit match z(nrm),
     fragment z(fr)); rank_train.npz never read.
  T  (opt-in --T, needs E, not with R; 12-12) prvsiyan ranker fitted on OUR rebuilt rank_train.npz (midx2_repro/ranktrain: public
     prvsiyan chain + reconstructed caches), read from dataset wuliaokaola/casmi26-midx2-ranktrain.
  S  (opt-in --S, 12-12 user: "不知情的情况下截断是不可接受的", rule 18 for the midx side) frozen cell 41: ICEBERG (ICE_BUDGET),
     GLACIER (GL_BUDGET) and the N1 GLACIER driver (N1_BUDGET) stop at their budget and the original code USES the molecules
     already scored (partial). Now any status other than 'ok' -> that stage's scores are discarded entirely (ICE -> ranker order,
     GL -> ICE only, N1 -> no N1 scores), with a log line. The other budgeted stages (D-L1, P5, APRIOR, UNIQ, NPX, E180X) already
     raise on their deadline and keep the pre-stage submission (all-or-nothing); unchanged.
  python ms2smiles/patch_nb_midx2.py IN_DIR OUT_DIR NEW_SLUG [--no_E] [--no_A] [--no_J] [--F] [--R | --T] [--U] [--N] [--S] [--header=MD]
  (--no_* flags switch single parts OFF, for the per-part ablations; --F switches FR 3-25 off)"""
import ast, base64, hashlib, json, lzma, os, re, sys, zlib

src, out, slug = sys.argv[1:4]
DO_E, DO_A, DO_J = '--no_E' not in sys.argv, '--no_A' not in sys.argv, '--no_J' not in sys.argv
DO_F = '--F' in sys.argv
DO_R = '--R' in sys.argv; assert not DO_R or DO_E
DO_T = '--T' in sys.argv; assert not DO_T or (DO_E and not DO_R)
RT_DS = 'wuliaokaola/casmi26-midx2-ranktrain'
DO_U = '--U' in sys.argv; assert not DO_U or DO_A
DO_N = '--N' in sys.argv
DO_S = '--S' in sys.argv
arg = lambda k, d=None: next((x.split('=', 1)[1] for x in sys.argv if x.startswith(f'--{k}=')), d)
md = json.load(open(f'{src}/kernel-metadata.json')); nb = json.load(open(f'{src}/{md["code_file"]}'))
codes = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
src_of = lambda i: ''.join(nb['cells'][i]['source'])
assert all('(midx2)' not in src_of(i) for i in codes), 'already patched'
tags = []


def rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:140]); return s.replace(old, new)


def indent(block):
    return ''.join(('    ' + l if l.strip() else l) for l in block.splitlines(True))


B85 = re.compile(r"_v66ag_b64\.b85decode\('([^']+)'\)")
HSH = re.compile(r"_v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")


def frozen_edit(edit, label):
    """decode the frozen notebook (FROZEN_B64 inside the one V66AG-encoded cell), edit(fz) in place, re-encode, re-pin both hashes."""
    hit = []
    for i in codes:
        c = src_of(i); m = B85.search(c)
        if m and c.count('_v66ag_b64.b85decode(') == 1:
            body = lzma.decompress(base64.b85decode(m.group(1))).decode()
            if 'FROZEN_B64 = ' in body: hit.append((i, c, m, body))
    assert len(hit) == 1
    ci, c, m, body = hit[0]
    fl = [l for l in body.split('\n') if l.startswith('FROZEN_B64 = ')]; assert len(fl) == 1
    raw = base64.b64decode(ast.literal_eval(fl[0][len('FROZEN_B64 = '):]))
    old_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'", body, re.M).group(1); assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw); edit(fz)
    new_raw = json.dumps(fz, ensure_ascii=False).encode(); new_sha = hashlib.sha256(new_raw).hexdigest()
    body = body.replace(fl[0], 'FROZEN_B64 = ' + repr(base64.b64encode(new_raw).decode()), 1)
    body = re.sub(r"^(FROZEN_SHA256 = )'[0-9a-f]{64}'(.*)$",
                  lambda q: f"{q.group(1)}'{new_sha}'{q.group(2) + ';' if '#' in q.group(2) else '   #'} {label}, was {old_sha[:12]}",
                  body, count=1, flags=re.M)
    compile(body, f'cell{ci}', 'exec')
    blob = base64.b85encode(lzma.compress(body.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
    cn = c[:m.start(1)] + blob + c[m.end(1):]
    cn = rep(cn, HSH.search(c).group(1), hashlib.sha256(body.encode()).hexdigest())
    nb['cells'][ci]['source'] = cn
    return old_sha, new_sha

# ── E: frozen cell 32, Engine 2 without the 'ours' ranker ──
if DO_E:
    hit = []
    for i in codes:
        c = src_of(i); m = B85.search(c)
        if m and c.count('_v66ag_b64.b85decode(') == 1:
            body = lzma.decompress(base64.b85decode(m.group(1))).decode()
            if 'FROZEN_B64 = ' in body: hit.append((i, c, m, body))
    assert len(hit) == 1
    ci, c, m, body = hit[0]
    fl = [l for l in body.split('\n') if l.startswith('FROZEN_B64 = ')]; assert len(fl) == 1
    raw = base64.b64decode(ast.literal_eval(fl[0][len('FROZEN_B64 = '):]))
    old_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'", body, re.M).group(1); assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw); s32 = ''.join(fz['cells'][32]['source'])
    GEN = r'''# (12-12 midx2 E) Engine 2 without the 'ours' ranker: its training rows (megayak sim_rank_rows_nofp.npz) have no public
# generator (host 756893). A copy of the dataset's eng2_fast.py with: 'ours' ranker not fitted (scores 0, the file never read),
# w_pv 0.88 -> 1.0 (prvsiyan ranker only).
_m2 = open(os.path.join(FAST_DIR, 'eng2_fast.py')).read()
for _a, _b, _n in (
        ("    E.fit_rankers = lambda p: cached('ours', _fit, p, dict(W_A=E.RANK.W_A, SEEDS=E.RANK.SEEDS, GBM=E.RANK.GBM))\n",
         "    E.fit_rankers = lambda p: (None, None)   # (midx2) no 'ours' ranker\n", 1),
        ("    import glob\n    fp_models = ",
         "    _m2_sm = E.score_molecules   # (midx2) 'ours' scores = 0 (rankers None)\n"
         "    E.score_molecules = lambda recs, rk, bl, use_fp: ({r['mid']: np.zeros(len(r['cand'])) for r in recs if len(r['cand'])} if rk is None else _m2_sm(recs, rk, bl, use_fp))\n"
         "    import glob\n    fp_models = ", 1),
        ("E.find('sim_rank_rows_nofp.npz')", "None", 2),
        ("w_pv=0.88,", "w_pv=1.0,", 1),
        ("E.blend_scores(S['pv'], S['ours'], 0.88)", "E.blend_scores(S['pv'], S['ours'], 1.0)", 1)):
    assert _m2.count(_a) == _n, ('midx2 eng2_fast anchor', _a[:60], _m2.count(_a))
    _m2 = _m2.replace(_a, _b)
_ENG2_REAL_M2 = os.path.join(ENG_DIR, 'eng2_fast_midx2.py'); open(_ENG2_REAL_M2, 'w').write(_m2)
print('ENG2 midx2: prvsiyan ranker only (w_pv 1.0), ours ranker off', flush=True)
'''
    if DO_R:   # (12-12) no learned ranker at all
        w0 = ("    E.score_molecules = lambda recs, rk, bl, use_fp: ({r['mid']: np.zeros(len(r['cand'])) for r in recs if len(r['cand'])} if rk is None else _m2_sm(recs, rk, bl, use_fp))\\n")
        w1 = ("    def _m2_noranker(recs, rk, bl, use_fp):   # (midx2 R) rk None: 'ours' -> 0; prvsiyan slot -> unlearned z-sum\\n"
              "        if rk is not None: return _m2_sm(recs, rk, bl, use_fp)\\n"
              "        out = {}\\n"
              "        for r in recs:\\n"
              "            if not len(r['cand']): continue\\n"
              "            if bl != ['base'] or not use_fp: out[r['mid']] = np.zeros(len(r['cand'])); continue\\n"
              "            X = E.BLOCKS['base'](r, E.pool_fps(r['cand'])); zz = E.pv._z\\n"
              "            out[r['mid']] = zz(X[:, 0]) + zz(X[:, 5]) + X[:, 18] + X[:, 24]   # lv, ap, z(nrm), z(fr)\\n"
              "        return out\\n"
              "    E.score_molecules = _m2_noranker\\n")
        assert GEN.count(w0) == 1, GEN.count(w0); GEN = GEN.replace(w0, w1)
        r0 = '''        ("w_pv=0.88,", "w_pv=1.0,", 1),\n'''
        r1 = r0 + '''        ("    E.fit_pv_rankers = lambda p: cached('pv', _fit_pv, p, dict(priors=(0.30, 0.60), seeds=(0, 1, 2, 3), GBM=E.CFG.GBM))\\n",
         "    E.fit_pv_rankers = lambda p: (None, 31)   # (midx2 R) no prvsiyan ranker\\n", 1),
        ("E.find('rank_train.npz')", "None", 2),\n'''
        assert GEN.count(r0) == 1; GEN = GEN.replace(r0, r1)
        GEN = GEN.replace("print('ENG2 midx2: prvsiyan ranker only (w_pv 1.0), ours ranker off', flush=True)",
                          "print('ENG2 midx2 R: no learned ranker (z-sum lv / ap / nrm / fr), rank_train.npz not read', flush=True)")
    if DO_T:   # (12-12) prvsiyan ranker trained on OUR rebuilt rank_train.npz (dataset casmi26-midx2-ranktrain)
        r0 = '''        ("w_pv=0.88,", "w_pv=1.0,", 1),\n'''
        r1 = r0 + '''        ("E.find('rank_train.npz')", "[p for p in __import__('glob').glob('/kaggle/input/**/casmi26-midx2-ranktrain/rank_train.npz', recursive=True)][0]", 2),\n'''
        assert GEN.count(r0) == 1; GEN = GEN.replace(r0, r1)
        GEN = GEN.replace("print('ENG2 midx2: prvsiyan ranker only (w_pv 1.0), ours ranker off', flush=True)",
                          "print('ENG2 midx2 T: prvsiyan ranker on the rebuilt rank_train.npz (casmi26-midx2-ranktrain), ours ranker off', flush=True)")
    s32 = rep(s32, "try:\n    _t0 = time.time()\n    _eng2_call = ", GEN + "try:\n    _t0 = time.time()\n    _eng2_call = ")
    s32 = rep(s32, "'ENG2_REAL': os.path.join(FAST_DIR, 'eng2_fast.py')", "'ENG2_REAL': _ENG2_REAL_M2")
    compile(s32, 'frozen32', 'exec'); fz['cells'][32]['source'] = s32
    new_raw = json.dumps(fz, ensure_ascii=False).encode(); new_sha = hashlib.sha256(new_raw).hexdigest()
    body = body.replace(fl[0], 'FROZEN_B64 = ' + repr(base64.b64encode(new_raw).decode()), 1)
    body = re.sub(r"^FROZEN_SHA256 = '[0-9a-f]{64}'.*$", f"FROZEN_SHA256 = '{new_sha}'   # (12-12 midx2) E no 'ours' ranker, was {old_sha[:12]}",
                  body, count=1, flags=re.M)
    compile(body, f'cell{ci}', 'exec')
    blob = base64.b85encode(lzma.compress(body.encode(), preset=9 | lzma.PRESET_EXTREME)).decode(); assert "'" not in blob
    cn = c[:m.start(1)] + blob + c[m.end(1):]
    cn = rep(cn, HSH.search(c).group(1), hashlib.sha256(body.encode()).hexdigest())
    nb['cells'][ci]['source'] = cn
    tags.append(f'E frozen {old_sha[:12]}->{new_sha[:12]}')

# ── A: analog channel off ──
if DO_A:
    i38 = [i for i in codes if '# ===== ANALOG CHANNEL (own work)' in src_of(i)]; assert len(i38) == 1, i38
    s = rep(src_of(i38[0]), "ANALOG_ON = True\n", "ANALOG_ON = False   # (midx2 A) analog_ranker3.txt has no public training code\n")
    compile(s, 'cell38', 'exec'); nb['cells'][i38[0]]['source'] = s; tags.append(f'A cell {i38[0]}')
    # (12-12 fix: local m2 stopped at the proof cell) consumers of analog_cands.json: VT x analog agreement off (in a commit run it
    # raised on the missing dump); the V66AG proof cell accepts the absent dump (analog_rows 0)
    i40 = [i for i in codes if '# ===== VT x ANALOG AGREEMENT (own work) =====' in src_of(i)]; assert len(i40) == 1, i40
    s = rep(src_of(i40[0]), "AGREE_ON = True\n", "AGREE_ON = False   # (midx2 A) needs the analog channel's dump\n")
    compile(s, 'cell40', 'exec'); nb['cells'][i40[0]]['source'] = s
    i47 = [i for i in codes if "assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'" in src_of(i)]; assert len(i47) == 1, i47
    s = rep(src_of(i47[0]), "assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'\n"
            "_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))\n"
            "assert _v66ag_n_analog > 0, 'V66AG analog channel returned no candidates'\n",
            "_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text())) if _v66ag_analog.is_file() else 0   # (midx2 A) analog channel off\n")
    compile(s, 'cell47', 'exec'); nb['cells'][i47[0]]['source'] = s; tags.append(f'A cells {i40[0]} / {i47[0]}')

# ── J: e160 with ICEBERG + GLACIER only ──
if DO_J:
    i42 = [i for i in codes if src_of(i).count("_E160_CELL35_Z = '") == 1]; assert len(i42) == 1, i42
    c42 = src_of(i42[0]); mz = re.search(r"_E160_CELL35_Z = '([^']+)'", c42)
    e = zlib.decompress(base64.b64decode(mz.group(1))).decode('utf-8')
    a1 = "        # 1. Resolve checkpoints, kits, and metadata tables\n"
    b1 = "        _gl_hits = sorted([p for p in _assets.rglob('gl_runner.py')"
    i1, j1 = e.index(a1), e.index(b1); assert e.count(a1) == 1 and e.count(b1) == 1 and i1 < j1
    e = (e[:i1] + a1 + "        if not _M2_NOJN:   # (midx2 J) jnliang checkpoints / kits not loaded\n" + indent(e[i1 + len(a1):j1])
         + "        else:\n            _audit['n_v10_seeds'] = _audit['n_v11_seeds'] = 0\n" + e[j1:])
    a2 = "        _v7_amp = (_dev == 'cuda')\n"
    b2 = "        # 4. Virtual-Aware Spectral Formula Consensus"
    i2, j2 = e.index(a2), e.index(b2); assert e.count(a2) == 1 and e.count(b2) == 1 and i2 < j2
    e = (e[:i2] + "        if not _M2_NOJN:   # (midx2 J) caches + steps 3A-3D (jnliang scorers) skipped\n" + indent(e[i2:j2])
         + "        else:\n            _v10_out, _v9_out, _cp_out, _v11_out = {}, {}, {}, {}\n\n" + e[j2:])
    o6 = ("            if _has_i and _has_g:\n"
          "                _sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]; _audit['n_pos_fused'] += 1\n")
    n6 = ("            if _M2_NOJN:   # (midx2 J) ICEBERG + GLACIER only\n"
          "                if not (_has_i or _has_g):\n"
          "                    _new_preds.append(_sep.join(_cands)); _audit['n_m2_kept'] = _audit.get('n_m2_kept', 0) + 1; continue\n"
          "                _sdicts, _lams = ([_id, _gd], [0.5, 0.5]) if (_has_i and _has_g) else (([_id], [1.0]) if _has_i else ([_gd], [1.0]))\n"
          "                _audit['n_pos_fused'] += 1\n"
          "            elif _has_i and _has_g:\n"
          "                _sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]; _audit['n_pos_fused'] += 1\n")
    e = rep(e, o6, n6)
    e = rep(e, "        if not _is_rerun:\n            assert _audit['n_v10_scored'] >= 1",
            "        if not _is_rerun and not _M2_NOJN:\n            assert _audit['n_v10_scored'] >= 1")
    e = "_M2_NOJN = True   # (12-12 midx2 J) e160 without jnliang's scorers: ICEBERG + GLACIER same-formula fusion only\n" + e
    compile(e, 'e160', 'exec')
    c42n = c42[:mz.start(1)] + base64.b64encode(zlib.compress(e.encode('utf-8'), 9)).decode() + c42[mz.end(1):]
    compile(c42n, 'cell42', 'exec'); nb['cells'][i42[0]]['source'] = c42n; tags.append(f'J cell {i42[0]}')
    JN = ['jnliang/casmi26-scorer-v7-crossphys', 'jnliang/casmi26-scorer-v7-xinst', 'jnliang/casmi26-scorer-v9-fwdfrag',
          'jnliang/casmi26-scorer-v10-fwdfrag', 'jnliang/casmi26-scorer-v11-isomercross']
    md['dataset_sources'] = [d for d in md['dataset_sources'] if d not in JN]

# ── F: FR 3-25 off (opt-in) ──
if DO_F:
    i5 = [i for i in codes if src_of(i).count("ENABLE_FR325 = True ") == 1]; assert len(i5) == 1, i5
    s5 = rep(src_of(i5[0]), "ENABLE_FR325 = True ", "ENABLE_FR325 = False  # (midx2 F) 3 derived training inputs not public;")
    compile(s5, 'cell5', 'exec'); nb['cells'][i5[0]]['source'] = s5; tags.append(f'F cell {i5[0]}')
    FR = 'taeyangg4/casmi26-fr3to25-clean'; assert FR in md['dataset_sources']
    md['dataset_sources'] = [d for d in md['dataset_sources'] if d != FR]

if DO_T:
    assert RT_DS not in md['dataset_sources']; md['dataset_sources'] = md['dataset_sources'] + [RT_DS]; tags.append('T rebuilt rank_train')

if DO_U:   # (12-12) unmount what midx2 no longer reads: the analog inputs (cell 37 skips loading them when A) and catalogue-experiment-saner
    i37 = [i for i in codes if "casmi26-o1-v66ag-analog-input-v1/' + _name" in src_of(i)]; assert len(i37) == 1, i37
    s37 = src_of(i37[0])
    s37 = rep(s37, "for _name, _sha in {'analog_fpnet.py':", "for _name, _sha in ({} if True else {'analog_fpnet.py':")   # (midx2 U) analog off: inputs not loaded
    s37 = rep(s37, "'analog_ranker3.txt': '83ee5eab12497add3d8c1e31761c5a2c5d704729331f32d5f171bcaf6ce87ee0'}.items():",
              "'analog_ranker3.txt': '83ee5eab12497add3d8c1e31761c5a2c5d704729331f32d5f171bcaf6ce87ee0'}).items():")
    compile(s37, 'cell37', 'exec'); nb['cells'][i37[0]]['source'] = s37
    UN = ['beaachcities/casmi26-o1-v66ag-analog-input-v1', 'sanpier/catalogue-experiment-saner']
    assert all(u in md['dataset_sources'] for u in UN); md['dataset_sources'] = [d for d in md['dataset_sources'] if d not in UN]
    tags.append(f'U cell {i37[0]} + unmount analog-input / catalogue-saner')

if DO_N:   # (12-12) unmount dmitriigluzdov/casmi26-natural-product-panel-benchmark: its 14 files are read only by documentation cells
    # inside try/except (file listing, panel summary tables); PANEL = dataset_dir(...) is None when absent -> 'panel summary unavailable'
    PB = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark'; assert PB in md['dataset_sources']
    md['dataset_sources'] = [d for d in md['dataset_sources'] if d != PB]; tags.append('N unmount panel-benchmark')
    # frozen cell 54 (V43 receipt) asserts that every slug of V43_DATASET_SOURCES is mounted (ownA local run failed: (4, 5)) -> drop PB there
    def _n54(fz):
        s54 = rep(''.join(fz['cells'][54]['source']), f"'{PB}', ", '')
        compile(s54, 'frozen54', 'exec'); fz['cells'][54]['source'] = s54
    old_sha, new_sha = frozen_edit(_n54, '(midx2 N) cell 54 without panel-benchmark')
    tags.append(f'N frozen54 {old_sha[:12]}->{new_sha[:12]}')

if DO_S:   # (12-12) no silent truncation in frozen cell 41: ICE / GL / N1 partial results after a budget stop are discarded
    def _s41(fz):
        f = ''.join(fz['cells'][41]['source'])
        f = rep(f, """                                  site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
""", """                                  site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    _s_st = json.load(open(meta_f)).get('status') if os.path.exists(meta_f) else 'no meta'   # (midx2 S) all-or-nothing
    if _s_st != 'ok':
        print(f'ICE NOT COMPLETE (status {_s_st}) -> ALL ICE scores discarded, ranker order kept (midx2 S: no silent truncation)', flush=True)
        ICE_SCORES = {}; CLAW_ICE_HEALTH = f'ICE discarded: status {_s_st}'
""")
        f = rep(f, """    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
""", """    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
    _s_st = json.load(open(meta_f)).get('status') if os.path.exists(meta_f) else 'no meta'   # (midx2 S) all-or-nothing
    if gl_items and _s_st != 'ok':
        print(f'GL NOT COMPLETE (status {_s_st}) -> ALL GLACIER scores discarded, ICE only (midx2 S: no silent truncation)', flush=True)
        GL_SCORES = {}; CLAW_GL_HEALTH = f'GL discarded: status {_s_st}'
""")
        f = rep(f, """    _n1_out, N1_DRV, _n1_done = n1_run(_n1_run, N1_BUDGET) if _n1_run else ({}, {'status': 'nothing to score'}, set())
""", """    _n1_out, N1_DRV, _n1_done = n1_run(_n1_run, N1_BUDGET) if _n1_run else ({}, {'status': 'nothing to score'}, set())
    if _n1_run and N1_DRV.get('status') != 'ok':   # (midx2 S) all-or-nothing
        print(f"[N1] NOT COMPLETE (status {N1_DRV.get('status')}, done {len(_n1_done)} of {len(_n1_run)}) -> ALL N1 scores discarded "
              "(midx2 S: no silent truncation)", flush=True)
        _n1_out, _n1_done = {}, set()
""")
        compile(f, 'frozen41', 'exec'); fz['cells'][41]['source'] = f
    old_sha, new_sha = frozen_edit(_s41, '(midx2 S) cell 41 ICE/GL/N1 all-or-nothing')
    tags.append(f'S frozen41 {old_sha[:12]}->{new_sha[:12]}')

md = dict(md); md['id'] = 'wuliaokaola/' + slug; md['title'] = slug; md['code_file'] = slug + '.ipynb'
if arg('header'):
    assert nb['cells'][0]['cell_type'] == 'markdown'; nb['cells'][0]['source'] = open(arg('header')).read()
for i in codes:
    compile(src_of(i), f'c{i}', 'exec')
os.makedirs(out, exist_ok=True)
json.dump(nb, open(f'{out}/{md["code_file"]}', 'w'), ensure_ascii=False, indent=1)
json.dump(md, open(f'{out}/kernel-metadata.json', 'w'), indent=2)
print('midx2:', ' | '.join(tags), '->', out)
