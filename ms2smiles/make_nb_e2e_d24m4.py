"""(12-06 user "基于0.528，加入d12。分子式：0.7 smiles采样：0.5 logp：1.5 采样权重：15 加入 编辑可重现加分，w=0.5" -> "做") e2e-alone d24m4 =
d24m3 (casmi26-e2e-d24m3, LB 0.528) +
  1. d12 (12-layer DreaMS e2e v10, dataset casmi26-e2e-dreams12v10, sha 81cf0a07, as in v31x / sx / CODEX v2; same E2E12 code, ENV12, ARGS12 as dreams24):
     formula votes 32 per molecule, weight 0.7 (own votes file) | THIRD top-up on the dreams24 formulas x TOPUP_SCALE 0.5 (after mix4, cont2; capped at
     6.5 h) | HF prefix joint log P on the dreams24 DreaMS-format prompts (E2E12H prompts12_k), separate z term LPD_W 1.0
  2. share term 10 x 1.25 (12.5) -> 10 x 1.5 (15): main share of the merged samples 1/(1+0.5x3) = 0.4 vs 0.5 -> 15 x 0.4 = 6.0 ~ 12.5 x 0.5 = 6.25
  3. edit-reachable bonus w 0.5 (SUBMISSION.md "下次提交顺手做" 1): spec_nbr.py (CPU subprocess at the pcf start: train.parquet x test, 1 Da sqrt
     cosine, same ion mode, top 8 structures) -> pass-1 pcf_post.final (no bonus) -> edit_reach.reach_all(refs, pass-1 top 25) -> pass-2 final with
     vt = {m: set(ik14)}, w_vt 0.5 (key + 0.5 for pool candidates the rule reproduces). Local (library refs, class 1 in library): A +0.0012 / B +0.0064.
     edit_reach.py = edit_bonus_prep.reachable verbatim (A 151 / B 137 molecules identical); any failure -> pass-1 lists (no bonus).
Everything else = d24m3. SMOKE build (FAST_STOP False), kernel casmi26-e2e-d24m4.  python ms2smiles/make_nb_e2e_d24m4.py OUT_DIR"""
import ast, glob, json, os, sys
K = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt'; out = sys.argv[1]; os.makedirs(out, exist_ok=True); KS = 'casmi26-e2e-d24m4'
HERE = os.path.dirname(os.path.abspath(__file__))
S = f'{K}/nb_e2e_d24m3'; P = glob.glob(f'{S}/*.ipynb'); assert len(P) == 1, P
nb = json.load(open(P[0])); meta = json.load(open(f'{S}/kernel-metadata.json')); src = lambda i: ''.join(nb['cells'][i]['source'])


def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:140]); return s.replace(a, b)


def inner3(c):
    for n in ast.walk(ast.parse(c)):
        if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'compile': return n.args[0].value
    raise AssertionError('no compile() in cell 3')


# ---- cell 2: d12 model copy + sha pin + weights
c2 = src(2)
A2 = "CLEAN_VOTE, CLEAN_LP, LPC_W = True, True, 1.5\n"
c2 = rep(c2, A2, A2 + """# (12-06 d24m4) d12 = 12-layer DreaMS e2e v10 (casmi26-e2e-dreams12v10, as v31x): same E2E12 code / ENV12 / ARGS12 as dreams24;
# formula votes 32 (weight XVD_W 0.7), third top-up (dreams24 formulas x TOPUP_SCALE), HF joint log P on the DreaMS prompts (separate z term LPD_W 1.0)
DD12 = os.path.dirname([p for p in glob.glob('/kaggle/input/**/model.safetensors', recursive=True) if 'dreams12v10' in p][0]); MODELD12 = '/tmp/e2e_modeld12'
t0 = time.time(); shutil.copytree(DD12, MODELD12, ignore=shutil.ignore_patterns('*.whl', '*.py'), dirs_exist_ok=True)
h = hashlib.sha256()
with open(os.path.join(MODELD12, 'model.safetensors'), 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''):
        h.update(chunk)
print(f'd12 model copied in {time.time() - t0:.0f}s, sha256', h.hexdigest(), flush=True)
assert h.hexdigest() == '81cf0a070fe67c935366a0cba26dbcd2101fbaabcb4cc26b29a573c0cf1e866e', 'stale d12 (dreams12v10) dataset version mounted'
assert os.path.exists(os.path.join(MODELD12, 'formula_prior.json')), 'd12 formula_prior.json missing'
XVD_W, LPD_W, D12_TOPUP = 0.7, 1.0, True   # (12-06 user "改成1吧") d12 log P 1.5 -> 1
EDIT_W = 0.5   # (12-06 d24m4) edit-reachable bonus weight
""")
compile(c2, 'c2', 'exec'); nb['cells'][2]['source'] = c2

# ---- cell 3: d12 votes, votes file, third top-up
c3o = src(3); x = inner3(c3o)
A3 = "for k in range(len(pc)): print(f'--- clean 0.8B vote shard {k}:', open(f'/kaggle/working/e2e/votec_{k}.log', errors='replace').read()[-700:], flush=True)\n"
x = rep(x, A3, A3 + """# (12-06 d24m4) d12 vote samples (32 per molecule, DreaMS settings ARGS12 / ENV12, E2E12 code) -> votesd12.jsonl, weight XVD_W 0.7
td = time.time(); pd12 = []
try:
    _dld = time.time() + 60 * 60
    for k in range(N_GPU):
        env = {**os.environ, **ENV12, 'CUDA_VISIBLE_DEVICES': str(k), 'PYTHONPATH': ':'.join([SITE, E2E12, '/kaggle/working/e2e', D12]), 'PYTHONUNBUFFERED': '1',
               'E2E_VOTE_DUMP': f'/kaggle/working/e2e/votesd12_{k}.jsonl'}
        cmd = [sys.executable, E2E12 + '/infer_e2e.py', '--model_dir', MODELD12, '--test', TEST, '--prior', os.path.join(MODELD12, 'formula_prior.json'), '--dtype', 'float16',
               '--workers', '2', '--shard', f'{k}/{N_GPU}', '--out', f'/kaggle/working/e2e/voted12_{k}.csv', '--deadline', str(_dld), '--engine', 'vllm', '--split', '1'] + LIMIT + \\
              ['--vote', '32', '--dual', '--ce_list', '--seed', '0', '--adaptive_vote', '0'] + ARGS12
        pd12.append(subprocess.Popen(cmd, env=env, stdout=open(f'/kaggle/working/e2e/voted12_{k}.log', 'w'), stderr=subprocess.STDOUT))
    while any(q.poll() is None for q in pd12) and time.time() < _dld + 5 * 60: time.sleep(15)
    for q in pd12:
        if q.poll() is None: q.kill()
except Exception as _e:
    print('d12 votes FAILED (no d12 votes):', repr(_e), flush=True)
_vd = ''.join(open(f'/kaggle/working/e2e/votesd12_{k}.jsonl').read() for k in range(N_GPU) if os.path.exists(f'/kaggle/working/e2e/votesd12_{k}.jsonl'))
_nd = _vd.count('\\n'); open('/kaggle/working/e2e/votesd12.jsonl', 'w').write(_vd)
print(f'd12 votes: {_nd} molecules -> votesd12.jsonl ({time.time() - td:.0f}s) | exit', [q.returncode for q in pd12], flush=True)
for k in range(len(pd12)): print(f'--- d12 vote shard {k}:', open(f'/kaggle/working/e2e/voted12_{k}.log', errors='replace').read()[-700:], flush=True)
""")
x = rep(x, "(('votes4m', XV4_W, _n4), ('votes5', XV5_W, _n5), ('votesc', XVC_W, _nc))",
        "(('votes4m', XV4_W, _n4), ('votes5', XV5_W, _n5), ('votesc', XVC_W, _nc), ('votesd12', XVD_W, _nd))")
x = rep(x, "_TOPUPS = [('mix4', MODEL, D, {}), ('cont2', MODELC, D, {})]   # (tag, model dir, PYTHONPATH code dir, extra env): both Qwen-encoder models\n"
           "for _tag, _mdl, _code, _env in _TOPUPS:\n",
        "_QW = (SITE, '/kaggle/working/e2e', D)   # (tag, model dir, PYTHONPATH, extra env, infer script, extra args, latest end): (12-06 d24m4) + d12 (DreaMS settings) third\n"
        "_TOPUPS = [('mix4', MODEL, _QW, {}, '/kaggle/working/e2e/infer_e2e.py', [], 7.3), ('cont2', MODELC, _QW, {}, '/kaggle/working/e2e/infer_e2e.py', [], 7.3)]\n"
        "if D12_TOPUP: _TOPUPS.append(('d12', MODELD12, (SITE, E2E12, '/kaggle/working/e2e', D12), ENV12, E2E12 + '/infer_e2e.py', ARGS12, 6.5))\n"
        "for _tag, _mdl, _pp, _env, _inf, _xa, _lat in _TOPUPS:\n")
x = rep(x, "        _dlt = min(T_START + 7.3 * 3600, time.time() + 2.0 * 3600)\n", "        _dlt = min(T_START + _lat * 3600, time.time() + 2.0 * 3600)\n")
x = rep(x, "'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e', _code]), 'PYTHONUNBUFFERED': '1'}\n            cmd = [sys.executable, '/kaggle/working/e2e/infer_e2e.py', '--model_dir', _mdl,",
        "'PYTHONPATH': ':'.join(_pp), 'PYTHONUNBUFFERED': '1'}\n            cmd = [sys.executable, _inf, '--model_dir', _mdl,")
x = rep(x, "'--plan_from', f'/kaggle/working/e2e/shard{k}.plan.jsonl', '--plan_scale', str(TOPUP_SCALE)]\n",
        "'--plan_from', f'/kaggle/working/e2e/shard{k}.plan.jsonl', '--plan_scale', str(TOPUP_SCALE)] + _xa\n")
x = rep(x, "# (12-05 d24m3) TOP-UPS: mix4 then cont2,", "# (12-05 d24m3) TOP-UPS: mix4 then cont2 (then (12-06 d24m4) d12),")
compile(x, 'c3inner', 'exec')
t3 = ast.parse(c3o)
for n in ast.walk(t3):
    if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'compile': n.args[0] = ast.Constant(x); break
c3 = ast.unparse(t3); assert inner3(c3) == x
nb['cells'][3]['source'] = c3

# ---- cell 5: share 15, vt hook, d12 log P, spec_nbr + edit bonus (two-pass final)
c5 = src(5); pp0 = c5.index('PCF_SRC = '); pp1 = c5.index('\n', pp0); PCF = ast.literal_eval(c5[pp0 + len('PCF_SRC = '):pp1])
PCF = rep(PCF, 'SHARE_MULT = 1.25   # (12-05 d24m3) share term 10 -> 12.5\n', 'SHARE_MULT = 1.5   # (12-06 d24m4) share term 10 -> 15 (d24m3 12.5)\n')
PCF = rep(PCF, "flat_db=0.0, lp3=None, w_lp3=0.0, lps=None):", "flat_db=0.0, lp3=None, w_lp3=0.0, lps=None, vt=None, w_vt=0.0):")
KL = "        key = np.array([shs[i] + 2.0 * (k in db) + 0.25 * db.get(k, 0.0) for i, k in enumerate(ks)]) + ALPHA * zx\n"
PCF = rep(PCF, KL, KL + "        if w_vt and vt and vt.get(m):   # (12-06 d24m4) edit-reachable bonus: + w_vt for candidates in vt[m] (set of ik14)\n"
                        "            vv = np.array([k in vt[m] for k in ks], float); key = key + w_vt * vv; st['vt'] = st.get('vt', 0) + int(vv.sum()); st['vt_mol'] = st.get('vt_mol', 0) + 1\n")
compile(PCF, 'pcf_post', 'exec'); c5 = c5[:pp0] + 'PCF_SRC = ' + repr(PCF) + c5[pp1:]
# embedded spec_nbr.py / edit_reach.py (current files)
SN, ER = open(f'{HERE}/spec_nbr.py').read(), open(f'{HERE}/edit_reach.py').read(); compile(SN, 'spec_nbr', 'exec'); compile(ER, 'edit_reach', 'exec')
c5 = rep(c5, "FPZ_SRC = ", "SPECNBR_SRC = " + repr(SN) + "   # (12-06 d24m4) ms2smiles/spec_nbr.py\nEDITREACH_SRC = " + repr(ER) + "   # (12-06 d24m4) ms2smiles/edit_reach.py\nFPZ_SRC = ")
A5 = "        from rdkit import Chem as _ChemCheck; print('pcf: rdkit', _ChemCheck.rdBase.rdkitVersion, flush=True)\n"
c5 = rep(c5, A5, A5 + """        _snp = None   # (12-06 d24m4) spectral neighbours for the edit-reachable bonus: CPU subprocess (train.parquet x test), runs beside the GPU log P steps
        try:
            if EDIT_W:
                open('/kaggle/working/e2e/spec_nbr.py', 'w').write(SPECNBR_SRC); open('/kaggle/working/e2e/edit_reach.py', 'w').write(EDITREACH_SRC)
                _snp = subprocess.Popen([sys.executable, '-W', 'ignore', '/kaggle/working/e2e/spec_nbr.py', os.path.join(os.path.dirname(TEST), 'train.parquet'), TEST,
                                         '/kaggle/working/e2e/spec_nbr.json', '8'],
                                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'SPEC_NBR_THREADS': '2', 'OMP_NUM_THREADS': '2'},
                                        stdout=open('/kaggle/working/e2e/spec_nbr.log', 'w'), stderr=subprocess.STDOUT)
                print('edit bonus: spec_nbr started', flush=True)
        except Exception as _e:
            print('edit bonus: spec_nbr launch FAILED (no bonus):', repr(_e), flush=True); _snp = None
""")
A5b = "        _LP4 = _lp   # (12-04 d24m) mix4 HF joint log P (Qwen prompts) = a separate term LP4_W\n"
c5 = rep(c5, A5b, """        _LPD = {}   # (12-06 d24m4) d12 HF prefix joint log P on the dreams24 DreaMS-format prompts (e2e12h/prompts12_k) -> separate z term LPD_W 1.0
        try:
            _ld = T_START + 7.7 * 3600 - time.time(); print('d12 log P: time left', round(_ld / 60), 'min', flush=True)
            if LPD_W and _lp and _ld > 15 * 60 and all(os.path.exists(f'/kaggle/working/e2e12h/prompts12_{k}.json') for k in range(N_GPU)):
                _td = time.time(); _hd = []
                for k in range(N_GPU):
                    env = {**os.environ, **ENV12, 'CUDA_VISIBLE_DEVICES': str(k), 'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e12h', E2E12, '/kaggle/working/e2e', D12]), 'PYTHONUNBUFFERED': '1'}
                    cmd = [sys.executable, '-W', 'ignore', '/kaggle/working/e2e12h/hf_prefix_score.py', '--model_dir', MODELD12, '--prompts', f'/kaggle/working/e2e12h/prompts12_{k}.json',
                           '--cands', '/kaggle/working/e2e/pcf_union.csv', '--mode', 'prefix', '--dtype', 'float16', '--bs', '64', '--device', 'cuda',
                           '--joint', '--out', f'/kaggle/working/e2e/pcfd12_{k}.csv.lp.json', '--deadline', str(T_START + 7.7 * 3600)]
                    _hd.append(subprocess.Popen(cmd, env=env, stdout=open(f'/kaggle/working/e2e/hfd12_{k}.log', 'w'), stderr=subprocess.STDOUT))
                while any(q.poll() is None for q in _hd) and time.time() < T_START + 7.75 * 3600: time.sleep(10)
                for k, q in enumerate(_hd):
                    if q.poll() is None: q.kill()
                    print(f'd12 hf shard {k} exit {q.returncode}:', open(f'/kaggle/working/e2e/hfd12_{k}.log', errors='replace').read()[-400:], flush=True)
                    if os.path.exists(f'/kaggle/working/e2e/pcfd12_{k}.csv.lp.json'): _LPD.update(json.load(open(f'/kaggle/working/e2e/pcfd12_{k}.csv.lp.json')))
                print(f'd12 log P: {len(_LPD)} molecules -> separate term w {LPD_W} ({time.time() - _td:.0f}s)', flush=True)
            else:
                print('d12 log P skipped', flush=True)
        except Exception as _e:
            print('d12 log P FAILED (no d12 log P term):', repr(_e), flush=True); _LPD = {}
""" + A5b)
c5 = rep(c5, "'| LPC_W', LPC_W, flush=True)", "'| LPC_W', LPC_W, '| LPD_W', LPD_W, '| EDIT_W', EDIT_W, flush=True)")
c5 = rep(c5, "('cont2', _LPC), ('glacier', _GL)", "('cont2', _LPC), ('d12', _LPD), ('glacier', _GL)")
FC0 = c5.index("        _out, _st = pcf_post.final(_rows, _C, _lp, _db, gl=_GL,"); FC1 = c5.index("# (11-20) adduct element constraints\n", FC0) + len("# (11-20) adduct element constraints\n")
FC = c5[FC0:FC1]; assert c5.count(FC) == 1 and "lps=[(_LP5, LP5_W if _LP5 else 0.0)]," in FC
FCN = rep(FC, "_out, _st = pcf_post.final(_rows, _C, _lp, _db, gl=_GL,", "_fkw = dict(gl=_GL,")
FCN = rep(FCN, "lps=[(_LP5, LP5_W if _LP5 else 0.0)],", "lps=[(_LP5, LP5_W if _LP5 else 0.0), (_LPD, LPD_W if _LPD else 0.0)],")   # (12-06 d24m4) + d12 log P
FCN = FCN.rstrip('\n')
assert FCN.endswith("req=pcf_post.adduct_req(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])))   # (11-20) adduct element constraints")
FCN = FCN[:-len("req=pcf_post.adduct_req(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])))   # (11-20) adduct element constraints")] + \
      "req=pcf_post.adduct_req(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])))   # (11-20) adduct element constraints\n"
FCN += """        _out, _st = pcf_post.final(_rows, _C, _lp, _db, **_fkw)   # pass 1 (no edit bonus) = the d24m3 scoring
        try:   # (12-06 d24m4) edit-reachable bonus: neighbours' scaffolds x substituents of the pass-1 top 10 -> + EDIT_W for reproducible pool candidates
            _te = time.time(); _VTE = {}
            if EDIT_W and _snp is not None:
                try: _snp.wait(timeout=max(60, min(20 * 60, T_START + 8.7 * 3600 - time.time())))
                except Exception: _snp.kill()
                print('edit bonus: spec_nbr exit', _snp.returncode, '|', open('/kaggle/working/e2e/spec_nbr.log', errors='replace').read()[-400:], flush=True)
                if os.path.exists('/kaggle/working/e2e/spec_nbr.json'):
                    import importlib.util as _ilu
                    _sp = _ilu.spec_from_file_location('edit_reach', '/kaggle/working/e2e/edit_reach.py'); _er = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_er)
                    _refs = json.load(open('/kaggle/working/e2e/spec_nbr.json'))
                    _VTE = {m_: set(v_) for m_, v_ in _er.reach_all(_refs, {m_: str(s_).split(';') for m_, s_ in _out.items()}, deadline=T_START + 8.8 * 3600).items()}
                    print(f'edit bonus: neighbours for {len(_refs)} molecules | reachable keys {sum(map(len, _VTE.values()))} in {len(_VTE)} molecules ({time.time() - _te:.0f}s)', flush=True)
            if _VTE:
                _out2, _st2 = pcf_post.final(_rows, _C, _lp, _db, vt=_VTE, w_vt=EDIT_W, **_fkw)
                _chg = sum(_out2.get(m_) != _out.get(m_) for m_ in _out); _ch1 = sum((_out2.get(m_) or '').split(';')[0] != (_out.get(m_) or '').split(';')[0] for m_ in _out)
                print(f'edit bonus w {EDIT_W}: bonus candidates in final pools {_st2.get("vt", 0)} ({_st2.get("vt_mol", 0)} molecules) | lists changed {_chg} | top 1 changed {_ch1}', flush=True)
                _out, _st = _out2, _st2
            else:
                print('edit bonus: no reachable candidates / skipped -> pass-1 lists', flush=True)
        except Exception as _e:
            traceback.print_exc(); print('edit bonus FAILED (pass-1 lists kept):', repr(_e), flush=True)
"""
c5 = c5[:FC0] + FCN + c5[FC1:]
compile(c5, 'c5', 'exec'); nb['cells'][5]['source'] = c5

# ---- header
H = src(0).split('\n'); H[0] = '# CASMI 2026 — e2e 单独版 d24m4 = d24m3（LB 0.528）+ d12（投票 0.7 / 补采 ×0.5 / log P 1）+ 采样项系数 15 + 编辑可重现加分 w 0.5（12-06）'
B = ('\n## 本版改动（12-06，相对 d24m3）\n'
     '- **d12 回来**（12 层 DreaMS e2e v10，casmi26-e2e-dreams12v10，sha 81cf0a07；与 dreams24 同一套 E2E12 代码 / ENV12 / ARGS12）：分子式投票 32 票、权重 0.7；'
     '在 dreams24 分子式上第三路补采 ×0.5（mix4、cont2 之后，最晚 6.5 h 截止）；HF 联合 log P（dreams24 的 DreaMS 格式提示词）单独 z 项 1（用户 12-06“改成1吧”）。\n'
     '- **采样项系数 12.5 → 15**（三路补采后主模型样本占合并的 0.4，15 × 0.4 = 6.0 ≈ d24m3 的 12.5 × 0.5）。\n'
     '- **编辑可重现加分 w 0.5**：CPU 谱近邻（train.parquet × 测试谱，1 Da 开方余弦、同离子模式、前 8 结构）→ 第一遍打分（无加分）前 25 → 反向编辑规则可重现的池内候选最终键 +0.5 → 第二遍打分。'
     '本地（class 1 在库）：A +0.0012 / B +0.0064（npex +0.0069 / +0.0115）。任何失败 → 第一遍列表。\n'
     '- log P 权重：dreams24 1.5 / mix4 0.75 / mix5 0.75 / cont2 1.5 / d12 1；投票 dreams24 1 / mix4 0.9 / mix5 0.9 / cont2 0.7 / d12 0.7。\n'
     '\n## 预期 LB\n- 基准 d24m3 0.528。**预期 0.525–0.540**（d12 在本地无干净验证；编辑加分本地为正）。耗时约 6–6.5 h。\n')
nb['cells'][0]['source'] = '\n'.join(H).rstrip('\n') + '\n' + B
for i, cc in enumerate(nb['cells']):
    if cc['cell_type'] == 'code': compile(''.join(cc['source']), f'c{i}', 'exec')
meta['id'] = f'wuliaokaola/{KS}'; meta['title'] = KS; meta.pop('id_no', None)
if 'wuliaokaola/casmi26-e2e-dreams12v10' not in meta['dataset_sources']: meta['dataset_sources'] = sorted(meta['dataset_sources'] + ['wuliaokaola/casmi26-e2e-dreams12v10'])
json.dump(nb, open(f"{out}/{os.path.basename(P[0])}", 'w'), ensure_ascii=False, indent=1); json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
print('built', out, meta['id'])
