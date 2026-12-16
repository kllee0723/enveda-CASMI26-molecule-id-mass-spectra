"""(11-18 plan item 1 for the e2e-alone flow, user "自动继续下一步") The 0.308 notebook (make_nb_e2e_mix4_fused.py: mix4, share + DB 2/0.25, fused
formulas, no F2 / FPNet, --ce_list --seed 0) + the PubChem post-pass (pcf_post.py: same-formula PubChem candidates, top 100 by Tanimoto to the e2e
top 5, scored by mix4 log P with the sampling's prompt arguments, key = score + 2 [DB] + 0.25 pop + 3 z(log P)).
Changes: cell 3 sampling command + '--debug_out shard{k}.debug.parquet' (prompt formulas; output only); new cell 5 after the database pass.
Guards: skipped when started after 7.9 h; scoring stops at 8.75 h (--union_deadline) and is killed at 8.8 h; any failure keeps the lists.
Local: far60 +0.042 [+0.018, +0.066] (LB model), far65 extra +0.029; replay of this module on far60 (real DB flags) 0.548 -> 0.648.
--smoke: FAST_STOP False (the commit run samples SMOKE_N molecules and runs the post-pass on them).
  python ms2smiles/make_nb_e2e_mix4_pcf.py OUT_DIR SLUG [--smoke]"""
import ast, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); out_dir, slug = sys.argv[1:3]; SMOKE = '--smoke' in sys.argv
subprocess.run([sys.executable, os.path.join(HERE, 'make_nb_e2e_mix4_fused.py'), out_dir, slug], check=True)
p = f'{out_dir}/{slug}.ipynb'; nb = json.load(open(p))


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:100]); return s.replace(old, new, 1)


c3 = ''.join(nb['cells'][3]['source']); lit = [n for n in ast.walk(ast.parse(c3)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and 'SMOKE_N' in n.value][0]
seg = ast.get_source_segment(c3, lit); code = lit.value; assert c3.count(seg) == 1
code = rep(code, "['--vote', '32', '--dual', '--ce_list', '--seed', '0']",
           "['--vote', '32', '--dual', '--ce_list', '--seed', '0', '--debug_out', f'/kaggle/working/e2e/shard{k}.debug.parquet']   # (11-18 pcf) prompt formulas")
nb['cells'][3]['source'] = c3.replace(seg, repr(code)); compile(nb['cells'][3]['source'], 'c3', 'exec')
if SMOKE:
    c2 = ''.join(nb['cells'][2]['source'])
    nb['cells'][2]['source'] = rep(c2, "FAST_STOP = not os.getenv('KAGGLE_IS_COMPETITION_RERUN')",
                                   "FAST_STOP = False   # (11-18 pcf smoke) the commit run samples SMOKE_N molecules and runs the PubChem post-pass on them")
CELL = r'''# (11-18) PubChem post-pass (ms2smiles/pcf_post.py): same-formula PubChem candidates scored by the e2e log P; any failure keeps the lists
import glob, json, traceback
if not FAST_STOP:
    try:
        _t0 = time.time(); print(f'pcf: start at {(_t0 - T_START) / 3600:.2f} h', flush=True)
        if _t0 > T_START + 7.9 * 3600:
            raise RuntimeError('pcf skipped: started after 7.9 h')
        open('/kaggle/working/e2e/pcf_post.py', 'w').write(PCF_SRC)
        if SITE not in sys.path: sys.path.insert(0, SITE)   # rdkit lives in SITE (v1 smoke: ModuleNotFoundError in the pool workers)
        sys.path.insert(0, '/kaggle/working/e2e'); import pcf_post, db_rerank
        from rdkit import Chem as _ChemCheck; print('pcf: rdkit', _ChemCheck.rdBase.rdkitVersion, flush=True)
        _rows = db_rerank.load_dumps(sorted(glob.glob('/kaggle/working/e2e/shard*.all.jsonl')))
        _dbg = {}
        for _f in sorted(glob.glob('/kaggle/working/e2e/shard*.debug.parquet')):
            _dbg.update(dict(pd.read_parquet(_f)[['molecule_id', 'formulas']].values))
        _nodb = dict(pd.read_csv('/kaggle/working/e2e/submission_nodb.csv', dtype=str, keep_default_na=False).values)
        _paths = dict(mass=db_rerank.first('pubchem_tier__pc_mass.npy'), off=db_rerank.first('pubchem_tier__pc_off.npy'),
                      smi=db_rerank.first('pubchem_tier__pc_smiles.npy'), ik=db_rerank.first('pc_ik14.npy'))
        assert all(_paths.values()), _paths
        _g10 = lambda pat: (sorted(glob.glob(f'/kaggle/input/**/{pat}', recursive=True), key=len) or [None])[0]   # (11-19 user "改") unified 10k fingerprint
        _fi, _cb, _bt = _g10('fingerprint_index.py'), _g10('casmi26-v3-models/code/casmi/chem.py'), _g10('casmi26-v2-pool/fp_bits.npy')
        if _fi and _cb and _bt: _paths.update(fpi=os.path.dirname(_fi), code=os.path.dirname(os.path.dirname(_cb)), bits=_bt)
        print(f'pcf: dumps {len(_rows)} molecules, prompt formulas {len(_dbg)}, PubChem {_paths["mass"]} | selection {"10k fingerprint" if "fpi" in _paths else "Morgan (10k files not found)"}', flush=True)
        _C = pcf_post.build(_rows, _dbg, _nodb, _paths, '/kaggle/working/e2e/pcf_union.csv', workers=4)
        print(f'pcf: candidates {sum(len(v) for v in _C.values())} for {len(_C)} molecules ({time.time() - _t0:.0f}s)', flush=True)
        _procs, _logs = [], []
        for k in range(N_GPU):
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(k), 'PYTHONPATH': ':'.join([SITE, '/kaggle/working/e2e', D]), 'PYTHONUNBUFFERED': '1'}
            cmd = [sys.executable, '/kaggle/working/e2e/infer_e2e.py', '--model_dir', MODEL, '--test', TEST,
                   '--prior', os.path.join(MODEL, 'formula_prior.json'), '--dtype', 'float16', '--workers', '2',
                   '--shard', f'{k}/{N_GPU}', '--out', f'/kaggle/working/e2e/pcf{k}.csv', '--engine', 'vllm', '--split', '160,64,32'] + LIMIT + \
                  ['--vote', '32', '--dual', '--ce_list', '--seed', '0', '--score_only', '--union_csv', '/kaggle/working/e2e/pcf_union.csv',
                   '--union_top', '200', '--union_deadline', str(T_START + 8.75 * 3600)]
            _logs.append(open(f'/kaggle/working/e2e/pcf{k}.log', 'w'))
            _procs.append(subprocess.Popen(cmd, env=env, stdout=_logs[-1], stderr=subprocess.STDOUT))
        while any(q.poll() is None for q in _procs) and time.time() < T_START + 8.8 * 3600:
            time.sleep(20)
        for q in _procs:
            if q.poll() is None: q.kill()
        _lp = {}
        for k in range(N_GPU):
            _f = f'/kaggle/working/e2e/pcf{k}.csv.lp.json'
            if os.path.exists(_f): _lp.update(json.load(open(_f)))
            print(f'pcf shard {k}:', open(f'/kaggle/working/e2e/pcf{k}.log', errors='replace').read()[-600:], flush=True)
        _db, _src = db_rerank.lookup({r[0] for v in _rows.values() for r in v} | {kk for v in _C.values() for kk, _ in v})
        _out, _st = pcf_post.final(_rows, _C, _lp, _db)
        sub.to_csv('/kaggle/working/e2e/submission_pre_pcf.csv', index=False)
        sub['smiles'] = [_out.get(m) or s for m, s in zip(sub.molecule_id, sub.smiles)]
        sub.to_csv('/kaggle/working/submission.csv', index=False)
        print(f'pcf: done, {_st}, log P for {len(_lp)} molecules ({time.time() - _t0:.0f}s, at {(time.time() - T_START) / 3600:.2f} h)', flush=True)
    except Exception:
        traceback.print_exc(); print('PCF FAILED or skipped: lists kept', flush=True)
'''
src = 'PCF_SRC = ' + repr(open(os.path.join(HERE, 'pcf_post.py')).read()) + '\n' + CELL
compile(src, 'pcf', 'exec')
nb['cells'].append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src))
json.dump(nb, open(p, 'w'), ensure_ascii=False)
print('built', p, '| cells', len(nb['cells']), '| smoke' if SMOKE else '')
