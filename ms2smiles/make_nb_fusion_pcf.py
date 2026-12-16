"""(11-18 user "第1次不拆，看结果…如果可行，冒烟") 0.506 fusion (make_nb_fusion_c3gate.py: 0.504-seed0 + class-3 gate) + improvement 1 inside Union D:
  cell 1  e2e driver: + --dump_all e2e.all.jsonl (output only); embedded infer_e2e scores public[:150] instead of [:25] for --union_csv
          (so the PubChem candidates appended to the public lists get a log P)
  cell 23 A_LP 2 -> 5; before public.csv is written: wait for the e2e sampling to finish (e2e.csv.hb 'done', the process gone, or 7.3 h),
          build PubChem candidates with pcf_post.py (formulas = the 3 formulas with the largest tier-0 sample share in the dump -- the embedded
          infer_e2e's --debug_out holds pre-vote formulas; top 100 by Morgan Tanimoto to the e2e top 5), append them to every public list after
          its top 25; Union D adds them as candidates (rank term -log 26, share 0, no penalty; local CP had no effect). Any failure -> 0.506 flow.
Local (fus_pcf_eval.py, original eval v3, real midx lists, mix2): A_LP 5 + PubChem far60 +0.036 [+0.013, +0.057], far65x +0.043 [+0.023, +0.068]
(A_LP alone +0.025 / +0.029; PubChem at A_LP 2 +0.005 / +0.005). Compare 0.506.
  python ms2smiles/make_nb_fusion_pcf.py OUT_DIR SLUG [--smoke]"""
import ast, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); out_dir, slug = sys.argv[1:3]; SMOKE = '--smoke' in sys.argv
MIDX_F = next((int(x.split('=')[1]) for x in sys.argv if x.startswith('--midx_f=')), 3)   # (11-19 user "下一版试一下") midx top-N formulas; 0 = as v1/v2
ALP = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('--alp=')), 5.0)   # (11-18 user "倾向于A_LP=2或3") v1 used 5 (LB 0.506 = ±0)
subprocess.run([sys.executable, os.path.join(HERE, 'make_nb_fusion_c3gate.py'), out_dir, slug], check=True)
p = f'{out_dir}/submission.ipynb'; nb = json.load(open(p))


def rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:90]); return s.replace(old, new)


def patch_const(cell_src, pred, fn):
    """replace the string constant selected by pred with fn(value), keeping the cell's code around it"""
    lit = [x for x in ast.walk(ast.parse(cell_src)) if isinstance(x, ast.Constant) and isinstance(x.value, str) and pred(x.value)]
    assert len(lit) == 1, len(lit); seg = ast.get_source_segment(cell_src, lit[0]); assert cell_src.count(seg) == 1
    return cell_src.replace(seg, repr(fn(lit[0].value)))


c1 = ''.join(nb['cells'][1]['source'])
c1 = patch_const(c1, lambda v: 'Standalone end-to-end inference' in v,
                 lambda v: rep(v, "public.get(m, '').split(';')[:25]", "public.get(m, '').split(';')[:150]"))   # (11-18) PubChem candidates appended after the top 25
c1 = patch_const(c1, lambda v: 'infer_e2e' in v and "'--split', sys.argv[4]]" in v,
                 lambda v: rep(v, "'--split', sys.argv[4]] + EAGER", "'--split', sys.argv[4], '--dump_all', E + '/e2e.all.jsonl'] + EAGER"))
compile(c1, 'c1', 'exec'); nb['cells'][1]['source'] = c1

c23 = ''.join(nb['cells'][23]['source'])
def p23(code):
    code = rep(code, "AL, BE, A_LP, B_SHARE, C_E2E = (3.0, 0.5, 2.0, 20.0, 3.0)",
               f"AL, BE, A_LP, B_SHARE, C_E2E = (3.0, 0.5, {ALP:g}, 20.0, 3.0)   # (11-18) A_LP {ALP:g} with the PubChem candidates (make_nb_fusion_pcf.py --alp)\nPCF_ON = True\nMIDX_F = {MIDX_F}   # (11-19) midx top-N formulas added to the PubChem formula set (0 = e2e formulas only)")
    old = "_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False).to_csv('/kaggle/working/e2e/public.tmp', index=False)\n"
    new = ("_pub = _pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)\n"
           "_PCF = {}   # (11-18) molecule -> PubChem candidate SMILES (pcf_post.py), appended to the public lists for the e2e log P\n"
           "if PCF_ON:\n"
           "    try:\n"
           "        import glob as _glob, json as _js, sys as _sy, traceback as _tb\n"
           "        _hb = '/kaggle/working/e2e/e2e.csv.hb'\n"
           "        def _e2e_done():\n"
           "            try: return open(_hb).read().strip().split('\\n')[-1].split()[1] == 'done'\n"
           "            except Exception: return False\n"
           "        while not _e2e_done() and E2E_PROC is not None and E2E_PROC.poll() is None and _time.time() < E2E_T0 + 7.3 * 3600:\n"
           "            _time.sleep(30)\n"
           "        print(f'pcf: e2e sampling done {_e2e_done()} at {(_time.time() - E2E_T0) / 3600:.2f} h', flush=True)\n"
           "        if _time.time() < E2E_T0 + 7.6 * 3600 and _os.path.exists('/kaggle/working/e2e/e2e.all.jsonl'):\n"
           "            open('/tmp/pcf_post.py', 'w').write(PCF_SRC); _sy.path.insert(0, '/tmp'); import pcf_post as _pp\n"
           "            _first = lambda n: (sorted(_glob.glob(f'/kaggle/input/**/{n}', recursive=True), key=len) or [None])[0]\n"
           "            _paths = dict(mass=_first('pubchem_tier__pc_mass.npy'), off=_first('pubchem_tier__pc_off.npy'), smi=_first('pubchem_tier__pc_smiles.npy'), ik=_first('pc_ik14.npy'))\n"
           "            assert all(_paths.values()), _paths\n"
           "            _fi, _cb, _bt = _first('fingerprint_index.py'), _first('casmi26-v3-models/code/casmi/chem.py'), _first('casmi26-v2-pool/fp_bits.npy')   # (11-19 user \"改\") unified 10k fingerprint\n"
           "            if _fi and _cb and _bt: _paths.update(fpi=_os.path.dirname(_fi), code=_os.path.dirname(_os.path.dirname(_cb)), bits=_bt)\n"
           "            print('pcf: selection', '10k fingerprint' if 'fpi' in _paths else 'Morgan (10k files not found)', flush=True)\n"
           "            _rows = {}\n"
           "            for _l in open('/kaggle/working/e2e/e2e.all.jsonl'):\n"
           "                _d = _js.loads(_l); _rows[str(_d['m'])] = _d['rows']\n"
           "            _nodb = dict(_pd.read_csv('/kaggle/working/e2e/e2e.csv', dtype=str, keep_default_na=False).values) if _os.path.exists('/kaggle/working/e2e/e2e.csv') else {}\n"
           "            _MF = {}   # (11-19 user \"midx的lb分数更高，分子式正确率应该更高，下一版试一下\") formulas of the midx top MIDX_F (public list) added to the e2e formulas\n"
           "            if MIDX_F:\n"
           "                from rdkit import Chem as _Ch; from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF\n"
           "                for _m, _s in zip(_pub.molecule_id, _pub.smiles):\n"
           "                    _fs = [_CMF(_q) for _q in (_Ch.MolFromSmiles(_x) for _x in [x for x in str(_s).split(';') if x][:MIDX_F]) if _q is not None]\n"
           "                    if _fs: _MF[str(_m)] = list(dict.fromkeys(_fs))\n"
           "            print(f'pcf: midx top {MIDX_F} formulas for {len(_MF)} molecules', flush=True)\n"
           "            _t = _time.time(); _C = _pp.build(_rows, {}, _nodb, _paths, '/tmp/pcf_union.csv', workers=2, extra=_MF)\n"
           "            _PCF = {m: [s for _k, s in v] for m, v in _C.items()}\n"
           "            print(f'pcf: {sum(len(v) for v in _PCF.values())} PubChem candidates for {len(_PCF)} molecules ({_time.time() - _t:.0f}s)', flush=True)\n"
           "        else:\n"
           "            print('pcf: skipped (time or no dump)', flush=True)\n"
           "    except Exception:\n"
           "        _tb.print_exc(); _PCF = {}; print('pcf FAILED: 0.506 flow', flush=True)\n"
           "_pub['smiles'] = [';'.join([x for x in s.split(';') if x][:25] + _PCF.get(str(m), [])) if _PCF.get(str(m)) else s for m, s in zip(_pub.molecule_id, _pub.smiles)]\n"
           "_pub.to_csv('/kaggle/working/e2e/public.tmp', index=False)\n")
    code = rep(code, old, new)
    old_u = ("            c[k] = [s, -_np.log(26), e_cos, lp.get(s), share, float(tier == 2), 1.0, float(k in _UNION_DB)]\n"
             "    v = list(c.values())\n")
    new_u = ("            c[k] = [s, -_np.log(26), e_cos, lp.get(s), share, float(tier == 2), 1.0, float(k in _UNION_DB)]\n"
             "    for s in _PCF.get(str(mid), []):   # (11-18) PubChem candidates: rank term -log 26, share 0, no e2e-only penalty\n"
             "        m_, k = _mol(s)\n"
             "        k = k or s\n"
             "        if k not in c:\n"
             "            c[k] = [s, -_np.log(26), cos(m_), lp.get(s), 0.0, 0.0, 0.0, 0.0]\n"
             "    v = list(c.values())\n")
    code = rep(code, old_u, new_u)
    return 'PCF_SRC = ' + repr(open(os.path.join(HERE, 'pcf_post.py')).read()) + '\n' + code
c23 = patch_const(c23, lambda v: 'def _union(mid, public)' in v, p23)
compile(c23, 'c23', 'exec'); compile(ast.parse(c23).body[0].body[0].value.args[0].args[0].value, 'c23inner', 'exec'); nb['cells'][23]['source'] = c23
if SMOKE:   # as make_nb_fusion_glpost.py --smoke: the commit run executes e2e + every cell on the 12 commit molecules
    nb['cells'][1]['source'] = rep(''.join(nb['cells'][1]['source']), "if not E2E_RERUN:  # fast commit", "E2E_SMOKE = True   # smoke (11-18 pcf)\nif not E2E_RERUN and not E2E_SMOKE:  # fast commit")
    nb['cells'][2]['source'] = rep(''.join(nb['cells'][2]['source']), "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
json.dump(nb, open(p, 'w'), ensure_ascii=False)
print('built', p, slug, f'| A_LP {ALP:g} | midx formulas top {MIDX_F}', '| smoke' if SMOKE else '')
