"""(12-11 user "刚才冒烟那个里加缓存，重新冒烟测试" / "冒烟，不提交") e2e-alone: use the vLLM compile cache captured on Kaggle (12-09, r18r-lp v2
smoke, /root/.cache/vllm, keys 581e2e1c78 ...) instead of compiling every engine fresh.
  - cell 2 (the rule-18 e2e launcher) first extracts casmi26-vllm-compile-cache/compile_cache_e2e.tgz into / (members root/.cache/vllm/...;
    e2e-alone vLLM uses the default cache root /root/.cache, so the keys match: same engine configs, weights are not part of the key) and
    prints 'COMPILE CACHE EXTRACTED <n> files'. A missing / unreadable tarball only prints 'COMPILE CACHE MISSING' (fresh compile = old behaviour).
  - --unlight: undo patch_nb_light_smoke.py (FAST_STOP back to False) so the commit run executes every e2e stage (cache-hit check).
  - kernel-metadata: wuliaokaola/casmi26-vllm-compile-cache added.
Anchors asserted.  python ms2smiles/patch_nb_e2e_ccache.py NB_DIR [--unlight]   (in place)"""
import glob, json, sys

d = sys.argv[1]; UNLIGHT = '--unlight' in sys.argv
p = glob.glob(f'{d}/*.ipynb'); assert len(p) == 1, p; p = p[0]; nb = json.load(open(p))
LIGHT_NEW = ("FAST_STOP = not os.environ.get(\\'KAGGLE_IS_COMPETITION_RERUN\\')   # (12-09 light smoke, patch_nb_light_smoke.py) commit run: e2e stages skipped\\nif FAST_STOP:\\n"
             "    import shutil as _shls; _shls.copy(\\'/kaggle/working/submission.csv\\', \\'/kaggle/working/e2e/final_submission.csv\\')\\n"
             "    print(\\'LIGHT SMOKE: e2e stages skipped, library-fallback lists -> e2e/final_submission.csv; the scoring rerun runs every stage\\', flush=True)\\n")
LIGHT_OLD = ("FAST_STOP = False   # (12-03) SMOKE build: the commit run executes on the smoke molecules\\nif FAST_STOP:\\n"
             "    _ids = list(dict.fromkeys(pd.read_parquet(TEST, columns=[\\'molecule_id\\']).molecule_id))\\n"
             "    pd.DataFrame({\\'molecule_id\\': _ids, \\'smiles\\': [\\'C\\'] * len(_ids)}).to_csv(\\'/kaggle/working/e2e/final_submission.csv\\', index=False)\\n"
             "    print(\\'fast commit: placeholder written; the scoring rerun runs every stage\\', flush=True)\\n")
ANCHOR = "# (12-07 rule 18) e2e = d24m3polint cells 1-6 as a background process; the ONLY time check is T_START + 8.5 h\n"
CC = ('# (12-11 patch_nb_e2e_ccache.py) vLLM compile cache captured on Kaggle 12-09 (e2e-alone, /root/.cache/vllm): a hit skips torch.compile\n'
      'import glob as _ccg, tarfile as _cct\n'
      '_ccf = sorted(_ccg.glob(\'/kaggle/input/**/casmi26-vllm-compile-cache/compile_cache_e2e.tgz\', recursive=True))\n'
      'try:\n'
      '    with _cct.open(_ccf[0]) as _cc: _ccm = [m for m in _cc.getmembers() if m.name.startswith(\'root/.cache/vllm/\')]; _cc.extractall(\'/\', members=_ccm)\n'
      '    print(f\'COMPILE CACHE EXTRACTED {len(_ccm)} files from {_ccf[0]}\', flush=True)\n'
      'except Exception as _e:\n'
      '    print(f\'COMPILE CACHE MISSING ({_ccf} {_e!r:.200}): engines compile fresh\', flush=True)\n')
n_l = n_a = 0
for c in nb['cells']:
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    if UNLIGHT and LIGHT_NEW in s: n_l += s.count(LIGHT_NEW); s = s.replace(LIGHT_NEW, LIGHT_OLD)
    if s.startswith(ANCHOR): n_a += 1; s = ANCHOR + CC + s[len(ANCHOR):]
    c['source'] = s
assert n_a == 1, f'launcher anchor {n_a}'
assert n_l == (1 if UNLIGHT else 0), f'light-smoke anchor {n_l}'
for c in nb['cells']:
    if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
json.dump(nb, open(p, 'w'), indent=1, ensure_ascii=False)
mp = f'{d}/kernel-metadata.json'; md = json.load(open(mp)); CS = 'wuliaokaola/casmi26-vllm-compile-cache'
if CS not in md['dataset_sources']: md['dataset_sources'].append(CS)
json.dump(md, open(mp, 'w'), indent=1)
print('patched', p, '| unlight', UNLIGHT, '| cache dataset attached')
