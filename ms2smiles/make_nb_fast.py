"""Build "0.496 + speed-ups" (user 11-12 20:50: "先交 0.496 + 提速，出分后确认是 0.496 再提交排序器版"): the mix3 fusion notebook (fusion-mix3-extlib-al3,
LB 0.496) with ONLY two frozen-pipeline cells changed, both verified byte-identical on a T4 (11-12):
  cell 32 (engine 2): eng2_fast.py from the private dataset casmi26-eng2-fast = eng_runner + ranker cache (sklearn 1.6.1) + training-structure
                      fingerprint cache + single-thread scoring + 4 channel workers (T4: 56 -> 41 min)
  cell 34 (PubChem channel): pc_fast_patch.py on the written probe_core2.py = precomputed tier fingerprints (T4: ~58 -> 7 min)
Everything else, e2e included (no --seed: an exact reproduction of 0.496 needs the same e2e sampling; contract rule 1 exception, recorded in our internal work log), unchanged.
  python make_nb_fast.py OUT_DIR SLUG [--v2] [--frozen_out FILE.ipynb]
--v2 (user 11-12 23:00 "同意，先改" + "可以取消 nice 19 吗"): leave e2e a core: cell 32 3 channel workers (was 4); cells 36-39 BLAS/OpenMP/torch
     threads 3 and LightGBM num_threads 3 (was 4), restored after cell 39; e2e driver without os.nice(19) (e2e is the critical path).
     Output must stay byte-identical (local check with --frozen_out).
--smoke (user 11-12 23:15 "kaggle 冒烟"): COMMIT_MODE 'smoke' + e2e on the 12 commit molecules (both only affect commit runs; the scoring
     rerun is unchanged, so the smoke version itself can be submitted).
--repro (11-13): e2e reproducible: per-request sampling seed (seed 0 formula of infer_e2e.py) + rank / vote timeout 600 s (was 60).
--union AL,A_LP,B,C (11-13): Union D weights (grid on mix3: 1,3,20,3; default 3,2,20,3).
--frozen_out: also write the pinned frozen pipeline as a plain notebook (local frozen_fork.py check)."""
import base64, hashlib, json, os, re, sys
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; SRC = os.environ.get('FAST_SRC', f'{B}/kaggle_tt/nb_fusion_mix3_extlib_al3')   # (11-18 user "快速融合版 + 0.504到0.506的改进") FAST_SRC: base notebook dir
out_dir, slug = sys.argv[1], sys.argv[2]
nb = json.load(open(f'{SRC}/submission.ipynb')); meta = json.load(open(f'{SRC}/kernel-metadata.json'))
def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:80]); return s.replace(old, new, 1)
c9 = ''.join(nb['cells'][9]['source'])
b64 = re.search(r"FROZEN_B64 = '([^']*)'", c9).group(1); old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c9).group(1)
raw = base64.b64decode(b64); assert hashlib.sha256(raw).hexdigest() == old_sha; fz = json.loads(raw)
FIND = ("import glob as _gf, hashlib as _hf\n"
        "_FAST = sorted(_gf.glob('/kaggle/input/**/casmi26-eng2-fast/**/eng2_fast.py', recursive=True) + _gf.glob('/kaggle/input/**/casmi26-eng2-fast/eng2_fast.py', recursive=True))\n"
        "assert _FAST, 'casmi26-eng2-fast dataset not mounted'\n"
        "FAST_DIR = os.path.dirname(_FAST[0]); print('SPEEDUP package', FAST_DIR, {f: _hf.sha256(open(os.path.join(FAST_DIR, f), 'rb').read()).hexdigest()[:12] for f in ('eng2_fast.py', 'pc_fast_patch.py')}, flush=True)\n")
c32 = ''.join(fz['cells'][32]['source'])
c32 = rep(c32, "ENG = {}\ntry:\n    _t0 = time.time()\n    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, 'eng_runner.py'), os.path.join(COMP, 'test.parquet'),\n"
                    "                         os.path.join(COMP, 'train.parquet'), os.path.join(COMP, 'sample_submission.csv'),\n"
                    "                         '/kaggle/working/eng_lists.json'], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env={**os.environ, 'PYTHONHASHSEED': '0'})\n",
          "ENG = {}\n" + FIND +
          "try:\n    _t0 = time.time()\n    rr = subprocess.run([sys.executable, os.path.join(FAST_DIR, 'eng2_fast.py'), ENG_DIR, os.path.join(COMP, 'test.parquet'),\n"
          "                         os.path.join(COMP, 'train.parquet'), os.path.join(COMP, 'sample_submission.csv'),\n"
          "                         '/kaggle/working/eng_lists.json', FAST_DIR], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR,\n"
          "                        env={**os.environ, 'PYTHONHASHSEED': '0', 'ENG2_FP_CACHE': os.path.join(FAST_DIR, 'train_fp_cache_c.npz'), 'ENG2_PREDICT_THREADS': '1', 'ENG2_CHAN_WORKERS': '4'})   # speed-up (11-12): identical output\n")
fz['cells'][32]['source'] = c32
c34 = ''.join(fz['cells'][34]['source'])
c34 = rep(c34, "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n",
          "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n" + FIND +
          "_rp = subprocess.run([sys.executable, os.path.join(FAST_DIR, 'pc_fast_patch.py'), '/kaggle/working/probe_core2.py', '/kaggle/working/probe_core2.py'], capture_output=True, text=True)\n"
          "print('SPEEDUP pc_fast patch:', _rp.stdout.strip(), _rp.stderr[-500:], flush=True); assert _rp.returncode == 0   # precomputed tier fingerprints (11-12): identical output\n")
fz['cells'][34]['source'] = c34
V2 = '--v2' in sys.argv
if V2:
    fz['cells'][32]['source'] = rep(fz['cells'][32]['source'], "'ENG2_CHAN_WORKERS': '4'", "'ENG2_CHAN_WORKERS': '3'")   # v2: one core for e2e
    fz['cells'][36]['source'] = ("import torch as _tv2; from threadpoolctl import threadpool_limits as _tplv2   # v2 (11-12): 3 threads in cells 36-39, one core for e2e\n"
                                 "_TPLV2 = _tplv2(3); _TV2_N = _tv2.get_num_threads(); _tv2.set_num_threads(3)\n" + ''.join(fz['cells'][36]['source']))
    fz['cells'][37]['source'] = rep(''.join(fz['cells'][37]['source']), "b.predict(Xs, num_threads=4)", "b.predict(Xs, num_threads=3)")
    fz['cells'][39]['source'] = ''.join(fz['cells'][39]['source']) + "\n_TPLV2.restore_original_limits(); _tv2.set_num_threads(_TV2_N)   # v2: end of the 3-thread section\n"
if '--frozen_out' in sys.argv:
    json.dump(fz, open(sys.argv[sys.argv.index('--frozen_out') + 1], 'w'), ensure_ascii=False)
new_raw = json.dumps(fz, ensure_ascii=False).encode(); new_sha = hashlib.sha256(new_raw).hexdigest()
nb['cells'][9]['source'] = c9.replace(b64, base64.b64encode(new_raw).decode(), 1).replace(old_sha, new_sha)
if V2:
    c1 = ''.join(nb['cells'][1]['source'])
    nb['cells'][1]['source'] = rep(c1, "os.nice(19)\\n", "pass  # v2 (11-12): no os.nice(19), e2e is the critical path\\n")
if '--smoke' in sys.argv:
    nb['cells'][1]['source'] = rep(''.join(nb['cells'][1]['source']), "if not E2E_RERUN:  # fast commit", "E2E_SMOKE = True   # smoke (11-12): e2e on the 12 commit molecules too\nif not E2E_RERUN and not E2E_SMOKE:  # fast commit")
    nb['cells'][2]['source'] = rep(''.join(nb['cells'][2]['source']), "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
if '--repro' in sys.argv:   # (11-13) e2e independent of run time: per-request sampling seed (as the current infer_e2e.py --seed 0, contract rule 1) + RDKit rank / vote timeout 60 -> 600 s
    c1 = ''.join(nb['cells'][1]['source'])
    c1 = rep(c1, "[SamplingParams(n=ns, temperature=args.temperature, top_p=0.95, max_tokens=args.max_new)\\n                                 for ns in shares], use_tqdm=False)",
             "[SamplingParams(n=ns, temperature=args.temperature, top_p=0.95, max_tokens=args.max_new, seed=(__import__(\\'zlib\\').crc32(t.encode())) % (2 ** 31))\\n                                 for t, ns in zip(texts, shares)], use_tqdm=False)")
    c1 = rep(c1, "ap.add_argument(\\'--rank_timeout\\', type=float, default=60,", "ap.add_argument(\\'--rank_timeout\\', type=float, default=600,")
    nb['cells'][1]['source'] = c1
if '--union' in sys.argv:   # (11-13) Union D weights "AL,A_LP,B_SHARE,C_E2E" (BE kept 0.5); grid on mix3: 1,3,20,3
    al, alp, bs, ce = [float(x) for x in sys.argv[sys.argv.index('--union') + 1].split(',')]
    c23 = ''.join(nb['cells'][23]['source'])
    nb['cells'][23]['source'] = rep(c23, "AL, BE, A_LP, B_SHARE, C_E2E = (3.0, 0.5, 2.0, 20.0, 3.0)", f"AL, BE, A_LP, B_SHARE, C_E2E = ({al}, 0.5, {alp}, {bs}, {ce})")
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
os.makedirs(out_dir, exist_ok=True); json.dump(nb, open(f'{out_dir}/submission.ipynb', 'w'), ensure_ascii=False)
meta['id'] = f'wuliaokaola/{slug}'; meta['title'] = slug; meta['dataset_sources'] = meta['dataset_sources'] + ['wuliaokaola/casmi26-eng2-fast']
json.dump(meta, open(f'{out_dir}/kernel-metadata.json', 'w'), indent=1)
print('built', out_dir, '| frozen sha', old_sha[:12], '->', new_sha[:12])
