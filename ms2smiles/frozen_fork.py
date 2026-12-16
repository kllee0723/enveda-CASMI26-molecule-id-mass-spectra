"""(v2 11-12 11:50: own work dirs, parallel variants, per-cell trace of submission.csv) Fast local iteration on the frozen 0.465 pipeline (user 11-12 11:30 "做"): execute the notebook cells in ONE plain Python process up to a
checkpoint cell (default 41 = ICE + GLACIER + N1), copy /kaggle/working to a snapshot, then for every variant fork(): the child restores the
working directory, runs the variant's cells from the checkpoint on (its own cell 41.. sources), and copies the outputs to <out>/<variant>/.
Stages before the checkpoint (library, engine 2, PubChem, engine 1) run once. CUDA is not used in the parent (GLACIER / ICE / N1 run in their own
subprocesses); torch.cuda.empty_cache is replaced by a no-op in the children.
  .venv479/bin/python ms2smiles/frozen_fork.py --base frozen_stock.ipynb --variant stock=frozen_stock.ipynb --variant e6=frozen_e6.ipynb --out DIR"""
import argparse, json, os, shutil, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--variant', action='append', default=[]); ap.add_argument('--ckpt', type=int, default=41)
ap.add_argument('--out', required=True); ap.add_argument('--snapshot', default='/kaggle/fork_snapshot'); ap.add_argument('--resume', action='store_true', help='unsupported'); ap.add_argument('--base_dir', default='/kaggle/work_base'); ap.add_argument('--par', type=int, default=4); ap.add_argument('--serve', default=None, help='request dir: stay alive and fork <name>.req variants')
a = ap.parse_args()
W = a.base_dir; os.makedirs(a.out, exist_ok=True); os.makedirs(W, exist_ok=True)
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_v, '16')
os.environ['PATH'] = f'{os.path.dirname(sys.executable)}:{os.environ["PATH"]}'
def cells(nb, wd): return [(i, ''.join(c['source']).replace('/kaggle/working', wd)) for i, c in enumerate(json.load(open(nb))['cells']) if c['cell_type'] == 'code']
def log(*x): print(time.strftime('%H:%M:%S'), *x, flush=True)
os.chdir(W); sys.path.insert(0, W)
from IPython.display import display
ns = {'__name__': '__main__', 'display': display}
if a.resume:
    raise SystemExit('--resume needs the kernel state; not supported (state lives in memory): rerun without --resume')
assert not os.listdir(W), f'{W} must be empty (move it away)'
t0 = time.time()
for i, src in cells(a.base, W):
    if i >= a.ckpt: break
    _t = time.time()
    if str(i) in os.environ.get('FORK_PROFILE_CELLS', '').split(','):   # user 11-12 16:50: profile chosen base cells (cProfile -> <out>/cell<i>.prof)
        import cProfile; _pr = cProfile.Profile(); _pr.enable()
        try: exec(compile(src, f'<cell {i}>', 'exec'), ns)
        finally: _pr.disable(); _pr.dump_stats(os.path.join(a.out, f'cell{i}.prof'))
    else:
        exec(compile(src, f'<cell {i}>', 'exec'), ns)
    log(f'CELL {i} {time.time() - _t:.1f}s')   # per-cell timing (user 11-12: speed up stage by stage)
log(f'base cells < {a.ckpt} done in {time.time() - t0:.0f}s')
if os.path.exists(a.snapshot): shutil.move(a.snapshot, a.snapshot + time.strftime('_old_%H%M%S'))
W_ = W
subprocess.run(['cp', '-a', W, a.snapshot], check=True); log('snapshot', a.snapshot)
GPU_NAME = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().split('\n')[0]
running = {}
def reap(block):
    while running and (block or len(running) >= a.par):
        pid, st = os.waitpid(-1, 0); name, t1 = running.pop(pid); log(f'variant {name} exit {os.waitstatus_to_exitcode(st)} in {time.time() - t1:.0f}s')
        block = block and bool(running)
def launch(name, nb):
    wd = f'/kaggle/work_{name}'
    if os.path.exists(wd): shutil.move(wd, wd + time.strftime('_old_%H%M%S'))
    subprocess.run(['cp', '-a', a.snapshot, wd], check=True)
    reap(False); t1 = time.time(); pid = os.fork()
    if pid == 0:
        os.chdir(wd); sys.path.insert(0, wd)
        try:
            import torch; torch.cuda.empty_cache = lambda *x, **k: None
            torch.cuda.get_device_name = lambda *x, **k: GPU_NAME   # the parent has initialised CUDA: no CUDA calls in forked children (r1 crash, cell 43 manifest)
        except Exception: pass
        code = 0; d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True); last = None
        sys.stdout = open(os.path.join(d, 'run.log'), 'w', buffering=1); sys.stderr = sys.stdout
        try:
            for i, src in cells(nb, wd):
                if i < a.ckpt: continue
                _t = time.time(); exec(compile(src.replace(W, wd), f'<{name} cell {i}>', 'exec'), ns); print(f'CELL {i} {time.time() - _t:.1f}s', flush=True)
                f = os.path.join(wd, 'submission.csv')
                if os.path.exists(f) and os.path.getmtime(f) != last: last = os.path.getmtime(f); shutil.copy(f, os.path.join(d, f'after_cell{i:02d}.csv'))
        except BaseException as e:
            import traceback; traceback.print_exc(); code = 1
        for f in ('submission.csv', 'baseline_submission.csv', 'eng_lists.json', 'pc_lists.json', 'submission_e006_control.csv', 'submission_e004_control.csv'):
            if os.path.exists(os.path.join(wd, f)): shutil.copy(os.path.join(wd, f), d)
        sys.stdout.flush(); os._exit(code)
    running[pid] = (name, t1); log(f'variant {name} started (pid {pid})')
for spec in a.variant: launch(*spec.split('=', 1))
if a.serve:   # user 11-12 15:25: keep the checkpoint alive; every <name>.req file (content: notebook path) in --serve forks a variant
    os.makedirs(a.serve, exist_ok=True); log(f'serving requests from {a.serve} (touch STOP to end)')
    while not os.path.exists(os.path.join(a.serve, 'STOP')):
        for f in sorted(os.listdir(a.serve)):
            if f.endswith('.req'):
                nb = open(os.path.join(a.serve, f)).read().strip(); os.rename(os.path.join(a.serve, f), os.path.join(a.serve, f + '.taken'))
                launch(f[:-4], nb)
        while running:   # non-blocking reap
            pid, st = os.waitpid(-1, os.WNOHANG)
            if pid == 0: break
            name, t1 = running.pop(pid); log(f'variant {name} exit {os.waitstatus_to_exitcode(st)} in {time.time() - t1:.0f}s')
            open(os.path.join(a.serve, name + '.done'), 'w').write(str(os.waitstatus_to_exitcode(st)))
        time.sleep(3)
reap(True); log('all variants done')
