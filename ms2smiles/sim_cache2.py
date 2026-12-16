"""Low-priority GLACIER simulation cache for the eval v4 midx neighbours (eval_v4_midx_nn/neighbours.parquet), one directory per
adduct so that an adduct can be re-simulated alone when its model improves. Runs only while no other process computes on the GPU:
the workers are killed when one appears and resumed (tt_sim.py keeps a position per shard) after the GPU has been free for --idle s.
  prepare: structures ordered by their best T to a truth, the (adduct, CE) plan (tt_pipe.py plan)
  run:     loop over the adducts of config.json {adduct: weights}, --workers per adduct, until every adduct is done
  redo:    move one adduct's directory aside (adduct_<name>.old) and set new weights in config.json; run picks it up again
  .venv python:  python ms2smiles/sim_cache.py prepare <cache dir>
  arc26 python:  python ms2smiles/sim_cache.py run <cache dir> [--workers 3] [--idle 120] [--pipe 4 --pipe_cpu 3]
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'
NN = f'{B}/eval_v4_midx_nn/neighbours.parquet'
REST = f'{B}/magma_smoke/base2/ft_base2.pt'


def log(*x):
    print(time.strftime('%m-%d %H:%M:%S'), *x, flush=True)


NPEX_T = 0.4
PRIOR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
TIER = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
COCO = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/coconut-casmi26-candidates/coco_meta.pkl'


def prepare(d, source='nn'):
    """source nn: the eval v4 midx neighbours by T; coconut: COCONUT structures not already in the neighbour cache (same InChIKey
    block), so the two caches never simulate a structure twice and can be read together by ik14"""
    import pandas as pd
    d.mkdir(parents=True, exist_ok=True)
    N = pd.read_parquet(NN, columns=['t', 'smiles', 'ik14']); S = N.sort_values('t', ascending=False).drop_duplicates('ik14')
    if source == 'npex':  # PubChem rows with midx T >= NPEX_T to any npex (npex_range.py), nearest first, COCONUT cache structures out
        import numpy as np
        R = f'{B}/npex_range'; G = {g: np.load(f'{R}/maxT_{g}.npy', mmap_mode='r') for g in ('A', 'B', 'C', 'other')}
        m = np.maximum.reduce([np.asarray(G[g], np.float32) for g in G]); rows = np.flatnonzero(m >= NPEX_T); rows = rows[np.argsort(-m[rows], kind='stable')]
        ik = np.load(f'{PRIOR}/pc_ik14.npy', mmap_mode='r'); off = np.load(f'{TIER}/pubchem_tier__pc_off.npy', mmap_mode='r'); sm = np.load(f'{TIER}/pubchem_tier__pc_smiles.npy', mmap_mode='r')
        c = pd.read_pickle(COCO); coco = {k.decode() if isinstance(k, bytes) else str(k) for k in c['keys']}
        keys = [bytes(ik[r]).decode() for r in rows]; keep = [i for i, k in enumerate(keys) if k not in coco]; rows = rows[keep]; keys = [keys[i] for i in keep]
        log('npex range rows', int((m >= NPEX_T).sum()), 'after COCONUT', len(rows))
        S = pd.DataFrame({'ik14': keys, 'smiles': [bytes(sm[int(off[r]):int(off[r + 1])]).decode() for r in rows], 't': m[rows],
                          **{f't_{g}': np.asarray(G[g][rows], np.float32) for g in G}}).drop_duplicates('ik14')
    if source == 'coconut':
        c = pd.read_pickle(COCO); C = pd.DataFrame({'ik14': [k.decode() if isinstance(k, bytes) else str(k) for k in c['keys']], 'smiles': c['smiles'], 't': 0.0})
        n0 = len(C); C = C[~C.ik14.isin(set(S.ik14))].drop_duplicates('ik14').sample(frac=1, random_state=0); log('COCONUT', n0, 'not in the neighbour cache', len(C)); S = C
    with open(d / 'structures.jsonl', 'w') as f:
        extra = [c for c in S.columns if c.startswith('t_')]
        for row in S.itertuples(index=False):
            rec = {'smiles': row.smiles, 't': round(float(row.t), 4), 'ik14': row.ik14}; rec.update({c: round(float(getattr(row, c)), 4) for c in extra}); f.write(json.dumps(rec) + '\n')
    log('structures', len(S))
    subprocess.run([sys.executable, '-W', 'ignore', str(HERE / 'tt_pipe.py'), 'plan', '--structures', str(d / 'structures.jsonl'),
                    '--ref', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt/assets/tt_ref.pkl', '--out', str(d / 'plan.jsonl'), '--workers', '8'], check=True)
    # plan.jsonl is written nitrogen block first: restore the T order so that the nearest neighbours are simulated first
    P = {json.loads(l)['smiles']: l for l in open(d / 'plan.jsonl')}
    with open(d / 'plan_sorted.jsonl', 'w') as f:
        for s in S.smiles:
            if s in P:
                f.write(P[s])
    if not (d / 'config.json').exists():
        w = json.load(open(f'{B}/sim_v13g_seeds/weights.json'))
        cfg = {a: w.get(a, REST) for a in ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+Cl]-', '[M+K]+', '[M+H-2H2O]+', '[M-2H2O+H]+', '[M-H2O+H]+', '[M-H2O-H]-']}
        json.dump(cfg, open(d / 'config.json', 'w'), indent=1)
    log('plan ready; config', json.load(open(d / 'config.json')))


def others(mine):
    """pids of compute processes on the GPU that are not our workers"""
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    def ours(pid):   # our worker or a child in its process group (tt_sim_pipe2.py runs in its own session)
        if pid in mine:
            return True
        try:
            return os.getpgid(pid) in mine
        except OSError:
            return False
    return [int(x) for x in r.stdout.split() if x.strip().isdigit() and not ours(int(x))]


def run(d, nw, idle, limit=0, pipe=0, pipe_cpu=3):
    """limit N: only the first N structures of plan_sorted (highest T) for every adduct; a later run without it resumes the rest.
    pipe P: P tt_sim_pipe2.py processes (CPU featurisation workers -> GPU -> CPU post-processing) share the nw shards (same
    positions as nw tt_sim.py workers, so a cache can switch); each runs in its own process group, killed as a whole on pause."""
    cfg = json.load(open(d / 'config.json')); n = sum(1 for _ in open(d / 'plan_sorted.jsonl')); wl = -(-limit // nw) if limit else 0  # per-worker cap (strided shards)
    env = {**os.environ, 'PYTHONPATH': str(HERE), 'OMP_NUM_THREADS': '2'}
    for a, w in cfg.items():
        out = d / f'adduct_{a}'; out.mkdir(exist_ok=True); json.dump({'adduct': a, 'weights': w}, open(out / 'weights.json', 'w'))
        def done():
            per = [min(n // nw + (k < n % nw), wl or n) for k in range(nw)]
            return all((out / f'shard_{k}.pos').exists() and int((out / f'shard_{k}.pos').read_text() or 0) >= per[k] for k in range(nw))
        if done():
            log(a, 'already complete'); continue
        log(a, 'start with', w); procs = []; free_since = None
        while True:
            busy = others({p.pid for p in procs})
            if busy and procs:
                log(a, 'GPU used by', busy, '-> pause')
                for p in procs:
                    try:
                        os.killpg(p.pid, signal.SIGTERM) if pipe else p.send_signal(signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                [p.wait() for p in procs]; procs = []; free_since = None
            elif not busy and not procs:
                free_since = free_since or time.time()
                if time.time() - free_since >= idle:
                    log(a, 'GPU free -> run')
                    if pipe:
                        procs = [subprocess.Popen([sys.executable, '-W', 'ignore', str(HERE / 'tt_sim_pipe2.py'), '--n_workers', str(nw), '--shards', ','.join(str(k) for k in range(g, nw, pipe)),
                                                   '--src', str(d / 'plan_sorted.jsonl'), '--weights', w, '--adducts', a, '--out_dir', str(out), '--limit', str(wl), '--cpu', str(pipe_cpu),
                                                   '--post', '1', '--prefetch', '1', '--chunk', '64', '--bs', '64', '--topk', '1000'], env=env, cwd=str(HERE), stdout=open(out / f'pipe{g}.log', 'a'),
                                                  stderr=subprocess.STDOUT, start_new_session=True) for g in range(min(pipe, nw))]
                    else:
                        procs = [subprocess.Popen([sys.executable, '-W', 'ignore', str(HERE / 'tt_sim.py'), '--worker', str(k), '--n_workers', str(nw), '--src', str(d / 'plan_sorted.jsonl'),
                                                   '--weights', w, '--adducts', a, '--out_dir', str(out), '--limit', str(wl)], env=env, cwd=str(HERE), stdout=open(out / f'w{k}.log', 'a'), stderr=subprocess.STDOUT) for k in range(nw)]
            elif busy:
                free_since = None
            if procs and all(p.poll() is not None for p in procs):
                codes = [p.returncode for p in procs]; procs = []
                if done():
                    log(a, 'complete'); break
                log(a, 'workers exited', codes, '-> retry after idle check')
            time.sleep(30)
    log('all adducts complete', f'(first {limit} structures)' if limit else '')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('dir'); ap.add_argument('--workers', type=int, default=3); ap.add_argument('--idle', type=int, default=120); ap.add_argument('--source', default='nn', choices=['nn', 'coconut', 'npex']); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--pipe', type=int, default=0, help='tt_sim_pipe2.py GPU processes instead of tt_sim.py workers'); ap.add_argument('--pipe_cpu', type=int, default=3)
    a = ap.parse_args(); d = Path(a.dir)
    prepare(d, a.source) if a.cmd == 'prepare' else run(d, a.workers, a.idle, a.limit, a.pipe, a.pipe_cpu)
