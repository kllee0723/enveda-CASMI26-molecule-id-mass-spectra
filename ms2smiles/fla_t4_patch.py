"""(11-23 user: skip the FLA autotuning on T4) Qwen3.5's linear-attention (Gated DeltaNet) Triton kernels in vLLM (vllm/model_executor/layers/fla/ops)
carry @triton.autotune over 27 configs each; on a T4 every process compiles and benchmarks all of them during the vLLM warm-up (~380 s per engine,
T4 profiling 11-23). apply(table) writes the configs a T4 picked (fla_autotune_t4.json, read from a warm T4 cache: kernel name, tuning key, best
config) into each autotuner's in-memory cache, so run() finds the key and never benchmarks. Kernels / keys missing from the table autotune as before.
Covers vLLM's vendored copy and the fla package (HF). Call after importing vllm / fla and before the first forward (in-process engine, VLLM_ENABLE_V1_MULTIPROCESSING=0)."""
import importlib, json, os, pkgutil


def apply(table_path, verbose=True):
    from triton import Config
    from triton.runtime.autotuner import Autotuner
    rows = json.load(open(table_path)); want = {}
    for r in rows: want.setdefault(r['fn'], {})[tuple(r['key'])] = r['best']   # one config per (kernel, key); later rows win
    hit, seen = 0, set()
    mods = []
    for pkg in ('vllm.model_executor.layers.fla.ops', 'fla.ops', 'fla.modules'):   # (11-23) also the fla package used by HF transformers
        try: P = importlib.import_module(pkg)
        except Exception: continue
        for m in pkgutil.walk_packages(P.__path__, P.__name__ + '.'):
            try: mods.append(importlib.import_module(m.name))
            except Exception: pass
    for mod in mods:
        for v in list(vars(mod).values()):
            at = v
            for _ in range(4):   # @triton.heuristics wraps the autotuner
                if isinstance(at, Autotuner) or at is None: break
                at = getattr(at, 'fn', None)
            if not isinstance(at, Autotuner) or id(at) in seen: continue
            seen.add(id(at)); name = getattr(at, 'base_fn', at.fn).__name__
            for key, cfg in want.get(name, {}).items():
                at.cache[key] = Config(**cfg); hit += 1
    if verbose: print(f'fla_t4_patch: {hit} tuned (kernel, key) entries set on {len(seen)} FLA autotuners', flush=True)
    return hit


def dump(path):
    """(11-23) write every FLA autotuner's in-memory results (kernel, key, best config) -> a table for apply()"""
    from triton.runtime.autotuner import Autotuner
    import gc
    rows = []
    for at in [o for o in gc.get_objects() if isinstance(o, Autotuner)]:
        name = getattr(at, 'base_fn', at.fn).__name__
        for k, cfg in at.cache.items():
            d = {kk: vv for kk, vv in cfg.__dict__.items() if kk != 'pre_hook'}; d['pre_hook'] = None
            rows.append(dict(fn=name, key=list(k), best=d))
    json.dump(rows, open(path, 'w')); return len(rows)
