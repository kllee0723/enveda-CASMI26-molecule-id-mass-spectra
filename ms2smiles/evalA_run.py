"""(11-23 user "a组作为新的测试集构建新的调参环境。基于0.472，但只使用1个0.8b的模型。新fpnet，新glacier。") Local group-A run of the 0.472 e2e flow
(v6b-nott: kaggle_tt/nb_e2e_v6b_nott_gl2_fla cells 3-6) with ONE 0.8B model (no 12-layer votes / log P), the clean FPNet rerank and the clean GLACIER
prodC, on the leak-free inputs of evalA_prep.py. Same scripts and arguments as the notebook; one GPU (shared with training: vLLM --gpu_mem 0.3).
Expensive stages are cached in RUN dir (rerun skips them); cheap stages (db rerank, final, library bonus, scoring) always rerun = the tuning loop.
  stages: 1 sample (vote 32 + 160/64/32, dump_all / debug / prompts) | 2 db rerank (bonus 2, pop 0.25) | 3 PubChem candidates (10k top 100 U FPNet z top 300)
          4 HF prefix log P | 5 GLACIER prodC cosine | 6 FPNet offline scores (epochs 0) | 7 pcf_post.final (beta 0.5, w_fp 1.0 gate 0.3, flat_db 0.5,
          adduct rules) | 8 library bonus (lib_overlay --mode bonus T 0.85 d 0.05; library = train_A) | 9 MRR@25 by vset / class
Class 3 (user 11-23 "屏蔽部分分子，模拟class3"): evalA/class3_A.json = the 17 A molecules in no database + 127 random class-2 molecules (seed 20261123)
-> 144 = 36 % of 400; class mix 1 / 2 / 3 = 64 / 192 / 144 = 16 / 48 / 36 % (class 3 = 11-16 LB fit; class 1 = eval v4 design, = the cosine-search
probe's ~16 %). For a class-3 molecule its mask keys are removed from every database membership / popularity (db_rerank.lookup: PubChem, pool,
COCONUT), from the PubChem candidates (10k / FPNet selection; the freed slot is not refilled), and a library-bonus list that newly brings the truth
in (external libraries) falls back to the pre-library list. e2e samples of the truth count. --no_c3: every molecule as is.
  arc26 venv: python ms2smiles/evalA_run.py --model MODEL_DIR --run RUN_DIR [--limit N] [--only_score] [--no_c3]"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
G = os.environ.get('EVAL_GROUP', 'A')   # (11-23 user "b组的100个也跑一下") eval group A / B
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; E = f'{C}/local_eval/eval{G}'; PB = f'{C}/public_backup/datasets'
V4G = f'{PB}/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'; POP = f'{PB}/dmitriigluzdov__casmi26-pubchem-popularity-prior'
FP_CK = os.environ.get('EVALA_FPCK') or f'{C}/fpnet_oldsim_b/rerank/fpnet_rank_final.pt'          # clean FPNet rerank (A+B held out, A/B neighbours excluded)
GL_W = os.environ.get('EVALA_GLW') or f'{C}/ms2smiles/magma_smoke/clean_v1/prodC/ft_C_prodC.pt'   # clean GLACIER C (clean_v1)
LOCAL = {'pc_ik14.npy': f'{POP}/pc_ik14.npy', 'delta_pc_ik14.npy': f'{POP}/delta_pc_ik14.npy', 'growth_pc_ik14.npy': f'{POP}/growth_pc_ik14.npy',
         'pool_meta.parquet': f'{E}/pool_meta_{G}.parquet', 'coco_meta.pkl': f'{V4G}/coconut-casmi26-candidates/coco_meta.pkl',
         'pubchem_tier__pc_mass.npy': f'{V4G}/pubchem_tier__pc_mass.npy', 'pubchem_tier__pc_off.npy': f'{V4G}/pubchem_tier__pc_off.npy',
         'pubchem_tier__pc_smiles.npy': f'{V4G}/pubchem_tier__pc_smiles.npy'}
AP = sys.executable; CPUS = os.environ.get('EVALA_CPUS', '14-23')
log = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)


def run(cmd, logf, env=None):
    t = time.time(); r = subprocess.run(['taskset', '-c', CPUS] + cmd, env={**os.environ, 'E2E_INSTRUMENT': os.environ.get('EVALA_INSTR', 'timsTOF'),   # (11-25 user instrument-line test) EVALA_INSTR overrides; '' = no line
                                                                        'PYTHONPATH': HERE, **(env or {})},
                                        stdout=open(logf, 'w'), stderr=subprocess.STDOUT)
    log(f'  {os.path.basename(logf)} exit {r.returncode} ({time.time() - t:.0f}s)'); return r.returncode


def score(sub, ans):
    """MRR@25 on scorer keys (InChIKey first block) per vset / class; a list hit = any of the molecule's mask keys."""
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    ck = {}
    def key(s):
        if s not in ck:
            m = Chem.MolFromSmiles(s); ck[s] = Chem.MolToInchiKey(m)[:14] if m else None
        return ck[s]
    # (12-09 user "1") a hit also when the candidate's METRIC key (casmi.chem.score_key = tautomer-canonical ik14, as the Kaggle scorer) is a truth key;
    # plain ik14 alone missed tautomer spellings (A r5l +0.0077 / B +0.0019). EVALA_PLAIN_KEY=1 = the old plain-ik14 scoring (numbers before 12-09).
    _sk = None
    if os.environ.get('EVALA_PLAIN_KEY') != '1':
        if f'{V4G}/casmi26-v3-models/code' not in sys.path: sys.path.insert(0, f'{V4G}/casmi26-v3-models/code')
        from casmi import chem as _chem; _sk = _chem.score_key
    cs = {}
    def mkey(s):
        if s not in cs: cs[s] = _sk(s)
        return cs[s]
    S = dict(zip(sub.molecule_id, sub.smiles)); rr = []
    for a in ans.itertuples():
        keys = set(a.mask_keys.split(';')) | {a.scorer_key}; r = 0.0
        for i, s in enumerate([x for x in str(S.get(a.molecule_id, '')).split(';') if x][:25]):
            if key(s) in keys or (_sk is not None and mkey(s) in keys): r = 1.0 / (i + 1); break
        rr.append(r)
    ans = ans.assign(rr=rr)
    out = {'all': ans.rr.mean(), 'top1': (ans.rr == 1).mean()}
    for v, g in ans.groupby('vset'): out[v] = g.rr.mean()
    for c, g in ans.groupby('sim_cls'): out[f'c{c}'] = g.rr.mean()
    return out, ans


def class3_ids(ans):
    p = f'{E}/class3_{G}.json'
    if not os.path.exists(p):
        c2 = ans[ans.cls != 1]; none = c2[~c2.in_pubchem.astype(bool) & ~c2.in_coconut.astype(bool)].molecule_id.tolist()
        rest = c2[~c2.molecule_id.isin(none)].molecule_id.sample(n=144 - len(none), random_state=20261123).tolist()
        json.dump(sorted(none + rest), open(p, 'w'))
    return set(json.load(open(p)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--run', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--only_score', action='store_true'); ap.add_argument('--gpu_mem', default='0.3')
    ap.add_argument('--no_c3', action='store_true')
    ap.add_argument('--stop_after', type=int, default=0, help='(11-25 e2e-negative pilot) stop after this stage (3 = PubChem candidates)')
    ap.add_argument('--infer_args', default='', help='(11-24 12-layer) extra infer_e2e.py arguments for the sampling run, e.g. "--max_peaks 64 --floor 0.001 --sqrt_int"')
    ap.add_argument('--ids', default='', help='(11-24) json list of molecule ids to run (e.g. the 37 unseen by mix4 and the clean 0.8B)')
    ap.add_argument('--only_sample', action='store_true', help='(11-24 user "只用模型") stop after the sampling stage and score it')
    ap.add_argument('--n', type=int, default=0, help='(11-23 user "改成100分子") stratified subset: n molecules proportional over vset x simulated class, seed 20261123')
    a = ap.parse_args(); R = a.run; os.makedirs(R, exist_ok=True); TEST = os.environ.get('EVALA_TEST_SRC') or f'{E}/test.parquet'   # (12-09 [M-H]- goal) EVALA_TEST_SRC: modified test spectra (e.g. positive spectra dropped)
    _SRC = TEST
    ans = pd.read_csv(f'{E}/answers.csv', dtype={'mask_keys': str}, keep_default_na=False)
    C3 = set() if a.no_c3 else class3_ids(ans)
    ans['sim_cls'] = [1 if c == 1 else 3 if m in C3 else 2 for m, c in zip(ans.molecule_id, ans.cls)]
    MASK = {m: set(k.split(';')) | {s} for m, k, s in zip(ans.molecule_id, ans.mask_keys, ans.scorer_key) if m in C3}
    ALLMASK = set().union(*MASK.values()) if MASK else set()
    if a.ids:   # explicit molecule subset
        keep = set(json.load(open(a.ids))) & set(ans.molecule_id); TEST = f'{R}/test_ids.parquet'
        pd.read_parquet(_SRC).query('molecule_id in @keep').to_parquet(TEST); ans = ans[ans.molecule_id.isin(keep)].reset_index(drop=True)
    if a.n:   # stratified subset (largest remainder per vset x class), saved for reuse
        p = f'{E}/subset{a.n}.json'
        if not os.path.exists(p):
            g = ans.groupby(['vset', 'sim_cls']); q = g.size() * a.n / len(ans); k = np.floor(q).astype(int)
            k[(q - k).sort_values(ascending=False).index[:a.n - k.sum()]] += 1
            pick = [x for key, d in g for x in d.molecule_id.sample(n=int(k[key]), random_state=20261123)]
            json.dump(sorted(pick), open(p, 'w'))
        keep = set(json.load(open(p))); TEST = f'{R}/test_n{a.n}.parquet'
        pd.read_parquet(_SRC).query('molecule_id in @keep').to_parquet(TEST); ans = ans[ans.molecule_id.isin(keep)].reset_index(drop=True)
    log(f'class mix {ans.sim_cls.value_counts().sort_index().to_dict()} | vset {ans.vset.value_counts().to_dict()} | masked keys {len(ALLMASK)}')
    if a.limit:
        ids = ans.molecule_id[:a.limit].tolist(); TEST = f'{R}/test_limit.parquet'
        pd.read_parquet(_SRC).query('molecule_id in @ids').to_parquet(TEST); ans = ans[ans.molecule_id.isin(ids)]
    M = a.model; ids = ans.molecule_id.tolist()
    # 1 sampling (cell 3, without the 12-layer extra votes)
    if not os.path.exists(f'{R}/s.csv') and not a.only_score:
        log('1 sampling')
        run([AP, '-W', 'ignore', f'{HERE}/infer_e2e.py', '--model_dir', M, '--test', TEST, '--prior', f'{M}/formula_prior.json', '--dtype', 'float16', '--workers', '2',
             '--out', f'{R}/s.csv', '--engine', 'vllm', '--split', '160,64,32', '--dump_all', f'{R}/s.all.jsonl', '--vote', '32', '--dual', '--ce_list', '--seed', '0',
             '--prefix_cache', '--debug_out', f'{R}/s.debug.parquet', '--dump_prompts', f'{R}/prompts.json', '--gpu_mem', a.gpu_mem] + a.infer_args.split(), f'{R}/s.log',
            {'E2E_VOTE_DUMP': f'{R}/votes.jsonl'})
    if a.only_sample:   # model only: the sampling list (sample share order), no database / PubChem / GLACIER / FPNet / library
        s0 = pd.read_csv(f'{R}/s.csv', dtype=str, keep_default_na=False).set_index('molecule_id').reindex(ids).fillna('C').reset_index()
        res, per = score(s0, ans); per[['molecule_id', 'vset', 'sim_cls', 'rr']].to_csv(f'{R}/rr_sample.csv', index=False)
        print(pd.Series(res).round(4).to_string(), flush=True); json.dump(res, open(f'{R}/summary_sample.json', 'w')); return
    import db_rerank, pcf_post
    pcf_post.FP_TOP = int(os.environ.get('EVALA_FPTOP', '300'))   # (11-26) FPNet arm of the PubChem candidate union as the notebook (300; runs before 11-26 used the module default 100)
    log(f'PubChem candidates: 10k top {pcf_post.TOP} U FPNet top {pcf_post.FP_TOP}')
    db_rerank.first = lambda name: LOCAL.get(name)
    _lookup = db_rerank.lookup
    def lookup_c3(keys, members=None):   # class 3: the masked truths are in no database (membership, per-source members and popularity)
        found, src = _lookup(keys, members)
        if members is not None:
            for s in members.values(): s.difference_update(ALLMASK)
        return {k: v for k, v in found.items() if k not in ALLMASK}, src
    db_rerank.lookup = lookup_c3
    # 2 db rerank (cell 4)
    sub = pd.read_csv(f'{R}/s.csv', dtype=str, keep_default_na=False).set_index('molecule_id').reindex(ids).fillna('C').reset_index()
    nodb = sub.copy(); rows = db_rerank.load_dumps([f'{R}/s.all.jsonl'])
    lists, st = db_rerank.rerank(rows, 2.0, 0.25); log('2 db rerank', st)
    sub['smiles'] = [lists.get(m) or s for m, s in zip(sub.molecule_id, sub.smiles)]; stages = {'sample': nodb.copy(), 'db': sub.copy()}
    sub.to_csv(f'{R}/sub_db.csv', index=False)
    # 3 PubChem candidates (10k top 100 U clean FPNet z top 300)
    dbg = dict(pd.read_parquet(f'{R}/s.debug.parquet')[['molecule_id', 'formulas']].values)
    paths = {k: LOCAL[f'pubchem_tier__pc_{k2}.npy'] for k, k2 in (('mass', 'mass'), ('off', 'off'), ('smi', 'smiles'))}
    paths.update(ik=LOCAL['pc_ik14.npy'], fpi=POP, code=f'{V4G}/casmi26-v3-models/code', bits=f'{V4G}/casmi26-v2-pool/fp_bits.npy')
    pcf_post._A.setdefault('code', paths['code'])   # (12-09) score-key dedupe in final() also when stage 3b is cached (before: only after an in-process build -> cached reruns differed, B r5l 0.6579 vs 0.6575)
    if not os.path.exists(f'{R}/fp_z.npz') and not a.only_score:
        log('3a FPNet query z'); run([AP, '-W', 'ignore', f'{HERE}/fp_query_z.py', '--test', TEST, '--code', paths['code'], '--ckpt', FP_CK, '--out', f'{R}/fp_z.npz'], f'{R}/fpz.log',
                                     {'OMP_NUM_THREADS': '4'})
    fpz = {k: v for k, v in np.load(f'{R}/fp_z.npz').items()}
    if not os.path.exists(f'{R}/pcf_union.csv'):
        log('3b candidates'); Cn = pcf_post.build(rows, dbg, dict(nodb[['molecule_id', 'smiles']].values), paths, f'{R}/pcf_union.csv', workers=4, fpz=fpz)
        json.dump({m: v for m, v in Cn.items()}, open(f'{R}/pcf_C.json', 'w'))
    Cn = {m: [tuple(x) for x in v] for m, v in json.load(open(f'{R}/pcf_C.json')).items()}
    _n = sum(map(len, Cn.values())); Cn = {m: [x for x in v if not (m in MASK and x[0] in MASK[m])] for m, v in Cn.items()}   # class 3: no PubChem truth
    log(f'3 candidates {sum(map(len, Cn.values())):,} for {len(Cn)} molecules (class-3 truths removed: {_n - sum(map(len, Cn.values()))})')
    if a.stop_after == 3: return
    # 4 HF prefix log P (prompts of the sampling run); (11-28) EVALA_LP_DTYPE=float32 for DreaMS models (HF fp16 fails in the Fourier layer)
    if not os.path.exists(f'{R}/lp.json') and not a.only_score:
        log('4 HF log P')
        _HFA = ['--mode', 'prefix', '--dtype', os.environ.get('EVALA_LP_DTYPE', 'float16'), '--bs', '64', '--device', os.environ.get('EVALA_DEVICE', 'cuda')]   # (12-05) EVALA_DEVICE=cpu: CPU-only runs next to a training
        # (12-04 user "能复用就复用") reuse (molecule, SMILES) log P of earlier runs (EVALA_GL_REUSE dirs) with the SAME model (lp.model marker) and the
        # molecule's prompt byte-identical; compute only the missing pairs + a 300-pair re-check; no reusable dir -> full computation as before
        _pr = json.load(open(f'{R}/prompts.json')); _old = {}; _src = []
        for d in [d for d in os.environ.get('EVALA_GL_REUSE', '').split(',') if d]:
            if not (os.path.exists(f'{d}/lp.json') and os.path.exists(f'{d}/lp.model') and os.path.exists(f'{d}/prompts.json')): continue
            if open(f'{d}/lp.model').read().strip() != os.path.realpath(M): continue
            _dp = json.load(open(f'{d}/prompts.json')); _src.append(d)
            for _m, _dd in json.load(open(f'{d}/lp.json')).items():
                if _pr.get(_m) is not None and _dp.get(_m) == _pr.get(_m):
                    for _s, _v in _dd.items(): _old.setdefault(_m, {}).setdefault(_s, _v)
        if not _old:
            run([AP, '-W', 'ignore', f'{HERE}/hf_prefix_score.py', '--model_dir', M, '--prompts', f'{R}/prompts.json', '--cands', f'{R}/pcf_union.csv'] + _HFA + ['--out', f'{R}/lp.json'], f'{R}/hf.log')
        else:
            import random
            _U = {str(_m): [x for x in dict.fromkeys(str(_s).split(';')) if x] for _m, _s in pd.read_csv(f'{R}/pcf_union.csv', dtype=str, keep_default_na=False).values}
            _hit = [(_m, _s) for _m, v in _U.items() for _s in v if _s in _old.get(_m, {})]
            _chk = random.Random(0).sample([q for q in _hit if _old[q[0]][q[1]] is not None], min(300, len(_hit))); _need = {}
            for _m, v in _U.items():
                for _s in v:
                    if _s not in _old.get(_m, {}): _need.setdefault(_m, []).append(_s)
            for _m, _s in _chk: _need.setdefault(_m, []).append(_s)
            log(f'  log P reuse {len(_hit):,} / {sum(map(len, _U.values())):,} pairs from {_src}; computing {sum(map(len, _need.values())):,} (incl. {len(_chk)} re-check)')
            pd.DataFrame([(_m, ';'.join(v)) for _m, v in _need.items()], columns=['molecule_id', 'smiles']).to_csv(f'{R}/lp_need.csv', index=False)
            if run([AP, '-W', 'ignore', f'{HERE}/hf_prefix_score.py', '--model_dir', M, '--prompts', f'{R}/prompts.json', '--cands', f'{R}/lp_need.csv'] + _HFA + ['--out', f'{R}/lp_new.json'], f'{R}/hf.log') == 0:
                _new = json.load(open(f'{R}/lp_new.json'))
                _dif = [abs(_new[_m][_s] - _old[_m][_s]) for _m, _s in _chk if (_new.get(_m) or {}).get(_s) is not None]
                log(f'  log P reuse re-check: {len(_dif)} pairs, max |diff| {max(_dif) if _dif else float("nan"):.2e}, mean {np.mean(_dif) if _dif else float("nan"):.2e}')
                json.dump({_m: {_s: ((_new.get(_m) or {})[_s] if _s in (_new.get(_m) or {}) else _old[_m][_s]) for _s in v if _s in (_new.get(_m) or {}) or _s in _old.get(_m, {})} for _m, v in _U.items()},
                          open(f'{R}/lp.json', 'w'))
        if os.path.exists(f'{R}/lp.json'): open(f'{R}/lp.model', 'w').write(os.path.realpath(M))
    lp = json.load(open(f'{R}/lp.json'))
    # 5 GLACIER prodC cosine
    if not os.path.exists(f'{R}/gl.json') and not a.only_score:
        log('5 GLACIER prodC')
        _GENV = {'GL_DEV': os.environ.get('EVALA_DEVICE', 'cuda'), 'OMP_NUM_THREADS': '4', 'GL_PKG': f'{V4G}/casmi26-glacier', 'GL_SITE': f'{C}/iceberg/ice_site', 'PYTHONPATH': f'{HERE}:{C}/kaggle_ds/casmi26-tt-glc'}
        _reuse = [d for d in os.environ.get('EVALA_GL_REUSE', '').split(',') if d and os.path.exists(f'{d}/gl.json')]   # (12-05) dirs without gl.json skipped
        if not _reuse:
            run([AP, '-W', 'ignore', f'{HERE}/gl_cos_kaggle.py', '--test', TEST, '--weights', GL_W, '--cands', f'{R}/pcf_union.csv', '--out', f'{R}/gl.json'], f'{R}/gl.log', _GENV)
        else:   # (12-04 user "这次就改") reuse (molecule, SMILES) cosines of earlier runs (same test / weights / settings); compute only the missing pairs
            # + a 300-pair random re-check of reused values (max |diff| printed; cosine depends only on the query spectrum, the candidate and the weights)
            import random
            _old = {}
            for d in _reuse:
                for _m, _dd in json.load(open(f'{d}/gl.json')).items():
                    for _s, _v in _dd.items(): _old.setdefault(_m, {}).setdefault(_s, _v)
            _U = {str(_m): [x for x in dict.fromkeys(str(_s).split(';')) if x] for _m, _s in pd.read_csv(f'{R}/pcf_union.csv', dtype=str, keep_default_na=False).values}
            _hit = [(_m, _s) for _m, v in _U.items() for _s in v if _s in _old.get(_m, {})]
            _chk = random.Random(0).sample([p for p in _hit if _old[p[0]][p[1]] is not None], min(300, len(_hit)))
            _need = {}
            for _m, v in _U.items():
                for _s in v:
                    if _s not in _old.get(_m, {}): _need.setdefault(_m, []).append(_s)
            for _m, _s in _chk: _need.setdefault(_m, []).append(_s)
            _nn = sum(map(len, _need.values())); log(f'  GLACIER reuse {len(_hit):,} / {sum(map(len, _U.values())):,} pairs from {_reuse}; computing {_nn:,} (incl. {len(_chk)} re-check)')
            pd.DataFrame([(_m, ';'.join(v)) for _m, v in _need.items()], columns=['molecule_id', 'smiles']).to_csv(f'{R}/gl_need.csv', index=False)
            if run([AP, '-W', 'ignore', f'{HERE}/gl_cos_kaggle.py', '--test', TEST, '--weights', GL_W, '--cands', f'{R}/gl_need.csv', '--out', f'{R}/gl_new.json'], f'{R}/gl.log', _GENV) == 0:
                _new = json.load(open(f'{R}/gl_new.json'))
                _dif = [abs(_new[_m][_s] - _old[_m][_s]) for _m, _s in _chk if _new.get(_m, {}).get(_s) is not None]
                log(f'  GLACIER reuse re-check: {len(_dif)} pairs, max |diff| {max(_dif) if _dif else float("nan"):.2e}, mean {np.mean(_dif) if _dif else float("nan"):.2e}')
                _out = {_m: {_s: (_new[_m][_s] if _s in _new.get(_m, {}) else _old[_m][_s]) for _s in v} for _m, v in _U.items()}
                for _m in _new:   # molecules gl_cos_kaggle wrote but the union lacks (none expected)
                    _out.setdefault(_m, _new[_m])
                json.dump(_out, open(f'{R}/gl.json', 'w'))
    gl = json.load(open(f'{R}/gl.json')) if os.path.exists(f'{R}/gl.json') else {}
    # 6 FPNet offline scores (all e2e samples + PubChem candidates, as the notebook)
    if not os.path.exists(f'{R}/fp.json') and not a.only_score:
        log('6 FPNet scores')
        pd.DataFrame([(m, ';'.join(dict.fromkeys([r[1] for r in rows.get(m, [])] + [x for _, x in Cn.get(m, [])]))) for m in rows],
                     columns=['molecule_id', 'smiles']).to_csv(f'{R}/fp_cands.csv', index=False)
        json.dump({m: str(v).split(';')[0] for m, v in dbg.items()}, open(f'{R}/fp_f1.json', 'w')); os.makedirs(f'{E}/fp_libcache', exist_ok=True)
        run([AP, '-W', 'ignore', f'{HERE}/fpnet_tt_kaggle.py', '--test', TEST, '--union', f'{R}/fp_cands.csv', '--train', f'{E}/train_{G}.parquet', '--fpi', POP,
             '--bits', paths['bits'], '--code', paths['code'], '--ckpt', FP_CK, '--lib_cache', f'{E}/fp_libcache', '--formulas', f'{R}/fp_f1.json', '--epochs', '0',
             '--out', f'{R}/fp.json'], f'{R}/fp.log', {'OMP_NUM_THREADS': '4'})
    fp = json.load(open(f'{R}/fp.json')) if os.path.exists(f'{R}/fp.json') else {}
    # 7 final (cell 5)
    db, _ = db_rerank.lookup({r[0] for v in rows.values() for r in v} | {kk for v in Cn.values() for kk, _ in v})
    _VT, _vtd = set(), os.environ.get('EVALA_VT')
    if os.environ.get('EVALA_EDIT_SET'):   # (12-05) {molecule: [ik14]} of pool candidates reproducible by the neighbour-scaffold edit rule -> + EVALA_VTW
        _VT = {m_: set(v_) for m_, v_ in json.load(open(os.environ['EVALA_EDIT_SET'])).items() if v_}; log(f'7 edit-reachable bonus: {sum(map(len, _VT.values()))} keys in {len(_VT)} molecules, w {os.environ.get("EVALA_VTW", "1")}')   # (11-25 VT probe) local replay of the notebook VT term (pcf_post.vt_flags, + EVALA_VTW, default 1)
    if _vtd:
        _t0 = time.time(); _sm = [r[1] for v in rows.values() for r in v] if os.environ.get('EVALA_VT_ROWS') else [r[1] for v in rows.values() for r in v] + [s_ for v in Cn.values() for _, s_ in v]; _VT = pcf_post.vt_flags(_sm, _vtd, workers=int(os.environ.get('EVALA_VT_WORKERS', '1')))
        log(f'7 VT: candidates {len(set(_sm)):,} | in VT and not PubChem {len(_VT):,} ({time.time() - _t0:.0f}s)')
    _lp2 = json.load(open(os.environ['EVALA_LP2'])) if os.environ.get('EVALA_LP2') else {}; _w2 = float(os.environ.get('EVALA_LP2_W', '0'))
    pcf_post.HM_MOLS = pcf_post.hm_molecules(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])); log(f'7 [M-H]- without [M+H]+: {len(pcf_post.HM_MOLS)} molecules, share / main log P x {pcf_post.HM_MULT}')   # (12-08)
    _glt = int(os.environ.get('EVALA_GL_TOP', '0') or 0)   # (12-03 Kaggle replay) GLACIER only for the top N of the key WITHOUT GLACIER (as the notebook, GL_TOP 100)
    if gl and _glt:
        from rdkit import Chem as _Ch, RDLogger as _RL; _RL.DisableLog('rdApp.*')
        _k = lambda s: (lambda m: _Ch.MolToInchiKey(m)[:14] if m else None)(_Ch.MolFromSmiles(s))
        _pre, _ = pcf_post.final(rows, Cn, lp, db, top=_glt, fp=fp, w_fp=1.0 if fp else 0.0, fp_gate=0.3, lp2=_lp2, w_lp2=_w2, flat_db=0.5,
                                 req=pcf_post.adduct_req(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])))
        _sl = {m: {_k(x) for x in v.split(';')} for m, v in _pre.items()}; _n0 = sum(len(v) for v in gl.values())
        gl = {m: {s: v for s, v in d.items() if _k(s) in _sl.get(m, set())} for m, d in gl.items()}
        log(f'7 GLACIER cut to the top {_glt} of the key without GLACIER: scored candidates {_n0:,} -> {sum(len(v) for v in gl.values()):,}')
    _knf = os.environ.get('EVALA_KNN')   # (12-06) neighbour real-spectrum support (knn_support.py output {m: {key14: s}}), + EVALA_KNN_W z over the pass-1 top 10
    _knx = dict(kn_fn=(lambda _t: json.load(open(_knf))), w_kn=float(os.environ.get('EVALA_KNN_W', '0.5')), kn_k=10) if _knf else {}
    out, st = pcf_post.final(rows, Cn, lp, db, **_knx, gl=gl, beta=float(os.environ.get('EVALA_GL_BETA', '0.5')) if gl else 0.0, fp=fp, w_fp=1.0 if fp else 0.0, fp_gate=0.3, lp2=_lp2, w_lp2=_w2,   # (12-03) second model's log P as in the notebooks (12-layer: 1.5)
                              flat_db=0.5, vt=_VT, w_vt=float(os.environ.get('EVALA_VTW', '1')) if _VT else 0.0,
                              lps=[(json.load(open(os.environ['EVALA_GL2'])), float(os.environ.get('EVALA_GL2_W', '0')))] if os.environ.get('EVALA_GL2') else None,   # (12-08) second GLACIER (old weights) as an extra z term
                             req=pcf_post.adduct_req(pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])))
    log('7 final', st); sub['smiles'] = [out.get(m) or s for m, s in zip(sub.molecule_id, sub.smiles)]; stages['pcf'] = sub.copy(); sub.to_csv(f'{R}/sub_pcf.csv', index=False)
    # 8 library bonus (cell 6), library = train minus A rows
    if not os.path.exists(f'{R}/sub_lib.csv') or os.path.getmtime(f'{R}/sub_lib.csv') < os.path.getmtime(f'{R}/sub_pcf.csv'):
        log('8 library bonus')
        run([AP, '-W', 'ignore', f'{HERE}/lib_overlay.py', '--test', TEST, '--sub', f'{R}/sub_pcf.csv', '--out', f'{R}/sub_lib.csv', '--train', f'{E}/train_{G}.parquet',
             '--ext', os.environ.get('EVALA_EXT', f'{PB}/taeyangg4__casmi26-extlib-gnps-full'),   # (12-11) takumuhata removed (rule 750330)
             '--mb', f'{PB}/samartalwar__massbankharmonized/spectra.parquet', '--glr', f'{V4G}/casmi26-glacier/gl_runner.py',
             '--workers', '4', '--mode', 'bonus', '--bonus_t', '0.85', '--bonus_d', '0.05'], f'{R}/lib.log', {'OMP_NUM_THREADS': '1'})
    if os.path.exists(f'{R}/sub_lib.csv'):
        lib = pd.read_csv(f'{R}/sub_lib.csv', dtype=str, keep_default_na=False); pre = dict(zip(sub.molecule_id, sub.smiles)); nrev = 0
        if MASK:   # class 3: a list the library step newly brought the truth into falls back to the pre-library list
            from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
            kk = lambda s: (lambda m: Chem.MolToInchiKey(m)[:14] if m else None)(Chem.MolFromSmiles(s))
            new = []
            for m, s in zip(lib.molecule_id, lib.smiles):
                if m in MASK and any(kk(x) in MASK[m] for x in s.split(';')[:25]) and not any(kk(x) in MASK[m] for x in pre.get(m, '').split(';')[:25]):
                    new.append(pre[m]); nrev += 1
                else: new.append(s)
            lib['smiles'] = new
        log(f'8 library: class-3 lists reverted {nrev}'); stages['lib'] = lib; lib.to_csv(f'{R}/sub_final.csv', index=False)
    # 9 scores per stage
    res = {}
    for k, s in stages.items():
        res[k], per = score(s, ans); per[['molecule_id', 'vset', 'cls', 'rr']].to_csv(f'{R}/rr_{k}.csv', index=False)
    tab = pd.DataFrame(res).T.round(4); print(tab.to_string(), flush=True); tab.to_csv(f'{R}/scores.csv')
    json.dump({'model': M, 'fpnet': FP_CK, 'glacier': GL_W, 'n': len(ans), 'final': res.get('lib', res['pcf'])}, open(f'{R}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
