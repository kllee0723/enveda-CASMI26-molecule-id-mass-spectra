"""(11-18 user "对每个coconut分子，从0.9档 随机抽10个，不够10个就用0.8+0.9档。最后去重，大概400万吧。") COCONUT-neighbour structure list from the PubChem tier.
Seeds: COCONUT = the filtered library (coconut_filtered, 445,833; precomputed fp10226_packed.npy). Candidates: every PubChem tier row (105.9M) except
COCONUT members (raw and filtered keys) and evaluation / held-out keys (data contract rule 4: v13g_mix2 exclude_ik14, pretrain_v1 exclude_keys,
eval v3 answers, eval v4 holdout). Similarity: midx Tanimoto on the 10,226-bit public fingerprint (as npex_range / coco_range_est).
Per seed: up to 10 random rows with T >= 0.9; if fewer than 10, filled with random rows from 0.8 <= T < 0.9. Union over seeds, dedup by ik14.
Random choice: per (seed, tier) the 10 rows with the smallest fixed random priority (reservoir, rng seed 0), so the result is reproducible.
Speed: T >= 0.8 needs popcount ratio >= 0.8, so each query batch is compared only with seeds in that popcount band.
Out (<C>/ms2smiles/sim_coconut_nbr/): structures.jsonl {smiles, ik14, t (to its seed), seed_ik14, tier (0.9 | 0.8)}, seeds_stats.parquet, summary.json
(already-simulated overlaps flagged in summary: npex plan v2, ext2m, ext3m, COCONUT plan).
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/coco_nbr_select.py"""
import json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # (11-18) less fragmentation -> smaller reserved pool
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import tt_pipe as T
C0 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; O = os.environ.get('NBR_OUT', f'{C0}/ms2smiles/sim_coconut_nbr'); B = f'{C0}/ms2smiles'; CF = f'{C0}/coconut_filtered'
PR = f'{C0}/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'; TIER = f'{C0}/pubchem_prior/casmi26-pubchem-tier'
K, T_LO, T_HI, QB, SCH, QCH = int(os.environ.get('NBR_K', '10')), float(os.environ.get('NBR_TMIN', '0.8')), 0.9, 2048, 10000, 16384   # (11-18 v2: NBR_TMIN 0.7, smaller blocks: v1 peaked at 49 GB RAM)
# (11-18 user "COCONUT 抽取，不要再加大距离了，加大每分子近邻数到50") NBR_K: neighbours per seed (default 10)
T_MID = 0.8   # tiers: 2 = >= 0.9, 1 = 0.8-0.9, 0 = T_LO-0.8   # (11-18 user "改小分块，不要占满显存": was 8192 / 60000 / 65536 + all seeds unpacked)


def keep_top(seed, row, prio, tier, t):
    """per (seed, tier) the K rows with the smallest priority"""
    o = np.lexsort((prio, tier, seed)); seed, row, prio, tier, t = seed[o], row[o], prio[o], tier[o], t[o]
    g = np.r_[True, (seed[1:] != seed[:-1]) | (tier[1:] != tier[:-1])]; start = np.maximum.accumulate(np.where(g, np.arange(len(g)), 0))
    k = (np.arange(len(g)) - start) < K
    return seed[k], row[k], prio[k], tier[k], t[k]


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True); t0 = time.time(); dev = 'cuda'
    L = pd.read_parquet(f'{CF}/coconut_lib.parquet', columns=['ik14', 'fp_ok']); FP = np.load(f'{CF}/fp10226_packed.npy')
    if os.environ.get('NBR_SEEDS'):   # (12-09 user "先开始模拟，T ≥ 0.7": LOTUS seeds) json list of ik14: keep only these COCONUT seeds (row-aligned with FP)
        _m = L.ik14.isin(set(json.load(open(os.environ['NBR_SEEDS'])))).values; L = L[_m].reset_index(drop=True); FP = FP[_m]; print(f'NBR_SEEDS: {int(_m.sum()):,} seeds kept', flush=True)
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    up = lambda x, n: ((x[:, :, None] >> sh) & 1).reshape(x.shape[0], -1)[:, :n].half()
    Sp = torch.from_numpy(FP).to(dev); del FP   # seeds stay PACKED on the GPU (0.57 GB; unpacked fp16 would be 9.1 GB), unpacked SCH at a time
    ns = torch.cat([up(Sp[i:i + SCH], 10226).sum(1, dtype=torch.float32) for i in range(0, len(Sp), SCH)]); so = torch.argsort(ns); Sp = Sp[so]; ns = ns[so]; seed_ik = L.ik14.values[so.cpu().numpy()]; ns_c = ns.cpu().numpy()
    print(f'seeds {len(Sp):,} on GPU, popcount {ns_c.min():.0f}-{ns_c.max():.0f} ({time.time() - t0:.0f}s)', flush=True)
    ex = set(L.ik14) | set(pq.read_table(f'{C0}/external_s3/scigantic-coconut/coconut-10-2026.parquet', columns=['standard_inchi_key']).to_pandas().standard_inchi_key.str[:14])
    for _f in (f'{B}/v13g_mix2/exclude_ik14.json', f'{B}/pretrain_v1/exclude_keys.json'):   # (12-09) old rule-4 lists; v13g_mix2 was deleted 11-27 -> skip if missing (11-27 box: only A/B molecules must go; eval v4 holdout below holds them)
        if os.path.exists(_f): ex |= set(json.load(open(_f)))
        else: print('exclusion list missing, skipped:', _f, flush=True)
    ex |= set(pd.read_csv(f'{C0}/local_eval/v3/answers.csv').inchikey14) | set(pd.read_parquet('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/holdout.parquet').inchikey14)
    if os.environ.get('NBR_EXCLUDE_PRE') and os.environ.get('NBR_EXCLUDE'):   # (12-09 user "换个种子重搜") structures picked by earlier runs removed BEFORE the per-seed pick (default: after), so every seed fills up to K with new ones
        ex |= {json.loads(l)['ik14'] for f in os.environ['NBR_EXCLUDE'].split(',') for l in open(f)}; print('NBR_EXCLUDE_PRE: earlier picks excluded before picking', flush=True)
    exa = np.array(sorted(ex), dtype='S14'); print(f'excluded keys {len(exa):,}', flush=True)
    sp, parts = T.midx_parts(PR); nb = sp['bits']; nv = sp['views']['public']['native_positions']
    sel = torch.from_numpy(np.memmap(f'{PR}/{nv["file"]}', mode='r', dtype=nv['dtype'], shape=tuple(nv['shape']), offset=int(nv['offset'])).astype(np.int64)).to(dev)
    ik = np.load(f'{PR}/pc_ik14.npy', mmap_mode='r'); rng = np.random.default_rng(int(os.environ.get('NBR_RNG', '0')))   # (12-09) NBR_RNG: another random pick (default 0)
    KS = [np.zeros(0, np.int64)] * 4 + [np.zeros(0, np.float16)]; n_pairs = 0; n_q = 0
    def flush(P):   # (11-18, after 1.2e9 pairs in the last parts filled 56 GB of RAM) reduce to K per (seed, tier) every FLUSH pairs
        global KS, n_pairs
        if not P: return
        r_ = np.concatenate([p[0] for p in P]); s_ = np.concatenate([p[1] for p in P]); tt = np.concatenate([p[2] for p in P]); n_pairs += len(r_); P.clear()
        new = (s_.astype(np.int64), r_.astype(np.int64), rng.random(len(r_)), ((tt >= T_HI).astype(np.int64) + (tt >= T_MID).astype(np.int64)), tt.astype(np.float16))
        KS = list(keep_top(*[np.concatenate([KS[k], new[k]]) for k in range(5)]))
    FLUSH = 2_000_000
    NP_ = int(os.environ.get('LIMIT_PARTS', '0')) or len(parts)   # smoke: first N parts only (output to O + '_smoke')
    if NP_ < len(parts): O = O + '_smoke'; os.makedirs(O, exist_ok=True)
    P0 = int(os.environ.get('FROM_PART', '0'))   # smoke on the dense last parts: FROM_PART=198
    if P0: O = O + '_smoke'; os.makedirs(O, exist_ok=True)
    for pi, (st0, nr, arr) in list(enumerate(parts[:NP_]))[P0:]:
        dense, okm = T.midx_decode(arr, nr, sp['packed_bytes'], dev); okc = okm.cpu().numpy()
        a = np.asarray(ik[st0:st0 + nr]); j = np.minimum(np.searchsorted(exa, a), len(exa) - 1); okc &= exa[j] != a
        q = np.flatnonzero(okc); n_q += len(q)
        P = []
        for q0 in range(0, len(q), QCH):   # QCH query rows unpacked at a time
          qq = q[q0:q0 + QCH]; X = up(dense[torch.from_numpy(qq).to(dev)], nb)[:, sel]
          nx = X.sum(1, dtype=torch.float32); qo = torch.argsort(nx); X = X[qo]; nx = nx[qo]; qrow = st0 + qq[qo.cpu().numpy()]; nx_c = nx.cpu().numpy()
          for i in range(0, len(X), QB):
            x, n1 = X[i:i + QB], nx[i:i + QB]; lo_c, hi_c = nx_c[i], nx_c[min(i + QB, len(X)) - 1]
            s_lo, s_hi = np.searchsorted(ns_c, T_LO * lo_c, 'left'), np.searchsorted(ns_c, hi_c / T_LO, 'right')
            for c in range(s_lo, s_hi, SCH):
                c2 = min(c + SCH, s_hi); inter = (x @ up(Sp[c:c2], 10226).T).float(); t = inter / (n1[:, None] + ns[None, c:c2] - inter + 1e-9)
                r_, s_ = torch.nonzero(t >= T_LO, as_tuple=True)
                if len(r_): P.append((qrow[(r_ + i).cpu().numpy()], (s_ + c).cpu().numpy(), t[r_, s_].cpu().numpy()))
                if sum(len(x[0]) for x in P) >= FLUSH: flush(P)
                del inter, t
          del X
        del dense, okm; torch.cuda.empty_cache()   # (11-18 user "显存是否太多") return the cached blocks: real peak ~4.7 GiB, reserved was ~20 GiB
        flush(P)
        if pi % 10 == 0:
            print(f'part {pi + 1}/{len(parts)} queries {n_q:,} pairs >= {T_LO} so far {n_pairs:,} kept {len(KS[0]):,} | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB ({time.time() - t0:.0f}s)', flush=True)
    seed, row, prio, tier, tt = KS
    df = pd.DataFrame(dict(seed=seed, row=row, prio=prio, tier=tier, t=tt.astype(np.float32)))
    df['r'] = df.groupby(['seed', 'tier']).prio.rank(method='first')
    df = df.sort_values(['seed', 'tier', 'r'], ascending=[True, False, True]); df['keep'] = df.groupby('seed').cumcount() < K   # 0.9 first, then 0.8, then T_LO
    pick = df[df['keep']].copy(); pick['tierv'] = pick.tier.map({2: 0.9, 1: 0.8, 0: T_LO}); hi = pick[pick.tier == 2]; lo = pick[pick.tier < 2]
    n9 = df[df.tier == 2].groupby('seed').size()
    if os.environ.get('NBR_EXCLUDE'):   # (v2) structures picked by an earlier run are not picked again
        prev = {json.loads(l)['ik14'] for f in os.environ['NBR_EXCLUDE'].split(',') for l in open(f)}
    else: prev = set()
    off = np.load(f'{TIER}/pc_off.npy', mmap_mode='r'); sm = np.load(f'{TIER}/pc_smiles.npy', mmap_mode='r')
    pick['ik14'] = [bytes(ik[r]).decode() for r in pick.row]; pick = pick.sort_values(['tierv', 't'], ascending=False).drop_duplicates('ik14'); n_prev = int(pick.ik14.isin(prev).sum()); pick = pick[~pick.ik14.isin(prev)]
    pick['smiles'] = [bytes(sm[int(off[r]):int(off[r + 1])]).decode() for r in pick.row]; pick['seed_ik14'] = seed_ik[pick.seed.values]
    with open(f'{O}/structures.jsonl', 'w') as f:
        for r in pick.itertuples(): f.write(json.dumps({'smiles': r.smiles, 'ik14': r.ik14, 't': round(float(r.t), 4), 'seed_ik14': r.seed_ik14, 'tier': r.tierv}) + '\n')
    cnt9 = n9.reindex(range(len(Sp)), fill_value=0); n8 = df[df.tier == 1].groupby('seed').size().reindex(range(len(Sp)), fill_value=0); n7 = df[df.tier == 0].groupby('seed').size().reindex(range(len(Sp)), fill_value=0)
    pd.DataFrame(dict(seed_ik14=seed_ik, n09_kept=cnt9.values, n08_kept=n8.values, n07_kept=n7.values)).to_parquet(f'{O}/seeds_stats.parquet', index=False)
    done = {}
    for name, f in (('npex plan v2', f'{B}/sim_plan_v2/plan_npex.jsonl'), ('ext2m', f'{B}/sim_ext2m/structures.jsonl'), ('ext3m', f'{B}/sim_ext3m/structures.jsonl')):
        sset = {json.loads(l)['smiles'] for l in open(f)}; done[name] = int(pick.smiles.isin(sset).sum())
    summ = dict(seeds=len(Sp), seeds_with_10_at_09=int((cnt9 >= K).sum()), seeds_filled_from_08=int(((cnt9 < K) & (n8 > 0)).sum()),
                seeds_filled_from_lowest=int(((cnt9 + n8 < K) & (n7 > 0)).sum()), seeds_without_neighbours=int(((cnt9 == 0) & (n8 == 0) & (n7 == 0)).sum()), picked_before_dedup=int(len(hi) + len(lo)),
                already_picked_earlier=n_prev, unique_structures=int(len(pick)), t_lo=T_LO, from_09=int((pick.tierv == 0.9).sum()), from_08=int((pick.tierv == 0.8).sum()), from_lowest=int((pick.tierv == T_LO).sum()), queries=n_q, pairs_ge_08=n_pairs,
                already_simulated_by_smiles=done, seconds=round(time.time() - t0))
    json.dump(summ, open(f'{O}/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1), flush=True)
