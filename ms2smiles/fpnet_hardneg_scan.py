"""(11-21 user "准备fpnet的训练数据，反例使用同分子式近邻") Hard negatives for the FPNet ranking loss: for every training structure of the fpnet_sim3
work dir (train_structs.parquet keys, 1.86M; fingerprints = work/pool_fp.npy, public 10,226 bits) the K nearest SAME-FORMULA PubChem structures
by 10k Tanimoto. One sequential pass over the popularity-prior FingerprintIndex (105.9M rows; random reads are ~3 ms/row on the HDD, so no
lookups): per part, rows whose formula has training structures -> sorted by formula -> GPU tiles (training slice x PubChem slice of the same
formulas, other-formula pairs masked) -> running top-K per training structure.
Never a negative: the structure itself (same InChIKey-14), exclude_ab_v1 (A/B + neighbours), every local eval molecule (local_eval answers*.csv),
status != 0 rows. Duplicated InChIKey-14 rows collapse to the best one; KEEP per structure are kept.
Second pass: the fingerprints of every kept negative row (public bits, packed like pool_fp) -> bank.npy, so training needs no PubChem reads.
Out (OUT dir): negs.parquet (key, neg = int32 bank indices sorted by T desc, T = float16), bank.npy (n, 1279) uint8, bank_ik14.npy, meta.json.
PROD=1: production table (no exclusion but the structure itself) -> hardneg_prod.
  arc26 python: [PROD=1] python ms2smiles/fpnet_hardneg_scan.py [K]"""
import glob, json, os, sys, time
import numpy as np, pandas as pd, torch
from numba import njit, prange
F = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'; sys.path.insert(0, F)
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; W = os.environ.get('FPW', f'{C}/fpnet_sim3') + '/work'   # (11-21) FPW = run dir (clean base: fpnet_clean)
OUT = os.environ.get('OUTDIR') or f'{W}/' + ('hardneg_prod' if os.environ.get('PROD') == '1' else 'hardneg_v1') + os.environ.get('SUFFIX', ''); os.makedirs(OUT, exist_ok=True)   # (11-22) OUTDIR: bank on the SSD (memmap reads in fpnet_rank_sim.py)
from fingerprint_index import FingerprintIndex
K = 96; KEEP = int(sys.argv[1]) if len(sys.argv) > 1 else 64; TILE = int(os.environ.get('TILE', '16384')); dev = 'cuda'
t0 = time.time(); log = lambda *x: print(time.strftime('%H:%M:%S'), f'[{time.time() - t0:.0f}s]', *x, flush=True)
fpi = FingerprintIndex(F, cache_parts=1); NBITS = fpi.spec['bits']; PB = fpi.spec['packed_bytes']
sel = torch.as_tensor(fpi._array(fpi.spec['views']['public']['native_positions']).astype(np.int64), device=dev); NP = len(sel)
ik = np.load(f'{F}/pc_ik14.npy', mmap_mode='r'); dec = (lambda v: v.decode()) if ik.dtype.kind == 'S' else str
names = [x.decode() if isinstance(x, bytes) else str(x) for x in fpi._array(fpi.spec['formula_dictionary'])]; dic_id = {f: i for i, f in enumerate(names)}
# ---------------------------------------------------------------- training structures, sorted by PubChem formula id
pool = pd.read_parquet(f'{W}/pool_meta.parquet', columns=['key', 'formula']); keys = pd.read_parquet(f'{W}/train_structs.parquet', columns=['key']).key.unique()
pidx = pd.Index(pool.key).get_indexer(keys); keys, pidx = keys[pidx >= 0], pidx[pidx >= 0]
tfid = np.array([dic_id.get(f, -1) for f in pool.formula.values[pidx]], np.int64); ok = tfid >= 0
keys, pidx, tfid = keys[ok], pidx[ok], tfid[ok]; o = np.argsort(tfid, kind='stable'); keys, pidx, tfid = keys[o], pidx[o], tfid[o]; NT = len(keys)
TS = np.searchsorted(tfid, np.arange(len(names) + 1)); HAS = np.diff(TS) > 0   # training slice of formula f = [TS[f], TS[f+1])
PFP = np.load(f'{W}/pool_fp.npy', mmap_mode='r'); PT = np.ascontiguousarray(PFP[np.sort(pidx)])[np.argsort(np.argsort(pidx))]   # rows in the training order (sorted read from the mmap)
PT = torch.from_numpy(PT).pin_memory()   # (11-22) training fingerprints stay in host RAM (6.35M x 1279 B = 8 GB), tiles go to the GPU -> fits next to a training run
KI = pd.Index(keys)
PROD = os.environ.get('PROD') == '1'   # (11-21 user "准备fpnet生产版训练数据") production table: only the structure itself is excluded
EX = set() if PROD else set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json')))
for f_ in [] if (PROD or os.environ.get('LEGACY_RULE12') != '1') else glob.glob(f'{C}/local_eval/**/answers*.csv', recursive=True):   # (11-22) old local eval sets no longer excluded (11-21 split)
    try: EX |= set(pd.read_csv(f_, usecols=['inchikey14']).inchikey14.dropna())
    except Exception: pass
EXA = np.array(sorted(EX) or ['-'], dtype=ik.dtype)
log(f'training structures {NT:,} over {HAS.sum():,} formulas | excluded keys {len(EX):,} | PubChem parts {len(fpi.parts)}')


@njit(parallel=True, cache=True)
def densify_rows(mask, woff, words, nbytes, rows):
    n = rows.shape[0]; out = np.zeros((n, nbytes), np.uint8)
    for i in prange(n):
        r = rows[i]; k = woff[r]
        for b in range(mask.shape[1]):
            m = mask[r, b]
            if m == 0: continue
            for bit in range(8):
                if (m >> bit) & 1:
                    w = b * 8 + bit
                    if w < nbytes: out[i, w] = words[k]
                    k += 1
    return out


SHN = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8) if fpi.spec['bitorder'] == 'big' else torch.arange(0, 8, device=dev, dtype=torch.uint8)
SHP = [torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)]   # pool_fp bit order (np.packbits default big), verified on part 0
unpack = lambda X, sh, nb: ((X[:, :, None] >> sh) & 1).reshape(len(X), -1)[:, :nb]
pub_of = lambda D: unpack(D, SHN, NBITS)[:, sel]
RT = torch.full((NT, K), -1.0, device=dev); RI = torch.full((NT, K), -1, device=dev, dtype=torch.int32)


def merge(t0_, t1_, v, r):
    cv = torch.cat([RT[t0_:t1_], v], 1); ci = torch.cat([RI[t0_:t1_], r], 1); tv, tj = cv.topk(K, 1); RT[t0_:t1_] = tv; RI[t0_:t1_] = ci.gather(1, tj)


def blocks(fs, pcs):
    """group consecutive formulas (sorted) into blocks with <= TILE PubChem rows and <= TILE training structures (a big formula alone)"""
    out = []; i = 0
    while i < len(fs):
        j = i; npc = 0; a = TS[fs[i]]
        while j < len(fs) and (j == i or (npc + pcs[j] <= TILE and TS[fs[j] + 1] - a <= TILE)): npc += pcs[j]; j += 1
        out.append((i, j)); i = j
    return out


npairs = 0
NPART = int(os.environ.get('MAXP', len(fpi.parts)))
for p in range(NPART):
    a = fpi._part(p); base = int(fpi.starts[p]); fid = np.asarray(a['formula_ids']).astype(np.int64); st = np.asarray(a['status']) == 0
    rows = np.flatnonzero(st & HAS[fid])
    ikp = np.asarray(ik[base:base + len(fid)]); rows = rows[~np.isin(ikp[rows], EXA)]
    rows = rows[np.argsort(fid[rows], kind='stable')]; rf = fid[rows]
    D = torch.as_tensor(densify_rows(np.asarray(a['word_mask']), np.asarray(a['word_off']).astype(np.int64), np.asarray(a['words']), PB, rows), device=dev)
    selfi = torch.as_tensor(KI.get_indexer([dec(x) for x in ikp[rows]]), device=dev)   # training index of the row's own structure, -1 none
    if p == 0:   # pool_fp bit order check on rows that are training structures
        h = torch.nonzero(selfi >= 0).flatten()[:500]
        if len(h):
            Xq = pub_of(D[h]).float(); best = None
            for sh in (torch.arange(7, -1, -1, device=dev, dtype=torch.uint8), torch.arange(0, 8, device=dev, dtype=torch.uint8)):
                Xt = unpack(PT[selfi[h].cpu()].to(dev), sh, NP).float(); it = (Xq * Xt).sum(1); tt = (it / (Xq.sum(1) + Xt.sum(1) - it + 1e-9)).mean().item()
                log(f'self Tanimoto pool_fp vs PubChem ({len(h)} rows), bit order {"big" if sh[0] == 7 else "little"}: {tt:.4f}')
                if best is None or tt > best[0]: best = (tt, sh)
            assert best[0] > 0.95, best[0]; SHP[0] = best[1]
    fs, fstart, pcs = np.unique(rf, return_index=True, return_counts=True)
    for i, j in blocks(fs, pcs):
        pa, pb = fstart[i], fstart[j - 1] + pcs[j - 1]; ta, tb = TS[fs[i]], TS[fs[j - 1] + 1]
        for c0 in range(pa, pb, TILE):
            c1 = min(c0 + TILE, pb); Xp = pub_of(D[c0:c1]).half(); npb = Xp.float().sum(1); Fp = torch.as_tensor(rf[c0:c1], device=dev); Sp = selfi[c0:c1]
            for s0 in range(ta, tb, TILE):
                s1 = min(s0 + TILE, tb); Xt = unpack(PT[s0:s1].to(dev, non_blocking=True), SHP[0], NP).half(); ntb = Xt.float().sum(1)
                it = (Xt @ Xp.T).float(); T = it / (ntb[:, None] + npb[None] - it + 1e-9)
                Ft = torch.as_tensor(tfid[s0:s1], device=dev); gi = torch.arange(s0, s1, device=dev)
                T = T.masked_fill((Ft[:, None] != Fp[None]) | (gi[:, None] == Sp[None]), -1.0)
                kk = min(K, c1 - c0); v, jj = T.topk(kk, 1); r = torch.as_tensor(base + rows[c0:c1], device=dev, dtype=torch.int32)[jj]
                r = torch.where(v >= 0, r, torch.full_like(r, -1)); merge(s0, s1, v, r); npairs += (s1 - s0) * (c1 - c0)
    del D
    if (p + 1) % 10 == 0 or p == NPART - 1:
        log(f'part {p + 1}/{len(fpi.parts)} | tile pairs {npairs:.3g} | structures with >= 1 negative {(RI[:, 0] >= 0).sum().item():,}')
# ---------------------------------------------------------------- dedupe by InChIKey-14, keep KEEP
RTc, RIc = RT.cpu().numpy(), RI.cpu().numpy(); del RT, RI
np.save(f'{OUT}/scan_RT.npy', RTc); np.save(f'{OUT}/scan_RI.npy', RIc); log('scan result saved (resume: SCAN_RESUME=1)')   # (11-22) the GPU pass is not repeated if a later step fails
u = np.unique(RIc[RIc >= 0]); uik = np.asarray(ik[u]); log(f'unique PubChem rows among candidates {len(u):,}')   # (11-22) the < 5e7 guard left uik None for 6.3M structures
loc = np.searchsorted(u, np.where(RIc >= 0, RIc, u[0]))
keep_rows, outn, outT = [], [], []
for t in range(NT):
    seen = set(); nr = []; nt = []
    for rr, tv, lc in zip(RIc[t], RTc[t], loc[t]):
        if rr < 0: break
        k_ = uik[lc]
        if k_ in seen: continue
        seen.add(k_); nr.append(rr); nt.append(tv)
        if len(nr) >= KEEP: break
    outn.append(nr); outT.append(nt)
kept = np.unique(np.concatenate([np.array(x, np.int64) for x in outn if len(x)]))
log(f'kept negatives: {sum(map(len, outn)):,} entries, {len(kept):,} unique PubChem rows | per structure median {np.median(list(map(len, outn))):.0f}, '
    f'zero {sum(len(x) == 0 for x in outn):,} | T median of the 1st {np.median([x[0] for x in outT if x]):.3f}, of the {KEEP}th {np.median([x[-1] for x in outT if len(x) == KEEP]):.3f}')
# ---------------------------------------------------------------- second pass: bank fingerprints (public bits, pool_fp packing)
BANK = np.lib.format.open_memmap(f'{OUT}/bank.npy', 'w+', np.uint8, (len(kept), PFP.shape[1])); wbo = 'big' if SHP[0][0] == 7 else 'little'; n0 = 0
for p in range(NPART):
    base = int(fpi.starts[p]); end = int(fpi.starts[p + 1]) if p + 1 < len(fpi.starts) else len(ik)
    a_, b_ = np.searchsorted(kept, base), np.searchsorted(kept, end)
    if b_ == a_: continue
    a = fpi._part(p); D = torch.as_tensor(densify_rows(np.asarray(a['word_mask']), np.asarray(a['word_off']).astype(np.int64), np.asarray(a['words']), PB, (kept[a_:b_] - base).astype(np.int64)), device=dev)
    X = pub_of(D).cpu().numpy().astype(np.uint8); BANK[a_:b_] = np.packbits(X, axis=1, bitorder=wbo); n0 += b_ - a_; del D
BANK.flush(); assert n0 == len(kept), (n0, len(kept))
np.save(f'{OUT}/bank_ik14.npy', np.asarray(ik[kept])); bi = {int(r): i for i, r in enumerate(kept)}
pd.DataFrame({'key': keys, 'neg': [np.array([bi[int(r)] for r in x], np.int32) for x in outn], 'T': [np.array(x, np.float16) for x in outT]}).to_parquet(f'{OUT}/negs.parquet', index=False)
json.dump(dict(K=K, KEEP=KEEP, structures=int(NT), bank=int(len(kept)), bit_order=wbo, excluded=len(EX), source=F, pairs=float(npairs)), open(f'{OUT}/meta.json', 'w'), indent=1)
log('done ->', OUT)
