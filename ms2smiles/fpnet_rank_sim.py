"""(11-21 user "开始": FPNet ranking loss on the sim3 data) Continue an FPNet with the NEW ranking loss (same-formula negatives, z-normalised f . z x 4,
as fpnet_rank_offline.py) on the fpnet_sim3 work dir = real spectra + 6.79M GLACIER sims (npex range first tier 1.02M structures + COCONUT).
  lists: own structure + up to 200 same-formula pool structures (pool 1.9M, work/pool_fp.npy, same 10,226 bits as the 10k cache), top-up to 50 random
  (11-22) DEFAULT = the 11-21 split (GLACIER.md "当前剔除口径"): positives = every structure outside split hold / drop, negatives exclude split hold / drop;
  the old rule-12 behaviour below runs only with LEGACY_RULE12=1 (it dropped 43 % of the clean run's positives on 11-22).
  OLD exclusions (rule 12): every local eval molecule (all local_eval answers*.csv + split 'hold') is neither a positive nor a negative; training structures
    with 10k Tanimoto >= 0.6 to an eval molecule are dropped as positives (npex group C itself does not count as a reference: --keep_npex_c rule)
  sampling = traindata.Data.sample_ids (half spectrum-uniform, half structure-uniform), merge_p 0.3, no aug, BS 32, LR 1e-5, MAX_STEPS
  (11-21 production) HARDNEG=dir NHARD=16: NHARD of the 2 x NHARD nearest same-formula PubChem structures (fpnet_hardneg_scan.py) replace as many random
  pool negatives in every list; NPEX_FT=npex_rows.npy: half of every batch from those spectrum rows (rule-10 npex fine-tune stage); LR env.
  arc26 python: [ALL=1] [HARDNEG=..] [NPEX_FT=..] python ms2smiles/fpnet_rank_sim.py OUT_DIR INIT_CKPT [MAX_STEPS]"""
import glob, os, sys, time
import numpy as np, pandas as pd, torch
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; CODE = f'{C}/fpnet_cmp/v3/code'; sys.path.insert(0, CODE)
from casmi import fpnet, chem, traindata
OUTD, INIT = sys.argv[1], sys.argv[2]; MAX_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 110000; os.makedirs(OUTD, exist_ok=True)
BS, NDEC, RANK_T, T_EX = 32, 200, 4.0, 0.6
t0 = time.time(); log = lambda *x: print(time.strftime('%H:%M:%S'), f'[{time.time() - t0:.0f}s]', *x, flush=True)
ALL = os.environ.get('ALL') == '1'
LEGACY = os.environ.get('LEGACY_RULE12') == '1'   # (11-22 user "1,2") the 11-21 split replaced rule 12: by default only split hold / drop are excluded
   # (11-21 user "生产版 ... 使用所有真实谱和模拟谱") no hold-out, no eval / neighbour exclusion
os.chdir(os.environ.get('FPW', f'{C}/fpnet_sim3')); D = traindata.Data('cuda', holdout_folds=() if ALL else tuple(os.environ.get('HOLD', 'hold').split(','))); PFP = D.PFP; NB = D.nbits   # (11-21) FPW = run dir (clean base: fpnet_clean, HOLD=hold,drop)
pool = pd.read_parquet('work/pool_meta.parquet', columns=['key', 'smiles', 'formula']); st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key'])
split = pd.read_parquet('work/split.parquet'); log('data loaded')
EX = set() if ALL else set(split.key)
for f_ in [] if (ALL or not LEGACY) else glob.glob(f'{C}/local_eval/*/answers*.csv') + glob.glob(f'{C}/local_eval/*/*/answers*.csv') + glob.glob(f'{C}/local_eval/*/*/*/answers*.csv'):
    try: EX |= set(pd.read_csv(f_, usecols=['inchikey14']).inchikey14.dropna())
    except Exception: pass
NPEXC = set(split[(split.vset == 'npex') & (split.group == 'C')].key); REF = EX - NPEXC
# reference fingerprints: from the pool when present, else RDKit from the answers' SMILES
k2p = dict(zip(pool.key.values, np.arange(len(pool)))); ref_p = [k2p[k] for k in REF if k in k2p]; miss = REF - set(k for k in REF if k in k2p)
SM = {}
for f_ in glob.glob(f'{C}/local_eval/**/answers*.csv', recursive=True):
    try: SM.update(dict(pd.read_csv(f_, usecols=['inchikey14', 'smiles']).dropna()[['inchikey14', 'smiles']].values))   # (fix) usecols keeps file order
    except Exception: pass
bits = np.load('work/fp_bits.npy'); extra = []
if ALL: miss = set()
for k in miss:
    f = chem.raw_fingerprint(SM[k]) if k in SM else None
    if f is not None: extra.append(np.asarray(f, np.float32)[bits])
R = fpnet.unpack_gpu(PFP[torch.as_tensor(ref_p if ref_p else [0], device='cuda')], NB).half()[:len(ref_p)]
if extra: R = torch.cat([R, torch.as_tensor(np.array(extra), device='cuda').half()])
nR = R.float().sum(1); log(f'eval molecules {len(EX):,} | neighbour references {len(R):,} (npex C kept: {len(NPEXC)}; no fingerprint {len(miss) - len(extra)})')
# training structures -> max T to the references
sids = np.unique(D.sid[D.tr]); pids = D.sid2pid[sids]; mx = np.zeros(len(sids), np.float32)
for a in range(0, 0 if (ALL or not LEGACY) else len(sids), 20000):   # (11-22) neighbour T only with LEGACY_RULE12=1
    X = fpnet.unpack_gpu(PFP[torch.as_tensor(pids[a:a + 20000], device='cuda')], NB).half(); it_ = (X @ R.T).float()
    mx[a:a + 20000] = (it_ / (X.float().sum(1)[:, None] + nR[None] - it_ + 1e-9)).max(1).values.cpu().numpy()
skey = st.set_index('sid').key; bad_sid = set() if ALL else set(sids[(mx >= T_EX) | np.isin(skey.loc[sids].values, list(EX))])
keep = ~np.isin(D.sid[D.tr], list(bad_sid)); D.tr = D.tr[keep]
key = D.sid[D.tr] * 2 + (D.mode[D.tr] > 0); D.tr_groups = np.array([D.key2g[k] for k in np.unique(key)])
sim_share = float((D.lib[D.tr] >= 11).mean())
log(f'positives: structures {len(sids):,} -> dropped {len(bad_sid):,} (eval / T >= {T_EX}) | spectra {len(D.tr):,} (simulated {sim_share:.1%}), groups {len(D.tr_groups):,}')
if os.environ.get('RANK_EPOCHS'):   # (11-22 user "按epoch") length = RANK_EPOCHS x positive spectra / BS (overrides the MAX_STEPS argument)
    MAX_STEPS = int(np.ceil(float(os.environ['RANK_EPOCHS']) * len(D.tr) / BS)); log(f'length by epochs: {os.environ["RANK_EPOCHS"]} x {len(D.tr):,} / {BS} = {MAX_STEPS:,} steps')
# same-formula index over the pool, eval molecules removed as negatives
okp = ~pool.key.isin(EX).values; fcode, funiq = pd.factorize(pool.formula.values); fcode = np.where(okp, fcode, -1)
order = np.argsort(fcode, kind='stable'); fs = fcode[order]; F_START = np.searchsorted(fs, np.arange(len(funiq))); F_END = np.searchsorted(fs, np.arange(len(funiq)), 'right')
P_FORM = pd.factorize(pool.formula.values)[0]; OKP = np.flatnonzero(okp); rng = np.random.default_rng(0)
log(f'pool {len(pool):,} | negatives allowed {okp.sum():,} | formulas {len(funiq):,}')
HARDNEG = os.environ.get('HARDNEG'); NHARD = int(os.environ.get('NHARD', '16'))   # (11-21 user "反例使用同分子式近邻") fpnet_hardneg_scan.py table
if HARDNEG:
    hn = pd.read_parquet(f'{HARDNEG}/negs.parquet'); hp = pd.Index(pool.key).get_indexer(hn.key.values); HTOP = 2 * NHARD
    HN = np.full((len(pool), HTOP), -1, np.int64)
    for i_, (p_, n_) in enumerate(zip(hp, hn.neg.values)):
        if p_ >= 0 and len(n_): HN[p_, :min(HTOP, len(n_))] = n_[:HTOP]
    if EX:   # (11-22) one production scan (PROD=1) serves the clean run too: hard negatives that are split hold / drop structures are removed here
        BI = np.load(f'{HARDNEG}/bank_ik14.npy', allow_pickle=True); BI = BI.astype(str) if BI.dtype.kind == 'S' else BI   # (11-23) bank keys are bytes (|S14): without decoding, 0 matches (the 11-23 clean rerank kept ~71k A/B entries)
        badb = np.flatnonzero(pd.Series(BI).isin(EX).values)
        nb0 = int((HN >= 0).sum()); HN = np.where(np.isin(HN, badb), -1, HN); HN = np.take_along_axis(HN, np.argsort(HN < 0, axis=1, kind='stable'), 1)   # removed entries to the end, T order kept
        log(f'hard negatives: {len(badb):,} bank rows are hold / drop structures -> entries {nb0:,} -> {(HN >= 0).sum():,}')
    BK = np.load(f'{HARDNEG}/bank.npy', mmap_mode='r'); HMM = os.environ.get('HARDNEG_MMAP') == '1'   # (11-22) MMAP: bank stays on disk (SSD), rows read per list
    HPR = os.environ.get('HARDNEG_PREAD') == '1'   # (11-24 memory diagnosis: mmap page cache of the 40 GB bank fills RAM) PREAD: rows read by os.pread, page cache dropped every 1000 steps
    if HPR:
        HMM = True; _HFD = os.open(f'{HARDNEG}/bank.npy', os.O_RDONLY); _HOFF = BK.offset; _HRB = BK.shape[1] * BK.itemsize
    if HMM: HB = None
    else:
        used = np.unique(HN[HN >= 0]); HB = torch.from_numpy(np.ascontiguousarray(BK[used])).pin_memory()
        HN = np.where(HN >= 0, np.searchsorted(used, np.maximum(HN, 0)), -1)
    log(f'hard negatives {HARDNEG}: {NHARD} of the nearest {HTOP} per structure | structures with a list {(HN[:, 0] >= 0).sum():,} | ' + ('bank memmap ' + str(BK.shape) if HMM else f'bank rows {len(used):,} ({HB.numel() / 1e9:.1f} GB RAM)'))


E2E = os.environ.get('HARDNEG_E2E')   # (11-25 user "用 e2e 候选做 FPNet 的反例" -> "2") per-structure e2e-candidate negatives (evalT negs, fpnet_e2e_negs.py):
if E2E:                                #   for those positives NHARD of the top 2 x NHARD e2e negatives (by sample share) REPLACE the PubChem hard negatives
    _en = pd.read_parquet(f'{E2E}/negs.parquet'); _ep = pd.Index(pool.key).get_indexer(_en.key.values); E2EB = torch.from_numpy(np.load(f'{E2E}/bank.npy')).cuda()
    E2EHN = {int(p_): np.asarray(n_[:2 * NHARD], np.int64) for p_, n_ in zip(_ep, _en.neg.values) if p_ >= 0 and len(n_)}
    log(f'e2e negatives {E2E}: structures {len(E2EHN):,} of {len(_en):,} | bank {tuple(E2EB.shape)} | {NHARD} of the top {2 * NHARD} per list')
else:
    E2EHN = {}


def list_of(pid):
    f = P_FORM[pid]; same = order[F_START[f]:F_END[f]]; same = same[same != pid]; nd = NDEC
    if pid in E2EHN:   # (11-25) e2e-candidate negatives instead of the PubChem hard negatives
        h = E2EHN[pid]
        if len(h) > NHARD: h = rng.choice(h, NHARD, replace=False)
        nd = NDEC - len(h)
        if len(same) > nd: same = rng.choice(same, nd, replace=False)
        if len(same) < 50: same = np.concatenate([same, rng.choice(OKP, 50 - len(same), replace=False)])
        return np.concatenate([[pid], same]), ('e2e', h)
    if HARDNEG:
        h = HN[pid]; h = h[h >= 0]
        if len(h) > NHARD: h = rng.choice(h, NHARD, replace=False)
        nd = NDEC - len(h)
    if len(same) > nd: same = rng.choice(same, nd, replace=False)
    if len(same) < 50: same = np.concatenate([same, rng.choice(OKP, 50 - len(same), replace=False)])
    return np.concatenate([[pid], same]), (h if HARDNEG else None)


def bank_rows(h):
    h = np.sort(h)
    if not HPR: return np.ascontiguousarray(BK[h])
    return np.frombuffer(b''.join(os.pread(_HFD, _HRB, _HOFF + int(i) * _HRB) for i in h), dtype=BK.dtype).reshape(len(h), *BK.shape[1:]).copy()


def list_fp(pid):
    lp, h = list_of(pid); L = fpnet.unpack_gpu(PFP[torch.as_tensor(lp, device='cuda')], NB)
    if isinstance(h, tuple):   # (11-25) e2e negatives from the small GPU bank
        return torch.cat([L, fpnet.unpack_gpu(E2EB[torch.as_tensor(h[1], device='cuda')], NB)]).float() if len(h[1]) else L.float()
    if h is not None and len(h): L = torch.cat([L, fpnet.unpack_gpu((torch.from_numpy(bank_rows(h)) if HB is None else HB[torch.as_tensor(h)]).cuda(non_blocking=True), NB)])
    return L.float()


NPX = np.load(os.environ.get('PRIO_ROWS') or os.environ['NPEX_FT']) if (os.environ.get('NPEX_FT') or os.environ.get('PRIO_ROWS')) else None   # (11-21) npex fine-tune: half of every batch from these rows; (11-22 user "production段可以优先从a，b近邻抽吗") PRIO_ROWS + PRIO_N: PRIO_N of every batch from these rows
NPN = int(os.environ.get('PRIO_N', BS // 2))
if NPX is not None: log(f'prioritised rows: {len(NPX):,}, {NPN} of {BS} per batch')
torch.manual_seed(0); model = fpnet.load_model(INIT, 'cuda').train(); dt = fpnet.autocast_dtype('cuda'); D.rng = np.random.default_rng(1)
opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get('LR', '1e-5')), weight_decay=0.01); te = time.time(); step = 0; run_loss = []; run_sim = []
log(f'init {INIT} | BS {BS} | max steps {MAX_STEPS:,} (~{MAX_STEPS * BS / len(D.tr):.2f} epoch)')
while step < MAX_STEPS:
    ids = D.sample_ids(BS) if NPX is None else np.concatenate([D.sample_ids(BS - NPN), D.rng.choice(NPX, NPN)]); items = [D.item(int(i), 0.3, False) for i in ids]; pos = D.sid2pid[D.sid[ids]]
    args = fpnet.collate(items, 'cuda')
    with torch.autocast('cuda', dtype=dt):
        zl, _ = model(*args)
    zl = zl.float(); ls = []
    for j in range(len(ids)):
        Lm = list_fp(pos[j]); sc = Lm @ zl[j]; sc = (sc - sc.mean()) / (sc.std() + 1e-6) * RANK_T
        ls.append(torch.nn.functional.cross_entropy(sc[None], torch.zeros(1, dtype=torch.long, device='cuda')))
    loss = torch.stack(ls).mean()
    if not torch.isfinite(loss): continue
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1; run_loss.append(loss.item()); run_sim.append((D.lib[ids] >= 11).mean())
    if step % 1000 == 0 and HARDNEG and HPR: os.posix_fadvise(_HFD, 0, 0, os.POSIX_FADV_DONTNEED)
    if step % 1000 == 0: log(f'step {step} / {MAX_STEPS} | loss {np.mean(run_loss[-1000:]):.4f} | sim share {np.mean(run_sim[-1000:]):.2f} | {(time.time() - te) / step:.3f} s/step')
    if step % 10000 == 0: fpnet.save_ckpt(f'{OUTD}/fpnet_rank_s{step}.pt', model.eval(), step); model.train()
fpnet.save_ckpt(f'{OUTD}/fpnet_rank_final.pt', model.eval(), step); log(f'trained {step} steps ({time.time() - te:.0f}s)')
