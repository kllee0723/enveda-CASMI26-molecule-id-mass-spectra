"""(11-21 user "开始": offline ranking-loss FPNet) fold-0 FPNet + 1 epoch of the RANKING loss over the whole timsTOF library (data/train.parquet
timsTOF spectra; EVERY local eval molecule excluded): each spectrum's list = its own structure + up to 200 library structures of the same formula
(10k fingerprints from the cache, in GPU memory), topped up to 50 with random library structures; loss = softmax CE over z-normalised f . z x 4
(as fpnet_tt_rank26b.py, DECOY=lib: 26 molecules +0.136). LR 1e-5 AdamW, BS 32, checkpoints every 10,000 steps.
Then: the 26 low-confidence molecules, standalone truth rank (known formula / e2e top-3 formulas) fold-0 vs each checkpoint.
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/fpnet_rank_offline.py OUT_DIR"""
import os, sys
OUTD = sys.argv[1]
src = open('/home/ri/Dev/CASMI/ms2smiles/fpnet_tt_rank26b.py').read(); src = src[:src.index("DBG = dict(")]
sys.argv = [sys.argv[0], OUTD]; exec(src)
NDEC = int(os.environ.get('NDEC', '200')); RANK_T, HARD, BCE_W = float(os.environ.get('RANK_T', '4')), os.environ.get('HARD') == '1', float(os.environ.get('BCE_W', '0'))   # (11-21) variants
print(f'variant: T x{RANK_T}, hard negatives {HARD}, BCE weight {BCE_W}', flush=True)
FIDX = {}
for i_, f_ in enumerate(FORM_L): FIDX.setdefault(f_, []).append(i_)
FIDX = {k: np.array(v) for k, v in FIDX.items()}
T = LIB[LIB.inchikey14.isin(set(LKi))].reset_index(drop=True); print(f'training spectra {len(T):,} over {T.inchikey14.nunique():,} structures', flush=True)
own_idx = T.inchikey14.map(LKi).values; form_of = FORM_L[own_idx]
rng = np.random.default_rng(0); torch.manual_seed(0); model = fpnet.load_model(BASE, 'cuda').train(); dt = fpnet.autocast_dtype('cuda')
opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01); order = rng.permutation(len(T)); te = time.time(); step = 0; run_loss = []


def list_of(i):
    own = own_idx[i]; same = FIDX.get(form_of[i], np.zeros(0, int)); same = same[same != own]
    if len(same) > NDEC and HARD:   # hardest: the 200 same-formula structures most similar (10k Tanimoto) to the own structure
        Xs = XL[torch.as_tensor(same, device='cuda')].float(); xo = XL[own].float(); it_ = Xs @ xo; tan = it_ / (Xs.sum(1) + xo.sum() - it_ + 1e-9)
        same = same[torch.argsort(-tan)[:NDEC].cpu().numpy()]
    elif len(same) > NDEC: same = rng.choice(same, NDEC, replace=False)
    if len(same) < 50: same = np.concatenate([same, rng.choice(len(LKk), 50 - len(same), replace=False)])
    return np.concatenate([[own], same])


MAX_STEPS = int(os.environ.get('MAX_STEPS', '0'))
for s in range(0, len(order), BS):
    if MAX_STEPS and step >= MAX_STEPS: break
    idx = order[s:s + BS]; items = []
    for i in idx:
        r = T.iloc[i]; ce = r.collision_energy_ev; ces = [float(q) for q in ce] if ce is not None and len(ce) else []
        items.append(item(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, float(np.mean(ces)) if ces else float('nan'),
                          1 if 'pos' in str(r.ionization_mode).lower() else -1, max(1, len(ces))))
    args = fpnet.collate(items, 'cuda')
    with torch.autocast('cuda', dtype=dt):
        zl, _ = model(*args)
    zl = zl.float(); ls = []
    for j, i in enumerate(idx):
        Lm = XL[torch.as_tensor(list_of(i), device='cuda')].float(); sc = Lm @ zl[j]; sc = (sc - sc.mean()) / (sc.std() + 1e-6) * RANK_T
        ls.append(torch.nn.functional.cross_entropy(sc[None], torch.zeros(1, dtype=torch.long, device='cuda')))
        if BCE_W: ls[-1] = ls[-1] + BCE_W * torch.nn.functional.binary_cross_entropy_with_logits(zl[j], Lm[0])
    loss = torch.stack(ls).mean()
    if not torch.isfinite(loss): continue
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1; run_loss.append(loss.item())
    if step % 1000 == 0: print(f'step {step} / {len(order) // BS} | loss {np.mean(run_loss[-1000:]):.4f} | {(time.time() - te) / step:.3f} s/step', flush=True)
    if step % 10000 == 0: fpnet.save_ckpt(f'{OUTD}/fpnet_rank_s{step}.pt', model.eval(), step); model.train()
fpnet.save_ckpt(f'{OUTD}/fpnet_rank_final.pt', model.eval(), step); print(f'trained {step} steps ({time.time() - te:.0f}s)', flush=True)
