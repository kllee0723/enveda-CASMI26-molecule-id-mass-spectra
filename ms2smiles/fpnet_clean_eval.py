"""(11-22 user "新训的fpnet评估了吗？有没有和旧的比较？") Same-protocol comparison of FPNet checkpoints on the clean split (fpnet_clean work dir):
eval v4 A / B (and per vset) = the 'hold' structures, real spectra only, every (structure, mode) group merged (<= 8 spectra), true structure's rank in
its +-10 ppm window of the clean pool (2.83M) by f . z -- exactly fpnet_sim_train2.window_eval / eval_groups with the same seed (12345) and 3000 groups,
so the base numbers match train_clean5h.log. Models: clean base, clean base + rank (old rule-12 exclusion), clean base + rank2 (corrected), old sim3 base,
old sim3 + rank (the submitted fpnet_rank_sim3_final). Old models never trained on A/B molecules but did see their neighbours (optimistic for them).
  arc26 python: python ms2smiles/fpnet_clean_eval.py"""
import os, sys, time
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; CODE = f'{C}/fpnet_cmp/v3/code'; RUN = f'{C}/fpnet_clean'
src = open('/home/ri/Dev/CASMI/ms2smiles/fpnet_sim_train2.py').read(); src = src[:src.index('def main():')]
sys.argv = ['x', '--code', CODE, '--run', RUN, '--holdout', 'hold,drop']; ns = {'__name__': 'fpe'}; exec(src, ns)
np, torch, fpnet, traindata, pd = ns['np'], ns['torch'], ns['fpnet'], ns['traindata'], __import__('pandas')
D = traindata.Data('cpu', seed=0, holdout_folds=('hold', 'drop')); ns['G']['D'] = D
rng = np.random.default_rng(12345)
sp = pd.read_parquet('work/split.parquet'); grp = np.array([''] * len(D.fold), dtype=object); vs = np.array([''] * len(D.fold), dtype=object)
grp[sp.sid.values] = sp.group.fillna('').values; vs[sp.sid.values] = sp.vset.fillna('').values; gS, vS = grp[D.sid], vs[D.sid]
sets = {name: ns['eval_groups'](D, m, 3000, rng) for name, m in [(g, gS == g) for g in 'AB'] + [(f'{g}_{v}', (gS == g) & (vS == v)) for g in 'AB' for v in sorted(set(vs) - {''})]}
sets = {k: v for k, v in sets.items() if len(v) >= 20}
ns['G']['real'] = torch.as_tensor(pd.read_parquet('work/pool_meta.parquet', columns=['src']).src.values != 4, device='cuda')
PFP = D.PFP.to('cuda'); print({k: len(v) for k, v in sets.items()}, flush=True)
MODELS = [('clean base (5 h)', f'{RUN}/clean5h_final.pt'), ('clean + rank (old rule 12)', f'{RUN}/rank/fpnet_rank_final.pt'),
          ('clean + rank2 (corrected)', f'{RUN}/rank2/fpnet_rank_final.pt'), ('old sim3 base', f'{C}/fpnet_sim3/full5h_final.pt'),
          ('old sim3 + rank (submitted)', f'{C}/kaggle_fpnet_rank/fpnet_rank_sim3_final.pt')]
if os.environ.get('MODELS'):   # (11-23) MODELS='name=path;name=path' overrides the list; OUT_CSV names the result file
    MODELS = [tuple(x.split('=', 1)) for x in os.environ['MODELS'].split(';') if x]
rows = []
for name, p in MODELS:
    if not os.path.exists(p): print('missing', p); continue
    m = fpnet.load_model(p, 'cuda'); m.train(); t0 = time.time()
    ev = {k: ns['window_eval'](m, D, PFP, v, torch.bfloat16) for k, v in sets.items()}
    rows.append(dict(model=name, **{f'{k} mrr25': round(e['mrr25'], 4) for k, e in ev.items()}, **{f'{k} top1': round(e['top1'], 3) for k, e in ev.items() if k in ('A', 'B')}))
    print(name, {k: (round(e['mrr25'], 4), round(e['top1'], 3)) for k, e in ev.items()}, f'({time.time() - t0:.0f}s)', flush=True)
    del m; torch.cuda.empty_cache()
R = pd.DataFrame(rows); pd.set_option('display.width', 250); print(R.to_string(index=False))
R.to_csv(os.environ.get('OUT_CSV', f'{RUN}/eval_compare.csv'), index=False)
