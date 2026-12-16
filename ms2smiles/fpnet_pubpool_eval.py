"""(11-22 user "比旧 sim3 base 的 0.371 低 0.013，分析原因") FPNet checkpoints ranked the LB-notebook way: candidates = the PUBLIC pool (casmi26-v2-pool,
710,701 training structures + COCONUT) within +-10 ppm of the true structure's mass (30 ppm when empty), score f . z -- versus fpnet_clean_eval.py's
clean pool (2.83M incl. the simulated PubChem neighbours = many same-formula isomers). Same A / B groups, spectra merging and z as fpnet_clean_eval.
Pairs separate the steps from sim3 base to production: clean base -> clean rank2 (ranking stage, both never saw A/B), old sim3 base -> old sim3 rank,
prod rank (ALL data, saw A/B) -> prod npexft (npex fine-tune; both saw A/B, so only their DIFFERENCE is meaningful).
  arc26 python: python ms2smiles/fpnet_pubpool_eval.py"""
import os, sys, time
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; CODE = f'{C}/fpnet_cmp/v3/code'; RUN = f'{C}/fpnet_clean'
src = open('/home/ri/Dev/CASMI/ms2smiles/fpnet_sim_train2.py').read(); src = src[:src.index('def main():')]
sys.argv = ['x', '--code', CODE, '--run', RUN, '--holdout', 'hold,drop']; ns = {'__name__': 'fpp'}; exec(src, ns)
np, torch, fpnet, traindata = ns['np'], ns['torch'], ns['fpnet'], ns['traindata']; import pandas as pd
from casmi.spectra import merge_spectra
D = traindata.Data('cpu', seed=0, holdout_folds=('hold', 'drop')); ns['G']['D'] = D
rng = np.random.default_rng(12345)
sp = pd.read_parquet('work/split.parquet'); grp = np.array([''] * len(D.fold), dtype=object); vs = np.array([''] * len(D.fold), dtype=object)
grp[sp.sid.values] = sp.group.fillna('').values; vs[sp.sid.values] = sp.vset.fillna('').values; gS, vS = grp[D.sid], vs[D.sid]
sets = {name: ns['eval_groups'](D, m, 3000, rng) for name, m in [(g, gS == g) for g in 'AB'] + [(f'{g}_{v}', (gS == g) & (vS == v)) for g in 'AB' for v in sorted(set(vs) - {''})]}
sets = {k: v for k, v in sets.items() if len(v) >= 20}
P = '/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool'
pm = pd.read_parquet(f'{P}/pool_meta.parquet', columns=['key', 'mass']); order = np.argsort(pm.mass.values, kind='stable')
PMASS = pm.mass.values[order].astype(np.float64); PKEY = pm.key.values[order]; kpos = {k: i for i, k in enumerate(PKEY)}
PFP = torch.as_tensor(np.load(f'{P}/pool_fp.npy')[order]).to('cuda')
skey = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key']).set_index('sid').key
print({k: len(v) for k, v in sets.items()}, '| public pool', len(PKEY), flush=True)


@torch.no_grad()
def pub_eval(model, entries, bs=128):
    ranks, miss = [], 0
    for s in range(0, len(entries), bs):
        chunk = entries[s:s + bs]; items = []
        for idxs in chunk:
            i = idxs[0]
            if len(idxs) == 1:
                mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]; ce = D.ce[i]; nm = max(1, D.ce_n[i])
            else:
                mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan; nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
            pm_, pi_ = fpnet.prep_peaks(mz, it, D.prec[i])
            items.append(dict(mz=pm_, it=pi_, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]), ce=0.0 if np.isnan(ce) else float(ce),
                              ce_known=0.0 if np.isnan(ce) else 1.0, n_merged=min(nm, 8), mode=float(D.mode[i])))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(*fpnet.collate(items, 'cuda'))[0].float()
        for r, idxs in enumerate(chunk):
            k = skey.get(int(D.sid[idxs[0]])); t = kpos.get(k)
            if t is None: miss += 1; ranks.append(10 ** 6); continue
            m = PMASS[t]
            for ppm in (10e-6, 30e-6):
                lo = np.searchsorted(PMASS, m - m * ppm, 'left'); hi = np.searchsorted(PMASS, m + m * ppm, 'right')
                if hi - lo > 1: break
            sc = fpnet.unpack_gpu(PFP[lo:hi], D.nbits) @ z[r]; ranks.append(int((sc > sc[t - lo]).sum().item()) + 1)
    r = np.array(ranks)
    return dict(n=len(r), miss=miss, mrr25=float(np.where(r <= 25, 1.0 / r, 0).mean()), top1=float((r == 1).mean()))


MODELS = [('clean base', f'{RUN}/clean5h_final.pt'), ('clean + rank2', f'{RUN}/rank2/fpnet_rank_final.pt'),
          ('old sim3 base (LB 0.371)', f'{C}/fpnet_sim3/full5h_final.pt'), ('old sim3 + rank (e2e)', f'{C}/kaggle_fpnet_rank/fpnet_rank_sim3_final.pt'),
          ('prod rank stage (saw A/B)', f'{C}/fpnet_prod/rank/fpnet_rank_final.pt'), ('prod + npex ft (LB 0.358, saw A/B)', f'{C}/fpnet_prod/npexft/fpnet_rank_final.pt')]
if os.environ.get('MODELS'):   # (11-23) MODELS='name=path;name=path' overrides the list; OUT_CSV names the result file
    MODELS = [tuple(x.split('=', 1)) for x in os.environ['MODELS'].split(';') if x]
rows = []
for name, p in MODELS:
    m = fpnet.load_model(p, 'cuda'); t0 = time.time(); ev = {k: pub_eval(m, v) for k, v in sets.items()}
    rows.append(dict(model=name, **{f'{k}': round(e['mrr25'], 4) for k, e in ev.items()}, A_top1=round(ev['A']['top1'], 3), B_top1=round(ev['B']['top1'], 3), miss=ev['A']['miss'] + ev['B']['miss']))
    print(name, f'({time.time() - t0:.0f}s)', flush=True); del m; torch.cuda.empty_cache()
R = pd.DataFrame(rows); pd.set_option('display.width', 250); print(R.to_string(index=False)); R.to_csv(os.environ.get('OUT_CSV', f'{RUN}/eval_pubpool.csv'), index=False)
