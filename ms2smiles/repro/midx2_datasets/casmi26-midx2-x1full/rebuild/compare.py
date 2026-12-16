import os,sys,json,time,pathlib
r=pathlib.Path.cwd();sys.path.insert(0,str(r/'kit'))
import numpy as np,pandas as pd,torch
from scipy.stats import pearsonr,spearmanr
from train import Data,hard_pools
from inference import Scorer
from features import structure,peaks
from prepare import batches
start=time.monotonic();torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.cuda.set_per_process_memory_fraction(10_500_000_000/torch.cuda.get_device_properties(0).total_memory,0)
cfg=json.loads((r/'config.json').read_text());data=Data(cfg)
ids=np.arange(len(data.mol)); pools=hard_pools(data.mol,ids,255)
lookup=dict(zip(data.mol.key,ids));raw_queries={};seen=set();raw_index=0
for frame in batches(cfg['train_path']):
 for row in frame.to_dict('records'):
  raw_index+=1;s=row['normalized_smiles']
  if s in seen:continue
  try:
   st=structure(s,cfg['fp_bits']);key=st[0]
   if key not in lookup:seen.add(s);continue
   i=int(lookup[key])
   if i in raw_queries:seen.add(s);continue
   precursor=float(row['precursor_mz'])
   if not np.isfinite(precursor) or precursor<=0:continue
   _,n=peaks(row['ms2_mzs'],row['ms2_normalized_intensities'],precursor,cfg['max_peaks'])
   if n<cfg['min_peaks']:continue
   raw_queries[i]=(raw_index-1,dict(mzs=row['ms2_mzs'],intensities=row['ms2_normalized_intensities'],precursor_mz=precursor,adduct=row.get('adduct',''),ionization_mode=row.get('ionization_mode',''),collision_energy=row.get('collision_energy_ev')))
   seen.add(s)
  except (ValueError,RuntimeError,TypeError):seen.add(s)
  if len(raw_queries)>=2000:break
 if len(raw_queries)>=2000:break
sample=list(raw_queries)
print('RAW_SAMPLE_READY',len(sample),flush=True)
candidates={int(i):np.r_[i,pools[int(i)]] for i in sample};np.savez_compressed(r/'comparison_candidates.npz',**{str(k):v for k,v in candidates.items()})
a=Scorer(r/'run',device='cuda:0');b=Scorer(r/'published',device='cuda:0')
# Cached fingerprints are exactly features.structure outputs: avoid repeated tautomer enumeration.
for i,s in enumerate(data.mol.smiles):a.cache[s]=b.cache[s]=np.asarray(data.fp[i])
rows=[];aa=[];bb=[]
for i,cs in candidates.items():
 ix,spectrum=raw_queries[i];spectra=[spectrum]
 smiles=data.mol.smiles.iloc[cs].tolist();sa=a.score_candidates(spectra,smiles);sb=b.score_candidates(spectra,smiles)
 assert np.isfinite(sa).all() and np.isfinite(sb).all()
 ra=1+int((sa[1:]>=sa[0]).sum());rb=1+int((sb[1:]>=sb[0]).sum())
 rows.append(dict(mol_idx=i,key=data.mol.key.iloc[i],spectrum_row=int(ix),rebuilt_rank=ra,published_rank=rb,rank1_agreement=int(sa.argmax()==sb.argmax()),spearman=float(spearmanr(sa,sb).statistic),rebuilt_mrr25=1/ra if ra<=25 else 0,published_mrr25=1/rb if rb<=25 else 0))
 aa.append(sa);bb.append(sb)
 if len(rows)%100==0:print('COMPARED',len(rows),time.monotonic()-start,flush=True)
df=pd.DataFrame(rows);df.to_csv(r/'comparison_queries.csv',index=False);av=np.concatenate(aa);bv=np.concatenate(bb)
np.savez_compressed(r/'comparison_scores.npz',rebuilt=np.stack(aa),published=np.stack(bb))
metrics=dict(queries=len(rows),scores=len(av),pearson=float(pearsonr(av,bv).statistic),spearman=float(spearmanr(av,bv).statistic),rank1_agreement=float(df.rank1_agreement.mean()),mean_within_query_spearman=float(df.spearman.mean()),median_within_query_spearman=float(df.spearman.median()),rebuilt_mrr25=float(df.rebuilt_mrr25.mean()),published_mrr25=float(df.published_mrr25.mean()),rebuilt_top1=float((df.rebuilt_rank==1).mean()),published_top1=float((df.published_rank==1).mean()),seconds=time.monotonic()-start)
(r/'comparison.json').write_text(json.dumps(metrics,indent=2));print(metrics);(r/'COMPARISON_DONE').touch()
