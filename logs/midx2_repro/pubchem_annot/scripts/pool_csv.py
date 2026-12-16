"""Published make_preview pool view plus build_sources title/source enrichment.
Legacy patent fields are retained explicitly because no patent input is available.
"""
from extend import *
from build_sources import GROUPS

def main():
 assert (W/'representative_agreement.json').exists()
 pm=pd.read_parquet(POOL);cid=np.load(T/'pool_cid.npy')
 lsid=np.load(O/'pool_lsid.npy').astype('float64');lpmid=np.load(O/'pool_lpmid.npy').astype('float64');bits=np.load(O/'pool_np.npy')
 old=pd.read_csv(T/'pool_popularity.csv',keep_default_na=False)
 df=pd.DataFrame({'pool_row':np.arange(len(pm)),'inchikey14':pm.key.to_numpy(),'pubchem_cid':np.where(cid>0,cid,-1),'smiles':pm.smiles.to_numpy(),'formula':pm.formula.to_numpy(),'monoisotopic_mass':np.round(pm.mass.to_numpy(),5),'log1p_substances':np.round(lsid,3),'log1p_pubmed':np.round(lpmid,3),'log1p_patents':old.log1p_patents,'pop':np.round(lsid+lpmid,3),'substances_approx':np.rint(np.expm1(lsid)).astype('int64'),'pubmed_approx':np.rint(np.expm1(lpmid)).astype('int64'),'patents_approx':old.patents_approx,'np_coconut':((bits&1)>0).astype('uint8'),'np_lotus':((bits&2)>0).astype('uint8'),'np_npatlas':((bits&4)>0).astype('uint8')})
 for k in ('src_mask','n_depositors','n_vendors','lmesh'):
  v=np.load(O/f'pool_{k}.npy');df['log1p_mesh' if k=='lmesh' else k]=v.astype('float32') if k=='lmesh' else v
 for g,bit in GROUPS.items():df['src_'+g]=((df.src_mask.to_numpy()&bit)>0).astype('uint8')
 needed=set(cid[cid>0]);titles={}
 with gzip.open(R/'raw/CID-Title.gz','rt',encoding='utf-8') as f:
  for line in f:
   c,title=line.rstrip('\n').split('\t',1);c=int(c)
   if c in needed:titles[c]=title
 df['compound_name']=pd.Series(cid).map(titles).fillna('');df=df[old.columns]
 df.to_csv(O/'pool_popularity.csv',index=False)
 save(W/'pool_csv_provenance.json',dict(rows=len(df),retained_columns=['log1p_patents','patents_approx'],retained_identifiers=['pubchem_cid (verified historical base representative)'],fresh_columns=[c for c in df if c not in ['log1p_patents','patents_approx']],note='Patent evidence cannot be independently rebuilt with the supplied inputs; the permitted FTP request failed at the proxy. The other columns are rebuilt from public inputs, verified base CIDs, and fresh annotation arrays.'))
 log('pool CSV complete',len(df))
if __name__=='__main__':main()
