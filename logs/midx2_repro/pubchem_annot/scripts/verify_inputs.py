from rebuild import *
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(16<<20),b''):h.update(b)
 return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
if __name__=='__main__':
 import ast
 for source in (R/'scripts').glob('*.py'): ast.parse(source.read_text(),filename=str(source))
 checks={}
 for line in (R/'raw/SHA256SUMS').read_text().splitlines():
  expected,name=line.split(maxsplit=1);p=R/'raw'/Path(name.strip().lstrip('*')).name;r=digest(p);r['expected_sha256']=expected
  if p.name=='SHA256SUMS':
   r['note']='Self-referential manifest entry cannot validate its final bytes; actual digest recorded without modifying input.'
  else:assert r['sha256']==expected,(p,r)
  checks[str(p)]=r;log('hashed self-referential manifest' if p.name=='SHA256SUMS' else 'verified',p.name)
 for p in D.glob('*.gz'):
  expected=json.loads(Path(str(p)+'.json').read_text());r=digest(p);assert r['sha256']==expected['sha256'] and r['bytes']==expected['bytes'];checks[str(p)]=dict(r,url=expected['url']);log('verified',p.name)
 for p in [SMI,SMI.parent/'CID-Mass.gz',LOT,NPA,POOL,C/'external_s3/scigantic-coconut/coconut-10-2026.parquet']:
  checks[str(p)]=digest(p);log('hashed',p.name)
 checks['tier_bins']={f.name:digest(f) for f in sorted((R.parent/'pubchem_tier/build/bins').glob('*.parquet'))}
 save(W/'verified_inputs.json',checks)
 import rdkit,pyarrow
 save(W/'versions.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,rdkit=rdkit.__version__,pyarrow=pyarrow.__version__,cpu_affinity=sorted(os.sched_getaffinity(0))))
 coco=C/'external_s3/scigantic-coconut/coconut-10-2026.parquet'
 save(W/'coconut_snapshot.json',dict(path=str(coco),schema=str(pq.read_schema(coco)),rows=pq.ParquetFile(coco).metadata.num_rows,use='Available full 10-2026 snapshot is recorded for provenance. The published NP bit uses COCONUT-derived pool membership, not this later full snapshot.'))
 scripts={}
 for name in ('build_pop.py','build_annot.py','build_delta.py','build_sources.py','make_source_groups.py','make_preview.py','pubchem_gap.py'):
  p=R/'scripts'/name;src=T/'scripts'/name;scripts[name]=dict(local=digest(p),published=digest(src),identical=p.read_bytes()==src.read_bytes())
 save(W/'published_script_checks.json',scripts)
