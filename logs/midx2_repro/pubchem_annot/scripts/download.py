import subprocess,hashlib,json,time
from pathlib import Path
D=Path('downloads'); D.mkdir(exist_ok=True)
for rel in ['Literature/cid_literature.tsv.gz','Literature/literature_linked_to_cid.tsv.gz','Compound/Extras/CID-InChI-Key.gz']:
 url='https://ftp.ncbi.nlm.nih.gov/pubchem/'+rel; p=D/rel.split('/')[-1]
 if not p.exists():
  subprocess.run(['curl','-fL','--retry','5','--connect-timeout','30','--speed-time','120','--speed-limit','1024','-C','-','-o',str(p)+'.part',url],check=True)
  Path(str(p)+'.part').replace(p)
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16<<20),b''): h.update(b)
 (D/(p.name+'.json')).write_text(json.dumps(dict(url=url,bytes=p.stat().st_size,sha256=h.hexdigest(),retrieved=time.time()),indent=2))
 print(p,p.stat().st_size,h.hexdigest(),flush=True)
