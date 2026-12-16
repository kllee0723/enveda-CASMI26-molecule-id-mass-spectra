import csv,hashlib,json,subprocess,time,resource
from pathlib import Path
from download_sources import ROOT,TARGET
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
for r in csv.DictReader((TARGET/'DOWNLOADS.csv').open()):
 if r['source']!='GNPS':continue
 receipt=ROOT/'logs'/(r['file']+'.receipt.json');old=json.loads(receipt.read_text())
 if old['status']!='unavailable':continue
 dest=ROOT/'downloads'/r['file'];part=dest.with_suffix(dest.suffix+'.curl.part')
 result=subprocess.run(['curl','--fail','--silent','--show-error','--max-time','900','--connect-timeout','20','--output',str(part),'--write-out','%{http_code}',r['url']],capture_output=True,text=True)
 out=dict(r,attempt_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),previous_attempt=old,http_status=result.stdout,client='curl (no redirects)')
 if result.returncode==0:
  part.replace(dest)
  with dest.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  out.update(actual_sha256=h,actual_bytes=dest.stat().st_size,status='match' if h==r['sha256'] else 'expected_live_drift')
 else:out.update(status='unavailable',error=result.stderr)
 receipt.write_text(json.dumps(out,indent=2));print(r['file'],out['status'],flush=True)
