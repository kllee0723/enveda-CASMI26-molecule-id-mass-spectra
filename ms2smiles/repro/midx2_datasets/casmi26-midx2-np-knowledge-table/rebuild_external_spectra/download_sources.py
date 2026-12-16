"""Fetch only manifest URLs, with no redirects. Durable per-file receipts and lock."""
import csv,fcntl,hashlib,json,os,resource,subprocess,time
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
ROOT=Path(__file__).resolve().parent
TARGET=ROOT.parents[1]/'public_backup/datasets/dmitriigluzdov__casmi26-natural-product-knowledge-table/external_reference_spectra'
def main():
 lock=(ROOT/'logs/download.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for r in csv.DictReader((TARGET/'DOWNLOADS.csv').open()):
  receipt=ROOT/'logs'/(r['file']+'.receipt.json')
  if receipt.exists():continue
  result=dict(r,attempt_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),client='curl (no redirects)')
  dest=ROOT/'downloads'/r['file'];part=dest.with_suffix(dest.suffix+'.part')
  response=subprocess.run(['curl','--fail','--silent','--show-error','--max-time','1800','--connect-timeout','20','--speed-limit','1','--speed-time','120','--output',str(part),'--write-out','%{http_code}',r['url']],capture_output=True,text=True)
  result['http_status']=response.stdout
  if response.returncode==0 and response.stdout=='200':
   part.replace(dest)
   with dest.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
   result.update(actual_sha256=h,actual_bytes=dest.stat().st_size,status='match' if h==r['sha256'] else ('expected_live_drift' if r['source'] in ('GNPS','MoNA') else 'immutable_mismatch'))
  else:result.update(status='unavailable',error=response.stderr or 'Non-200 response; redirects prohibited',partial_bytes=part.stat().st_size if part.exists() else 0)
  receipt.write_text(json.dumps(result,indent=2));print(r['file'],result['status'],flush=True)
if __name__=='__main__':main()
