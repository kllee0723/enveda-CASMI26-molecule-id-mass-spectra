"""Task-owned resumable downloads and independent 60-second watchdog."""
import os, sys, json, pathlib, subprocess, time, datetime, hashlib, fcntl
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
J=ROOT/'download_job';J.mkdir(exist_ok=True)
PYTHON='/home/ri/Dev/CASMI/.venv479/bin/python'
SOURCES=[('2026.03','19590880',239602156),('2026.11','24082491',249795019)]
def log(message):
 with (J/'status.log').open('a') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+message+'\n')
def alive(pid):
 try:
  p=pathlib.Path('/proc')/str(pid)
  return p.exists() and p.joinpath('stat').read_text().split()[2]!='Z'
 except (OSError,IndexError):return False
def controller():
 lock=(J/'controller.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return
 (J/'controller.pid').write_text(str(os.getpid()))
 def download(source):
  tag,record,size=source
  p=ROOT/'downloads'/f'MassBank-data-{tag}.zip'
  url=f'https://zenodo.org/api/records/{record}/files/MassBank/MassBank-data-{tag}.zip/content'
  for attempt in range(4):
   if p.exists() and p.stat().st_size==size:break
   log(f'download {tag} attempt {attempt+1}; resume durable partial file')
   with (J/f'{tag}.curl.log').open('a') as f:
    worker=subprocess.Popen(['curl','-L','--fail','-C','-','--connect-timeout','30','--max-time','1800','--speed-limit','1000','--speed-time','120','-o',str(p),url],stdout=f,stderr=f)
    (J/f'{tag}.worker.json').write_text(json.dumps({'pid':worker.pid,'controller':os.getpid(),'artifact':str(p)}))
    rc=worker.wait();log(f'{tag} worker exit {rc}')
  if not p.exists() or p.stat().st_size!=size:
   (J/'WATCHDOG_NEEDS_ATTENTION').write_text(f'incomplete {tag} after bounded download attempts');return
  digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
  entry=dict(file=str(p.relative_to(ROOT)),url=url,size=size,sha256=digest,download_date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  (J/f'{tag}.manifest.json').write_text(json.dumps(entry,indent=2));log(f'verified size and SHA256 {tag} {digest}')
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(download,SOURCES))
 if (J/'WATCHDOG_NEEDS_ATTENTION').exists():return
 (J/'SUCCESS').write_text('All downloads complete\n');log('terminal success')
def watchdog():
 # Fixed polling interval: 60 seconds. This is network/CPU work; no GPU is used.
 recoveries=0;last=None;stalled=0
 while not (J/'SUCCESS').exists():
  pid=int((J/'controller.pid').read_text()) if (J/'controller.pid').exists() else 0
  workers=[json.loads(p.read_text()).get('pid',0) for p in J.glob('*.worker.json')]
  wp=next((p for p in workers if alive(p)),0);sizes=[(ROOT/'downloads'/f'MassBank-data-{t}.zip').stat().st_size if (ROOT/'downloads'/f'MassBank-data-{t}.zip').exists() else 0 for t,_,_ in SOURCES]
  cpu=[]
  for p in [pid]+workers:
   try:cpu.append(pathlib.Path(f'/proc/{p}/stat').read_text().split()[13:15])
   except OSError:cpu.append([])
  state=(sizes,cpu);stalled=stalled+1 if state==last else 0;last=state
  log(f'watchdog controller={pid}:{alive(pid)} worker={wp}:{alive(wp)} bytes={sizes} cpu_ticks={cpu} stagnant_polls={stalled}; GPU not used')
  if (J/'WATCHDOG_NEEDS_ATTENTION').exists():log('attention marker detected');return
  if not alive(pid):
   if alive(wp):
    # TASK.md prohibits stopping other processes. Do not kill even an orphan;
    # avoid a duplicate and surface it for attention instead.
    (J/'WATCHDOG_NEEDS_ATTENTION').write_text('controller dead, worker alive; duplicate restart suppressed');return
   if recoveries>=3:
    (J/'WATCHDOG_NEEDS_ATTENTION').write_text('controller failed after 3 recoveries');return
   recoveries+=1;log(f'recovery {recoveries}: restart controller from partial downloads')
   with (J/'controller.log').open('a') as f:subprocess.Popen(['taskset','-c','10-11',PYTHON,'-B',str(ROOT/'download_job.py'),'controller'],stdout=f,stderr=f,start_new_session=True)
  elif stalled>=5:
   (J/'WATCHDOG_NEEDS_ATTENTION').write_text('no artifact or CPU progress for 5 polls; curl owns bounded timeout/retry');log('stalled download needs attention');return
  time.sleep(60)
 log('watchdog stopped at terminal success')
if __name__=='__main__':controller() if sys.argv[1]=='controller' else watchdog()
