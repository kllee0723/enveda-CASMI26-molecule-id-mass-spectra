import os,sys,time,json,subprocess,fcntl
from pathlib import Path
import psutil
R=Path(__file__).resolve().parent.parent; os.chdir(R)
f=open(R/'work/watchdog.lock','w')
try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit(0)
(R/'work/watchdog.pid').write_text(str(os.getpid()))
previous=None; changed=time.time(); retries=0
while not (R/'work/SUCCESS').exists():
 try:
  pid=int((R/'work/controller.pid').read_text()); parent=psutil.Process(pid)
  if str(R/'scripts/controller.py') not in ' '.join(parent.cmdline()) or parent.status()=='zombie': raise ProcessLookupError()
  ps=[parent]+parent.children(recursive=True); rss=sum(p.memory_info().rss for p in ps)
  cpu=sum(sum(p.cpu_times()[:2]) for p in ps); io=sum(p.io_counters().write_bytes+p.io_counters().read_bytes for p in ps)
  files=list((R/'logs').glob('*.log'))+list((R/'work').glob('*.done'))+list((R/'downloads').glob('*.part')) if (R/'downloads').exists() else list((R/'logs').glob('*.log'))
  artifacts=sum(p.stat().st_size for p in files); signature=(cpu,io,artifacts)
  if signature!=previous: previous=signature; changed=time.time()
  stage=json.loads((R/'work/current.json').read_text()) if (R/'work/current.json').exists() else {}
  rec=dict(time=time.time(),controller=pid,workers=[p.pid for p in ps[1:]],rss=rss,cpu_seconds=cpu,io_bytes=io,artifact_bytes=artifacts,stage=stage.get('stage'),idle_seconds=time.time()-changed,gpu='not used: CPU/IO pipeline')
  if rss>=23*1024**3 or time.time()-changed>1800:
   (R/'work/WATCHDOG_NEEDS_ATTENTION').write_text(json.dumps(rec)); rec['alert']='memory threshold or no CPU/IO/artifact progress for 30 minutes; no unsafe restart'
 except (ProcessLookupError,psutil.NoSuchProcess,FileNotFoundError):
  owned=[]
  for p in psutil.process_iter(['pid','cmdline','cwd']):
   try:
    if p.pid!=os.getpid() and p.info['cwd']==str(R) and any(str(R/'scripts') in s for s in p.info['cmdline'] or []): owned.append(p.pid)
   except psutil.Error: pass
  rec=dict(time=time.time(),dead_controller=True,remaining_owned=owned,retries=retries)
  if owned or retries>=2:
   (R/'work/WATCHDOG_NEEDS_ATTENTION').write_text(json.dumps(rec))
  else:
   retries+=1
   with open(R/'logs/controller.log','a') as out: subprocess.Popen(['taskset','-c','12-19',sys.executable,str(R/'scripts/controller.py')],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   rec['recovery']='restart controller from done markers; no live owned workers'
 with open(R/'logs/watchdog.jsonl','a') as out: out.write(json.dumps(rec)+'\n')
 time.sleep(60)
with open(R/'logs/watchdog.jsonl','a') as out: out.write(json.dumps(dict(time=time.time(),terminal='SUCCESS'))+'\n')
