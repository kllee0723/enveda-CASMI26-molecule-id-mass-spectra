import os,sys,time,json,subprocess,fcntl
from pathlib import Path
R=Path(__file__).resolve().parent.parent; os.chdir(R)
lock=open(R/'work/controller.lock','w')
try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit(0)
(R/'work/controller.pid').write_text(str(os.getpid()))
while True:
 plan=json.loads((R/'work/plan.json').read_text())
 for name,cmd in plan['stages']:
  mark=R/'work'/f'{name}.done'
  if mark.exists(): continue
  (R/'work/current.json').write_text(json.dumps(dict(stage=name,started=time.time(),cmd=cmd)))
  print(time.ctime(),'START',name,flush=True)
  with open(R/'logs'/f'{name}.log','a') as f:
   p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT); rc=p.wait()
  if rc: print('FAILED',name,rc,flush=True); sys.exit(rc)
  mark.write_text(str(time.time())); print(time.ctime(),'DONE',name,flush=True)
 if plan.get('sealed'):
  (R/'work/SUCCESS').write_text(str(time.time())); break
 time.sleep(10)
