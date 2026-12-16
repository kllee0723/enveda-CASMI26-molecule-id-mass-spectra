"""Detached build controller/watchdog: 60s polling, at most 3 restarts."""
import json,subprocess,time,resource
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
root=Path(__file__).resolve().parent
log=(root/'logs/build_watchdog.log').open('a',buffering=1)
for attempt in range(4):
 with (root/'logs/build.log').open('ab') as out:
  child=subprocess.Popen(['taskset','-c','8-9','/home/ri/Dev/CASMI/.venv479/bin/python','-B',str(root/'build_kt_spectra.py')],cwd=root,stdout=out,stderr=out)
  old=None;stalls=0
  while child.poll() is None:
   stat=Path(f'/proc/{child.pid}/stat').read_text().split();children=Path(f'/proc/{child.pid}/task/{child.pid}/children').read_text();cpu=stat[13:15]
   progress=(cpu,[(p.name,p.stat().st_size,p.stat().st_mtime) for p in (root/'rebuilt').iterdir()]);stalls=stalls+1 if progress==old else 0;old=progress
   log.write(json.dumps(dict(time=time.time(),pid=child.pid,cpu_ticks=cpu,rss_pages=stat[23],children=children,stalled_polls=stalls,attempt=attempt))+'\n')
   if stalls>=5:(root/'WATCHDOG_NEEDS_ATTENTION').write_text('Build stalled for five 60-second polls; live worker not duplicated.')
   time.sleep(60)
  if child.returncode==0:
   (root/'logs/BUILD_TERMINAL').write_text('success');log.write('success\n');break
  log.write(f'worker exited {child.returncode}; restart {attempt+1}\n')
else:(root/'WATCHDOG_NEEDS_ATTENTION').write_text('Build failed after three bounded recoveries.')
