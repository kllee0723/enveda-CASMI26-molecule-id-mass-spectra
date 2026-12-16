"""Independent watchdog: polls every 60s; bounded restart only after verified death.
Network jobs use CPU only, no accelerators or model servers. Monitors task-owned
controllers, their children, CPU ticks, RSS, and download artifacts. Three failed
recoveries require attention. Never terminates unrelated processes.
"""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
jobs={'download_sources.py':1318107,'retry_gnps.py':1319196}
recoveries={k:0 for k in jobs}; old=None; stalls=0
log=(ROOT/'logs/watchdog.log').open('a',buffering=1)
def note(x):log.write(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+json.dumps(x)+'\n')
def alive(pid,script):
 try:return script in Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\x00',' ') and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
 except OSError:return False
while True:
 if (ROOT/'logs/TASK_TERMINAL').exists():note({'terminal':True});break
 receipts=list((ROOT/'logs').glob('*.receipt.json'))
 sizes={p.name:p.stat().st_size for p in (ROOT/'downloads').iterdir()}
 progress=(sizes,len(receipts));stalls=stalls+1 if progress==old else 0;old=progress
 for script,pid in list(jobs.items()):
  if alive(pid,script):
   stat=Path(f'/proc/{pid}/stat').read_text().split();children=Path(f'/proc/{pid}/task/{pid}/children').read_text().strip();note({'script':script,'pid':pid,'cpu_ticks':stat[13:15],'rss_pages':stat[23],'children':children,'artifact_bytes':sum(sizes.values()),'stalled_polls':stalls})
   if stalls>=5:(ROOT/'WATCHDOG_NEEDS_ATTENTION').write_text('No artifact progress for five 60-second polls; live controllers will not be duplicated.\n')
  else:
   done=len(receipts)==24 if script=='download_sources.py' else all('previous_attempt' in json.loads(p.read_text()) or json.loads(p.read_text()).get('source')!='GNPS' for p in receipts)
   if done:continue
   if recoveries[script]>=3:
    (ROOT/'WATCHDOG_NEEDS_ATTENTION').write_text('Bounded recoveries exhausted: '+script);continue
   # Check every process to avoid starting a duplicate controller under a new PID.
   others=[int(p.name) for p in Path('/proc').iterdir() if p.name.isdigit() and alive(int(p.name),script)]
   if others:jobs[script]=others[0];continue
   f=(ROOT/'logs'/('recovery-'+script+'.log')).open('ab')
   child=subprocess.Popen(['taskset','-c','8-9','/home/ri/Dev/CASMI/.venv479/bin/python','-B',str(ROOT/script)],cwd=ROOT,stdout=f,stderr=f,start_new_session=True)
   jobs[script]=child.pid;recoveries[script]+=1;note({'recovery':script,'pid':child.pid,'attempt':recoveries[script]})
 time.sleep(60)
