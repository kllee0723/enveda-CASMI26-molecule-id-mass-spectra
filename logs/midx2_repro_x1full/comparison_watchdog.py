import os,time,json,pathlib,subprocess,signal
r=pathlib.Path.cwd();pid=int((r/'comparison.pid').read_text());start=time.time();last=None;stalled=0
# Fixed 60-second polling. Never restarts training: public checkpoints lack optimizer/RNG state.
def log(**kw):
 with (r/'comparison_watchdog.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),**kw))+'\n')
def owned():
 try:return b'compare.py' in pathlib.Path(f'/proc/{pid}/cmdline').read_bytes()
 except OSError:return False
while not (r/'STOP_HELPERS').exists():
 if (r/'COMPARISON_DONE').exists():log(state='terminal_success');break
 if not owned():
  (r/'WATCHDOG_NEEDS_ATTENTION').write_text('Controller exited before terminal marker; no safe checkpoint restart.');log(state='dead_controller',recovery='none safe');break
 stat=pathlib.Path(f'/proc/{pid}/stat').read_text().split();cpu=sum(map(int,stat[13:15]))
 artifacts={str(p):[p.stat().st_size,p.stat().st_mtime] for p in [r/'comparison.log',r/'comparison_candidates.npz',r/'comparison.json'] if p.exists()}
 gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
 util=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
 mem=next((int(x.split(',')[1]) for x in gpu.splitlines() if x.split(',')[0].strip()==str(pid)),0)
 progress=(cpu,str(artifacts));stalled=stalled+1 if progress==last else 0;last=progress
 children=pathlib.Path(f'/proc/{pid}/task/{pid}/children').read_text().strip()
 log(state='running',pid=pid,children=children,cpu_ticks=cpu,gpu_mib=mem,gpu_util=util,artifacts=artifacts,stalled_polls=stalled)
 if mem*1048576>12_000_000_000 or time.time()-start>10800 or stalled>=10:
  reason='memory/time/stall limit';(r/'WATCHDOG_NEEDS_ATTENTION').write_text(reason)
  if owned():os.kill(pid,signal.SIGTERM)
  log(state='stopped',recovery=reason);break
 time.sleep(60)
