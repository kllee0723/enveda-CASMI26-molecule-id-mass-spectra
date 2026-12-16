import os,time,json,pathlib,subprocess,signal,statistics
r=pathlib.Path.cwd();pid=int((r/'controller.pid').read_text());start=json.loads((r/'status.json').read_text())['time']-json.loads((r/'status.json').read_text())['elapsed'];last=None;stalled=0
# Fixed 60-second polling. Never restarts training: public checkpoints lack optimizer/RNG state.
def log(**kw):
 with (r/'watchdog.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),**kw))+'\n')
def owned():
 try:return b'runner.py' in pathlib.Path(f'/proc/{pid}/cmdline').read_bytes() and pathlib.Path(f'/proc/{pid}/cwd').resolve()==r
 except OSError:return False
while not (r/'STOP_HELPERS').exists():
 if (r/'TRAINING_DONE').exists():log(state='terminal_success');break
 if not owned():
  (r/'WATCHDOG_NEEDS_ATTENTION').write_text('Controller exited before terminal marker; no safe checkpoint restart.');log(state='dead_controller',recovery='none safe');break
 stat=pathlib.Path(f'/proc/{pid}/stat').read_text().split();cpu=sum(map(int,stat[13:15]))
 artifacts={str(p):[p.stat().st_size,p.stat().st_mtime] for p in [r/'training.log',r/'cache/peaks.bin',r/'run/refit_history.json',r/'status.json'] if p.exists()}
 gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
 util=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
 mem=next((int(x.split(',')[1]) for x in gpu.splitlines() if x.split(',')[0].strip()==str(pid)),0)
 progress=(cpu,str(artifacts));stalled=stalled+1 if progress==last else 0;last=progress
 children=pathlib.Path(f'/proc/{pid}/task/{pid}/children').read_text().strip()
 log(state='running',pid=pid,children=children,cpu_ticks=cpu,gpu_mib=mem,gpu_util=util,artifacts=artifacts,stalled_polls=stalled)
 freshest=max((x[1] for x in artifacts.values()),default=start)
 reason=None
 if mem*1048576>12_000_000_000:reason='GPU process memory exceeds 12 decimal GB'
 elif time.time()-start>10800:reason='three-hour wall-time cap'
 elif stalled>=10 or time.time()-freshest>600:reason='no CPU/artifact progress, or artifacts stale for 10 minutes'
 hp=r/'run/refit_history.json'
 if hp.exists():
  try:
   hist=json.loads(hp.read_text())
   if len(hist)>=5:
    projected=time.time()-start+(210-len(hist))*statistics.median(x['seconds'] for x in hist[-5:])
    log(state='projection',epochs=len(hist),projected_total_seconds=projected)
    if projected>10800:reason=f'projected runtime {projected:.1f}s exceeds three-hour cap after {len(hist)} epochs'
  except (ValueError,KeyError):pass
 if reason:
  (r/'WATCHDOG_NEEDS_ATTENTION').write_text(reason)
  if owned():os.kill(pid,signal.SIGTERM)
  log(state='stopped',recovery=reason);break
 time.sleep(60)
