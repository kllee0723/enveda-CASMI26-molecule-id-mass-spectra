"""(12-03 user "改，下次提交起按新流程走") Smoke-then-submit-the-same-version: push the SMOKE build (its commit run executes the visible molecules end to
end), wait for the commit, download ONLY the log files (all of them, incl. sub-directory driver / HF logs; retried until the notebook log is there),
check them, check the day's quota and submit THAT version (no second push). The smoke switches (COMMIT_MODE='smoke', E2E_SMOKE, FAST_STOP=False)
only act when NOT in the scoring rerun, so the rerun of the smoke version = the rerun of the fast build (SUBMISSION.md rule 3b: confirm per builder).
Then polls every 10 min (rule 16).
  python ms2smiles/kaggle_smoke_submit.py NB_DIR SLUG "DESCRIPTION" [--expect=REGEX ...] [--tb_max=0] [--allow_failed=STR ...] [--cap_h=9.5]
                                          [--ver=N (already pushed: no push)] [--latest_log (with --ver = the latest run)] [--no_submit]
Checks (any miss -> STOP, nothing submitted): notebook log present; Traceback count (all logs) <= --tb_max; every line with FAILED / DEADLINE / RETRY (12-08 retry-once rule) / vLLM re-exec contains
one of --allow_failed; every --expect regex found in the concatenated logs (put model sha256s and the per-stage coverage lines here)."""
import csv, glob, io, os, re, subprocess, sys, time
KG = '/home/ri/Dev/CASMI/.venv/bin/kaggle'; COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
nb_dir, slug, desc = sys.argv[1:4]; opt = lambda k: [x.split('=', 1)[1] for x in sys.argv if x.startswith(f'--{k}=')]
EXP, ALLOW = opt('expect'), opt('allow_failed'); TBMAX = int((opt('tb_max') or ['0'])[0]); CAP = float((opt('cap_h') or ['9.5'])[0]); VER = (opt('ver') or [None])[0]
log = lambda *x: print(time.strftime('%m-%d %H:%M:%S'), *x, flush=True)
run = lambda cmd, t=300: subprocess.run(cmd, capture_output=True, text=True, timeout=t)
subs = lambda: list(csv.DictReader(io.StringIO(run([KG, 'competitions', 'submissions', '-c', COMP, '-v'], 120).stdout)))
if VER: ver = VER; log('no push: kernel v' + ver)
else:
    for i in range(36):   # retry on the 2-GPU-session limit / rate limits
        r = run([KG, 'kernels', 'push', '-p', nb_dir], 600); m = re.search(r'Kernel version (\d+) successfully pushed', r.stdout)
        log('push:', r.stdout.strip()[-200:], r.stderr.strip()[-200:])
        if m or not re.search(r'session|429|rate', r.stdout + r.stderr, re.I): break
        time.sleep(300)
    if not m: log('STOP: push failed'); sys.exit(1)
    ver = m.group(1)
end = time.time() + float((opt('queue_h') or ['6'])[0]) * 3600; st = ''   # (12-08) --queue_h: wait cap for the commit (Kaggle GPU queue ran > 6 h on 12-08)
while time.time() < end:
    st = run([KG, 'kernels', 'status', slug], 120).stdout
    if any(x in st for x in ('COMPLETE', 'ERROR', 'CANCEL')): break
    time.sleep(60)
log('commit v' + ver, st.strip())
if 'COMPLETE' not in st: log('STOP: commit not complete'); sys.exit(1)
od = f'{nb_dir}_out_v{ver}'; nbl = f'{od}/{slug.split("/")[-1]}.log'
for i in range(10):   # logs only (a full output download can be ~1 GB and came back without the notebook log on 12-03)
    os.makedirs(od, exist_ok=True); r = run([KG, 'kernels', 'output', slug if '--latest_log' in sys.argv else f'{slug}/{ver}', '-p', od, '--file-pattern', r'\.log$', '-o'], 900)   # (12-13) --latest_log: the versioned download returned nothing for UI-saved versions (ftu-ile v4); use only when --ver IS the latest run
    if os.path.exists(nbl): break
    log('notebook log not downloaded yet:', (r.stdout + r.stderr).strip()[-150:]); time.sleep(60)
if not os.path.exists(nbl): log('STOP: no notebook log', nbl); sys.exit(1)
import json
try: nbt = ''.join(x.get('data', '') for x in json.load(open(nbl)))
except Exception: nbt = open(nbl, errors='replace').read()
others = [f for f in glob.glob(f'{od}/**/*.log', recursive=True) if f != nbl]
txt = nbt + '\n' + '\n'.join(open(f, errors='replace').read() for f in others)
ntb = txt.count('Traceback'); bad = [l.strip()[:160] for l in txt.split('\n') if re.search(r'FAILED|DEADLINE|\bRETRY\b|memory-profiling race', l) and not any(a in l for a in ALLOW)]
miss = [e for e in EXP if not re.search(e, txt)]
log(f'smoke logs: notebook + {len(others)} others | Traceback {ntb} (max {TBMAX}) | FAILED/DEADLINE/RETRY not allowed {len(bad)} {bad[:3]} | missing {miss}')
if ntb > TBMAX or bad or miss: log('STOP: smoke check failed'); sys.exit(1)
if '--no_submit' in sys.argv: log(f'smoke checks passed; --no_submit (kernel v{ver})'); sys.exit(0)
import datetime as _dt   # (12-10 user "是jst9点") quota day = JST 09:00 -> 09:00; Kaggle 'date' is UTC. An empty / unparsable listing used to count as 0 used (printed 5 left on 12-10 08:33) -> retry, else STOP
_J = _dt.timezone(_dt.timedelta(hours=9)); _now = _dt.datetime.now(_J); _d0 = _now.replace(hour=9, minute=0, second=0, microsecond=0)
if _now < _d0: _d0 -= _dt.timedelta(days=1)
for _i in range(5):
    _rows = [x for x in subs() if x.get('date')]
    if _rows: break
    time.sleep(30)
if not _rows: log('STOP: submission list empty / unreadable, quota unknown'); sys.exit(1)
_used = [x['ref'] for x in _rows if _dt.datetime.fromisoformat(x['date'].split('.')[0]).replace(tzinfo=_dt.timezone.utc) >= _d0]
left = 5 - len(_used); log(f'submissions left (JST day from {_d0:%m-%d %H:%M}):', left, 'used', _used)
if left < 1: log('STOP: quota'); sys.exit(1)
r = run([KG, 'competitions', 'submit', '-c', COMP, '-k', slug, '-v', ver, '-f', 'submission.csv', '-m', desc], 600); log('submit:', r.stdout.strip()[-300:], r.stderr.strip()[-300:])
m = re.search(r'Submission ref: (\d+)', r.stdout)
if not m: log('STOP: submit failed'); sys.exit(1)
ref = m.group(1); log('submitted ref', ref, f'(kernel v{ver}, smoke version) -> polling every 10 min, cap {CAP} h')
end = time.time() + CAP * 3600
while time.time() < end:
    s = [x for x in subs() if x.get('ref') == ref]
    if s and ('COMPLETE' in s[0]['status'] or 'ERROR' in s[0]['status']): log('RESULT:', s[0]['status'], s[0].get('publicScore')); sys.exit(0)
    time.sleep(600)
log('poll cap reached')
