"""(11-22) Contract steps for one approved submission: push the notebook dir (fast commit), wait for the commit, download its log, check
Traceback 0 + 'fast commit' + every --expect string, check the day's quota (UTC day), submit (-k/-v/-f submission.csv/-m), then poll the
submission every 10 min until scored (rule 16, cap --cap_h). Any failed check stops before submitting.
  python ms2smiles/kaggle_commit_submit.py NB_DIR SLUG "DESCRIPTION" [--expect=STR ...] [--cap_h=8] [--no_submit]"""
import csv, glob, io, os, re, subprocess, sys, time
KG = '/home/ri/Dev/CASMI/.venv/bin/kaggle'; COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
nb_dir, slug, desc = sys.argv[1:4]; EXP = [x.split('=', 1)[1] for x in sys.argv if x.startswith('--expect=')]
CAP = float(next((x.split('=')[1] for x in sys.argv if x.startswith('--cap_h=')), '8'))
log = lambda *x: print(time.strftime('%m-%d %H:%M:%S'), *x, flush=True)
run = lambda cmd, t=300: subprocess.run(cmd, capture_output=True, text=True, timeout=t)
subs = lambda: list(csv.DictReader(io.StringIO(run([KG, 'competitions', 'submissions', '-c', COMP, '-v'], 120).stdout)))
VER = next((x.split('=')[1] for x in sys.argv if x.startswith('--ver=')), None)
if VER and os.environ.get('WAIT_STATUS') == '1':   # (11-23) already pushed version that IS the kernel's latest: wait on 'kernels status' (no push), cap --cap_h
    ver = VER; log('no push: waiting for the status of kernel v' + ver + ' (latest version)'); end = time.time() + CAP * 3600; st = ''
    while time.time() < end:
        time.sleep(300); st = run([KG, 'kernels', 'status', slug], 120).stdout
        if any(x in st for x in ('COMPLETE', 'ERROR', 'CANCEL')): break
    log('commit v' + ver, st.strip())
    if 'COMPLETE' not in st: log('STOP: commit not complete'); sys.exit(1)
elif VER:   # (11-22) an already pushed version that is still queued while a LATER version was cancelled on the page: 'kernels status' only reports the
    #       latest version (CANCEL), so wait until the downloaded output log is that version's fast-commit log ('fast commit', not 'commit smoke')
    ver = VER; log('no push: waiting for the output of already pushed kernel v' + ver); end = time.time() + CAP * 3600; ok = False
    while time.time() < end:
        od = f'{nb_dir}_out_v{ver}'; os.makedirs(od, exist_ok=True); [os.remove(f) for f in glob.glob(f'{od}/*.log')]
        run([KG, 'kernels', 'output', slug, '-p', od, '--file-pattern', r'.*\.log$'], 900); L = glob.glob(f'{od}/*.log')
        t = open(L[0], errors='replace').read() if L else ''
        if 'fast commit' in t and 'commit smoke' not in t: ok = True; break
        time.sleep(300)
    log('commit v' + ver, 'fast-commit log found' if ok else 'not found before the cap')
    if not ok: log('STOP: commit not complete'); sys.exit(1)
else:
    r = run([KG, 'kernels', 'push', '-p', nb_dir], 600); log('push:', r.stdout.strip()[-200:], r.stderr.strip()[-200:])
    m = re.search(r'Kernel version (\d+) successfully pushed', r.stdout)
    if not m: log('STOP: push failed'); sys.exit(1)
    ver = m.group(1); end = time.time() + 5 * 3600; st = ''
    while time.time() < end:
        time.sleep(120); st = run([KG, 'kernels', 'status', slug], 120).stdout
        if any(x in st for x in ('COMPLETE', 'ERROR', 'CANCEL')): break
    log('commit v' + ver, st.strip())
    if 'COMPLETE' not in st: log('STOP: commit not complete'); sys.exit(1)
od = f'{nb_dir}_out_v{ver}'; os.makedirs(od, exist_ok=True); run([KG, 'kernels', 'output', slug, '-p', od, '--file-pattern', r'.*\.log$'], 900)
L = sorted(glob.glob(f'{od}/*.log'), key=os.path.getmtime); txt = open(L[-1], errors='replace').read() if L else ''
miss = [e for e in EXP if e not in txt]; ntb = txt.count('Traceback')
log(f'log {L[-1] if L else None}: Traceback {ntb}, fast commit {"fast commit" in txt}, missing expected {miss}')
if not L or ntb or 'fast commit' not in txt or miss: log('STOP: commit log check failed'); sys.exit(1)
if '--no_submit' in sys.argv: log('commit checks passed; --no_submit -> stop before submitting (kernel v' + ver + ')'); sys.exit(0)   # (11-22)
left = 5 - sum(1 for x in subs() if x.get('date', '') >= time.strftime('%Y-%m-%d', time.gmtime())); log('submissions left (UTC day):', left)
if left < 1: log('STOP: quota'); sys.exit(1)
r = run([KG, 'competitions', 'submit', '-c', COMP, '-k', slug, '-v', ver, '-f', 'submission.csv', '-m', desc], 600); log('submit:', r.stdout.strip()[-300:], r.stderr.strip()[-300:])
m = re.search(r'Submission ref: (\d+)', r.stdout)
if not m: log('STOP: submit failed'); sys.exit(1)
ref = m.group(1); log('submitted ref', ref, f'(kernel v{ver}) -> polling every 10 min, cap {CAP} h')
end = time.time() + CAP * 3600
while time.time() < end:
    s = [x for x in subs() if x.get('ref') == ref]
    if s and ('COMPLETE' in s[0]['status'] or 'ERROR' in s[0]['status']): log('RESULT:', s[0]['status'], s[0].get('publicScore')); sys.exit(0)
    time.sleep(600)
log('poll cap reached')
