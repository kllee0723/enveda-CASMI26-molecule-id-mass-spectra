#!/usr/bin/env python3
"""Run one step: capture log, wall time, peak summed RSS of the process tree."""
import json
import os
import subprocess
import sys
import time


def tree_pids(root_pid):
    ppid = {}
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f'/proc/{pid}/stat', 'rb') as fh:
                data = fh.read()
            r = data.rfind(b')')
            fields = data[r + 2:].split()
            ppid[pid] = int(fields[1])
        except OSError:
            continue
    keep = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, parent in ppid.items():
            if parent in keep and pid not in keep:
                keep.add(pid)
                changed = True
    return keep


def rss_kb(pids):
    total = 0
    for pid in pids:
        try:
            with open(f'/proc/{pid}/status', 'rb') as fh:
                for line in fh:
                    if line.startswith(b'VmRSS:'):
                        total += int(line.split()[1])
                        break
        except OSError:
            pass
    return total


def pss_kb(pids):
    total = 0
    for pid in pids:
        try:
            with open(f'/proc/{pid}/smaps_rollup', 'rb') as fh:
                for line in fh:
                    if line.startswith(b'Pss:'):
                        total += int(line.split()[1])
                        break
        except OSError:
            pass
    return total


def main():
    args = sys.argv[1:]
    log_path = args[0]
    stats_path = args[1]
    command = args[2:]
    started = time.time()
    with open(log_path, 'wb') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        peak = 0
        peak_pss = 0
        while proc.poll() is None:
            pids = tree_pids(proc.pid)
            peak = max(peak, rss_kb(pids))
            peak_pss = max(peak_pss, pss_kb(pids))
            time.sleep(1.0)
        rc = proc.wait()
    elapsed = time.time() - started
    stats = {
        'command': command,
        'started': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(started)),
        'ended': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(started + elapsed)),
        'wall_seconds': round(elapsed, 1),
        'peak_tree_rss_gb': round(peak / 1024 / 1024, 2),
        'peak_tree_pss_gb': round(peak_pss / 1024 / 1024, 2),
        'return_code': rc,
    }
    with open(stats_path, 'w') as fh:
        json.dump(stats, fh, indent=2)
        fh.write('\n')
    print(json.dumps(stats))
    sys.exit(rc)


if __name__ == '__main__':
    main()
