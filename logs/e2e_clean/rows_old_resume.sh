#!/bin/bash
# (11-22 user "难例扫描完成后，接0.8B 旧模拟数据生成") wait for hardneg_now.sh, then move the paused rows_old processes to E-cores 14-23 (training / rank
# stages use 0-13) and SIGCONT them (exact PIDs from rows_old_paused.txt).
until grep -q "all done\|FAILED" /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/fpnet_oldsim_b/hardneg_now.out 2>/dev/null; do sleep 60; done
n=0; for p in $(cat /home/ri/Dev/CASMI/logs/e2e_clean/rows_old_paused.txt); do if kill -0 $p 2>/dev/null; then taskset -acp 14-23 $p >/dev/null 2>&1; kill -CONT $p && n=$((n+1)); fi; done
echo "$(date +%T) rows_old resumed: $n processes on cores 14-23"
