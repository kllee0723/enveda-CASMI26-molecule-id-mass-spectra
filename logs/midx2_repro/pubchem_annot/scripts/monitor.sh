#!/bin/bash
# Read-only snapshot; called by the active foreground agent, not a daemon.
set -eu
ps -eo pid,ppid,rss,pcpu,etime,args | awk '/python/ && /scripts\/rebuild.py|scripts\/extend.py|scripts\/build_sources.py|scripts\/supplements.py|spawn_main/ && !/awk/' >> logs/resource_snapshots.log
date -Is >> logs/resource_snapshots.log
tail -2 logs/structures.log
