#!/bin/bash
# Read-only task progress. Watchdog interval: 60 seconds.
ls -lh downloads/*part 2>/dev/null
tail -3 logs/watchdog.log
