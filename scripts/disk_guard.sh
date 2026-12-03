#!/bin/bash
# Kill the HF download PID if free space on / drops below MIN_GIB.
PID="$1"; MIN_GIB="${2:-10}"; LOG="${3:-/Users/vanch/models/Ming-Image-0.2-Design-Layer.diskguard.log}"
while kill -0 "$PID" 2>/dev/null; do
  AVAIL_KB=$(df -k / | awk 'NR==2{print $4}')
  if [ "$AVAIL_KB" -lt $((MIN_GIB*1024*1024)) ]; then
    echo "$(date) free ${AVAIL_KB}KB < ${MIN_GIB}GiB: killing $PID and children" >> "$LOG"; kill "$PID"; pkill -P "$PID"; pkill -f "hf download inclusionAI/Ming-Image-0.2-Design-Layer"; exit 1
  fi
  sleep 20
done
echo "$(date) download PID $PID exited; guard done" >> "$LOG"
