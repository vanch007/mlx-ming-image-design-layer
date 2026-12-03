#!/bin/bash
# Resilient weight download: re-runs `hf download` (which skips finished files and resumes partials)
# until it exits cleanly, with longer HTTP timeouts. Usage: download_weights.sh [dest] [log]
DEST="${1:-/Users/vanch/models/Ming-Image-0.2-Design-Layer}"
LOG="${2:-/Users/vanch/models/Ming-Image-0.2-Design-Layer.download.log}"
export HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60
for attempt in $(seq 1 50); do
  echo "=== $(date '+%F %T %z') attempt $attempt" >> "$LOG"
  if hf download inclusionAI/Ming-Image-0.2-Design-Layer --local-dir "$DEST" >> "$LOG" 2>&1; then
    echo "=== $(date '+%F %T %z') DOWNLOAD COMPLETE" >> "$LOG"; exit 0
  fi
  sleep 15
done
echo "=== $(date '+%F %T %z') giving up after 50 attempts" >> "$LOG"; exit 1
