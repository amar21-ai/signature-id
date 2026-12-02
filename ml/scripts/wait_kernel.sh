#!/usr/bin/env bash
# Wait until a Kaggle kernel reaches a final state. Network errors are ignored (retried).
# usage: wait_kernel.sh <owner/kernel-slug> [poll_seconds]
cd "$(dirname "$0")/../.."
while true; do
  s=$(.venv/Scripts/python -m kaggle kernels status "$1" 2>&1 | tail -1)
  case "$s" in
    *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%T) $s"; exit 0;;
  esac
  sleep "${2:-120}"
done
