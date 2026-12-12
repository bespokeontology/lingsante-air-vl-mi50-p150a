#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Heartbeat-reset :3081 session watcher: resets idle timeout on every 600ms flash-progress
# SSE event or JSONL event advance rather than enforcing a fixed wall-clock prefill cutoff.
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <session_jsonl_or_zstd_path> [idle_timeout_sec=300] [prev_turn_ends=0]" >&2
  exit 2
fi

SFILE="$1"
IDLE_LIMIT="${2:-300}"
PREV_ENDS="${3:-0}"
LAST_EVENTS=0
LAST_ACTIVE=$(date +%s)

while true; do
  NOW=$(date +%s)
  EVENTS=0
  ENDS=0
  if [ -f "$SFILE" ]; then
    case "$SFILE" in
      *.zstd)
        EVENTS=$(zstdcat "$SFILE" 2>/dev/null | wc -l || echo 0)
        ENDS=$(zstdcat "$SFILE" 2>/dev/null | grep -c '"type":"turn/end"' || true)
        ;;
      *)
        EVENTS=$(wc -l < "$SFILE" 2>/dev/null || echo 0)
        ENDS=$(grep -c '"type":"turn/end"' "$SFILE" 2>/dev/null || true)
        ;;
    esac
  fi
  if [ "$EVENTS" -gt "$LAST_EVENTS" ]; then
    LAST_EVENTS="$EVENTS"
    LAST_ACTIVE="$NOW"
  fi
  if [ "$ENDS" -gt "$PREV_ENDS" ]; then
    echo "[WATCH-3081] turn/end observed (events=$EVENTS turn_ends=$ENDS)"
    exit 0
  fi
  IDLE=$((NOW - LAST_ACTIVE))
  if [ "$IDLE" -ge "$IDLE_LIMIT" ]; then
    echo "[WATCH-3081] Idle timeout exceeded (${IDLE}s >= ${IDLE_LIMIT}s with 0 new SSE/flash-progress events)" >&2
    exit 1
  fi
  sleep 5
done
