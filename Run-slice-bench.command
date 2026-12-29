#!/bin/bash
# Double-click this file in Finder. It times the large model unsliced and
# sliced several ways (about 5 minutes) to find where slicing costs time.
# For clean numbers, close memory-hungry apps first: each case needs about
# 23 GB free.
cd "$(dirname "$0")" || exit 1
mkdir -p results
LOG="results/slice-bench-$(date +%Y%m%d-%H%M%S).log"
{
  echo "### started $(date)"
  ./swarm info
  echo; echo "### slice-bench"
  ./swarm slice-bench || echo "### STEP FAILED (exit $?)"
  echo; echo "### finished $(date)"
} 2>&1 | tee "$LOG"
cp -R "$HOME/swarm-results/." results/ 2>/dev/null || true
echo
echo "Saved to $(pwd)/$LOG"
echo "You can close this window."
