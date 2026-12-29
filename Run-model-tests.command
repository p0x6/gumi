#!/bin/bash
# Double-click this file in Finder AFTER Run-quick-check has passed.
# It downloads the real model (about 23 GB) the first time, so use a good
# connection and close heavy apps: the tests need roughly 25 GB of free memory.
cd "$(dirname "$0")" || exit 1
mkdir -p results
LOG="results/model-tests-$(date +%Y%m%d-%H%M%S).log"
step() { echo; echo "### $1"; shift; "$@" || echo "### STEP FAILED (exit $?): $*"; }
{
  echo "### started $(date)"
  step "info"                                   ./swarm info
  echo; echo "### get-model: download into this folder"
  if ./swarm get-model; then
    step "slice-test: real model as 2 and 3 slices" ./swarm slice-test
    step "replay: recovery cost"                  ./swarm replay
    step "hash: output fingerprint"               ./swarm hash
  else
    echo "### The download did not finish. Double-click this file again to resume it."
    echo "### (Keep the Mac awake: run  caffeinate -d  in another Terminal window.)"
  fi
  echo; echo "### finished $(date)"
} 2>&1 | tee "$LOG"
cp -R "$HOME/swarm-results/." results/ 2>/dev/null || true
echo
echo "Saved to $(pwd)/$LOG"
echo "You can close this window."
