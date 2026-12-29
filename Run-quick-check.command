#!/bin/bash
# Double-click this file in Finder. It runs every check that needs no large
# download and saves the output in the results folder next to it.
# It installs a private Python environment in this folder and a test model of
# a few hundred MB. Nothing is installed outside this folder except the model
# cache (~/.cache/huggingface).
cd "$(dirname "$0")" || exit 1
mkdir -p results
LOG="results/quick-check-$(date +%Y%m%d-%H%M%S).log"
step() { echo; echo "### $1"; shift; "$@" || echo "### STEP FAILED (exit $?): $*"; }
{
  echo "### started $(date)"
  step "info"                         ./swarm info
  step "signals-history"              ./swarm signals-history
  step "setup"                        ./setup.sh
  step "self-check"                   ./swarm test
  step "demo: kill a worker mid-answer" ./swarm demo
  step "smoke: tiny real model on MLX" ./swarm smoke
  echo; echo "### finished $(date)"
} 2>&1 | tee "$LOG"
cp -R "$HOME/swarm-results/." results/ 2>/dev/null || true
echo
echo "Saved to $(pwd)/$LOG"
echo "You can close this window."
