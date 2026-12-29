#!/bin/bash
# Double-click this file in Finder. It sends real text through a chain of
# worker processes using the tiny test model (already downloaded by the quick
# check), kills a worker mid-answer, and tries the owner guard's readings.
# It needs no large download and can run while the big model is downloading.
cd "$(dirname "$0")" || exit 1
mkdir -p results
LOG="results/chat-check-$(date +%Y%m%d-%H%M%S).log"
step() { echo; echo "### $1"; shift; "$@" || echo "### STEP FAILED (exit $?): $*"; }
{
  echo "### started $(date)"
  step "setup"                                   ./setup.sh
  step "self-check"                              ./swarm test
  step "chat-selftest: text path, stand-in model" ./swarm chat-selftest
  step "chat-diagnose: real-model path, step by step" ./swarm chat-diagnose
  step "chat: real text, kill a worker mid-answer" ./swarm chat-demo "Why is the sky blue? Answer in two sentences." --kill-after 10
  step "secure demo: every process enrolled"     ./swarm demo-secure
  step "guard-selftest: owner guard readings"    ./swarm guard-selftest
  echo; echo "### finished $(date)"
} 2>&1 | tee "$LOG"
cp -R "$HOME/swarm-results/." results/ 2>/dev/null || true
echo
echo "Saved to $(pwd)/$LOG"
echo "You can close this window."
