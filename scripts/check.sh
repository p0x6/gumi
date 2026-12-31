#!/bin/bash
# Checks for this machine. Run as: scripts/dev check [quick|chat|model|speed]
#   quick   no large download: installs, runs the tests, tries a tiny real model (default)
#   chat    real text through the tiny model, with a worker stopped mid-answer
#   model   fetches the large model if needed (about 23 GB, asks first) and compares its output split and whole
#   speed   times the large model whole and split; close other apps first
# The output is also saved in results/. Exits with 1 if any step failed.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
what="${1:-quick}"
case "$what" in quick|chat|model|speed) ;; *) sed -n '2,7p' "$0" | sed 's/^# *//'; exit 2 ;; esac
mkdir -p results
LOG="results/$what-$(date +%Y%m%d-%H%M%S).log"

run() {
  local failed=0
  step() { echo; echo "### $1"; shift; "$@" || { echo "### STEP FAILED (exit $?): $*"; failed=1; }; }
  echo "### $what check, started $(date)"
  step "this machine" scripts/dev info
  case "$what" in
    quick)
      step "setup" ./setup.sh
      step "tests" scripts/dev test
      step "demo: a worker is stopped mid-answer" scripts/dev demo
      step "a tiny real model" scripts/dev smoke ;;
    chat)
      step "setup" ./setup.sh
      step "text path, stand-in model" scripts/dev chat-selftest
      step "text path, tiny real model" scripts/dev chat-diagnose
      step "a worker is stopped mid-answer" scripts/dev chat-demo "Why is the sky blue? Answer in two sentences." --kill-after 10
      step "the same with every process enrolled" scripts/dev demo-secure
      step "owner guard readings" scripts/dev guard-selftest ;;
    model)
      echo; echo "### get the model"
      if scripts/dev get-model; then
        step "split output against whole output" scripts/dev slice-test
        step "cost of recovering" scripts/dev replay
        step "output fingerprint" scripts/dev hash
      else
        echo "### The model is not complete. Run this again to resume the download."; failed=1
      fi ;;
    speed)
      step "whole and split" scripts/dev slice-bench ;;
  esac
  echo; [[ $failed -eq 0 ]] && echo "### ALL STEPS PASSED" || echo "### SOMETHING FAILED: see above"
  return $failed
}
run 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "Saved to $LOG"
exit "$rc"
