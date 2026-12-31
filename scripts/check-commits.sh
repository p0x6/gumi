#!/bin/bash
# Checks that commit messages follow CONTRIBUTING.md.   scripts/check-commits.sh [range]   (default: main..HEAD)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
range="${1:-main..HEAD}"
kinds='feat|fix|refactor|perf|docs|test|chore'
list=$(git log --no-merges --format='%h %s' "$range") || exit 2
bad=0
while read -r id subject; do
  [[ -z "$id" ]] && continue
  if [[ ! "$subject" =~ ^($kinds)(\([a-z0-9-]+\))?!?:\ [^[:space:]] ]]; then
    echo "$id  no kind in front: $subject"; bad=1
  elif (( ${#subject} > 72 )); then
    echo "$id  ${#subject} characters, at most 72: $subject"; bad=1
  fi
done <<< "$list"
if (( bad )); then echo; echo "Write them as:  fix(node): reconnect after sleep   (see CONTRIBUTING.md)"; exit 1; fi
echo "Commit messages are fine."
