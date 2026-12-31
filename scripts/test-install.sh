#!/bin/bash
# Installs Gumi the way users do, into a throw-away folder, and runs two "Macs" with nothing but the installed
# command, from a folder that has nothing to do with this repository. Stand-in model; needs uv.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
pids=()
finish() { for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$T"; }
trap finish EXIT
fail() { echo "FAILED: $1"; for f in "$T"/*.log; do echo "--- $f"; tail -25 "$f"; done; exit 1; }

unset PYTHONPATH GUMI_HOME GUMI_MODELS GUMI_PYTHON
export UV_TOOL_DIR="$T/tools" UV_TOOL_BIN_DIR="$T/bin" GUMI_BIN="$T/bin/gumi" GUMI_RESULTS_DIR="$T/results"
"$ROOT/install.sh" --from "$ROOT" > "$T/install.log" 2>&1 || fail "install"
mkdir "$T/elsewhere"; cd "$T/elsewhere"
a() { GUMI_HOME="$T/a" "$GUMI_BIN" "$@"; }
b() { GUMI_HOME="$T/b" "$GUMI_BIN" "$@"; }
MODEL="${MODEL:-standin:vocab=512,hidden=64,layers=12,lb=100000000}"

a --version | grep -q '^gumi ' || fail "gumi --version"
[[ "$(a | head -1)" == usage:* ]] || fail "gumi without a command prints help"
a info > info.log || fail "gumi info"
grep -q "a clone" info.log && fail "the installed gumi thinks it is a clone"
if find "$T/tools" -name testnet.py | grep -q .; then fail "test code was installed"; fi

a init --name mac-a --model "$MODEL" --port 17700 --enrol-port 17701 > "$T/init.log" 2>&1 || fail "init"
# (exec: the process id must be gumi's own, not that of a shell around it)
GUMI_HOME="$T/a" bash -c 'exec "$GUMI_BIN" up --no-guard --budget-gb 1 --api-port 18080 --control-port 18377' > "$T/up-a.log" 2>&1 & pids+=($!)
sleep 4
b join "$(a invite --bare)" --name mac-b --port 17710 > "$T/join.log" 2>&1 || fail "join"
GUMI_HOME="$T/b" bash -c 'exec "$GUMI_BIN" up --no-guard --budget-gb 1 --control-port 18378' > "$T/up-b.log" 2>&1 & pids+=($!)
answer=""
for _ in $(seq 40); do
  sleep 1.5
  answer="$(a chat "Hello from an installed copy" --max-tokens 12 2> "$T/chat.log" | tr -d '\0' || true)"
  [[ -n "$answer" ]] && break
done
[[ -n "$answer" ]] || fail "chat"
a status > "$T/status.log" 2>&1 || fail "status"
grep -qE "Serving:.*mac-a.*mac-b|Serving:.*mac-b.*mac-a" "$T/status.log" || fail "the model is not split over both Macs"
a reset --yes > "$T/reset.log" 2>&1 && fail "reset must refuse while gumi runs"
kill "${pids[@]}"
for _ in $(seq 40); do a reset --yes > "$T/reset.log" 2>&1 && break; sleep 0.5; done
[[ ! -e "$T/a/node.json" ]] || fail "reset"
echo "PASSED: installed, two Macs joined and answered, stopped, reset"
