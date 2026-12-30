#!/bin/bash
# Builds attest-helper (a command-line tool) and ad-hoc signs it.
#   attest/macos/attest-helper/build.sh
# UNTESTED ON A MAC: written on Linux, never compiled. The commands are from memory; any failure
# prints which step. Needs the Swift compiler and macOS SDK (Xcode or the command line tools).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/.build/release/attest-helper"

say() { printf '%s\n' "$*"; }
die() { printf '\nbuild.sh: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this builds a macOS tool, so it has to run on a Mac."
command -v swift >/dev/null 2>&1 || die "the 'swift' command was not found. Install Xcode (or run: xcode-select --install)."

say "Swift:  $(swift --version 2>&1 | head -n 1)"
say "Compiling (first time takes a minute)..."
LOG="$HERE/build-log.txt"
if ! swift build -c release --package-path "$HERE" 2>&1 | tee "$LOG"; then
  die "the compile failed. Full output in $LOG (send it back). See NOTES.md for likely fixes."
fi
[[ -x "$BIN" ]] || die "the compiler finished but $BIN is missing."

# App Attest needs the entitlement com.apple.developer.devicecheck.appattest-environment and a
# provisioning profile; a bare command-line tool cannot carry those, so the app-attest subcommand
# works only when this code is built INSIDE the signed Swarm.app (see HARDENING.md). The managed
# and capabilities subcommands work from the command-line tool.
#
# Ad-hoc signature: enough to run on the Mac that built it. A signed release signs with Developer
# ID and the App Attest entitlement (see ../../HARDENING.md and ../../../macapp/SIGNING.md).
ENT="$HERE/attest-helper.entitlements"
if [[ -f "$ENT" ]]; then
  codesign --force --options runtime --entitlements "$ENT" --sign - "$BIN" || die "codesign failed."
else
  codesign --force --options runtime --sign - "$BIN" || die "codesign failed."
fi
codesign --verify --strict "$BIN" || die "the signature did not verify."

say
say "Built:  $BIN"
say "Try:    $BIN capabilities"
say "        $BIN managed --challenge \$(python3 -c 'import secrets;print(secrets.token_hex(32))')"
