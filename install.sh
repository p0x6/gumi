#!/bin/bash
# Installs the `gumi` command for this user. Safe to run again. Remove with:  uv tool uninstall gumi
#   ./install.sh                 the newest version from GitHub
#   ./install.sh BRANCH_OR_TAG   that version, for example feat/optimizer
#   ./install.sh --from FOLDER   the code in a folder on this Mac
# It uses uv (https://docs.astral.sh/uv/), which fetches a private Python if needed. No sudo, and nothing
# outside your home folder.
set -euo pipefail
REPO="${GUMI_REPO:-ssh://git@github.com/p0x6/gumi.git}"      # https://github.com/p0x6/gumi.git once it is public
SOURCE="git+$REPO"
if [[ "${1:-}" == "--from" ]]; then SOURCE="$(cd "${2:?--from needs a folder}" && pwd)"
elif [[ -n "${1:-}" ]]; then SOURCE="$SOURCE@$1"; fi

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Note: Gumi runs models on Apple Silicon Macs only. Installing here is useful for testing."
fi

UV=""
for c in uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
  if "$c" --version >/dev/null 2>&1; then UV="$c"; break; fi        # (a pyenv shim can exist and not work)
done
if [[ -z "$UV" ]]; then
  echo "Gumi needs uv, a small tool that manages Python programs."
  answer="${GUMI_INSTALL_UV:-}"
  if [[ -z "$answer" && -t 0 ]]; then read -r -p "Download and install uv from astral.sh now? [y/N] " answer; fi
  if [[ ! "$answer" =~ ^[Yy] ]]; then echo "Install it (for example: brew install uv), then run this again."; exit 1; fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi

echo "Installing Gumi from $SOURCE"
"$UV" tool install --python 3.12 --force --reinstall-package gumi "$SOURCE"
BIN="$("$UV" tool dir --bin)"
"$BIN/gumi" --version
echo
if [[ "$(command -v gumi || true)" != "$BIN/gumi" ]]; then
  echo "One more step: your Terminal does not look in $BIN yet. Run this, then open a new window:"
  echo "    $UV tool update-shell"
  echo
fi
echo "First Mac:   gumi get-model, then gumi init, then gumi up"
echo "Other Macs:  gumi join (paste the invite), then gumi up"
