#!/bin/bash
# One-time install for everything in this folder. Safe to run again.
# Creates one private Python environment in .venv and installs what is needed:
# numpy everywhere, plus mlx-lm on Apple Silicon Macs for the real-model tests.
# Nothing is installed outside this folder.
set -euo pipefail
cd "$(dirname "$0")"
chmod +x scripts/dev setup.sh 2>/dev/null || true

packages=(numpy)
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  packages+=(mlx-lm)
else
  echo "Not an Apple Silicon Mac: skipping mlx-lm. The prototype, secure join and hop test still work."
fi

# A command can exist and still not work: with pyenv, `uv` or `python3.12` may
# be a shim for a version that is not the active one. So every candidate is
# actually run before it is trusted.
UV=()
find_uv() {
  local c v
  for c in uv "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
    if "$c" --version >/dev/null 2>&1; then UV=("$c"); return 0; fi
  done
  if command -v pyenv >/dev/null 2>&1; then
    for v in $(pyenv versions --bare 2>/dev/null); do
      if PYENV_VERSION="$v" uv --version >/dev/null 2>&1; then UV=(env "PYENV_VERSION=$v" uv); return 0; fi
    done
  fi
  return 1
}

PYTHON_BIN=""
find_python() {
  local c v
  # 3.12 and 3.13 first: the newest Python is the most likely to lack packages.
  for c in python3.12 python3.13 python3.11 python3.10 python3.14 python3 \
           /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if "$c" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      PYTHON_BIN="$c"; return 0
    fi
  done
  if command -v pyenv >/dev/null 2>&1; then
    for v in $(pyenv versions --bare 2>/dev/null | sort -r); do
      c="$(PYENV_VERSION="$v" pyenv which python 2>/dev/null || true)"
      if [[ -n "$c" ]] && "$c" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        PYTHON_BIN="$c"; return 0
      fi
    done
  fi
  return 1
}

make_env_with_uv() {
  echo "Creating .venv with uv"
  rm -rf .venv
  "${UV[@]}" venv .venv --python 3.12 --quiet 2>/dev/null || "${UV[@]}" venv .venv --quiet || return 1
  "${UV[@]}" pip install --quiet --python .venv/bin/python --upgrade "${packages[@]}"
}

make_env_with_python() {
  echo "Creating .venv with $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
  rm -rf .venv
  "$PYTHON_BIN" -m venv .venv || return 1
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet --upgrade "${packages[@]}"
}

env_ok() {
  [[ -x .venv/bin/python ]] &&
    .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null
}

if env_ok; then
  echo "Updating the existing .venv"
  if find_uv; then
    "${UV[@]}" pip install --quiet --python .venv/bin/python --upgrade "${packages[@]}"
  else
    .venv/bin/python -m pip install --quiet --upgrade "${packages[@]}"
  fi
elif find_uv && make_env_with_uv; then
  :
elif find_python && make_env_with_python; then
  :
else
  echo
  echo "No working Python 3.10+ or uv was found (the Python that ships with macOS is older)."
  echo "The simplest fix is uv, a small tool that fetches a private Python for this folder."
  if [[ -t 0 ]]; then
    read -r -p "Download and install uv from astral.sh now? [y/N] " answer
  else
    answer="${GUMI_INSTALL_UV:-n}"
  fi
  if [[ "$answer" =~ ^[Yy] ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    find_uv && make_env_with_uv
  else
    echo "Install one of these, then run ./setup.sh again:"
    echo "  brew install uv            (or)   brew install python@3.12"
    exit 1
  fi
fi

echo
.venv/bin/python - <<'EOF'
import sys, importlib
print("Python", sys.version.split()[0])
for name in ("numpy", "mlx_lm"):
    try:
        m = importlib.import_module(name)
        print(f"  {name} {getattr(m, '__version__', '')}".rstrip())
    except Exception:
        if name == "mlx_lm":
            print("  mlx-lm not installed (real-model tests unavailable on this machine)")
        else:
            raise
EOF
echo
echo "Ready. Try:  scripts/dev demo      (a chain of processes surviving a kill)"
echo "             scripts/dev help      (every developer command)"
echo "             scripts/dev up        (gumi, with the code in this folder)"
