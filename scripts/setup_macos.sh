#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if command -v python3.11 >/dev/null 2>&1; then
  PYTHON="$(command -v python3.11)"
elif command -v brew >/dev/null 2>&1; then
  echo "Python 3.11 not found; installing it with Homebrew..."
  brew install python@3.11
  BREW_PREFIX="$(brew --prefix python@3.11)"
  PYTHON="$BREW_PREFIX/bin/python3.11"
else
  echo "Python 3.11 is required. Install it, then rerun this script." >&2
  exit 1
fi

"$PYTHON" -m venv .venv
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -e .

for file in concepts.pt curb.pt detector.pt resnet18.pt manifest.json; do
  if [[ ! -f "$ROOT/weights/$file" ]]; then
    echo "Missing required checkpoint: weights/$file" >&2
    exit 1
  fi
done

echo
echo "Setup complete. Start the camera with:"
echo "  .venv/bin/nesy-stop-go --source 0 --weights weights --show"
