#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
repo="sotam2369/nesy-stop-go"
gh_bin="${GH_BIN:-gh}"
login="$($gh_bin api user --jq .login)"
if [ "$login" != "sotam2369" ]; then
  echo "Sign in as sotam2369 before publishing." >&2
  exit 1
fi
if [ -n "$(git -C "$root" status --porcelain)" ]; then
  echo "Review and commit local changes before publishing." >&2
  exit 1
fi
if "$gh_bin" repo view "$repo" --json isPrivate --jq .isPrivate > /tmp/nesy-repository-privacy.txt 2>/dev/null; then
  if [ "$(cat /tmp/nesy-repository-privacy.txt)" != "true" ]; then
    echo "Refusing to push: destination is not private." >&2
    exit 1
  fi
  if ! git -C "$root" remote get-url origin >/dev/null 2>&1; then
    git -C "$root" remote add origin "https://github.com/$repo.git"
  fi
  actual="$(git -C "$root" remote get-url origin)"
  if [ "$actual" != "https://github.com/$repo.git" ]; then
    echo "Review the existing origin URL before publishing." >&2
    exit 1
  fi
  git -C "$root" push -u origin main
else
  "$gh_bin" repo create "$repo" --private --source "$root" --remote origin --push
fi
"$gh_bin" repo view "$repo" --json nameWithOwner,isPrivate,url
