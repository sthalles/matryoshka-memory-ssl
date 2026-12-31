#!/usr/bin/env bash
set -euo pipefail

# Fast local guardrail check (no PyTorch required; runs in <1s).
# Wired into .git/hooks/pre-commit via scripts/install_hooks.sh.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/3] Python syntax check..."
python3 -c '
import pathlib, py_compile
files = [
    p for p in sorted(pathlib.Path(".").rglob("*.py"))
    if ".git" not in p.parts and "articles" not in p.parts
]
for p in files:
    py_compile.compile(str(p), doraise=True)
print(f"Compiled {len(files)} Python files.")
'

echo "[2/3] Shell syntax check..."
bash -n scripts/*.sh

echo "[3/3] Static CLI-flag, cluster-invariant, and PyTorch 2.6 checks..."
python3 scripts/check_repo.py
