#!/usr/bin/env bash
set -euo pipefail

# Fast local guardrail check (no PyTorch required; runs in <1s).
# Wired into .git/hooks/pre-commit via scripts/install_hooks.sh.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/3] Python syntax check..."
python3 -m py_compile *.py models/*.py tests/*.py scripts/*.py

echo "[2/3] Shell syntax check..."
bash -n scripts/*.sh

echo "[3/3] Static CLI-flag, cluster-invariant, and PyTorch 2.6 checks..."
python3 scripts/check_repo.py
