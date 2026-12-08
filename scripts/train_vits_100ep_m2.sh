#!/usr/bin/env bash
set -euo pipefail

# Milestone 2: 4x A100 Matryoshka Memory SSL with Cross-Memory Consensus Loss
# Identical to Milestone 1 (ViT-S/16, 100 epochs, 2 views) plus Cross-Memory Loss.
# Usage:
#   ./scripts/train_vits_100ep_m2.sh /path/to/imagenet/train [extra main_matryoshka.py flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/train_vits_100ep.sh" "${DATA_PATH}" \
  --cross_memory_mode consensus \
  --cross_memory_weight 0.5 \
  --cross_memory_warmup_epochs 10 \
  "$@"
