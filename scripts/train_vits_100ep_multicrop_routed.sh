#!/usr/bin/env bash
set -euo pipefail

# Multi-crop 4x A100 Matryoshka Memory SSL with Coarse-to-Fine Memory Routing
# (ViT-S/16, 100 epochs, 2 global + 10 local crops, Scales [64, 128, 256, 384]).
# Each finer Scale zooms 2x deeper into the previous Scale's top-1024 coarse neighborhood:
#   Scale 128 -> top 1024 / 8192  (12.5%) of Scale 64
#   Scale 256 -> top 1024 / 16384 (6.25%) of Scale 128
#   Scale 384 -> top 1024 / 32768 (3.13%) of Scale 256
#
# Usage:
#   ./scripts/train_vits_100ep_multicrop_routed.sh /path/to/imagenet/train [extra flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/train_vits_100ep_multicrop.sh" "${DATA_PATH}" \
  --cross_memory_mode routed \
  --routed_topk 1024 \
  --cross_memory_weight 0.5 \
  --cross_memory_warmup_epochs 10 \
  "$@"
