#!/usr/bin/env bash
set -euo pipefail

# Multi-crop 4x A100 Matryoshka Memory SSL (ViT-S/16, 100 epochs, 2 global + 10 local crops)
# Directly comparable to MaSSL's published 100-epoch ViT-S/16 benchmark (71.9-72.7% k-NN):
# top Scale 384 uses MaSSL's exact optimal Memory Bank (K=65536, partition_size=16384),
# scaling down proportionally across [64, 128, 256, 384] with 4 Memory Blocks per Scale.
#
# Usage:
#   ./scripts/train_vits_100ep_multicrop.sh /path/to/imagenet/train [extra main_matryoshka.py flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/train_vits_100ep.sh" "${DATA_PATH}" \
  --memory_sizes 8192 16384 32768 65536 \
  --partition_sizes 2048 4096 8192 16384 \
  --local_crops_number 10 \
  --global_crops_scale 0.32 1.0 \
  --local_crops_scale 0.05 0.32 \
  --cross_memory_mode none \
  "$@"
