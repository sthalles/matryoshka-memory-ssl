#!/usr/bin/env bash
set -euo pipefail

# Active External Memory Matryoshka SSL (ViT-S/16, 100 epochs, 2 global + 10 local crops):
#   1. Progressive 4x Coarse-to-Fine Memory Routing:
#        Scale 128 -> top 1024 / 8192  (12.50%) of Scale 64
#        Scale 256 -> top  512 / 16384 ( 3.13%) of Scale 128
#        Scale 384 -> top  256 / 32768 ( 0.78%) of Scale 256
#   2. Scale-Dependent Memory-Graph Teacher Diffusion:
#        alpha: 0.0 -> 0.25 (15-ep warmup), k_s = [16, 12, 8, 4], raw FIFO enqueue
#
# Usage:
#   ./scripts/train_vits_100ep_multicrop_active.sh /path/to/imagenet/train [extra flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/train_vits_100ep_multicrop.sh" "${DATA_PATH}" \
  --cross_memory_mode routed \
  --routed_topk 1024 512 256 \
  --cross_memory_weight 0.75 \
  --cross_memory_warmup_epochs 10 \
  --teacher_diffusion_alpha 0.25 \
  --teacher_diffusion_ks 16 12 8 4 \
  --teacher_diffusion_temp 0.07 \
  --teacher_diffusion_warmup_epochs 15 \
  "$@"
