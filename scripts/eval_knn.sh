#!/usr/bin/env bash
set -euo pipefail

# Interactive 4x A100 Matryoshka k-NN evaluation script on ImageNet-1K
# Usage:
#   ./scripts/eval_knn.sh /path/to/imagenet /path/to/checkpoint.pth [extra eval_knn.py flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet> <path/to/checkpoint.pth> [extra args...]}"
CKPT_PATH="${2:?Usage: $0 <path/to/imagenet> <path/to/checkpoint.pth> [extra args...]}"
shift 2

NPROC="${NPROC:-4}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

torchrun --nproc_per_node="${NPROC}" eval_knn.py \
  --arch vit_small \
  --patch_size 16 \
  --checkpoint_key teacher \
  --scales 64 128 256 384 \
  --nb_knn 10 20 100 200 \
  --batch_size_per_gpu 256 \
  --num_workers 10 \
  --data_path "${DATA_PATH}" \
  --pretrained_weights "${CKPT_PATH}" \
  "$@"
