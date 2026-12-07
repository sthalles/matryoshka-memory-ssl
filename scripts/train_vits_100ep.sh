#!/usr/bin/env bash
set -euo pipefail

# Interactive 4x A100 launch script for Matryoshka Memory SSL (ViT-S/16, 100 epochs, 2 views)
# Usage:
#   ./scripts/train_vits_100ep.sh /path/to/imagenet/train [extra main_matryoshka.py flags...]
#
# Example (enable multi-crop later):
#   ./scripts/train_vits_100ep.sh /path/to/imagenet/train \
#     --local_crops_number 10 --global_crops_scale 0.32 1.0 --local_crops_scale 0.05 0.32

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

NPROC="${NPROC:-4}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

torchrun --nproc_per_node="${NPROC}" main_matryoshka.py \
  --arch vit_small \
  --patch_size 16 \
  --scales 64 128 256 384 \
  --memory_sizes 4096 8192 16384 32768 \
  --partition_sizes 1024 2048 4096 8192 \
  --bottleneck_dim 256 \
  --batch_size_per_gpu 256 \
  --num_workers 10 \
  --local_crops_number 0 \
  --global_crops_scale 0.14 1.0 \
  --epochs 100 \
  --optimizer adamw \
  --lr 5e-4 \
  --min_lr 1e-6 \
  --warmup_epochs 10 \
  --weight_decay 0.04 \
  --weight_decay_end 0.4 \
  --momentum_teacher 0.992 \
  --drop_path_rate 0.1 \
  --use_bn_in_head false \
  --student_temp 0.1 \
  --warmup_teacher_temp 0.04 \
  --teacher_temp 0.07 \
  --warmup_teacher_temp_epochs 30 \
  --clip_grad 3.0 \
  --koleo_loss_weight 0.0 \
  --print_freq 50 \
  --saveckp_freq 25 \
  --data_path "${DATA_PATH}" \
  "$@"
