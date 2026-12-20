#!/usr/bin/env bash
set -euo pipefail

# Base 4x A100 80GB multi-crop launcher for Matryoshka SSL (ViT-B/16, 100 epochs, 2G+10L).
# Matches Franca's exact 5-level nesting [d/16, d/8, d/4, d/2, d] = [48, 96, 192, 384, 768],
# with Memory Bank sizes [4096, 8192, 16384, 32768, 65536] and global_bs = 1024
# (batch_size_per_gpu=128 * 4 GPUs * gradient_accumulation=2).
# Peak LR = 1.875e-4 * (1024 / 256) = 7.5e-4 (matching MaSSL & Franca ViT-B schedules).
#
# Usage:
#   ./scripts/train_vitb_100ep_multicrop.sh /path/to/imagenet/train [extra main_matryoshka.py flags...]

DATA_PATH="${1:?Usage: $0 <path/to/imagenet/train> [extra args...]}"
shift

NPROC="${NPROC:-4}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT:-29500}" main_matryoshka.py \
  --arch vit_base \
  --patch_size 16 \
  --scales 48 96 192 384 768 \
  --memory_sizes 4096 8192 16384 32768 65536 \
  --partition_sizes 1024 2048 4096 8192 16384 \
  --bottleneck_dim 256 \
  --batch_size_per_gpu 128 \
  --gradient_accumulation 2 \
  --num_workers 10 \
  --local_crops_number 10 \
  --global_crops_scale 0.32 1.0 \
  --local_crops_scale 0.05 0.32 \
  --epochs 100 \
  --optimizer adamw \
  --lr 1.875e-4 \
  --min_lr 2e-6 \
  --warmup_epochs 10 \
  --weight_decay 0.04 \
  --weight_decay_end 0.4 \
  --momentum_teacher 0.996 \
  --drop_path_rate 0.1 \
  --use_bn_in_head false \
  --student_temp 0.1 \
  --warmup_teacher_temp 0.04 \
  --teacher_temp 0.07 \
  --warmup_teacher_temp_epochs 30 \
  --clip_grad 3.0 \
  --koleo_loss_weight 0.0 \
  --cross_memory_mode none \
  --print_freq 50 \
  --saveckp_freq 25 \
  --data_path "${DATA_PATH}" \
  "$@"
