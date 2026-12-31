#!/usr/bin/env bash
#SBATCH --job-name=matryoshka_linprobe
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/slurm_linprobe_%j.log

# Frozen-backbone multi-scale linear probe (< 6-10 GiB/GPU). Uses generic `gpu:2`
# so Slurm schedules onto any 2 available `accel` GPUs (including rtx_3090) faster
# than pinning congested a100 nodes.
#
# Usage:
#   sbatch scripts/sbatch_eval_linear.sh <checkpoint.pth> <output_dir>

set -euo pipefail

CKPT_PATH="${1:?Usage: sbatch $0 <checkpoint.pth> <output_dir>}"
OUT_DIR="${2:?Usage: sbatch $0 <checkpoint.pth> <output_dir>}"
ARCH="${ARCH:-vit_small}"
if [[ "${ARCH}" == "vit_base" ]]; then
  SCALES=(48 96 192 384 768)
else
  SCALES=(64 128 256 384)
fi

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

torchrun --nproc_per_node=2 --master_port=$((29500 + (SLURM_JOB_ID % 1000))) eval_linear.py \
  --arch "${ARCH}" \
  --patch_size 16 \
  --scales "${SCALES[@]}" \
  --n_last_blocks 4 \
  --include_multi_block true \
  --checkpoint_key teacher \
  --epochs 100 \
  --lr 0.001 \
  --batch_size_per_gpu 128 \
  --num_workers 10 \
  --data_path "${DATA_ROOT}" \
  --pretrained_weights "${CKPT_PATH}" \
  --output_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/linear_train.log"
