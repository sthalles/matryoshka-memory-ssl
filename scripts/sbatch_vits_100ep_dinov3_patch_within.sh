#!/usr/bin/env bash
#SBATCH --job-name=vits_d3_p_within
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-00:00:00
#SBATCH --output=runs/vits16_100ep_dinov3_patch_within/slurm_%j.log

# DINOv3 + FSDP2 equivalent of our best 100-epoch ViT-S/16 model (vits_p_within).
# 4x A100 80GB, global_bs = 1024 (256/gpu * 4), 100 epochs (125,100 steps), 2G+10L crops.
# Automatically runs multi-Scale k-NN (8..384) at completion.
#
# Usage (from the Fox dinov3 worktree):
#   mkdir -p runs/vits16_100ep_dinov3_patch_within
#   sbatch scripts/sbatch_vits_100ep_dinov3_patch_within.sh [extra OmegaConf overrides...]

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS=1

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)
if [[ "${GPU_NAME}" != *"H200"* && "${GPU_NAME}" != *"H100"* ]]; then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
CONFIG_FILE="${REPO_DIR}/dinov3_mrl/configs/train/vits16_100ep_patch_within.yaml"
OUT_DIR="${REPO_DIR}/runs/vits16_100ep_dinov3_patch_within"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

NPROC="${SLURM_GPUS_ON_NODE:-4}"
GLOBAL_BS=1024
BS_PER_GPU=$((GLOBAL_BS / NPROC))
PORT_TRAIN=$((29500 + (SLURM_JOB_ID % 1000)))

echo "=== DINOv3 Matryoshka Training | GPU=${GPU_NAME} x ${NPROC} | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} ==="
echo "    Repo=${REPO_DIR} | Config=${CONFIG_FILE} | Out=${OUT_DIR}"

torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_TRAIN}" -m dinov3_mrl.train.train \
  --config-file "${CONFIG_FILE}" \
  --output-dir "${OUT_DIR}" \
  "train.dataset_path=ImageFolder:split=TRAIN:root=${DATA_ROOT}" \
  "train.batch_size_per_gpu=${BS_PER_GPU}" \
  "$@" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

FINAL_CKPT=$(find "${OUT_DIR}/eval" -name 'teacher_checkpoint.pth' -size +1M 2>/dev/null | sort -V | tail -n 1 || true)
if [[ -n "${FINAL_CKPT}" ]]; then
  PORT_KNN=$((30500 + (SLURM_JOB_ID % 1000)))
  echo "=== Post-Train Multi-Scale k-NN (8..384) on ${FINAL_CKPT} ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_KNN}" -m dinov3_mrl.eval.knn \
    "model.config_file=${OUT_DIR}/config.yaml" \
    "model.pretrained_weights=${FINAL_CKPT}" \
    "train.dataset=ImageFolder:split=TRAIN:root=${DATA_ROOT}" \
    "train.batch_size=256" \
    "train.num_workers=8" \
    "train.ks=[10,20,100,200]" \
    "eval.test_dataset=ImageFolder:split=VAL:root=${DATA_ROOT}" \
    "eval.num_workers=8" \
    "eval.scales=[8,16,32,64,128,256,384]" \
    "output_dir=${OUT_DIR}"
  cat "${OUT_DIR}/knn_eval.txt" || true
fi
