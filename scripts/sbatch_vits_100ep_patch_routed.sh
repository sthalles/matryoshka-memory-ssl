#!/usr/bin/env bash
#SBATCH --job-name=vits_p_routed
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-12:00:00
#SBATCH --output=runs/vits16_100ep_patch_routed/slurm_%j.log

# Ablation C: Progressive [CLS] Routing + Compact Multi-Scale Patch Memory + Coarse-to-Fine Patch Routing
# 4x A100 80GB, global_bs = 1024 (256/gpu * 4), 100 epochs, 2G+10L multi-crop.
# Patch Memory Bank sizes: [2048, 2048, 4096, 8192], Patch Routing top-k: [256, 128, 64].

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_patch_routed"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vits_100ep_multicrop.sh "${DATA_ROOT}/train" \
  --cross_memory_mode routed \
  --routed_topk 1024 512 256 \
  --cross_memory_weight 0.75 \
  --cross_memory_warmup_epochs 10 \
  --patch_memory_weight 1.0 \
  --patch_memory_sizes 2048 2048 4096 8192 \
  --patch_partition_sizes 512 512 1024 2048 \
  --patch_enqueue_mode random \
  --patch_enqueue_per_image 1 \
  --patch_cross_memory_mode routed \
  --patch_routed_topk 256 128 64 \
  --patch_cross_memory_weight 0.5 \
  --patch_cross_memory_warmup_epochs 10 \
  --patch_mask_prob 0.5 \
  --patch_mask_ratio 0.1 0.5 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

if [[ -f "${OUT_DIR}/checkpoint0099.pth" ]]; then
  ./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
    --scales 8 16 32 64 128 256 384 \
    --output_file "${OUT_DIR}/knn_eval.txt"
fi
