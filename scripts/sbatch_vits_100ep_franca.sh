#!/usr/bin/env bash
#SBATCH --job-name=vits_franca
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-12:00:00
#SBATCH --output=runs/vits16_100ep_multicrop_franca/slurm_%j.log

# Controlled Franca-style Parametric Matryoshka Clustering baseline (ViT-S/16, 100ep, IN-1K)
# Uses Franca's exact copied MRLDINOHead + Sinkhorn-Knopp MRLDINOLoss (valeoai/Franca)
# with matched Scales [64, 128, 256, 384], 4x A100 80GB, global_bs = 1024.

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_multicrop_franca"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vits_100ep_multicrop.sh "${DATA_ROOT}/train" \
  --ssl_objective franca_mrl \
  --franca_n_prototypes 65536 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

if [[ -f "${OUT_DIR}/checkpoint0099.pth" ]]; then
  ./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
    --scales 8 16 32 64 128 256 384 \
    --output_file "${OUT_DIR}/knn_eval.txt"
fi
