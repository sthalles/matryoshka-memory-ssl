#!/usr/bin/env bash
#SBATCH --job-name=massl_vanilla
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-12:00:00
#SBATCH --output=runs/vits16_100ep_multicrop_vanilla/slurm_%j.log

# Controlled single-scale MaSSL baseline (ViT-S/16, 100 ep, 2G+10L, K=65536, N_b=16384)
# followed by Matryoshka k-NN across [32, 64, 128, 256, 384] for the Figure 1 naive-truncation curve.

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_multicrop_vanilla"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vits_100ep_multicrop.sh "${DATA_ROOT}/train" \
  --scales 384 \
  --memory_sizes 65536 \
  --partition_sizes 16384 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
  --scales 32 64 128 256 384 \
  2>&1 | tee -a "${OUT_DIR}/knn_eval.log"
