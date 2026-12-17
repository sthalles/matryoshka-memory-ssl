#!/usr/bin/env bash
#SBATCH --job-name=matryoshka_diff
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-12:00:00
#SBATCH --output=runs/vits16_100ep_multicrop_diffusion/slurm_%j.log

# 2x2 Ablation: Scale-Dependent Memory-Graph Teacher Diffusion ONLY (no Routing)
# Isolates Teacher Diffusion cleanly alongside Within-Only, Routing-Only, and Routing+Diffusion.

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_multicrop_diffusion"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vits_100ep_multicrop.sh "${DATA_ROOT}/train" \
  --cross_memory_mode none \
  --teacher_diffusion_alpha 0.25 \
  --teacher_diffusion_ks 16 12 8 4 \
  --teacher_diffusion_temp 0.07 \
  --teacher_diffusion_warmup_epochs 15 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
  --scales 32 64 128 256 384 \
  2>&1 | tee -a "${OUT_DIR}/knn_eval.log"
