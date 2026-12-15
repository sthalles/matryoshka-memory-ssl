#!/usr/bin/env bash
#SBATCH --job-name=matryoshka_active
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=2-12:00:00
#SBATCH --output=runs/vits16_100ep_multicrop_active/slurm_%j.log

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_multicrop_active"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vits_100ep_multicrop_active.sh "${DATA_ROOT}/train" \
  --output_dir "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/train.log"

./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
  --scales 32 64 128 256 384 \
  2>&1 | tee "${OUT_DIR}/knn_eval.log"
