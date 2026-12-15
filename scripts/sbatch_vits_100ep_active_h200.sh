#!/usr/bin/env bash
#SBATCH --job-name=matryoshka_h200
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200_nvl:2
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/vits16_100ep_multicrop_active/slurm_%j.log

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vits16_100ep_multicrop_active"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

# 2x H200 NVL (141GB each) with batch_size_per_gpu=512 keeps exact global_batch_size=1024
NPROC=2 ./scripts/train_vits_100ep_multicrop_active.sh "${DATA_ROOT}/train" \
  --batch_size_per_gpu 512 \
  --num_workers 12 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

if [ -f "${OUT_DIR}/checkpoint0099.pth" ] && [ ! -f "${OUT_DIR}/knn_eval.txt" ]; then
  NPROC=2 ./scripts/eval_knn.sh "${DATA_ROOT}" "${OUT_DIR}/checkpoint0099.pth" \
    --batch_size_per_gpu 512 \
    --num_workers 12 \
    --scales 32 64 128 256 384 \
    2>&1 | tee -a "${OUT_DIR}/knn_eval.log"
fi
