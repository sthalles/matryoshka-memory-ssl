#!/usr/bin/env bash
#SBATCH --job-name=vitb_franca
#SBATCH --account=ec35
#SBATCH --partition=accel_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100_80:4
#SBATCH --time=6-00:00:00
#SBATCH --output=runs/vitb16_100ep_multicrop_franca/slurm_%j.log

# Controlled Franca-style Parametric Matryoshka Clustering baseline on ViT-B/16 (100ep, IN-1K)
# Uses Franca's exact copied MRLDINOHead + Sinkhorn-Knopp MRLDINOLoss (valeoai/Franca)
# with matched 5-Scale nesting [48, 96, 192, 384, 768] and prototype counts [4096..65536].

set -euo pipefail

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
DATA_ROOT="/fp/projects01/ec35/data/IN2012"
OUT_DIR="runs/vitb16_100ep_multicrop_franca"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

./scripts/train_vitb_100ep_multicrop.sh "${DATA_ROOT}/train" \
  --ssl_objective franca_mrl \
  --franca_n_prototypes 65536 \
  --output_dir "${OUT_DIR}" \
  --resume_from_dir "${OUT_DIR}" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

if [[ -f "${OUT_DIR}/checkpoint0099.pth" ]]; then
  echo "=== Running post-training multi-Scale k-NN (ViT-B/16 Franca baseline) ==="
  torchrun --nproc_per_node=4 --master_port=$((29500 + (SLURM_JOB_ID % 1000))) eval_knn.py \
    --arch vit_base \
    --patch_size 16 \
    --data_path "${DATA_ROOT}" \
    --pretrained_weights "${OUT_DIR}/checkpoint0099.pth" \
    --checkpoint_key teacher \
    --batch_size_per_gpu 128 \
    --num_workers 8 \
    --scales 24 48 96 192 384 768 \
    --nb_knn 10 20 100 200 \
    --output_file "${OUT_DIR}/knn_eval.txt"
fi
