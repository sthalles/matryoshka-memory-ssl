#!/usr/bin/env bash
#SBATCH --job-name=matryoshka_suite
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm_eval_suite_%j.log

# Fast frozen-backbone multi-scale evaluation suite (~3.3 GiB VRAM; ~55 min on 1x GPU).
# Uses generic `gpu:1` so Slurm schedules onto the fastest available `accel` GPU
# (e.g., rtx_3090, a40, l40s, a100) rather than waiting behind congested a100 queues:
#   1. Extreme-low-dim + full multi-scale k-NN (8, 16, 32, 64, 128, 256, 384)
#   2. Multi-scale + 2-stage coarse-to-fine retrieval (ROxford5k & RParis6k)
#   3. Layer-wise token norms (Franca Fig. 10), val RankMe, and optional OOD (IN-A/IN-R)
#
# Usage:
#   sbatch scripts/sbatch_eval_suite.sh <checkpoint.pth> <output_dir> [linear_checkpoint.pth]
#   ONLY_OOD=1 sbatch --time=00:25:00 scripts/sbatch_eval_suite.sh <ckpt> <out> <linear_ckpt>

set -euo pipefail

CKPT_PATH="${1:?Usage: sbatch $0 <checkpoint.pth> <output_dir> [linear_checkpoint.pth]}"
OUT_DIR="${2:?Usage: sbatch $0 <checkpoint.pth> <output_dir> [linear_checkpoint.pth]}"
LINEAR_CKPT="${3:-}"
CKPT_KEY="${CKPT_KEY:-teacher}"
ARCH="${ARCH:-vit_small}"
if [[ "${ARCH}" == "vit_base" ]]; then
  KNN_SCALES=(12 24 48 96 192 384 768)
  NORM_SCALES=(48 96 192 384 768)
  RERANK_COARSE=(48 96 192)
  RERANK_FINE=768
else
  KNN_SCALES=(8 16 32 64 128 256 384)
  NORM_SCALES=(64 128 256 384)
  RERANK_COARSE=(32 64 128)
  RERANK_FINE=384
fi

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
IN1K_ROOT="/fp/projects01/ec35/data/IN2012"
REVISITOP_ROOT="/fp/projects01/ec35/data/revisitop/data/datasets"
IN_A_PATH="/fp/projects01/ec35/data/imagenet-a"
IN_R_PATH="/fp/projects01/ec35/data/imagenet-r"

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

if [[ "${ONLY_OOD:-0}" != "1" ]]; then
echo "=== [1/4] Multi-Scale Extreme-Low-Dim k-NN (${ARCH}) ==="
torchrun --nproc_per_node=1 --master_port=$((29500 + (SLURM_JOB_ID % 1000))) eval_knn.py \
  --arch "${ARCH}" \
  --patch_size 16 \
  --data_path "${IN1K_ROOT}" \
  --pretrained_weights "${CKPT_PATH}" \
  --checkpoint_key "${CKPT_KEY}" \
  --batch_size_per_gpu 256 \
  --num_workers 8 \
  --scales "${KNN_SCALES[@]}" \
  --nb_knn 10 20 100 200 \
  --output_file "${OUT_DIR}/knn_lowdim_eval.txt"

echo "=== [2/4] Multi-Scale & 2-Stage Coarse-to-Fine Retrieval (ROxford5k / RParis6k) ==="
python eval_retrieval.py \
  --pretrained_weights "${CKPT_PATH}" \
  --checkpoint_key "${CKPT_KEY}" \
  --arch "${ARCH}" \
  --patch_size 16 \
  --data_path "${REVISITOP_ROOT}" \
  --datasets roxford5k rparis6k \
  --scales "${KNN_SCALES[@]}" \
  --rerank_coarse_scales "${RERANK_COARSE[@]}" \
  --rerank_fine_scale "${RERANK_FINE}" \
  --shortlist_sizes 50 100 200 500 \
  --imsize 512 \
  --num_workers 4 \
  --output_dir "${OUT_DIR}"
fi

echo "=== [3/4] Layer-Wise Token Norms, Val Geometry, and OOD Robustness ==="
OOD_ARGS=(
  --pretrained_weights "${CKPT_PATH}"
  --checkpoint_key "${CKPT_KEY}"
  --arch "${ARCH}"
  --patch_size 16
  --scales "${NORM_SCALES[@]}"
  --in1k_val_dir "${IN1K_ROOT}/val"
  --max_norm_images 5000
  --imagenet_a_path "${IN_A_PATH}"
  --imagenet_r_path "${IN_R_PATH}"
  --batch_size 128
  --num_workers 8
  --output_dir "${OUT_DIR}"
)
if [[ -n "${LINEAR_CKPT}" ]]; then
  OOD_ARGS+=(--linear_checkpoint "${LINEAR_CKPT}")
fi
python eval_ood_and_norms.py "${OOD_ARGS[@]}"

if [[ "${ONLY_OOD:-0}" != "1" ]]; then
echo "=== [4/4] Multi-Scale Dense VOS (DAVIS 2017) ==="
python eval_davis.py \
  --pretrained_weights "${CKPT_PATH}" \
  --checkpoint_key "${CKPT_KEY}" \
  --arch "${ARCH}" \
  --patch_size 16 \
  --scales "${NORM_SCALES[@]}" \
  --data_path "/fp/projects01/ec35/data/davis2017/DAVIS" \
  --output_dir "${OUT_DIR}"
fi

echo "=== Eval suite completed cleanly: ${OUT_DIR} ==="
