#!/usr/bin/env bash
# Reusable 1x GH200 multi-Scale k-NN evaluation on Olivia for any DINOv3 Matryoshka checkpoint.
# Writes strictly to `${RUN_DIR}/${OUT_SUBDIR}` so it never overwrites active training outputs.
#
# Usage (from /cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl):
#   sbatch scripts/sbatch_olivia_knn_dinov3.sh <run_dir> <teacher_checkpoint.pth> [out_subdir]
#
#SBATCH --job-name=mrl_d3_knn
#SBATCH --account=nn8104k
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/cluster/work/projects/nn8104k/silvatha/methods/matryoshka_dinov3/slurm-%x-%j.out

set -euo pipefail

export RUN_DIR="${1:?Usage: sbatch $0 <run_dir> <teacher_checkpoint.pth> [out_subdir]}"
export CKPT_PATH="${2:?Usage: sbatch $0 <run_dir> <teacher_checkpoint.pth> [out_subdir]}"
export OUT_SUBDIR="${3:-eval_knn_adhoc}"
export EVAL_OUT="${RUN_DIR}/${OUT_SUBDIR}"
export CONFIG_PATH="${RUN_DIR}/config.yaml"

export HOST_PROJECT_ROOT="/cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl"
export CONTAINER_MOUNT_POINT="/mrl"
export CONTAINER_PATH="/cluster/projects/nn8104k/homes/silvatha/container/pytorch_25.12-py3.sif"
export HOST_DATAPATH="/cluster/projects/nn8104k/data"
export LIBFABRIC_PATH="/opt/cray/libfabric/1.22.0/lib64"
export SCONTROL_PATH="$(command -v scontrol)"
export TORCHRUN_PATH="/usr/local/bin/torchrun"

if grep -q "arch: vit_base" "${CONFIG_PATH}" 2>/dev/null; then
  export KNN_SCALES="[16,32,48,64,96,128,192,256,384,512,768]"
elif grep -q "arch: vit_large" "${CONFIG_PATH}" 2>/dev/null; then
  export KNN_SCALES="[16,32,64,128,256,512,768,1024]"
else
  export KNN_SCALES="[8,16,32,64,128,256,384]"
fi

mkdir -p "${EVAL_OUT}"

echo "=== Olivia DINOv3 Multi-Scale k-NN | CKPT=${CKPT_PATH} | Scales=${KNN_SCALES} | Out=${EVAL_OUT} ==="

srun apptainer exec --nv \
  --bind "${LIBFABRIC_PATH}:/usr/lib64" \
  --bind "${SCONTROL_PATH}:/usr/bin/scontrol" \
  -B "${HOST_PROJECT_ROOT}:${CONTAINER_MOUNT_POINT}" \
  -B "${HOST_DATAPATH}:/dataset" \
  -B /cluster/work/projects/nn8104k \
  --pwd "${CONTAINER_MOUNT_POINT}" \
  "${CONTAINER_PATH}" \
  bash -euo pipefail -c '
    CUDA_FIX_DIR="/tmp/cuda_fix_${SLURM_JOB_ID}"
    mkdir -p "${CUDA_FIX_DIR}"
    REAL_LIB="/usr/local/cuda/compat/lib.real/libcuda.so.1"
    if [ -f "${REAL_LIB}" ]; then
      ln -sf "${REAL_LIB}" "${CUDA_FIX_DIR}/libcuda.so"
      ln -sf "${REAL_LIB}" "${CUDA_FIX_DIR}/libcuda.so.1"
      export LD_LIBRARY_PATH="${CUDA_FIX_DIR}:/usr/lib64:${LD_LIBRARY_PATH:-}"
      export LIBRARY_PATH="${CUDA_FIX_DIR}:${LIBRARY_PATH:-}"
      export TRITON_LIBCUDA_PATH="${CUDA_FIX_DIR}/libcuda.so"
      export LD_PRELOAD="${REAL_LIB}"
    fi

    export PYTHONPATH="${CONTAINER_MOUNT_POINT}:${HOME}/.local/lib/python3.12/site-packages:${PYTHONPATH:-}"
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
    export OMP_NUM_THREADS=1

    PORT_KNN=$(python -c "import socket; s = socket.socket(); s.bind((\"127.0.0.1\", 0)); print(s.getsockname()[1]); s.close()")
    "${TORCHRUN_PATH}" --nproc_per_node=1 --master_port="${PORT_KNN}" -m dinov3_mrl.eval.knn \
      "model.config_file=${CONFIG_PATH}" \
      "model.pretrained_weights=${CKPT_PATH}" \
      "train.dataset=ImageNetQuix:split=TRAIN:root=/dataset/IN1k" \
      "train.batch_size=512" \
      "train.num_workers=8" \
      "train.ks=[10,20,100,200]" \
      "eval.test_dataset=ImageNetQuix:split=VAL:root=/dataset/IN1k" \
      "eval.num_workers=8" \
      "eval.scales=${KNN_SCALES}" \
      "output_dir=${EVAL_OUT}"

    cat "${EVAL_OUT}/knn_eval.txt" || true
  '
