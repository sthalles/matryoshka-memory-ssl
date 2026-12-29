#!/usr/bin/env bash
# DINOv3 + FSDP2 Matryoshka FIFO Memory SSL (ViT-B/16, ImageNet-1K, 100 epochs, bs=512/GPU, global_bs=1024)
# matched 1-to-1 to CAM MaSSL++ optimization (peak LR 4e-3, KoLeo 0.1, separate patch head, 32K top patch memory)
# on Olivia (nn8104k / accel, 2x NVIDIA GH200) + automatic multi-Scale k-NN (16..768).
#
# Usage (from /cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl):
#   sbatch scripts/sbatch_olivia_vitb_100ep_dinov3.sh [RUN_NAME] [EXTRA_OPTS...]
#
#SBATCH --job-name=mrl_d3_vitb
#SBATCH --account=nn8104k
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=36
#SBATCH --mem=300G
#SBATCH --time=4-00:00:00
#SBATCH --output=/cluster/work/projects/nn8104k/silvatha/methods/matryoshka_dinov3/slurm-%x-%j.out

set -euo pipefail

export RUN_NAME="${1:-vitb16_100ep_dinov3_masslpp_match}"
shift || true

export HOST_PROJECT_ROOT="/cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl"
export CONTAINER_MOUNT_POINT="/mrl"
export CONTAINER_PATH="/cluster/projects/nn8104k/homes/silvatha/container/pytorch_25.12-py3.sif"
export HOST_DATAPATH="/cluster/projects/nn8104k/data"
export OUT_DIR="/cluster/work/projects/nn8104k/silvatha/methods/matryoshka_dinov3/${RUN_NAME}"
export PERSIST_DIR="${HOST_PROJECT_ROOT}/runs/${RUN_NAME}"
export PERSIST_DIR_IN_CONTAINER="${CONTAINER_MOUNT_POINT}/runs/${RUN_NAME}"
export CONFIG_FILE="${CONTAINER_MOUNT_POINT}/dinov3_mrl/configs/train/vitb16_100ep_patch_within.yaml"
export LIBFABRIC_PATH="/opt/cray/libfabric/1.22.0/lib64"
export SCONTROL_PATH="$(command -v scontrol)"
export TORCHRUN_PATH="/usr/local/bin/torchrun"

export TRAIN_DATASET="ImageNetQuix:split=TRAIN:root=/dataset/IN1k"
export VAL_DATASET="ImageNetQuix:split=VAL:root=/dataset/IN1k"

export NPROC="${SLURM_GPUS_ON_NODE:-2}"
export GLOBAL_BS=1024
export BS_PER_GPU=$((GLOBAL_BS / NPROC))
export NUM_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-36} / NPROC - 4 ))
if [ "${NUM_WORKERS}" -lt 8 ]; then export NUM_WORKERS=8; fi

export EXTRA_AC=""
if [ "${BS_PER_GPU}" -gt 256 ]; then
  # Selective AC keeps 2x GH200 (bs=512/GPU) comfortably inside 95 GiB VRAM.
  export EXTRA_AC="train.checkpointing=true train.checkpointing_full=false"
fi

export EXTRA_ARGS="$*"

mkdir -p "${OUT_DIR}" "${PERSIST_DIR}"

echo "=== Olivia DINOv3 Matryoshka ViT-B/16: ${RUN_NAME} | GPUs=${NPROC}x GH200 | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | AC=[${EXTRA_AC}] ==="
echo "    Config=${CONFIG_FILE} | ScratchOut=${OUT_DIR} | Persist=${PERSIST_DIR} | Node=$(hostname) | JobID=${SLURM_JOB_ID}"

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

    pick_free_port() {
      python -c "import socket; s = socket.socket(); s.bind((\"127.0.0.1\", 0)); print(s.getsockname()[1]); s.close()"
    }

    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    python -c "import torch, torchvision, omegaconf, quixdata; print(\"ENV OK:\", torch.__version__, \"CUDA:\", torch.cuda.device_count())"

    PORT_TRAIN=$(pick_free_port)
    echo "--- Training on port ${PORT_TRAIN} ---"
    # shellcheck disable=SC2086
    "${TORCHRUN_PATH}" \
      --nproc_per_node="${NPROC}" \
      --master_port="${PORT_TRAIN}" \
      -m dinov3_mrl.train.train \
      --config-file "${CONFIG_FILE}" \
      --output-dir "${OUT_DIR}" \
      "train.dataset_path=${TRAIN_DATASET}" \
      "train.batch_size_per_gpu=${BS_PER_GPU}" \
      "train.num_workers=${NUM_WORKERS}" \
      "train.compile=true" \
      ${EXTRA_AC} \
      ${EXTRA_ARGS} \
      2>&1 | tee -a "${OUT_DIR}/train.log"

    FINAL_CKPT=$(find "${OUT_DIR}/eval" -name "teacher_checkpoint.pth" -size +1M 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -n "${FINAL_CKPT}" ]; then
      if [ "${KEEP_FINAL_CKPT:-0}" != "1" ] && [ -d "${OUT_DIR}/ckpt" ]; then
        echo "=== Pruning FSDP2 resume shards (${OUT_DIR}/ckpt) after clean completion ==="
        rm -rf "${OUT_DIR}/ckpt"
      fi

      PORT_KNN=$(pick_free_port)
      echo "=== Post-Train Multi-Scale k-NN (16..768) on ${FINAL_CKPT} (port ${PORT_KNN}) ==="
      "${TORCHRUN_PATH}" --nproc_per_node="${NPROC}" --master_port="${PORT_KNN}" -m dinov3_mrl.eval.knn \
        "model.config_file=${OUT_DIR}/config.yaml" \
        "model.pretrained_weights=${FINAL_CKPT}" \
        "train.dataset=${TRAIN_DATASET}" \
        "train.batch_size=256" \
        "train.num_workers=8" \
        "train.ks=[10,20,100,200]" \
        "eval.test_dataset=${VAL_DATASET}" \
        "eval.num_workers=8" \
        "eval.scales=[16,32,48,64,96,128,192,256,384,512,768]" \
        "output_dir=${OUT_DIR}"

      cat "${OUT_DIR}/knn_eval.txt" || true

      # Persist key artifacts off /cluster/work scratch
      mkdir -p "${PERSIST_DIR_IN_CONTAINER}"
      cp -f "${FINAL_CKPT}" "${PERSIST_DIR_IN_CONTAINER}/teacher_checkpoint.pth"
      cp -f "${OUT_DIR}/config.yaml" "${PERSIST_DIR_IN_CONTAINER}/config.yaml"
      cp -f "${OUT_DIR}/knn_eval.txt" "${PERSIST_DIR_IN_CONTAINER}/knn_eval.txt" || true
      cp -f "${OUT_DIR}/results-knn.csv" "${PERSIST_DIR_IN_CONTAINER}/results-knn.csv" || true
      cp -f "${OUT_DIR}/train.log" "${PERSIST_DIR_IN_CONTAINER}/train.log" || true
      echo "=== Persisted final checkpoint & k-NN results to ${PERSIST_DIR} ==="
    fi
  '
