#!/bin/bash
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/examples/models/ernie55/slurm_train.sh
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==============================================================================
# ERNIE 5.5 training with SLURM: fine-tune a Hugging Face checkpoint
#
# Run an ERNIE 5.5 SFT recipe on one rank per GPU.
# Set CONTAINER_IMAGE, MEGATRON_LM_PATH, ERNIE55_HF_PATH (HF config) and CKPT
# (converted Megatron distributed checkpoint). Supply DATA_PATH for real data.
# The container must be able to access the checkout and all input and output paths.
#SBATCH --job-name=ernie55
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --partition=batch
#SBATCH --qos=normal
#SBATCH --account=my_account
#SBATCH --output=ernie55_%j.out
#SBATCH --exclusive

set -euo pipefail

# ==============================================================================
# Configuration
# ==============================================================================

WORKSPACE=${WORKSPACE:-/workspace}
MEGATRON_LM_PATH=${MEGATRON_LM_PATH:-}
CONTAINER_IMAGE=${CONTAINER_IMAGE:-}
CONTAINER_MOUNTS=${CONTAINER_MOUNTS:-}
RECIPE=${RECIPE:-ernie55_sft_64gpu_gb300_bf16_config}
ERNIE55_HF_PATH=${ERNIE55_HF_PATH:-}
DATA_PATH=${DATA_PATH:-}
HF_TOKENIZER=${HF_TOKENIZER:-}
TRAIN_ITERS=${TRAIN_ITERS:-}
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}
RUN_NAME=${RUN_NAME:-${RECIPE%_config}}
LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/${RUN_NAME}}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-${WORKSPACE}/checkpoints/${RUN_NAME}}

if [ -z "${CONTAINER_IMAGE}" ]; then
    echo "ERROR: CONTAINER_IMAGE must be set."
    exit 1
fi
if [ -z "${MEGATRON_LM_PATH}" ]; then
    echo "ERROR: MEGATRON_LM_PATH must name the Megatron-LM checkout with the ERNIE training recipes."
    exit 1
fi
# Read the model architecture from the HF directory and weights from the converted checkpoint.
if [ -z "${ERNIE55_HF_PATH}" ]; then
    echo "ERROR: ${RECIPE} fine-tunes a Hugging Face checkpoint: set ERNIE55_HF_PATH to its directory."
    exit 1
fi
if [ -z "${HF_TOKENIZER}" ] && [ -f "${ERNIE55_HF_PATH}/tokenizer.json" ]; then
    HF_TOKENIZER=${ERNIE55_HF_PATH}
fi
if [ -e "${CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" ]; then
    echo "Choose a fresh RUN_NAME or CHECKPOINT_DIR for fine-tuning." >&2
    exit 1
fi
mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"

# Recipe overrides forwarded to run_recipe.py.
# Keep checkpoint.load unset so only the requested pretrained checkpoint supplies weights.
OVERRIDES="checkpoint.pretrained_checkpoint=${CKPT:?Set CKPT to the converted checkpoint} checkpoint.save=${CHECKPOINT_DIR} logger.tensorboard_dir=${LOG_DIR}/tensorboard"
if [ -n "${DATA_PATH}" ]; then
    OVERRIDES="${OVERRIDES} dataset.path=${DATA_PATH}"
    if [ -n "${HF_TOKENIZER}" ]; then
        OVERRIDES="${OVERRIDES} dataset.hf_tokenizer=${HF_TOKENIZER}"
    fi
fi
if [ -n "${TRAIN_ITERS}" ]; then
    OVERRIDES="${OVERRIDES} train.train_iters=${TRAIN_ITERS}"
fi
if [ -n "${EXTRA_OVERRIDES}" ]; then
    OVERRIDES="${OVERRIDES} ${EXTRA_OVERRIDES}"
fi

# ==============================================================================
# Environment (the recipe sets its own launch variables, such as CUDA_DEVICE_MAX_CONNECTIONS=1, at startup)
# ==============================================================================

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)
export MASTER_PORT=${MASTER_PORT:-29500}
export MEGATRON_LM_PATH RECIPE OVERRIDES ERNIE55_HF_PATH

NUM_NODES=${SLURM_JOB_NUM_NODES}
GPUS_PER_NODE=${GPUS_PER_NODE:-${SLURM_NTASKS_PER_NODE:-4}}

echo "======================================"
echo "ERNIE 5.5: ${RECIPE}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Nodes: ${NUM_NODES}, GPUs: $((NUM_NODES * GPUS_PER_NODE))"
echo "Checkpoint in: ${CKPT}"
echo "Data: ${DATA_PATH:-synthetic rows}"
echo "Checkpoints: ${CHECKPOINT_DIR}"
echo "Logs: ${LOG_DIR}"
echo "======================================"

# ==============================================================================
# Job execution: one task per GPU, each one rank
# ==============================================================================

read -r -d '' INNER_SCRIPT <<'EOF' || true
set -euo pipefail
export RANK=${SLURM_PROCID}
export WORLD_SIZE=${SLURM_NTASKS}
export LOCAL_RANK=${SLURM_LOCALID}
export PYTHONPATH=${MEGATRON_LM_PATH}:${PYTHONPATH:-}
cd "${MEGATRON_LM_PATH}"
# shellcheck disable=SC2086  # OVERRIDES is a space-separated list of key=value arguments
python examples/bridge/ernie55/run_recipe.py --recipe "${RECIPE}" --step_func ernie55_step ${OVERRIDES}
EOF

SRUN_ARGS=(
    --nodes="${NUM_NODES}"
    --ntasks-per-node="${GPUS_PER_NODE}"
    --gpus-per-node="${GPUS_PER_NODE}"
    --container-image="${CONTAINER_IMAGE}"
    --no-container-mount-home
    --kill-on-bad-exit=1
    --wait=60
    --output="${LOG_DIR}/${RUN_NAME}_%j.log"
)
if [ -n "${CONTAINER_MOUNTS}" ]; then
    # Pyxis takes one comma-separated list of mounts.
    SRUN_ARGS+=(--container-mounts="${CONTAINER_MOUNTS// /,}")
fi

srun "${SRUN_ARGS[@]}" bash -c "${INNER_SCRIPT}"

echo "======================================"
echo "Job completed"
echo "======================================"
