#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Full H3 on 32 H100 GPUs; run once per node. Use NNODES=8 for 64 GPUs.
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$REPO_ROOT"
: "${DATA_PATH:?Set DATA_PATH to the ultraVideo cache root}"
: "${PRETRAINED_CHECKPOINT:?Set PRETRAINED_CHECKPOINT to converted native H3 weights}"
: "${MASTER_ADDR:?Set MASTER_ADDR to the rank-zero node}"
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/outputs/minimax_h3/full"}
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-8}
export NVTE_FUSED_ATTN=1 NVTE_FLASH_ATTN=0 NVTE_UNFUSED_ATTN=0
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}

DISTRIBUTED_ARGS=(
    --nnodes "${NNODES:-4}" --nproc-per-node 8 --node-rank "${NODE_RANK:-0}"
    --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29500}"
)

exec "${PYTHON:-python}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" \
    "$REPO_ROOT/pretrain_dit.py" \
    --yaml-cfg "$REPO_ROOT/examples/dit/minimax_h3/full.yaml" \
    --data-path "$DATA_PATH" \
    --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" \
    --load "$OUTPUT_DIR/checkpoints" --save "$OUTPUT_DIR/checkpoints" \
    --tensorboard-dir "$OUTPUT_DIR/tensorboard" "$@"
