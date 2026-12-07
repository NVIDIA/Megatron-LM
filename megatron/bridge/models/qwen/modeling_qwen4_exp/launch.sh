#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
set -euo pipefail

mode=${1:?Specify prepare, train, or resume}
shift
: "${HF_MODEL:?Set HF_MODEL to a full release snapshot or Hub id}"
: "${RELEASE_CHECKPOINT:?Set RELEASE_CHECKPOINT to the prepared weights directory}"
pkg=megatron.bridge.models.qwen.modeling_qwen4_exp
nnodes=${NNODES:-${SLURM_NNODES:-1}}
node_rank=${NODE_RANK:-${SLURM_NODEID:-0}}
nproc=${NPROC_PER_NODE:-8}

if [[ -z ${MASTER_ADDR:-} ]]; then
    if [[ -n ${SLURM_JOB_NODELIST:-} ]]; then
        mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        MASTER_ADDR=${nodes[0]}
    elif (( nnodes == 1 )); then
        MASTER_ADDR=localhost
    else
        echo "Set MASTER_ADDR to a host reachable by every node" >&2
        exit 2
    fi
fi

args=(--hf-model "$HF_MODEL")
if [[ -n ${HF_REVISION:-} ]]; then args+=(--hf-revision "$HF_REVISION"); fi
case "$mode" in
    prepare)
        module=$pkg.prepare
        args+=(--save "$RELEASE_CHECKPOINT")
        ;;
    train|resume)
        : "${SFT_CHECKPOINT:?Set SFT_CHECKPOINT to the training checkpoint directory}"
        : "${CHAT_JSONL:?Set CHAT_JSONL to the packed conversations file}"
        module=$pkg.train
        steps=3
        if [[ $mode == resume ]]; then
            steps=4
            if [[ ! -s $SFT_CHECKPOINT/latest_checkpointed_iteration.txt ]]; then
                echo "Missing training checkpoint tracker for resume" >&2
                exit 2
            fi
        fi
        args+=(--save "$SFT_CHECKPOINT" --load "$SFT_CHECKPOINT"
               --pretrained-checkpoint "$RELEASE_CHECKPOINT" --chat-jsonl "$CHAT_JSONL"
               --train-iters "$steps")
        ;;
    *) echo "Specify prepare, train, or resume" >&2; exit 2 ;;
esac
exec uv run --no-sync python -m torch.distributed.run --nnodes="$nnodes" --nproc-per-node="$nproc" --node-rank="$node_rank" \
    --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" \
    -m "$module" "${args[@]}" "$@"
