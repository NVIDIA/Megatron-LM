#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Run inside the specified Pyxis image, once per node in a Slurm allocation.
set -euo pipefail

stage=${1:?usage: validate.sh tiny|sizing|full RUN_DIR [CP EP [RELEASE_DIR]]}
run=${2:?provide a unique shared Lustre run directory}
nodes=${SLURM_NNODES:?run through Slurm with one task per node}
node=${SLURM_NODEID:?missing Slurm node index}
job=${SLURM_JOB_ID:?missing Slurm job ID}
world=$((4 * nodes))
scratch=${ERGO_SCRATCH:-/lustre/fsw/portfolios/coreai/users/ppetrakian/ergo-bridge}
code=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
config=${ERGO_CONFIG_JSON:-$scratch/inputs/ergo-config.json}
case "$stage" in
    tiny) cp=${3:-2}; ep=${4:-2}; [[ $nodes == 1 ]] ;;
    sizing) cp=${3:-8}; ep=${4:-8}; [[ $nodes -ge 2 ]] ;;
    full) cp=${3:-32}; ep=${4:-32}; [[ $nodes -ge 2 ]] ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
release=${5:-}
if [[ $stage == full && -z $release ]] || [[ $stage != full && -n $release ]]; then
    echo "Provide a release directory only for the final full stage" >&2
    exit 2
fi
[[ -f $config && $cp -ge 2 && $ep -ge 2 && $((world % cp)) == 0 && $((world % ep)) == 0 ]]
mkdir -p "$run"
cd "$code"
export PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}"
export UV_PROJECT_ENVIRONMENT=/opt/venv UV_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_HOME="$run/cache/huggingface" TORCH_EXTENSIONS_DIR="$run/cache/extensions"
export XDG_CACHE_HOME="$run/cache/node-$node" TMPDIR="$run/tmp/node-$node"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_DEVICE_MAX_CONNECTIONS=32 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
py=(uv run --no-sync python)
rendezvous="$run/rendezvous-$job"
parts="$run/release-parts-$job"
wait_for_preflight() {
    until [[ -s $1 ]]; do
        if [[ -f $rendezvous.failed ]]; then cat "$rendezvous.failed" >&2; return 1; fi
        sleep 2
    done
}
if [[ $node == 0 ]]; then
    if [[ -e $run/control || -e $run/summary.json || -e $rendezvous || -e $parts || -e $run/release.json ]]; then
        echo "Choose a new run directory: $run" >&2
        exit 2
    fi
    trap 'echo "Rank-zero preflight failed" > "$rendezvous.failed"' ERR
    mkdir "$run/control"
    if [[ $stage == tiny ]]; then
        : "${ERGO_REFERENCE_DIR:?set the verified synthetic HF reference directory}"
        : "${ERGO_ORACLE_PYTHONPATH:?set the pinned HF installation for the oracle subprocess}"
        "${py[@]}" -m pytest -q tests/unit_tests/bridge/ergo | tee "$run/reference.log"
        "${py[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 -m pytest -q \
            tests/unit_tests/dist_checkpointing/test_rng_state.py -k test_fsdp_rng | tee "$run/rng.log"
        "${py[@]}" -m torch.distributed.run --standalone --nproc-per-node=4 \
            examples/bridge/ergo/parallel_parity.py --work-dir "$run/parity" | tee "$run/parity.log"
    elif [[ $stage == full ]]; then
        mkdir "$parts"
    fi
    {
        echo "base_image=gitlab-master.nvidia.com/adlr/megatron-lm/mcore_ci_dev:main-arm64"
        echo "job=$job nodes=$nodes nodelist=$SLURM_JOB_NODELIST stage=$stage cp=$cp ep=$ep"
        sha256sum "$config" examples/bridge/ergo/*.py examples/bridge/ergo/validate.sh megatron/bridge/models/ergo/*.py
        if [[ -e .git ]]; then git rev-parse HEAD; fi
        "${py[@]}" -c 'import torch, transformer_engine; print("torch", torch.__version__, "cuda", torch.version.cuda, "te", transformer_engine.__version__)'
    } > "$run/provenance.txt"
    hostname > "$rendezvous.tmp"
    mv "$rendezvous.tmp" "$rendezvous"
    trap - ERR
else
    wait_for_preflight "$rendezvous"
fi
if [[ $stage == full ]]; then
    # One Slurm task per node. The outer srun uses --kill-on-bad-exit=1 so loss of a
    # worker also terminates its peers, including when the failed process cannot write a marker.
    trap 'echo "Full-run preflight failed on Slurm node $node" > "$rendezvous.failed"' ERR
    verify=("${py[@]}" examples/bridge/ergo/verify_release.py "$release" --parts "$nodes")
    "${verify[@]}" --hash-contents --part "$node" > "$parts/part-$node.tmp"
    mv "$parts/part-$node.tmp" "$parts/part-$node.json"
    if [[ $node == 0 ]]; then
        for ((i=0; i<nodes; i++)); do wait_for_preflight "$parts/part-$i.json"; done
        "${verify[@]}" --merge-parts "$parts" > "$run/release.tmp"
        "${py[@]}" examples/bridge/ergo/verify_export.py "$release" "$run" \
            --preflight checkpoint-and-export > "$run/space-before-training.json"
        mv "$run/release.tmp" "$run/release.json"
    else
        wait_for_preflight "$run/release.json"
    fi
    trap - ERR
fi
read -r master < "$rendezvous"
port=$((17000 + job % 16000))
launch=("${py[@]}" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node=4
        --node-rank="$node" --master-addr="$master" --master-port="$port"
        examples/bridge/ergo/train.py --ergo-stage "$stage" --ergo-config "$config"
        --context-parallel-size "$cp" --expert-model-parallel-size "$ep"
        --global-batch-size "$((world / cp))")
if [[ $stage == sizing ]]; then
    "${launch[@]}" --train-iters 1 --ergo-results "$run/control"
else
    warm_start=()
    if [[ $stage == full ]]; then warm_start=(--ergo-release "$release"); fi
    "${launch[@]}" --save "$run/checkpoint" --ergo-results "$run/control" "${warm_start[@]}"
    [[ $(<"$run/checkpoint/latest_checkpointed_iteration.txt") == 1 ]]
    mkdir -p "$run/resumed"
    # The new process loads optimizer, RNG, model, scheduler and data progress from step 1.
    hf_assets=()
    if [[ $stage == full ]]; then
        if [[ $node == 0 ]]; then
            trap 'echo "HF export space check failed" > "$rendezvous.failed"' ERR
            "${py[@]}" examples/bridge/ergo/verify_export.py "$release" "$run" \
                --preflight export > "$run/space-before-export.tmp"
            mv "$run/space-before-export.tmp" "$run/space-before-export.json"
            trap - ERR
        else
            wait_for_preflight "$run/space-before-export.json"
        fi
        hf_assets=(--ergo-export-source "$release")
    fi
    "${launch[@]}" --ergo-resume --load "$run/checkpoint" --exit-on-missing-checkpoint \
        --ergo-results "$run/resumed" "${hf_assets[@]}"
fi
if [[ $node == 0 ]]; then
    if [[ $stage == full ]]; then
        "${py[@]}" examples/bridge/ergo/verify_export.py "$release" "$run/hf-export" > "$run/export.tmp"
        mv "$run/export.tmp" "$run/export.json"
    fi
    "${py[@]}" examples/bridge/ergo/compare.py "$run" "$stage" "$world" > "$run/summary.tmp"
    mv "$run/summary.tmp" "$run/summary.json"
    cat "$run/summary.json"
fi
