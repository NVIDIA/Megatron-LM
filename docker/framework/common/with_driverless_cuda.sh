#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Image assembly has the CUDA toolkit but no mounted NVIDIA driver. Provide its
# link stub only to this import-check process, never to the resulting image.
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: with_driverless_cuda.sh COMMAND [ARG ...]" >&2
    exit 2
fi

cuda_home=${CUDA_HOME:-/usr/local/cuda}
stub="$cuda_home/lib64/stubs/libcuda.so"
if [[ ! -f "$stub" ]]; then
    case "$(uname -m)" in
        x86_64) targets=(x86_64-linux) ;;
        aarch64|arm64) targets=(aarch64-linux sbsa-linux) ;;
        *) targets=() ;;
    esac
    for target in "${targets[@]}"; do
        candidate="$cuda_home/targets/$target/lib/stubs/libcuda.so"
        if [[ -f "$candidate" ]]; then
            stub="$candidate"
            break
        fi
    done
fi
if [[ ! -f "$stub" ]]; then
    echo "CUDA toolkit driver stub not found under $cuda_home" >&2
    exit 1
fi
stub=$(readlink -f "$stub")
driver_dir=$(mktemp -d "${TMPDIR:-/tmp}/framework-cuda.XXXXXX")
trap 'rm -rf "$driver_dir"' EXIT
ln -s "$stub" "$driver_dir/libcuda.so.1"
# Multinode HybridEP also links NVML, which is mounted with the real driver at runtime.
nvml_stub="$(dirname "$stub")/libnvidia-ml.so"
if [[ -f "$nvml_stub" ]]; then
    ln -s "$nvml_stub" "$driver_dir/libnvidia-ml.so.1"
fi

status=0
LD_LIBRARY_PATH="$driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$@" || status=$?
exit "$status"
