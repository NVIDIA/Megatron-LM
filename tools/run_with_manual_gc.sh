#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Run a training command with manual GC every 100 optimizer updates by default.
# Usage: bash tools/run_with_manual_gc.sh torchrun [launch args] pretrain_gpt.py [training args]
# Explicit --manual-gc-interval (including 0) and --no-manual-gc remain authoritative.
set -euo pipefail
if (( $# == 0 )); then
  printf 'Usage: %s TRAINING_COMMAND [ARGUMENTS...]\n' "$0" >&2
  exit 2
fi
has_mode=false
has_interval=false
for argument in "$@"; do
  case "$argument" in
    --manual-gc|--no-manual-gc) has_mode=true ;;
    --manual-gc-interval|--manual-gc-interval=*) has_interval=true ;;
  esac
done
extra=()
if [[ "$has_mode" == false ]]; then extra+=(--manual-gc); fi
if [[ "$has_interval" == false ]]; then extra+=(--manual-gc-interval 100); fi
exec "$@" "${extra[@]}"
