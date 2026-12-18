# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.
"""Optional CUDA/CUB selector for the single-sample SM100 KPool path."""

import functools
import hashlib
import warnings
from pathlib import Path

import torch


@functools.lru_cache(maxsize=1)
def _load_cuda_selector():
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    if (
        CUDA_HOME is None
        or not (Path(CUDA_HOME) / "bin/nvcc").is_file()
        or not is_ninja_available()
    ):
        return None
    source = Path(__file__).with_suffix(".cu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    # Torch serializes the build in its extension cache. The source hash
    # isolates concurrent worktrees with different implementations.
    try:
        load(
            name=f"mcore_kpool_select_{digest}",
            sources=[str(source)],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_100,code=sm_100"],
            extra_include_paths=[str(Path(CUDA_HOME) / "include/cccl")],
            is_python_module=False,
        )
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"Could not build the optional SM100 KPool selector: {exc}", RuntimeWarning)
        return None
    return torch.ops.mcore_kpool.select_out


def get_cuda_selector():
    """Use a loaded module during graph capture, avoiding first-use compilation."""
    if torch.cuda.is_current_stream_capturing() and not _load_cuda_selector.cache_info().currsize:
        return None
    return _load_cuda_selector()
