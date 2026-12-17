# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed SYRK launch configurations (``MCORE_MUON_SYRK_FIXED_CONFIGS``) and per-shape SYRK use
(``MCORE_MUON_SYRK_BY_SHAPE``) for Muon's Newton-Schulz iteration.

With ``--muon-use-syrk`` (and FP32 matmul precision "medium"), every Newton-Schulz step computes its
two symmetric products, X X^T and A A^T, with Emerging-Optimizers' Triton SYRK kernels:
``syrk_kernel_bf16`` for a matrix and ``batched_syrk_kernel_bf16`` for a batch of per-head QKV
matrices. Both are ``triton.autotune`` kernels keyed by (N, K, TRANS): the first call of every key
compiles and times each candidate configuration that survives the kernel's pruning (180 for a
matrix with N < 5000), and since every candidate carries a ``pre_hook``, Triton never writes the
winner to its disk cache, so every run times them again. On the 16-GPU DeepSeek-V4.1 proxy (29
keys) that made the first iteration 325 s longer with a warm Triton cache and 1,194 s longer with a
cold one, and the compiled kernels of all candidates stay referenced by Triton's in-memory caches.

With ``MCORE_MUON_SYRK_FIXED_CONFIGS=1`` (read once at import, off by default), a key listed in the
table of the local GPU architecture launches its listed configuration directly: for the duration
of the call the autotuner holds a one-entry candidate list, which Triton launches without pruning,
timing or tuning cache. Keys without an entry, GPUs without a table, and entries that match none of
Emerging-Optimizers' candidates keep the autotune. The kernel, its arguments and its grid are
unchanged, so a call is bit-identical to the autotuned call whenever the autotune picks the same
configuration.

With ``MCORE_MUON_SYRK_BY_SHAPE=1`` (read once at import, off by default), the Newton-Schulz inputs
listed for the local GPU in ``CUBLAS_SHAPES`` take the cuBLAS steps although ``--muon-use-syrk``
is set: those where the SYRK steps are slower, because launching two Triton kernels per step from
Python takes longer than they run (see ``CUBLAS_SHAPES``). Other inputs keep the SYRK steps, and so
do the listed inputs in ``KEEP_SYRK_SHAPES`` (logged once): their cuBLAS steps do not give the SYRK
steps' bits on that GPU, and the switch must not change the Muon update of a ``--muon-use-syrk``
run. Both switches only change the eager optimizer step, nothing inside the forward or backward
pass.
"""

import logging
from typing import Dict, Optional, Tuple

import torch

from megatron.core.env_flags import env_flag
from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)

# Read once at import; TensorParallelMuon.__init__ calls maybe_install() when use_syrk is set.
MUON_SYRK_FIXED_CONFIGS = env_flag("MCORE_MUON_SYRK_FIXED_CONFIGS", False)

# One configuration: (meta-parameters, num_warps, num_stages), as in Emerging-Optimizers' candidate
# lists (num_ctas 1 and no maxnreg in both).
ConfigSpec = Tuple[Dict[str, object], int, int]
# Per kernel name: {(N, K, TRANS): ConfigSpec}.
KernelTable = Dict[str, Dict[Tuple[int, int, bool], ConfigSpec]]


def _syrk(tile_m, tile_n, tile_k, group_size_m, num_warps, num_stages) -> ConfigSpec:
    meta = {"TILE_M": tile_m, "TILE_N": tile_n, "TILE_K": tile_k, "GROUP_SIZE_M": group_size_m}
    return meta, num_warps, num_stages


def _batched(tile, tile_k, warp_specialize, num_warps, num_stages) -> ConfigSpec:
    meta = {"TILE_M": tile, "TILE_N": tile, "TILE_K": tile_k, "WARP_SPECIALIZE": warp_specialize}
    return meta, num_warps, num_stages


# GB300 (sm103): the 29 keys of the DeepSeek-V4.1 proxy's Muon matrices (every key of its 16 ranks,
# with the matrices that use them). Every candidate of each key was timed on four GB300s twice: as
# back-to-back calls at full clock, and under sustained load at the GPU's power cap (as in the
# training's Newton-Schulz phase); each entry is the candidate with the smallest worst-case
# slowdown against the best of either timing (at most 0.45%).
_SM103: KernelTable = {
    "syrk_kernel_bf16": {
        (24, 24, False): _syrk(64, 64, 64, 8, 4, 4),  # mHC mapping_proj A A^T
        (24, 20480, False): _syrk(64, 64, 128, 2, 4, 4),  # mHC mapping_proj [24, 20480]
        (32, 32, False): _syrk(64, 64, 64, 8, 4, 4),  # indexer weights_proj A A^T
        (32, 5120, False): _syrk(64, 64, 128, 4, 4, 4),  # indexer weights_proj [32, 5120]
        (48, 48, False): _syrk(64, 64, 64, 4, 4, 4),  # router A A^T
        (48, 5120, False): _syrk(64, 64, 128, 2, 4, 4),  # router [48, 5120]
        (512, 512, False): _syrk(64, 64, 128, 4, 4, 4),  # compressor wkv/wgate A A^T
        (512, 5120, False): _syrk(64, 64, 128, 8, 4, 4),  # compressor wkv/wgate [512, 5120]
        (1280, 1280, False): _syrk(64, 128, 128, 8, 4, 4),  # q_down_proj A A^T
        (1280, 5120, False): _syrk(64, 128, 128, 8, 4, 4),  # q_down_proj [1280, 5120]
        (2304, 2304, False): _syrk(128, 256, 64, 4, 8, 4),  # expert/shared fc2 A A^T
        (2304, 5120, False): _syrk(128, 256, 64, 8, 8, 4),  # expert/shared fc2 [5120, 2304]^T
        (2304, 5120, True): _syrk(128, 256, 64, 4, 8, 4),  # fc2, first step (transposed view)
        (4096, 4096, False): _syrk(128, 256, 64, 8, 8, 4),  # o_group_proj A A^T
        (4096, 8192, False): _syrk(128, 256, 64, 4, 4, 4),  # o_group_proj [8192, 4096]^T
        (4096, 8192, True): _syrk(128, 256, 64, 2, 4, 4),  # o_group_proj, first step
        (4608, 4608, False): _syrk(128, 256, 64, 4, 4, 4),  # expert/shared fc1 A A^T
        (4608, 5120, False): _syrk(128, 256, 64, 4, 4, 4),  # expert/shared fc1 [4608, 5120]
        (5120, 5120, False): _syrk(128, 256, 64, 8, 4, 4),  # linear_proj A A^T
        (5120, 8192, False): _syrk(128, 256, 64, 2, 4, 4),  # linear_proj [5120, 8192]
        (6144, 6144, False): _syrk(128, 256, 64, 2, 4, 4),  # Engram wkv A A^T
        (6144, 25600, False): _syrk(128, 256, 64, 2, 4, 4),  # Engram wkv [25600, 6144]^T
        (6144, 25600, True): _syrk(128, 256, 64, 2, 4, 4),  # Engram wkv, first step
    },
    "batched_syrk_kernel_bf16": {
        (128, 128, False): _batched(64, 64, False, 4, 3),  # indexer wq_b / wk heads A A^T
        (128, 512, False): _batched(64, 64, False, 4, 3),  # indexer wk [1, 128, 512]
        (128, 1280, False): _batched(64, 64, False, 4, 3),  # indexer wq_b [32, 128, 1280]
        (512, 512, False): _batched(128, 64, False, 4, 3),  # q_up / kv heads A A^T
        (512, 1280, False): _batched(128, 64, False, 4, 3),  # q_up_proj [64, 512, 1280]
        (512, 5120, False): _batched(64, 64, False, 4, 4),  # kv_proj [1, 512, 5120]
    },
}

# Device capability -> table.
TABLES: Dict[Tuple[int, int], KernelTable] = {(10, 3): _SM103}

# Read once at import; muon_fused._newton_schulz_plan and TensorParallelMuon's orthogonalization
# ask use_syrk_for() before they take the SYRK steps.
MUON_SYRK_BY_SHAPE = env_flag("MCORE_MUON_SYRK_BY_SHAPE", False)

# Newton-Schulz inputs that keep the cuBLAS steps with MCORE_MUON_SYRK_BY_SHAPE, as (N, K) for a
# matrix and (B, N, K) for a batch of B per-head matrices, N <= K (the orientation the iteration
# runs in). A SYRK step launches two Triton kernels from Python (TMA descriptors, autotuner,
# launch), which takes longer on the host than on the GPU below N of about 4096: the step then
# waits for the host. GB300: every input of the DeepSeek-V4.1 proxy except the four whose SYRK
# steps measured faster within a rank's optimizer step ([4608, 5120], [4096, 8192], [5120, 8192],
# [6144, 25600]); e.g. a rank's 123 expert fc2 inputs [2304, 5120] take 179 ms with SYRK and
# 119 ms with cuBLAS.
_SM103_CUBLAS_SHAPES = frozenset(
    {
        (24, 20480),
        (32, 5120),
        (48, 5120),
        (512, 5120),
        (1280, 5120),
        (2304, 5120),
        (1, 128, 512),
        (32, 128, 1280),
        (1, 512, 5120),
        (64, 512, 1280),
    }
)
CUBLAS_SHAPES: Dict[Tuple[int, int], frozenset] = {(10, 3): _SM103_CUBLAS_SHAPES}

# Listed inputs that keep the SYRK steps with MCORE_MUON_SYRK_BY_SHAPE all the same (logged once),
# because their cuBLAS steps do not give the SYRK steps' bits. GB300: the SYRK steps give the cuBLAS
# steps' bits for every proxy input with N >= 128 (both accumulate K in the same order without
# split-K and round their epilogues alike; measured per input, the bits depend on cuBLAS's kernel
# choice), but not for the three inputs with N <= 48 (router, indexer weights_proj, mHC
# mapping_proj), whose updates differ by 3e-3 to 7e-3 relative (Frobenius), about as much as either
# differs from an FP64 Newton-Schulz. Routed to cuBLAS they would change the Muon update of a
# --muon-use-syrk run; kept on SYRK, the switch changes the speed of the step only.
_SM103_KEEP_SYRK_SHAPES = frozenset({(24, 20480), (32, 5120), (48, 5120)})
KEEP_SYRK_SHAPES: Dict[Tuple[int, int], frozenset] = {(10, 3): _SM103_KEEP_SYRK_SHAPES}
_cublas_shapes_by_device: Dict[int, frozenset] = {}


def use_syrk_for(x: torch.Tensor) -> bool:
    """Whether Newton-Schulz of ``x`` may take the SYRK steps (``MCORE_MUON_SYRK_BY_SHAPE``).

    ``x`` is the unsharded input, a matrix or a batch of matrices, in either orientation. False
    for an input listed for the local GPU in ``CUBLAS_SHAPES`` and not in ``KEEP_SYRK_SHAPES``;
    True for any other input, without CUDA, and always with the switch off.
    """
    if not MUON_SYRK_BY_SHAPE or not x.is_cuda:
        return True
    shapes = _cublas_shapes_by_device.get(x.device.index)
    if shapes is None:
        capability = torch.cuda.get_device_capability(x.device)
        listed = CUBLAS_SHAPES.get(capability, frozenset())
        kept = listed & KEEP_SYRK_SHAPES.get(capability, frozenset())
        if kept:
            log_single_rank(
                logger,
                logging.WARNING,
                f"MCORE_MUON_SYRK_BY_SHAPE: the Newton-Schulz inputs {sorted(kept)} keep the SYRK "
                f"steps on SM {capability}: their cuBLAS steps round differently from the SYRK "
                "steps, and the switch must not change the Muon update of --muon-use-syrk.",
            )
        shapes = _cublas_shapes_by_device[x.device.index] = listed - kept
    n, k = sorted(x.shape[-2:])
    batch = x.numel() // (n * k) if n * k else 0
    return ((n, k) if x.dim() == 2 else (batch, n, k)) not in shapes


def _match(candidates, spec: ConfigSpec):
    """The candidate ``triton.Config`` equal to ``spec``, or None."""
    meta, num_warps, num_stages = spec
    for config in candidates:
        if (
            config.kwargs == meta
            and config.num_warps == num_warps
            and config.num_stages == num_stages
            and getattr(config, "num_ctas", 1) == 1
            and getattr(config, "maxnreg", None) is None
        ):
            return config
    return None


class _FixedConfigRun:
    """``run`` of one Triton autotuner: a tabled key launches its configuration untimed.

    Installed as an instance attribute, so it receives the launches of ``kernel[grid](...)``.
    It calls the autotuner class's ``run`` in both cases, either with the one-entry candidate
    list or unchanged (today's autotune); Triton launches a single candidate without pruning,
    timing or its tuning cache.
    """

    def __init__(self, autotuner, configs):
        self.autotuner = autotuner
        self.configs = configs
        self.positions = {name: index for index, name in enumerate(autotuner.arg_names)}

    def _arg(self, name, args, kwargs):
        if name in kwargs:
            return kwargs[name]
        index = self.positions.get(name)
        return args[index] if index is not None and index < len(args) else None

    def __call__(self, *args, **kwargs):
        autotuner = self.autotuner
        run = type(autotuner).run
        config = None
        # The table was measured without warp specialization (syrk_kernel_bf16's launch argument).
        if not self._arg("WARP_SPECIALIZE", args, kwargs):
            key = (
                self._arg("N", args, kwargs),
                self._arg("K", args, kwargs),
                bool(self._arg("TRANS", args, kwargs)),
            )
            config = self.configs.get(key)
        if config is None:
            return run(autotuner, *args, **kwargs)
        candidates = autotuner.configs
        autotuner.configs = [config]
        try:
            return run(autotuner, *args, **kwargs)
        finally:
            autotuner.configs = candidates


def install(autotuner, entries: Dict[Tuple[int, int, bool], ConfigSpec]) -> int:
    """Launch ``autotuner``'s keys in ``entries`` with their configurations, untimed.

    Each entry must equal one of the autotuner's candidates (whose ``pre_hook`` it keeps); the
    others are skipped with a warning and keep the autotune. Replaces an earlier installation.
    Returns the number of keys fixed.
    """
    configs = {}
    for key, spec in entries.items():
        config = _match(autotuner.configs, spec)
        if config is None:
            log_single_rank(
                logger,
                logging.WARNING,
                f"MCORE_MUON_SYRK_FIXED_CONFIGS: {spec} is not a candidate of "
                f"{getattr(autotuner.fn, '__name__', autotuner)} any more; key {key} keeps the "
                "autotune.",
            )
            continue
        configs[key] = config
    autotuner.run = _FixedConfigRun(autotuner, configs)
    return len(configs)


def uninstall(autotuner) -> None:
    """Restore ``autotuner``'s own ``run`` (every key autotuned again)."""
    vars(autotuner).pop("run", None)


_installed: Optional[int] = None


def maybe_install() -> int:
    """With ``MCORE_MUON_SYRK_FIXED_CONFIGS``, fix the SYRK configurations of the local GPU's table.

    Runs once per process (later calls return the first result). Returns the number of keys fixed:
    0 with the switch off, without CUDA, Triton or Emerging-Optimizers' kernels, or without a
    table for the GPU.
    """
    global _installed
    if _installed is not None:
        return _installed
    if not MUON_SYRK_FIXED_CONFIGS:
        return 0
    _installed = 0
    if not torch.cuda.is_available():
        return 0
    capability = torch.cuda.get_device_capability()
    table = TABLES.get(capability)
    if table is None:
        log_single_rank(
            logger,
            logging.WARNING,
            f"MCORE_MUON_SYRK_FIXED_CONFIGS: no SYRK table for SM {capability}; the SYRK kernels "
            "keep the per-shape autotune.",
        )
        return 0
    try:
        from emerging_optimizers.triton_kernels import syrk
    except ImportError:
        return 0
    _installed = install(syrk.syrk_kernel_bf16, table["syrk_kernel_bf16"])
    try:
        from emerging_optimizers.triton_kernels import batched_syrk
    except ImportError:  # Emerging-Optimizers before 0.5 has no batched SYRK kernel.
        batched_syrk = None
    if batched_syrk is not None:
        _installed += install(
            batched_syrk.batched_syrk_kernel_bf16, table["batched_syrk_kernel_bf16"]
        )
    log_single_rank(
        logger,
        logging.INFO,
        f"MCORE_MUON_SYRK_FIXED_CONFIGS: {_installed} SYRK keys use fixed configurations "
        f"(SM {capability}); other keys keep the autotune.",
    )
    return _installed
