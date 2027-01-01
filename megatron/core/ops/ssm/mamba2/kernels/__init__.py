# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Triton kernels implementing the Mamba2 state-space duality (SSD) recurrence.

The `ssd_*` modules are the chunked scan decomposition -- block matmul, chunk
state, state passing, chunk scan -- plus the `ssd_combined` entry point that
drives them. `mamba_ssm` holds the decode-step kernels, `mamba_ssm_replay` the
ReplaySSM decode kernels, and `batch_invariant_decode` (with
`batch_invariant_decode_rows`) the buffered-replay variant used when
`batch_invariant_mode` is on.

`cudnn_ssd` is the exception: it wraps the cuDNN frontend's CuTe DSL training
kernels, selected with `mamba_kernel_backend='cudnn'`.

Kernels that are not specific to this recurrence (the causal convolution, state
gather/scatter, autotune determinism) live in `common.kernels`.
"""
