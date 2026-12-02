# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The inference kernels in this package are forked from the Gated Delta Product kernels
# in flash-linear-attention v0.5.1
# (https://github.com/fla-org/flash-linear-attention), licensed under the MIT
# license. See the LICENSE file in the repository root.

"""Gated Delta Product mixer, context parallelism and inference kernels.

The mixer owns its projection weights and checkpoint mappings. Training uses
the configured GDP backend. Static-batching prefill uses flash-linear-attention.
Both static and dynamic decode use the local recurrent update, and dynamic
prefill uses the local variable-length chunk kernel. The inference kernels
derive from flash-linear-attention v0.5.1.
"""
