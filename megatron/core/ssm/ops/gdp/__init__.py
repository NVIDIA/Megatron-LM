# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The modules in this package are forked from the Gated Delta Product kernels
# in flash-linear-attention v0.5.1
# (https://github.com/fla-org/flash-linear-attention), licensed under the MIT
# license. See the LICENSE file in the repository root.

"""Inference-only fork of the Gated Delta Product kernels from
`flash-linear-attention <https://github.com/fla-org/flash-linear-attention>`_
(v0.5.1).

Training uses the configured GDP backend. Static-batching prefill calls the pip
`flash-linear-attention` kernels. Both static- and dynamic-batching decode, and
dynamic-batching prefill, route here independently of the training backend:

* `fused_recurrent_gated_delta_rule_update` -- decode (shared with GDN, whose
  gate and beta sigmoid it can apply in-kernel).
* `gdp_decode_prepare` -- the reshape/gating step feeding decode.
* `gdp_decode_fused` -- a decode step of one token per request as one launch.
* `chunk_gated_delta_product_varlen` -- prefill.
* `gdp_prefill_prepare` -- the reshape/gating step feeding prefill.

All entry points are forward-only.
"""

from .chunk import chunk_gated_delta_product_varlen
from .decode_fused import gdp_decode_fused
from .fused_recurrent import fused_recurrent_gated_delta_rule_update
from .metadata import build_gdp_chunk_descriptors, max_gdp_chunk_counts
from .prepare import gdp_decode_prepare, gdp_prefill_prepare

__all__ = [
    "chunk_gated_delta_product_varlen",
    "fused_recurrent_gated_delta_rule_update",
    "gdp_decode_fused",
    "gdp_decode_prepare",
    "gdp_prefill_prepare",
    "build_gdp_chunk_descriptors",
    "max_gdp_chunk_counts",
]
