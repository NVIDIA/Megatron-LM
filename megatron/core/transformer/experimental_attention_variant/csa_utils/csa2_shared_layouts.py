# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compression layouts and CP projection maps built once per CSA2State.

MCORE_CSA2_SHARED_CP_LAYOUT=1 (opt-in; read once at import) stops every KV-source (Full) layer of
one forward from rebuilding the compression layout of its ratio. Under context parallelism the
compressor built, before its first GEMM, the CP compression layout
(csa2_context_parallel.build_csa2_cp_compression_layout: the canonical global groups of
CSA2THDLayout.for_compression, this rank's compact local groups and the sequence-major gather map)
and its projection maps (compressor_projection.cp_projection_maps): 149 small integer kernels and
12 memcpy nodes, ~380 us per KV-source layer and microbatch on CP ranks 0 and 15 of the 64K CP16
proxy. They depend only on the forward's packed token layout (CSA2State.thd_layout, the same
object in every layer of the forward), the ratio, the halo rows and the local rows, so the proxy's
three ratio-2 KV sources built the same tensors three times. With the switch the first KV source
of each ratio builds them as before and keeps them on the forward's CSA2State; later KV sources of
that ratio take the same tensors. Without CP the same holds for CSA2THDLayout.for_compression.

The cache is a Python attribute of the state, like the DSv4 wrapper's dsv4_cp_rope_positions
(CSA2State is created per forward), so it lives exactly as long as one microbatch's state. Entries
are keyed by ratio and host sizes and hold their input tensors and layouts by identity, so other
inputs rebuild. The cached tensors are read-only for every consumer: the builders' in-place masks
(masked_fill_owned, MCORE_CSA2_COPY_KERNELS) run once, on the builders' own temporaries, before the
result is cached, and no consumer writes a layout or map in place (autograd saves the gather and
inverse maps, so such a write would fail in backward). The first KV source builds them inside the
captured forward as before: no host synchronization. Later KV sources read the first one's
tensors, equal to the ones they built themselves, so outputs and gradients are bit-identical.
"""

from typing import Callable

from torch import Tensor

from megatron.core.env_flags import env_flag
from megatron.core.ops.attention.csa.compressor_projection import cp_projection_maps

from .csa2_context_parallel import CSA2CPCompressionLayout, build_csa2_cp_compression_layout
from .thd_utils import CSA2THDCompressionLayout, CSA2THDLayout

SHARED_CP_LAYOUT = env_flag("MCORE_CSA2_SHARED_CP_LAYOUT", False)

# The CSA2State attribute holding this forward's cache: {key: (inputs, value)}.
CACHE_ATTRIBUTE = "shared_compression_layouts"


def _cached(state, key: tuple, inputs: tuple, build: Callable):
    """``build()``, built once per ``state`` for ``key`` and the same ``inputs`` (by identity).

    Without a state (the switch off, or a caller that shares nothing) every call builds.
    """
    if state is None:
        return build()
    cache = getattr(state, CACHE_ATTRIBUTE, None)
    if cache is None:
        cache = {}
        setattr(state, CACHE_ATTRIBUTE, cache)
    entry = cache.get(key)
    if entry is not None and all(a is b for a, b in zip(entry[0], inputs)):
        return entry[1]
    value = build()
    cache[key] = (inputs, value)
    return value


def shared_compression_layout(state, tokens: CSA2THDLayout, ratio: int) -> CSA2THDCompressionLayout:
    """``tokens.for_compression(ratio)``, built once per ``state`` (MCORE_CSA2_SHARED_CP_LAYOUT)."""
    return _cached(state, ("compression", ratio), (tokens,), lambda: tokens.for_compression(ratio))


def shared_cp_compression_layout(
    state, tokens: CSA2THDLayout, ratio: int, halo_rows: int
) -> CSA2CPCompressionLayout:
    """``build_csa2_cp_compression_layout(tokens, ratio, halo_rows)``, built once per ``state``
    (MCORE_CSA2_SHARED_CP_LAYOUT)."""
    return _cached(
        state,
        ("cp_compression", ratio, halo_rows),
        (tokens,),
        lambda: build_csa2_cp_compression_layout(tokens, ratio, halo_rows),
    )


def shared_projection_maps(
    state,
    source_indices: Tensor,
    valid_groups: Tensor,
    full_halo_rows: int,
    halo_rows: int,
    local_rows: int,
    *,
    inplace: bool = False,
) -> tuple[Tensor, Tensor]:
    """``cp_projection_maps(...)`` of a CP compression layout's local groups, built once per
    ``state`` (MCORE_CSA2_SHARED_CP_LAYOUT). ``inplace`` only selects how the builder masks its
    own temporaries (MCORE_CSA2_COPY_KERNELS); the maps are the same."""
    return _cached(
        state,
        ("projection_maps", full_halo_rows, halo_rows, local_rows),
        (source_indices, valid_groups),
        lambda: cp_projection_maps(
            source_indices, valid_groups, full_halo_rows, halo_rows, local_rows, inplace=inplace
        ),
    )
