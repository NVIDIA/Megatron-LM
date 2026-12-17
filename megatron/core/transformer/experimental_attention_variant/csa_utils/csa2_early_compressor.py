# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run a CSA2 KV source's compressor ahead of DSv4's query up-projection, so that the backward of
the Q and KV projections runs while the shared-K reduce-scatters are in flight.

Under context parallelism a CSA2 KV source (a Full layer) all-gathers the indexer keys and the
global KV over the CP group in its forward and reduce-scatters their gradients in its backward.
With MCORE_CSA2_EARLY_KV_REDUCE_SCATTER (csa2_kv_gather) the backward launches the global KV's
reduce-scatter asynchronously, runs the indexer's projection backward, reduce-scatters the
indexer keys (synchronously, queued behind the first on the CP communicator) and waits before
the RoPE, project_keys and compressor backward, which read the reduced gradients. The backward
of the DSv4 wrapper's Q and KV projections (the query up-projection wq_b: its MXFP8 gradient
quantization, dgrad and wgrad GEMMs, ~0.3 ms per layer and microbatch at the 64K CP16 proxy
shape; the KV projection wkv, the two norms and RoPEs, ~0.08 ms) reads neither gradient, but
autograd runs the newest ready node first and these nodes were created before the compressor's
(get_query_key_value_tensors runs before the core attention): they ran after the wait. No
backward-only reordering can change that (a node can only be made to wait for newer nodes).

MCORE_CSA2_EARLY_COMPRESSOR=1 (opt-in; read once at import; needs
MCORE_CSA2_EARLY_KV_REDUCE_SCATTER) moves the compressor in the forward instead:
DSv4HybridSelfAttention.get_query_key_value_tensors calls run() right after the query
down-projection and its norm (wq_a, q_layernorm), before wq_b. For a CP KV source that also
selects (csa2_kv_gather.defers_kv_gather) run() masks the attention's hidden input and query
latent as CompressedSparseAttention2.forward does, joins the CP halo exchange (with
MCORE_DSV4_CP_HALO_ASYNC; the wq_a/q_layernorm forward and the masks still overlap it), runs
the compressor, project_keys and the global KV's RoPE as _shared_global_attention does, creates
both shared tensors' reduce-scatter wait edges and launches both gathers (indexer keys first, as
before) without autograd nodes (csa2_kv_gather.PendingSharedKV, now for the indexer keys too).
CompressedSparseAttention2.forward then takes the masked inputs (masked_inputs) and
_shared_global_attention the stage (take): it joins the indexer keys' gather (creating its
autograd node, whose backward now also launches its reduce-scatter asynchronously), publishes
the state as the default path does, and joins the global KV after the indexer as before.

Autograd's order in the backward is then: the global KV's reduce-scatter launch, the indexer's
projection backward, the indexer keys' reduce-scatter launch, the Q and KV projections'
backward down to wq_b (now newer than the wait edges), the two waits, and the RoPE, project_keys
and compressor backward, the CP halo's gradient exchange, the query norm and wq_a. In the
forward both gathers now run under wq_b, the KV projection and the attention's prologue instead
of being joined (the indexer keys') right after their launch.

Bit-identical: every kernel reads the same values (the same masks, compressor, projections,
RoPE and collectives, on the same tensors); the collectives keep their order on the CP
communicator in both directions (halo, indexer keys, global KV; global KV, indexer keys, halo);
the reduce-scatter that becomes asynchronous is the same collective. Of the tensors whose
gradient contributions now arrive in another order, the halo rows (the KV projection's and the
compressor's) get two, whose sum does not depend on their order; the attention input's
contributions (wkv's, the compressor's, wq_a's last) keep theirs (the KV projection's reaches
it through a view node created before this stage). MCORE_DSV4_WQA_DGRAD_ACCUMULATE's routing
node still runs after all other readers; MCORE_DSV4_SHARED_INPUT_QUANT's wq_a/wkv pair still
quantizes once (the compressor's BF16 linears in between are not armed).

Not done where the stage cannot share the default path's inputs exactly: SBHD input, no CP, the
unfused path, eval or no grad, mla_up_proj recompute, a KV source without an indexer, and a
CSA2State without a packed layout yet (CompressedSparseAttention2.forward then builds one of its
own). Capture-safe: the same kernels, NCCL launches and event waits; the stage is a Python
attribute of the forward's CSA2State. Memory: the gathered shared K (42 MB per ratio-2 KV source
at the 64K CP16 proxy shape, 84 MB for ratio 1) is allocated before wq_b's forward instead of
after the compressor; in the backward the reduce-scatters' input gradients (the same size) are
held until the waits, now after the Q/KV projections' backward (~0.45 ms instead of ~0.1 ms).
"""

from __future__ import annotations

import logging

import torch

from megatron.core.env_flags import env_flag

from . import cp_utils, csa2_kv_gather
from .csa2_context_parallel import CSA2CPCompressionLayout

EARLY_COMPRESSOR = env_flag("MCORE_CSA2_EARLY_COMPRESSOR", False)

if EARLY_COMPRESSOR and not csa2_kv_gather.EARLY_KV_REDUCE_SCATTER:
    # applies() then takes no layer: every KV source keeps the default path. Say so once.
    logging.getLogger(__name__).warning(
        "MCORE_CSA2_EARLY_COMPRESSOR has no effect without MCORE_CSA2_EARLY_KV_REDUCE_SCATTER: "
        "every CSA2 KV source runs its compressor after the query projections (the default path)."
    )

# The CSA2State attribute holding the stages run ahead of their layer: {layer index: _Stage}.
STAGES_ATTRIBUTE = "early_compressor_stages"


def _csa2():
    """The csa2 module (imported on first use: it imports this one)."""
    from megatron.core.transformer.experimental_attention_variant import csa2

    return csa2


class _Stage:
    """One KV source's compressor stage, from get_query_key_value_tensors to its CSA2 forward."""

    __slots__ = (
        "x",
        "qr",
        "x_masked",
        "qr_masked",
        "cp_layout",
        "indexer_k",
        "global_kv",
        "claimed",
    )

    def __init__(self, x, qr, x_masked, qr_masked, cp_layout, indexer_k, global_kv) -> None:
        # The attention's own inputs (matched in masked_inputs) and their masked copies.
        self.x, self.qr = x, qr
        self.x_masked, self.qr_masked = x_masked, qr_masked
        self.cp_layout = cp_layout
        # The launched gathers (csa2_kv_gather.PendingSharedKV), joined by the layer.
        self.indexer_k, self.global_kv = indexer_k, global_kv
        self.claimed = False

    def publish(self, state, core) -> csa2_kv_gather.PendingSharedKV:
        """Leave in ``state`` what _shared_global_attention's KV-source branch leaves with
        MCORE_CSA2_EARLY_KV_REDUCE_SCATTER: the compressed layout, the joined indexer keys (in
        sequence-major order, packed for the fused kernels) and no global KV yet. Returns the
        pending global KV, which the caller joins after the indexer (join_shared_kv)."""
        state.compressed_layout = self.cp_layout.global_layout
        state.indexer_k = self.indexer_k.join()
        state.global_kv = None
        # The tail of _shared_global_attention's KV-source branch.
        state.kv_source_layer = core.layer_idx
        # A new Full owner replaces any incoming CP shards (CSA2SharedStatePlan) with canonical
        # keys: clear the flags before packing, or prepare_fused_kv would skip a flagged key.
        state.shared_state_sharded_fields = frozenset()
        state.global_kv_flat = state.indexer_k_flat = None
        if core.use_fused_kernels:
            state.prepare_fused_kv()
            state.fused_kv_owner = core.layer_idx
        state.global_indices = state.candidates = None
        state.index_source_layer = state.candidate_source_layer = None
        pending, self.indexer_k, self.global_kv = self.global_kv, None, None
        return pending


def _cp_group(core, packed_seq_params):
    """The CP group CompressedSparseAttention2.forward uses."""
    if packed_seq_params.cp_group is not None:
        return packed_seq_params.cp_group
    return core.pg_collection.cp


def _layout(state):
    """The packed layout _shared_global_attention will use (``state.thd_layout``, set by a
    previous layer or by the model's state codec), or None: CompressedSparseAttention2.forward
    then builds one of its own."""
    return state.thd_layout


def applies(core, x, state, packed_seq_params) -> bool:
    """Whether run() takes ``core`` (the DSv4 attention's core attention) through the stage."""
    if not EARLY_COMPRESSOR or state is None or packed_seq_params is None:
        return False
    csa2 = _csa2()
    return bool(
        isinstance(core, csa2.CompressedSparseAttention2)
        and core.is_kv_source
        and core.compress_ratio
        and core.compressor is not None
        and core.indexer is not None
        and core.use_fused_kernels
        and csa2_kv_gather.EARLY_KV_REDUCE_SCATTER
        and csa2_kv_gather.defers_kv_gather(core.is_index_source)
        and core.training
        and torch.is_grad_enabled()
        and x.requires_grad
        and packed_seq_params.qkv_format == "thd"
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1] == 1
        and core.layer_idx not in (getattr(state, STAGES_ATTRIBUTE, None) or {})
    )


def run(core, x, qr, boundary_hidden, packed_seq_params, state) -> bool:
    """The compressor stage of a CSA2 KV source, ahead of the query up-projection.

    ``core`` is the DSv4 attention's core attention, ``x`` and ``qr`` the hidden states and
    query latent the attention will hand it (``qr`` without its batch axis, as the QKV
    projection returns it), ``boundary_hidden`` the CP halo rows (a PendingCPBoundary with
    MCORE_DSV4_CP_HALO_ASYNC, joined here; its later wait() returns the same tensor), and
    ``state`` the forward's CSA2State. Returns whether the stage ran (see applies()); the layer's
    CompressedSparseAttention2.forward must then get ``x`` and ``qr``.
    """
    if boundary_hidden is None or not applies(core, x, state, packed_seq_params):
        return False
    csa2 = _csa2()
    cp_group = _cp_group(core, packed_seq_params)
    if cp_group is None or cp_group.size() <= 1:
        return False
    layout = _layout(state)
    if layout is None or layout.total_tokens != x.shape[0]:
        return False
    # CompressedSparseAttention2.forward's input masks (its qr gets a batch axis first). The
    # masks run before the halo join: they do not read the halo.
    qr_rows = qr.unsqueeze(1) if qr.ndim == 2 else qr
    if csa2.FUSED_PAD_MASK:
        x_masked, qr_masked = csa2._mask_padding_rows(layout.valid_tokens, x, qr_rows)
    else:
        invalid = ~layout.valid_tokens[:, None, None]
        x_masked, qr_masked = csa2._zero_padding_rows(invalid, x, qr_rows)
    if isinstance(boundary_hidden, cp_utils.PendingCPBoundary):
        boundary_hidden = boundary_hidden.wait()
    use_indexer_loss = (core.config.dsa_indexer_loss_coeff or 0.0) > 0
    # _shared_global_attention's KV-source branch, up to the gathers.
    latent, cp_layout = core.compressor(
        x_masked,
        thd_layout=layout,
        input_is_sanitized=True,
        boundary_hidden=boundary_hidden,
        **({"layout_cache": state} if csa2.SHARED_CP_LAYOUT else {}),
    )
    if not isinstance(cp_layout, CSA2CPCompressionLayout):
        raise RuntimeError("MCORE_CSA2_EARLY_COMPRESSOR: a CP compressor returned no CP layout")
    indexer_latent = latent.detach() if use_indexer_loss else latent
    indexer_k = core.indexer.project_keys(
        indexer_latent, core.rotary_pos_emb, thd_layout=cp_layout.local, cp_group=cp_group
    )
    global_kv = csa2.apply_csa2_thd_rope(
        latent, core.rotary_pos_emb, core.config, cp_layout.local, cp_group
    )
    # Both wait edges before both launches, the indexer keys' gather first (the default order on
    # the CP communicator); csa2_kv_gather.gather_shared_k does the same for the global KV.
    pending_kv = csa2_kv_gather.PendingSharedKV(cp_layout, global_kv, cp_group)
    pending_ik = csa2_kv_gather.PendingSharedKV(cp_layout, indexer_k, cp_group)
    pending_ik.launch()
    pending_kv.launch()
    stages = getattr(state, STAGES_ATTRIBUTE, None)
    if stages is None:
        stages = {}
        # A Python attribute of this forward's state: CSA2State is created per forward.
        setattr(state, STAGES_ATTRIBUTE, stages)
    stages[core.layer_idx] = _Stage(x, qr, x_masked, qr_masked, cp_layout, pending_ik, pending_kv)
    return True


def masked_inputs(state, layer_idx: int, x, qr):
    """For CompressedSparseAttention2.forward: the masked ``(x, qr)`` of this layer's stage, or
    None if no stage ran. ``qr`` has its batch axis (a view of the stage's)."""
    stages = getattr(state, STAGES_ATTRIBUTE, None) if state is not None else None
    stage = stages.get(layer_idx) if stages else None
    if stage is None:
        return None
    if (
        stage.x is not x
        or qr.data_ptr() != stage.qr.data_ptr()
        or qr.shape != stage.qr_masked.shape
        or stage.claimed
    ):
        # The gathers are in flight: a layer that does not take them would leave them unjoined.
        raise RuntimeError(
            f"MCORE_CSA2_EARLY_COMPRESSOR: CSA2 layer {layer_idx} got other inputs than the ones "
            "its compressor ran on ahead of the QKV projection"
        )
    stage.claimed = True
    return stage.x_masked, stage.qr_masked


def take(state, layer_idx: int):
    """For _shared_global_attention: this layer's stage (claimed by masked_inputs), or None."""
    stages = getattr(state, STAGES_ATTRIBUTE, None)
    stage = stages.pop(layer_idx, None) if stages else None
    if stage is not None and not stage.claimed:
        raise RuntimeError(
            f"MCORE_CSA2_EARLY_COMPRESSOR: CSA2 layer {layer_idx} did not take its masked inputs"
        )
    return stage
