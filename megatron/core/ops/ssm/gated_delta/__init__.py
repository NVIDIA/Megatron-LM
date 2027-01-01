# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gated delta rule operations: Gated Delta Net (GDN), GDN2 and Kimi Delta Attention (KDA).

Each module takes ``hidden_states`` ``[s, b, h]`` and returns ``(out, out_bias)``; the
attention mask is unused. Packed THD input (``PackedSeqParams.qkv_format == "thd"``) needs
batch 1, takes ``cu_seqlens_q_padded`` (else ``cu_seqlens_q``), and is rejected in
``deterministic_mode``.

* ``common`` -- ``_GDNBase`` (projections, short convolution, output norm, checkpoint
  mapping), ``GatedDeltaNetSubmodules``, the head-parallel CP all-to-alls, and
  ``GatedDeltaRuleInterface``, the call surface each recurrence binds:
  ``out, state = rule(q, k, v, g, *, scale, initial_state, output_final_state,
  use_qk_l2norm_in_kernel, cu_seqlens, **kwargs)`` with q and k ``[B, T, H, K]``, v
  ``[B, T, H, V]`` and states ``[B, H, K, V]``.
* ``gdn`` -- ``GatedDeltaNet`` (one scalar gate and beta per value head) and its Torch
  reference ``torch_chunk_gated_delta_rule``.
* ``gdn2`` -- ``GatedDeltaNet2`` (channel-wise gates) and ``torch_chunk_gdn2``.
* ``kda`` -- ``KimiDeltaAttention`` (channel-wise gate, scalar beta, gate activation in the
  kernel), configured by ``KDALayerConfig``; it has no Torch reference.

``gdn_kernel_backend`` chooses the GDN recurrence: flash-linear-attention (``fla``), the
Torch reference (``torch``) or Transformer Engine (``transformer_engine``). GDN2 accepts
``fla`` and ``torch``; KDA always uses flash-linear-attention. ``deterministic_mode``
requires ``torch`` or ``transformer_engine`` for GDN and ``torch`` for GDN2, and switches
every module's convolution to ``F.conv1d``. The references reject packed ``cu_seqlens``.

Heads are split across TP. Context parallelism is head-partitioned: ``tensor_a2a_cp2hp``
maps ``[s/cp, b, h]`` to ``[s, b, h/cp]`` over ``pg_collection.cp`` and ``tensor_a2a_hp2cp``
inverts it. GDN and KDA can instead run chunkwise (``linear_cp_mode="chunkwise"``), keeping
every head, through flash-linear-attention's ``build_cp_context``; GDN needs the ``fla``
backend without ``gdn_pre_gated_delta_rule_fusion``. GDN2 is head-partitioned only.
``sharded_state_dict`` saves the fused ``in_proj`` and ``conv1d`` as named sections.

Only GDN runs dynamic-batching inference: through ``SSMDynamicInferenceMixin`` and the
in-tree decode and prefill kernels of ``gdp.kernels`` and ``common.kernels``, on a conv
state and an ``[H_v, K, V]`` SSM state per request that the inference context allocates.
GDN2 and KDA reject an inference context.
"""
