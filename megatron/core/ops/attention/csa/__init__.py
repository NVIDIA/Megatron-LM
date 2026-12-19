# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compressed sparse attention (CSA): sliding-window attention plus attention over compressed KV,
with a learned sink.

``modules.CompressedSparseAttention`` is a core attention. Each query attends, in one softmax
with a learnable per-head sink, to the raw positions in its ``csa_window_size`` window and to
compressed KV rows: gated pools of ``compress_ratio`` tokens, visible once complete. One KV head
serves as key and value (MQA). A ratio of at most 1 is window-only; a larger one builds a
``Compressor``. At ratio 4 without ``csa_dense_mode``, a ``CSAIndexer`` with its own compressor,
trained by a KL loss on detached inputs, picks ``dsa_indexer_topk`` compressed rows; otherwise
every visible pool is attended.

* ``modules`` -- ``CompressedSparseAttention``, ``Compressor`` and ``CSAIndexer``, their
  submodule dataclasses, interface and builder protocols, and the PyTorch reference attention.
* ``output_rope`` -- ``OutputRopeParams``: the fused kernels rotate their output back in place
  and reconstruct it for backward.
* ``kernels`` -- the SBHD and packed THD sparse-attention functions and their layout and
  context-parallel helpers.

SBHD input is ``query`` ``[s, b, np, d]`` with ``d = v_head_dim``, ``key`` ``[s, b, 1, d]``
(``value`` is unused), the hidden states ``x`` ``[s, b, h]`` and ``qr`` ``[s, b, q_lora_rank]``;
the output is ``[s, b, np * d]``. Top-k indices are int32, ``-1`` marking an invalid slot.
``attention_mask`` must be None; masking is causal. Packed THD input
(``qkv_format == "thd"``) is ``[t, np, d]``, ``[t, 1, d]``, ``[t, 1, h]`` and
``[t, q_lora_rank]``. It needs equal int32 ``cu_seqlens_q`` and ``cu_seqlens_kv`` and host
``max_seqlen_q`` and ``max_seqlen_kv``, and takes its rows from ``cu_seqlens_q_padded`` (else
``cu_seqlens_q``); padding rows select no keys and add no loss.

``CompressedSparseAttention`` owns the FP32 ``attn_sink`` and the compressor and indexer its
spec builds. A compressor owns its projections, FP32 ``ape`` and norm; the indexer owns its
query and weight projections. The caller owns the rotary embedding. No module keeps inference
state or overrides ``sharded_state_dict``.

``pg_collection.tp`` must have size 1. Context parallelism needs packed THD input and the
contiguous layout: the caller passes each rank the preceding rank's boundary hidden states
(``kernels.cp_utils``), and CSA all-gathers the compressed KV and indexer keys over
``pg_collection.cp`` and reduce-scatters their gradients.

``dsa_kernel_backend`` chooses the kernels. ``cudnn`` runs FlashMLA's sparse forward and the
cuDNN frontend's ``DSA`` backward, scoring and top-k, both loaded on first use; ``none``, or
``attention_backend="unfused"``, runs the PyTorch reference. Packed THD input needs ``cudnn``.
``deterministic_mode`` selects a stable top-k and the deterministic cuDNN backward on the SBHD
path; the packed path rejects it. ``apply_rope_fusion`` selects the Triton RoPE kernels.
"""
