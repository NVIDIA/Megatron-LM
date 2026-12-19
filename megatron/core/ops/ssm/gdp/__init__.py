# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gated Delta Product (GDP): a gated delta rule with several Householder updates per token.

``mixer.GatedDeltaProductMixer`` takes ``hidden_states`` ``[s, b, h]`` and returns
``(out, out_bias)``. Its fused ``in_proj`` packs ``[z | V x M | K x M | Q | b x M | a]`` for
``M = gdp_num_householder`` updates per token, and the causal convolution covers the value,
key and query sections. Packed THD input needs batch 1 and reads ``PackedSeqParams.seq_idx``
and ``cu_seqlens_q_padded`` (else ``cu_seqlens_q``).

* ``mixer`` -- ``GatedDeltaProductMixer``: parameters, the training and inference paths, and
  the checkpoint mapping, which saves the fused projection and convolution as per-copy
  sections.
* ``context_parallel`` -- ``GDPContextParallel``, head-partitioned context parallelism: an
  all-to-all over ``pg_collection.cp`` maps sequence shards to head shards. Chunkwise CP
  (``linear_cp_mode="chunkwise"``), which keeps every head on each rank, is in
  ``ops.ssm.context_parallel``.
* ``kernels`` -- the inference-only fork of flash-linear-attention's GDP kernels, with the
  chunk descriptors the inference context precomputes for them, and the batch-invariant
  path: ``batch_invariant`` (its recurrence kernels and ``GDPCache``) and
  ``batch_invariant_mixer`` (the mixer's training, prefill and decode steps).

``gdp_backend`` chooses the training recurrence: the cuDNN frontend (``cudnn``, the default)
or flash-linear-attention (``fla``). Static-batching prefill uses flash-linear-attention;
decode and dynamic-batching prefill use ``kernels``, whatever the training backend. There is
no Torch reference: ``deterministic_mode`` only requires a deterministic convolution.
``batch_invariant_mode`` replaces all of these, in training and inference, with the
batch-invariant path, whatever ``gdp_backend``. It needs BF16, CP 1 and a convolution of
width four, supports whole-layer checkpointing but not the selective GDP recompute and
offload options, and takes its block size from ``gdp_batch_invariant_block_size``.

Dynamic-batching state is allocated by the inference context from
``mamba_state_shapes_per_request``, one conv state and one SSM state per request, and the
``ssm_decode`` and ``ssm_prefill`` hooks update it in place. Under ``batch_invariant_mode``
the SSM state is a flat ``GDPCache`` buffer.
"""
