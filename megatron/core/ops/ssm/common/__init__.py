# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Helpers and kernels the SSM families share.

Nothing here is specific to one recurrence, and nothing here owns parameters.

* ``causal_conv1d_cp`` -- ``causal_conv1d_cp``, the short causal convolution over contiguous
  context-parallel shards ``[B, T, D]``: a ring exchange over the CP group gives each rank
  the preceding rank's tail as its initial state, and packed input resets at each sequence
  boundary. ``assert_causal_conv1d_deterministic`` refuses a ``deterministic_mode`` run
  whose convolution backward cannot be bit-reproducible.
* ``packed_seq`` -- ``cu_seqlens`` and the per-token ``seq_idx`` the varlen kernels read,
  from ``PackedSeqParams`` (THD); ``cu_seqlens_q_padded`` wins over ``cu_seqlens_q``.
* ``sharding`` -- ``_split_tensor_factory``, which saves a fused projection as named
  sections so a checkpoint does not depend on the fusion, and
  ``_validate_dynamic_cp_head_geometry``, which checks at construction that every CP size
  dynamic context parallelism can choose divides the TP-local head counts.
* ``inference`` -- ``SSMDynamicInferenceMixin``, the dynamic-batching control flow every
  mixer shares: fetch the layer's conv and SSM state from the ``DynamicInferenceContext``,
  split the packed batch into decode and prefill partitions, call the mixer's ``ssm_decode``
  and ``ssm_prefill`` hooks, and merge. The context allocates the state; the hooks update it
  in place.
* ``kernels`` -- the Triton kernels behind these: the decode convolution update, the varlen
  prefill convolution, prefix-cache state gather/scatter, and autotune determinism.
"""
