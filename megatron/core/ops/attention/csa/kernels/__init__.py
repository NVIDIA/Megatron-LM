# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Kernels and layout helpers of compressed sparse attention (CSA).

* ``fused_sparse_attention`` -- the SBHD path: FlashMLA and cuDNN sparse attention, the indexer
  top-k and the fused indexer loss.
* ``packed_sparse_attention`` -- the packed THD counterparts and the deferred context-parallel
  reduce-scatters.
* ``packed_layout`` -- device-side compressor inputs, attention indices and top-k sanitizing.
* ``cp_utils`` -- the contiguous context-parallel boundary exchange, the compressor and indexer
  layout, THD RoPE and packed-input validation.
* ``csa_teacher_lse`` -- Triton kernels for the dense indexer-loss teacher's log-sum-exp.
* ``csa_indexer_loss_kernels`` -- the compiled sparse indexer KL loss of packed CSA.
"""
