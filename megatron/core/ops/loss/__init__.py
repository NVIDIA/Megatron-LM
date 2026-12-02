# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Vocab-parallel cross entropy.

A target is called as ``loss = target(logits, labels, tp_group)`` with ``logits``
``[s, b, vocab / tp]`` and ``labels`` ``[s, b]``, and returns the per-token loss
``[s, b]``. The target owns every reduction over ``tp_group`` and may consume ``logits``
in place; ``backends.CrossEntropyTarget`` states the contract. Targets hold no
parameters or state.

* ``cross_entropy`` -- the eager custom-autograd implementation, with label smoothing,
  and the ``VocabParallelCrossEntropy`` steps the fused path shares.
* ``fused_cross_entropy`` -- the same computation compiled with ``jit_fuser``.
* ``liger_cross_entropy`` -- optional Liger vocab-parallel cross entropy.
* ``cute_dsl_cross_entropy`` -- the fused computation on single-pass CuTe DSL kernels
  (``cute_dsl_cross_entropy_kernels``) for FP32 logits on SM100+ GPUs.
* ``vocab_sum`` -- fixed-order fp32 vocabulary-shard sums for batch-invariant losses;
  takes an explicit process group and owns no persistent state.
* ``backends`` -- ``select_cross_entropy``, which turns ``cross_entropy_loss_fusion``
  and ``cross_entropy_fusion_impl`` into the target a model binds once.

Transformer Engine's cross entropy stays in ``megatron.core.extensions.transformer_engine``.
Packages here do not re-export; import each name from the module that defines it.
"""
