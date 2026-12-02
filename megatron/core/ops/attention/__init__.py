# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Attention operations: DeepSeek sparse attention, compressed sparse attention, absorbed
multi-latent attention and DeepSeek-v4 hybrid attention.

Each operation is a ``MegatronModule`` that owns its parameters, its checkpoint mapping and its
communication over the process groups in ``pg_collection``. The self-attention modules take
``hidden_states`` ``[s, b, h]``, ``s`` local to the sequence- and context-parallel shard, and
return ``(output, bias)``; they build the indexer and core-attention modules that the family
packages describe.

* ``dsa`` -- DeepSeek sparse attention (DSA): an indexer scores the keys and attention runs over
  each query's top-k, with multi-latent attention or with grouped-query attention.
* ``csa`` -- compressed sparse attention (CSA): a KV compressor, an indexer, and one softmax over
  a window of raw positions, the selected compressed positions and a learned sink.
* ``mla`` -- ``AbsorbedMLASelfAttention``, the self-attention of DSA over MLA. K's
  up-projection is absorbed into the query, so the core runs MQA over one latent key head; V's
  up-projection follows the core unless the core consumes it, as ``DSAttention`` does. Heads
  are split over ``pg_collection.tp``, which all-gathers the latent KV under sequence
  parallelism. It accepts no inference context and no ``cache_mla_latents``.
* ``dsv4`` -- ``DSv4HybridSelfAttention``, DeepSeek-v4 attention around a CSA core, built when
  ``experimental_attention_variant == "dsv4_hybrid"``. A layer's compress ratio, 0 (window
  only), 4 or 128, comes from its ``CSALayerConfig``, else from ``csa_compress_ratios``. The
  output's rotary channels are rotated back before a grouped low-rank output projection
  (Transformer Engine ``BatchedLinear`` when the spec provides it, else ``torch.bmm``). It
  needs TP size 1 and an explicit ``pg_collection``. Context parallelism takes packed THD
  input with batch 1 and fetches the preceding rank's trailing window of hidden states over
  ``pg_collection.cp``. ``dsa_kernel_backend`` chooses the CSA kernels: ``cudnn`` (the default
  here: the cuDNN frontend and FlashMLA) or ``none`` (PyTorch). It accepts no inference
  context.

A family's in-tree kernels live in its ``kernels`` package, beside the operation modules and
backend adapters. Spec builders, layer configs (``DSALayerConfig``, ``CSALayerConfig``) and
inference cache allocation stay outside. Packages here do not re-export; import each name from
the module that defines it.
"""
