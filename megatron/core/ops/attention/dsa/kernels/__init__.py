# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""In-tree TileLang, Triton and Gluon kernels of the DSA operations.

Each module imports its optional library at its top, guarded, so importing it does not require
the library; nothing is imported until a module is requested.

* ``tilelang_dsa`` -- the TileLang hook implementations that ``dsa_tilelang_kernels`` exposes
  for ``dsa_kernel_backend="tilelang"``. They drive the indexer and sparse MLA kernels
  (``tilelang_indexer_*`` and ``tilelang_sparse_mla_*``, adapted from TileLang's DeepSeek
  examples and wrapped as autograd functions in ``indexer`` and ``sparse_mla``) and the sparse
  indexer KL kernels of ``tilelang_indexer_loss``. ``tilelang_utils`` guards the ``tilelang``
  import and caches compiled kernels.
* ``dsa_min_memory_triton`` -- the Triton kernels of the min-memory DSA-over-GQA backends.
* ``dsa_gqa_inference_kernels`` -- the Triton and Gluon indexer-score and sparse-attention
  kernels of DSA-over-GQA dynamic batching.
"""
