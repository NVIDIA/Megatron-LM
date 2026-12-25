# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""In-tree TileLang, Triton and Gluon kernels of the DSA operations.

Each module imports its optional libraries guarded at its top or at first use, so importing it
does not require them; nothing is imported until a module is requested.

* ``tilelang_dsa`` -- the TileLang hook implementations that ``dsa_tilelang_kernels`` exposes
  for ``dsa_kernel_backend="tilelang"``. They drive the indexer and sparse MLA kernels
  (``tilelang_indexer_*`` and ``tilelang_sparse_mla_*``, adapted from TileLang's DeepSeek
  examples and wrapped as autograd functions in ``indexer`` and ``sparse_mla``) and the sparse
  indexer KL kernels of ``tilelang_indexer_loss``. ``tilelang_utils`` guards the ``tilelang``
  import and caches compiled kernels.
* ``dsa_min_memory_triton`` -- the Triton kernels of the min-memory DSA-over-GQA backends.
* ``dsa_gqa_inference_kernels`` -- the Triton and Gluon indexer-score and sparse-attention
  kernels of DSA-over-GQA dynamic batching.
* ``dsa_gqa_batch_invariant`` -- batch-invariant DSA-over-GQA routing and sparse attention,
  shared by min-memory training and dynamic batching: the Gluon scores and Triton attention of
  ``dsa_gqa_inference_kernels`` with a fixed slice count, and FlashInfer's GVR2 top-k with its
  ties put in a canonical order by Triton kernels.
"""
