# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek sparse attention (DSA): each query attends only to the top-k keys a learned indexer
picks, over multi-latent attention (MLA) or grouped-query attention (GQA).

Both forms run under ``experimental_attention_variant == "dsa"``. The indexer scores, from
detached activations, every key a query may see, and attention runs over the top-k, ``-1``
marking an empty slot. With ``dsa_indexer_loss_coeff > 0`` a KL loss, attached by
``DSAIndexerLossAutoScaler``, pulls the indexer toward the head-summed attention, all-reduced
over ``pg_collection.tp``; otherwise the MLA indexer is frozen. Indexer weights are replicated
on every TP rank, average their gradients over TP and are checkpointed as replicas.

* ``modules`` -- DSA over MLA: ``DSAIndexer``, ``DSAttention``, and the indexer loss's
  autograd and logging.
* ``dsa_gqa`` -- DSA over GQA: ``SimplifiedDSGQAIndexer``, ``DSGQACoreAttention`` and
  ``DSGroupedSelfAttention``.
* ``dsa_min_memory`` -- the tiled DSA-over-GQA training path, which keeps no full score or mask
  matrix for backward.
* ``dsa_gqa_inference`` -- DSA over GQA in dynamic batching, over the paged caches.
* ``dsa_gqa_flashinfer`` -- the same on FlashInfer's DSA kernels and FA4.
* ``dsa_kernels`` -- the fused-kernel hooks, served by ``dsa_tilelang_kernels`` and
  ``dsa_cudnn_kernels``.
* ``dsa_layout``, ``dsa_masking`` and ``dsa_indexer_loss`` -- the THD and context-parallel
  index layouts, the masks and the KL math.
* ``kernels`` -- the in-tree TileLang, Triton and Gluon kernels.

DSA over MLA (``dsa_indexer_mode == "standard"``): ``DSAttention`` is MLA's core attention. It
takes the absorbed query ``[sq, b, np, d]`` and one-head key ``[skv, b, 1, d]`` with
``value=None`` and ``up_v_weight``, or unabsorbed Q/K/V, plus the indexer inputs ``x``
``[sq, b, h]`` and ``qr``, and returns ``[sq, b, np * v_head_dim]``. It masks by the causal
``attn_mask_type`` or a boolean ``attention_mask`` ``[b, 1, sq, skv]``; packed THD input reads
``cu_seqlens_*_padded`` (else ``cu_seqlens_*``). Sequence-parallel inputs are gathered over
``pg_collection.tp``. Context parallelism (``cp_comm_type="allgather"``) all-gathers K/V and
the indexer keys over ``pg_collection.cp``, or ``PackedSeqParams.cp_group`` when set. With
``dsa_indexer_topk_freq > 1``, layers that skip top-k build no indexer and reuse a source
layer's. ``dsa_kernel_backend`` chooses ``none`` (PyTorch, the default), ``tilelang`` or
``cudnn`` (the cuDNN frontend's ``DSA`` and FlashMLA); ``attention_backend="unfused"`` turns
fusion off. ``dsa_kernels`` imports the adapter at the first fused call, and a hook that
declines a shape leaves it to the PyTorch path.

DSA over GQA (``dsa_indexer_mode == "simplified"``): ``DSGQACoreAttention`` takes the query
``[sq, b, np, hn]``, a one-group key and value, and the layer input, which
``SimplifiedDSGQAIndexer`` projects to a one-head query and key after gathering
sequence-parallel input over ``pg_collection.tp``. Attention bias is rejected.
``dsa_kernel_backend`` chooses ``min-memory-triton`` (``none`` resolves to it) or
``min-memory-torch``, which run ``dsa_min_memory`` with its Triton kernels on or off, or
``reference``, a dense-mask path; ``tilelang`` and ``cudnn`` are rejected. Only the min-memory
backends take packed THD input (batch 1, outside CUDA graph capture) and context parallelism
(``cp_comm_type="allgather"`` with the zigzag ``attention_cp_layout``), and only they run
``batch_invariant_mode``, which routes and attends with ``kernels.dsa_gqa_batch_invariant``.
``dsa_fwd_use_dense_attn`` runs dense attention and a dense KL loss to warm up the indexer.

Only DSA over GQA runs dynamic-batching inference, on the kernels that
``InferenceConfig.dsa_backend`` names. The inference context allocates the paged KV and
indexer-key caches and the backend's step plan (``DSAMetadata`` or ``FlashInferDSAMetadata``);
``DSGQACoreAttention`` appends each step's indexer keys. With ``"triton"`` (the default,
``dsa_gqa_inference``), prefill rows score with Triton; decode rows score with Gluon and select
with FlashInfer's GVR2 top-k, or take the prefill row path in deterministic mode. In
``batch_invariant_mode`` every row runs ``kernels.dsa_gqa_batch_invariant``, as training does.
``"flashinfer"`` (``dsa_gqa_flashinfer``) runs FlashInfer's DSA kernels and FA4, and raises if
they are missing. Each backend's module, and FlashInfer with it, is imported on first use.
"""
