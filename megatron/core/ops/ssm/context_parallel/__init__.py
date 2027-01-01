# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Chunkwise context parallelism for linear-attention recurrences.

Under ``linear_cp_mode="chunkwise"`` each CP rank keeps every TP-local head and runs the
recurrence on its contiguous sequence shard (``linear_attention_cp_layout="contiguous"``).
Each shard summarizes its effect on the recurrent state as ``S_out = M S_in + delta_S``
(backward: ``dS_in = M^T dS_out + gamma``); the summaries are all-gathered over the CP group
in fp32 and every rank applies its causal prefix (backward: reverse-causal suffix). The
convolution boundary is exchanged separately, by ``ops.ssm.common.causal_conv1d_cp``.

* ``chunkwise`` -- the protocol: the summary dataclasses, ``CPSavedContext``, the
  ``LinearAttentionCPBackend`` interface, ``chunkwise_cp_forward`` and
  ``chunkwise_cp_backward``, and ``PackedSequenceCPMetadata``, which
  ``build_packed_sequence_cp_metadata`` derives once per packed batch for the stack.
* ``gdp_common`` -- GDP on that protocol: ``GDPInputs``, the ``GDPChunkwiseCPBackend``
  interface and the autograd function behind ``gdp_chunkwise_context_parallel``.
* ``gdp`` and ``gdp_cudnn`` -- the flash-linear-attention and cuDNN frontend backends,
  chosen by ``gdp_backend``. Each imports its library at module top.

Inference does not run chunkwise CP.
"""
