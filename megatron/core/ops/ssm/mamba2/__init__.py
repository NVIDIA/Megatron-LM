# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Mamba2: a selective state-space mixer computed with the state-space duality (SSD) scan.

``mixer.MambaMixer`` takes ``hidden_states`` ``[s, b, h]`` and returns ``(out, out_bias)``.
For packed THD training it reads ``PackedSeqParams.seq_idx``, or builds it from
``cu_seqlens_q_padded`` (else ``cu_seqlens_q``). Heads and groups are split across TP.

* ``mixer`` -- ``MambaMixer``: the fused ``in_proj`` (z, x, B, C, dt), the causal
  convolution, the SSD scan, the gated RMSNorm and ``out_proj``. ``sharded_state_dict``
  saves the fused projection and the convolution as named sections.
* ``context_parallel`` -- ``MambaContextParallel``, head-partitioned context parallelism: an
  all-to-all over ``pg_collection.cp`` maps ``[s/cp, b, h]`` to ``[s, b, h/cp]`` before the
  convolution and scan and back after; groups are sharded, or repeated when there are fewer
  groups than CP ranks. Chunkwise CP is rejected.
* ``kernels`` -- the in-tree SSD, decode and batch-invariant kernels and the cuDNN adapter.

``mamba_kernel_backend`` chooses the training scan: the fused convolution and scan of the
external ``mamba_ssm`` package (``triton``) or ``kernels.cudnn_ssd`` (``cudnn``).
Dynamic-batching inference runs the in-tree kernels: the varlen convolution and
``kernels.ssd_combined.mamba_chunk_scan_combined_varlen`` for prefill, and
``kernels.mamba_ssm.selective_state_update`` for decode, or the batch-invariant and ReplaySSM
decode kernels when those modes are on. Per request, the inference context holds a conv
state ``[d_inner + 2 * ngroups * d_state, d_conv]`` and an SSM state
``[nheads, headdim, d_state]``, in TP-local sizes.
"""
