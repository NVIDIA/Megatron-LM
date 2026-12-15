# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""SSM and linear-attention operations, their kernels and operation-local communication.

Every mixer here is a ``MegatronModule`` called with ``hidden_states`` ``[s, b, h]``, ``s``
local to the sequence- and context-parallel shard, and returns ``(out, out_bias)``. A mixer
owns its parameters (split across TP by heads), its checkpoint mapping and its communication
over the process groups in ``pg_collection``. Dynamic-batching inference state is allocated
by the inference context, not by the mixer.

* ``mamba2`` -- the Mamba2 mixer and its state-space duality (SSD) kernels.
* ``gated_delta`` -- Gated Delta Net (GDN), GDN2 and Kimi Delta Attention (KDA).
* ``gdp`` -- the Gated Delta Product mixer, the inference fork of its kernels and its
  batch-invariant kernels.
* ``context_parallel`` -- chunkwise context parallelism and its GDP backends.
* ``common`` -- what the families share: the causal convolution, packed-sequence and
  sharding helpers, the dynamic-inference mixin and the shared kernels.

A family's in-tree kernels and kernel adapters live in its ``kernels`` package. Layers and
stack assembly (``MambaLayer``, ``HybridStack``), inference-state allocation and the Triton
cache manager stay outside. Packages here do not re-export; import each name from the module
that defines it.

The kernels here are implementation details of these operations, not a supported kernel
library.
"""
