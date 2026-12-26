{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Kimi Delta Attention Backends

Set `TransformerConfig.kda_backend` to select the recurrence used by each
Kimi Delta Attention (KDA) layer. Hybrid model construction copies this
setting to each `KDALayerConfig`.

| Backend | Configuration | Scope |
|---|---|---|
| Flash Linear Attention | `kda_backend="fla"` | Default for local and context-parallel training |
| cuDNN | `kda_backend="cudnn"` | Local and chunkwise context-parallel training |

Both backends share the KDA convolution, normalization and packed-sequence
preprocessing. Megatron raises an error if the requested backend or any of
its dependencies are unavailable.

## Configure the cuDNN backend

To use cuDNN, install Megatron's Flash Linear Attention dependency and
`nvidia-cudnn-frontend[cutedsl]` 1.32.0 or newer. Use a Blackwell SM100-class
GPU or newer. The key and value head dimensions must match and be either
64 or 128. For context parallelism, set `linear_cp_mode="chunkwise"`.

The following example shows the relevant fields of a KDA configuration.

```python
from megatron.core.transformer import TransformerConfig

config = TransformerConfig(
    # Other TransformerConfig and KDA fields are omitted.
    kda_backend="cudnn",
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_cp_mode="chunkwise",
    linear_cp_layout="contiguous",
)
```

With context parallelism, use packed sequence metadata or a fixed local token
partition from Megatron's chunkwise KDA path. The CP context must include CPU
sequence boundaries. They locate the first and last local sequence without a
device-to-host synchronization inside the cuDNN adapter.

The adapter summarizes only the sequence crossing each rank boundary. One
packed all-gather carries the state and transition summaries, and cuDNN FROST
state chains compose the state entering the local forward and leaving the local
backward. Sequences that start and finish on one rank remain local.

## Gate behavior

`kda_safe_gate=True` enables the bounded in-kernel gate and requires
`kda_lower_bound` in the range `[-5, 0)`. The same gate configuration is used
for local execution and context parallelism.

## Limitations

- The backend implements training forward and backward. It does not expose
  recurrent state outputs or intermediate states.
- Context parallelism supports the chunkwise layout only. Headwise KDA remains
  available through the FLA backend.
- KDA chunkwise CP is incompatible with `deterministic_mode` at the full-layer
  level because its convolution fallback cannot exchange history across ranks.
  Operator-level cuDNN KDA and FROST replay are nevertheless covered by the
  Blackwell bit-exact determinism test.
