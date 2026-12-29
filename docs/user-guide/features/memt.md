<!---
   Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# MemT-1.0-Pro Native Memory Training

MemT-1.0-Pro attaches trainable recurrent memory branches directly to full-attention layers inside Megatron-Core's `HybridModel` (Mamba + MoE + Attention). All MemT options default to disabled (`TransformerConfig.memt = None`), leaving existing models unchanged.

## Architecture

Each enabled attention layer uses `MemTSelfAttention` (selected via the compile-time `memt_hybrid_stack_spec` in `megatron/core/models/hybrid/hybrid_layer_specs.py`):

1. **Shared pre-attention input**: An explicit `TENorm` (`input_layernorm`) supplies identical normalized hidden states to native `TEColumnParallelLinear` QKV and `MemTMemoryBlock`.
2. **Stable Gated DeltaNet-2 (`stable_gdn2`)**:
   - Single fused `in_proj` produces memory Q, K, V and gate latents (erase `b`, write `w`, decay `f`, output `g`).
   - Erase and write gates default to dense (`rank=0`); decay and output gates default to low-rank (`rank=512`).
   - Per-channel log-decay biases are initialized from a log-uniform half-life distribution (`[128, 32768]` tokens by default) with per-head rate scales marked `_no_weight_decay = True`.
   - Under `stable_gdn2` with `stable_gdn2_sqrt_b=True`, normalized keys are scaled by `sqrt(sigmoid(b))` so erase and write share a symmetric key geometry while the recurrence uses unit erase (`b_eff = 1`).
3. **Forward/Commit Chunk Separation (`fixed_tokens_v1`)**:
   - Packed (`THD`) or unpacked (`SBHD`) sequences are partitioned into fixed-size chunks (default `chunk_tokens=2048`, `tail_policy="commit"` or `"drop"`).
   - Every token inside chunk `c` reads the memory state frozen at the start of chunk `c`; the chunk's writes commit to the sample state only after the chunk completes.
   - Consequently, empty memory states (first chunk with `initial_state=None`, `role="teacher"`, or `memory_enabled=False`) reproduce the exact backbone attention output.
4. **Fusion before shared `linear_proj`**:
   - `"attn_gate_mem_norm"`: `core_attn_out + MemTGatedRMSNorm(read, output_gate)`.
   - `"learnable_gate"`: `g * mem + (1 - g) * core_attn_out`, where `g = sigmoid(Linear(mem)) * write_indicator` preserves exact empty-memory parity.

## Kernels

- **PyTorch reference** (`megatron/core/transformer/memt/kernels/reference.py`): Works on CPU and CUDA in FP32/BF16 with both a per-token oracle and a chunked WY transition.
- **Triton WY scan** (`megatron/core/transformer/memt/kernels/triton_scan.py`): Fused Triton forward, bounded-workspace recompute, reverse scan, and batched-GEMM backward kernels supporting selectable FP32 tensor-core precision (`"tf32"`, `"tf32x3"`, `"ieee"`). Automatically falls back to the reference implementation on CPU or unsupported head dimensions.

## Parallelism & Training Optimizations

- **Context Parallelism (CP)**: `MemTHeadParallelContext` uses the explicit `cp` process group from `ProcessGroupCollection` to gather sequences, run head-sharded memory recurrences per rank, and all-to-all head columns back to local sequence coordinates.
- **Pipeline Parallelism (PP) & Recomputation**: Compatible with `HybridModel` custom pipeline layouts (`"|"`) and full/selective activation recomputation.
- **Backbone Freezing**: `freeze_backbone_except_memt(model)` freezes all non-MemT parameters; `get_memt_param_groups(model, ...)` constructs decay/no-decay optimizer groups; `seed_all_memt_from_backbone(model)` warm-starts memory Q/K/V weights from backbone `linear_qkv`.
- **Opt-in Core Optimizations (default `False`)**:
  - `ModelParallelConfig.use_gloo_p2p_shapes`: Exchanges variable-length PP tensor shapes over a CPU Gloo twin of `pp_group`, eliminating per-microbatch GPU-CPU synchronizations.
  - `TransformerConfig.cache_thd_cp_reorder_indices`: Caches Transformer Engine THD all-to-all chunk-reorder gather indices on the host per distinct `cu_seqlens` tensor.

## Checkpointing

- **Portable Delta Checkpoint**: `save_memt_delta_checkpoint` / `load_memt_delta_checkpoint` stores only trainable MemT weights in `memt_delta.safetensors` alongside `memt_config.json`, keyed by global 0-based layer index (`layers.<id>.memt_memory.<param>`) so checkpoints transfer cleanly across PP layouts.
- **Full Megatron Distributed Checkpointing**: `MemTMemoryBlock` is a standard `MegatronModule` submodule and participates directly in `sharded_state_dict()` and `dist_checkpointing.save` / `load`.

## Minimal Usage Example

```python
from megatron.core.models.hybrid.hybrid_layer_specs import memt_hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.memt import (
    MemTConfig,
    freeze_backbone_except_memt,
    seed_all_memt_from_backbone,
)

memt_cfg = MemTConfig(
    enabled=True,
    gdn_version="stable_gdn2",
    stable_gdn2_sqrt_b=True,
    head_mode="mha",
    erase_gate_rank=0,
    write_gate_rank=0,
    decay_gate_rank=512,
    output_gate_rank=512,
    fusion_mode="attn_gate_mem_norm",
    chunk_tokens=2048,
    tail_policy="commit",
)
config = TransformerConfig(
    num_layers=8,
    hidden_size=1024,
    num_attention_heads=8,
    num_query_groups=2,
    kv_channels=128,
    is_hybrid_model=True,
    hybrid_layer_pattern="ME*E|ME*E",
    memt=memt_cfg,
)
model = HybridModel(
    config=config,
    hybrid_stack_spec=memt_hybrid_stack_spec,
    vocab_size=1024,
    max_sequence_length=4096,
    hybrid_layer_pattern=config.hybrid_layer_pattern,
)
seed_all_memt_from_backbone(model)
freeze_backbone_except_memt(model)
```
