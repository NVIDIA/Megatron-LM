<!---
   Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# MemT-1.0-Pro Native Memory Training (Megatron Bridge)

MemT-1.0-Pro attaches trainable recurrent memory branches directly to full-attention layers inside Megatron-Core's `HybridModel` (Mamba + MoE + Attention). The entire implementation lives self-contained under `megatron/bridge/models/memt/` with no changes to `megatron/core/`.

## Architecture

Each enabled attention layer uses `MemTSelfAttention` (selected via the compile-time `memt_hybrid_stack_spec` in `megatron/bridge/models/memt/modeling/layer_specs.py`):

1. **Shared pre-attention input:** An explicit `TENorm` (`input_layernorm`) supplies identical normalized hidden states to native `TEColumnParallelLinear` QKV and `MemTMemoryBlock`.
2. **Stable Gated DeltaNet-2 (stable GDN2):**
   - Single fused `in_proj` produces memory Q, K, V and gate latents (erase, write, decay, output).
   - Erase and write gates default to dense (rank 0); decay and output gates default to low-rank (rank 512).
   - Per-channel log-decay biases are initialized from a log-uniform half-life distribution in [128, 32768] tokens and preserved in FP32 via `mark_keep_in_fp32`.
   - Under stable GDN2 with `stable_gdn2_sqrt_b=True`, normalized keys are scaled by sqrt(sigmoid(b)) with unit erase in the recurrence.
3. **Forward/commit chunk separation:**
   - Packed (THD) or unpacked (SBHD) sequences are partitioned into fixed-size chunks (default chunk size 2048, commit or drop tail policy).
   - Every token inside a chunk reads the memory state frozen at the chunk start and commits writes after the chunk completes. Empty memory states (first chunk without initial state, teacher role, or memory disabled) reproduce backbone `SelfAttention` bit-for-bit.
   - Custom per-microbatch layouts can be bound via `memt_layout_scope(layout)` without modifying Core's `PackedSeqParams`.
4. **Fusion before shared `linear_proj`:** Supports additive fusion (`attn_gate_mem_norm`) and gated fusion (`learnable_gate`).

## Kernels & Parallelism

- **Triton WY scan (`modeling/kernels/triton_scan.py`):** Block-parallel WY forward scan, bounded-workspace recompute, reverse scan, and batched-GEMM backward with selectable FP32 tensor-core precision (TF32, TF32x3, or IEEE) and automatic PyTorch reference fallback.
- **Context, Pipeline, and Expert Parallelism:** `MemTHeadParallelContext` shards memory heads across `ProcessGroupCollection.cp` for contiguous THD and zigzag SBHD inputs; `MemTModelBuilder` constructs standard Core `HybridModel` stages supporting PP, EP, and activation recomputation.
- **Training & Checkpointing:** `freeze_backbone_except_memt`, `get_memt_param_groups`, `seed_all_memt_from_backbone`, portable safetensors delta checkpoints (`save_memt_delta_checkpoint` / `load_memt_delta_checkpoint`), native `sharded_state_dict`, and `MemTBridge` (extending `Nemotron3Bridge`).

## Minimal Usage Example

```python
from megatron.bridge.models.memt import (
    MemTConfig,
    MemTModelBuilder,
    MemTModelConfig,
    MemTTransformerConfig,
    freeze_backbone_except_memt,
    seed_all_memt_from_backbone,
)
from megatron.core.process_groups_config import ProcessGroupCollection

model_cfg = MemTModelConfig(
    transformer=MemTTransformerConfig(
        num_layers=8,
        hidden_size=1024,
        ffn_hidden_size=2048,
        num_attention_heads=8,
        num_query_groups=2,
        kv_channels=128,
        memt=MemTConfig(enabled=True),
    ),
    hybrid_layer_pattern="ME*E|ME*E",
    vocab_size=1024,
    seq_length=4096,
)
model_cfg.finalize()
pg = ProcessGroupCollection.use_mpu_process_groups()
model = MemTModelBuilder(model_cfg).build_model(pg_collection=pg)
seed_all_memt_from_backbone(model)
freeze_backbone_except_memt(model)
```
