# MAGI-2 Preview DiT training examples

This directory covers native training for the MAGI-2 Preview multistream MoE DiT
(40 layers, four mHC streams, 256 experts per each of 12 latent MoE heads).
It does not train the text encoder, video/audio VAEs, downstream super-resolution
stages or inference pipelines.

The implementation and parameter mappings follow the official
[MAGI-2 source](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)
and [released weights](https://huggingface.co/sand-ai/MAGI-2-preview)
(inspected weight revision `2dea51b64db47ee5b4402d36fd90829a0c58913b`).

**Validation status:**
- **Checkpoint conversion (`expert_projection_units_v2`)**: strict metadata checks,
  bounded CPU tests, native DCP read/write, streaming CPU conversion
  (`113,934,732,336` parameters across `1,370` native state entries), and
  full-model TE meta-device inventory pass.
- **Full-model distributed training bringup**: `full.yaml` (`TP=PP=CP=1`, `EP=8`,
  MFSDPv2 `optim_grads_params`, `MBS=1`, `GBS=64`, full layer recomputation)
  strictly loads all `113.93B` pretrained weights and runs multi-step updates on
  cached `wan22_preview` samples (`512x896`, 17 frames) with finite gradients and
  monotonically decreasing video/audio flow-matching losses.
- **Open gates**: end-to-end 40-layer free-routing numerical parity against the
  released inference implementation remains open due to top-k boundary tie
  sensitivity across `256 experts x 12 heads` (single-layer parity and fixed-route
  40-layer parity pass).

## Complete training configurations

All training examples select a complete grouped CLI YAML through
`pretrain_dit.py --yaml-cfg`. The seven sections are `model`, `data`, `noise`,
`training`, `parallel`, `checkpoint` and `logging`. Keys are native CLI option
names written with underscores; list-valued options use YAML lists.

| Configuration | Architecture | Intended placement |
| --- | --- | --- |
| `full.yaml` | 40 layers, width 3072, 24 attention heads, 256 experts per each of 12 MoE heads, top-6, four mHC streams | Multi-node (`EP=8`, `CP=1`, `GBS=64`, MFSDPv2) |
| `debug_1gpu.yaml` | Proxy: 6 layers, width 192, `3 x 64` attention heads, 4 experts per each of 12 MoE heads, top-2, four mHC streams | Single GPU, random initialization |

Each YAML sets a `65,536`-token capacity; actual cache geometry and prompt
length determine the packed document token count, and oversized samples are
rejected.

## Cache preparation (`wan22_preview`)

`pretrain_dit.py` consumes pre-encoded `wan22_preview` caches (`48`-channel
Wan2.2 video latents, `64`-channel Stable Audio latents, and `5120`-dim
Qwen3.5-27B text embeddings). Single-stream H3 caches use different codecs and
are rejected by `UltraVideoDataset(..., cache_profile="wan22_preview")`.

To encode a clip subset with locally downloaded official encoders:

```bash
python -m examples.dit.magi2_preview.preprocess_data \
    --reference-repo /shared/MAGI-2-preview \
    --checkpoints /shared/weights/MAGI-2-preview \
    --videos /shared/ultravideo/clips \
    --captions /shared/ultravideo/captions.csv \
    --output-root /shared/data/magi2_preview
```

## Strict model-only checkpoint conversion

Supply the official `preview/` safetensors directory and its matching
`configs/magi2_preview.json` from the pinned official source repository.
The converter does not instantiate the full model.

For metadata inspection only:

```bash
python -m examples.dit.magi2_preview.convert_checkpoint \
    --source /shared/weights/MAGI-2-preview/preview \
    --config /shared/MAGI-2-preview/configs/magi2_preview.json \
    --validate-only
```

Conversion runs on CPUs with Gloo into a **new** output directory:

```bash
OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m examples.dit.magi2_preview.convert_checkpoint \
    --source /shared/weights/MAGI-2-preview/preview \
    --config /shared/MAGI-2-preview/configs/magi2_preview.json \
    --output /shared/checkpoints/magi2_preview_native
```

Conversion validates exact key coverage, shapes, BF16/FP32 precision, shard
paths, header offsets, index totals, derived RoPE frequencies and finite router
buffers. `attention.sinks` (`[1, heads]`) maps to
`attention.core_attention.softmax_offset` (`[heads]`), and source
`moe_mlp.{W_gate,W_up,W_down}` map without transposition to child FSDP units
`moe_mlp.{gate_proj,up_proj,down_proj}.weight`. By default, `expert_bias_ema`
populates effective `expert_bias` (`--router-bias-source main` selects raw bias).

## Launching training

### Full 113.93B model (8 nodes x 8 GPUs)

Run from the Megatron-LM repository root on 8 nodes (`NODE_RANK=0..7`):

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DATA_PATH=/shared/data/magi2_preview
export PRETRAINED_CHECKPOINT=/shared/checkpoints/magi2_preview_native
export OUTPUT_DIR=/shared/outputs/magi2_preview_finetune
export MASTER_ADDR=node0.example.org MASTER_PORT=29500 NODE_RANK=0
export NVTE_FUSED_ATTN=1 NVTE_FLASH_ATTN=0 NVTE_UNFUSED_ATTN=0
export CUDA_DEVICE_MAX_CONNECTIONS=8

python -m torch.distributed.run --nnodes=8 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    pretrain_dit.py --yaml-cfg examples/dit/magi2_preview/full.yaml \
    --data-path "$DATA_PATH" --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" \
    --tensorboard-dir "$OUTPUT_DIR/tensorboard"
```

### Single-GPU representative debug proxy

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    NVTE_FUSED_ATTN=1 NVTE_FLASH_ATTN=0 NVTE_UNFUSED_ATTN=0 \
    python -m torch.distributed.run --standalone --nproc-per-node=1 \
    pretrain_dit.py --yaml-cfg examples/dit/magi2_preview/debug_1gpu.yaml \
    --data-path /shared/data/magi2_preview \
    --save /shared/outputs/magi2_preview_debug/checkpoints
```

## Bounded converter checks

```bash
python -m unittest examples.dit.magi2_preview.test_checkpoint_conversion
```
