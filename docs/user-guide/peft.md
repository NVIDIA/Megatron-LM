# Parameter-Efficient Fine-Tuning (PEFT)

Parameter-efficient fine-tuning adapts a pretrained model by training a small
set of additional parameters while keeping the base model weights frozen.
Megatron-LM supports low-rank adaptation (LoRA), which adds two trainable
low-rank matrices to selected linear projections. This reduces the memory
needed for gradients and optimizer state, and produces smaller checkpoints
than full-parameter fine-tuning.

## Configure LoRA

Start with a training recipe whose model configuration and tokenizer match your
pretrained checkpoint. Configure your fine-tuning dataset through `cfg.data`,
then set `cfg.model.peft` before returning its `PretrainConfigContainer`.
Adapter settings are serialized with the model config; base loading and checkpoint
policy remain in the training container:

```python
from megatron.training.peft import LoRAConfig

cfg.model.peft = LoRAConfig(
    target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"],
    dim=16,
    alpha=32,
    dropout=0.1,
)
cfg.checkpoint.pretrained_checkpoint = "/checkpoints/base_model"
cfg.checkpoint.ckpt_format = "torch_dist"
cfg.checkpoint.save = "/checkpoints/adapters"
cfg.checkpoint.load = "/checkpoints/adapters"
cfg.checkpoint.save_interval = 100
cfg.checkpoint.finetune = False
```

`pretrained_checkpoint` is required and must point to a native Megatron
checkpoint containing the base model weights. Use a separate directory for
adapter checkpoints so you retain the original base model.

Launch your recipe with the same runner used for full-parameter training. For
example, if your factory is `lora_recipe()` in `my_recipes.py`, run from the
repository root with that module on your Python path:

```bash
python -m torch.distributed.run --nproc_per_node=2 scripts/run_recipe.py \
    --recipe my_recipes:lora_recipe
```

Choose the GPU count and parallelism settings to match your recipe. The training
loop loads the base weights, freezes them, and attaches the adapters before
constructing the optimizer. You do not need a separate PEFT training loop.

### LoRA parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dim` | `32` | Adapter rank. Larger values increase the number of trainable parameters. |
| `alpha` | `32.0` | Adapter output is scaled by `alpha / dim`. |
| `dropout` | `0.0` | Dropout probability on the adapter branch. |
| `dropout_position` | `"pre"` | Apply dropout before (`"pre"`) or after (`"post"`) the low-rank projections. |
| `lora_A_init_method` | `"xavier"` | Input projection initialization: `"xavier"`, `"normal"`, `"kaiming"`, or `"zero"`. |
| `lora_B_init_method` | `"zero"` | Output projection initialization, using the same choices. Zero initialization leaves the initial model output unchanged. |
| `lora_dtype` | `None` | Follow the base layer's dtype. An explicit dtype must match model precision or be `torch.float32`. |

### Choose target modules

By default, LoRA targets these projections:

| Target | Projection |
|--------|------------|
| `linear_qkv` | Fused query, key, and value attention projection |
| `linear_proj` | Attention output projection |
| `linear_fc1` | First MLP projection, including fused gate/up projections in gated MLPs |
| `linear_fc2` | Second MLP projection |

Use module names to target all matching layers, or full-path wildcard patterns
to select specific layers. `exclude_modules` takes precedence over targets:

```python
cfg.model.peft = LoRAConfig(
    target_modules=["linear_qkv", "linear_proj"],
    exclude_modules=["*.layers.0.*"],
    dim=16,
    alpha=32,
)
```

### Independent adapters for fused projections

The default adapter operates on the fused QKV or gate/up projection. To train
independent adapters for those components while leaving the base projections
fused, enable the corresponding canonical options:

```python
cfg.model.peft = LoRAConfig(
    canonical_qkv_projections=True,
    canonical_mlp_projections=True,
    target_modules=[
        "linear_q", "linear_k", "linear_v",
        "linear_proj", "linear_fc1_gate", "linear_fc1_up", "linear_fc2",
    ],
    dim=16,
    alpha=32,
)
```

You can also use `linear_qkv` to select all three Q/K/V components, or
`linear_fc1` to select both gate/up components. Independent QKV adapters require
at least one query group per tensor-parallel rank. Independent gate/up adapters
require a dense gated MLP.

### Mixture-of-experts adapters

For grouped expert MLP layers, `share_expert_adapters=True` shares an adapter
across local experts on each expert-parallel rank. Set it to `False` to create
separate adapters for each local expert; this requires expert tensor parallelism
of one.

To share only the outer projections, set `experts_shared_outer_loras=True`:

- Gate/up (`linear_fc1`): share A across experts; keep a separate B per expert.
- Down (`linear_fc2`): keep a separate A per expert; share B across experts.

This option takes precedence over `share_expert_adapters` for grouped expert
layers and requires expert tensor parallelism of one. Its per-expert grouped
GEMM requires PyTorch's `torch._grouped_mm`, FP16/BF16 adapters, and projection
dimensions (including the effective LoRA rank) divisible by eight.

Set `normalize_moe_lora=True` to use rank `dim // moe_router_topk` for expert
layers while retaining the full rank for non-expert layers. In this mode,
`dim` must be divisible by `moe_router_topk`.

## Save and resume training

Adapter checkpoints contain adapter weights and training state, not a complete
copy of the frozen base model. Keep the base checkpoint available throughout
training and when resuming.

To resume, keep `pretrained_checkpoint` pointed at the same base model and
`load` pointed at the adapter checkpoint directory. With `load` and `save` set
to the same directory as above, rerun the same command: if a checkpoint exists,
training reloads the base weights and restores the adapters, optimizer,
scheduler, RNG state, and training progress.

Leave `checkpoint.finetune=False`. Loading the base already uses weights-only
semantics; setting `finetune=True` would conflict with restoring the adapter
run's training state. Also retain optimizer and RNG checkpoint saving/loading
if you need a complete training resume.

## Supported configurations

Use a builder-backed model configuration and `torch_dist` checkpoints. Native
LoRA training does not support FSDP, meta-device initialization, FP8/FP4 compute,
GTP weight rematerialization, or ModelOpt transformations. DoRA and MultiLoRA
are not supported. Adapter checkpoint import/export to Hugging Face and a
checkpoint merge workflow are not provided.

QK clipping is incompatible with a frozen base: it changes weights that an
adapter-only checkpoint does not save. Transformer Engine op fusion and deferred
weight-gradient computation are also not supported by the adapter wrappers.
For shared-expert adapters with TP greater than one, disable
`moe_shared_expert_overlap` or exclude the shared-expert projections. Explicitly
targeting `output_layer` is not supported with `mtp_detach_heads=True`.
