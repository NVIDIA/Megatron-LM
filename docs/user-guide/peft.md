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
python -m torch.distributed.run --nproc_per_node=2 examples/bridge/recipes/run_recipe.py \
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
| `sequence_parallel_input_regather` | `False` | Reduce retained activation memory for eligible column-parallel adapters by gathering the input again during backward. Falls back when sequence parallelism or the required layout is unavailable. |
| `a2a_experimental` | `False` | Enable the experimental all-to-all communication path for parallel adapters. |

LoRA follows `cfg.model.transformer.use_transformer_engine_op_fuser` for eligible
TE operation-fused branches at TP=1; there is no separate PEFT fuser setting.
Using `transformer_impl="transformer_engine"` alone does not enable operation fusion.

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
separate adapters for each local expert. All expert adapters currently require
expert tensor parallelism of one; expert parallelism greater than one is supported.
Grouped expert LoRA requires `transformer.use_transformer_engine_op_fuser=False`,
because whole-MLP fusion bypasses adapter forwards. Routed expert adapters also
require `moe_megakernel_backend=None`; shared expert adapters require
`use_grouped_gemm_for_shared_expert=False`. These fused paths access base weights
directly and bypass adapter forwards. Attention-only LoRA is not restricted by
these two settings. Per-expert and shared-outer
adapters do not yet support static expert rank-capacity buffers
(`moe_expert_rank_capacity_factor`). MoonEP (`moe_virtual_expert_load_balance`)
is unsupported for all native PEFT runs, including attention-only LoRA, because
frozen base expert weights have no gradient buffers.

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

Router LoRA is not yet supported; targeting the MoE router raises an error.

### FP8 and grouped execution

Set FP8 options on `cfg.model.transformer`, as for full-parameter training.
Per-expert adapters use Transformer Engine's public `GroupedLinear` API with
the original adapter-owned parameters; there is no second optimizer parameter
set. Eligible BF16 inputs use PyTorch's grouped GEMM. Unsupported shapes or
dtypes use the ordinary per-expert implementation.

The FP8 path supports current and delayed scaling, and MXFP8 on compatible
Blackwell hardware. Token batches are padded separately for each expert; empty
experts retain their FP8 slot so changing routing does not mix scaling history.
Shared-outer grouped adapter projections retain their non-FP8 computation.
MXFP8 requires both dimensions of each adapter weight matrix to be divisible
by 32. Smaller or unaligned ranks use the ordinary per-expert computation.

Delayed-scaling checkpoints also retain FP8 history for the frozen base and
the adapter helpers. Keep the same expert-parallel layout when resuming grouped
delayed-scaling adapters. Loading TE's pickled extra state may require its
`NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1` opt-in on some TE versions; enable that
only for checkpoints you trust. Current-scaling and MXFP8 helpers do not need
persistent scaling history.

## Selecting trainable weights

Use `cfg.model.freeze` with any config-driven training builder. For example, on
a VLM with separate vision, projector and language modules, freeze vision,
train the whole projector and adapt language attention with LoRA.

```python
from megatron.training.models import FreezeConfig
from megatron.training.peft import LoRAConfig

cfg.model.freeze = FreezeConfig(
    target_modules=["vision_model"],
    exclude_modules=["vision_projection"],
)
cfg.model.peft = LoRAConfig(target_modules=["language_model.*.linear_qkv"])
```

Both configs use the same matcher for `target_modules` and `exclude_modules`.
An unqualified name matches a leaf anywhere in the model. Dotted globs match
full paths. Within each config, exclusions take precedence over targets.

- `FreezeConfig.target_modules` freezes matching base weights.
- `FreezeConfig.exclude_modules` keeps matching weights eligible for full
  updates, including alongside LoRA. With LoRA, all other base weights stay
  frozen. Without LoRA, setting only `exclude_modules=["vision_projection"]`
  trains just the projector. If you specify freeze targets, unrelated weights
  retain their existing gradient settings.
- `LoRAConfig.exclude_modules` skips adapter insertion for matching modules.

Keep the two configs disjoint. Repeating a name or glob across configs raises
an error, even if the key appears in both exclusion lists. Different patterns
can also select the same weights. For example, a bare `linear_qkv` could match
vision attention as well as language attention. Training rejects any adapter
that would touch a weight selected by either freeze list. Scope LoRA targets
to the intended tower as shown above.

For freezing, use native names before wrapping. A module selects its entire
subtree. A parameter name such as `vision_projection.weight` selects just that
weight. Each freeze pattern must match somewhere across the pipeline.

For instance, Qwen 3.5 VL nests its mergers inside the vision encoder. To
freeze the encoder while keeping the mergers and language model trainable
in full-weight training, use

```python
cfg.model.freeze = FreezeConfig(
    target_modules=["vision_model"],
    exclude_modules=["vision_model.*merger*"],
)
cfg.model.peft = None
```

Freeze-only training saves ordinary full checkpoints.
Native LoRA checkpoints include any fully trained weights alongside adapters.
Restore with the same base and selection. HF adapter-only export rejects a
mixed checkpoint because it would omit those weights. Export the full restored
model instead.

### Migrating Bridge VLM recipes

Replace the old component flags with native paths. Inspect the model when
switching architectures since projectors can be nested in a vision encoder.
Saved training configs with disabled flags still load. MiniCPM-o translates
its legacy perception flags. For other active flags, the loader requests an
explicit migration so training cannot silently update frozen weights.

| Recipe goal | `FreezeConfig` arguments |
| --- | --- |
| Freeze Gemma 4 vision | `target_modules=["vision_tower"]` |
| Freeze Inkling 2 vision and projector | `target_modules=["vision"]` |
| Freeze MiniCPM-o vision and audio including projections (default) | `target_modules=["perception"]` |
| Train only Qwen 3.5 VL mergers | `target_modules=["*"], exclude_modules=["vision_model.*merger*"]` |

For forward-only runs, `cfg.train.freeze_all_layers = True` is shorthand for
`cfg.model.freeze = FreezeConfig(freeze_all=True)`. Both freeze adapters too.
When evaluating a mixed checkpoint, keep the original named selection and
use the training flag so the loader can identify the full weights to restore.

Keep `transformer.freeze_base_model_for_mtp` for MTP-only training. It also
controls backbone execution and router updates. Combining it with
`FreezeConfig`, forward-only training or LoRA raises a configuration error.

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
LoRA training does not support FSDP, meta-device initialization, FP4 compute,
GTP weight rematerialization, MIMO, or ModelOpt transformations. DoRA and MultiLoRA
are not supported. Bridge supports HF adapter export for adapter-only runs.

Use `transformer_impl="transformer_engine"` for inference with adapters.
The `inference_optimized` implementation is not supported: its fused projections
do not return the normalized inputs needed by the adapters.

QK clipping is incompatible with a frozen base: it changes weights that an
adapter-only checkpoint does not save. Deferred weight-gradient computation
is also not supported by the adapter wrappers. Set
`defer_embedding_wgrad_compute=False`: the frozen output head and shared-outer
adapters do not support embedding-gradient deferral.
Set `freeze_base_model_for_mtp=False`: its no-gradient backbone execution would
also disable gradients for newly attached backbone adapters.
For shared-expert adapters with TP greater than one, disable
`moe_shared_expert_overlap` or exclude the shared-expert projections. Explicitly
targeting `output_layer` is not supported with `mtp_detach_heads=True`.
Adapting MLA's `linear_q_up_proj` requires `use_fused_mla_q_uproj=False`, because
that fused kernel reads the base weights directly and bypasses adapters.
