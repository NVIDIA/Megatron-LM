# About

Megatron training exposes the argument "--te-precision-config-file"
to allow experimentation with fine-grained control over the precision
of modules within a megatron network.

## Design Goals

The design aims to support configuration of the precision of linear
and grouped linear modules via the selection of a transformer engine
quantization recipe.

The fp8_autocast abstraction is already used to enable and disable a
single quantization recipe when evaluating the forward pass of a network.
This same mechanism is extended to execute targeted layers with the
desired quantization recipe, permitting mixed precision recipes.

The configurations function by optionally overriding the precision a module
would execute in. Not every module must have a configured override. Modules
are checked by module name against a sequence of patterns to determine if
an override recipe is applicable. By default, if the non-overridden precision
of a layer is non-quantized, as the primary desired use case is to customize
modules that are already quantized, and it is useful to respect other arguments
like `--first-last-layers-bf16`.

## Limitations

Parameter-storage precision is selected while each matched module is initialized.
`fp8_param` remains a boolean with a default of `false`; `null` is not supported.
Training retains this BF16 storage default. Set `inherit_model_init_context: true`
to inherit the enclosing storage policy, including `first_last_layers_bf16`,
instead of specifying `fp8_param` or `fp4_param` in that recipe.

To store a module's parameters in the recipe's own format (for example MXFP8 in an
FP4 model) while the enclosing policy still decides *whether* they are quantized,
combine `fp8_param: true` (or `fp4_param: true`) with
`param_storage_follows_model_init: true`: the parameters are quantized only when
the enclosing model-init context stores quantized parameters, so layers that
`first_last_layers_bf16` keeps in BF16, or the MTP block under `keep_mtp_in_bf16`, keep
BF16 parameters. Without it, an explicit `fp8_param: true` stores quantized parameters in
those layers too, in training and in inference. It cannot be combined
with `inherit_model_init_context`. See
`examples/quantization/fp4_experts_mxfp8_other_linears.yaml`, which keeps the routed
experts of an FP4 MoE model in FP4 and runs the other linears in MXFP8.

With `transformer_impl="inference_optimized"`, a matching MXFP8 recipe inherits
automatically when global MXFP8 parameter storage is enabled and the recipe omits
all three options: `fp8_param`, `fp4_param`, and `inherit_model_init_context`.
This is resolved from the original recipe before defaults are applied; the shared
recipe is not modified. Explicit `fp8_param: false` or
`inherit_model_init_context: false` disables automatic inheritance. BF16 recipes
and other backends retain their existing storage defaults. The inference exception
does not depend on gradient mode or `model.eval()`.

With `transformer_impl="inference_optimized"`, a linear whose local (tensor-parallel)
weight shard TE cannot store in MXFP8, because a dimension is not a multiple of 32, is
built in BF16 instead. If the MXFP8 storage policy selects it (the global policy, or a
per-module recipe, e.g. with `fp8_param: true`), it is quantized to MCore
MXFP8 storage when the checkpoint is converted for inference
(`quantize_model_to_mxfp8`), with its rows zero-padded for the GEMM, so the selected
module scope does not depend on the tensor-parallel size. See
`examples/quantization/mxfp8_moe_experts_and_ssm_in_proj.yaml` for an inference scope
that quantizes only the MoE experts and the SSM input projection.

The validation precision configurations rely on self.training. They have not
yet been verified compatible with cuda-graphs and/or activation recompute.

There are some decisions in megatron that are made using the TransformerConfig's
settings for fp4 and fp8, possibly including layer number rather than using the
quantization autocast context. The configured overrides do not inform these
decisions with the current implementation.

## Validation precision

It is supported to configure a different precision when evaluating against the
validation set (when module.training is False). When evaluating a quantization
recipe, having a consistent forward pass for evaluation versus a baseline isolates
the quality of learning from the ability to infer with the quantization.

## Recipe configuration

Recipe configurations are named entries in a "configs" dictionary.

These examples show an mxfp8 recipe, a bf16 recipe, an mxfp8 recipe that
evaluates in bf16, and an nvfp4 recipe that evaluates in bf16.
```
configs:
  mxfp8:
    transformer_engine_config_type: "TEQuantizationParams"
    training_recipe:
      fp8_quantization_recipe: "mxfp8"
  bf16:
    transformer_engine_config_type: "TEQuantizationParams"
    training_recipe: {}
  mxfp8_evaluate_bf16:
    transformer_engine_config_type: "TEQuantizationParams"
    training_recipe:
      fp8_quantization_recipe: "mxfp8"
    evaluation_recipe: {}
  nvfp4_evaluate_bf16:
    transformer_engine_config_type: "TEQuantizationParams"
    training_recipe:
      fp4_quantization_recipe: "nvfp4"
    evaluation_recipe: {}
```

For inference-optimized models with a matching global MXFP8 parameter policy,
these MXFP8 recipes automatically leave the enclosing model-init context in
control, including BF16 boundary layers. To request the same storage inheritance
for training, add `inherit_model_init_context: true` to the MXFP8 recipe. Otherwise
training keeps BF16 parameter storage while using MXFP8 compute. Use an explicit
`fp8_param` or `fp4_param` when the recipe should override the enclosing policy.

Recipes are selected by matchers. Currently implemented are glob style
expressions.

Matchers are ordered, and the first enabled matcher to match against
a module name chooses the config from the configs list.

In this example, assuming a default quantization recipe is enabled,
attention linear modules `linear_qkv` and `linear_proj` are selected
for the "bf16" recipe override and mamba mixer linear layers `out_proj`
and `in_proj` are selected for the "mxfp8" recipe override.

```
matchers:
  attn_qkv_bf16:
    config: "bf16"
    type: "glob"
    pattern: "*.linear_qkv"
    enabled: true
  attn_proj_bf16:
    config: "bf16"
    type: "glob"
    pattern: "*.linear_proj"
    enabled: true
  mamba_outproj_mxfp8:
    config: "mxfp8"
    type: "glob"
    pattern: "*mixer.out_proj"
    enabled: true
  mamba_inproj_mxfp8:
    config: "mxfp8"
    type: "glob"
    pattern: "*mixer.in_proj"
    enabled: true
```

Matches or modules that do not match to a configuration, and execute with their
default precision, will be logged so that quantization configurations can be
observed. Make sure to set `--logging-level` (to 20) in order to emit to logs.
