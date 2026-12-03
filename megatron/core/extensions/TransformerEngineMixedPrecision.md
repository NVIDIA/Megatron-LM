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

With `transformer_impl="inference_optimized"`, a matching MXFP8 recipe inherits
automatically when global MXFP8 parameter storage is enabled and the recipe omits
all three options: `fp8_param`, `fp4_param`, and `inherit_model_init_context`.
This is resolved from the original recipe before defaults are applied; the shared
recipe is not modified. Explicit `fp8_param: false` or
`inherit_model_init_context: false` disables automatic inheritance. BF16 recipes
and other backends retain their existing storage defaults. The inference exception
does not depend on gradient mode or `model.eval()`.

With the distributed optimizer and `--fp4-param-gather`, a recipe that stores its
weights as MXFP8 (`fp8_param: true`) also needs `--reuse-grad-buf-for-mxfp8-param-ag`.
The NVFP4 weights then get a parameter buffer of their own: they keep their packed
parameter buffer and are quantized by the optimizer, while the MXFP8 weights'
data-parallel all-gather moves BF16 values through the gradient buffer and each rank
quantizes them afterwards, as in a pure MXFP8 run. Without the flag nothing would
refresh the MXFP8 weights from the optimizer's master weights, so this combination
is rejected at startup. An optimizer checkpoint written before a recipe changed its
storage format does not match the new buffer layout.

With GTP weight rematerialization, a quantized recipe that keeps high-precision
storage (the training default) makes GTP all-gather the weight in high precision
in forward and in backward, and the layer quantizes the gathered weight on every
use, with a quantized copy kept per module. This works, and a warning at startup
lists the affected weights; storing them quantized (`fp8_param` / `fp4_param`)
avoids it.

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

This recipe stores its weights as MXFP8 in an NVFP4 run. Their data-parallel
synchronization still stages BF16 values through the gradient buffer and quantizes
them afterwards, as described above, but they are stored in MXFP8 and, with GTP,
all-gathered and materialized in MXFP8 instead of BF16. See the limitation above for
the flag it requires.
```
configs:
  mxfp8_stored:
    transformer_engine_config_type: "TEQuantizationParams"
    training_recipe:
      fp8_quantization_recipe: "mxfp8"
      fp8_param: true
```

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
