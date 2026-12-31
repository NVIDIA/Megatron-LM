# GDN and KDA Elementwise Fusion

GDN-family layers have two independent, opt-in `TransformerConfig` options:

| Option | Fused operations | Default |
| --- | --- | --- |
| `gdn_pre_gated_delta_rule_fusion` | Causal convolution, SiLU, layout transforms, Q/K L2 normalization, head expansion, beta and decay preparation | `False` |
| `gdn_gated_output_norm_fusion` | Output RMSNorm and SiLU (GDN) or sigmoid (KDA) gating after the gated delta rule | `False` |

Both options support the `gdn` attention variant, including the deprecated
`gated_delta_net` alias, and the `kda` variant. They can be enabled independently or
together. KDA's pre-GDR fusion runs the same streamed kernels through its own wrapper
(`megatron/core/fusions/fused_pre_kda.py`); it is rejected under `deterministic_mode`
and with `kda_two_stage_gates`, which normalize Q/K inside the recurrence kernel. The
linear-attention recurrence and output projection retain their existing
implementations. The post-GDR implementation is adapted from Layali Rashid's
[output-gating fusion in PR #7368](https://github.com/NVIDIA/Megatron-LM/pull/7368).
Its post-GDR kernels operate on local tensor shapes and strides, including
multi-batch projection views and heads redistributed by context parallelism.

For example, configure a supported BF16 GDN model with:

```python
config = TransformerConfig(
    # ... model dimensions and other training options ...
    experimental_attention_variant="gdn",
    gdn_pre_gated_delta_rule_fusion=True,
    gdn_gated_output_norm_fusion=True,
)
```

For KDA, set `experimental_attention_variant="kda"`; both fusion options apply, and
`gdn_pre_gated_delta_rule_fusion=True` requires `kda_two_stage_gates=False`.
KDA uses sigmoid gating regardless of the convolution activation. Its fused
forward computes `RMSNorm(x) * sigmoid(gate)`; backward uses
`sigmoid(gate) * (1 - sigmoid(gate))` for the gate derivative. Both variants share
the layout-aware kernel and select their gate formula at compile time. Existing
KDA head-count and head-dimension constraints still apply.

## KDA preprocessing modes

Enable fused KDA preprocessing with `--gdn-pre-gated-delta-rule-fusion`.
Use `--kda-pre-gdr-mode` on the CLI or `kda_pre_gdr_mode` in the model
configuration to choose one mode.

| Mode | Behavior |
| --- | --- |
| `regular` (default) | Use the standard fused kernels. Leaving fusion disabled preserves unfused behavior. |
| `fast` | Use rolling convolution on supported packed layouts and regular fusion elsewhere. |
| `memory-efficient` | Release materialized preprocessing outputs and rebuild them before backward. |

The `fast` path expects contiguous BF16 QKV, batch size one, head
dimension 128, an even number of local heads, a width-four BF16 filter and
a local token count divisible by 32. Other layouts use the regular fused
kernels. Each warp moves a four-token window across two heads. Forward saves
the same post-SiLU QK as regular fusion. Backward consumes the QKV output
gradients directly and retains only three rows of SiLU gradients for the CP
boundary correction. It reuses the existing halo exchange and masks taps at
document boundaries. FP32 filter-gradient accumulation uses atomic adds.
As with regular fusion, deterministic mode is unsupported.

## KDA activation memory controls

The F and output norm checkpoints work with all three modes. Use `recompute_granularity="selective"`
for entries in `recompute_modules`.

| Control | Replayed operations |
| --- | --- |
| `"kda_f_proj"` in `recompute_modules` | The low-rank F expansion (`f_b_proj`). Keeps the narrow latent from `f_a_proj`. |
| `"gdn_norm_out"` in `recompute_modules` | Output gating, normalization and layout restoration. Compatible MXFP8 output projections retain a reference to the original input so that its storage can be released. |
| `"gdn"` in `recompute_modules` | The whole KDA module. Mutually exclusive with `kda_f_proj` and `gdn_norm_out`. |

For example, add both selective checkpoints to memory-efficient preprocessing
with the following training arguments.

```bash
--gdn-pre-gated-delta-rule-fusion --kda-pre-gdr-mode memory-efficient \
--recompute-granularity selective --recompute-modules kda_f_proj gdn_norm_out
```

Omit `--kda-pre-gdr-mode memory-efficient` to use regular fused preprocessing with
the same selective checkpoints. Memory-efficient preprocessing skips saving
the convolution activations and releases materialized outputs including Q, K
and V after the forward consumers finish. It reuses the received convolution
boundary per microbatch. When multiple checkpoints are enabled, they restore
F, preprocessing outputs and the output norm in that order. Whole KDA or full
layer recomputation takes precedence over the preprocessing checkpoint.

All three preprocessing modes use the following optimizations automatically.

- Compatible Transformer Engine input projections share MXFP8 storage with
  independent gradient edges to the original activation. Sequence parallelism,
  precision overrides and linears configured to save the original input use
  the regular projection path.
- At batch size one, contiguous standalone decay and gate projections can
  use views in the recurrence layout. Only beta needs an elementwise kernel.
  The preprocessing checkpoint preserves aliased inputs. Savings from F
  recomputation depend on whether downstream operations keep the expanded
  projection storage or make a separate copy.

## Post-GDR requirements

The post-GDR fusion checks its requirements on **every forward**, including
selective output-norm recomputation. When enabled, unsupported inputs raise
`ValueError`; there is no silent fallback. Disable the option to use the
existing unfused path.

The supported configuration requires:

- `deterministic_mode=False`;
- an `RMSNorm` output normalization module; GDN also requires SiLU/Swish activation;
- nonempty CUDA BF16 or FP16 recurrence output;
- matching output and gate shapes `[batch, sequence_length, local_heads, head_dim]`
  with a power-of-two head dimension;
- a gate in the activation dtype or FP32 and a contiguous BF16, FP16 or FP32
  RMSNorm weight of length `head_dim`, all on the same CUDA device.

The gate may be a strided view into the input projection. Fusion consumes
that view directly, including separate batch and sequence strides; it does
not materialize a contiguous copy. Strided recurrence outputs are supported
as well. Outputs and returned input gradients are contiguous in logical order.
Context parallelism retains the existing communication before and after this
local operation, and the existing GDN/TP/CP shape constraints still apply. The checks
inspect tensor metadata without synchronizing CUDA. Post-GDR fusion can
process packed sequences because normalization and gating operate per token;
the existing GDN packed-sequence checks still apply.

`MCORE_GDN_FUSION` is not used. Select the feature through
`TransformerConfig.gdn_gated_output_norm_fusion` (or the corresponding
`--gdn-gated-output-norm-fusion` training argument).

## Execution and numerical behavior

Pre-GDR fusion runs inside `forward_pre_attn_and_core_attn`, which returns
the normalized recurrence result. `forward_post_core_attn` applies the
output projection. The ordinary `forward` preserves inference dispatch and
uses these stages for training. Selective `gdn_norm_out` recomputation keeps
its existing checkpoint lifecycle. KDA keeps its atomic `forward`; the post-GDR
fusion applies inside its gated output norm on the same CP/TP layout.

Pre-GDR Q/K parity tests use `atol=1e-3` and `rtol=8e-3` to allow adjacent
BF16 values from different fused and unfused L2 reduction orders. The relative
tolerance covers one BF16 ULP for normal values (`2**-7` near a power of two);
the other pre-GDR outputs retain their existing per-output tolerances.

Pre-GDR Q/K parity tests use `atol=1e-3` and `rtol=8e-3` to allow adjacent
BF16 values from different fused and unfused L2 reduction orders. The relative
tolerance covers one BF16 ULP for normal values (`2**-7` near a power of two);
the other pre-GDR outputs retain their existing per-output tolerances.

The post-GDR kernels preserve the activation-dtype RMSNorm materialization boundary
before the FP32 gating multiply, and round the gradient entering RMSNorm to the
activation dtype. They support first-order autograd only.
Floating-point operation ordering can differ from the unfused path;
correctness tests do not establish bitwise equivalence or training
convergence. Enabling either fusion is incompatible with deterministic mode.
