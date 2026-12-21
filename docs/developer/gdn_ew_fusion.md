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

## Memory-efficient KDA preprocessing

For training with fused KDA preprocessing, enable
`kda_pre_gdr_memory_efficient=True` (`--kda-pre-gdr-memory-efficient`).
The default is off. This option requires the KDA variant and
`gdn_pre_gated_delta_rule_fusion=True`.

The checkpoint retains the inputs to preprocessing and the received convolution
boundary per microbatch. After the last forward consumer finishes, it releases
the storage of the materialized outputs, including Q, K and V saved by the
recurrence. It restores those tensors and the SiLU intermediates before
backward. The recurrence and context-parallel boundary exchange run only once.

The memory policy also applies the following optimizations where supported.

- For a narrow F projection, save the low-rank activation and replay its
  expansion. Skip this optimization with headwise CP across ranks, sequence
  parallelism or FP4 to avoid repeating collectives or changing precision.
- Under MXFP8 autocast, compatible Transformer Engine linears can share one
  quantized BF16 input. Each projection still contributes its own gradient
  to the residual stream. Sequence parallelism, precision overrides and
  linears configured to save their original input retain the normal path.
- With chunkwise CP, fused output norm and MXFP8, recompute the gated output
  norm and have the output projection save a reference to its original input.
  This lets the checkpoint release the input without a separate quantized
  copy staying live. The gate is restored before the norm.
- With contiguous, separate projections at batch size one, view the decay
  and output gate in the recurrence layout. Only beta needs an elementwise
  kernel. A view that aliases a checkpoint input retains its storage.

Whole-module selective `gdn` or full-layer recomputation takes precedence.
Evaluation and no-grad execution do not create a preprocessing checkpoint.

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
