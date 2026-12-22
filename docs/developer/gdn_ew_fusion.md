# GDN and KDA Elementwise Fusion

GDN-family layers have two independent, opt-in `TransformerConfig` options:

| Option | Fused operations | Default |
| --- | --- | --- |
| `gdn_pre_gated_delta_rule_fusion` | Causal convolution, SiLU, layout transforms, Q/K L2 normalization, head expansion, beta and decay preparation | `False` |
| `gdn_gated_output_norm_fusion` | Output RMSNorm and SiLU (GDN) or sigmoid (KDA) gating after the gated delta rule | `False` |

Both options support the `gdn` attention variant, including the deprecated
`gated_delta_net` alias, and the `kda` variant. They can be enabled independently or
together. By default KDA uses the streamed preprocessing kernels through
`megatron/core/fusions/fused_pre_kda.py`. KDA preprocessing fusion is incompatible
with `deterministic_mode` and `kda_two_stage_gates`. The fusion flags alone
leave the recurrence and output projection unchanged.

The post-GDR implementation is adapted from Layali Rashid's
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

## Persistent KDA recurrence (experimental)

The default recurrence is FLA. For packed THD training on a single Blackwell
SM100/SM103 NVLink domain, select `--kda-gdr-backend persistent`. Use BF16,
128-wide heads, contiguous chunkwise CP > 1, and safe gates with a lower bound
in [-5, 0). Two-stage gates and deterministic mode are unsupported. Use FLA
for inter-node CP.

This backend uses PyTorch symmetric memory and internal FROST functions from
`nvidia-cudnn-frontend==1.32.0` with CUTLASS DSL 4.8.0 and TVM FFI. Warm up
eagerly on all ranks before graph capture. Use one CUDA stream per CP group.
Ranks must agree on sequence boundaries and the order of calls.

For contiguous inputs and output gradients, the steady-state recurrence
launches one grid per direction. Each block processes a document and a head.
An interior rank overlaps the boundary transition with its incoming state
transfer. Backward reuses the transposed transition. The two private FROST
modules in `megatron/core/fusions/kda/` are inlined into the backward grid.
BF16 state checkpoints every 16 tokens take about 3 GiB per layer for 96 heads
and 16,384 local tokens, plus padding for partial chunks.

With CuTe preprocessing, `--kda-gdr-qk-l2norm` moves Q/K normalization into
the recurrence and skips the saved Q/K boundary rows. Both modes use epsilon
1e-6. The default rounds normalized Q/K to BF16 before decay. The opt-in
path keeps them in FP32 through decay. Keep the setting fixed when comparing
training runs.

With fused output norm and a local TE MXFP8 projection, the persistent path
can produce both GEMM operands and their scales directly from gated RMSNorm.
This requires contiguous BF16 activations, batch size one, TP1, local lengths
divisible by 128, and no sequence parallelism or output-norm recomputation.
Other supported layouts use the ordinary gated norm and projection.

## CuTe DSL backend for KDA preprocessing

With `--gdn-pre-gated-delta-rule-fusion` enabled, select
`--kda-pre-gdr-backend cute` to use the Blackwell SM10x implementation.
The default backend is `triton`. The CuTe backend requires the CUDA Python driver
bindings and CUTLASS CuTe DSL with TVM FFI support (tested with CUTLASS DSL 4.5.2).
These imports are local to the CuTe path.

Use packed THD with contiguous chunkwise context parallelism (CP > 1),
a local token count divisible by 32, and pairs of 128-wide heads per rank.
Use separate, contiguous BF16 projections (set `kda_f_lora_rank` or
`kda_gate_lora_rank`), a bias-free width-four convolution and Q/K L2 normalization.
The backend checks the layout and rejects unsupported inputs. Filter gradient
accumulation uses FP32 atomics and is incompatible with deterministic mode.

The main forward grid computes the causal convolution, SiLU and beta sigmoid.
By default it also normalizes Q/K, and the backward grid reconstructs Q/K SiLU
in registers except for three saved rows at the CP boundary. When the
recurrence owns Q/K normalization, the convolution uses four elements per
lane and skips that reconstruction. Both paths keep the existing neighbor
exchanges, boundary gradient correction, weights and checkpoint layout.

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
