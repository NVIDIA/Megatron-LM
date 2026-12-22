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

## Experimental NVLink backend for KDA recurrence

Use `--kda-gdr-backend nvlink` for packed BF16 KDA training with 128-dimensional
heads on Blackwell SM10x. Use contiguous chunkwise CP across GPUs with direct
peer access on one host. This requires PyTorch symmetric memory, Triton and
the FLA 0.5.2 chunk APIs. Keep the default `fla` backend for inter-node CP.
The choice of preprocessing backend is independent.

Use normalized Q/K, safe gates with a lower bound in [-5, 0), and a single
CUDA stream per CP group. Run the first call eagerly on all ranks. Each rank
must execute the same ordered calls with the same global sequence boundaries.
The same mailbox is reused for forward and backward. The first use allocates
two FP32 state matrices per source rank and head, plus readiness flags.

Local chunk factors still use FLA. The state scan publishes the last document's
contribution to its consumers directly from the producing thread blocks.
A document spanning a complete intermediate shard needs an affine map as
well. The consumer folds those maps in sequence order, then runs its local
recurrence. The reverse scan exchanges the roles of the two document ends.
No state crosses a document boundary, even for sub-chunk documents.

This backend keeps chunk states and WY factors for backward. For local length
T and H heads, the extra live activation storage relative to recomputing FLA
is approximately 2048 T H bytes for full chunks. Short final chunks each
allocate a full 128 by 128 BF16 state per head.

### cuDNN recurrence on the same NVLink domain

Select `--kda-gdr-backend cudnn_nvlink` for the cuDNN recurrence with the same
input layout, hardware, stream and warmup requirements. This path needs the
KDA summary operators in `nvidia-cudnn-frontend` (tested with 1.32.0 and
CUTLASS DSL 4.8). Deterministic mode is unsupported.

A document confined to one rank needs no transfer. A document spanning two
ranks needs only a state in forward and its gradient in backward. A rank
strictly inside a longer document computes a transition matrix once and
retains it for backward. The forward state update is `S @ M + H`. Backward
uses `dS @ M.T + G`, so cuDNN only computes G in the reverse summary.
Peer writes and a local Triton scan replace a group-wide gather in both
directions. Each FP32 state or transition occupies 64 KiB per head.

When a shard starts with a short continuation followed by other documents,
the default schedule evaluates the independent documents first. It can send
the last state to the next rank before receiving the leading document's
initial state. The two passes share the original token extent so changing
the split position does not require a new cuDNN plan.

By default cuDNN regenerates chunk states during backward. The optional
`--kda-gdr-save-states` keeps the BF16 states from forward instead. At 96
heads and 16,384 local tokens this retains about 3 GiB per layer per
microbatch, plus space for partial chunks.

### Single-launch packed KDA (experimental)

Select `--kda-gdr-backend persistent` with the contiguous chunkwise CP layout
described above. This explicitly opts into BF16 state checkpoints every 16
tokens. Leave `--kda-gdr-save-states` unset. At 96 heads and 16,384 tokens per
rank the state tape alone takes about 3 GiB per layer. The tape includes
padding to keep partial chunks of different documents disjoint.

This prototype targets SM100/SM103 GPUs in the same NVLink domain. It uses
internal FROST device functions from `nvidia-cudnn-frontend==1.32.0` and
CUTLASS DSL 4.8.0 with TVM FFI. Warm up all ranks on the same stream before
timing. Each new local document count or communication pattern may trigger
compilation. Use the same CP group, head count and stream across calls.
Every rank must run the same sequence of forward and backward calls.

For contiguous inputs and output gradients the steady-state recurrence
launches one grid per direction. Document offsets stay on the GPU. A CTA
handles one document and head, constructs its tensor maps, and exchanges
FP32 boundary states through symmetric memory. For a document spanning
three or more ranks, interior ranks also compute affine maps while waiting
for their incoming state. Backward reuses the forward transition transposed.
The forward scan uses four shared-memory input slots and four tensor-memory
output slots. Backward alternates between two shared-memory checkpoints.
The load warp can fetch the next checkpoint while the matrix and copy
warps consume the current one. Both must release the slot before reuse.

The backward gate epilogue prefetches the next 16-channel
slice of both the gate and its gradient in BF16 registers. It overwrites
the gradient in place after reading it. These buffers are local to the
kernel and do not add saved activations.

The last CTA for each head reduces gate gradients in fixed document order.
This changes the FP32 summation order relative to standalone cuDNN.

The launch count excludes initial rendezvous, layout conversions, and the
separate pre-GDR and post-GDR operations.

#### Q/K normalization in the recurrence

With both `--kda-pre-gdr-backend cute` and `--kda-gdr-backend persistent`,
set `--kda-gdr-qk-l2norm` to pass BF16 SiLU outputs to the recurrence.
The recurrence normalizes Q and K in its main and CP summary tiles, including
the reverse scan. It reuses the existing Q/K buffers and state tape. There
is no extra global inverse-norm buffer. The pre-GDR kernel omits both the
Q/K reconstruction and the three saved Q/K SiLU rows.

Both modes use epsilon 1e-6. The default rounds normalized Q/K to BF16
before applying decay. The opt-in path uses cuDNN's internal L2 normalization
and keeps the normalized values in FP32 through the decay multiplication.
These rounding differences can accumulate over layers. Use the same setting
for both runs of a reproducibility check.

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
