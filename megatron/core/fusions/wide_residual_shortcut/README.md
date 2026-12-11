# Fused wide-residual shortcut seams

For wide-residual hybrid models, with or without shortcut-connected MoE
(`--moe-shortcut-wide-residual-norm-fusion`), each residual seam is one Gluon kernel: it mixes the
wide-residual streams with the branch update, writes the new residual, and emits the RMSNorm
reader(s) of it. Each linked consumer GEMM determines the activation format it receives. Each
linked producer GEMM determines the format of its output gradient. Eligible GEMMs receive MXFP8
(E4M3 for gradients), and other handoffs use BF16. The residual stream is FP32
(`--fp32-residual-connection`) or BF16. Connection logits can be FP32 or BF16. The requirements (BF16
parameters, RMSNorm, 2-6 streams, a shared expert in shortcut blocks, no dropout/bias, no CP/PP,
at most 65536 local tokens per call, 16384 above hidden 4096, a GB300 for training, ...) are
listed in the `moe_shortcut_wide_residual_norm_fusion` docstring.

Use the existing wide-residual stack spec and enable the fusion flag. Its build hook
calls `apply_residual_fusion_specs` on the local schedule before constructing the decoder layers.
Each adjacent write/read pair gets its own handoff. The spec selects `FinalWideResidualWrite`
for the last layer. It runs the ordinary residual write and arms replay for backward.
HybridModel finalizes seam formats through the normal module precision initialization.
RL rollout/training mode switching and weight refits are outside the supported scope.

With tensor and sequence parallelism, a TE column-parallel linear all-gathers a fused
read and its replayed weight-gradient operand. A row-parallel linear all-gathers its
output gradient. The seam sets `compact_scales_for_tp` on operands used by these all-gathers.
Operands used only by local GEMMs keep swizzled scales. MXFP8 with TP communication overlap
remains unsupported.

Every seam is one `fused_seam` call:

| boundary | updates | readers | notes |
|---|--:|--:|---|
| compute → MoE inside a block | 1 | 1 | no shared update |
| lone layer → lone layer (M → -, - → M) | 1 | 1 | no shared update |
| block → lone layer ([* E] → M) | 2 (routed + shared) | 1 | |
| block → block (shortcut add) | 2 (routed + shared) | 2 | |
| lone layer → block (M → [* E]) | 1 | 2 | no shared update |
| into a standalone MoE layer (M → E) | 1 | 1 | BF16 read |

A standalone MoE layer (outside a shortcut block, or every MoE layer without
`--moe-shortcut-connection`) takes its read whole: one BF16 tensor for its router, shared expert
and dispatcher, whose gradients autograd sums. Under MXFP8 its Linears quantize that read
themselves, unlike a block's MoE read, which goes to the shared expert's first Linear as MXFP8.

Training saves each seam's input residual by default. To checkpoint residuals, select
`--recompute-granularity selective --recompute-modules residual_stream`. The local stack
forms one replay block unless `--residual-stream-recompute-num-layers N` sets a block size.
Shortcut layer pairs stay together. At construction the linker assigns each seam its interval
and the write that closes it. Grad-enabled forwards record the block's first input residual
and its writes. Megatron evaluation runs under `torch.no_grad()` and skips replay entirely.
Without residual checkpointing, a seam with an MXFP8 reader
uses a one-write interval to prepare the columnwise activation for its weight gradient.

The write that consumes the interval's final branch update triggers replay at the start
of its backward. This is the first write of the next interval or the stack's final residual
write. During forward the closing write takes that microbatch's records, freeing the interval
for the next forward even while backward is pending. Forwards through the same stack must
reach the closing write before another forward enters that interval.
Replay fills all intermediate residuals and requested MXFP8 columns, then releases
its records. An additional kernel swizzles scales for operands that need TE's GEMM layout.
A loss that uses a replayed activation must backpropagate through the closing write.
Each seam consumes its predecessor once, so a second backward on a retained graph raises.

Residual writes are bit-identical across schedules and to replay; reader outputs differ by at
most one BF16 ulp between schedules. Tests: `tests/unit_tests/fusions/test_wide_residual_shortcut.py`
(FP64/autograd references) and `tests/unit_tests/determinism/kernels/test_wide_residual_shortcut.py`.
