# Localizing reference differences

Use these supporting checks during [Phase 1](phase-1-model-implementation.md)
when logits disagree or expert selection amplifies small
arithmetic differences. Keep ordinary reference results separate from every
experiment below; a diagnostic replacement does not validate what it replaces.

## HF router replay for MoE

1. Capture native HF expert IDs and FP32 mixing weights for each MoE layer and
   token on the ordinary reference trajectory.
2. Run ordinary and replayed Megatron forwards with the same weights and inputs.
   Replace the router output only through validation hooks. State whether the
   replacement forces IDs alone or **both IDs and weights**; prefer both when
   isolating expert computation from routing differences.
3. Verify native-to-Hybrid global layer mapping across PP, CP token order, TP
   sequence partitions, unique expert IDs, shapes/dtypes, and complete coverage
   of every expected layer/token pair. Handle any supported DP duplication
   explicitly rather than counting duplicate tokens as extra coverage.
4. Report ordinary and replayed logit metrics separately. If collecting native
   router disagreements during replay, label them as the choices Megatron
   *would have made before replacement*, not the actual replayed routes.
5. Apply the declared numerical gate to the replayed result as well. A large
   improvement identifies routing sensitivity; it does not automatically excuse
   the remaining error, validate the native router, or establish backward parity.

Do not move replay hooks into production model code. Validate capture, mapping,
coverage, and comparison on the proxy before the full model.

## Find the first difference on identical inputs

- Capture embedding, pre-attention norm, attention branch, post-attention
  residual, pre-FFN norm, FFN branch, block output, final norm, and logits.
  **Clone snapshots**: a later in-place residual addition can mutate an aliased
  branch capture and manufacture a large apparent error.
- Distinguish cumulative trajectory error from fresh local error. Replay each
  component on the same captured reference input, holding routes fixed for MoE.
  Compare both branch output and residual output; a relatively large error in
  a small branch may have little effect on the residual stream.
- For attention, compare Q/K/V projections, layout, RoPE, value scaling, masks,
  sink handling, core attention, and output projection separately. Compare the
  cores on the same already-rotated Q/K/V. Check positions on both sides of
  window and CP boundaries.
- If distributed behavior is suspect, vary TP or CP while keeping weights and
  inputs fixed. A single-GPU arithmetic diagnosis does not clear every parallel
  layout. Unwrap model wrappers before locating local decoder modules.

## Establish whether rounding explains the discrepancy

Use the same loaded weights for native BF16 and higher-precision reference
computation. Distinguish full-model FP32 computation from a local FP32 component
check on BF16 inputs. For an FP32 reference, launch **both** HF and Megatron
with `NVIDIA_TF32_OVERRIDE=0`. Clear any inherited
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` and disable reduced-precision FP32 matmul
in the framework. Record the settings on both runs. PyTorch flags alone may
leave TE/library GEMMs using TF32, which can flip near-tied expert selections.

Two useful controlled probes from model bring-up:

- **Expert weighting order:** `W_down(p * activation)` and
  `p * W_down(activation)` are algebraically equivalent for a bias-free linear
  projection, but a BF16 cast before the down projection changes rounding.
  With bias, the formulas need additional care and are not generally equivalent.
  Independently implement each observed operation order on identical inputs;
  compare to each implementation and repeat the two formulas in FP32.
- **Normalization cast order:** normalizing in FP32, casting to BF16, then
  multiplying by gamma differs from multiplying gamma in FP32 before one cast.
  Unit gamma can conceal this. Use a focused nonunit-gamma probe and restore the
  original weights afterward. Verify epsilon and reduction dimensions first.

Temporarily substitute one component's reference arithmetic at a time within a
validation process, then recompute end-to-end logits. For example, substitute
attention, then FFN, then normalization. Restore the originals afterward and
label the results as interventions. This can identify the source of the error
without changing production kernels merely to imitate reference rounding.

Comparable BF16 error against FP32 and a shrinking discrepancy under controlled
substitutions support a precision explanation. They do not by themselves prove
all bugs absent or turn a failed numerical gate into a pass. Preserve the exact
input, topology, precision, measurements, and any explicit acceptance decision.
