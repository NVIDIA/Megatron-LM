# Phase 1: Bridge and model implementation

Deliver verified basic model capability that advanced users can adapt. All four
steps below belong to **Phase 1**: model implementation, HF conversion, reference
logits, and basic training. Record each step's evidence and limitations separately.
Continue with [Phase 2 training verification](phase-2-training-verification.md)
after these steps. Completing this guide completes Phase 1 only.

## Establish inputs and feasibility

- Obtain the exact HF repository and revision, or local HF directory, and the
  user's choice of **M-FSDP v2 or 5D** for the initial smoke test. Reuse decisions
  already made. State language-only versus multimodal and speculative/MTP scope;
  a text-only bridge is acceptable when selected.
- Read the source config, reference model computation, and checkpoint index and
  tensor metadata before designing the implementation. Respect excluded sources
  and PRs. Prefer current [Bridge models](../../../megatron/bridge/models) and
  [builder APIs](../../../megatron/bridge/conversion/model_builder.py) over older
  Megatron-Bridge Provider examples.
- Explain PP, TP, CP, and EP feasibility before choosing the parallel layout.
  Check layer placement and cross-layer state for PP; head, projection, and FFN
  divisibility for TP; masks, windows, positions, and communication/backend
  restrictions for CP; expert count, dispatch, and expert TP for EP. Account for
  combined TP/CP head constraints in every attention type. Do not multiply EP
  into the dense world-size formula as an independent extra dimension.
  Distinguish mathematical feasibility, kernel support, and measured support.
- Reuse TE/cuDNN fused attention and normalization where the computation allows
  it. Verify the *combination* of features on the actual runtime: for example,
  asymmetric QK/V dimensions, GQA, sinks, sliding windows, CP, and backward.
  Support for each feature separately does not establish their joint support.
- Establish complete logical checkpoint size, destination, filesystem free space,
  effective user/group/project quota headroom, and peak temporary space before
  downloading, converting, exporting, or saving. Include tokenizer/configuration
  files as well as weight shards in directory-size checks. Follow
  the user's storage and cluster policies. Metadata inspection must not silently
  download weights. Do not start a cluster job without task authorization.
- For models over 100B parameters, iterate on a proxy before full-model checks.
  Reduce layer count, hidden/FFN size, vocabulary, and expert count while retaining
  unusual operators, representative layer types, relevant head dimensions, and
  parallel divisibility. Initialize every proxy parameter explicitly, including
  custom sinks and routers whose constructors may leave `torch.empty` contents.
  Use meaningful norm weights and adversarial precision-sensitive buffers.

## 1.1. Model implementation

- Use **HybridModel and Builder + Config**, rather than introducing GPTModel or
  Provider implementations. Inspect the actual builder lifecycle and nearby
  Hybrid examples; legacy registrations elsewhere are not the target pattern.
- Follow the [model directory layout](../SKILL.md#what-belongs-in-a-model-support-pr).
  Put custom layers in `modeling/` and mappings in the bridge. For a family with
  variants, the model directory can be `<family>/<variant>/` (for example,
  `kimi/kimi_k3/`). Use existing test directories for unit and kernel tests.
  Keep proxy generators, numerical probes, and data preparation in a separate
  validation workspace. Record their results in the PR description.
- Keep model-specific edits out of `examples/bridge`, including flags and
  branches in existing shared examples. Do not create model-specific
  directories under `examples`, `megatron/core`, or `megatron/training`.
- Express new computation as a Bridge `MegatronModule`, static spec, composition,
  or narrow subclass first. If a demonstrated shared need warrants a change to
  `megatron/core`, explain why the Bridge alternatives fall short, identify the
  other callers that benefit, and describe the proposed Core change and how to
  test it. **Wait for the user's explicit approval of that change before making
  any Core edits.**
- Construct modules before weight loading, distributed wrapping, and optimizer
  creation. Preserve initialization, device/dtype, explicit process groups,
  TP attributes, checkpoint keys, PP ownership, parameters versus buffers,
  trainability, and replica gradient reductions.
- Expand attention/MLP schedules to Hybrid positions, and preserve global layer
  indices across PP. Configure positional embeddings explicitly; do not assume
  Hybrid defaults supply the reference RoPE behavior.
- If attention or another layer reads tensors from temporary hooks or mutable
  forward state, compare gradients with activation recomputation on and off on
  identical proxy inputs. Check gradients on both sides of the dependency (for
  example, encoder K/V and decoder parameters). Backward may replay a layer
  after the hook has been removed. Pass the needed tensors into the replayed
  computation, or reject the affected full/selective modes during config
  finalization and test that guard.
- Provide `estimate_flops` for custom computation and compose existing estimators.
  Use logical work and runtime sequence statistics; document approximations and
  verify that the training accounting path actually calls the intended estimator.
- Fusing operations is optional. Validate a new fused kernel against independent
  unfused torch math, including relevant gradients. Follow the repository's
  [testing and kernel coverage requirements](../../mcore-testing/SKILL.md).

## 1.2. HF import and export

- Register through AutoBridge and use the same config/builder for conversion and
  training. Map every selected parameter and persistent buffer in both directions;
  report missing, unexpected, deliberately excluded, and padded tensors.
- Inspect real names, shapes, and dtypes. Do not infer all quantized storage from
  `quant_method`: fused projections and experts can use different formats.
  Verify scale layout and packing before reusing a dequantization helper.
- Fused tensors can retain source-TP interleaving and independently padded scale
  grids. Dequantize at the original shard boundaries before reordering. Test
  transforms against independent expected tensors; a successful round trip alone
  can conceal matching import/export mistakes. Remove stale quantization metadata
  from plain-weight exports.
- For custom mappings that change HF row order, packing, or shard layout, trace
  which mapping method each export API calls, including inherited methods.
  Exercise each distinct path in a focused repository test with a tiny tensor
  whose row IDs distinguish every group. Write the expected HF rows by hand.
  For GQA, use multiple KV groups and distinct Q, K, and V rows.
  - Check ordinary gathered export against the complete expected tensor.
  - For `iter_local_hf_params()`, check the values, HF name, and shard placement
    against the expected HF slice. Check `iter_local_mxfp8_params()` when the
    mapping inherits direct MXFP8 transport, including scale placement.
  - For `export_hf_weights_quant()`, test both selecting and excluding the
    projection. When selected, compare quantized weights and scales with an
    independent quantization of the expected HF layout. When excluded, require
    the ordinary HF values and dtype.
  - Call the entry point or the mapping method it dispatches. For unsupported
    paths, assert an explicit rejection or verify the documented fallback
    produces canonical HF order. Record which paths passed or were rejected.
- For every lossless mapping, check the tensor name, shape and dtype and require
  `torch.equal(original, exported)` after restoring HF layout. This includes
  direct copies, reversible reshapes/permutations, and reassembled TP shards.
  Inspect a known intermediate mapping independently to catch inverse mistakes
  that cancel on export. Use a separate reference and declared tolerance for
  lossy conversions. Count and explain skipped tensors, including FP8. The
  generic GPU conversion check uses `allclose` with `atol=0.1` and skips FP8
  values, so collect this exact comparison explicitly.
- Preserve FP32 exceptions, such as routing-correction biases, through export
  **and HF reload** even when bulk weights are BF16. Test nearby values with a
  large common offset that collapse in BF16. Inspect the reference loader's dtype
  policy as well as saved tensor dtypes; keep loader metadata fixes separate from
  model computation.
- Preserve vocabulary padding/trimming, tied weights, grouped expert layouts,
  and asymmetric Q/K/V shapes. For language-only extraction, project the config
  and lazy weight selection together, and export a standalone reloadable model.
- CPU import testing is acceptable. Exercise GPU export under M-FSDP v2, EP, PP,
  and TP; record unsupported or untested cases explicitly. Reload both the HF
  export and a saved Megatron checkpoint in fresh processes. Check reference
  dependencies and loading options on the proxy before loading full weights.

## 1.3. Reference logits and distributed correctness

Use the bundled [validate_logits.py](../scripts/validate_logits.py) and its
[launch commands](running-validation.md#step-3-reference-logits) for ordinary
logit comparison. Supply a local validation adapter only when the documented input
contract needs extending; keep the common capture and comparison code shared.
Keep the runner's inputs and metrics, independent weight-coverage checks, and
model-specific diagnostics together in the completion record:

- Source/model revision, runtime versions, dtype, seed, exact input token IDs and
  masks/positions, checkpoint, and parallel layout.
- Parameter coverage; reference and Megatron logits; finite-value checks;
  relative L2, maximum absolute error, cosine similarity, and top-token agreement.
- Thresholds, measured results, pass/fail, and any replaced computation.

Use `||Megatron - HF||_2 / ||HF||_2` as the primary logit metric, with FP64
reductions. Reject a zero reference norm or nonfinite tensors explicitly. Use
**1% relative L2** as the initial acceptance threshold unless the user specifies
another value. Preserve raw measurements and distinguish numerical gate results
from an explicit user acceptance decision; do not silently relax the gate.

- Compare identical weights and inputs. An HF reference reloaded from a plain
  export checks the imported computation; it does not independently validate a
  source quantization transform. Keep independent conversion checks.
- Validate M-FSDP v2, EP, PP, TP, requested CP modes, and representative combined
  layouts. Record supported, unsupported, failed, and untested separately.
  Forward agreement alone does not establish backward correctness.
- Exercise masks at sliding-window and CP boundaries with sufficiently long
  inputs. Assemble distributed outputs in original token/vocabulary order.
  Convert both logit tensors to the reduction dtype **before** indexed CP
  assembly; HF and Megatron can save logits in different dtypes.
- Check relevant gradients, including custom attention parameters and routers.
  Some references reject training mode: use eval-mode autograd where appropriate
  and report that distinction. If TE CP backward requires training mode, zero
  dropout can align the computation with an eval-only reference. Recheck frozen
  parameters after loading, since a loader can replace them.
- Check compatibility with the installed Transformers version. Prefer supported
  explicit inputs, such as precomputed masks, over patching reference math.

For a mismatch or a deep MoE model, follow
[numerical diagnosis](numerical-validation.md). It specifies HF router
replay, identical-input layer checks, and controlled precision experiments.
Exercise diagnostic modes on the proxy before loading a full checkpoint.

## 1.4. Basic training verification

- Run a pretraining recipe marked **early, unoptimized** in the validation
  workspace. Publishing it is optional. If included, place it at
  `recipes/<device>/<model_name>.py` under the model directory.
  Run the native training entrypoint with a loaded checkpoint, ordinary routing,
  and ordinary model arithmetic. Do not carry diagnostic router replay or HF
  arithmetic substitutions into this check.
- Use ordinary BSHD pretraining data, rather than packed THD data, for this first
  check. A proxy is appropriate for a large model. State whether data are
  synthetic, and keep the tokenizer and vocabulary consistent with the model.
- Record sequence length, micro/global batch sizes, optimizer, learning rate,
  seed, topology, and step count. A short run (for example, 20 optimizer steps)
  should establish sensible initial loss and no immediate divergence. This is
  not a convergence or performance result.
- Launch through [verify_training.py](../scripts/verify_training.py) using the
  [step 4 commands](running-validation.md#step-4-basic-training). Its `check`
  command requires all expected optimizer steps,
  finite losses and nonzero finite gradient norms, no skipped/NaN steps, expected
  consumed samples, checkpoint-load evidence, and a saved final checkpoint with
  metadata and nonempty shards. Run it only after every training process exits
  successfully; exit status alone is not the numerical check.
- Choose and record loss bounds for the actual model/data before running.
  `ln(vocab_size)` is useful for a random proxy on synthetic data, not a general
  expected loss for pretrained models. Do not require a monotonic loss decrease
  across different minibatches.
- Build required dataset helper extensions inside the runtime container before
  launch. Follow the [build skill](../../mcore-build-and-dependency/SKILL.md) and,
  when using Slurm, the [launch skill](../../mcore-run-on-slurm/SKILL.md) together
  with the user's cluster policies. Preserve per-node/rank failure logs.
- Tear down model-parallel resources before the default distributed process
  group. Check clean distributed exit as well as loss and checkpoint results.

## Phase 1 completion record

Provide exact reproduction commands and a compact table for conversion, logits,
backward, and basic training across the tested layouts. Include source/runtime
versions, hardware, checkpoint coverage, metrics, and material limitations.
Keep full-model versus proxy evidence distinct. Initial model support does not
establish production readiness, full-model convergence, or performance.
