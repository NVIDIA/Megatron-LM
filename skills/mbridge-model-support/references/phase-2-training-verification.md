# Phase 2: Training verification

Provide training implementation verified on the requested customer workload.
When none is specified, use full-model **131072-token (128k), THD-packed SFT**
as the default demanding workload. Phase 1 provides the implementation,
conversion, reference checks, and basic BSHD training prerequisite. Phase 2 adds
layout correctness and real-data training. For release recipes and a model card,
carry this evidence into [Phase 3](../../mbridge-model-optimization/SKILL.md).
If the model's documented context limit is shorter than 128k, use that limit
as the default throughout this guide and report only the tested length.

## Establish the workload and equality contract

Reuse the selected model revision, text-only/multimodal scope, and parallelism
strategy. Record precision and the requested definition of identical results.
Report exact equality as well as numerical errors; do not silently substitute a
loose tolerance for bitwise equality. Different kernels/reduction orders may
change BF16 rounding. Investigate differences and obtain agreement on numerical
acceptance before marking a failed exact comparison as accepted.

Before interpreting last-bit differences, repeat the same layout in fresh
processes. Record the selected kernels and lengths. For an external autotuner
such as one in `mamba_ssm`, warm the compared shapes once with
`TRITON_CACHE_AUTOTUNING=1` and reuse the same compatible `TRITON_CACHE_DIR`
across runs if tuning chooses different kernels. Megatron deterministic mode
already pins the autotuners in its configured scope. Respect site cache policy.
The zigzag partition requires lengths divisible by `2*CP`. Kernel alignment
can matter separately: Qwen3.5-0.8B was reported to match bitwise only with a
packed token count divisible by four on one setup. At CP=1, try aligned and
unaligned pack totals that still meet the CP constraint and record the backend.

Use a proxy to iterate on CP and packing, preserving unusual attention features,
head dimensions, windows, position handling, MoE routing, and relevant modules.
The implementing agent owns proxy generation. Use the same saved weights, tokens,
labels, loss masks, and trainable parameters for each comparison. Disable dropout
for the initial isolation checks, and separately identify stochastic behavior.

## 2.1. CP correctness

Compare **CP=1 and CP=4** on the proxy. Hold TP/PP/EP fixed for the first test,
and preserve the logical examples, global batch, loss normalization, and optimizer
settings when changing CP. A change in data parallelism must not duplicate or
omit training samples.

- Restore outputs to original sequence order and verify exactly-once token
  coverage. Compare logits, token-weighted loss, all trainable gradients, and an
  optimizer update. Check replicated parameter reductions explicitly, including
  any trainable sinks, norms, or custom parameters. For native global per-token
  normalization, pair `calculate_per_token_loss=True` with
  `ddp.average_in_collective=False`; averaging gradients again changes scaling.
- Exercise positions and sliding windows across CP partition boundaries, with
  more than one sequence length. Test the requested combined training layout
  after the isolated CP check.
- Preserve ordinary MoE routing. Fixed routing can help diagnose a discrepancy,
  but does not replace native-routing acceptance.

**CP is not guaranteed for every model or configuration.** Check sequence and
head divisibility, per-layer communication, attention backend forward/backward,
recurrent or cross-token state, global reductions, and dynamic versus static CP.
Distinguish architectural limits, implementation gaps, backend limits, and tested
configurations. A smaller supported CP size does not establish CP=4 correctness.

## 2.2. THD versus BSHD correctness

Compare the same independent examples as **BSHD** and **THD**, first at CP=1,
then with CP=4. Use at least two unequal lengths, inter-sequence padding where
required, nontrivial prompt/assistant loss masks, and lengths crossing attention
windows. Multiple independent BSHD forwards with the same total loss denominator
can serve as the reference for one packed THD forward.

- Preserve per-example causal isolation and position resets. Check cumulative
  sequence lengths, padded offsets, maximum length, CP token ordering, label
  shifts, and masking at document boundaries. Perturb an earlier packed example
  and verify that a later independent example's outputs remain unchanged.
- Compare valid-token logits, loss, gradients, and optimizer updates. Report
  ignored padding separately; never require padded logits to match or include
  padding in the loss denominator.
- Verify all model-specific modules consume packed boundaries correctly. RoPE,
  sliding windows, sinks, stateful layers, n-gram lookups, and media-token handling
  can each require explicit support.

**THD is not guaranteed.** A backend supporting packed attention does not prove
that the entire model, data path, or combined CP execution supports packing.
Reject unsupported combinations clearly. Do not approximate THD with one long
causal sequence that allows attention across examples.

## 2.3. Full-model long-context SFT recipe

Verify a **128k + THD SFT** recipe using the chosen CP/EP/PP layout or FSDP.
An **early, unoptimized** recipe may stay in the validation workspace. If
published, use `recipes/<device>/<model_name>.py` under the model directory
and report its measured performance or its unoptimized status. Record physical
pack width, valid tokens, longest individual example and supervised-token count.
Padding to 128k alone cannot establish useful long-context training.

- For text-only models use **CoderForge** through Bridge's `GPTSFTDatasetConfig`
  and `ChatSFTPreprocessingConfig(loss_mode="assistant")`. Verify the
  [assistant-only targets through packing](../../mbridge-model-optimization/references/data-and-loss-masking.md)
  before scaling up. Pin the exact dataset repository,
  revision, subset, filtering, and deterministic sample selection. Preserve
  conversation/tool structure and the model's chat template. Supervise intended
  assistant tokens and mask prompts/padding. Preserve checkpoint vocabulary rows:
  tokenizer size, highest token ID, source vocabulary size, and native TP padding
  can differ. Set the native padded vocabulary consistently before weight loading;
  do not silently discard pretrained rows. Verify that truncation leaves
  supervised tokens. A bounded real-data subset is acceptable for verification;
  report its size and do not call it full-dataset convergence.
- For vision-language models use **Nemotron Image Training v3 + Energon**. Record
  media preprocessing, packing, and resumption of the data iterator. A text-only
  result does not establish vision-language support.
- Decide which modules should be frozen from the model and workload, including
  vision encoders, n-gram embeddings, and source-frozen parameters. Record the
  decision, parameter counts, and zero/absent versus nonzero gradient evidence.
  Do not freeze an unsupported module merely to make a correctness check pass.
- Estimate full model/optimizer/activation memory and checkpoint size before
  choosing resources or staging weights. Follow the user's cluster/storage
  policies. Check effective user/group/project quotas as well as filesystem free
  space. Budget the peak set of simultaneously retained control, interrupted, and
  resumed checkpoints, including temporary files and headroom for other work.
  Ramp sequence length only as a diagnostic; finish at the requested
  128k length before claiming that recipe verified.
- Check finite loss/gradients, valid optimizer updates, ordinary routing, actual
  supervised data, and absence of skipped/NaN steps. Define workload-specific
  loss and stability gates before running. Basic stability is not convergence.

A 128k THD LoRA recipe is optional and must be labeled separately from full SFT.

## 2.4. Checkpoint save and resume

Compare an uninterrupted control with an interrupted/resumed run from the same
initial state and deterministic data stream. Keep the **final training horizon
and LR schedule identical**; stop the interrupted arm without shortening its
schedule. Save optimizer, scheduler, RNG, iteration/consumed samples, and data
progress. Resume in a fresh process with normal resume semantics, not finetuning
or weights-only loading.

Check the resumed batch identity, LR, optimizer step, loss, gradient norm, and
parameter/update agreement against the uninterrupted continuation. Inspect the
first resumed step and several following steps. Report numerical differences
and the declared spike criterion; a checkpoint file or successful load alone does
not establish continuity. Verify all ranks exit successfully and the final saved
checkpoint is complete.

On a proxy, repeat the uninterrupted control with the same seed, topology, data,
and `model.transformer.deterministic_mode=true` on a supported backend. Once
the controls reproduce bitwise, require exact continuation metrics and exact
final weights and optimizer tensors. Compare logical tensors by name across
checkpoints. If controls already diverge, report that baseline, measure the
resume differences, and investigate before choosing a tolerance. For a suspected
partial restore, compare live parameters and optimizer moments immediately before
save and immediately after reload, before another update.

A storage failure after successful training does not establish checkpoint or
resume correctness. Preserve the completed step records, mark the checkpoint
incomplete, and resolve storage capacity before retrying. Respect the user's
approval policy before deleting or migrating retained artifacts. Check scheduler
status and per-rank launch errors when progress stops: quota failures can also
prevent the main log from recording the error.

Do not use Phase 1 `verify_training.py run` for this resume test: it intentionally
starts a fresh optimizer and iteration counter. Use the native recipe runner with
normal checkpoint loading, preserving data/RNG state and the original horizon.

See [standard launch and comparison commands](running-training-verification.md)
for CP/THD captures, local diagnostic adapters, and native resume records.

## Phase 2 completion record

Provide exact commands, runtime/container versions, source and dataset revisions,
freeze policy, topology, comparison metrics, and save/resume evidence. Keep a
status table for CP, THD, their combination, full-model 128k SFT, and resume:
**passed, failed, unsupported, or untested**. Preserve proxy versus full-model
scope and every unresolved numerical or backend limitation. Refine this guide
and reusable launch scripts from the failures encountered.
