---
name: mbridge-model-optimization
description: Optimize a new or existing open-weight model in Megatron Bridge for release. Use for Phase 3, tuning Slurm training throughput, qualifying pretraining and long-context SFT on real Bridge data, and preparing a measured verification card and PR description.
license: Apache-2.0
---

# Optimize a Bridge model for release

Aim to ship competitive recipes within a day of weight release. Spend the
tuning budget on the largest measured bottleneck. Start from a strong existing
recipe, try at most one or two targeted alternatives per workload by default,
and stop when the remaining gains are unclear. Keep correctness checks intact.

You orchestrate the work directly with the repository's existing runners and
Slurm. Keep temporary proxies, job scripts, traces and run records outside the
PR. Follow site storage rules for code, logs, caches and shared artifacts.

Use **Megatron FSDP v2, TP=PP=ETP=1** and BF16 from initial training onward.
Tune CP and, where applicable, EP. Keep concurrent allocations within **128 GPUs**
or the user's smaller limit. Use Slurm and online W&B for every experiment.
Read the [launch and evidence guide](references/benchmarking-and-card.md)
before the first submission.

## Start from the evidence

1. Read the release or PR, HF config, reference implementation, tokenizer or
   processor, and checkpoint index. Pin revisions. Establish the target device,
   model variant, modality, data sources, cluster limits and permitted storage.
   Check quota for packed data, conversion and simultaneous resume checkpoints.
2. Find a nearby [Bridge model](../../megatron/bridge/models) with similar
   attention, stateful layers, routing, activation, media handling and hardware.
   Identify which optimizations transfer and which depend on shapes or kernels.
   Reuse evidence only for matching revisions, data, layouts and runtime.
3. Own missing bring-up work using the [Phase 1 guide](../mbridge-model-support/references/phase-1-model-implementation.md).
   Verify registered mappings, import/export, HF reference logits and basic
   training. For an existing implementation, inspect the evidence and repeat
   checks affected by changes. Keep model-specific code in Bridge and follow
   the [model-support PR boundaries](../mbridge-model-support/SKILL.md#what-belongs-in-a-model-support-pr).

## Build and qualify both workloads

| Workload | Starting point | Evidence needed for the release |
| --- | --- | --- |
| Pretraining | Random initialization, representative native pretraining length, indexed GPT data for text or the appropriate multimodal corpus | Full architecture, intended next-token objective, real input pipeline |
| Long-context SFT | Imported release weights and matching tokenizer or processor, 131,072 tokens when supported | Real assistant-supervised examples, verified boundaries, valid optimizer updates |

- Read [Data and loss masking](references/data-and-loss-masking.md) before
  constructing the workloads. Use **Bridge datasets exclusively for SFT**.
  Reject the MCore SFT dataset, mock SFT and unverified assistant masks. Use
  real media for multimodal claims. When the model's documented context limit
  is below 128K, use that limit throughout and qualify only the tested length.
- Use the [optimization playbook](references/optimization-playbook.md) to
  choose a feasible baseline and build a small random-weight proxy.
- Apply the [Phase 2 checks](../mbridge-model-support/references/phase-2-training-verification.md)
  to the proxy **before timing**. Verify CP and THD where supported, isolation,
  ordinary MoE routing and resume against an uninterrupted control. Exercise
  the selected combination with the native optimizer and data path. Recheck
  affected numerics after changing kernels, precision or layouts.
- Time the proxy, test the most promising changes and run the selected full
  recipe for each workload for at least 20 optimizer updates. For a scoped
  performance result, a disclosed forced-routing launch override is acceptable
  after ordinary routing passes on the proxy. Keep it out of recipe defaults.
  This qualifies only the measured benchmark. Full Phase 2 completion, learned
  routing at scale, full-model resume and convergence each need separate evidence.

## Prepare the release

Use [Benchmarking and the verification card](references/benchmarking-and-card.md)
to validate both runs, finalize the device-specific recipes, populate
`card.yaml` and draft the PR description. See the [Ergo example](references/ergo-reference.md)
for a worked real-data SFT result and pitfalls when comparing rates.

Hold the release if a required check or either full workload is missing or
fails. State the blocking evidence and next corrective action. A queue delay
does not qualify a proxy result for the card. Keep the handoff local until
publication is requested.
