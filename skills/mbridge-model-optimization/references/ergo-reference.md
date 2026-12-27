# Worked example from Amazon Ergo

Use [Megatron-LM PR #10966](https://github.com/NVIDIA/Megatron-LM/pull/10966)
as the SFT example. Inspect the pinned
[recipe](https://github.com/cuichenx/Megatron-LM/blob/39dd5b6362cef3eb5103cbde3154b022009aeb6d/megatron/bridge/models/ergo/recipes/gb300/ergo.py),
[tokenizer](https://github.com/cuichenx/Megatron-LM/blob/39dd5b6362cef3eb5103cbde3154b022009aeb6d/megatron/bridge/models/ergo/modeling/tokenizer.py)
and [card](https://github.com/cuichenx/Megatron-LM/blob/39dd5b6362cef3eb5103cbde3154b022009aeb6d/megatron/bridge/models/ergo/card.yaml).
Reuse the investigation method. Choose the topology, kernels and data pipeline
from the new model's constraints.

## What changed the decision

A two-block, eight-GPU proxy with random weights and forced routing exposed
a loader bottleneck. With two loader workers per rank, reducing Parquet row
groups from 500 rows to seven cut mean step time from 8.101 s to 2.489 s.
Raising the worker count to four while keeping 500-row groups reached 4.757 s.
The repacked rows matched on token IDs, loss masks, sequence starts and lengths.
This comparison justified changing storage layout while preserving the examples.

The tokenizer's single-render path matched prefix-based preprocessing for six
long conversations. Compare tokens and masks this way before accepting a
faster render. Treat ambiguous role markers as a reason to use the validated
fallback. The shared `_sft_fsdp_common()` helper in the pinned recipe may be
absent on another branch. Inspect local defaults and apply the
[MFSDP settings](optimization-playbook.md) explicitly when needed.

## What the full run established

- The 64-block release used 128 GB300s, BF16 MFSDP v2, TP=PP=ETP=1,
  CP8 all-to-all, EP32, DP16, MBS1 and GBS32. Eight KV heads allowed
  one per CP rank. It used NCCL EP, grouped experts and uniform full
  recompute over four Hybrid layers (two Ergo blocks) per segment.
- The run loaded the imported release at iteration zero. Bridge processed
  six CoderForge `SWE_Rebench` shards at revision
  `060fca96cf723b2ebab3181e9e59fafd273df3cb`. The 2,070 conversations
  yielded 983 offline-packed rows. The longest example filled 131,072 tokens.
- Across 20 updates, 640 rows contained 1,346 conversations, 78,363,678
  nonpadding tokens and 17,902,368 supervised tokens. Loss went from
  4.048718 to 0.3263779. Steps 11–20 averaged **470.26 model TFLOP/s/GPU**
  and **24,815.04 ms/step** with unpadded per-conversation FLOP accounting.
  That window contained 672 conversations in 320 rows at 92.98% fill.
  Replaying the sampler reproduced all 20 logged rates to displayed precision.
  Treating each row as one continuous sequence would count attention across
  conversation boundaries and inflate the reported rate.
- Forced expert balancing was a benchmark override. The result supports
  that SFT workload only. Learned routing, convergence, full optimizer
  continuation and pretraining require separate evidence. Measure pretraining
  independently for a two-recipe release.
