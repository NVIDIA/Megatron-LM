---
name: mcore-perf-hierarchical-context-parallel
description: 'Operational guide for enabling hierarchical context parallelism in Megatron-LM, including config knobs, code anchors, pitfalls, and verification. Use when: Scaling context parallelism beyond KV heads, or investigating a commit that changed CP config and caused OOM or a regression; ''hierarchical_context_parallel_sizes'', ''a2a+p2p'', ''hierarchical CP'', ''CP beyond KV heads'', ''multi-level CP''.'
license: Apache-2.0
---

# Hierarchical Context Parallel Skill

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-hierarchical-context-parallel/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

This skill covers hierarchical context parallelism: nested context-parallel process
groups used by `cp_comm_type="a2a+p2p"` and configured with
`hierarchical_context_parallel_sizes`.

For what hierarchical CP is, when to use it, and the decision tree
(`a2a+p2p` vs pure `a2a` vs `p2p`), see:

- [docs/user-guide/features/context_parallel.md](../../docs/user-guide/features/context_parallel.md)
- [skills/mcore-perf-hierarchical-context-parallel/card.yaml](card.yaml)

## Enablement

Minimal MLM override:

```python
cfg.model.transformer.context_parallel_size = 4
cfg.model.transformer.cp_comm_type = "a2a+p2p"
cfg.model.transformer.hierarchical_context_parallel_sizes = [2, 2]
```

Required constraints:

- `prod(hierarchical_context_parallel_sizes) == context_parallel_size`
- `seq_length % (2 * context_parallel_size) == 0`
- Transformer Engine `>= 1.12.0`

## Code Anchors

- `megatron/core/model_parallel_config.py`: hierarchical CP dimensions.
- `megatron/core/transformer/transformer_config.py`: `a2a+p2p` validation.
- `megatron/core/parallel_state.py`: `create_hierarchical_groups`.
- `megatron/training/initialize.py`: initializes the hierarchical groups.
- `megatron/core/extensions/transformer_engine.py`: passes HCP groups to TE.

## Implementation Map

The code anchors above show the config declarations and argument validation.

### Validation (MCore)

`TransformerConfig.__post_init__` enforces that `a2a+p2p` requires HCP sizes and the product matches CP.

### Process group creation

`parallel_state.initialize_model_parallel` creates hierarchical CP sub-groups
when HCP sizes are provided via `create_hierarchical_groups`. MLM initialization creates these groups for the training process-group collection.

### TE integration

`TEDotProductAttention` passes the hierarchical groups to Transformer Engine
when `a2a+p2p` is used. Requires **Transformer Engine >= 1.12.0**.

## Pitfalls

1. The old Bridge `use_decentralized_pg` switch is not a current MLM config field.
2. Single-GPU conversion/load paths can clear parallel dimensions; inspect the
   final training config rather than a conversion-only config.
3. Older stacks could omit communication when HCP sizes were missing. Current
   Core validates `a2a+p2p`; never accept artificially high throughput without
   checking numerical behavior.
4. The product of HCP sizes must match CP. Check per-level head divisibility
   and sequence alignment on the selected attention backend.
5. Inspect the initialized hierarchical groups and TE attention configuration;
   flat CP groups alone do not prove HCP is active.

## Verification

Inspect `tests/unit_tests/test_parallel_state.py` and the current context-parallel
feature documentation. For a separately authorized 4-GPU workload, use CP=4,
`cp_comm_type="a2a+p2p"`, and HCP sizes `[2, 2]`. Verify group membership,
finite loss, and agreement with a matched non-hierarchical reference. A clean
exit or a group log alone does not establish correct attention communication.
