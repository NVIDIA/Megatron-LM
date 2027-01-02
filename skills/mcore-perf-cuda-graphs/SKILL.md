---
name: mcore-perf-cuda-graphs
description: 'Profile, validate, and use CUDA graph capture in Megatron-LM, including full-iteration and per-layer graphs and Transformer Engine scoped graphs. Covers replay evidence, matched eager A/Bs, model-specific scopes, regressions, and failures. Use when: Reducing host-driver overhead via CUDA graphs, or tracing a crash or regression to a CUDA graph config change; ''cuda_graph_impl'', ''full iteration graph'', ''TE scoped graph'', ''graphed callables'', ''CUDA graph capture''.'
license: Apache-2.0
---

# CUDA Graphs

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

Stable documentation: [docs/user-guide/features/cuda_graph.md](../../docs/user-guide/features/cuda_graph.md)
Historical Bridge evidence (not current API guidance): [skills/mcore-perf-cuda-graphs/card.yaml](card.yaml)

## What It Is

CUDA graphs capture GPU operations once and replay them with minimal
host-driver overhead. MLM supports three capture implementations:

| `cuda_graph_impl` | Mechanism | Scope support |
|---|---|---|
| `"full_iteration"` | MCore `FullCudaGraphWrapper` wrapping entire fwd+bwd | Empty `cuda_graph_modules` |
| `"local"` | MCore per-layer `CudaGraphManager` | Per-layer modules |
| `"transformer_engine"` | TE `make_graphed_callables()` per layer | `attn`, `mlp`, `moe`, `moe_router`, `moe_preprocess`, `mamba` |

## Quick Decision

First confirm a profile shows material host/launch gaps. Then test the narrowest
TE-scoped graph candidate and verify replay timing against eager on the same
dispatcher, layout, routing, precision, and container:

- dense models: `attn`, then optionally `mlp`
- dropless MoE: `moe_router moe_preprocess`, then optionally `attn`
- VLMs: the same dropless-MoE scope, but only after the real-data path is stable

Use `cuda_graph_impl="full_iteration"` only when you specifically want full-iteration
capture and can satisfy the tighter constraints.

For recompute-heavy workloads:

- TE-scoped graphs pair naturally with selective recompute
- full recompute usually pushes you toward `full_iteration` graphs or away
  from graphs entirely

Related docs:

- [docs/user-guide/features/cuda_graph.md](../../docs/user-guide/features/cuda_graph.md)
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/docs/training/activation-recomputation.md

## Enablement

### Full-iteration graph

```python
cfg.model.transformer.cuda_graph_impl = "full_iteration"
cfg.model.transformer.cuda_graph_modules = []
cfg.model.transformer.cuda_graph_warmup_steps = 3
cfg.rng.te_rng_tracker = True
cfg.rerun_state_machine.check_for_nan_in_loss = False
cfg.ddp.check_for_nan_in_grad = False
```

### TE scoped graph (dense model)

```python
cfg.model.transformer.cuda_graph_impl = "transformer_engine"
cfg.model.transformer.cuda_graph_modules = ["attn"]           # or ["attn", "mlp"]
cfg.model.transformer.cuda_graph_warmup_steps = 3
cfg.rng.te_rng_tracker = True
```

### TE scoped graph (MoE model)

```python
cfg.model.transformer.cuda_graph_impl = "transformer_engine"
cfg.model.transformer.cuda_graph_modules = ["moe_router", "moe_preprocess"]
cfg.model.transformer.cuda_graph_warmup_steps = 3
cfg.rng.te_rng_tracker = True
```

### Performance harness CLI

Native MLM CLI fragments (append to an existing training command):

```bash
--cuda-graph-impl transformer_engine --cuda-graph-modules moe_router moe_preprocess
```

Use space-separated module names. The Bridge benchmark harness is not part of
this repository. For full-iteration capture use `--cuda-graph-impl full_iteration`
with no per-layer modules. `local` now selects per-layer Core graphs.

Scope names follow the actual module type: `mamba` applies to Mamba layers;
Gated DeltaNet in the attention path uses `attn` when supported.

### Required constraints

- Configure `cfg.rng.te_rng_tracker`; native finalization derives the model tracker field.
- `cuda_graph_impl="full_iteration"` requires empty `cuda_graph_modules`.
- Full-iteration capture cannot execute host-side checks inside capture; inspect the current rerun/graph constraints.
- Do not combine `moe` scope and `moe_router` scope
- Tensor shapes must be static (fixed seq_length, fixed micro_batch_size)
- MoE token-dropless routing limits graphable scope to dense modules
- With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set
  `NCCL_GRAPH_REGISTER=0` (MCore enforces for local impl on arch < sm_100;
  TE impl asserts unconditionally)
- Layer CPU offload is rejected with per-layer graphs; the full-iteration path is exempt from that guard.
- `moe_preprocess` scope requires `moe_router` scope to also be set

### Practical bring-up order

1. Stabilize the eager run first.
2. Fix sequence length and micro-batch size.
3. Enable the narrowest useful graph scope.
4. Confirm replay is active and memory is still acceptable.
5. Compare eager against graph replay iterations after warmup and capture; do
   not include the capture step in steady-state timing.
6. Only then widen scope or combine with overlap features.
7. Re-run the eager/graph A/B on the final dispatcher, overlap, precision, and
   recompute stack. An earlier graph win can disappear after other tuning.

## Code Anchors

- `megatron/core/transformer/transformer_config.py` — implementation, module and recompute constraints.
- `megatron/core/transformer/enums.py` — CudaGraphModule.
- `megatron/core/transformer/cuda_graphs.py` — CudaGraphManager and TECudaGraphHelper.
- `megatron/core/full_cuda_graph.py` — FullCudaGraphWrapper.
- `megatron/training/training.py` — training capture, replay and cleanup.
- `megatron/training/config/common_config.py` — RNGConfig.finalize_model_config.
- `megatron/training/config/comm_overlap.py` — delayed wgrad and graph validation.

## Pitfalls

1. **RNG ownership**: `RNGConfig.finalize_model_config` derives the Core
   tracker field and enables the TE tracker for TE graph paths. Set the run-level
   RNG policy rather than relying on a removed Bridge provider assertion.

2. **`full_iteration` requires NaN checks disabled**: The entire fwd+bwd is
   captured, so loss-NaN checking cannot inspect intermediate values.

3. **MoE scope restrictions**: `moe` scope and `moe_router` scope are
   mutually exclusive. Token-dropless MoE can only graph `moe_router` and
   `moe_preprocess`, not the full expert dispatch.

4. **Memory overhead**: CUDA graphs pin all intermediate buffers for the
   graph's lifetime (no memory reuse). TE scoped graphs add a few GB;
   full-iteration graphs can increase peak memory by 1.5–2×. `PP > 1`
   compounds overhead since each stage holds its own graph.

5. **Delayed wgrad interaction**: When `delay_wgrad_compute=True` and
   attention or MoE router is in `cuda_graph_modules`, additional constraints
   apply: TE >= 2.12.0, `gradient_accumulation_fusion=True`, and no
   attention bias.

6. **Variable-length sequences break graphs**: Sequence lengths must be
   constant across steps. Use padded packed sequences if packing is needed.

7. **Graph cleanup is required**: graphs retain communication buffers. Follow
   the current training-loop cleanup and model-parallel teardown; the removed
   Bridge `_delete_cuda_graphs()` helper is not a public MLM API.

8. **Older GPU architectures**: On GPUs with compute capability < 10.0
   (pre-Blackwell), set `NCCL_GRAPH_REGISTER=0` when using
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Enforced in MCore
   `CudaGraphManager` (cuda_graphs.py:1428) and `TECudaGraphHelper`
   (cuda_graphs.py:1697). The TE impl asserts unconditionally regardless
   of arch.

9. **Layer CPU offload**: per-layer graphs reject it; full-iteration capture
   is exempt from this guard. Check other offload/recompute constraints.

10. **MoE recompute + moe_router scope**: MoE recompute is not supported
    with `moe_router` CUDA graph scope when using `cuda_graph_impl =
    "transformer_engine"`. Enforced in MCore `transformer_config.py`.

11. **Layer-level recompute requires `full_iteration` scope**: Using
    `recompute_granularity="full"` with `recompute_num_layers` (recompute N
    whole transformer layers) is incompatible with TE-scoped graphs. MCore
    calls this "full" granularity even though you're selecting how many
    layers — the name refers to recomputing the full layer, not full model.
    Any TE-scoped scope (`attn`, `mlp`, `moe_router`, etc.) will assert:
    `AssertionError: full recompute is only supported with full iteration CUDA graph.`
    This commonly hits FP8 configs that default to TE-scoped graphs (e.g.
    `LLAMA3_70B_SFT_CONFIG_H100_FP8_CS_V1` uses `cuda_graph_impl=
    "transformer_engine"`, `cuda_graph_modules="mlp"`). Fix: use submodule
    recompute (`recompute_granularity="selective"` + `recompute_modules`),
    disable CUDA graphs, or switch to `cuda_graph_impl="full_iteration"`. Enforced
    in MCore `transformer_config.py`. See also
    [skills/mcore-perf-activation-recompute/SKILL.md](../mcore-perf-activation-recompute/SKILL.md).

12. **Benchmark numbers are workload-specific**: graph wins are usually real
    when host overhead is visible, but the exact gain depends on batch shape,
    PP depth, recompute, dispatcher backend, and whether the eager baseline was
    already optimized.

13. **A successful capture is not a speedup guarantee**: On 2026-05-18,
    Qwen3 30B A3B H100 BF16 pretrain with the all-to-all dispatcher captured
    TE-scoped `attn,moe_router,moe_preprocess` graphs successfully (`48`
    graphable layers, about `6.9 s` capture time on rank 0), but replay
    iterations 5-8 averaged `42.00 s` versus `41.36 s` for eager. Treat
    scoped graphs as a bring-up candidate and validate on the target stack.

14. **Scope names are structural, not architectural nicknames**: use `mamba`
    only for real Mamba layers. Hybrid models such as Qwen3.5 place GDN in the
    attention path, so graph it with `attn` when supported.

## Verification

```bash
python -m pytest tests/unit_tests/transformer/test_full_cuda_graph_validation.py -q
python -m pytest tests/unit_tests/training/config/test_comm_overlap.py -k cuda_graph -q
```

Use the existing [testing workflow](../mcore-testing/SKILL.md) for dependencies
and GPU requirements. Then, when runtime validation is requested, compare a
matched eager run with post-capture replay iterations: finite loss, no skipped
or NaN iterations, acceptable memory, and improved steady step time are required.
A successful capture alone is not a performance result.
