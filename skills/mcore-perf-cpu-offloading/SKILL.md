---
name: mcore-perf-cpu-offloading
description: 'Validate and use CPU offloading in Megatron-LM, including layer-level activation offloading and fractional optimizer state offloading with HybridDeviceOptimizer. Use when: Enabling CPU offload to reduce GPU memory, or investigating a commit that changed CPU offloading config and caused OOM or a crash; ''cpu_offloading'', ''optimizer_cpu_offload'', ''optimizer_offload_fraction'', ''HybridDeviceOptimizer'', ''move optimizer to CPU''.'
license: Apache-2.0
---

# CPU Offloading

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-cpu-offloading/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

## References

- Stable docs: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/docs/training/cpu-offloading.md
- Historical Bridge evidence (not current API guidance): [skills/mcore-perf-cpu-offloading/card.yaml](card.yaml)

## What It Is

Two independent mechanisms to move data from GPU to CPU memory:

| Mechanism | Config namespace | What gets offloaded | PP restriction |
|---|---|---|---|
| Activation offloading | `model.cpu_offloading*` | Activations (and optionally weights) per transformer layer | PP must be 1 |
| Optimizer offloading | `optimizer.optimizer_cpu_offload` | Adam optimizer states (momentum + variance) via `HybridDeviceOptimizer` | None |

## Quick Decision

| Situation | Recommendation |
|---|---|
| Large MoE model (30B+), needs PP > 1 | Optimizer offloading — activation offloading is blocked by PP=1 |
| Small/medium model, PP=1 fits, activation memory dominates | Activation offloading |
| Want tunable memory-speed tradeoff | Optimizer offloading with fractional `optimizer_offload_fraction` |
| Throughput is top priority | Don't enable — offloading adds transfers and CPU work; measure end-to-end impact |
| CUDA graphs are needed | Optimizer offload or the supported full-iteration graph path; per-layer graphs reject activation offload |
| Memory pressure is moderate | Optimizer offload at 25–50% fraction as a measured candidate |

## Enablement

### Optimizer CPU offloading (recommended for large models)

```python
cfg.optimizer.optimizer_cpu_offload = True
cfg.optimizer.optimizer_offload_fraction = 1.0
cfg.optimizer.overlap_cpu_optimizer_d2h_h2d = True
```

CLI overrides:

```bash
optimizer.optimizer_cpu_offload=True \
optimizer.optimizer_offload_fraction=0.5 \
optimizer.overlap_cpu_optimizer_d2h_h2d=True
```

### Activation CPU offloading (small/medium models only)

```python
cfg.model.transformer.cpu_offloading = True
cfg.model.transformer.cpu_offloading_num_layers = 16
cfg.model.transformer.cpu_offloading_activations = True
cfg.model.transformer.cpu_offloading_weights = False

cfg.model.transformer.pipeline_model_parallel_size = 1
cfg.model.transformer.recompute_granularity = None
cfg.model.transformer.cuda_graph_impl = "none"
```

## Config Parameter Reference

### Optimizer offloading

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optimizer_cpu_offload` | `False` | Master switch |
| `optimizer_offload_fraction` | `0.0` | Fraction of optimizer states on CPU (0.0–1.0) |
| `overlap_cpu_optimizer_d2h_h2d` | `False` | Overlap GPU↔CPU transfers with compute |
| `use_torch_optimizer_for_cpu_offload` | `False` | Use `torch.optim` instead of fused optimizer for CPU portion |

### Activation offloading

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cpu_offloading` | `False` | Master switch |
| `cpu_offloading_num_layers` | `0` | Number of transformer layers to offload (0 to num_layers-1) |
| `cpu_offloading_activations` | `True` | Offload activations |
| `cpu_offloading_weights` | `False` | Offload weights |
| `cpu_offloading_double_buffering` | `False` | Double-buffer across layers while reloading |

## Compatibility And Constraints

### Activation offloading

- `pipeline_model_parallel_size` must be 1
- `recompute_granularity` must be `None`
- Cannot combine with `fine_grained_activation_offloading`
- Per-layer CUDA graphs reject layer CPU offloading; `full_iteration` is exempt from that guard. Validate the complete configuration.
- `cpu_offloading_num_layers` must be in `[0, num_layers)`

### Optimizer offloading

- Check the selected optimizer implementation; CPU offload is supported by `HybridDeviceOptimizer`, including non-distributed use.
- No layer-offload PP restriction; validate the selected optimizer and graph implementation
- `optimizer_offload_fraction` must be in `[0.0, 1.0]`

### Practical: large MoE models

In the historical Qwen3-30B-A3B configuration below, activation offloading did not fit. PP=1 leaves every layer on each pipeline rank; TP, EP, DP sharding, and optimizer choice determine the actual per-rank state. Recompute capacity for the requested layout.

## Minimal Runnable Command

Use a trusted zero-argument factory returning a `PretrainConfigContainer` with
`cfg.forward_step` set. The current runner accepts `module:function`, not the
Bridge short recipe names. Inspect the resolved config before distributed use:

```bash
python examples/bridge/recipes/run_recipe.py --recipe your_recipes:make_config --dry-run
```

`your_recipes:make_config` is a placeholder for the workload's existing factory.
Apply the Python overrides above in that factory, preserving its data, batch,
precision, and parallel layout. For Slurm launch mechanics, use
[the existing MLM skill](../mcore-run-on-slurm/SKILL.md).

## Verification

### Unit tests

```bash
python -m pytest tests/unit_tests/test_optimizer_cpu_offloading.py -q
```

These tests require their configured CUDA runtime; use the existing
[mcore-testing](../mcore-testing/SKILL.md) workflow.

### Success criteria

- Config validation passes for the selected offloading mode
- Training completes without OOM or NCCL errors
- Loss matches the non-offloaded baseline (max delta < 0.001)
- Memory usage drops proportionally to offload fraction

## Code Anchors

- `megatron/core/transformer/transformer_config.py` — layer offload, recompute and CUDA-graph validation.
- `megatron/core/optimizer/__init__.py` — HybridDeviceOptimizer construction.
- `megatron/core/optimizer/optimizer_config.py` — optimizer offload fields.
- `tests/unit_tests/test_optimizer_cpu_offloading.py` — optimizer offload coverage.

## Failure Diagnosis

| Symptom | Likely Cause | How To Confirm | Fix |
|---|---|---|---|
| `Currently there is no support for Pipeline parallelism with CPU offloading` | Activation offload + PP > 1 | Check `pipeline_model_parallel_size` | Set PP=1 or use optimizer offloading |
| `CPU offloading does not work when activation recomputation is enabled` | Activation offload + recompute | Check `recompute_granularity` | Set `recompute_granularity=null` |
| `fine_grained_activation_offloading cannot be enabled with cpu_offloading` | Both offloading modes enabled | Check both flags | Use one or the other |
| `CUDA graphs not supported with CPU offloading` | CUDA graphs + activation offload | Check `cuda_graph_impl` | Set `cuda_graph_impl="none"` |
| OOM with activation offloading | Model too large for PP=1 | Check allocated memory vs 80 GB | Use optimizer offloading with PP > 1 |
| Extreme slowdown (>4x) | 100% optimizer offload, CPU Adam bottleneck | Compare iter time at different fractions | Reduce fraction or enable `overlap_cpu_optimizer_d2h_h2d` |
| OOM at partial optimizer offload | Insufficient offload for this config | Check memory at different fractions | Increase fraction or add PP |

## Known Limitations

- Activation offloading requires PP=1, making it impractical for large models
  (30B+ MoE) that need pipeline parallelism.
- Optimizer offloading historical measured throughput penalty was (~1.9x at 25%,
  ~4.2x at 100% for Qwen3-30B-A3B).
- In that historical workload, D2H/H2D overlap provided only ~7% speedup because CPU Adam compute is
  the dominant bottleneck.
- `fine_grained_activation_offloading` is a separate module-level approach
  that works with PP > 1 but cannot be combined with layer-level
  `cpu_offloading`.
