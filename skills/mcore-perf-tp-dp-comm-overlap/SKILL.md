---
name: mcore-perf-tp-dp-comm-overlap
description: 'Operational guide for enabling TP, DP, and PP communication overlap in Megatron-LM, including config knobs, code anchors, pitfalls, and verification. Use when: Enabling TP/DP/PP comm overlap, or tracing a throughput regression to a comm overlap config change; ''overlap_param_gather'', ''overlap_grad_reduce'', ''sequence-parallel overlap'', ''TP overlap'', ''DP overlap'', ''comm overlap''.'
license: Apache-2.0
---

# TP / DP / PP Communication Overlap Skill

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-tp-dp-comm-overlap/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

For stable background and recommendation level, see:

- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/docs/training/communication-overlap.md

## Enablement

Minimal MLM override:

```python
from megatron.training.config.comm_overlap import CommOverlapConfig

cfg.model.transformer.tensor_model_parallel_size = 4
cfg.model.transformer.sequence_parallel = True
cfg.model.transformer.pipeline_model_parallel_size = 4
cfg.model.transformer.virtual_pipeline_model_parallel_size = 2

cfg.comm_overlap = CommOverlapConfig(
    tp_comm_overlap=True,
)

cfg.optimizer.use_distributed_optimizer = True
cfg.ddp.overlap_grad_reduce = True
cfg.ddp.overlap_param_gather = True
```

Optional TP preset:

```python
from megatron.training.config.comm_overlap import userbuffers_bf16_h100_h12288_tp4_mbs1_seqlen2048

cfg.comm_overlap = CommOverlapConfig(
    tp_comm_overlap=True,
    tp_comm_overlap_cfg=userbuffers_bf16_h100_h12288_tp4_mbs1_seqlen2048,
)
```

When `cfg.mixed_precision` is an instantiated `MixedPrecisionConfig`, configure
its precision fields. If the recipe uses a preset string, resolve that preset
with `get_mixed_precision_config` first and preserve its other settings:

```python
cfg.mixed_precision.grad_reduce_in_fp32 = False
cfg.mixed_precision.fp8_param_gather = False
```

## Code Anchors

- `megatron/training/config/comm_overlap.py` — TP gating, PP defaults, DP defaults and userbuffer presets.
- `megatron/training/config/container.py` — optimizer-owned distributed optimizer selection.
- `megatron/training/config/mixed_precision.py` — mixed precision settings.
- `tests/unit_tests/training/config/test_comm_overlap.py` — overlap unit coverage.

## Pitfalls

1. TP overlap silently disables itself if `sequence_parallel=False` or Transformer Engine is unavailable.
2. PP overlap is not enabled for all PP cases. `CommOverlapConfig` only auto-selects `overlap_p2p_comm=True` when `PP > 1` and `VPP > 1`.
3. `bucket_size` is a parameter-count knob, not a byte-size knob.
4. `grad_reduce_in_fp32` and `fp8_param_gather` should be set through mixed precision, not as standalone DDP tuning first.
5. `CUDA_DEVICE_MAX_CONNECTIONS` and LayerNorm SM margin are launch-time environment settings, not `CommOverlapConfig` fields.

## Verification

```bash
python -m pytest tests/unit_tests/training/config/test_comm_overlap.py -q
```

Confirm the resolved TP/SP, PP/VPP and DP settings, then compare steady-state
step time and loss on a matched workload. Configure environment variables in
the launcher; Bridge NeMo Run plugins are not present in MLM.

Construct `CommOverlapConfig` with the desired values rather than mutating its
fields after construction: setup reads the saved user configuration.
