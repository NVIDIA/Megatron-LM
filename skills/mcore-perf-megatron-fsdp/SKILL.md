---
name: mcore-perf-megatron-fsdp
description: 'Operational guide for enabling Megatron FSDP in Megatron-LM, including config knobs, code anchors, pitfalls, and verification. Use when: Using FSDP-based data parallelism instead of DDP, or tracing an OOM or regression to a FSDP config change; ''use_megatron_fsdp'', ''data_parallel_sharding_strategy'', ''sharded data parallel'', ''Megatron FSDP''.'
license: Apache-2.0
---

# Megatron FSDP Skill

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-megatron-fsdp/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

For stable background and recommendation level, see:

- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/docs/training/megatron-fsdp.md
- [skills/mcore-perf-megatron-fsdp/card.yaml](card.yaml)

## Enablement

Minimal Megatron FSDP v1 override in MLM:

```python
cfg.ddp.use_megatron_fsdp = True
cfg.ddp.megatron_fsdp_version = 1
cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
cfg.ddp.average_in_collective = False
cfg.checkpoint.ckpt_format = "fsdp_dtensor"
```

Example recipe fixup:

```python
# cfg is the workload's existing PretrainConfigContainer
cfg.ddp.use_megatron_fsdp = True
cfg.ddp.megatron_fsdp_version = 1
cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
cfg.ddp.average_in_collective = False
cfg.checkpoint.ckpt_format = "fsdp_dtensor"
cfg.checkpoint.save = "/path/to/checkpoints"
cfg.checkpoint.load = None
```

Use the existing recipe factory or MLM CLI; the Bridge performance launcher is
not included in this repository. FSDP v2 is a separate implementation: inspect
its current configuration and tests before transferring v1 settings.

## Code Anchors

- `megatron/core/distributed/distributed_data_parallel_config.py` — FSDP version and sharding fields.
- `megatron/training/config/container.py` — FSDP validation and finalization.
- `megatron/training/training.py` — runtime wrapper selection.
- `tests/unit_tests/distributed/mfsdp_v1/test_mcore_fully_sharded_data_parallel.py` — FSDP v1 coverage.
- `tests/unit_tests/distributed/mfsdp_v2/test_checkpoint.py` — FSDP v2 checkpoint coverage.

## Pitfalls

1. For this v1 path, select `ckpt_format="fsdp_dtensor"` when saving/loading.
2. Torch FSDP uses `TorchFullyShardedDataParallelConfig`; do not copy the removed
   `cfg.dist.use_torch_fsdp2` field or assume the historical Bridge failure persists.
3. Layer CPU offloading requires PP=1 and no activation recompute.
4. FSDP and TP/CP can require different `CUDA_DEVICE_MAX_CONNECTIONS` settings
   on Hopper and earlier. Check the current runtime and existing Slurm skill.
5. Keep FSDP version, precision and checkpoint format explicit in comparisons.

## Verification

Use the version-specific tests linked above through
[mcore-testing](../mcore-testing/SKILL.md). For the selected workload, verify
finite steady loss, memory reduction, and checkpoint save/resume using the
same FSDP version and format. The historical Bridge 2-GPU smoke is not present
in this repository.
