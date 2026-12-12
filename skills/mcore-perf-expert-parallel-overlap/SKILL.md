---
name: mcore-perf-expert-parallel-overlap
description: 'Validate and use MoE expert-parallel communication overlap in Megatron-LM, including overlap_moe_expert_parallel_comm, delay_wgrad_compute, and flex dispatcher backends such as DeepEP and HybridEP. Use when: Enabling EP overlap to hide dispatch/combine latency, or tracing a throughput regression to an EP overlap config change; ''overlap_moe_expert_parallel_comm'', ''delay_wgrad_compute'', ''flex dispatcher'', ''DeepEP overlap'', ''HybridEP overlap''.'
license: Apache-2.0
---

# MoE Expert-Parallel Overlap Skill

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-expert-parallel-overlap/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

## References

- Stable docs: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/docs/training/communication-overlap.md
- Historical Bridge evidence (not current API guidance): [skills/mcore-perf-expert-parallel-overlap/card.yaml](card.yaml)

## What It Is

Expert-parallel (EP) overlap hides the cost of token dispatch/combine all-to-all
communication by running it concurrently with expert FFN compute. Optionally,
delayed expert weight-gradient computation (`delay_wgrad_compute`) provides
additional overlap by deferring wgrad to overlap with the next layer's forward.

Bridge supports two dispatcher paths:

| Dispatcher | Backend | When to use |
|---|---|---|
| `alltoall` | Standard MoE all-to-all | Default, broadest compatibility |
| `flex` | DeepEP or HybridEP | Higher overlap on Ampere/Hopper/Blackwell |

## Quick Decision

Use EP overlap when:

- the model is MoE with `EP > 1`
- expert dispatch/combine communication is a meaningful part of step time
- you have memory headroom and are tuning for throughput

Prefer:

- `alltoall` dispatcher for the first rollout (broader compatibility)
- `flex` + DeepEP/HybridEP when running on supported GPUs and seeking
  additional gains

Avoid EP overlap when:

- full activation recompute has not been validated against the current overlap constraints
- `moe_shared_expert_overlap` is enabled
- the run is still being brought up for correctness
- PyTorch < 2.6.0

Expected outcome:

- if all-to-all dispatch is a clear profile bottleneck, overlap can produce a
  modest to meaningful speedup
- if the run is tiny, communication-light, or dominated by another wall, the
  gain may be negligible

## Correctness-First alltoall Benchmark

For the plain EP-overlap isolation benchmark, keep flex dispatch and delayed
wgrad disabled. The measured shape was Qwen3 MoE 30B-A3B SFT on 16 H100 GPUs:
`EP=16`, `alltoall`, BF16, global batch size 1024, CUDA graphs disabled,
`moe_permute_fusion=false`, measured over iterations 3-8.

Use these overrides for the plain-overlap case:

```python
from megatron.training.config.comm_overlap import CommOverlapConfig

cfg.model.transformer.cuda_graph_impl = "none"
cfg.model.transformer.moe_token_dispatcher_type = "alltoall"
cfg.comm_overlap = CommOverlapConfig(
    overlap_moe_expert_parallel_comm=True,
    delay_wgrad_compute=False,
)
cfg.model.transformer.moe_shared_expert_overlap = False
```

The historical Bridge harness `--moe_a2a_overlap true` enabled both `overlap_moe_expert_parallel_comm` and
`delay_wgrad_compute`, so it does not isolate plain EP overlap.

Steady-window timing from that benchmark:

| Case | Steady mean | Relative |
|---|---:|---:|
| no EP overlap | 41.25s | 1.000x |
| EP overlap | 31.31s | 1.317x |
| EP overlap plus `delay_wgrad_compute` | 31.20s | 1.322x |

This is evidence for enabling plain EP overlap on this inter-node all-to-all
shape. It does not show a meaningful independent win from delayed wgrad, and it
does not validate fused MoE permutation because that path was disabled for the
runtime stack.

## HybridEP Production-Shape Benchmark

A 2026-07-25 controlled Qwen3 30B-A3B pretraining comparison validated plain
EP overlap with the production HybridEP path:

```text
Hardware: 16×H100
Precision: BF16
Sequence: 4096
Parallelism: TP1 / PP1 / CP1 / EP16
Batch: MBS1 / GBS1024
Routing: force balance
Dispatcher: flex + HybridEP
CUDA graph: Transformer Engine scopes moe_router + moe_preprocess
Delayed wgrad: disabled
```

| Case | Steady window | Step time | Model TFLOPS/GPU |
|---|---:|---:|---:|
| overlap off | iterations 5-20 | 24.7138s | 244.039 |
| overlap on, search run | iterations 5-20 | 21.0725s | 286.208 |
| overlap on, independent validation | iterations 41-50 | 20.9920s | 287.305 |

The independent run reduced step time by 15.059% and raised throughput by
17.729% over the reproduced baseline. Loss was finite, skipped and NaN
iterations remained zero, and rank-0 peak allocated memory was 62.166 GiB.

A matched Nsight Systems comparison captured the same 463,348 rank-0 kernels
per case. Enabling overlap increased communication concurrent with GEMM and
attention from 9.079ms (0.11% of communication time) to 3,958.997ms (36.55%).
GPU-active interval union fell from 22.821s to 21.221s.

Use this as evidence for the mechanism, not as a universal speedup promise.
The dispatcher, graph scopes, routing, parallelism, batch shape, and runtime
were held fixed while only plain EP overlap changed.

## Enablement

### alltoall dispatcher

```python
from megatron.training.config.comm_overlap import CommOverlapConfig

cfg.comm_overlap = CommOverlapConfig(
    overlap_moe_expert_parallel_comm=True,
    delay_wgrad_compute=False,
)
cfg.model.transformer.moe_shared_expert_overlap = False

cfg.model.transformer.expert_model_parallel_size = 8
cfg.model.transformer.num_moe_experts = 64
cfg.model.transformer.moe_token_dispatcher_type = "alltoall"
cfg.mixed_precision = "bf16_mixed"
```

Enable `delay_wgrad_compute=True` only after the plain overlap path is known to
work and its extra compatibility constraints have been checked.

### flex dispatcher (DeepEP or HybridEP)

```python
from megatron.training.config.comm_overlap import CommOverlapConfig

cfg.comm_overlap = CommOverlapConfig(
    overlap_moe_expert_parallel_comm=True,
    delay_wgrad_compute=False,
)
cfg.model.transformer.moe_shared_expert_overlap = False
cfg.model.transformer.moe_token_dispatcher_type = "flex"
cfg.model.transformer.moe_flex_dispatcher_backend = "deepep"  # or "hybridep"
```

The Bridge `apply_flex_dispatcher_backend` helper is not part of MLM. Set both
fields and verify the selected runtime package initializes. Benchmark plain EP
overlap first; add delayed wgrad as a separate matched comparison.

## Compatibility And Constraints

- EP > 1, more than one expert, `alltoall` or `flex`, BF16/FP16, PyTorch >= 2.6.
- Disable shared-expert overlap and selective whole-`moe` recompute.
- PP > 1 requires VPP.
- Without full recompute, leave `recompute_method` and `recompute_num_layers` unset.
- Full recompute is supported only with eager execution, zero attention/hidden
  dropout, no distributed saved activations, no delayed-scaling FP8, no
  fine-grained activation offload, and no paged stash. Uniform recompute with
  MTP requires one layer per recompute group.
- Multiple MTP layers are accepted, but reject repeated-layer MTP, MTP HSM,
  mHC, and full recompute in that combination.
- Delayed wgrad requires EP overlap; with gradient reduction overlap or gradient
  accumulation fusion it requires TE >= 2.7. Graph-covered wgrad requires
  TE >= 2.12, gradient accumulation fusion, and no attention bias for attention scope.
- TE graph modules `moe` and `mlp` are rejected with EP overlap.
- Check runtime backend availability and topology on the target stack; the
  removed Bridge helper's GPU allowlist is not an MLM support guarantee.

## Minimal Working Config

```python
from megatron.training.config.comm_overlap import CommOverlapConfig

cfg.comm_overlap = CommOverlapConfig(
    overlap_moe_expert_parallel_comm=True,
    delay_wgrad_compute=False,
)
cfg.model.transformer.expert_model_parallel_size = 4
cfg.model.transformer.num_moe_experts = 64
cfg.model.transformer.moe_token_dispatcher_type = "alltoall"
cfg.model.transformer.moe_shared_expert_overlap = False
cfg.mixed_precision = "bf16_mixed"
```

Use this as the correctness-first starting point. Add delayed wgrad, flex
dispatch, and CUDA-graph interactions only after the plain overlap path is
known to work.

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
python -m pytest tests/unit_tests/training/config/test_comm_overlap.py -q
```

### Log checks

After a successful run with EP overlap:

1. Confirm no assertion errors during `CommOverlapConfig` finalization
2. Confirm `overlap_moe_expert_parallel_comm` appears as `True` in the logged
   config
3. If using flex dispatcher, confirm `moe_token_dispatcher_type = "flex"` and
   the correct backend in logs

### Success criteria

- Config validation passes for the selected dispatcher and overlap settings
- Training runs complete without hangs or assertion failures
- Throughput improves or at least does not regress for the target workload
- Loss trajectory matches baseline (overlap should not affect convergence)

### Profile interpretation

Use an unprofiled steady window for the throughput acceptance result. Use a
matched profile to explain the mechanism:

1. Keep the dispatcher, routing, graph scopes, batch shape, parallel layout,
   and runtime fixed.
2. Capture the same rank and steady iteration while toggling only plain EP
   overlap.
3. Build interval unions for communication and compute kernels, then measure
   their intersection.
4. Do not use summed kernel duration as wall time. Concurrent kernels can run
   longer under SM or bandwidth contention even when exposed time decreases.
5. Corroborate interval results with dispatch/combine NVTX ranges, final step
   time, loss finiteness, skipped/NaN counts, and peak memory.

## Code Anchors

- `megatron/training/config/comm_overlap.py` — CommOverlapConfig setup and validation.
- `megatron/core/transformer/transformer_config.py` — Core overlap, MTP and full-recompute constraints.
- `megatron/core/transformer/moe/token_dispatcher.py` — flex backend construction.
- `tests/unit_tests/training/config/test_comm_overlap.py` — overlap validation.

## Failure Diagnosis

| Symptom | Likely Cause | How To Confirm | Fix |
|---|---|---|---|
| assert `expert_model_parallel_size > 1` | EP not configured | Check `expert_model_parallel_size` | Set EP > 1 |
| assert `moe_token_dispatcher_type` | Wrong dispatcher | Check dispatcher type | Use `"alltoall"` or `"flex"` |
| assert on BF16/FP16 | Wrong precision | Check `bf16` and `fp16` | Use the run-level BF16 mixed-precision policy |
| hang during training | PyTorch < 2.6 | Check PyTorch version | Upgrade to >= 2.6.0 |
| assert `virtual_pipeline_model_parallel_size` | PP > 1 without VPP | Check PP and VPP config | Set VPP when PP > 1 |
| assert `recompute_granularity` | Unsupported full-recompute combination | Check current Core constraints | Use supported full or selective recompute |
| assert `overlap_moe_expert_parallel_comm required` | delayed wgrad without EP overlap | Check `delay_wgrad_compute` without overlap | Enable EP overlap first |
| assert `gradient_accumulation_fusion` | CUDA graph + delayed wgrad | Check graph scope + wgrad settings | Enable `gradient_accumulation_fusion` |
| assert on attention bias | CUDA graph attn + delayed wgrad + bias | Check `add_bias_linear` / `add_qkv_bias` | Disable attention bias |
| no throughput gain from flex dispatcher | dispatcher type not set to flex | Check `moe_token_dispatcher_type` in logs | Set both dispatcher fields |
| DeepEP/HybridEP cannot initialize | Unsupported GPU | Check warning logs | Use a supported backend build and topology |
| summed kernel time increases after overlap | Expected concurrency contention or a regression | Compare interval unions, comm/compute intersection, and unprofiled step time | Judge overlap from exposed wall time, not summed per-stream duration |

## Known Limitations

- Setting `moe_flex_dispatcher_backend` alone does not activate flex dispatch;
  also set `moe_token_dispatcher_type="flex"`.
- Public recipes are often conservative and leave MoE overlap disabled by
  default.
- Controlled end-to-end and profile evidence exists for one Qwen3 30B-A3B
  HybridEP H100 shape; repeat the matched A/B before generalizing it to another
  model, dispatcher, topology, precision, or batch shape.
- MoE overlap and shared-expert overlap are mutually exclusive.
- CUDA graph plus delayed wgrad is a multi-constraint path that requires
  careful TE version and scope validation.
