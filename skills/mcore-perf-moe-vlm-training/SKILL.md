---
name: mcore-perf-moe-vlm-training
description: 'Practical guidance for training MoE VLMs in Megatron-LM. Compares FSDP and 3D-parallel approaches, using rounded lessons from Qwen3-VL, Qwen3-Next, and other multimodal experiments. Use when: Training MoE VLMs, or investigating a commit that caused MoE VLM training failure or OOM; ''MoE VLM'', ''multimodal MoE'', ''Qwen3-VL training'', ''FSDP vs 3D-parallel for VLM'', ''MoE vision language model''.'
license: Apache-2.0
---

# MoE VLM Training

Adapted from [Megatron-Bridge `364fbbf66a73`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-perf-moe-vlm-training/SKILL.md) (Apache-2.0).
Measured results below are historical Bridge evidence, not new MLM validation.
Python overrides use an existing MLM `PretrainConfigContainer` (`cfg`); transformer settings live under `cfg.model.transformer`. Validate model-specific support before use.

Stable docs: [docs/user-guide/features/moe.md](../../docs/user-guide/features/moe.md)
Historical Bridge evidence (not current API guidance): [skills/mcore-perf-moe-vlm-training/card.yaml](card.yaml)

## FSDP vs 3D Parallel

| Approach | Strength | Best fit |
|---|---|---|
| FSDP | Simplest path to a working multimodal run | first bring-up, memory-first tuning, awkward PP boundaries |
| 3D parallel | Higher ceiling after tuning | stable models with a clean PP layout and time for deeper sweeps |

For MoE VLMs, the practical workflow is usually:

1. get the first reliable run with FSDP
2. stabilize real-data input, recompute, and memory behavior
3. move to 3D parallel only if the throughput headroom is worth the extra work

## Rounded Findings From Recent VLM Runs

### Qwen3-VL class models

The main patterns were consistent across the tracker:

- FSDP on GB200-class systems can already reach healthy high-teens utilization
  with a comparatively simple setup
- B200 FSDP runs are viable, but more sensitive to recompute choice and frozen
  vision settings
- 3D parallel can recover to a similar or better operating point, but only after
  tuning MBS, recompute, and the real vision path together

### Real data vs mock data

Mock-data VLM runs are not trustworthy performance proxies. In the experiments,
image-free mock runs looked closer to "roughly twice as fast" than "slightly
optimistic" when compared with real multimodal input.

Use real or realistic image payloads before drawing any conclusion about VLM
throughput.

### Smaller multimodal MoE runs

The smaller Qwen3.5-style multimodal experiments reinforce the same lessons:

- HybridEP is a solid default on GB200
- TE-scoped CUDA graphs help once the training loop is stable
- larger MBS can pay off, but only if the vision encoder does not become the
  next bottleneck

## Decision Guide

### Choose FSDP when

- you are bringing up a new VLM for the first time
- the model has awkward stage boundaries across embedding, vision, and decoder
- memory fit matters more than absolute throughput
- you may freeze the vision stack during decoder-focused tuning

### Choose 3D parallel when

- the model is already stable under FSDP
- the PP layout is clear and repeatable
- you can sweep MBS, recompute, and CUDA-graph scope together
- the goal is best steady-state throughput, not easiest bring-up

### Choose recompute for the final recipe

For library, performance, and verification-card recipes, **no recompute and
selective recompute on cheap supported modules are both appropriate starting
choices**. Choose using measured memory headroom and steady-state performance
at target scale; selective recompute does not require a no-recompute OOM first.
Full recompute can severely reduce throughput. It is acceptable temporarily
during memory-constrained diagnostic bring-up, but a successful bring-up run
does not justify publishing it as the default. Retain full recompute only when
target-scale measurements show that no recompute and supported selective
boundaries still fail to fit, or matched runs show better end-to-end throughput
with full recompute, for example through larger MBS or lower TP. Keep the
workload, GBS, and convergence settings fixed. Document layout changes,
per-rank memory peaks/OOM evidence, boundaries tested, and steady-state
performance for the alternatives tested.

### Check performance before publishing

The source Bridge publication workflow requires each new **pretraining library recipe** to have measured steady-state
performance on its intended workload and allocation. For BF16, aim for roughly
**200 model TFLOP/s/GPU on H100** or **400 on GB200**. For VLMs, use realistic
multimodal input. These targets assess the base library recipe, not a
`perf_recipes` benchmark; SFT/PEFT and long-context SFT are excluded. If
performance is severely below the target, withhold the recipe or clearly mark
it **early, unoptimized** in the recipe, public documentation/card, and PR.
These are historical Bridge publication targets, not new MLM acceptance gates. See the [source recipe publication guidance](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/364fbbf66a73a8b530825ab43113da71f0cff4fb/skills/nemo-mbridge-recipe-recommender/SKILL.md#performance-readiness-for-new-recipes)
for other hardware/precisions and visible card labels. A successful
full-recompute bring-up does not waive this requirement.

## Key Tuning Knobs

1. **Keep TP as small as memory permits**: prefer activation recompute over
   increasing TP when activations, rather than model weights, are the reason the
   run does not fit. Lower TP keeps GEMMs larger and avoids unnecessary TP
   communication. TP may still be required for dense weights, the vocabulary
   head, or a workable PP boundary; verify the actual memory limiter before
   removing it.

2. **Make EP large enough to shard expert weights effectively**: for an MoE
   model whose expert count is divisible by the rank count, start with EP8 on an
   8-GPU allocation and EP32 on a 32-GPU allocation. Treat these as starting
   points, not unconditional rules: EP does not shard dense, vision, embedding,
   or output-layer weights, and the final choice must respect PP/DP rank layout
   and the hardware topology.

3. **Use no recompute or cheap selective recompute**: if temporary full
   recompute was used for bring-up, evaluate these lighter choices before
   recommending a recipe; broaden selective boundaries only as needed for fit.
   Measure memory and steady-state throughput rather than carrying the
   diagnostic setting forward.

   Qwen3.5/Qwen3.6 requires special care. Megatron-Core supports the targeted
   `gdn_norm_out` recompute module, but that does not checkpoint the complete GDN
   recurrence. Test supported boundaries such as `core_attn`, `gdn_norm_out`,
   and `moe_act` on the pinned revision. Smaller EP such as EP8 can leave less
   headroom, but neither EP size nor incomplete GDN coverage alone justifies
   full recompute: apply the target-scale evidence requirement above. Larger
   EP, such as EP32, can reduce expert-weight pressure enough to retry no
   recompute or a narrower selective policy.

4. **Prefer HybridEP, then measure against AllToAll**: HybridEP is the default
   candidate when the topology supports it. Within one 8-GPU NVLink domain in
   BF16, HybridEP and conventional AllToAll can be close; benchmark both with
   identical work instead of assuming HybridEP must win.

5. **Freeze the vision stack when appropriate**: if the work is decoder-focused,
   freezing the vision side often gives a small but real throughput gain and
   reduces memory pressure.

6. **Sweep MBS aggressively**: VLMs are more MBS-sensitive than text-only MoE
   runs because the vision path changes the compute-to-overhead balance.

7. **Match CUDA-graph scope to the workload**: `attn moe_router moe_preprocess`
   is the safer MoE default, while narrower scopes can still be useful for
   controlled experiments.

8. **Use ETP only when EP alone is insufficient**: it can unlock a layout, but
   it also introduces more communication and more tuning surface.

## Fit-First Tuning Order

Use this order so each measurement answers one question:

1. Select the largest topology-compatible EP that usefully shards the experts.
2. Minimize TP while retaining enough memory for non-expert weights.
3. Establish a stable real-data run. Temporary full recompute is allowed for
   diagnostic bring-up when memory fit is uncertain.
4. Select the final recipe using no recompute or cheap supported selective
   boundaries, measuring their memory/performance tradeoff at target scale.
   Retain full recompute only under the documented exception above.
5. Measure per-rank peak allocated/reserved memory and steady-state step time
   or throughput through optimizer initialization and multiple complete steps.
6. If there is headroom, increase MBS; if TP was used for activation pressure,
   lower TP and remeasure. Change one of these two controls at a time.
7. Compare HybridEP with AllToAll on the same topology and precision.
8. Add communication overlap and CUDA graphs only after the memory and batch
   operating point is stable.

At every step, keep the dataset, sequence/image shapes, global batch, precision,
trainable parameters, and useful-work accounting fixed. A configuration that
fits is the baseline; it is not automatically the performance recipe.

## Representative Config Families

### FSDP-first GB200 path

```text
TP=1  CP=1  PP=1
EP sized to the expert topology, often large
Dispatcher: HybridEP on GB200-class systems
Recompute: none or cheap selective by default; full only with measured fit/throughput justification
```

### 3D-parallel GB200 path

```text
TP=1  CP=1  PP=1 or modest PP
EP and ETP sized to the expert topology
Dispatcher: HybridEP
CUDA Graph: start narrow, then widen only after the real-data path is stable
```

## Compatibility

| Feature | FSDP | 3D parallel |
|---|---|---|
| HybridEP on GB200 | strong default | strong default once topology is stable |
| CUDA graphs | useful after bring-up | useful, but more scope-sensitive |
| Freeze vision | natural fit | possible, but less often used as the headline perf path |
| Cheap selective recompute | appropriate alongside no recompute | appropriate alongside no recompute |

## Pitfalls

1. **Mock multimodal data is misleading**: it can make the decoder look much
   healthier than the real end-to-end VLM path.

2. **The vision encoder can dominate unexpectedly**: profile encoder, projector,
   and decoder separately before attributing everything to the dispatcher.

3. **Do not compare FSDP and 3D-parallel runs with different effective work**:
   normalize by useful tokens and workload shape, not only by step time.

4. **ETP is not free**: use it as a fit or topology tool, not as the default.

5. **Recompute and CUDA-graph choices are coupled**: the setting that gets the
   model to fit is often not the setting that gives the best steady-state speed.

6. **Qwen3.5 GDN recompute coverage is easy to overstate**: `gdn_norm_out`
   checkpoints the normalization/output portion, not the full GDN recurrence.
   Confirm the supported module names in the pinned Megatron-Core before
   replacing full recompute.

7. **High EP does not solve every memory problem**: it reduces expert-weight
   pressure but does not shard the vision encoder, embeddings, dense attention,
   or output head.
