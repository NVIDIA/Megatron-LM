# DeepSeek-V3 MXFP8 on 256 GB300: Megatron-FSDP v2 Matches v1

This document compares Megatron-FSDP v2 (`ddp.megatron_fsdp_version=2`) with v1 on a
DeepSeek-V3 MXFP8 pretraining recipe on 256 GB300 GPUs. It describes the setup, the code
changes needed, and how to reproduce the comparison.

With the code changes listed in [Code changes](#code-changes), v2 matches v1:

- **Loss:** Starting from identical weights with identical random routing, v1 and v2 print
  identical losses and gradient norms for the first two updates. Over 292 updates, their LM
  losses stay within 0.025 of each other (50-update averages).
- **Performance:** On the same 64 nodes, v2 takes 41.97 s per update and v1 takes 42.70 s.
  v2 is 1.7% faster.
- **Memory:** On rank 0, v2's peak reserved memory is 247.8 GiB and v1's is 253.6 GiB. Their
  steady-state allocated memory is the same (135 GiB).

## Results

### Loss

![LM loss of Megatron-FSDP v1 and v2](images/deepseek_v3_mxfp8_v1_v2_loss.png)

The figure shows the LM loss on rank 255 for two time-limited runs, one per version. In 4
hours, v1 completed 305 updates and v2 completed 292. The curves overlap for the whole run.

The table shows the LM loss averaged over 50-update windows:

| Updates | v1 | v2 | v2 − v1 |
| --- | ---: | ---: | ---: |
| 1–50 | 8.604 | 8.599 | −0.006 |
| 51–100 | 7.226 | 7.223 | −0.003 |
| 101–150 | 6.643 | 6.641 | −0.002 |
| 151–200 | 6.322 | 6.317 | −0.005 |
| 201–250 | 5.961 | 5.944 | −0.018 |
| 251–292 | 5.615 | 5.591 | −0.023 |

- **Updates 1 and 2:** The LM loss, MTP loss and gradient norm are equal in every printed
  digit. The LM losses are 11.92420 and 11.92438, and the gradient norms are 55.890 and
  55.990.
- **From update 3:** The versions differ only by floating-point rounding. At update 3 the LM
  loss is 10.93701 (v1) and 10.93851 (v2).
- **Run-to-run variation:** Two v2 runs with identical code and configuration differ by up to
  0.07 in these window averages. The v1–v2 difference is within that.
- **Code for these runs:** v2 used commits 1–4, 6 and 7 below. It did not use commit 5, which
  changes when gradients are packed for reduction but not the values reduced. The
  performance run in the next section used all seven commits. Its losses track v1 over its 12
  updates (9.0647 for v1 and 9.0634 for v2 at update 12).

### Performance

v1 and v2 ran one after the other on the same 64 nodes, 12 updates each. The table shows
rank 255, averaged over updates 6–8 and 11–12. Updates 1–5 include CUDA graph capture and
warmup, and updates 9–10 were profiled.

| | v1 | v2 |
| --- | ---: | ---: |
| s/update | 42.70 | **41.97 (−1.7%)** |
| TFLOP/s/GPU | 1496.7 | **1522.5** |

Step times vary by about 0.3–0.5 s from update to update.

### Memory

Rank 0, peaks over the whole run and allocated memory at the end (GiB):

| | v1 | v2 |
| --- | ---: | ---: |
| Max allocated | 172.21 | 177.08 |
| Max reserved | 253.59 | **247.84** |
| Allocated at the end | 135.44 | 134.95 |

## Setup

### Hardware

- 256 NVIDIA GB300 GPUs: 64 nodes with 4 GPUs each.
- The nodes span four NVL72 domains, with 16 nodes from each.
- Each expert-parallel group of 64 GPUs stays within one NVLink domain.

### Container and software

The runs used a NeMo Framework nightly container built on 2026-10-12, based on the NVIDIA
PyTorch 26.09 container. The Megatron-LM and Megatron-Bridge checkouts below were mounted
over the container's copies.

| Component | Version |
| --- | --- |
| PyTorch | 2.14.0a0+b2c75dd (NVIDIA 26.09) |
| CUDA | 13.4.1 |
| cuDNN | 9.26.0 (cuDNN frontend 1.29.0) |
| NCCL | 2.31.2 |
| Transformer Engine | 2.20.2+44f31bbe |
| DeepEP | 1.2.1 |
| Triton | 3.8.0 |
| CUTLASS DSL | 4.8.0 |
| Python | 3.12.3 |

### Code

| Repository | Commit |
| --- | --- |
| Megatron-LM | `a463e854a` (2026-11-17) plus the commits of this PR |
| Megatron-Bridge | `c77206abf` (2026-11-13), unmodified; it pins Megatron-LM `a463e854a` |

### Model and training configuration

The runs use the Megatron-Bridge recipe `deepseek_v3_pretrain_256gpu_gb300_fp8mx_hsdp_config`.
v1 and v2 use the same settings.

- **Model:** DeepSeek-V3 with 61 layers, 256 experts and one MTP layer.
- **Parallelism:** TP = PP = CP = 1 and EP = 64.
- **HSDP:** 4 DP-outer replicas × 64 DP-shard ranks.
  - DP shard: `optim_grads` for dense parameters, `optim_grads_params` for experts.
  - DP outer: `optim`.
- **Precision:** MXFP8 parameters and compute, FP32 main weights.
- **Performance features:**
  - combined 1F1B EP communication overlap;
  - fused grouped MLP;
  - delayed weight-gradient computation;
  - full-iteration CUDA graphs;
  - paged activation stash;
  - forced load balancing in the router.
- **Batch:** sequence length 4096, micro batch 1, global batch 15360.
- **Learning rate:** the schedule of the
  [MLCommons Training v6.1 DeepSeek-V3 submission](https://github.com/mlcommons/training_results_v6.1/tree/main/NVIDIA/benchmarks/deepseekv3_671b/implementations/theia-jhb_ngpu256_ngc26.09_nemo_cudnnv9.26.1):
  - peak `0.000024 × sqrt(15360 / 16384)` = 2.3238e-5;
  - 4 warmup iterations;
  - cosine decay to 1e-8 over 11996 iterations.

  Adam β (0.9, 0.95), weight decay 0.1 and gradient clipping 1.0 are the recipe defaults.
- **Data:** the MLPerf Llama 3.1 preprocessed C4 dataset (`c4-train.en_6_text_document`) with
  the Llama 3.1 tokenizer, and no validation.

Unlike the MLCommons submission, these runs start from random weights and keep the recipe's
forced load balancing, so routing does not depend on the weights.

Only these settings differ between v1 and v2:

| Setting | v1 | v2 |
| --- | --- | --- |
| `ddp.megatron_fsdp_version` | 1 | 2 |
| `ddp.megatron_fsdp_padded_shards` | `true` (default) | `false` |
| `ddp.fsdp_grad_staging_on_compute` | – | `true` |
| Optimizer | Megatron-FSDP distributed optimizer (TE FusedAdam) | `FullyShardedOptimizer` |

With MXFP8 parameters, v2's padded shard layout runs out of memory at initialization, so v2
uses the unpadded layout. Megatron-Bridge derives the remaining differences from the
version: `use_distributed_optimizer`, `overlap_grad_reduce`, `overlap_param_gather` and
`average_in_collective`.

### Launch

Each of the 256 ranks runs Megatron-Bridge's `scripts/training/run_recipe.py` from the
Megatron-Bridge checkout. Launch them with `srun`, 4 tasks per node, and set `RANK`,
`LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` per task. Add the checkouts to the
Python path with `PYTHONPATH=<bridge>/src:<megatron-lm>`.

Environment, set before Python starts:

```bash
# Recipe performance settings
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_EP_HT_EM_PULL_PUSH=1 NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=64
export NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1
export NVTE_BWD_LAYERNORM_SM_MARGIN=20 NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_CPU_OFFLOAD_V1=1 NVTE_CUTEDSL_FUSED_GROUPED_MLP=1
export NVTE_CUDNN_MXFP8_NORM_OUTPUT_IN_INPUT_DTYPE=0
export NVTE_NORM_BWD_USE_CUDNN=1 NVTE_NORM_FWD_USE_CUDNN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,graph_capture_record_stream_reuse:True
export PYTORCH_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export TORCH_NCCL_AVOID_RECORD_STREAMS=0 TORCH_NCCL_HIGH_PRIORITY=1

# Identical initial weights and random routing for v1 and v2 (debug commits 6 and 7)
export MCORE_DBG_DET_INIT=1 MCORE_DBG_DET_INIT_NUM_EXPERTS=256
export MCORE_DBG_ROUTER_RESEED=1
```

Command, for both versions:

```bash
python -u scripts/training/run_recipe.py \
    --recipe deepseek_v3_pretrain_256gpu_gb300_fp8mx_hsdp_config \
    --mode pretrain --max_steps 11996 --seq_length 4096 --global_batch_size 15360 \
    optimizer.lr=2.3238e-05 optimizer.min_lr=1e-08 \
    scheduler.lr_warmup_iters=4 scheduler.lr_decay_iters=11996 \
    dataset.data_path=<c4>/c4-train.en_6_text_document 'dataset.split="100,0,0"' \
    tokenizer.tokenizer_type=HuggingFaceTokenizer tokenizer.tokenizer_model=<llama-3.1-tokenizer> \
    tokenizer.vocab_size=null validation.eval_iters=0 train.eval_iters=0 \
    logger.log_throughput=true
```

For v2, append:

```bash
    ddp.megatron_fsdp_version=2 ddp.megatron_fsdp_padded_shards=false \
    ddp.fsdp_grad_staging_on_compute=true
```

The recipe reads the DeepSeek-V3 architecture from its Hugging Face `config.json`; no weights
are loaded.

## Code changes

This PR contains the Megatron-LM changes used for the runs above, as seven commits on top of
`a463e854a`.
- **Commits 1–5** are needed for v2 to run this recipe, to match v1's numerics, and to match
  v1's speed.
- **Commits 6 and 7** are debug-only changes that make the two versions start from identical
  weights and draw identical routing. They are not meant to be merged.

The related upstream PRs are listed for reference. Some have changed since these commits were
taken from them.

### Required changes

1. **Complete backward from the combined 1F1B schedule.**
   - *Problem:* The combined 1F1B EP-overlap schedule runs forward and backward without the
     ordinary module hooks. v2 counted gradient contributions per parameter to decide when a
     unit's gradients were complete, and under this schedule it could not tell.
   - *Fix:* v2 now submits a unit's gradient reductions after the schedule's last backward use
     of that unit.
   - Related: [#7582](https://github.com/NVIDIA/Megatron-LM/pull/7582).
2. **Unshard EP-overlap experts at module boundaries.**
   - *Problem:* Under the same schedule, the fused `TEGroupedMLP` path read expert weights
     that were still sharded.
   - *Fix:* v2 now unshards experts at module boundaries, so that path sees gathered weights.
   - Related: [#9533](https://github.com/NVIDIA/Megatron-LM/pull/9533).
3. **Round MXFP8 main weights to the model dtype before quantizing.**
   - *Problem:* v2 quantized its FP32 main weights directly to MXFP8 after each update. The
     distributed optimizer, Megatron-FSDP v1 and Transformer Engine's
     `quantize_master_weights()` cast them to the parameters' BF16 dtype first. About 1/16 of
     BF16-initialized weights sit exactly on E4M3 rounding ties, so quantizing FP32 directly
     lets updates far below a BF16 ULP move those weights a full E4M3 step.
   - *Fix:* v2 now casts the main weights to the parameters' dtype before quantizing, as the
     other paths do.
   - *Effect:* Without this commit, v2 departs from v1 at update 3 (LM loss 10.97123 vs
     10.93701, gradient norm 510.9 vs 476.3). Over 236 updates, the difference stays within
     run-to-run variation.
4. **Open the Megatron-Bridge FSDP context with `REDUCE_OUTER`.**
   - *Problem:* `megatron/training/models/dist_utils.py`, which Megatron-Bridge uses to wrap
     the model, left the default `REDUCE_OUTER_AND_WAIT`. With commit 1's schedule-driven
     reductions, v2 failed at the first update with "Gradient reduction has no pending
     autograd completion callback".
   - *Fix:* use `REDUCE_OUTER`, as `megatron/training/training.py` does.
5. **Stage packed gradients on the compute stream**
   (`ddp.fsdp_grad_staging_on_compute=true`).
   - *Problem:* v2 packed each gradient group for reduction after making the compute stream
     wait for everything queued on the reduction stream, including the previous group's
     reduction. This stalled compute for 0.5–2 ms about once per layer and microbatch, and
     made v2 about 5% slower than v1.
   - *Fix:* v2 now packs on the compute stream, including under the combined 1F1B schedule,
     so compute no longer waits for earlier reductions.
   - Related: [#9706](https://github.com/NVIDIA/Megatron-LM/pull/9706), which contains
     [#8856](https://github.com/NVIDIA/Megatron-LM/pull/8856).

### Debug-only changes for the loss comparison

Both changes run once, outside the CUDA graph, so they do not affect step time.

6. **Sharding-independent initialization** (`MCORE_DBG_DET_INIT=1`,
   `MCORE_DBG_DET_INIT_NUM_EXPERTS=256`).
   - *Why:* v1 and v2 shard parameters differently, so the same seed does not give them the
     same initial weights.
   - *What it does:* After the model is built, every parameter is overwritten once with values
     that depend only on its global name and shape.
7. **Reseed the expert-parallel RNG before the first router call**
   (`MCORE_DBG_ROUTER_RESEED=1`).
   - *Why:* With forced load balancing, the router draws random logits from the
     expert-parallel RNG stream. v1 also draws from that stream while initializing expert
     weights and v2 does not, so the two route tokens differently from the first microbatch on.
   - *What it does:* The stream is reseeded once, right before the first router call, with the
     seed `model_parallel_cuda_manual_seed` uses (1234 + 1024 + 100 × EP rank + ETP rank).

### Fixes already in the base commit

These fixes were found while bringing up this comparison and are merged into `a463e854a`:

- **v2:**
  - [#8683](https://github.com/NVIDIA/Megatron-LM/pull/8683): reduction stream joins CUDA
    graph capture.
  - [#8637](https://github.com/NVIDIA/Megatron-LM/pull/8637): delayed weight-gradient marker.
  - [#8828](https://github.com/NVIDIA/Megatron-LM/pull/8828),
    [#8949](https://github.com/NVIDIA/Megatron-LM/pull/8949) and
    [#8393](https://github.com/NVIDIA/Megatron-LM/pull/8393): local gradients and in-place
    weights on single-rank DP axes.
  - [#9122](https://github.com/NVIDIA/Megatron-LM/pull/9122): gradient finalization modes.
- **v1:**
  - [#8941](https://github.com/NVIDIA/Megatron-LM/pull/8941): DP-outer gradients reduced
    twice.
  - [#9114](https://github.com/NVIDIA/Megatron-LM/pull/9114): gradient bucket freed during
    reduce-scatter.
  - [#8952](https://github.com/NVIDIA/Megatron-LM/pull/8952): router buffers overwritten at
    meta-device initialization.
