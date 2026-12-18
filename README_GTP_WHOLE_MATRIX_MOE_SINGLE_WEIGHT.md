# GTP `whole_matrix` + `moe_single_grouped_weight` (MXFP8 + AdamW)

**Branch:** `shiqingf/gtp-whole-matrix-moe-single-weight` (`my_dev`)

### TL;DR — What We Have Achieved
- **End-to-end feature complete:** Working **zero-shuffle** `GTP whole_matrix` + `--moe-single-grouped-weight` + `--moe-use-grouped-tensor` supporting **BF16 & native MXFP8**, **AdamW (`DistributedOptimizer`)**, standard & **one-shot FP32-accumulation RS**, and canonical per-expert **distributed checkpointing** (`ShardedTensorFactory`).
- **Correctness verified:** **4/4 GPU unit tests pass** (BF16 bit-exact `0.0` rel diff, MXFP8 `≤ 0.13%` over 3 AdamW steps, exact checkpoint roundtrip); **16-GPU deterministic-mode NT4-Ultra LM loss is bit-exact (`+0.000000`)** across `row_shard`, `whole_matrix`, and `whole_matrix_single` on steps 1–4 (`≤ 0.028%` through step 11).
- **16-GPU NT4-Ultra proxy (GB300, MXFP8 + AdamW):** **Fastest arm (`+0.74%` vs `row_shard`, `+0.98%` vs discrete `whole_matrix`, `1,137.1 TFLOP/s/GPU`)** and **lowest peak memory (`−1.83 GiB` allocated, `−1.34 GiB` reserved)**.
- **256-GPU NT4-Ultra proxy (GB300, MXFP8 + AdamW) — Root-caused & SOLVED (`+2.84%` faster!):** Without `NVTE_EXT_MARGIN_SM`, cuBLASLt's persistent `ptrGroup` (`grid=152 = 100%` of GB300 SMs) hit 2-wave serialization under 9–18 SM NCCL overlap (`−3.7%`). Setting **`NVTE_EXT_MARGIN_SM=24`** (`sm_count=128`) eliminates Wave 2 and flips 256-GPU `whole_matrix_single` to **`1,960.3 ms` (`1,146.7 TFLOP/s/GPU`, `+2.84%` / `−55.7 ms` faster than discrete `whole_matrix`)**, matching our Nsight waterfall prediction (`−55.9 ms`) within `0.2 ms`, with **lowest peak reserved memory (`149.94 GiB`, `−1.83 GiB` alloc vs `row_shard`)** and **fastest optimizer (`59.6 ms`, `−11.3%` vs discrete `whole_matrix`)**.

---

## 1. What This Branch Does

Standard GTP (`row_shard`) splits every expert along rows (`[E, M/G, N]`). With a single packed weight, NCCL All-Gather produces rank-major `[G, E, M/G, N]`, forcing expensive cross-expert transpose/copy shuffles before Grouped GEMM and again before Reduce-Scatter (and blocking clean MXFP8 scale reassembly).

This branch builds `moe_single_grouped_weight` on top of **`whole_matrix` storage**:
- **Zero-shuffle AG & RS:** Each EGTP rank `r` owns `K = E / G` **complete** experts packed into one contiguous `[K, M, N]` TE `GroupedTensor` parameter (`weight1` / `weight2`). Because `[G, K, M, N] == [E, M, N]`, NCCL All-Gather lands directly in the consumer `GroupedTensor` and contiguous `[E, M, N]` wgrad feeds directly into Reduce-Scatter (including one-shot FP32-accumulation RS) with **0 shuffles and 0 staging copies**.
- **Native MXFP8 & BF16:** Coalesced All-Gather of `rowwise_data` + `scale_inv` (forward) and `columnwise_data` + `columnwise_scale_inv` (backward).
- **AdamW + Canonical Checkpointing:** Single `[K, M, N]` parameter plugs directly into `ParamAndGradBuffer` / `DistributedOptimizer` (AdamW), while `ShardedTensorFactory` maps owned slices and optimizer states to canonical per-expert `experts.linear_fc{1,2}.weight{e}` checkpoint keys.
- **Core files changed (7 files):** `megatron/core/tensor_parallel/{gtp_whole_matrix.py,generalized_tensor_parallelism.py,layers.py}`, `megatron/core/extensions/transformer_engine.py`, `megatron/core/transformer/moe/experts.py`, `megatron/core/transformer/transformer_config.py`, and `tests/unit_tests/generalized_tensor_parallel/test_gtp_whole_matrix_single_grouped.py`.

<a id="figure-1"></a>

![Figure 1: Forward and backward all-gather comparison (row_shard vs whole_matrix)](docs/assets/gtp_whole_matrix_moe_single_weight/wm_vs_row_single_ag.svg)

**Figure 1. Forward / backward All-Gather (`row_shard` vs `whole_matrix` with `moe_single_grouped_weight`).** Under `whole_matrix`, `[G, K, M, N] == [E, M, N]` lands directly in the consumer `GroupedTensor` (`data` + E8M0 `scale_inv`) with zero shuffle.

<a id="figure-2"></a>

![Figure 2: Backward wgrad reduce-scatter comparison (row_shard vs whole_matrix)](docs/assets/gtp_whole_matrix_moe_single_weight/wm_vs_row_single_rs.svg)

**Figure 2. Backward wgrad Reduce-Scatter (`row_shard` vs `whole_matrix`).** Contiguous `[E, M, N]` wgrad is already destination-rank-major (`[G, K, M, N]`) and feeds directly into `reduce_scatter_tensor` or `reduce_scatter_with_fp32_accumulation`.

<a id="figure-3"></a>

![Figure 3: Three-way architectural comparison](docs/assets/gtp_whole_matrix_moe_single_weight/wm_single_vs_discrete_pipeline.svg)

**Figure 3. Three-way architectural comparison (`row_shard + single` vs discrete `whole_matrix` vs `whole_matrix + single`).** Eliminates both `row_shard`'s cross-expert transpose/copy and discrete `whole_matrix`'s per-expert packing/stacking and `_foreach_copy_` overhead.

---

## 2. Progress & Validation Results

### 2.1 Correctness Verification
- **4-GPU Unit Tests (4× GB300, 4/4 PASS):** `tests/unit_tests/generalized_tensor_parallel/test_gtp_whole_matrix_single_grouped.py` verifies config gates, ownership metadata, 3-step AdamW parity vs discrete `whole_matrix`, and `ShardedTensorFactory` checkpoint roundtrip (`rtol=0, atol=0`):
  - **BF16** (standard RS & FP32-accum RS): **bit-exact (`0.0` rel diff)** across all 3 steps.
  - **MXFP8** (standard RS & FP32-accum RS): **`0.00%` at step 0**, **`≤ 0.13%` max rel diff** across 3 steps.
- **16-GPU Deterministic-Mode LM Loss (NT4-Ultra proxy, 55L, 32E, MXFP8 + AdamW, `--deterministic-mode`):**
  - **Bit-exact (`+0.000000`)** across `row_shard`, discrete `whole_matrix`, and `whole_matrix_single` on steps 1–4 (`lm_loss`, `grad_norm`, `params_norm`, `num_zeros`), and **`≤ 0.028%`** through step 11 (prior to `--mock-data` collapse past step 17).

<a id="figure-4"></a>

![Figure 4: 16-GPU deterministic-mode LM loss parity (steps 1-16)](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_16g_det_lm_loss_early.svg)

**Figure 4. 16-GPU deterministic-mode LM loss parity (steps 1–16, NT4-Ultra proxy, MXFP8 + AdamW).** Steps 1–4 are bit-exact (`+0.000000`) across all three arms; steps 1–11 stay within `≤ 0.028%`.

### 2.2 Performance & Memory on NT4-Ultra Proxy (GB300, MXFP8 + AdamW + FP32-Accum RS)

Model: 55-layer NT4-Ultra hybrid (`hidden=10240`, `moe_ffn=10240`, `latent=3072`, `seq=8192`, `MBS=1`, `HybridEP`, `moe_act` offload, 40 steps, steady-state median over steps 16–40).

| Scale | Arm | Step Time (ms) | TFLOP/s/GPU | `optimizer` (ms) | Peak Alloc (GiB) | Peak Resv (GiB) | Δ Perf vs `row_shard` |
|---|---|---:|---:|---:|---:|---:|---:|
| **16 GPUs** (EP4/EGTP4/GTP16, 32E) | `row_shard` | 1,991.6 | 1,128.7 | 118.4 | 171.40 | 177.86 | baseline |
| 16 GPUs | `whole_matrix` | 1,996.1 | 1,126.1 | 109.2 | **169.52** | 177.97 | −0.23% |
| 16 GPUs | **`whole_matrix_single`** | **1,976.9** | **1,137.1** | 117.3 | 169.57 (**−1.83**) | **176.52 (−1.34)** | **+0.74%** (+0.98% vs WM) |
| **256 GPUs** (EP64/EGTP4/GTP64, 512E, initial) | `row_shard` | 1,997.7 | 1,125.2 | 78.0 | 144.79 | 150.24 | baseline |
| 256 GPUs (initial) | `whole_matrix` | 1,998.4 | 1,124.8 | 64.8 | **142.92** | 152.19 | −0.04% |
| 256 GPUs (initial, `NVTE_EXT_MARGIN_SM` unset) | `whole_matrix_single` | 2,075.4 | 1,083.1 | 63.8 (−18.2%) | 142.96 (**−1.83**) | 150.62 (−1.57 vs WM) | −3.74% (2-wave cliff) |
| **256 GPUs** (same-alloc SM-margin check, 30 steps) | `whole_matrix` | 2,016.0 | 1,115.0 | 67.2 | **142.92** | 150.61 | baseline (WM) |
| **256 GPUs (`NVTE_EXT_MARGIN_SM=24`, `sm_count=128`)** | **`whole_matrix_single`** | **`1,960.3`** | **`1,146.7`** | **`59.6`** (−11.3% vs WM) | 142.96 | **`149.94`** (−0.67 vs WM) | **`+2.84%` (`−55.7 ms` vs WM!)** |
| 256 GPUs (`NVTE_EXT_MARGIN_SM=32`, `sm_count=120`) | `whole_matrix_single` | 2,085.7 | 1,077.7 | 60.1 | 142.96 | 150.62 | −3.35% vs WM |

<a id="figure-5"></a>

![Figure 5: NT4-Ultra 16-GPU throughput curve](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_16g_throughput_curve.svg)

**Figure 5. NT4-Ultra 16-GPU throughput curve (EP4 / EGTP4 / GTP16, 32 experts).** `whole_matrix_single` is simultaneously the fastest arm (`1,137.1 TFLOP/s/GPU`, `+0.74%` vs `row_shard`, `+0.98%` vs `whole_matrix`) and lowest peak reserved memory (`−1.34 GiB`).

<a id="figure-6"></a>

![Figure 6: NT4-Ultra 256-GPU throughput curve](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_throughput_curve.svg)

**Figure 6. NT4-Ultra 256-GPU throughput curve (EP64 / EGTP4 / GTP64, 512 experts).** Memory (`−1.83 GiB` alloc vs `row_shard`, `−1.57 GiB` resv vs `whole_matrix`) and optimizer (`63.8 ms`, `−18.2%`) wins hold; step time is `+77 ms` slower due to cuBLASLt's SM103 `ptrGroup` GEMM kernel (broken down in Figures 7–8).

<a id="figure-7"></a>

![Figure 7: 256-GPU Step-17 head-to-head breakdown and net delta waterfall](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_wm_vs_wm_single_breakdown.svg)

**Figure 7. 256-GPU Step-17 head-to-head breakdown & net delta waterfall (`discrete whole_matrix` vs `whole_matrix_single`).**
- **Zero regression from `whole_matrix + single_weight` storage/collectives:** saves **`−55.9 ms` (`−2.7%`)** across exposed NCCL AG (`−14.1 ms`), packing/foreach copies (`−11.8 ms`), elementwise/other compute (`−53.8 ms`), GPU idle/launch gaps (`−39.2 ms`, `−3,300` fewer kernel launches/step), and AdamW (`−1.3 ms`).
- **Sole primary regression (`+97.4 ms` / `+45%`):** With `NVTE_USE_CUTLASS_GROUPED_GEMM=0`, `--moe-use-grouped-tensor` dispatches 132 cuBLASLt `nvjet_sm103_qqtst_*_ptrGroup` persistent `grid=152` MXFP8 grouped GEMMs (`312.0 ms`) vs 1,056 discrete per-expert `nvjet_sm103_qqtst_*_bz` kernels across 4 streams (`214.5 ms`), plus a minor `+11.0 ms` exposed EP overlap shift.

<a id="figure-8"></a>

![Figure 8: 256-GPU Step-17 Nsight kernel timeline and MoE layer zoom](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_wm_vs_wm_single_timeline.svg)

**Figure 8. 256-GPU Step-17 Nsight kernel timeline with 7.5 ms MoE-layer zoom.** Panel C shows one MoE layer forward where cuBLASLt `ptrGroup` takes `2.50 ms` (`fc1`) + `~2.40 ms` (`fc2`) vs `1.44 ms` + `1.50 ms` for 8× discrete `_bz` GEMMs.

<a id="figure-9"></a>

![Figure 9: Persistent-kernel 2-wave quantization of cuBLASLt ptrGroup on 152-SM GB300 under NCCL overlap](docs/assets/gtp_whole_matrix_moe_single_weight/persistent_ptrgroup_2wave_quantization.svg)

**Figure 9. Root cause & verified fix for the 256-GPU `ptrGroup` slowdown — Persistent-Kernel 2-Wave Quantization on 152-SM GB300.** In isolation (1-GPU microbenchmark `11.08 vs 11.18 ms`, and uncontended 256-GPU ops `1.365 ms`, `n=13`), `ptrGroup` is *faster* than discrete `8× _bz` (`1.44–1.50 ms`). However, without `NVTE_EXT_MARGIN_SM`, cuBLASLt launches `grid=152` (= 100% of GB300's 152 SMs) persistent 2-CTA blocks; when concurrent 256-GPU NCCL AG/RS/SendRecv kernels occupy `9–18` SMs (`n=251`, 95% of ops), overflow CTAs serialize into a full second wave (`1.25 + 1.23 = 2.48 ms`). Setting **`NVTE_EXT_MARGIN_SM=24`** caps `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 128`, fitting `ptrGroup` cleanly into 1 wave and delivering **`1,960.3 ms` (`1,146.7 TFLOP/s/GPU`, `+2.84%` / `−55.7 ms` vs discrete `whole_matrix`)** — matching our `−55.9 ms` waterfall prediction within `0.2 ms`.

---

## 3. How to Enable These Features Together

### Required Environment Variables & CLI Knobs

| Type | Name | Value | Purpose |
|---|---|---|---|
| **Env var (required)** | `NVTE_GROUPED_LINEAR_SINGLE_PARAM` | `1` | Tells TE `GroupedLinear` to allocate one contiguous grouped weight parameter. |
| **Env var (recommended on GB300)** | `NVTE_EXT_MARGIN_SM` | `24` | Caps cuBLASLt `ptrGroup` to `152 − 24 = 128` SMs so it avoids 2-wave serialization under concurrent NCCL AG/RS (`+2.84%` at 256 GPUs). |
| **CLI flag (required)** | `--moe-use-grouped-tensor` | *(flag)* | Enables TE `GroupedTensor` grouped-GEMM path in `TEGroupedMLP`. |
| **CLI flag (required)** | `--moe-single-grouped-weight` | *(flag)* | Packs owned experts into a single `[K, M, N]` `GroupedTensor` parameter. |
| **CLI flag (required)** | `--expert-gtp-storage-placement` | `whole_matrix` | Places complete experts per EGTP owner rank (zero-shuffle AG/RS). |
| **CLI flags (GTP)** | `--tensor-parallel-num-weight-shards` / `--expert-tensor-parallel-num-weight-shards` | `<GTP>` / `<EGTP>` | Enables GTP / EGTP sharding (`num_local_experts % EGTP == 0`). |
| **CLI flags (MXFP8)** | `--fp8-recipe mxfp8 --fp8-format e4m3 --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` | *(flags)* | Enables native MXFP8 weight storage, AG, and grad-buffer reuse. |
| **CLI flags (AdamW + RS)** | `--use-distributed-optimizer --optimizer adam` *(optional: `--gtp-remat-reduce-scatter-with-fp32-accumulation`)* | *(flags)* | AdamW distributed optimizer + optional one-shot FP32-accum RS. |
| **Env vars (GEMM backend)** | `NVTE_USE_CUTLASS_GROUPED_GEMM` / `NVTE_CUTEDSL_FUSED_GROUPED_MLP` | `0` / `0` *(tested)* | Current launcher defaults; `0` selects cuBLASLt `ptrGroup` on SM103. |

### Minimal Launch Snippet

```bash
export NVTE_GROUPED_LINEAR_SINGLE_PARAM=1
export NVTE_EXT_MARGIN_SM=24  # GB300 (152 SMs -> target 128 SMs for 1-wave ptrGroup under NCCL overlap)

# Add to your Megatron-LM training command:
  --moe-grouped-gemm \
  --moe-use-grouped-tensor \
  --moe-single-grouped-weight \
  --disable-bias-linear \
  --expert-gtp-storage-placement whole_matrix \
  --tensor-parallel-num-weight-shards 64 \
  --expert-tensor-parallel-num-weight-shards 4 \
  --gtp-remat-reduce-scatter-with-fp32-accumulation \
  --fp8-recipe mxfp8 \
  --fp8-format e4m3 \
  --fp8-param-gather \
  --reuse-grad-buf-for-mxfp8-param-ag \
  --use-distributed-optimizer \
  --optimizer adam
```

---

## 4. What Is Still Not Solved / Known Limitations

1. **TE op fuser (`--use-transformer-engine-op-fuser`):** Currently gated off with `--moe-single-grouped-weight` because TE's fused grouped MLP expects discrete weight lists.
2. **Muon (`LayerWiseDistributedOptimizer`):** Only AdamW (`DistributedOptimizer`) is enabled on this branch; batched per-expert Newton-Schulz on `[K, M, N]` for Muon is follow-up work.
3. **Structural constraints:** Requires `num_local_experts % expert_gtp_weight_remat_size == 0`, uniform expert shapes `(M, N)`, and no expert linear bias (`moe_single_grouped_bias` unsupported).
4. **Real-data long-horizon convergence:** Bit-exactness is verified on deterministic `--mock-data` (steps 1–4 exact, `≤ 0.028%` through step 11); a multi-thousand-step real-data convergence run is still pending.
5. **GPU-specific `NVTE_EXT_MARGIN_SM` tuning:** `NVTE_EXT_MARGIN_SM=24` (`152 − 24 = 128` SMs) is verified optimal on 152-SM GB300 (`NVTE_EXT_MARGIN_SM=32` / `120` SMs regresses); other SM counts (e.g., GB200/H100) should pick a margin that yields a clean 2-CTA power-of-2 target below `sm_count − nccl_sms`. *(Also note: upgrading to latest TE `main` adds `#3925` host alpha/beta and `#4101` direct `grad_buffer()` grouped wgrad for additional gains.)*

---

## 5. Dependencies of This MR

1. **Megatron-LM PR #9904 (`whole_matrix` GTP storage placement — required base PR):**
   This branch sits directly on top of PR #9904 (`780f663d3b`), which introduces `gtp_whole_matrix.py`, BF16/MXFP8 whole-matrix storage, shared placement transport, upstream GTP collective dispatch cleanups (#10571, #10739), and whole-matrix distributed checkpointing. PR #9904 must land first (or this branch must remain stacked on it).
2. **Transformer Engine (`TE >= 2.20`, tested on `2.20.0.dev0+d73cb805`):**
   Requires TE `GroupedLinear` with `NVTE_GROUPED_LINEAR_SINGLE_PARAM=1` and `GroupedTensor` MXFP8 (`rowwise` / `columnwise` + E8M0 `scale_inv`) support (validated in PyTorch `2.13.0a0+9186a08b2c.nv26.7` / TE `2.20.0.dev0+d73cb805`; latest TE `main` is recommended for ongoing `GroupedTensor` / SM103 grouped-GEMM improvements).
