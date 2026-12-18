# GTP `whole_matrix` + `moe_single_grouped_weight` (MXFP8 + AdamW)

**Branch:** `shiqingf/gtp-whole-matrix-moe-single-weight` (`my_dev`)

### Highlights (TL;DR)
- **Feature complete:** Zero-shuffle `GTP whole_matrix` + `--moe-single-grouped-weight` + `--moe-use-grouped-tensor` supporting **BF16 & native MXFP8** (`--fp8-param-gather`), **AdamW (`DistributedOptimizer`)**, standard & **FP32-accum RS**, and canonical per-expert **distributed checkpointing**.
- **Correctness verified:** **4/4 GPU unit tests pass** (BF16 bit-exact `0.0`, MXFP8 `≤ 0.13%` over 3 AdamW steps, exact checkpoint roundtrip); **16-GPU deterministic NT4-Ultra LM loss is bit-exact (`+0.000000`)** on steps 1–4 (`≤ 0.028%` through step 11).
- **16-GPU NT4-Ultra (GB300, MXFP8 + AdamW):** **Fastest (`1,137.1 TFLOP/s/GPU`, `+0.74%` vs `row_shard`, `+0.98%` vs discrete `whole_matrix`)** and **lowest memory (`−1.83 GiB` alloc, `−1.34 GiB` resv)**.
- **256-GPU NT4-Ultra (GB300, MXFP8 + AdamW):** With **`NVTE_EXT_MARGIN_SM=24`** (`sm_count = 128`), delivers **`1,960.3 ms` (`1,146.7 TFLOP/s/GPU`, `+2.84%` / `−55.7 ms` vs discrete `whole_matrix`)**, **lowest peak reserved memory (`149.94 GiB`, `−1.83 GiB` alloc vs `row_shard`)**, and **fastest optimizer (`59.6 ms`, `−11.3%`)**.

---

## 1. What This Branch Does

Standard GTP (`row_shard`) shards each expert across rows (`[E, M/G, N]`), so All-Gather produces rank-major `[G, E, M/G, N]` — requiring costly cross-expert shuffles before Grouped GEMM and Reduce-Scatter.

This branch builds `moe_single_grouped_weight` on **`whole_matrix` storage**:
- **Zero-shuffle AG & RS:** Each EGTP rank owns `K = E / G` **complete** experts in one contiguous `[K, M, N]` TE `GroupedTensor` (`weight1` / `weight2`). Since `[G, K, M, N] == [E, M, N]`, All-Gather lands directly in the consumer `GroupedTensor` and `[E, M, N]` wgrad feeds directly into Reduce-Scatter (incl. FP32-accum RS) with **0 shuffles and 0 staging copies**.
- **Native MXFP8 & BF16:** With `--fp8-param-gather`, pre-quantized MXFP8 `rowwise`/`columnwise` data + E8M0 `scale_inv` are gathered directly (zero post-AG weight quantization).
- **AdamW + Canonical Checkpointing:** Single `[K, M, N]` param plugs directly into `DistributedOptimizer` (AdamW); `ShardedTensorFactory` maps weights & optimizer states to canonical per-expert `experts.linear_fc{1,2}.weight{e}` keys.
- **Files changed (7):** `megatron/core/tensor_parallel/{gtp_whole_matrix.py,generalized_tensor_parallelism.py,layers.py}`, `megatron/core/extensions/transformer_engine.py`, `megatron/core/transformer/moe/experts.py`, `megatron/core/transformer/transformer_config.py`, and `tests/unit_tests/generalized_tensor_parallel/test_gtp_whole_matrix_single_grouped.py`.

<a id="figure-1"></a>

![Figure 1: Forward and backward all-gather comparison (row_shard vs whole_matrix)](docs/assets/gtp_whole_matrix_moe_single_weight/wm_vs_row_single_ag.svg)

**Figure 1. Forward / backward All-Gather (`row_shard` vs `whole_matrix`).** `[G, K, M, N] == [E, M, N]` lands directly in the consumer `GroupedTensor` with zero shuffle.

<a id="figure-2"></a>

![Figure 2: Backward wgrad reduce-scatter comparison (row_shard vs whole_matrix)](docs/assets/gtp_whole_matrix_moe_single_weight/wm_vs_row_single_rs.svg)

**Figure 2. Backward wgrad Reduce-Scatter (`row_shard` vs `whole_matrix`).** Contiguous `[E, M, N]` wgrad feeds directly into `reduce_scatter_tensor` or FP32-accum RS.

<a id="figure-3"></a>

![Figure 3: Three-way architectural comparison](docs/assets/gtp_whole_matrix_moe_single_weight/wm_single_vs_discrete_pipeline.svg)

**Figure 3. Three-way architecture comparison.** Eliminates both `row_shard`'s cross-expert shuffle and discrete `whole_matrix`'s per-expert packing / `_foreach_copy_` overhead.

---

## 2. Progress & Validation Results

### 2.1 Correctness
- **4-GPU Unit Tests (4/4 PASS):** `test_gtp_whole_matrix_single_grouped.py` verifies config gates, ownership metadata, 3-step AdamW parity vs discrete `whole_matrix` (**BF16: `0.0` bit-exact**; **MXFP8: `0.00%` step 0, `≤ 0.13%` over 3 steps**), and exact checkpoint roundtrip (`rtol=0, atol=0`).
- **16-GPU Deterministic LM Loss (NT4-Ultra proxy, MXFP8 + AdamW):** Bit-exact (`+0.000000`) on steps 1–4 across `row_shard`, `whole_matrix`, and `whole_matrix_single`, and `≤ 0.028%` through step 11.

<a id="figure-4"></a>

![Figure 4: 16-GPU deterministic-mode LM loss parity (steps 1-16)](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_16g_det_lm_loss_early.svg)

**Figure 4. 16-GPU deterministic LM loss parity (steps 1–16, MXFP8 + AdamW).**

### 2.2 Performance & Memory on NT4-Ultra Proxy (GB300, MXFP8 + AdamW + FP32-Accum RS)

55-layer hybrid (`hidden=10240`, `moe_ffn=10240`, `latent=3072`, `seq=8192`, `MBS=1`, `HybridEP`, `moe_act` offload, steady-state medians).

| Scale | Arm | Step Time (ms) | TFLOP/s/GPU | `optimizer` (ms) | Peak Alloc (GiB) | Peak Resv (GiB) | Δ Perf |
|---|---|---:|---:|---:|---:|---:|---:|
| **16 GPUs** (32E, EP4/EGTP4/GTP16) | `row_shard` | 1,991.6 | 1,128.7 | 118.4 | 171.40 | 177.86 | baseline |
| 16 GPUs | `whole_matrix` | 1,996.1 | 1,126.1 | 109.2 | **169.52** | 177.97 | −0.23% vs RS |
| 16 GPUs | **`whole_matrix_single`** | **1,976.9** | **1,137.1** | 117.3 | 169.57 (**−1.83**) | **176.52 (−1.34)** | **+0.74% vs RS / +0.98% vs WM** |
| **256 GPUs** (512E, initial) | `row_shard` | 1,997.7 | 1,125.2 | 78.0 | 144.79 | 150.24 | baseline |
| 256 GPUs (initial) | `whole_matrix` | 1,998.4 | 1,124.8 | 64.8 | **142.92** | 152.19 | −0.04% vs RS |
| 256 GPUs (initial, no SM margin) | `whole_matrix_single` | 2,075.4 | 1,083.1 | 63.8 | 142.96 (**−1.83**) | 150.62 | −3.74% (2-wave cliff) |
| **256 GPUs** (same-alloc, 30 steps) | `whole_matrix` | 2,016.0 | 1,115.0 | 67.2 | **142.92** | 150.61 | baseline (WM) |
| **256 GPUs (`NVTE_EXT_MARGIN_SM=24`)** | **`whole_matrix_single`** | **`1,960.3`** | **`1,146.7`** | **`59.6`** (−11.3%) | 142.96 | **`149.94`** (−0.67) | **`+2.84%` (`−55.7 ms` vs WM!)** |
| 256 GPUs (`NVTE_EXT_MARGIN_SM=32`) | `whole_matrix_single` | 2,085.7 | 1,077.7 | 60.1 | 142.96 | 150.62 | −3.35% vs WM |

<a id="figure-5"></a>

![Figure 5: NT4-Ultra 16-GPU throughput curve](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_16g_throughput_curve.svg)

**Figure 5. 16-GPU throughput curve.** `whole_matrix_single` is fastest (`1,137.1 TFLOP/s/GPU`, `+0.98%` vs WM) with lowest reserved memory (`−1.34 GiB`).

<a id="figure-6"></a>

![Figure 6: NT4-Ultra 256-GPU throughput curve](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_throughput_curve.svg)

**Figure 6. 256-GPU throughput curve (with `NVTE_EXT_MARGIN_SM=24`).** Setting `NVTE_EXT_MARGIN_SM=24` (`sm_count=128`) flips `whole_matrix_single` from `1,083.1` (no margin) to **`1,146.7 TFLOP/s/GPU` (`+2.84%` / `−55.7 ms` vs discrete `whole_matrix`)**, while `NVTE_EXT_MARGIN_SM=32` (`120` SMs) regresses to `1,077.7`.

### 2.3 256-GPU Root-Cause & Post-Fix Nsight Analysis

<a id="figure-7"></a>

![Figure 7: 256-GPU Step-17 head-to-head breakdown before NVTE_EXT_MARGIN_SM](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_wm_vs_wm_single_breakdown.svg)

**Figure 7. Pre-fix Step-17 breakdown (no SM margin).** `whole_matrix + single_weight` storage/collectives won **`−55.9 ms`** (copies, AG, idle, AdamW), masked solely by a **`+97.4 ms` (`+45%`)** cuBLASLt `ptrGroup` MXFP8 GEMM regression.

<a id="figure-8"></a>

![Figure 8: 256-GPU Step-17 Nsight kernel timeline and MoE layer zoom](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_wm_vs_wm_single_timeline.svg)

**Figure 8. Pre-fix Step-17 Nsight timeline + 7.5 ms forward MoE zoom.** Under concurrent 8-SM IB AG, `ptrGroup` takes `2.50 ms` (`fc1`) + `2.32 ms` (`fc2`) vs `1.44 ms` + `1.51 ms` for `8×` discrete `_bz` (`beta=0`) GEMMs.

<a id="figure-9"></a>

![Figure 9: Persistent-kernel 2-wave quantization of cuBLASLt ptrGroup on 152-SM GB300 under NCCL overlap](docs/assets/gtp_whole_matrix_moe_single_weight/persistent_ptrgroup_2wave_quantization.svg)

**Figure 9. Root cause & verified fix — Persistent-Kernel 2-Wave Quantization on 152-SM GB300.** Without `NVTE_EXT_MARGIN_SM`, persistent `ptrGroup` launches `grid=152` (= 100% of GB300 SMs); concurrent 8–16 SM NCCL AG/RS kernels force overflow CTAs into a serialized 2nd wave (`1.365 → 2.476 ms`). **`NVTE_EXT_MARGIN_SM=24`** caps `grid=128`, fitting cleanly in 1 wave.

<a id="figure-10"></a>

![Figure 10: Post-fix 256-GPU Step-17 head-to-head breakdown after NVTE_EXT_MARGIN_SM=24 (job 6505516)](docs/assets/gtp_whole_matrix_moe_single_weight/nt4_256g_wm_vs_wm_single_sm24_breakdown.svg)

**Figure 10. Post-fix Step-17 breakdown after `NVTE_EXT_MARGIN_SM=24` (Job `6505516`).** All 132 `ptrGroup` ops launch at `grid=128`, cutting MoE GEMM time from `312.0 → 205.5 ms` (**`−15.3 ms` / `−6.9%` faster than discrete `1,056× _bz`**) with only `+3.7 ms` (`+0.7%`) dense-GEMM SM-cap tax — flipping net Step-17 time from `+41.5 ms` to **`−55.3 ms` (`−2.72%`, `2,032.8 → 1,977.6 ms`)**.

---

## 3. How to Enable These Features Together

| Type | Name | Value | Purpose |
|---|---|---|---|
| **Env var (required)** | `NVTE_GROUPED_LINEAR_SINGLE_PARAM` | `1` | Allocates one contiguous grouped weight parameter in TE `GroupedLinear`. |
| **Env var (recommended, GB300)** | `NVTE_EXT_MARGIN_SM` | `24` | Caps cuBLASLt `ptrGroup` to `152 − 24 = 128` SMs (eliminates 2-wave cliff; **`+2.84%`** at 256 GPUs). |
| **CLI flags (required)** | `--moe-use-grouped-tensor --moe-single-grouped-weight --expert-gtp-storage-placement whole_matrix` | — | Enables `GroupedTensor`, single `[K, M, N]` weight, and zero-shuffle `whole_matrix` placement. |
| **CLI flags (GTP)** | `--tensor-parallel-num-weight-shards <GTP> --expert-tensor-parallel-num-weight-shards <EGTP>` | `E % EGTP == 0` | Enables GTP / EGTP sharding. |
| **CLI flags (MXFP8)** | `--fp8-recipe mxfp8 --fp8-format e4m3 --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` | — | Native MXFP8 weights, zero-quantization AG, and grad-buffer reuse. |
| **CLI flags (AdamW + RS)** | `--use-distributed-optimizer --optimizer adam` *(opt: `--gtp-remat-reduce-scatter-with-fp32-accumulation`)* | — | AdamW `DistributedOptimizer` + optional one-shot FP32-accum RS. |

```bash
export NVTE_GROUPED_LINEAR_SINGLE_PARAM=1
export NVTE_EXT_MARGIN_SM=24  # GB300: 152 - 24 = 128 SMs (1-wave ptrGroup under NCCL overlap)

# Add to Megatron-LM launch args:
  --moe-grouped-gemm --moe-use-grouped-tensor --moe-single-grouped-weight --disable-bias-linear \
  --expert-gtp-storage-placement whole_matrix \
  --tensor-parallel-num-weight-shards 64 --expert-tensor-parallel-num-weight-shards 4 \
  --gtp-remat-reduce-scatter-with-fp32-accumulation \
  --fp8-recipe mxfp8 --fp8-format e4m3 --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag \
  --use-distributed-optimizer --optimizer adam
```

---

## 4. Known Limitations / Remaining Work

1. **TE op fuser (`--use-transformer-engine-op-fuser`):** Gated off with `--moe-single-grouped-weight` (TE fused grouped MLP expects discrete weight lists).
2. **Muon (`LayerWiseDistributedOptimizer`):** Only AdamW is enabled; batched per-expert Newton-Schulz on `[K, M, N]` is follow-up work.
3. **Structural constraints:** Requires `num_local_experts % EGTP == 0`, uniform expert shapes `(M, N)`, and no expert bias (`--disable-bias-linear`).
4. **Real-data long-horizon convergence:** Verified bit-exact on deterministic `--mock-data`; multi-thousand-step real-data convergence run is pending.
5. **GPU-specific `NVTE_EXT_MARGIN_SM`:** `24` (`128` SMs) is tuned for 152-SM GB300; other GPUs should pick a margin leaving a power-of-2 2-CTA target below `sm_count − nccl_sms`. *(Upgrading to latest TE `main` also brings `#3925` host alpha/beta and `#4101` direct `grad_buffer()` grouped wgrad.)*

---

## 5. Dependencies

1. **Megatron-LM PR #9904 (`whole_matrix` base PR, `780f663d3b`):** Required base PR (`gtp_whole_matrix.py`, whole-matrix storage/transport/checkpointing).
2. **Transformer Engine `>= 2.20` (tested on `2.20.0.dev0+d73cb805`, PyTorch `2.13.0a0+9186a08b2c.nv26.7`):** Requires `NVTE_GROUPED_LINEAR_SINGLE_PARAM=1` and `GroupedTensor` MXFP8 support.
