# GTP `whole_matrix` + `moe_single_grouped_weight` (MXFP8 + AdamW)

**Branch:** `shiqingf/gtp-whole-matrix-moe-single-weight` (`my_dev`)  
**Summary:** Combines **GTP `whole_matrix` expert storage** with **packed single-parameter MoE weights** (`--moe-single-grouped-weight --moe-use-grouped-tensor`) for **BF16 and native MXFP8** training with **AdamW (`DistributedOptimizer`)**.

---

## 1. What This Branch Does

Standard GTP (`row_shard`) splits every expert along rows (`[E, M/G, N]`). With a single packed weight, NCCL All-Gather produces rank-major `[G, E, M/G, N]`, forcing expensive cross-expert transpose/copy shuffles before Grouped GEMM and again before Reduce-Scatter (and blocking clean MXFP8 scale reassembly).

This branch builds `moe_single_grouped_weight` on top of **`whole_matrix` storage**:
- **Zero-shuffle AG & RS:** Each EGTP rank `r` owns `K = E / G` **complete** experts packed into one contiguous `[K, M, N]` TE `GroupedTensor` parameter (`weight1` / `weight2`). Because `[G, K, M, N] == [E, M, N]`, NCCL All-Gather lands directly in the consumer `GroupedTensor` and contiguous `[E, M, N]` wgrad feeds directly into Reduce-Scatter (including one-shot FP32-accumulation RS) with **0 shuffles and 0 staging copies**.
- **Native MXFP8 & BF16:** Coalesced All-Gather of `rowwise_data` + `scale_inv` (forward) and `columnwise_data` + `columnwise_scale_inv` (backward).
- **AdamW + Canonical Checkpointing:** Single `[K, M, N]` parameter plugs directly into `ParamAndGradBuffer` / `DistributedOptimizer` (AdamW), while `ShardedTensorFactory` maps owned slices and optimizer states to canonical per-expert `experts.linear_fc{1,2}.weight{e}` checkpoint keys.
- **Core files changed (7 files):** `megatron/core/tensor_parallel/{gtp_whole_matrix.py,generalized_tensor_parallelism.py,layers.py}`, `megatron/core/extensions/transformer_engine.py`, `megatron/core/transformer/moe/experts.py`, `megatron/core/transformer/transformer_config.py`, and `tests/unit_tests/generalized_tensor_parallel/test_gtp_whole_matrix_single_grouped.py`.

---

## 2. Progress & Validation Results

### 2.1 Correctness Verification
- **4-GPU Unit Tests (4× GB300, 4/4 PASS):** `tests/unit_tests/generalized_tensor_parallel/test_gtp_whole_matrix_single_grouped.py` verifies config gates, ownership metadata, 3-step AdamW parity vs discrete `whole_matrix`, and `ShardedTensorFactory` checkpoint roundtrip (`rtol=0, atol=0`):
  - **BF16** (standard RS & FP32-accum RS): **bit-exact (`0.0` rel diff)** across all 3 steps.
  - **MXFP8** (standard RS & FP32-accum RS): **`0.00%` at step 0**, **`≤ 0.13%` max rel diff** across 3 steps.
- **16-GPU Deterministic-Mode LM Loss (NT4-Ultra proxy, 55L, 32E, MXFP8 + AdamW, `--deterministic-mode`):**
  - **Bit-exact (`+0.000000`)** across `row_shard`, discrete `whole_matrix`, and `whole_matrix_single` on steps 1–4 (`lm_loss`, `grad_norm`, `params_norm`, `num_zeros`), and **`≤ 0.028%`** through step 11 (prior to `--mock-data` collapse past step 17).

### 2.2 Performance & Memory on NT4-Ultra Proxy (GB300, MXFP8 + AdamW + FP32-Accum RS)

Model: 55-layer NT4-Ultra hybrid (`hidden=10240`, `moe_ffn=10240`, `latent=3072`, `seq=8192`, `MBS=1`, `HybridEP`, `moe_act` offload, 40 steps, steady-state median over steps 16–40).

| Scale | Arm | Step Time (ms) | TFLOP/s/GPU | `optimizer` (ms) | Peak Alloc (GiB) | Peak Resv (GiB) | Δ Perf vs `row_shard` |
|---|---|---:|---:|---:|---:|---:|---:|
| **16 GPUs** (EP4/EGTP4/GTP16, 32E) | `row_shard` | 1,991.6 | 1,128.7 | 118.4 | 171.40 | 177.86 | baseline |
| 16 GPUs | `whole_matrix` | 1,996.1 | 1,126.1 | 109.2 | **169.52** | 177.97 | −0.23% |
| 16 GPUs | **`whole_matrix_single`** | **1,976.9** | **1,137.1** | 117.3 | 169.57 (**−1.83**) | **176.52 (−1.34)** | **+0.74%** (+0.98% vs WM) |
| **256 GPUs** (EP64/EGTP4/GTP64, 512E) | `row_shard` | **1,997.7** | **1,125.2** | 78.0 | 144.79 | **150.24** | baseline |
| 256 GPUs | `whole_matrix` | 1,998.4 | 1,124.8 | 64.8 | **142.92** | 152.19 | −0.04% |
| 256 GPUs | **`whole_matrix_single`** | 2,075.4 | 1,083.1 | **63.8** (−18.2%) | 142.96 (**−1.83**) | 150.62 (−1.57 vs WM) | −3.74% (see below) |

**Nsight Systems Root-Cause Breakdown at 256 GPUs (Step 17, `whole_matrix_single` vs discrete `whole_matrix`):**
- **`whole_matrix + single_weight` storage/collectives save `−55.9 ms` (`−2.7%`) and `−1.57 to −1.83 GiB` memory:** exposed NCCL AG **`−14.1 ms`** (`−25.6 ms` total), packing/foreach copies **`−11.8 ms`**, elementwise/other compute **`−53.8 ms`**, GPU idle/launch gaps **`−39.2 ms`** (`−3,300` fewer kernel launches/step), AdamW **`−1.3 ms`**.
- **Sole primary regression (`+97.4 ms` / `+45%`):** With `NVTE_USE_CUTLASS_GROUPED_GEMM=0`, `--moe-use-grouped-tensor` dispatches 132 cuBLASLt `nvjet_sm103_qqtst_*_ptrGroup` persistent `grid=152` MXFP8 grouped GEMMs (`312.0 ms`) instead of 1,056 discrete per-expert `nvjet_sm103_qqtst_*_bz` kernels across 4 streams (`214.5 ms`), plus a minor `+11.0 ms` exposed EP overlap shift from stream-7 sequential execution.

---

## 3. How to Enable These Features Together

### Required Environment Variables & CLI Knobs

| Type | Name | Value | Purpose |
|---|---|---|---|
| **Env var (required)** | `NVTE_GROUPED_LINEAR_SINGLE_PARAM` | `1` | Tells TE `GroupedLinear` to allocate one contiguous grouped weight parameter. |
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

1. **SM103 MXFP8 grouped-GEMM gap (`+97.4 ms` at 256 GPUs):** cuBLASLt `ptrGroup` under `NVTE_USE_CUTLASS_GROUPED_GEMM=0` is ~1.5–1.7× slower than 8× discrete `_bz` GEMMs at `~10K tokens/expert`. Candidate fixes (all preserve the `−55.9 ms` systems wins): evaluate `NVTE_USE_CUTLASS_GROUPED_GEMM=1`, tune cuBLASLt's SM103 `ptrGroup` heuristic, or dispatch zero-copy per-expert views from the gathered `[E, M, N]` buffer when `M_per_expert` is large.
2. **TE op fuser (`--use-transformer-engine-op-fuser`):** Currently gated off with `--moe-single-grouped-weight` because TE's fused grouped MLP expects discrete weight lists.
3. **Muon (`LayerWiseDistributedOptimizer`):** Only AdamW (`DistributedOptimizer`) is enabled on this branch; batched per-expert Newton-Schulz on `[K, M, N]` for Muon is follow-up work.
4. **Structural constraints:** Requires `num_local_experts % expert_gtp_weight_remat_size == 0`, uniform expert shapes `(M, N)`, and no expert linear bias (`moe_single_grouped_bias` unsupported).
5. **Real-data long-horizon convergence:** Bit-exactness is verified on deterministic `--mock-data` (steps 1–4 exact, `≤ 0.028%` through step 11); a multi-thousand-step real-data convergence run is still pending.

---

## 5. Dependencies of This MR

1. **Megatron-LM PR #9904 (`whole_matrix` GTP storage placement — required base PR):**
   This branch sits directly on top of PR #9904 (`780f663d3b`), which introduces `gtp_whole_matrix.py`, BF16/MXFP8 whole-matrix storage, shared placement transport, upstream GTP collective dispatch cleanups (#10571, #10739), and whole-matrix distributed checkpointing. PR #9904 must land first (or this branch must remain stacked on it).
2. **Transformer Engine (`TE >= 2.20`):**
   Requires TE `GroupedLinear` with `NVTE_GROUPED_LINEAR_SINGLE_PARAM=1` and `GroupedTensor` MXFP8 (`rowwise` / `columnwise` + E8M0 `scale_inv`) support (validated with PyTorch `26.07` / TE `2.20` container).
