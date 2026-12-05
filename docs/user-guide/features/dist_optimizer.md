{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Distributed Optimizer

The distributed optimizer saves memory by sharding optimizer state across data parallel ranks instead of replicating it on every rank, as described in the [ZeRO paper](https://arxiv.org/abs/1910.02054).

Theoretical memory savings depend on the data types of the model parameters (`param_dtype`) and of the main gradients accumulated across data-parallel replicas (`grad_dtype`). Optimizer steps always use `fp32` main parameters. In the current implementation, the theoretical number of bytes per parameter is as follows (where *d* is the data parallel size):

|        | Non-distributed optim | Distributed optim |
| ------ | ------ | ------ |
| `fp16` parameters, `fp16` gradients | 20 | 4 + 16/d |
| `bf16` parameters, `fp32` gradients    | 18 | 6 + 12/d |
| `fp32` parameters, `fp32` gradients       | 16 | 8 + 8/d  |

This distributed optimizer uses contiguous buffers for parameters and main gradients. Model gradients copy into the main gradients as soon as they finish computing.

Models may retain selected parameters in `fp32` alongside `fp16` or `bf16` weights,
as mHC does. Optimizer checkpoint lookups follow the main-parameter group order
(native `fp32` shards, then low-precision master shards), independently of the
order of the parameter and gradient buffers.
DP-reshardable checkpoints include padding inside the unpadded bucket extent;
padding added only to divide the buffer across DP ranks is excluded.

Checkpoints written before the mixed-dtype index fix in PR #7336 may already
associate optimizer state with the wrong parameter in a mixed-dtype group.
The corrected mapping does not repair affected checkpoint contents; such
checkpoints need independent validation before resuming training.

The following figures show the sharding scheme and the main steps of the parameter update.

## Data Flow

![Diagram of gradient and parameter data flow through reduce-scatter, optimizer step, and all-gather across data parallel ranks](../../images/distrib_optimizer/data_flow.png)

## Sharding Scheme

![Diagram of how optimizer state shards across data parallel ranks](../../images/distrib_optimizer/sharding_scheme.png)

## Key Steps

**Note:** The following steps match the illustrations above. They assume `bf16` model weights, `bf16` model gradients from the backward pass, and `fp32` main gradients for optimizer steps. Optimizer steps use `fp32` main weights.

- Backward pass finishes (gradient buffer holds 16 `fp32` gradient elements).
- Call reduce-scatter on each DP rank.
- Each DP rank now has four elements within the gradient buffer that are fully reduced (remaining 12 elements are garbage).
  - DP rank 0 has gradient values for elements [0:4].
  - DP rank 1 has gradient values for elements [4:8].
  - DP rank 2 has gradient values for elements [8:12].
  - DP rank 3 has gradient values for elements [12:16].
- Optimizer.step().
- Each DP rank copies its four `fp32` main parameter elements into the corresponding `bf16` parameter buffer (each element is cast from `fp32` to `bf16`).
- Call all-gather on each DP rank.
- The parameter buffer now contains all 16 updated `bf16` model parameter elements. Parameters in PyTorch modules already point to the correct views in this buffer, so forward passes can start after the all-gather completes.
- At this point, you can zero the gradient buffer for the next iteration.

## Layer-Wise Distributed Optimizer

Muon updates each weight matrix as a whole. With `--optimizer muon --use-distributed-optimizer`, one data-parallel rank updates each Muon-managed matrix and the layer-wise distributed optimizer gathers it to the other ranks. A sibling distributed optimizer shards the remaining parameters (embeddings, output layer, biases, norms) as described above.

`--layer-wise-param-layout` selects the memory layout of the Muon-managed matrices.

| Layout | Buffers | Gradient communication | Parameter gather |
| --- | --- | --- | --- |
| `padded` (default) | Equal-size shards with padding so each matrix fits in one shard | Reduce-scatter | Fixed-size all-gather |
| `compact` | Whole matrices assigned to owners without shard padding | All-reduce (twice the gradient traffic) | Variable-size all-gather of the owners' matrices |

With single grouped expert weights, the model keeps one parameter `[E, N, K]`, while Muon ownership can split its expert dimension into contiguous ranges. Each `[N, K]` expert matrix remains whole and receives an independent Newton–Schulz update. Local FP32 masters and momentum contain only the owned range. Parameter gathering assembles all owner ranges into the complete parent before one in-place grouped MXFP8 quantization; persistent scales remain unswizzled. This support uses traditional MCore DDP, without GTP or FSDP single weights.

Both layouts store the same optimizer state, so a `torch_dist` checkpoint saved with one layout loads with the other. Parameters managed by the sibling distributed optimizer use reduce-scatter in both cases. The layer-wise optimizer supports `--ckpt-format torch_dist` only.

For Muon-managed matrices, both layouts support plain MXFP8 parameter gather. The padded layout stages BF16 values from the FP32 masters for its fixed-size all-gather. The compact layout also supports blockwise FP8. Every rank requantizes the gathered BF16 values. Both layouts reject per-tensor FP8 and NVFP4 parameter gather because the scaling metadata would otherwise be stale on non-owner ranks.

Receive storage is selected automatically at initialization: compatible model parameter storage first, otherwise a safe gradient-buffer view, otherwise a persistent workspace. This policy applies only to supported optimizer, precision and offload combinations; allocating a workspace does not bypass their validation. The deprecated `--reuse-grad-buf-for-mxfp8-param-ag` flag and `reuse_grad_buf_for_mxfp8_param_ag` config field are accepted for compatibility but no longer control storage selection. Remove them from new launch commands and configs.

DDP bucket groups dispatch parameter gathers for both layouts. `--overlap-param-gather` controls scheduling, independently of receive storage: compact gathers may borrow gradient storage with overlap disabled as well as enabled. After publication, only the actual borrowed byte range is cleared. Initialization DEBUG logs from `megatron.core.distributed.param_and_grad_buffer` report each bucket's parameter-storage dtype, communication dtype and selected storage source (`model`, `grad` or `workspace`).

### Checkpoints of the removed legacy layout

The legacy layout, selected with `--no-use-layer-wise-param-layout`, was removed together with the boolean `--use-layer-wise-param-layout` / `--no-use-layer-wise-param-layout` flags. It was also the only layout before the layer-wise optimizer gained its sibling distributed optimizer in May 2026. It kept the Adam-managed parameters inside the layer-wise optimizer, so its checkpoints store their optimizer state in a format that the current layouts do not read. Loading the optimizer state of such a checkpoint fails with a `KeyError` naming a `chained_*.optimizer.distributed.*` key.

- To start a new run from such a checkpoint, such as fine-tuning, load only the model weights with `--no-load-optim`. The optimizer state starts fresh.
- To resume an interrupted run, keep using the Megatron-LM version that wrote the checkpoint.
- To carry the optimizer state over, convert the checkpoint yourself: the Muon state uses the same keys in every layout, and only the state of the Adam-managed parameters differs. Otherwise, open an issue describing the use case.
