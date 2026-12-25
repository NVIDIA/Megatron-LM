{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Megatron RL

Reinforcement learning library for post-training large language models at scale.

## Overview

[**Megatron RL**](https://github.com/NVIDIA/Megatron-LM/tree/dev/megatron/rl) adds native reinforcement learning capabilities to Megatron-LM for large-scale RL-based post-training of foundation models.

> **Note:** Megatron RL is under active development and primarily designed for research teams exploring RL post-training on modern NVIDIA hardware. For production deployments, use [**NeMo RL**](https://github.com/NVIDIA-NeMo/RL).

## Key Features

- **Decoupled Design** - Separates agent and environment logic from the core RL implementation
- **Inference Backends** - Megatron, OpenAI, and Hugging Face inference stacks
- **Trainer or Evaluator** - Manages rollout generation and coordinates with inference systems
- **Megatron Integration** - Native integration with Megatron Core inference system

## Architecture

### Components

**Agents and Environments**
- Accept inference handles
- Return experience rollouts with rewards
- Implement custom RL logic

**Trainer or Evaluator**
- Controls rollout generation
- Coordinates with inference systems
- Manages training loops

**Inference Interface**
- Exposes a `.generate(prompt, **generation_args)` endpoint
- Supports multiple backends (Megatron, OpenAI, Hugging Face)

## Use Cases

- RLHF (Reinforcement Learning from Human Feedback)
- Custom reward-based fine-tuning
- Policy optimization for specific tasks
- Research on RL post-training techniques

## Sharing prompts during Qwen3-4B policy updates

For dense Qwen3 text rollouts from an external sampler, keep the usual packed
bins and enable sharing during old-policy scoring, reference scoring and GRPO
updates. This is useful when several completions of a long prompt land in one
bin. It does not change sampling or move trajectories between bins.

For eight replies of 31 tokens to a 1025-token prompt, use these Bash
arguments for the policy model and packer in a four-rank RL run. The bin
still needs space for all 8448 logical tokens.

```bash
--hybrid-layer-pattern "$(printf '*-%.0s' {1..36})" \
--spec megatron.core.models.hybrid.local_qwen3_spec local_qwen3_stack_spec \
--transformer-impl local --attention-backend unfused --no-rope-fusion \
--no-gradient-accumulation-fusion --no-masked-softmax-fusion --attention-softmax-in-fp32 \
--normalization RMSNorm --norm-epsilon 1e-6 --qk-layernorm --swiglu \
--hidden-size 2560 --ffn-hidden-size 9728 --kv-channels 128 \
--num-attention-heads 32 --group-query-attention --num-query-groups 8 \
--position-embedding-type rope --rotary-base 1000000 --disable-bias-linear \
--hidden-dropout 0 --attention-dropout 0 --micro-batch-size 1 \
--context-parallel-size 4 --seq-length 8448 --max-position-embeddings 40960 \
--grpo-group-size 8 --rl-sequence-packing-max-sequences-per-bin 8 \
--rl-use-sequence-packing --rl-qwen3-prefix-mode shared
```

Use `--rl-qwen3-prefix-mode expanded` to keep the same attention backend and
logical bins while computing each prompt separately. The default `off` leaves
the existing packed policy path unchanged.

Each of the 36 `*-` pairs contains one attention layer and one feed-forward
layer. Use compatible HybridModel weights, TP and PP of one, eager training,
a vocabulary of 151936 tokens, tied embeddings, and no MTP, FP8 or FP4.
For context parallelism, set
`CUDA_DEVICE_MAX_CONNECTIONS=1` before launch.
The local spec uses PyTorch scaled dot product attention. This setup covers
policy scoring and optimization with supplied rollouts. It does not provide
a checkpoint converter or an online generation backend.

The planner shares the prefix common to every trajectory in a bin. It also
reuses identical complete prompts within that bin. Both token IDs and RoPE
positions must agree at every step before generation. Replies have separate
causal histories, including independent first-token labels on the last
prompt row. Backward sums their contributions.
With context parallelism, each rank receives a remote key/value row once per
layer even when several replies read it. Short sequences can
be slower because of the additional communication. Measure a full update on
your workload before enabling this option.

## Resources

- **[Megatron RL GitHub](https://github.com/NVIDIA/Megatron-LM/tree/dev/megatron/rl)**: Source code and documentation
- **[Megatron Core Inference](../../api-guide/core/transformer.md)**: Native inference integration
