{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Multi-Latent Attention

## Multi-Latent Attention Overview

Multi-Latent Attention (MLA) is an attention variant from the DeepSeek team. It uses multiple latent spaces to change how attention is computed. That design often lowers cost for large language models (LLMs) compared with standard attention and can shrink the KV cache. The DeepSeek-V2 technical report compares MLA to Multi-Head Attention (MHA) on quality and cache size.

## Enabling Multi-Latent Attention

To enable MLA in Megatron-LM, set the following on the command line:

- `--multi-latent-attention` to turn on MLA.
- Use `MLATransformerConfig` for MLA-specific model settings when you build the training configuration.

## Computing the sparse DSA indexer loss during backward

For DeepSeek Sparse Attention (DSA) training with absorbed MLA, set
`dsa_indexer_loss_in_backward=True` in `MLATransformerConfig` to reuse the
attention probabilities reconstructed by cuDNN during backward. This option
defaults to `False`. It requires the cuDNN backend, `dsa_indexer_use_sparse_loss=True`,
and a positive `dsa_indexer_loss_coeff`.

At `dsa_indexer_topk_freq=1`, each layer avoids a separate teacher score
computation. At higher frequencies, the layer that selects the keys also avoids
an extra attention forward to obtain the log-sum-exp. Layers that reuse the
selection do not contribute to the indexer loss.

The optimized path retains selected logits until backward, which may increase
peak memory. The loss tracker is updated during backward. This path requires
BF16 inputs on SM90 and a cuDNN Frontend that can emit the teacher target for
one padded 64-head block. Unsupported configurations use the existing loss path.
