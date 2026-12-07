# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Single-stream DiT model FLOPs estimates; excludes recomputation and elementwise operations.

Counts standard forward+backward GEMM and attention FLOPs per packed document.
These are model FLOPs, not a measurement of executed CUDA instructions.
"""

import math


def dit_sample_flops(transformer, dit, text_tokens, video_tokens, audio_tokens):
    """Estimate forward+backward GEMM/attention FLOPs for one packed document."""
    h = transformer.hidden_size
    a = transformer.num_attention_heads * transformer.kv_channels
    f = transformer.ffn_hidden_size
    n = text_tokens + video_tokens + audio_tokens

    def block(tokens):
        # Four attention projections, SwiGLU's three matrices, full QK/AV.
        return 2 * tokens * (4 * h * a + 3 * h * f) + 4 * tokens * tokens * a

    patch_dim = dit.in_channels * math.prod(dit.patch_size)
    input_flops = (
        2
        * h
        * (
            video_tokens * patch_dim
            + audio_tokens * dit.audio_in_channels
            + text_tokens * dit.text_dim
        )
    )
    # The reference evaluates both output heads on all rows before modality selection.
    output_flops = 2 * h * n * (patch_dim + dit.audio_in_channels)
    return (
        3
        * (
            dit.num_refiner_layers * block(text_tokens)
            + transformer.num_layers * block(n)
            + output_flops
        )
        + 2 * input_flops
    )
