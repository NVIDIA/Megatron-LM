# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/models/diffusion_gemma/joint_layout.py
# Source license: Apache-2.0.

"""Single-pass layout for DiffusionGemma training.

One transformer pass over ``[encoder segment ‖ noisy canvas]`` reproduces the encoder pass and the decoder pass
that reads the encoder's K/V. The encoder segment is the prompt, optionally followed by the clean canvas for the
encoder next-token loss. Everything crossing between the two roles is an ordinary attention input (mask and
positions), so activation recomputation replays the same function.
"""

import torch


def joint_attention_mask(
    encoder_blocked: torch.Tensor,
    prompt_valid: torch.Tensor,
    canvas_length: int,
    sliding_window: int,
    full_encoder_blocked: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the ``[B, 2, S, S]`` blocked mask (``True`` = masked) for ``S = E + canvas_length``.

    Channel 0 is for sliding-window layers and channel 1 for full-attention layers.

    Args:
        encoder_blocked: ``[B, 1, E, E]`` mask of the encoder segment, as the encoder builds it.
        prompt_valid: ``[B, P]`` with ``True`` for real (non-padding) prompt tokens; the prompt is the first ``P``
            positions of the encoder segment.
        canvas_length: Noisy-canvas length ``L``.
        sliding_window: Sliding-window size ``W`` of the local layers.
        full_encoder_blocked: The encoder segment's mask in full-attention layers, when it differs from
            ``encoder_blocked`` (image tokens that stay causal there); ``encoder_blocked`` otherwise.
    """
    batch, _, encoder_length, _ = encoder_blocked.shape
    prompt_length = prompt_valid.shape[1]
    size = encoder_length + canvas_length
    device = encoder_blocked.device

    def layer_mask(blocked: torch.Tensor) -> torch.Tensor:
        mask = torch.ones((batch, 1, size, size), dtype=torch.bool, device=device)
        mask[:, :, :encoder_length, :encoder_length] = blocked.bool()
        # Noisy rows: every real prompt key and every canvas key; never the clean canvas.
        mask[:, :, encoder_length:, :prompt_length] = ~prompt_valid.bool()[:, None, None, :]
        mask[:, :, encoder_length:, encoder_length:] = False
        return mask

    full = layer_mask(encoder_blocked if full_encoder_blocked is None else full_encoder_blocked)
    sliding = layer_mask(encoder_blocked)
    # Encoder rows: positions equal indices, so the causal window is q - k < W.
    rows = torch.arange(encoder_length, device=device)
    sliding[:, :, :encoder_length, :encoder_length] |= (
        rows[None, :] <= rows[:, None] - sliding_window
    )
    # Noisy rows see only the last W - 1 prompt keys, the encoder's sliding-window cache.
    if prompt_length > sliding_window - 1:
        sliding[:, :, encoder_length:, : prompt_length - (sliding_window - 1)] = True
    return torch.cat((sliding, full), dim=1)


def joint_position_index(
    encoder_length: int, prompt_length: int, canvas_length: int, device=None
) -> torch.Tensor:
    """Positions of the joint sequence: ``0 .. E-1`` for the encoder segment, ``P .. P+L-1`` for the noisy canvas."""
    return torch.cat(
        (
            torch.arange(encoder_length, device=device),
            torch.arange(prompt_length, prompt_length + canvas_length, device=device),
        )
    )
