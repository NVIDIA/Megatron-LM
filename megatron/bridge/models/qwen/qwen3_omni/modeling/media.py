# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Compose flat encoder outputs in prompt order before context partitioning."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VisualFeatures:
    """Final and intermediate rows in the encoder's media order."""

    pooled: torch.Tensor
    deepstack: tuple[torch.Tensor, ...]


def merge_media(
    input_ids, text, *, image_id, video_id, audio_id, image=None, video=None, audio=None
):
    """Return batch-major embeddings and visual features aligned to the joint mask."""
    if input_ids.ndim != 2 or text.ndim != 3 or text.shape[:2] != input_ids.shape:
        raise ValueError("Expected [batch, sequence] tokens and corresponding embeddings")
    if len({image_id, video_id, audio_id}) != 3:
        raise ValueError("Each modality requires a distinct placeholder")
    width = text.size(-1)
    ids = input_ids.flatten()
    merged = text.flatten(0, 1)
    visuals = []
    for token, features in ((image_id, image), (video_id, video), (audio_id, audio)):
        index = (ids == token).nonzero(as_tuple=True)[0]
        if features is None:
            if index.numel():
                raise ValueError(f"Missing encoder features for token {token}")
            continue
        rows = features if token == audio_id else features.pooled
        if rows.shape != (index.numel(), width):
            raise ValueError(
                f"Encoder rows disagree with placeholder count or width for token {token}"
            )
        merged = merged.index_copy(0, index, rows.to(text.dtype))
        if token != audio_id:
            if any(t.shape != rows.shape for t in features.deepstack):
                raise ValueError("DeepStack rows must have the same shape as final visual rows")
            visuals.append((index, features.deepstack))
    if not visuals:
        return merged.view_as(text), None, None
    if len(visuals) == 1:
        deepstack = visuals[0][1]
    else:
        if len(visuals[0][1]) != len(visuals[1][1]):
            raise ValueError("Image and video DeepStack depths differ")
        order = torch.cat([idx for idx, _ in visuals]).argsort()
        deepstack = tuple(
            torch.cat([a, b]).index_select(0, order)
            for a, b in zip(visuals[0][1], visuals[1][1], strict=True)
        )
    return merged.view_as(text), (input_ids == image_id) | (input_ids == video_id), deepstack
