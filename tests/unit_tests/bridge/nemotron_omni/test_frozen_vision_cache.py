# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the request/learner boundary with CPU projections and the real Omni merge."""

import copy
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    Nemotron35SuperVLModel,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.vision_cache import (
    FrozenVisionCache,
)
from megatron.core.inference.engines.dynamic.requests import RequestEntry, RequestIntakeMixin
from megatron.core.inference.inference_request import (
    DynamicInferenceRequestRecord,
    DynamicVLMInferenceRequest,
    OffloadedRequestPayload,
    Status,
)
from megatron.core.inference.sampling_params import SamplingParams


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(32, 4)

    def embedding(self, input_ids, position_ids):
        return self.tokens(input_ids).transpose(0, 1)

    def forward(self, *, decoder_input, **kwargs):
        return decoder_input


@pytest.fixture
def model():
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(mtp_num_layers=None, hidden_size=4)
    model.pg_collection = SimpleNamespace()
    model.context_parallel_lm = 1
    model.sequence_parallel_lm = False
    model.pre_process = True
    model.patch_dim = 2
    model.image_token_index = 18
    model.sound_token_index = 0
    model.language_model = _Decoder()
    model.vision_model = nn.Linear(12, 4).requires_grad_(False).eval()
    model.vision_model.temporal_patch_dim = 2
    model.vision_projection = nn.Linear(4, 4).requires_grad_(False).eval()
    model._encode_images = Mock(return_value=torch.arange(8.0).reshape(2, 4))
    return model


def _finish(model, cache, *, stale=False, streaming=False, reversed_rows=False, shared=None):
    engine = RequestIntakeMixin()
    wrapper = SimpleNamespace(_model_module=model)
    engine.controller = SimpleNamespace(inference_wrapped_model=wrapper)
    engine.finished_request_count = 0
    engine.vision_feature_sink = cache.capture
    engine.allow_stale_multimodal_embeddings = stale
    media = dict(
        imgs=torch.arange(192.0).reshape(1, 16, 12),
        imgs_sizes=torch.tensor([[4, 4]] * 4),
        num_frames=torch.tensor([4]),
    )
    # Two tubelets with a text token between them. The request can have obtained
    # these rows from the inference cache without another call to the encoder.
    request = DynamicVLMInferenceRequest(
        request_id=1,
        prompt_tokens=torch.tensor([1, 18, 9, 18]),
        sampling_params=SamplingParams(num_tokens_to_generate=1, streaming=streaming),
        status=Status.COMPLETED,
        generated_tokens=[3],
        decoder_seq_length=5,
        num_img_embeddings_per_tile=0,
        num_tiles=None,
        media_tensors=media,
        image_token_mask=torch.tensor([-1, 1, -1, 0] if reversed_rows else [-1, 0, -1, 1]),
        image_embeddings=(
            shared if shared is not None else model._encode_images.return_value.clone().unsqueeze(1)
        ),
        **media,
    )
    merged = engine._finalize_request(
        RequestEntry(record=DynamicInferenceRequestRecord.from_request(request), future=None)
    )
    if shared is None:
        request.image_embeddings.zero_()
    payload = OffloadedRequestPayload.from_request(merged)
    assert set(payload.media_tensors) == set(media)
    return dict(
        input_ids=torch.tensor([[1, 18, 9, 18, 3, 18, 0, 0]]),
        media_token_validity_mask=torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]]),
        pixel_values=payload.media_tensors["imgs"],
        imgs_sizes=payload.media_tensors["imgs_sizes"],
        num_frames=payload.media_tensors["num_frames"],
    )


def test_grouped_rollout_reuses_rows_and_preserves_text_gradients(model):
    cache = FrozenVisionCache(model, max_bytes=32)
    batch = _finish(model, cache)
    _finish(model, cache)
    assert cache._nbytes == 32
    expected = model(**batch)
    expected.sum().backward()
    gradient = model.language_model.tokens.weight.grad.clone()
    assert gradient[18].sum() > 0  # Non-media occurrence of the same token.
    model.zero_grad()
    model._encode_images.reset_mock()
    with torch.no_grad():
        torch.testing.assert_close(model(**batch, frozen_vision_cache=cache), expected)
    # Independently pad the two trajectories when accumulating the update.
    for padding in (0, 8):
        shaped = dict(batch)
        for key in ("input_ids", "media_token_validity_mask"):
            shaped[key] = torch.nn.functional.pad(batch[key], (0, padding))
        actual = model(**shaped, frozen_vision_cache=cache)[: expected.size(0)]
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
    torch.testing.assert_close(model.language_model.tokens.weight.grad, 2 * gradient)
    model._encode_images.assert_not_called()


def test_shared_projection_is_exported_once_without_retaining_device_storage(model, monkeypatch):
    cache = FrozenVisionCache(model, max_bytes=1024)
    key = Mock(wraps=cache._key)
    monkeypatch.setattr(cache, "_key", key)
    features = model._encode_images.return_value.clone().unsqueeze(1)
    ref = weakref.ref(features)
    _finish(model, cache, shared=features)
    _finish(model, cache, shared=features)
    key.assert_called_once()
    del features
    assert ref() is None
    assert cache._nbytes == 32


def test_regrouped_video_input_recomputes_as_a_unit(model):
    cache = FrozenVisionCache(model, max_bytes=1024)
    batch = _finish(model, cache)
    # The same video twice in one encoder call is not two separate calls.
    packed = {
        key: torch.cat((value, value), dim=0 if key in ("imgs_sizes", "num_frames") else 1)
        for key, value in batch.items()
    }
    model._encode_images.return_value = torch.arange(16.0).reshape(4, 4)
    expected = model(**packed)
    model._encode_images.reset_mock()
    actual = model(**packed, frozen_vision_cache=cache)
    torch.testing.assert_close(actual, expected)
    model._encode_images.assert_called_once()


@pytest.mark.parametrize("rank", [0, 1])
def test_context_parallel_selects_rows_in_shard_order(model, rank, monkeypatch):
    reduce = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    cache = FrozenVisionCache(model, max_bytes=32)
    batch = _finish(model, cache)
    model.context_parallel_lm = 2
    model.pg_collection.cp = SimpleNamespace(size=lambda: 2, rank=lambda: rank)
    for padding in (0, 8):
        shaped = dict(batch)
        for key in ("input_ids", "media_token_validity_mask"):
            shaped[key] = torch.nn.functional.pad(batch[key], (0, padding))
        expected = model(**shaped)
        model._encode_images.reset_mock()
        actual = model(**shaped, frozen_vision_cache=cache)
        torch.testing.assert_close(actual, expected)
        model._encode_images.assert_not_called()
    assert reduce.call_count == 2
    assert reduce.call_args.kwargs["group"] is model.pg_collection.cp
    assert reduce.call_args.kwargs["op"] == torch.distributed.ReduceOp.MIN


@pytest.mark.parametrize(
    "reason",
    [
        "capacity",
        "order",
        "version",
        "unfrozen",
        "training",
        "stale",
        "streaming",
        "clear",
        "source",
        "rows",
        "consumer",
        "grouping",
        "frame_view",
        "pixel_gradient",
        "sharded_vision",
        "precision",
        "fp8",
        "packed_vision",
    ],
)
def test_ineligible_rollout_recomputes(model, reason):
    cache = FrozenVisionCache(model, max_bytes=31 if reason == "capacity" else 32)
    if reason == "source":
        batch = _finish(copy.deepcopy(model), cache)
    else:
        batch = _finish(
            model,
            cache,
            stale=reason == "stale",
            streaming=reason == "streaming",
            reversed_rows=reason == "rows",
        )
    if reason == "order":
        batch["pixel_values"] = batch["pixel_values"].flip(1)
    elif reason == "version":
        model.vision_projection.weight.add_(1)
    elif reason == "unfrozen":
        model.vision_projection.requires_grad_(True)
    elif reason == "training":
        model.vision_model.train()
    elif reason == "rows":
        assert not cache._features
    elif reason == "consumer":
        model.vision_model = copy.deepcopy(model.vision_model)
    elif reason == "grouping":
        batch["num_frames"] = torch.tensor([2, 2])
    elif reason == "frame_view":
        batch["num_frames"] = torch.tensor([4, 0])[::2]
        assert batch["num_frames"].is_contiguous() and batch["num_frames"].stride(0) == 2
    elif reason == "pixel_gradient":
        batch["pixel_values"].requires_grad_(True)
    elif reason == "sharded_vision":
        model.vision_dp_over_cp = True
    elif reason == "fp8":
        model.config.fp8 = "hybrid"
    elif reason == "precision":
        batch["pixel_values"] = batch["pixel_values"].bfloat16()
    elif reason == "packed_vision":
        batch["vision_packed_seq_params"] = Mock()
    elif reason == "clear":
        cache.clear()
    model(**batch, frozen_vision_cache=cache)
    model._encode_images.assert_called_once()


def test_context_parallel_peer_miss_recomputes_the_whole_video(model, monkeypatch):
    cache = FrozenVisionCache(model, max_bytes=32)
    batch = _finish(model, cache)
    model.context_parallel_lm = 2
    model.pg_collection.cp = SimpleNamespace(size=lambda: 2, rank=lambda: 0)

    def missing_peer(hit, *, op, group):
        assert hit.item() == 1
        hit.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", missing_peer)
    model(**batch, frozen_vision_cache=cache)
    model._encode_images.assert_called_once()


def test_hit_does_not_suppress_alignment_errors(model):
    cache = FrozenVisionCache(model, max_bytes=32)
    batch = _finish(model, cache)
    batch["media_token_validity_mask"][0, 1] = 0
    with pytest.raises(ValueError, match="1 valid placeholders for 2 projected features"):
        model(**batch, frozen_vision_cache=cache)
