# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the request/learner boundary with CPU projections and the real Omni merge."""

import copy
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


def _finish(model, cache, *, stale=False, streaming=False, rows=(0, 1), features=None):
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
    projected = model._encode_images.return_value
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
        image_token_mask=torch.tensor([-1, rows[0], -1, rows[1]]),
        image_embeddings=features if features is not None else projected.unsqueeze(1),
        **media,
    )
    merged = engine._finalize_request(
        RequestEntry(record=DynamicInferenceRequestRecord.from_request(request), future=None)
    )
    payload = OffloadedRequestPayload.from_request(merged).media_tensors
    assert payload is not None and payload.keys() == media.keys()
    # Only the first two occurrences of 18 are visual placeholders.
    return dict(
        input_ids=torch.tensor([[1, 18, 9, 18, 3, 18, 0, 0]]),
        media_token_validity_mask=torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]]),
        pixel_values=payload["imgs"],
        imgs_sizes=payload["imgs_sizes"],
        num_frames=payload["num_frames"],
    )


@pytest.fixture
def cache(model):
    return FrozenVisionCache(model, max_bytes=32)  # One 2 x 4 float32 projection.


@pytest.fixture
def batch(model, cache):
    return _finish(model, cache)


def _padded(batch):
    padded = batch.copy()
    for key in ("input_ids", "media_token_validity_mask"):
        padded[key] = torch.nn.functional.pad(batch[key], (0, 8))
    return padded


def test_grouped_rollout_reuses_rows_and_preserves_text_gradients(model, cache, batch):
    expected = model(**batch)
    expected.sum().backward()
    gradient = model.language_model.tokens.weight.grad.clone()
    assert gradient[18].sum() > 0  # Non-media occurrence of the same token.
    model.zero_grad()
    with torch.no_grad():
        torch.testing.assert_close(model(**batch, frozen_vision_cache=cache), expected)
    for inputs in (batch, _padded(batch)):
        actual = model(**inputs, frozen_vision_cache=cache)[: len(expected)]
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
    torch.testing.assert_close(model.language_model.tokens.weight.grad, 2 * gradient)
    model._encode_images.assert_called_once()  # Only the uncached reference.


def test_shared_projection_is_copied_once_without_retaining_storage(model):
    cache = FrozenVisionCache(model, max_bytes=1024)
    features = model._encode_images.return_value.clone().unsqueeze(1)
    ref = weakref.ref(features)
    with patch.object(cache, "_key", wraps=cache._key) as key:
        batch = _finish(model, cache, features=features)
        _finish(model, cache, features=features)
        key.assert_called_once()
    features.zero_()
    del features
    assert ref() is None
    assert cache._nbytes == 32
    torch.testing.assert_close(model(**batch, frozen_vision_cache=cache), model(**batch))
    model._encode_images.assert_called_once()


@pytest.mark.parametrize("rank, peer_hit", [(0, True), (1, True), (0, False)])
def test_context_parallel_reuse(model, cache, batch, rank, peer_hit):
    model.context_parallel_lm = 2
    model.pg_collection.cp = SimpleNamespace(size=lambda: 2, rank=lambda: rank)

    def vote(hit, *, op, group):
        assert group is model.pg_collection.cp and op == torch.distributed.ReduceOp.MIN
        assert hit.item() == 1
        hit.fill_(peer_hit)

    for inputs in (batch, _padded(batch)):
        expected = model(**inputs)
        model._encode_images.reset_mock()
        with patch.object(torch.distributed, "all_reduce", side_effect=vote) as reduce:
            torch.testing.assert_close(model(**inputs, frozen_vision_cache=cache), expected)
            reduce.assert_called_once()
        assert model._encode_images.call_count == (0 if peer_hit else 1)


def _assert_recomputed(model, cache, batch):
    actual = model(**batch, frozen_vision_cache=cache)
    model._encode_images.assert_called_once()
    torch.testing.assert_close(actual, model(**batch))


def test_regrouped_video_input_recomputes_as_a_unit(model, cache, batch):
    packed = {
        key: torch.cat((value, value), dim=0 if key in ("imgs_sizes", "num_frames") else 1)
        for key, value in batch.items()
    }
    model._encode_images.return_value = torch.arange(16.0).reshape(4, 4)
    _assert_recomputed(model, cache, packed)


@pytest.mark.parametrize(
    "capacity, options",
    [(31, {}), (32, {"stale": True}), (32, {"streaming": True}), (32, {"rows": (1, 0)})],
    ids=["capacity", "stale", "streaming", "reversed-rows"],
)
def test_ineligible_request_is_not_cached(model, capacity, options):
    cache = FrozenVisionCache(model, max_bytes=capacity)
    batch = _finish(model, cache, **options)
    assert not cache._features
    _assert_recomputed(model, cache, batch)


@pytest.mark.parametrize(
    "field, change",
    [
        ("pixel_values", lambda x: x.flip(1)),
        ("pixel_values", torch.Tensor.bfloat16),
        ("pixel_values", torch.Tensor.requires_grad_),
        ("num_frames", lambda _: torch.tensor([2, 2])),
        ("num_frames", lambda _: torch.tensor([4, 0])[::2]),
        ("vision_packed_seq_params", lambda _: Mock()),
    ],
    ids=["order", "precision", "pixel-grad", "grouping", "frame-stride", "packed-vision"],
)
def test_changed_input_recomputes(model, cache, batch, field, change):
    batch[field] = change(batch.get(field))
    _assert_recomputed(model, cache, batch)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.vision_projection.weight.add_(1),
        lambda m: m.vision_projection.requires_grad_(True),
        lambda m: m.vision_model.train(),
        lambda m: setattr(m, "vision_dp_over_cp", True),
        lambda m: setattr(m.config, "fp8", "hybrid"),
        lambda m: setattr(m, "vision_model", copy.deepcopy(m.vision_model)),
    ],
    ids=["weights", "unfrozen", "training", "sharded", "fp8", "replaced"],
)
def test_changed_model_recomputes(model, cache, batch, change):
    change(model)
    _assert_recomputed(model, cache, batch)


def test_foreign_producer_is_not_cached(model, cache):
    batch = _finish(copy.deepcopy(model), cache)
    _assert_recomputed(model, cache, batch)


def test_cleared_cache_recomputes(model, cache, batch):
    cache.clear()
    _assert_recomputed(model, cache, batch)


def test_hit_does_not_suppress_alignment_errors(model, cache, batch):
    batch["media_token_validity_mask"][0, 1] = 0
    with pytest.raises(ValueError, match="1 valid placeholders for 2 projected features"):
        model(**batch, frozen_vision_cache=cache)
