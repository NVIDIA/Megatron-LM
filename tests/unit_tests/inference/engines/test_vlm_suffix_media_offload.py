# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for suffix-only media offload on stitched VLM conversations."""

import io
from collections import OrderedDict
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.inference.engines.dynamic.multimodal import (
    MultimodalRequestMixin,
    _take_expanded_prefix_stitching_metadata,
)
from megatron.core.inference.inference_request import (
    OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD,
    PREFIX_EXPANDED_TOKEN_COUNT_FIELD,
    PREFIX_MEDIA_COUNT_FIELD,
    DynamicInferenceRequestRecord,
    OffloadedRequestPayload,
    packed_media_patch_counts,
    packed_media_patch_dim,
    split_packed_media_items,
)
from megatron.core.inference.sampling_params import SamplingParams


def _build_request(
    media,
    prefix_count,
    preexpanded,
    *,
    device="cpu",
    suffix_only=True,
    prefix_token_count=None,
    enable_vision_cache=False,
    embedding_counts=None,
):
    """Build a stitched VLM request on CPU or CUDA via MultimodalRequestMixin."""
    engine = MultimodalRequestMixin()
    engine.context = Mock(block_size_tokens=256, enable_prefix_caching=False, max_tokens=256)
    engine.controller = Mock(pp_group=None)
    engine.controller.tokenizer.convert_tokens_to_ids.return_value = 99
    engine.controller.tokenizer.unk_token_id = None
    engine.vision_embedding_cache_max_bytes = 1024 * 1024 if enable_vision_cache else 0
    engine._vision_embedding_cache = OrderedDict()
    engine._vision_embedding_cache_bytes = 0
    engine._weight_epoch = 0
    wrapper = engine.controller.inference_wrapped_model
    wrapper.multimodal_prompt_config.get_spec.return_value.model_token = "<image>"
    wrapper.get_embedding_tokens_per_media_item.return_value = embedding_counts or [[1], [1], [1]]
    wrapper._forward_vision_encoder.return_value = torch.ones(3, 4, device=device)

    prefix = prefix_count or 0
    params = None
    if prefix_count is not None:
        params = {
            PREFIX_MEDIA_COUNT_FIELD: prefix,
            PREFIX_EXPANDED_TOKEN_COUNT_FIELD: (
                prefix if prefix_token_count is None else prefix_token_count
            ),
        }
        if suffix_only is not None:
            params[OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD] = suffix_only
    mask = [0, 1, 2, -1] if preexpanded else list(range(prefix))
    wrapper.build_preexpanded_media_token_mask.return_value = torch.tensor(
        mask, dtype=torch.long, device=device
    )
    suffix = 3 - prefix
    wrapper.expand_image_tokens.return_value = (
        [[-1] * suffix + [42]],
        [list(range(suffix)) + [None]],
    )
    dev_obj = torch.device(device)
    with patch.object(torch.cuda, "current_device", return_value=dev_obj):
        request = engine._build_vlm_request(
            request_id=1,
            prompt_str=None,
            tokens=torch.tensor([99, 99, 99, 42], device=device),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=0),
            imgs=media["imgs"],
            imgs_sizes=media.get("imgs_sizes"),
            num_frames=media.get("num_frames"),
            num_tiles=media.get("num_tiles"),
            num_img_embeddings_per_tile=1 if "num_tiles" in media else 0,
            media_tokens_preexpanded=preexpanded,
            offload_params=params,
        )
        if request.deferred_image_embedding_count is not None:
            engine.waiting_request_ids = [request.request_id]
            engine.get_request = lambda request_id: request
            engine._encode_waiting_images()
    return request, engine, wrapper


def _make_media(layout, device, *, ndim_2d=False, strided=False):
    if layout == "tiles":
        base = torch.arange(32 * 12, device=device).view(32, 3, 2, 2)
        imgs = base[::2] if strided else base[:16].contiguous()
        return {"imgs": imgs, "num_tiles": torch.tensor([12, 3, 1], device=device)}

    if layout == "video":
        sizes = [[8, 8], [8, 8], [4, 4], [2, 2], [2, 2]]
        total_patches = 38
    else:
        sizes = [[16, 16], [4, 4], [2, 2]]
        total_patches = 69

    base = torch.arange(total_patches * 8, device=device)
    if ndim_2d:
        imgs = (
            base.view(total_patches * 2, 4)[::2]
            if strided
            else base[: total_patches * 4].view(total_patches, 4)
        )
    else:
        imgs = (
            base.view(1, total_patches * 2, 4)[:, ::2, :]
            if strided
            else base[: total_patches * 4].view(1, total_patches, 4)
        )
    media = {"imgs": imgs, "imgs_sizes": torch.tensor(sizes, device=device)}
    if layout == "video":
        media["num_frames"] = torch.tensor([2, 1, 2], device=device)
    return media


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("preexpanded", [False, True], ids=["compact", "preexpanded"])
@pytest.mark.parametrize(
    "prefix_count", [None, 0, 1, 2, 3], ids=["plain", "zero", "one", "two", "all"]
)
@pytest.mark.parametrize("layout", ["image", "video", "tiles"])
def test_offload_suffix_media(device, layout, prefix_count, preexpanded):
    prefix = prefix_count or 0
    media = _make_media(layout, device)
    request, _, wrapper = _build_request(
        media, prefix_count, preexpanded, device=device, suffix_only=True
    )
    assert wrapper._forward_vision_encoder.call_args.args[0] is media["imgs"]

    # Exercise the real request record -> merge -> payload offload lifecycle.
    record = DynamicInferenceRequestRecord.from_request(request)
    merged = record.merge()
    payload = OffloadedRequestPayload.from_request(merged)

    # Full media stays intact on the original VLM request for vision cache / refresh.
    for name, value in media.items():
        assert getattr(request, name) is value

    if prefix == 0:
        assert payload.prefix_media_geometry is None
        assert payload.media_tensors is not None
        assert payload.media_tensors.keys() == media.keys()
        for name, value in media.items():
            actual = payload.media_tensors[name]
            assert actual.device.type == "cpu"
            assert torch.equal(actual, value.cpu())
            assert actual.untyped_storage().nbytes() == value.nbytes
        return

    assert payload.prefix_media_geometry is not None

    if layout == "tiles":
        tile_offset = [0, 12, 15, 16][prefix]
        expected_prefix_geom = {"num_tiles": media["num_tiles"][:prefix]}
        expected_suffix = (
            None
            if prefix == 3
            else {"imgs": media["imgs"][tile_offset:], "num_tiles": media["num_tiles"][prefix:]}
        )
    elif layout == "video":
        row = [0, 2, 3, 5][prefix]
        offset = [0, 32, 36, 38][prefix]
        expected_prefix_geom = {
            "imgs_sizes": media["imgs_sizes"][:row],
            "num_frames": media["num_frames"][:prefix],
        }
        expected_suffix = (
            None
            if prefix == 3
            else {
                "imgs": media["imgs"][:, offset:],
                "imgs_sizes": media["imgs_sizes"][row:],
                "num_frames": media["num_frames"][prefix:],
            }
        )
    else:
        offset = [0, 64, 68, 69][prefix]
        expected_prefix_geom = {"imgs_sizes": media["imgs_sizes"][:prefix]}
        expected_suffix = (
            None
            if prefix == 3
            else {"imgs": media["imgs"][:, offset:], "imgs_sizes": media["imgs_sizes"][prefix:]}
        )

    assert payload.prefix_media_geometry.keys() == expected_prefix_geom.keys()
    for name, value in expected_prefix_geom.items():
        actual = payload.prefix_media_geometry[name]
        assert actual.device.type == "cpu"
        assert torch.equal(actual, value.cpu())
        assert actual.untyped_storage().nbytes() == value.nbytes

    if expected_suffix is None:
        assert payload.media_tensors is None
    else:
        assert payload.media_tensors is not None
        assert payload.media_tensors.keys() == expected_suffix.keys()
        for name, value in expected_suffix.items():
            actual = payload.media_tensors[name]
            assert actual.device.type == "cpu"
            assert torch.equal(actual, value.cpu())
            assert actual.untyped_storage().nbytes() == value.nbytes


def test_default_stitched_offload_preserves_full_media_for_backward_compat():
    """Consumers that do not opt into OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD still get full media."""
    media = _make_media("image", "cpu")
    request, _, _ = _build_request(
        media, prefix_count=2, preexpanded=False, device="cpu", suffix_only=None
    )
    payload = OffloadedRequestPayload.from_request(request)
    assert payload.prefix_media_geometry is None
    assert payload.media_tensors is not None
    assert payload.media_tensors.keys() == {"imgs", "imgs_sizes"}
    assert torch.equal(payload.media_tensors["imgs"], media["imgs"])
    assert torch.equal(payload.media_tensors["imgs_sizes"], media["imgs_sizes"])


@pytest.mark.parametrize("suffix_only", [None, False])
def test_legacy_preexpanded_prompt_uses_mask_without_checking_prefix_counts(suffix_only):
    # The wrapper reports a single total, while the mask spans multiple media items.
    media = _make_media("image", "cpu")
    request, _, wrapper = _build_request(
        media, 1, True, suffix_only=suffix_only, embedding_counts=[[3]]
    )
    wrapper.expand_image_tokens.assert_not_called()
    assert request.image_token_mask.tolist() == [0, 1, 2, -1]
    assert request.media_tensors["imgs"] is media["imgs"]
    assert request.prefix_media_geometry is None


@pytest.mark.parametrize("suffix_only", [False, True])
def test_preexpanded_scalar_num_frames(suffix_only):
    media = {
        "imgs": torch.ones(1, 3, 4),
        "imgs_sizes": torch.tensor([[2, 2], [2, 4]]),
        "num_frames": torch.tensor(2),
    }
    request, _, _ = _build_request(
        media,
        1,
        True,
        suffix_only=suffix_only,
        prefix_token_count=3,
        embedding_counts=[[1, 2]],
        enable_vision_cache=True,
    )
    payload = OffloadedRequestPayload.from_request(request)
    if suffix_only:
        assert payload.media_tensors is None
        assert payload.prefix_media_geometry["num_frames"].tolist() == [2]
    else:
        assert payload.media_tensors["num_frames"].ndim == 0
        assert payload.media_tensors["num_frames"].item() == 2


@pytest.mark.parametrize(
    "counts,match",
    [
        ([1.6, 1.6, 1.0], "integer num_frames"),
        ([True, True, True], "integer num_frames"),
        ([[2, 1, 2]], "1D integer num_frames"),
        ([-1, 3, 3], "positive"),
        ([0, 2, 3], "positive"),
        ([2, 1, 1], "do not partition"),
    ],
)
def test_reject_invalid_frame_counts(counts, match):
    media = _make_media("video", "cpu")
    media["num_frames"] = torch.tensor(counts)
    with pytest.raises(ValueError, match=match):
        _build_request(media, 1, True, enable_vision_cache=True)


@pytest.mark.parametrize("counts", [[True, False], [-1, 5, 12], 16])
def test_reject_invalid_tile_counts(counts):
    media = _make_media("tiles", "cpu")
    media["num_tiles"] = torch.tensor(counts)
    with pytest.raises(ValueError, match="num_tiles"):
        _build_request(media, 1, False)


def test_zero_tile_item_counts_as_media_without_advancing_offset():
    media = _make_media("tiles", "cpu")
    media["num_tiles"] = torch.tensor([0, 15, 1])
    request, _, _ = _build_request(media, 2, False)
    payload = OffloadedRequestPayload.from_request(request)
    assert payload.prefix_media_geometry["num_tiles"].tolist() == [0, 15]
    assert torch.equal(payload.media_tensors["imgs"], media["imgs"][15:])


def test_reject_ambiguous_media_layout():
    media = _make_media("image", "cpu")
    with pytest.raises(ValueError, match="imgs_sizes.*num_tiles"):
        _build_request({**media, "num_tiles": torch.tensor([1, 1, 1])}, 1, False)


def test_standalone_suffix_only_flag():
    flag = OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD
    assert _take_expanded_prefix_stitching_metadata({flag: False}) == (None, None)
    assert _take_expanded_prefix_stitching_metadata({flag: False, "other": 1}) == (
        None,
        {"other": 1},
    )
    with pytest.raises(ValueError, match="Incomplete"):
        _take_expanded_prefix_stitching_metadata({flag: True})
    with pytest.raises(ValueError, match="expected a boolean"):
        _take_expanded_prefix_stitching_metadata({flag: 0})


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("layout", ["image", "video", "tiles"])
def test_compact_host_storage_round_trip_for_strided_views(device, layout):
    """Offloaded strided views retain their values and compact storage across serialization."""
    media = _make_media(layout, device, strided=True)
    request, _, _ = _build_request(
        media, prefix_count=2, preexpanded=False, device=device, suffix_only=True
    )
    payload = OffloadedRequestPayload.from_request(request)
    for tensor_map in (payload.media_tensors, payload.prefix_media_geometry):
        assert tensor_map is not None
        buf = io.BytesIO()
        torch.save(tensor_map, buf)
        buf.seek(0)
        restored = torch.load(buf, weights_only=True)
        assert restored.keys() == tensor_map.keys()
        for name, original in tensor_map.items():
            assert torch.equal(restored[name], original)
            for tensor in (original, restored[name]):
                assert tensor.device.type == "cpu"
                assert tensor.is_contiguous()
                assert tensor.untyped_storage().nbytes() == tensor.nbytes


def test_2d_packed_imgs_suffix_and_split_consistency():
    """2D packed [total_patches, D] imgs work consistently for suffix offload and splitting."""
    media = _make_media("image", "cpu", ndim_2d=True)
    items = split_packed_media_items(media)
    assert [item["imgs"].shape for item in items] == [(64, 4), (4, 4), (1, 4)]

    request, _, _ = _build_request(
        media, prefix_count=2, preexpanded=False, device="cpu", suffix_only=True
    )
    payload = OffloadedRequestPayload.from_request(request)
    assert payload.media_tensors is not None
    assert payload.media_tensors["imgs"].shape == (1, 4)
    assert payload.media_tensors["imgs"].untyped_storage().nbytes() == 1 * 4 * 8


def test_video_prefix_geometry_preserves_frame_grouping():
    """Two retained videos with [2, 1] vs [1, 2] frames remain distinguishable in prefix geometry."""
    media_a = {
        "imgs": torch.arange(16 * 4).view(1, 16, 4),
        "imgs_sizes": torch.tensor([[4, 4], [4, 4], [4, 4], [4, 4]]),
        "num_frames": torch.tensor([2, 1, 1]),
    }
    media_b = {
        "imgs": torch.arange(16 * 4).view(1, 16, 4),
        "imgs_sizes": torch.tensor([[4, 4], [4, 4], [4, 4], [4, 4]]),
        "num_frames": torch.tensor([1, 2, 1]),
    }
    req_a, _, _ = _build_request(media_a, 2, False, device="cpu", suffix_only=True)
    req_b, _, _ = _build_request(media_b, 2, False, device="cpu", suffix_only=True)
    pay_a = OffloadedRequestPayload.from_request(req_a)
    pay_b = OffloadedRequestPayload.from_request(req_b)
    assert torch.equal(pay_a.prefix_media_geometry["num_frames"], torch.tensor([2, 1]))
    assert torch.equal(pay_b.prefix_media_geometry["num_frames"], torch.tensor([1, 2]))


def test_vision_cache_hit_with_suffix_offload():
    """Vision-cache hit with CPU-resident media still produces compact suffix host copies."""
    media = _make_media("image", "cpu")
    req1, engine, wrapper = _build_request(
        media,
        prefix_count=2,
        preexpanded=False,
        device="cpu",
        suffix_only=True,
        enable_vision_cache=True,
    )
    assert wrapper._forward_vision_encoder.call_count == 1
    assert req1.media_tensors is not None

    with patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")):
        req2 = engine._build_vlm_request(
            request_id=2,
            prompt_str=None,
            tokens=torch.tensor([99, 99, 99, 42]),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=0),
            imgs=media["imgs"],
            imgs_sizes=media["imgs_sizes"],
            num_frames=None,
            num_tiles=None,
            num_img_embeddings_per_tile=0,
            media_tokens_preexpanded=False,
            offload_params={
                PREFIX_MEDIA_COUNT_FIELD: 2,
                PREFIX_EXPANDED_TOKEN_COUNT_FIELD: 2,
                OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD: True,
            },
        )
    # Cache hit skipped the second vision encoder call and compacted host storage.
    assert wrapper._forward_vision_encoder.call_count == 1
    payload = OffloadedRequestPayload.from_request(req2)
    assert payload.media_tensors is not None
    assert payload.media_tensors["imgs"].untyped_storage().nbytes() == 1 * 4 * 8


@pytest.mark.parametrize("preexpanded", [False, True])
def test_reject_prefix_media_overcount(preexpanded):
    media = {"imgs": torch.ones(1, 3, 4), "imgs_sizes": torch.tensor([[2, 2]] * 3)}
    with pytest.raises(ValueError, match="prefix media count exceeds"):
        _build_request(media, 4, preexpanded, device="cpu", suffix_only=True)


@pytest.mark.parametrize(
    "prefix_count,prefix_token_count,match",
    [(2, 99, "exceeds the prompt length"), (2, 1, "media embedding"), (1, 0, "media embedding")],
)
def test_reject_malformed_preexpanded_prefix_boundary(prefix_count, prefix_token_count, match):
    media = {"imgs": torch.ones(1, 3, 4), "imgs_sizes": torch.tensor([[2, 2]] * 3)}
    with pytest.raises(ValueError, match=match):
        _build_request(
            media,
            prefix_count,
            preexpanded=True,
            device="cpu",
            suffix_only=True,
            prefix_token_count=prefix_token_count,
        )


def test_reject_invalid_layouts_and_patch_counts():
    # Invalid 4D imgs paired with imgs_sizes must fail even when suffix_media_count == 0.
    bad_4d = {"imgs": torch.ones(3, 3, 2, 2), "imgs_sizes": torch.tensor([[2, 2]] * 3)}
    with pytest.raises(ValueError, match="Packed dynamic-resolution media"):
        _build_request(bad_4d, prefix_count=3, preexpanded=False, device="cpu", suffix_only=True)

    with pytest.raises(ValueError, match="Packed dynamic-resolution media"):
        packed_media_patch_dim(torch.ones(2, 3, 4))

    # Inconsistent static tiling num_tiles.
    bad_tiles = {"imgs": torch.ones(5, 3, 2, 2), "num_tiles": torch.tensor([2, 2, 2])}
    with pytest.raises(ValueError, match="do not partition"):
        _build_request(bad_tiles, prefix_count=1, preexpanded=False, device="cpu", suffix_only=True)

    # packed_media_patch_counts edge cases.
    with pytest.raises(ValueError, match="Cannot split"):
        packed_media_patch_counts(torch.tensor([[4, 4]]), 0)
    with pytest.raises(ValueError, match="Cannot split"):
        packed_media_patch_counts(torch.tensor([[4, 4]]), -4)
    with pytest.raises(ValueError, match="positive image/frame dimensions"):
        packed_media_patch_counts(torch.tensor([[-4, 4], [8, 8]]), 3)
    with pytest.raises(ValueError, match="Expected imgs_sizes"):
        packed_media_patch_counts(torch.tensor([4, 4]), 1)
    with pytest.raises(ValueError, match="Cannot split"):
        packed_media_patch_counts(torch.tensor([[2, 2], [2, 2], [3, 3]]), 3)

    # Non-boolean _offload_suffix_media_only rejected.
    media = _make_media("image", "cpu")
    with pytest.raises(ValueError, match="expected a boolean"):
        _build_request(media, prefix_count=1, preexpanded=False, device="cpu", suffix_only="yes")

    # Floating-point imgs_sizes / num_tiles and multi-item 4D split rejected.
    with pytest.raises(ValueError, match="integer imgs_sizes"):
        packed_media_patch_counts(torch.tensor([[1.9, 2.0]]), 2)
    with pytest.raises(ValueError, match="1D integer num_tiles"):
        _build_request(
            {"imgs": torch.ones(4, 3, 2, 2), "num_tiles": torch.tensor([2.0, 1.0, 1.0])},
            prefix_count=1,
            preexpanded=False,
            device="cpu",
            suffix_only=True,
        )
    with pytest.raises(ValueError, match="Packed dynamic-resolution media"):
        split_packed_media_items(
            {"imgs": torch.ones(1, 3, 2, 2), "imgs_sizes": torch.tensor([[2, 2], [2, 2]])}
        )
    # Malformed imgs_sizes rejected even when suffix_media_count == 0.
    with pytest.raises(ValueError, match="Cannot split"):
        _build_request(
            {"imgs": torch.ones(1, 3, 4), "imgs_sizes": torch.tensor([[2, 2], [2, 2], [3, 3]])},
            prefix_count=3,
            preexpanded=False,
            device="cpu",
            suffix_only=True,
        )


def test_offloaded_payload_preserves_positional_constructor_abi():
    """Existing 9-argument positional OffloadedRequestPayload calls remain unchanged."""
    payload = OffloadedRequestPayload(
        torch.tensor([1, 2]), [3], [-0.1], [-0.2], None, None, [{"a": -0.1}], [{"b": -0.2}], [1]
    )
    assert payload.prompt_top_n_logprobs == [{"a": -0.1}]
    assert payload.generated_top_n_logprobs == [{"b": -0.2}]
    assert payload.acceptance_step_lengths == [1]
    assert payload.prefix_media_geometry is None
