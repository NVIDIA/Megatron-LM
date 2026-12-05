# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import hashlib
import warnings
from unittest import mock

import msgpack
import numpy as np
import pytest
import torch

from megatron.core.inference.inference_request import (
    DynamicInferenceEventType,
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    DynamicVLMInferenceRequest,
    FinishedRequestRecord,
    InferenceRequest,
    LiveRequestSnapshot,
    OffloadedRequestPayload,
    ResumedGeneration,
    Status,
    compute_block_hashes_batched,
    compute_media_cache_key,
    compute_routing_block_hashes,
    deserialize_ndarray,
    deserialize_tensor,
    normalize_media_cache_keychain,
    prepare_multimodal_data,
    resolve_multimodal_data_for_engine,
    salt_media_keychain_with_properties,
    serialize_multimodal_data,
    serialize_ndarray,
    serialize_tensor,
    split_packed_media_items,
    unwrap_serialized_tensors,
)
from megatron.core.inference.sampling_params import SamplingParams


def _make_dynamic_request(**kwargs):
    defaults = dict(
        request_id=1,
        prompt_tokens=torch.tensor([1, 2, 3, 4]),
        sampling_params=SamplingParams(num_tokens_to_generate=5, termination_id=0),
    )
    defaults.update(kwargs)
    return DynamicInferenceRequest(**defaults)


@pytest.mark.parametrize(
    "tensor",
    [
        pytest.param(torch.tensor(3.25, dtype=torch.float32), id="scalar-fp32"),
        pytest.param(torch.arange(6, dtype=torch.float16).reshape(2, 3), id="fp16"),
        pytest.param(torch.arange(6, dtype=torch.bfloat16).reshape(2, 3), id="bf16"),
        pytest.param(torch.arange(6, dtype=torch.int64).reshape(2, 3), id="int64"),
        pytest.param(torch.tensor([[True, False], [False, True]]), id="bool"),
        pytest.param(torch.empty((0, 3), dtype=torch.float32), id="empty"),
        pytest.param(torch.arange(12, dtype=torch.float32).reshape(3, 4).T, id="noncontiguous"),
    ],
)
def test_tensor_binary_serialization_round_trip(tensor):
    serialized = serialize_tensor(tensor)
    restored = deserialize_tensor(msgpack.unpackb(msgpack.packb(serialized), raw=False))

    assert set(serialized) == {"dtype", "shape", "data"}
    assert isinstance(serialized["data"], bytes)
    assert restored.device.type == "cpu"
    assert restored.dtype == tensor.dtype
    assert restored.shape == tensor.shape
    assert torch.equal(restored, tensor.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tensor_binary_serialization_round_trip_from_cuda():
    tensor = torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4).T

    restored = deserialize_tensor(serialize_tensor(tensor))

    assert restored.device.type == "cpu"
    assert restored.dtype == tensor.dtype
    assert restored.shape == tensor.shape
    assert torch.equal(restored, tensor.cpu())


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"dtype": "torch.not_a_dtype", "shape": [1], "data": b"\0"}, "Unsupported"),
        ({"dtype": "torch.float32", "shape": [-1], "data": b""}, "non-negative"),
        ({"dtype": "torch.float32", "shape": [2], "data": b"\0" * 4}, "expected 8"),
        ({"dtype": "torch.float32", "shape": [1], "data": "not-bytes"}, "must be bytes"),
        ({"dtype": "torch.float32", "shape": [1]}, "exactly dtype, shape, and data"),
        ({"dtype": "torch.float32", "shape": "1", "data": b"\0" * 4}, "list or tuple"),
        ({"dtype": "torch.float32", "shape": [True], "data": b"\0" * 4}, "only integers"),
        ({"dtype": "torch.float32", "shape": [1.0], "data": b"\0" * 4}, "only integers"),
        ({"dtype": "torch.float32", "shape": ["1"], "data": b"\0" * 4}, "only integers"),
    ],
)
def test_tensor_binary_deserialization_rejects_malformed_payload(payload, error):
    with pytest.raises((TypeError, ValueError), match=error):
        deserialize_tensor(payload)


def test_serialization_helpers_round_trip():
    """serialize_tensor / serialize_ndarray pair with their deserialize inverses;
    unwrap_serialized_tensors replaces ('tensor', payload) sentinels in place and
    leaves other wrappers untouched. The wrapper protocol is the contract every
    higher-level serialize() call depends on."""
    # Requests serialized by older clients remain readable.
    assert deserialize_tensor([4, 5, 6, 7]).tolist() == [4, 5, 6, 7]

    arr = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float64)
    arr_out = deserialize_ndarray(serialize_ndarray(arr))
    assert arr_out.dtype == np.float64
    assert np.array_equal(arr_out, arr)

    obj = {
        "a": ("tensor", [1, 2, 3]),
        "b": "plain",
        "c": ("ndarray", {"data": [], "dtype": "int32"}),
    }
    out = unwrap_serialized_tensors(obj)
    assert out["a"] == [1, 2, 3]
    assert out["b"] == "plain"
    assert out["c"] == ("ndarray", {"data": [], "dtype": "int32"})

    binary_tensor = torch.tensor([4, 5, 6], dtype=torch.int64)
    out = unwrap_serialized_tensors({"tokens": ("tensor", serialize_tensor(binary_tensor))})
    assert out["tokens"] == [4, 5, 6]


def test_prepared_multimodal_data_protects_computed_identity():
    prepared = prepare_multimodal_data({"image": [b"image"]})
    wire = serialize_multimodal_data(prepared)
    expected_key = wire["media_hash_keychain"]
    wire["media_hash_keychain"] = "forged"
    wire["image"].append(b"different-image")

    fresh_wire = serialize_multimodal_data(prepared)
    assert fresh_wire["media_hash_keychain"] == expected_key
    assert fresh_wire["image"] == [b"image"]


def test_preexpanded_multimodal_request_round_trip():
    media = {
        "image": {"imgs": torch.ones(1, 2, 4), "imgs_sizes": torch.tensor([[2, 2]])},
        "media_tokens_preexpanded": True,
    }

    wire = serialize_multimodal_data(media)
    assert wire["media_tokens_preexpanded"] is True

    resolved = resolve_multimodal_data_for_engine(wire)
    assert resolved["media_tokens_preexpanded"] is True
    assert resolved["media_hash_keychain"] == wire["media_hash_keychain"]
    assert torch.equal(resolved["imgs"], media["image"]["imgs"])
    assert torch.equal(resolved["imgs_sizes"], media["image"]["imgs_sizes"])


def test_preprocessed_video_timing_metadata_round_trip():
    media = {
        "video": {
            "imgs": torch.ones(1, 2, 4),
            "imgs_sizes": torch.tensor([[2, 2], [2, 2]]),
            "num_frames": torch.tensor([2]),
            "video_frame_indices": [[3, 7]],
            "video_fps": [29.97],
        }
    }

    wire = serialize_multimodal_data(media)
    resolved = resolve_multimodal_data_for_engine(wire)

    assert resolved["video_frame_indices"] == [[3, 7]]
    assert resolved["video_fps"] == [29.97]


def test_nested_multimodal_values_round_trip_through_msgpack():
    media = {
        "image": {
            "imgs": torch.ones(1, 2, 4),
            "imgs_sizes": torch.tensor([[2, 2]]),
            "metadata": {
                "array": np.array([1, 2], dtype=np.int32),
                "parts": (torch.tensor([3]), bytearray(b"raw"), None),
            },
        }
    }

    wire = serialize_multimodal_data(media)
    unpacked = msgpack.unpackb(msgpack.packb(wire, use_bin_type=True), raw=False)
    resolved = resolve_multimodal_data_for_engine(unpacked)

    assert np.array_equal(resolved["metadata"]["array"], np.array([1, 2], dtype=np.int32))
    assert isinstance(resolved["metadata"]["parts"], tuple)
    assert torch.equal(resolved["metadata"]["parts"][0], torch.tensor([3]))
    assert resolved["metadata"]["parts"][1:] == (b"raw", None)


def test_tag_shaped_lists_round_trip_as_lists():
    media = {
        "image": {
            "imgs": torch.ones(1, 2, 4),
            "imgs_sizes": torch.tensor([[2, 2]]),
            "metadata": [["tuple", [1, 2]], ["tensor", {"user": "data"}]],
        }
    }

    wire = serialize_multimodal_data(media)
    unpacked = msgpack.unpackb(msgpack.packb(wire, use_bin_type=True), raw=False)
    resolved = resolve_multimodal_data_for_engine(unpacked)

    assert resolved["metadata"] == [["tuple", [1, 2]], ["tensor", {"user": "data"}]]


def test_normalize_media_cache_keychain_rejects_nested_values():
    assert normalize_media_cache_keychain(["image", "video"]) == ("image", "video")
    with pytest.raises(ValueError, match="list or tuple of strings"):
        normalize_media_cache_keychain([["image"]])


def test_multimodal_serialization_rejects_unsupported_nested_values():
    with pytest.raises(TypeError, match=r"Cannot hash inference value: <object object at"):
        serialize_multimodal_data(
            {
                "image": {
                    "imgs": torch.ones(1, 2, 4),
                    "imgs_sizes": torch.tensor([[2, 2]]),
                    "metadata": [object()],
                }
            }
        )


def test_multimodal_serialization_rejects_non_string_nested_keys():
    with pytest.raises(TypeError, match="non-string keys"):
        serialize_multimodal_data(
            {
                "image": {
                    "imgs": torch.ones(1, 2, 4),
                    "imgs_sizes": torch.tensor([[2, 2]]),
                    "metadata": {1: "unsupported"},
                }
            }
        )


def test_gym_style_compact_multimodal_request_omits_preexpanded_flag():
    wire = serialize_multimodal_data(
        {"image": {"imgs": torch.ones(1, 2, 4), "imgs_sizes": torch.tensor([[2, 2]])}}
    )
    assert "media_tokens_preexpanded" not in wire
    assert "media_tokens_preexpanded" not in resolve_multimodal_data_for_engine(wire)


def test_multimodal_serialization_generates_stable_content_keys():
    raw_a = serialize_multimodal_data({"image": [b"same-image"]})
    raw_b = serialize_multimodal_data({"image": [b"same-image"]})
    raw_c = serialize_multimodal_data({"image": [b"different-image"]})
    assert raw_a["media_hash_keychain"] == raw_b["media_hash_keychain"]
    assert raw_a["media_hash_keychain"] != raw_c["media_hash_keychain"]

    tensor_a = serialize_multimodal_data(
        {
            "image": {
                "imgs": torch.arange(8, dtype=torch.float32).reshape(1, 2, 4),
                "imgs_sizes": torch.tensor([[2, 2]]),
            }
        }
    )
    tensor_b = serialize_multimodal_data(
        {
            "image": {
                "imgs": torch.arange(8, dtype=torch.float32).reshape(1, 2, 4),
                "imgs_sizes": torch.tensor([[2, 2]]),
            }
        }
    )
    tensor_c = serialize_multimodal_data(
        {
            "image": {
                "imgs": torch.arange(8, dtype=torch.float32).reshape(2, 1, 4),
                "imgs_sizes": torch.tensor([[2, 2]]),
            }
        }
    )
    assert tensor_a["media_hash_keychain"] == tensor_b["media_hash_keychain"]
    # Shape participates in identity even when the flattened bytes are equal.
    assert tensor_a["media_hash_keychain"] != tensor_c["media_hash_keychain"]


def test_two_raw_images_get_one_ordered_key_each():
    keychain = serialize_multimodal_data({"image": [b"first", b"second"]})["media_hash_keychain"]
    reordered = serialize_multimodal_data({"image": [b"second", b"first"]})["media_hash_keychain"]

    assert keychain == (
        compute_media_cache_key("image", b"first"),
        compute_media_cache_key("image", b"second"),
    )
    assert reordered == keychain[::-1]


def _packed_media(modality):
    """Two packed images or videos; with patch_dim 2 a 4x4 frame is 4 patches, a 2x4 frame is 2."""
    if modality == "static":
        return {"imgs": torch.arange(24.0).reshape(3, 1, 2, 4), "num_tiles": torch.tensor([2, 1])}
    imgs = torch.arange(30.0).reshape(1, 10, 3)
    if modality == "image":
        return {"imgs": imgs[:, :6], "imgs_sizes": torch.tensor([[4, 4], [2, 4]])}
    return {
        "imgs": imgs,
        "imgs_sizes": torch.tensor([[4, 4], [4, 4], [2, 4]]),
        "num_frames": torch.tensor([2, 1]),
        "video_frame_indices": [[0, 1], [0]],
        "video_fps": [30.0, 24.0],
    }


def _packed_media_items(modality):
    packed = _packed_media(modality)
    if modality == "static":
        imgs, num_tiles = packed["imgs"], packed["num_tiles"]
        return [
            {"imgs": imgs[:2], "num_tiles": num_tiles[:1]},
            {"imgs": imgs[2:], "num_tiles": num_tiles[1:]},
        ]
    imgs, sizes = packed["imgs"], packed["imgs_sizes"]
    if modality == "image":
        return [
            {"imgs": imgs[:, :4], "imgs_sizes": sizes[:1]},
            {"imgs": imgs[:, 4:], "imgs_sizes": sizes[1:]},
        ]
    return [
        {
            "imgs": imgs[:, :8],
            "imgs_sizes": sizes[:2],
            "num_frames": packed["num_frames"][:1],
            "video_frame_indices": [[0, 1]],
            "video_fps": [30.0],
        },
        {
            "imgs": imgs[:, 8:],
            "imgs_sizes": sizes[2:],
            "num_frames": packed["num_frames"][1:],
            "video_frame_indices": [[0]],
            "video_fps": [24.0],
        },
    ]


@pytest.mark.parametrize("modality", ["static", "image", "video"])
def test_packed_media_gets_one_key_per_image_or_video(modality):
    wire_modality = "video" if modality == "video" else "image"
    keychain = serialize_multimodal_data({wire_modality: _packed_media(modality)})[
        "media_hash_keychain"
    ]
    items = _packed_media_items(modality)

    assert keychain == tuple(compute_media_cache_key(wire_modality, item) for item in items)
    # Each key equals the key of that item sent on its own.
    for key, item in zip(keychain, items):
        assert serialize_multimodal_data({wire_modality: item})["media_hash_keychain"] == (key,)


def test_media_salt_covers_only_its_own_items_preprocessed_properties():
    packed = _packed_media("image")
    keychain = ("first", "second")
    base = salt_media_keychain_with_properties(keychain, packed)
    resized = salt_media_keychain_with_properties(
        keychain, {**packed, "imgs_sizes": torch.tensor([[4, 4], [4, 2]])}
    )

    assert len(set(base)) == 2 and set(base).isdisjoint(keychain)
    assert resized[0] == base[0]
    assert resized[1] != base[1]
    assert salt_media_keychain_with_properties(keychain[:1], packed) == keychain[:1]


def test_changing_one_packed_image_changes_only_its_key():
    packed = _packed_media("image")
    changed = {**packed, "imgs": packed["imgs"].clone()}
    changed["imgs"][:, 4:] += 1

    keychain = serialize_multimodal_data({"image": packed})["media_hash_keychain"]
    changed_keychain = serialize_multimodal_data({"image": changed})["media_hash_keychain"]

    assert changed_keychain[0] == keychain[0]
    assert changed_keychain[1] != keychain[1]


def test_split_packed_media_items_keeps_single_items_and_unpacked_input_whole():
    single = {"imgs": torch.ones(1, 4, 3), "imgs_sizes": torch.tensor([[4, 4]])}
    no_sizes = {"imgs": torch.ones(1, 4, 3)}

    assert split_packed_media_items(single) == [single]
    assert split_packed_media_items(no_sizes) == [no_sizes]


@pytest.mark.parametrize(
    "overrides",
    [{"num_frames": torch.tensor([2, 2])}, {"imgs": torch.ones(1, 7, 3)}],
    ids=["frames-do-not-partition-rows", "patches-do-not-split-by-area"],
)
def test_split_packed_media_items_rejects_inconsistent_packing(overrides):
    packed = {**_packed_media("video"), **overrides}

    with pytest.raises(ValueError):
        split_packed_media_items(packed)


def test_prepared_multimodal_data_reuses_computed_content_key():
    with mock.patch(
        "megatron.core.inference.inference_request.compute_media_cache_key",
        wraps=compute_media_cache_key,
    ) as compute_key:
        prepared = prepare_multimodal_data({"image": [b"same-image"]})
        first = serialize_multimodal_data(prepared)
        second = serialize_multimodal_data(prepared)

    assert first == second
    assert first is not second
    assert compute_key.call_count == 1


def test_multimodal_serialization_rejects_user_media_cache_key():
    with pytest.raises(ValueError, match="computed automatically"):
        serialize_multimodal_data({"image": [b"image"], "media_hash_keychain": ["user-provided"]})


def test_compute_block_hashes_batched():
    """compute_block_hashes_batched produces one hash per *complete* block and
    chains: the hash of block i depends on block i-1. Single combined test
    because the contract is one function with one shape of behavior."""
    # Sub-block prompt → no hashes.
    assert compute_block_hashes_batched(torch.arange(3, dtype=torch.int64), block_size=4) == []
    # Two complete blocks + 2 leftover tokens → 2 distinct hashes; same input is deterministic.
    h = compute_block_hashes_batched(torch.arange(10, dtype=torch.int64), block_size=4)
    assert len(h) == 2 and h[0] != h[1]
    assert compute_block_hashes_batched(torch.arange(10, dtype=torch.int64), block_size=4) == h
    # Chained: mutating block 0 changes the hash of block 1 (load-bearing for prefix caching).
    prompt_b = torch.arange(8, dtype=torch.int64)
    prompt_b[0] = 99
    h_b = compute_block_hashes_batched(prompt_b, block_size=4)
    assert (
        compute_block_hashes_batched(torch.arange(8, dtype=torch.int64), block_size=4)[1] != h_b[1]
    )
    tokens = torch.arange(8, dtype=torch.int64)
    media_a = compute_block_hashes_batched(tokens, block_size=4, cache_salt={0: "media-a"})
    media_b = compute_block_hashes_batched(tokens, block_size=4, cache_salt={0: "media-b"})
    assert media_a != media_b
    assert media_a == compute_block_hashes_batched(tokens, block_size=4, cache_salt={0: "media-a"})

    # Salt payloads are length-framed, so embedded position bytes cannot make
    # one salt entry encode identically to two entries in the same block.
    combined_salt = "a" + (1).to_bytes(8, "big").decode() + "b"
    assert compute_block_hashes_batched(
        tokens, block_size=4, cache_salt={0: "a", 1: "b"}
    ) != compute_block_hashes_batched(tokens, block_size=4, cache_salt={0: combined_salt})


def test_serialize_multimodal_data_keeps_valid_expandable_token_ids_sorted():
    serialized = serialize_multimodal_data({"image": b"jpeg", "expandable_token_ids": {9, 8}})
    assert serialized["expandable_token_ids"] == [8, 9]


@pytest.mark.parametrize("bad", [9, "ab", [1.5], [True]])
def test_serialize_multimodal_data_rejects_malformed_expandable_token_ids(bad):
    with pytest.raises(TypeError, match="expandable_token_ids"):
        serialize_multimodal_data({"image": b"jpeg", "expandable_token_ids": bad})


def test_routing_hashes_without_expandable_tokens_are_the_plain_block_hashes():
    tokens = [7, 7, 7, 7, 1, 2, 3, 4, 5]
    plain = compute_block_hashes_batched(torch.tensor(tokens, dtype=torch.int64), block_size=4)
    assert compute_routing_block_hashes(tokens, 4) == plain
    assert compute_routing_block_hashes(tokens, 4, set()) == plain
    assert compute_routing_block_hashes(torch.tensor(tokens), 4, {99}) == plain


def test_routing_hashes_collapse_runs_of_expandable_tokens_only():
    compact = [1, 9, 2, 3, 4, 5, 6, 7]
    expanded = [1, 9, 9, 9, 9, 2, 3, 4, 5, 6, 7]
    assert compute_routing_block_hashes(expanded, 4, {9}) == compute_routing_block_hashes(
        compact, 4, {9}
    )
    assert compute_routing_block_hashes(expanded, 4) != compute_routing_block_hashes(compact, 4)

    repeated = [5, 5, 5, 5, 1, 2, 3, 4]
    assert compute_routing_block_hashes(repeated, 4, {9}) == compute_block_hashes_batched(
        torch.tensor(repeated, dtype=torch.int64), block_size=4
    )


def test_routing_hashes_keep_separate_media_items_distinct():
    one_image = [1, 9, 2, 3, 4, 5, 6, 7]
    two_images = [1, 9, 2, 9, 4, 5, 6, 7]
    assert compute_routing_block_hashes(one_image, 4, {9}) != compute_routing_block_hashes(
        two_images, 4, {9}
    )


def _salted_hashes(salt, num_tokens=16, block_size=4):
    tokens = torch.arange(num_tokens, dtype=torch.int64)
    return compute_block_hashes_batched(tokens, block_size=block_size, cache_salt=salt)


@pytest.mark.parametrize("salt", [None, {}])
def test_block_hash_without_salt_is_the_plain_token_chain(salt):
    """Text-only prompts (no media salt) hash exactly as before positional salting."""
    tokens = torch.arange(16, dtype=torch.int64)
    parent, expected = b"", []
    for i in range(4):
        parent = hashlib.sha256(parent + tokens[i * 4 : (i + 1) * 4].numpy().tobytes()).digest()
        expected.append((int.from_bytes(parent[:8], "little") % (2**63 - 1)) + 1)

    assert _salted_hashes(salt) == expected


@pytest.mark.parametrize("salt_position", [0, 3, 4, 7, 8, 12])
def test_block_hash_salt_changes_only_its_block_and_later_blocks(salt_position):
    """A salt at token position p leaves every block before p // block_size untouched."""
    plain = _salted_hashes(None)
    salted = _salted_hashes({salt_position: "media"})
    salt_block = salt_position // 4

    assert salted[:salt_block] == plain[:salt_block]
    assert all(a != b for a, b in zip(salted[salt_block:], plain[salt_block:]))


def test_block_hash_salt_changes_with_the_media_and_its_position():
    base = _salted_hashes({4: "media-a"})

    assert _salted_hashes({4: "media-b"}) != base
    # The same media starting in another block is a different prefix.
    assert _salted_hashes({8: "media-a"}) != base
    # The offset inside the block matters: the media starts at a different token.
    assert _salted_hashes({5: "media-a"}) != base


def test_block_hash_salt_changes_after_the_media_block_do_not_touch_earlier_media():
    """Two media items: changing the later one keeps the earlier media's blocks."""
    base = _salted_hashes({4: "media-a", 12: "media-b"})
    changed_second = _salted_hashes({4: "media-a", 12: "media-c"})
    changed_first = _salted_hashes({4: "media-x", 12: "media-b"})

    assert changed_second[:3] == base[:3]
    assert changed_second[3] != base[3]
    assert changed_first[:1] == base[:1]
    assert all(a != b for a, b in zip(changed_first[1:], base[1:]))


def test_block_hash_salt_is_independent_of_dict_insertion_order():
    assert _salted_hashes({4: "a", 12: "b"}) == _salted_hashes({12: "b", 4: "a"})
    # Two media in one block are merged in position order.
    assert _salted_hashes({5: "a", 6: "b"}) == _salted_hashes({6: "b", 5: "a"})
    assert _salted_hashes({5: "a", 6: "b"}) != _salted_hashes({5: "b", 6: "a"})


def test_block_hash_salt_in_the_incomplete_trailing_block_is_ignored():
    """Position 16 is outside the four complete blocks of a 17-token prompt."""
    assert _salted_hashes({16: "media"}, num_tokens=17) == _salted_hashes(None, num_tokens=17)


def test_inference_parameters_alias_warns_and_copies():
    """The legacy `inference_parameters` kwarg emits a deprecation warning and
    is copied into sampling_params. This is real backward-compat behavior."""
    sp = SamplingParams(temperature=0.5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        req = InferenceRequest(request_id=1, prompt="hi", inference_parameters=sp)
        assert any("renamed" in str(item.message) for item in w)
    assert req.sampling_params is sp


def test_inference_request_serialize_round_trip_through_msgpack():
    """The full serialize → msgpack → deserialize cycle: tensor fields are
    wrapped as ('tensor', payload), msgpack converts the tuple to a list, and
    _post_deserialize reconstructs the tensor. Same for ndarray fields on
    DynamicInferenceRequest. status=None must pass through. This is the only
    serialization contract callers actually depend on; the wrapper details
    (tuple shape, key presence) are implementation."""
    sp = SamplingParams(temperature=0.7, top_k=3, num_tokens_to_generate=1, termination_id=0)
    req = InferenceRequest(
        request_id=10,
        prompt="hello",
        sampling_params=sp,
        status=None,
        arrival_time=1.5,
        generated_tokens=torch.tensor([7, 8, 9]),
    )
    data = msgpack.unpackb(msgpack.packb(req.serialize()), raw=False)
    out = InferenceRequest.deserialize(data)
    assert out.request_id == 10 and out.prompt == "hello" and out.status is None
    assert out.arrival_time == 1.5
    assert out.sampling_params.temperature == 0.7 and out.sampling_params.top_k == 3
    assert out.generated_tokens.tolist() == [7, 8, 9]

    # ndarray wrappers handled via routing_indices on the DynamicInferenceRequest.
    # DynamicInferenceRequest.serialize asserts routing_indices.shape[0] == len(prompt) + len(generated) - 1,
    # so size the inputs to match: prompt=[1,2] + generated=[10] → 3 tokens → 2 rows.
    dyn = _make_dynamic_request(
        request_id=22,
        prompt_tokens=torch.tensor([1, 2]),
        generated_tokens=[10],
        routing_indices=np.array([[1, 2], [3, 4]], dtype=np.int32),
    )
    dyn_data = msgpack.unpackb(msgpack.packb(dyn.serialize()), raw=False)
    dyn_out = DynamicInferenceRequest.deserialize(dyn_data)
    assert isinstance(dyn_out.routing_indices, np.ndarray)
    assert dyn_out.routing_indices.tolist() == [[1, 2], [3, 4]]
    # The engine-minted uid (the OpenAI response id / ledger key) survives the wire.
    assert dyn_out.uid == dyn.uid


def test_dynamic_inference_request_post_init_prefix_caching():
    """DynamicInferenceRequest.__post_init__ computes block hashes if and only
    if (a) prefix caching is enabled, (b) block_size_tokens is set, and (c) the
    caller hasn't already supplied them. remaining_prompt_tokens is initialized
    to a copy of prompt_tokens. Both are non-trivial: they gate prefix-cache
    routing on every request submitted."""
    # Without block_size_tokens, no hashes are computed.
    req = _make_dynamic_request(enable_prefix_caching=True, block_size_tokens=None)
    assert req.precomputed_block_hashes == []
    assert torch.equal(req.remaining_prompt_tokens, req.prompt_tokens)
    assert req.remaining_prompt_length == 4

    # With block_size_tokens and no override, hashes are computed.
    req = _make_dynamic_request(
        prompt_tokens=torch.arange(8, dtype=torch.int64),
        block_size_tokens=4,
        enable_prefix_caching=True,
    )
    assert len(req.precomputed_block_hashes) == 2

    # With explicit precomputed_block_hashes, the supplied value wins.
    req = _make_dynamic_request(
        prompt_tokens=torch.arange(8, dtype=torch.int64),
        block_size_tokens=4,
        enable_prefix_caching=True,
        precomputed_block_hashes=[42],
    )
    assert req.precomputed_block_hashes == [42]


def test_dynamic_inference_request_tracked_metadata_defaults_termination_id():
    """Accessing `tracked_metadata` mutates a `termination_id=None` sampling
    param to -1 in-place (the runtime needs an integer sentinel)."""
    sp = SamplingParams(termination_id=None)
    req = _make_dynamic_request(sampling_params=sp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = req.tracked_metadata
    assert req.sampling_params.termination_id == -1


def test_dynamic_inference_request_record_checkpoint_and_merge():
    """RequestRecord.checkpoint() rolls the current request forward — prompt
    becomes prompt+generated, num_tokens_to_generate is debited, and the
    prefix-cache configuration is inherited while hashes are recomputed for the
    expanded prompt. The add_engine event is inherited (or created) so
    downstream tooling can find it. RequestRecord.merge() collapses the chain
    back into a single request with concatenated tokens, the routing rows
    beyond what earlier segments recorded, and
    the record's latency while leaving text finalization to the caller. Both
    are non-trivial state machines."""
    sp = SamplingParams(num_tokens_to_generate=8, termination_id=0)

    # checkpoint() inherits prefix-cache configuration and event_add_engine.
    req = DynamicInferenceRequest(
        request_id=1,
        prompt_tokens=torch.tensor([1, 2, 3, 4, 5, 6]),
        sampling_params=sp,
        generated_tokens=[7, 8],
        block_size_tokens=4,
        enable_prefix_caching=True,
    )
    original_hashes = req.precomputed_block_hashes
    original_event = req.add_event_add_engine()
    record = DynamicInferenceRequestRecord.from_request(req)
    record.checkpoint()
    assert len(record.requests) == 2
    new_req = record.requests[-1]
    assert new_req.prompt_tokens.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert new_req.sampling_params.num_tokens_to_generate == 6
    assert new_req.block_size_tokens == 4
    assert new_req.enable_prefix_caching
    assert new_req.precomputed_block_hashes == compute_block_hashes_batched(
        new_req.prompt_tokens, new_req.block_size_tokens
    )
    assert new_req.precomputed_block_hashes is not original_hashes
    assert len(new_req.precomputed_block_hashes) == 2
    assert new_req.event_add_engine is original_event

    # A second checkpoint must keep the sticky configuration and extend the hash chain again.
    new_req.generated_tokens = [9, 10, 11, 12]
    previous_hashes = new_req.precomputed_block_hashes
    record.checkpoint()
    assert len(record.requests) == 3
    second_new_req = record.requests[-1]
    assert second_new_req.prompt_tokens.tolist() == list(range(1, 13))
    assert second_new_req.sampling_params.num_tokens_to_generate == 2
    assert second_new_req.block_size_tokens == 4
    assert second_new_req.enable_prefix_caching
    assert second_new_req.precomputed_block_hashes == compute_block_hashes_batched(
        second_new_req.prompt_tokens, second_new_req.block_size_tokens
    )
    assert second_new_req.precomputed_block_hashes is not previous_hashes
    assert len(second_new_req.precomputed_block_hashes) == 3
    assert second_new_req.event_add_engine is original_event

    # checkpoint() creates a new event_add_engine when the previous request had none.
    req2 = DynamicInferenceRequest(
        request_id=2,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=sp,
        generated_tokens=[10],
    )
    record2 = DynamicInferenceRequestRecord.from_request(req2)
    record2.checkpoint()
    assert record2.requests[-1].event_add_engine is not None

    # merge() concatenates tokens and combines per-segment routing, but never segment text.
    a = DynamicInferenceRequest(
        request_id=3,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=sp,
        generated_tokens=[10, 11],
    )
    b = DynamicInferenceRequest(
        request_id=3,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=sp,
        generated_tokens=[12],
    )
    a.generated_text = "foo"
    b.generated_text = "bar"
    a.generated_log_probs = None
    a.prompt_log_probs = [-1.0, -1.1]
    b.generated_log_probs = [-0.5]
    # Each segment's routing starts at the sequence's first row: b ran the whole sequence
    # again, so a's rows win for the prefix and b supplies the one row beyond it.
    a.routing_indices = np.full((4, 1, 2), 1)
    b.routing_indices = np.array([[[9, 9]]] * 4 + [[[2, 2]]])
    b.policy_epoch = [(0, 3)]
    b.finish_reason = "length"
    a.add_event_evict()
    rec = DynamicInferenceRequestRecord(requests=[a, b])
    rec.latency = 4.2
    merged = rec.merge()
    assert merged.generated_tokens == [10, 11, 12]
    assert (merged.prompt, merged.generated_text) == (None, None)
    assert merged.generated_log_probs == [-0.5]
    assert merged.generated_length == 3 and merged.latency == 4.2
    assert merged.routing_indices.tolist() == [[[1, 1]]] * 4 + [[[2, 2]]]
    # Every request mints a distinct chatcmpl- uid; merge() keeps the FIRST
    # segment's — the id the response and the finished-request ledger key on.
    assert a.uid.startswith("chatcmpl-") and a.uid != b.uid
    assert merged.uid == a.uid
    # FinishedRequestRecord mirrors the merged stamps and counts EVICT events.
    finished = FinishedRequestRecord.from_request(merged)
    assert finished.policy_epoch == [(0, 3)] and finished.kv_cache_epoch is None
    assert (finished.num_evictions, finished.num_tokens_to_generate) == (1, 8)
    assert finished.finish_reason == "length"
    # A live snapshot is the merged payload and record, keyed like a completion.
    snapshot = LiveRequestSnapshot.from_record(rec)
    assert (snapshot.uid, snapshot.request_id, snapshot.record) == (a.uid, 3, finished)
    payload = snapshot.payload
    assert payload.prompt_tokens.tolist() == [1, 2, 3]
    assert payload.generated_token_ids == [10, 11, 12]
    assert (payload.generated_log_probs, payload.prompt_log_probs) == ([-0.5], [-1.0, -1.1])
    assert payload.routing_indices.tolist() == [[[1, 1]]] * 4 + [[[2, 2]]]

    class NonComposableTokenizer:
        eod = 0

        def __init__(self):
            self.calls = []

        def detokenize(self, tokens):
            self.calls.append(list(tokens))
            return f"<{','.join(str(token) for token in tokens)}>"

    tokenizer = NonComposableTokenizer()
    with pytest.raises(ValueError, match="tokenizer"):
        merged.finalize_text(None)
    assert merged.finalize_text(tokenizer) is merged
    assert merged.generated_text == "<10,11,12>"
    assert tokenizer.calls == [[10, 11, 12]]
    assert merged.finalize_text(tokenizer) is merged
    assert tokenizer.calls == [[10, 11, 12]]

    for keep_eod, tokens, expected in (
        (0, [], ""),
        (0, [0, 0], ""),
        (0, [1, 0], "<1>"),
        (1, [1, 0], "<1,0>"),
    ):
        request = _make_dynamic_request(
            generated_tokens=tokens,
            sampling_params=SamplingParams(detokenize_stop_sequence=keep_eod),
        )
        assert request.finalize_text(tokenizer).generated_text == expected

    # merge() with both generated_text=None propagates None (rather than "None"+"None").
    c = DynamicInferenceRequest(
        request_id=4,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=sp,
        generated_tokens=[10],
    )
    d = DynamicInferenceRequest(
        request_id=4,
        prompt_tokens=torch.tensor([1, 2, 3]),
        sampling_params=sp,
        generated_tokens=[12],
    )
    merged_cd = DynamicInferenceRequestRecord(requests=[c, d]).merge()
    assert merged_cd.generated_text is None
    # Never-stamped requests record None epochs (non-RL serving).
    finished_cd = FinishedRequestRecord.from_request(merged_cd)
    assert finished_cd.policy_epoch is None and finished_cd.num_evictions == 0


def test_vlm_checkpoint_preserves_video_timing_metadata_and_mask():
    image_token_mask = torch.tensor([0, 1, -1])
    request = DynamicVLMInferenceRequest(
        request_id=5,
        prompt_tokens=torch.tensor([99, 99, 5]),
        sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=0),
        generated_tokens=[7, 8],
        num_img_embeddings_per_tile=0,
        imgs=torch.ones(2, 3, 4, 4),
        num_tiles=None,
        imgs_sizes=torch.tensor([[1, 1], [1, 1]]),
        num_frames=torch.tensor([2]),
        video_frame_indices=[[3, 7]],
        video_fps=[29.97],
        media_tokens_preexpanded=True,
        decoder_seq_length=0,
        image_embeddings=torch.ones(2, 1, 4),
        image_token_mask=image_token_mask,
    )
    record = DynamicInferenceRequestRecord.from_request(request)

    record.checkpoint()

    checkpoint = record[-1]
    assert isinstance(checkpoint, DynamicVLMInferenceRequest)
    assert checkpoint.prompt_tokens.tolist() == [99, 99, 5, 7, 8]
    assert checkpoint.video_frame_indices == [[3, 7]]
    assert checkpoint.video_fps == [29.97]
    assert checkpoint.image_token_mask is image_token_mask
    assert checkpoint.media_tokens_preexpanded is True


def test_checkpoint_preserves_runtime_state_without_aliasing():
    """Checkpointing preserves state that controls re-admission and generation."""
    sampling_params = SamplingParams(num_tokens_to_generate=5, termination_id=0)
    sampling_params.add_attributes({"min_length": 3, "custom_sampler_state": {"seed": 17}})
    request = _make_dynamic_request(
        sampling_params=sampling_params,
        generated_tokens=[8, 9],
        status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
        policy_epoch=[(0, 4)],
        kv_cache_epoch=[(0, 4)],
        ttft=None,
    )
    record = DynamicInferenceRequestRecord.from_request(request)

    record.checkpoint()
    checkpoint = record[-1]
    checkpoint.ttft = 0.25

    assert checkpoint.sampling_params.num_tokens_to_generate == 3
    assert checkpoint.sampling_params.num_tokens_total is None
    assert checkpoint.sampling_params.min_length == 3
    assert checkpoint.sampling_params.custom_sampler_state == {"seed": 17}
    assert checkpoint.sampling_params is not request.sampling_params
    assert checkpoint.status == Status.ACTIVE_BUT_NOT_GENERATING_TOKENS
    assert request.ttft is None
    assert checkpoint.policy_epoch == [(0, 4)]
    assert checkpoint.policy_epoch is not request.policy_epoch
    # KV state is recomputed, so unlike policy history it deliberately starts unstamped.
    assert checkpoint.kv_cache_epoch is None

    request.policy_epoch.append((1, 5))
    request.sampling_params.custom_sampler_state["seed"] = 99
    assert checkpoint.policy_epoch == [(0, 4)]
    assert checkpoint.sampling_params.custom_sampler_state == {"seed": 17}

    checkpoint.kv_cache_epoch = [(1, 7)]
    merged = record.merge()
    assert merged.policy_epoch == [(0, 4)]
    assert merged.policy_epoch is not checkpoint.policy_epoch
    assert merged.kv_cache_epoch == [(1, 7)]
    assert merged.kv_cache_epoch is not checkpoint.kv_cache_epoch
    assert merged.ttft == 0.25


def test_dynamic_inference_request_serialize_strips_event_add_engine():
    """DynamicInferenceRequest.serialize() omits `event_add_engine` (it's a
    pointer into `events`, not independent state); on deserialize we get the
    request back with its events list intact."""
    req = _make_dynamic_request()
    req.add_event_finish()
    data = req.serialize()
    assert "event_add_engine" not in data
    out = DynamicInferenceRequest.deserialize(unwrap_serialized_tensors(data))
    assert out.request_id == req.request_id
    assert len(out.events) == 1
    assert out.events[0].type == DynamicInferenceEventType.FINISH


def test_dynamic_vlm_request_serialize_omits_integer_keyed_engine_salts():
    request = DynamicVLMInferenceRequest(
        request_id=1,
        prompt_tokens=torch.tensor([1, 2, 3, 4]),
        sampling_params=SamplingParams(),
        block_hash_salt={1: "media"},
        media_block_hash_index={1: "media"},
        num_img_embeddings_per_tile=0,
        imgs=None,
        num_tiles=None,
        decoder_seq_length=0,
    )

    serialized = request.serialize()

    assert "block_hash_salt" not in serialized
    assert "media_block_hash_index" not in serialized
    msgpack.unpackb(msgpack.packb(serialized, use_bin_type=True), raw=False)


@pytest.mark.parametrize(
    (
        "return_prompt_tokens",
        "payload_offloaded",
        "expected_prompt_field",
        "expected_remaining_prompt_field",
    ),
    [
        (False, False, None, None),  # default: prompt state dropped from payload
        (True, False, [1, 2, 3, 4], [1, 2, 3, 4]),  # opt-in: prompt state preserved
        (True, True, None, None),  # offload drops the prompt even when opted in
    ],
)
def test_dynamic_inference_request_serialize_return_prompt_tokens(
    return_prompt_tokens, payload_offloaded, expected_prompt_field, expected_remaining_prompt_field
):
    """DynamicInferenceRequest.serialize() reports prompt_length unconditionally
    (the API uses it for `usage.prompt_tokens` on the response) and drops the
    prompt_tokens tensor from the wire payload unless
    SamplingParams.return_prompt_tokens is True. Payload offload always drops
    them: the stager already holds the prompt ids. This is the load-bearing
    wire-cost optimization for long agentic-RL prompts. The same call must
    (a) leave self.prompt_tokens intact on the local instance — the drop is
    wire-only — and (b) keep the routing_indices shape check honest, which
    now relies on the saved prompt_len rather than self.prompt_tokens (which
    is temporarily None during the drop)."""
    sp = SamplingParams(
        num_tokens_to_generate=5, termination_id=0, return_prompt_tokens=return_prompt_tokens
    )
    prompt = torch.tensor([1, 2, 3, 4])
    # prompt_len=4 + generated=[10] → total_tokens=5 → routing_indices.shape[0] must be 4.
    routing = np.zeros((4, 2, 1), dtype=np.int32)
    req = _make_dynamic_request(
        prompt_tokens=prompt, sampling_params=sp, generated_tokens=[10], routing_indices=routing
    )

    obj = req.serialize(payload_offloaded=payload_offloaded)
    unwrapped_obj = unwrap_serialized_tensors(obj)

    # prompt_length is always populated (independent of the drop).
    assert obj["prompt_length"] == 4
    # Payload either preserves the serialized tensor values or drops them (present but None).
    assert unwrapped_obj["prompt_tokens"] == expected_prompt_field
    assert unwrapped_obj["remaining_prompt_tokens"] == expected_remaining_prompt_field
    assert obj["payload_offloaded"] is payload_offloaded
    # Local instance is unaffected — the drop is wire-only.
    assert req.prompt_tokens is prompt
    # routing_indices survives the prompt-only drop path, but payload offload strips it.
    # The former's shape check would crash if it used temporarily-None self.prompt_tokens.
    if payload_offloaded:
        assert obj["routing_indices"] is None
    else:
        assert isinstance(obj["routing_indices"], tuple)
        assert obj["routing_indices"][0] == "ndarray"


def test_dynamic_inference_request_serialize_without_sampling_params_drops_prompt():
    """With sampling_params=None nothing can opt in to return_prompt_tokens, so the
    prompt tensors stay off the wire (prompt_length is still reported)."""
    prompt = torch.tensor([1, 2, 3, 4])
    req = _make_dynamic_request(prompt_tokens=prompt, sampling_params=None)

    obj = req.serialize()

    assert obj["prompt_length"] == 4
    assert obj["prompt_tokens"] is None
    assert obj["remaining_prompt_tokens"] is None
    assert obj["payload_offloaded"] is False
    assert req.prompt_tokens is prompt


def test_dynamic_inference_request_serialize_restores_prompt_state_after_error(monkeypatch):
    """A serialization failure must not clear prompt state on the live request."""
    request = _make_dynamic_request()
    prompt_tokens = request.prompt_tokens
    request.remaining_prompt_tokens = request.prompt_tokens[2:]
    remaining_prompt_tokens = request.remaining_prompt_tokens

    def raise_serialization_error(_request):
        raise RuntimeError("injected serialization failure")

    monkeypatch.setattr(InferenceRequest, "serialize", raise_serialization_error)

    with pytest.raises(RuntimeError, match="injected serialization failure"):
        request.serialize()

    assert request.prompt_tokens is prompt_tokens
    assert request.remaining_prompt_tokens is remaining_prompt_tokens


def test_dynamic_inference_request_serialize_prompt_length_absent():
    """When prompt_tokens is None on the request, serialize() must not crash
    (the drop path is guarded on `prompt_tokens is not None`) and prompt_length
    must be reported as None. The DP coordinator can dispatch error/finish
    records without prompt_tokens, so this path is real."""
    sp = SamplingParams(num_tokens_to_generate=1, termination_id=0)
    req = DynamicInferenceRequest(request_id=99, prompt_tokens=None, sampling_params=sp)

    obj = req.serialize()

    assert obj["prompt_length"] is None
    assert obj["prompt_tokens"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA prompt storage")
def test_repeated_checkpoints_bound_reachable_cuda_prompt_storage():
    """Only the original and active cumulative prompts remain reachable on CUDA."""
    request = _make_dynamic_request(
        prompt_tokens=torch.tensor([1, 2, 3, 4], device=torch.cuda.current_device()),
        sampling_params=SamplingParams(
            num_tokens_to_generate=8, termination_id=0, return_prompt_tokens=True
        ),
        generated_tokens=[5],
    )
    record = DynamicInferenceRequestRecord.from_request(request)

    record.checkpoint()
    record[-1].generated_tokens = [6]
    chunked_prefill_segment = record[-1]
    chunked_prefill_segment.remaining_prompt_tokens = chunked_prefill_segment.prompt_tokens[-2:]
    expected_prompt_tokens = chunked_prefill_segment.prompt_tokens.tolist()
    expected_remaining_tokens = chunked_prefill_segment.remaining_prompt_tokens.tolist()

    for next_token in (7, 8):
        record.checkpoint()
        record[-1].generated_tokens = [next_token]

    assert record[0].prompt_tokens.is_cuda
    assert record[-1].prompt_tokens.is_cuda
    assert all(segment.prompt_tokens.device.type == "cpu" for segment in record.requests[1:-1])
    assert all(
        segment.remaining_prompt_tokens.device.type == "cpu" for segment in record.requests[1:-1]
    )
    assert chunked_prefill_segment.prompt_tokens.device.type == "cpu"
    assert chunked_prefill_segment.remaining_prompt_tokens.device.type == "cpu"
    assert chunked_prefill_segment.prompt_tokens.tolist() == expected_prompt_tokens
    assert (
        chunked_prefill_segment.remaining_prompt_tokens is not chunked_prefill_segment.prompt_tokens
    )
    assert chunked_prefill_segment.remaining_prompt_tokens.tolist() == expected_remaining_tokens

    cuda_prompt_storages = {
        tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
        for segment in record.requests
        for tensor in (segment.prompt_tokens, segment.remaining_prompt_tokens)
        if tensor is not None and tensor.is_cuda
    }
    assert len(cuda_prompt_storages) == 2
    assert sum(cuda_prompt_storages.values()) == (
        record[0].prompt_tokens.untyped_storage().nbytes()
        + record[-1].prompt_tokens.untyped_storage().nbytes()
    )
    serialized = msgpack.unpackb(msgpack.packb(record.merge().serialize()), raw=False)
    round_trip = DynamicInferenceRequest.deserialize(serialized)
    assert round_trip.prompt_tokens.tolist() == [1, 2, 3, 4]
    assert round_trip.generated_tokens == [5, 6, 7, 8]


def test_weight_scoped_salt_partitions_the_hash_space():
    """Block hashes from different weight generations must never match.

    Under PERSIST the prefix cache survives a refit, so without this a request
    admitted after new weights land can match KV the old weights computed.
    """
    from megatron.core.inference.engines.dynamic.requests import _weight_scoped_salt

    tokens = torch.arange(8, dtype=torch.int64)
    gen1 = compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(1, None)
    )
    gen2 = compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(2, None)
    )
    assert gen1 and gen2
    assert set(gen1).isdisjoint(gen2), "same tokens under different weights must not match"
    # Deterministic within a generation, or a request could not match itself.
    assert gen1 == compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(1, None)
    )


def test_weight_scoped_salt_is_inert_before_the_first_resume():
    """Epoch 0 hashes exactly as an unsalted engine did, media key and all."""
    from megatron.core.inference.engines.dynamic.requests import _weight_scoped_salt

    assert _weight_scoped_salt(0, None) is None
    assert _weight_scoped_salt(0, {0: "img-1"}) == {0: "img-1"}

    tokens = torch.arange(8, dtype=torch.int64)
    assert compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(0, None)
    ) == compute_block_hashes_batched(tokens, block_size=4)


def test_weight_scoped_salt_keeps_media_identity_distinct():
    """Within one generation, different media must still not share KV."""
    from megatron.core.inference.engines.dynamic.requests import _weight_scoped_salt

    tokens = torch.arange(8, dtype=torch.int64)
    a = compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(3, {0: "img-a"})
    )
    b = compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(3, {0: "img-b"})
    )
    text = compute_block_hashes_batched(
        tokens, block_size=4, cache_salt=_weight_scoped_salt(3, None)
    )
    assert set(a).isdisjoint(b)
    assert set(a).isdisjoint(text)


def test_text_request_hashes_are_scoped_to_the_weight_generation():
    """A text-only request must not match blocks hashed under earlier weights.

    The salt is only worth anything if it reaches the path that carries the
    common case; testing the helper alone would pass with the engine never
    applying it.
    """
    from megatron.core.inference.engines.dynamic.requests import _weight_scoped_salt

    tokens = list(range(8))

    def hashes_at(epoch):
        request = DynamicInferenceRequest(
            request_id=0,
            prompt="",
            prompt_tokens=torch.tensor(tokens, dtype=torch.int64),
            block_size_tokens=4,
            enable_prefix_caching=True,
            block_hash_salt=_weight_scoped_salt(epoch, None),
        )
        return request.precomputed_block_hashes

    before, after = hashes_at(1), hashes_at(2)
    assert before and after
    assert set(before).isdisjoint(after), "a refit must make earlier blocks unmatchable"
    assert hashes_at(1) == before, "hashes must be stable within one generation"


def test_supplied_block_hashes_are_not_re_salted():
    """Hashes handed in by a caller are used as-is.

    A disaggregated handoff carries hashes its sender already computed; the
    receiver must adopt them rather than recompute under its own generation, or
    the imported KV would be unreachable.
    """
    request = DynamicInferenceRequest(
        request_id=0,
        prompt="",
        prompt_tokens=torch.tensor(list(range(8)), dtype=torch.int64),
        block_size_tokens=4,
        enable_prefix_caching=True,
        precomputed_block_hashes=[11, 22],
        block_hash_salt={0: "w9"},
    )
    assert request.precomputed_block_hashes == [11, 22]


def test_payload_staging_metadata_survives_checkpoint_and_stays_off_reply():
    admission = {"rollout_id": "r0", "model_call_id": "c1"}
    media_tensors = {"imgs": torch.ones(1, 2, 4)}
    request = _make_dynamic_request(
        uid="chatcmpl-fixed",
        offload_params={"ng_capture": admission},
        media_tensors=media_tensors,
        generated_tokens=[10],
    )
    request.generated_log_probs = [-0.25]
    record = DynamicInferenceRequestRecord.from_request(request)
    record.checkpoint()
    # A live snapshot keeps the admission budget and offload params but drops the media; the
    # record keeps its continuation budget and its media.
    snapshot = LiveRequestSnapshot.from_record(record)
    assert (snapshot.uid, snapshot.offload_params) == ("chatcmpl-fixed", {"ng_capture": admission})
    assert (snapshot.record.num_tokens_to_generate, snapshot.payload.media_tensors) == (5, None)
    assert record.requests[-1].sampling_params.num_tokens_to_generate == 4
    assert record.requests[-1].media_tensors is media_tensors
    merged = record.merge()

    assert merged.uid == "chatcmpl-fixed"
    assert merged.offload_params == {"ng_capture": admission}
    assert merged.media_tensors is media_tensors

    serialized = merged.serialize(
        payload_offloaded=True,
        payload_stage_metadata={"ng_commit_coords": {"staging_key": "r0/c1"}},
    )
    assert serialized["uid"] == "chatcmpl-fixed"
    assert "offload_params" not in serialized
    assert "media_tensors" not in serialized
    assert serialized["generated_log_probs"] is None
    assert serialized["payload_offloaded"] is True
    assert serialized["payload_stage_metadata"] == {"ng_commit_coords": {"staging_key": "r0/c1"}}
    round_trip = DynamicInferenceRequest.deserialize(unwrap_serialized_tensors(serialized))
    assert round_trip.payload_offloaded is True
    assert round_trip.payload_stage_metadata == {"ng_commit_coords": {"staging_key": "r0/c1"}}


def test_offloaded_request_payload_and_serialize():
    """The payload copies a finished request's per-token data as plain host-side lists and
    shares its prompt tensor; serialize(payload_offloaded=True) drops that data from the wire,
    marks the reply, and restores local state; defaults are unchanged."""
    routing = np.array([[1], [2], [3], [4]])  # total_tokens - 1 rows
    imgs = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)

    def make_request(multimodal=False):
        req = DynamicInferenceRequest(
            request_id=7,
            prompt_tokens=torch.tensor([1, 2, 3]),
            sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=0),
            generated_tokens=[10, 11],
            media_tensors={"imgs": imgs} if multimodal else None,
        )
        req.generated_log_probs = [-0.5, -0.25]
        req.prompt_log_probs = torch.tensor([-1.0, -2.0])
        req.routing_indices = routing
        req.generated_top_n_logprobs = [{"a": -0.5}, {"b": -0.25}]
        req.prompt_top_n_logprobs = [{"p": -1.0}, {"q": -2.0}]
        req.acceptance_step_lengths = [1, 1]
        return req

    req = make_request()
    payload = OffloadedRequestPayload.from_request(req)
    assert payload.prompt_tokens is req.prompt_tokens  # the request's host tensor, not a copy
    assert payload.prompt_tokens.tolist() == [1, 2, 3]
    assert payload.generated_token_ids == [10, 11]
    assert payload.generated_log_probs == [-0.5, -0.25]
    assert payload.prompt_log_probs == [-1.0, -2.0]  # coerced from tensor
    assert payload.routing_indices is routing
    assert payload.generated_top_n_logprobs == [{"a": -0.5}, {"b": -0.25}]
    assert payload.prompt_top_n_logprobs == [{"p": -1.0}, {"q": -2.0}]
    assert payload.acceptance_step_lengths == [1, 1]
    assert payload.acceptance_step_lengths is not req.acceptance_step_lengths
    assert payload.media_tensors is None

    vlm_payload = OffloadedRequestPayload.from_request(make_request(multimodal=True))
    assert torch.equal(vlm_payload.media_tensors["imgs"], imgs)
    assert vlm_payload.media_tensors["imgs"].device.type == "cpu"

    class DeviceTensor:
        """Stands in for a device tensor: .cpu() returns a distinct host copy."""

        def detach(self):
            return self

        def cpu(self):
            return imgs

    # The request gives up its device media for the payload's host copy, so a finished
    # request kept alive while its payload is staged holds no device memory.
    vlm_req = make_request()
    vlm_req.media_tensors = {"imgs": DeviceTensor(), "num_tiles": None}
    vlm_payload = OffloadedRequestPayload.from_request(vlm_req)
    assert vlm_req.media_tensors == {"imgs": imgs}
    assert vlm_payload.media_tensors == {"imgs": imgs}
    assert vlm_payload.media_tensors is not vlm_req.media_tensors

    obj = req.serialize(payload_offloaded=True)
    assert obj["payload_offloaded"] is True
    assert obj["generated_log_probs"] is None
    assert obj["prompt_log_probs"] is None and obj["routing_indices"] is None
    assert obj["generated_tokens"] == [10, 11]  # token ids stay: they are the response
    assert obj["generated_top_n_logprobs"] == [{"a": -0.5}, {"b": -0.25}]  # top-N stays too
    # The drop is wire-only: local state is restored after the send.
    assert req.generated_log_probs == [-0.5, -0.25] and req.routing_indices is routing

    obj = make_request().serialize()
    assert obj["payload_offloaded"] is False
    assert obj["generated_log_probs"] == [-0.5, -0.25]
    assert obj["routing_indices"][0] == "ndarray"


_WIRE = ResumedGeneration([1], 2).to_wire()


@pytest.mark.parametrize(
    ("wire", "reason"),
    [
        ({**_WIRE, "token_ids": [1, 2.0]}, "holds non-integer tokens"),
        ({**_WIRE, "num_tokens_to_generate": -1}, "has a malformed budget"),
        ({**_WIRE, "num_evictions": -1}, "has a malformed eviction count"),
        ({**_WIRE, "token_ids": [1, 2, 3]}, "holds 3 tokens over a budget of 2"),
        (
            {**_WIRE, "log_probs": [-0.1, -0.2]},
            "has log probs and tokens of different lengths, 2 and 1",
        ),
        ({**_WIRE, "policy_epoch": [[0]]}, "has malformed policy_epoch boundaries"),
        ({**_WIRE, "kv_cache_epoch": []}, "has malformed kv_cache_epoch boundaries"),
        (
            {**_WIRE, "policy_epoch": [[1, 3]]},
            "has policy_epoch boundaries that do not start at admission",
        ),
        (
            {**_WIRE, "policy_epoch": [[0, 3], [1, 4], [0, 5]]},
            "has policy_epoch boundaries out of order",
        ),
        (
            {**_WIRE, "generated_top_n_logprobs": [{"a": -0.1}, {"b": -0.2}]},
            "has top-N log probs and tokens of different lengths, 2 and 1",
        ),
        ({**_WIRE, "prompt_top_n_logprobs": [[-0.1]]}, "has malformed prompt top-N log probs"),
        ({**_WIRE, "acceptance_step_lengths": [0, 1]}, "has malformed acceptance step lengths"),
        ({**_WIRE, "acceptance_step_lengths": [2]}, "has malformed acceptance step lengths"),
        ({**_WIRE, "finish_reason": "eos"}, "has a malformed finish reason"),
        (
            {**_WIRE, "routing_indices": serialize_ndarray(np.zeros((1, 1)))},
            "has malformed routing indices",
        ),
        (
            {k: v for k, v in _WIRE.items() if k != "token_ids"},
            "wire is malformed: KeyError: 'token_ids'",
        ),
        (list(_WIRE.values()), "wire is malformed: TypeError: .*"),
        ({**_WIRE, "token_ids": 1}, "wire is malformed: TypeError: .*"),
        ({**_WIRE, "policy_epoch": [3]}, "wire is malformed: TypeError: .*"),
        ({**_WIRE, "acceptance_step_lengths": None}, "wire is malformed: TypeError: .*"),
        ({**_WIRE, "routing_indices": [1]}, "wire is malformed: TypeError: .*"),
    ],
    ids=[
        "non-int-tokens",
        "negative-budget",
        "negative-evictions",
        "tokens-over-budget",
        "misaligned-log-probs",
        "malformed-policy-epoch",
        "empty-kv-cache-epoch",
        "policy-epoch-not-at-admission",
        "policy-epoch-out-of-order",
        "misaligned-top-n",
        "malformed-prompt-top-n",
        "zero-step-length",
        "step-lengths-over-tokens",
        "unknown-finish-reason",
        "flat-routing",
        "missing-field",
        "not-a-mapping",
        "unlistable-tokens",
        "unlistable-boundary",
        "unlistable-step-lengths",
        "undecodable-routing",
    ],
)
def test_reject_malformed_resumed_generation(wire, reason):
    """A payload that does not read back as a consistent resumed generation is refused with its
    reason as it is rebuilt, whether a field is inconsistent or the wire itself is unreadable."""
    with pytest.raises(ValueError, match=f"^resumed generation {reason}$"):
        ResumedGeneration.from_wire(wire)


def test_served_resume_reproduces_its_snapshot():
    """A snapshot of a request that has ended, resumed through the wire, is served as the very
    payload and record its engine held: every field crosses, so one added to either without a
    carrier fails here rather than in review."""
    params = SamplingParams(
        num_tokens_to_generate=4, termination_id=-1, return_log_probs=True, top_n_logprobs=1
    )
    request = _make_dynamic_request(
        prompt_tokens=torch.tensor([1, 2, 3]), sampling_params=params, generated_tokens=[10, 11]
    )
    request.generated_log_probs, request.prompt_log_probs = [-0.1, -0.2], [-1.0, -1.1]
    request.generated_top_n_logprobs = [{"10": -0.1}, {"11": -0.2}]
    request.prompt_top_n_logprobs = [{"2": -1.0}, {"3": -1.1}]
    request.acceptance_step_lengths = [2]
    request.policy_epoch, request.kv_cache_epoch = [(0, 6), (3, 7)], [(0, 6)]
    request.finish_reason = "stop"  # detected; completion has still to run
    request.add_event_evict()
    rows = np.arange(4 * 2, dtype=np.int32).reshape(4, 1, 2)  # four of five tokens ran forward
    snapshot = LiveRequestSnapshot.from_record(
        DynamicInferenceRequestRecord.from_request(request), routing_indices=rows
    )

    # "Every field set" is enforced: a payload or record field this test leaves
    # unset (or left at a None/empty default) would make the round-trip equality
    # below pass for it vacuously.
    def seeded(value):
        return value is not None and not (isinstance(value, (list, dict)) and not value)

    assert all(
        seeded(value) for name, value in vars(snapshot.payload).items() if name != "media_tensors"
    ), vars(snapshot.payload)
    # payload is consumer-owned (Megatron RL's stager pins it); the engine never fills it.
    assert all(
        seeded(value) for name, value in vars(snapshot.record).items() if name != "payload"
    ), vars(snapshot.record)

    wire = ResumedGeneration.from_snapshot(snapshot).to_wire()
    served = DynamicInferenceRequestRecord.from_resumed_generation(
        _make_dynamic_request(prompt_tokens=torch.tensor([1, 2, 3]), sampling_params=params),
        ResumedGeneration.from_wire(wire),
        generation_epoch=9,
    ).merge()

    assert served.status is Status.COMPLETED
    assert FinishedRequestRecord.from_request(served) == snapshot.record
    payload, expected = vars(OffloadedRequestPayload.from_request(served)), vars(snapshot.payload)
    assert payload.pop("routing_indices").tolist() == expected.pop("routing_indices").tolist()
    assert torch.equal(payload.pop("prompt_tokens"), expected.pop("prompt_tokens"))
    assert payload == expected


@pytest.mark.parametrize("new_epoch", [7, 8], ids=["same-epoch", "new-epoch"])
def test_resumed_record_merge(new_epoch):
    """Run A evicts, maybe under a new epoch, and finishes. Run B is killed at that point and a
    consumer resumes it from its snapshot of the live request, the engine's stamps carried as they
    are. Both merge to the same payload and telemetry, the kill being the one eviction, and a
    snapshot of the resumed request reads whole.
    The engine's bookkeeping is replayed by hand: appends, the restamp at total − 1 on an epoch
    change, the kv stamp at schedule time, and completion."""
    scores, part_one, part_two = (
        [-1.0, -1.1],
        ([10, 11, 12], [-0.1, -0.2, -0.3]),
        ([13, 14], [-0.4, -0.5]),
    )
    # Routing replay: the rows a completion reconstructs for the eight-token sequence, and the
    # rows a continuation that re-prefills the first six tokens records for them instead.
    rows = np.arange(7 * 2, dtype=np.int32).reshape(7, 1, 2)
    recomputed = np.concatenate([np.full((5, 1, 2), -1, dtype=np.int32), rows[5:]])

    def admitted():
        return _make_dynamic_request(
            prompt_tokens=torch.tensor([1, 2, 3]),
            sampling_params=SamplingParams(
                num_tokens_to_generate=10,
                termination_id=-1,
                return_log_probs=True,
                top_n_logprobs=1,
            ),
        )

    def generate(request, tokens, log_probs, prompt_log_probs):
        """One speculative step emits every token, each scored with its top-1 alternative."""
        request.generated_tokens += tokens
        request.generated_log_probs = (request.generated_log_probs or []) + log_probs
        request.generated_top_n_logprobs = (request.generated_top_n_logprobs or []) + [
            {str(token): score} for token, score in zip(tokens, log_probs)
        ]
        request.acceptance_step_lengths.append(len(tokens))
        # A prefill rescores the prompt it ran on.
        request.prompt_log_probs = prompt_log_probs
        request.prompt_top_n_logprobs = [{"p": score} for score in prompt_log_probs]

    def schedule(request, epoch):
        if request.policy_epoch[-1][1] != epoch:
            total = len(request.prompt_tokens) + len(request.generated_tokens)
            request.policy_epoch.append((total - 1, epoch))
        request.kv_cache_epoch = request.kv_cache_epoch or [(0, epoch)]
        return request

    def finish(record, routing):
        record[-1].status = Status.COMPLETED
        record[-1].finish_reason = "stop"
        record[-1].routing_indices = routing  # reconstructed from the blocks it ran
        record[-1].add_event_finish()
        merged = record.merge()
        return OffloadedRequestPayload.from_request(merged), FinishedRequestRecord.from_request(
            merged
        )

    # Run A, never killed: admitted under 6, restamped 7 before any token, evicted after part
    # one, finished under new_epoch.
    first = admitted()
    first.policy_epoch, first.kv_cache_epoch = [(0, 6), (2, 7)], [(0, 6), (2, 7)]
    generate(first, *part_one, scores)
    record = DynamicInferenceRequestRecord.from_request(first)
    # Run B's copy, taken here, with the routing the blocks hold for the six tokens so far.
    snapshot = LiveRequestSnapshot.from_record(record, routing_indices=rows[:5])
    record.checkpoint()
    record[-1].add_event_evict()
    generate(schedule(record[-1], new_epoch), *part_two, [-9.0])
    expected_payload, expected_telemetry = finish(record, rows)

    # Run B: killed at the snapshot, resumed from it under new_epoch, finished the same way.
    resumed = ResumedGeneration.from_snapshot(snapshot)
    assert (resumed.policy_epoch, resumed.kv_cache_epoch) == ([(0, 6), (2, 7)], [(0, 6), (2, 7)])
    record = DynamicInferenceRequestRecord.from_resumed_generation(
        admitted(), resumed, generation_epoch=new_epoch
    )
    assert len(record.requests) == 2 and record[-1].kv_cache_epoch is None
    generate(schedule(record[-1], new_epoch), *part_two, [-9.0])
    whole = LiveRequestSnapshot.from_record(record)
    assert (whole.payload.generated_token_ids, whole.record.num_tokens_to_generate) == (
        [*part_one[0], *part_two[0]],
        10,
    )
    # Without the blocks' rows the carried prefix is incomplete; with them, the prefix's own
    # rows win over the re-prefill's and the continuation supplies the rest.
    assert whole.payload.routing_indices is None
    again = LiveRequestSnapshot.from_record(record, routing_indices=recomputed)
    assert again.payload.routing_indices.tolist() == rows.tolist()
    payload, telemetry = finish(record, recomputed)

    def plain(payload):
        """The payload's fields with its arrays as lists, which equality can compare."""
        fields = dict(vars(payload))
        return [fields.pop(name).tolist() for name in ("routing_indices", "prompt_tokens")], fields

    assert plain(payload) == plain(expected_payload) and payload.prompt_log_probs == scores
    assert payload.routing_indices.tolist() == rows.tolist()
    assert payload.prompt_top_n_logprobs == [{"p": score} for score in scores]
    assert len(payload.generated_top_n_logprobs) == sum(payload.acceptance_step_lengths) == 5
    restamp = [] if new_epoch == 7 else [(5, new_epoch)]
    assert (
        telemetry
        == expected_telemetry
        == FinishedRequestRecord([(0, 6), (2, 7), *restamp], [(0, new_epoch)], 1, 10, "stop")
    )
