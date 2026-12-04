# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import io
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference import media_preprocessing
from megatron.core.inference.config import (
    ImageProcessingConfig,
    MediaPromptSpec,
    MultimodalPromptConfig,
    VideoProcessingConfig,
)
from megatron.core.inference.media_preprocessing import (
    _decode_sampled_video_frames,
    _load_frame_sequence_manifest,
    _video_sample_indices,
    dynamic_res_preprocess,
    get_media_token_ids,
    preprocess_image,
    preprocess_image_bytes_list,
    preprocess_video_bytes_list,
    resolve_media_token_id,
)


class _FakeFrame:
    def __init__(self, index):
        self.index = index
        self.conversions = 0

    def to_image(self):
        self.conversions += 1
        return self

    def convert(self, mode):
        assert mode == "RGB"
        return self.index


class _FakeContainer:
    def __init__(self, frames, declared_frames):
        self._frames = frames
        self.streams = SimpleNamespace(
            video=[SimpleNamespace(frames=declared_frames, average_rate=30.0)]
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def decode(self, _stream):
        return iter(self._frames)


def _install_fake_av(monkeypatch, *, total_frames, declared_frames):
    frames = [_FakeFrame(index) for index in range(total_frames)]
    fake_av = SimpleNamespace(open=lambda _: _FakeContainer(frames, declared_frames))
    monkeypatch.setitem(sys.modules, "av", fake_av)
    return frames


def test_video_sample_indices_preserve_temporal_rounding():
    config = SimpleNamespace(num_frames=3, temporal_patch_size=2)

    assert _video_sample_indices(3, config) == [0, 2]


def test_video_sample_indices_repeat_short_clip_to_temporal_patch():
    config = SimpleNamespace(num_frames=64, temporal_patch_size=2)

    assert _video_sample_indices(1, config) == [0, 0]


def test_declared_frame_count_converts_only_sampled_frames(monkeypatch):
    frames = _install_fake_av(monkeypatch, total_frames=10, declared_frames=10)
    config = SimpleNamespace(num_frames=3, temporal_patch_size=1)

    sampled, frame_indices, fps = _decode_sampled_video_frames(b"video", config)

    assert sampled == [0, 4, 9]
    assert frame_indices == [0, 4, 9]
    assert fps == 30.0
    assert sum(frame.conversions for frame in frames) == 3


def test_unindexed_stream_counts_then_converts_only_sampled_frames(monkeypatch):
    frames = _install_fake_av(monkeypatch, total_frames=10, declared_frames=0)
    config = SimpleNamespace(num_frames=3, temporal_patch_size=1)

    sampled, frame_indices, fps = _decode_sampled_video_frames(b"video", config)

    assert sampled == [0, 4, 9]
    assert frame_indices == [0, 4, 9]
    assert fps == 30.0
    assert sum(frame.conversions for frame in frames) == 3


def test_frame_sequence_manifest_loads_rgb_copies(tmp_path):
    image_module = pytest.importorskip("PIL.Image")
    frame_paths = []
    for index, mode in enumerate(("RGBA", "L")):
        frame_path = tmp_path / f"frame-{index}.png"
        image_module.new(mode, (2, 2)).save(frame_path)
        frame_paths.append(str(frame_path))

    magic = b"frames:"
    payload = (
        magic
        + json.dumps(
            {"frame_paths": frame_paths, "metadata": {"frames_indices": [3, 7], "fps": 29.97}}
        ).encode()
    )
    frames, frame_indices, fps = _load_frame_sequence_manifest(payload, magic)

    assert [frame.mode for frame in frames] == ["RGB", "RGB"]
    assert [frame.size for frame in frames] == [(2, 2), (2, 2)]
    assert frame_indices == [3, 7]
    assert fps == 29.97


@pytest.mark.parametrize(
    ("manifest", "error"),
    [
        (b"{", "Invalid frame-sequence manifest JSON"),
        (json.dumps([]).encode(), "must be a JSON object"),
        (json.dumps({"frame_paths": []}).encode(), "requires non-empty string frame_paths"),
    ],
)
def test_frame_sequence_manifest_rejects_invalid_payloads(manifest, error):
    with pytest.raises(ValueError, match=error):
        _load_frame_sequence_manifest(b"frames:" + manifest, b"frames:")


def test_image_bytes_list_preserves_per_image_aspect_ratios():
    image_module = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")
    encoded_images = []
    for size in ((4, 2), (2, 4)):
        buffer = io.BytesIO()
        image_module.new("RGB", size, color="red").save(buffer, format="PNG")
        encoded_images.append(buffer.getvalue())
    config = ImageProcessingConfig(
        patch_dim=2,
        dynamic_resolution=True,
        dynamic_resolution_max_patches=16,
        pixel_mean=[0.0, 0.0, 0.0],
        pixel_std=[1.0, 1.0, 1.0],
    )

    result = preprocess_image_bytes_list(encoded_images, config)

    assert result["imgs"].shape == (1, 4, 12)
    assert result["imgs_sizes"].tolist() == [[2, 4], [4, 2]]


def test_round_plus_half_matches_observed_hf_grid_contract():
    image_module = pytest.importorskip("PIL.Image")
    image = image_module.new("RGB", (368, 656))

    old_megatron = dynamic_res_preprocess(
        image,
        min_patches=1024,
        max_patches=13312,
        res_step=16,
        pixel_shuffle=True,
        spatial_merge_size=2,
        rounding_mode="ceil",
    )
    hf_compatible = dynamic_res_preprocess(
        image,
        min_patches=1024,
        max_patches=13312,
        res_step=16,
        pixel_shuffle=True,
        spatial_merge_size=2,
        rounding_mode="round_plus_half",
    )

    assert old_megatron.size == (384, 704)
    assert hf_compatible.size == (416, 704)


def test_aspect_preserving_video_allows_hf_rounded_grid_above_target():
    image_module = pytest.importorskip("PIL.Image")
    image = image_module.new("RGB", (100, 153))

    resized = dynamic_res_preprocess(
        image,
        min_patches=1024,
        max_patches=1024,
        res_step=16,
        pixel_shuffle=True,
        spatial_merge_size=2,
        video_maintain_aspect_ratio=True,
    )

    # HF independently rounds the dimensions to 26x40 patches. Its nominal
    # 1024-patch video target is not a hard cap in this path.
    assert resized.size == (416, 640)


def test_torch_bicubic_antialias_resize_mode_uses_tensor_resize(monkeypatch):
    image_module = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")
    import torch.nn.functional as functional

    interpolate = functional.interpolate
    calls = []

    def record_interpolate(input_tensor, **kwargs):
        calls.append(kwargs)
        return interpolate(input_tensor, **kwargs)

    monkeypatch.setattr(functional, "interpolate", record_interpolate)
    config = ImageProcessingConfig(
        patch_dim=2,
        dynamic_resolution=True,
        dynamic_resolution_min_patches=4,
        dynamic_resolution_max_patches=4,
        dynamic_resolution_resize_mode="torch_bicubic_antialias",
        pixel_mean=[0.0, 0.0, 0.0],
        pixel_std=[1.0, 1.0, 1.0],
    )

    images, imgs_sizes = preprocess_image(image_module.new("RGB", (2, 2)), config)

    assert calls == [{"size": (4, 4), "mode": "bicubic", "align_corners": False, "antialias": True}]
    assert images.shape == (1, 4, 12)
    assert imgs_sizes.tolist() == [[4, 4]]


def test_image_list_applies_model_length_budget_per_request(monkeypatch, caplog):
    observed_budgets = []

    def fake_preprocess(_payload, config, target_hw=None, device=None):
        del target_hw, device
        observed_budgets.append(config.dynamic_resolution_max_patches)
        return torch.zeros(1, 1, 3), torch.ones(1, 2, dtype=torch.int32)

    media_preprocessing._warn_multi_image_patch_budget.cache_clear()
    monkeypatch.setattr(media_preprocessing, "preprocess_image_bytes", fake_preprocess)
    config = ImageProcessingConfig(
        patch_dim=2,
        dynamic_resolution=True,
        pixel_shuffle=True,
        spatial_merge_size=2,
        dynamic_resolution_min_patches=2,
        dynamic_resolution_max_patches=32,
        dynamic_resolution_model_length=5,
    )

    with caplog.at_level("WARNING"):
        preprocess_image_bytes_list([b"first", b"second", b"third"], config)
        preprocess_image_bytes_list([b"first", b"second", b"third"], config)

    assert observed_budgets == [6, 6, 6, 6, 6, 6]
    assert caplog.text.count("may use more patches per image when given more images") == 1
    media_preprocessing._warn_multi_image_patch_budget.cache_clear()


def test_video_manifest_packs_frames_with_one_shared_resolution(monkeypatch):
    image_module = pytest.importorskip("PIL.Image")
    frames = [
        image_module.new("RGB", (8, 4), color="red"),
        image_module.new("RGB", (4, 8), color="blue"),
    ]
    target_shapes = []

    monkeypatch.setattr(
        media_preprocessing,
        "_load_frame_sequence_manifest",
        lambda _payload, _magic: (frames, [0, 1], 1.0),
    )
    monkeypatch.setattr(
        media_preprocessing,
        "dynamic_res_preprocess",
        lambda *_args, **_kwargs: SimpleNamespace(height=4, width=6),
    )

    def fake_preprocess_image(_frame, _config, target_hw=None, device=None):
        assert device is None
        target_shapes.append(target_hw)
        return torch.ones(1, 1, 2), torch.tensor([target_hw], dtype=torch.int32)

    monkeypatch.setattr(media_preprocessing, "preprocess_image", fake_preprocess_image)
    config = VideoProcessingConfig(
        image_config=ImageProcessingConfig(patch_dim=2, dynamic_resolution=True),
        num_frames=2,
        frame_manifest_magic=b"frames:",
    )

    result = preprocess_video_bytes_list([b"frames:{}"], config)

    assert target_shapes == [(4, 6), (4, 6)]
    assert result["imgs"].shape == (1, 2, 2)
    assert result["imgs_sizes"].tolist() == [[4, 6], [4, 6]]
    assert result["num_frames"].tolist() == [2]
    assert result["video_frame_indices"] == [[0, 1]]
    assert result["video_fps"] == [1.0]


def test_video_manifest_rejects_wrong_frame_count(monkeypatch):
    image_module = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(
        media_preprocessing,
        "_load_frame_sequence_manifest",
        lambda _payload, _magic: ([image_module.new("RGB", (2, 2))], [0], 1.0),
    )
    config = VideoProcessingConfig(
        image_config=ImageProcessingConfig(patch_dim=2, dynamic_resolution=True),
        num_frames=2,
        frame_manifest_magic=b"frames:",
    )

    with pytest.raises(ValueError, match="Frame-sequence count must match"):
        preprocess_video_bytes_list([b"frames:{}"], config)


def test_resolve_media_token_id_uses_nested_tokenizer_and_list_conversion_fallback():
    class _Tokenizer:
        unk_token_id = 0

        def convert_tokens_to_ids(self, tokens):
            if isinstance(tokens, str):
                raise TypeError("this tokenizer requires a list")
            return [42]

    tokenizer = SimpleNamespace(_tokenizer=SimpleNamespace(tokenizer=_Tokenizer()))

    assert resolve_media_token_id(tokenizer, "<image>") == 42


def test_resolve_media_token_id_ignores_unknown_id_and_uses_tensor_encode_fallback():
    tokenizer = SimpleNamespace(
        unk_token_id=0,
        convert_tokens_to_ids=lambda _token: 0,
        encode=lambda _token, add_special_tokens=False: torch.tensor([57]),
    )

    assert resolve_media_token_id(tokenizer, "<video>") == 57


@pytest.mark.parametrize(
    ("tokenizer", "model_token"),
    [
        (SimpleNamespace(), "<image>"),
        (SimpleNamespace(), ""),
        (
            SimpleNamespace(
                encode=lambda _token, add_special_tokens=False: [1, 2],
                tokenize=lambda _token: [1, 2],
            ),
            "<image>",
        ),
        (SimpleNamespace(convert_tokens_to_ids=lambda _token: -1), "<image>"),
    ],
)
def test_resolve_media_token_id_returns_none_when_undefined_or_ambiguous(tokenizer, model_token):
    assert resolve_media_token_id(tokenizer, model_token) is None


def test_get_media_token_ids_skips_undefined_tokens_and_honors_modalities():
    tokenizer = SimpleNamespace(
        unk_token_id=0,
        convert_tokens_to_ids=lambda token: {"<image>": 9, "<video>": 8}.get(token, 0),
    )
    config = MultimodalPromptConfig(
        image_spec=MediaPromptSpec(model_token="<image>"),
        video_spec=MediaPromptSpec(model_token="<video>"),
    )
    assert get_media_token_ids(tokenizer, config) == {8, 9}
    assert get_media_token_ids(tokenizer, config, ["image"]) == {9}

    config = MultimodalPromptConfig(
        image_spec=MediaPromptSpec(model_token="<image>"),
        video_spec=MediaPromptSpec(model_token="<missing>"),
    )
    assert get_media_token_ids(tokenizer, config) == {9}
