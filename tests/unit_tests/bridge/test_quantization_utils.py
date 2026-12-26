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
# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b57951ad292e43209f1cc7d4b5500768365a20ac/tests/unit_tests/models/test_quantization_utils.py
# The FP8 and packed-MXFP4 helper tests are adapted from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/test_quantization_utils.py
# Source license: Apache-2.0.

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.conversion.quantization_utils import (
    dequantize_fp8_e4m3fn_with_scale,
    dequantize_fp8_scale_inv,
    dequantize_fp8_scale_inv_weights,
    dequantize_mxfp4,
    dequantize_mxfp4_e2m1_packed,
    fp8_weight_block_size,
    is_mxfp4_e2m1_scale_geometry,
    maybe_dequantize_hf_quantized_weight,
    quantize_fp8_e4m3fn_like_scale,
    quantize_mxfp4_e2m1_like_scale,
    requantize_hf_weight_scale_pairs,
    scale_from_amax,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mxfp4_packed_codes_and_scale_chunks(dtype):
    # Transposing the grid also checks a non-contiguous source and chunk boundaries.
    blocks = torch.arange(256, dtype=torch.uint8).reshape(16, 16).T.unsqueeze(-1)
    scales = torch.tensor([0, 125, 127, 130], dtype=torch.uint8).repeat(16, 4)
    nibbles = torch.stack((blocks[..., 0] & 15, blocks[..., 0] >> 4), dim=-1)
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=dtype)
    values = torch.where(nibbles < 8, 1, -1) * magnitudes[(nibbles & 7).long()]
    expected = torch.ldexp(values, scales.int().unsqueeze(-1) - 127).reshape(16, 32)

    for actual in (
        dequantize_mxfp4(blocks, scales, dtype=dtype, rows_per_chunk=7),
        dequantize_mxfp4_e2m1_packed(blocks[..., 0].view(torch.int8), scales, dtype=dtype),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(actual.signbit(), expected.signbit())


def _quantize_fp8_blocks(weight, block_size):
    """Quantize a 2-D weight in the fine-grained FP8 format: one scale per block, ceil-shaped grid."""
    rows, cols = block_size
    m, n = weight.shape
    scale_inv = torch.empty(math.ceil(m / rows), math.ceil(n / cols))
    codes = torch.empty(m, n, dtype=torch.float8_e4m3fn)
    for i in range(scale_inv.shape[0]):
        for j in range(scale_inv.shape[1]):
            tile = weight[i * rows : (i + 1) * rows, j * cols : (j + 1) * cols]
            scale_inv[i, j] = tile.abs().max() / 448.0
            codes[i * rows : (i + 1) * rows, j * cols : (j + 1) * cols] = (
                tile / scale_inv[i, j]
            ).to(torch.float8_e4m3fn)
    return codes, scale_inv


def test_bridge_import_applies_scales_without_rescaling_custom_hook_results(monkeypatch):
    from megatron.bridge.models.qwen.qwen35.qwen35_bridge import Qwen35Bridge

    bridge = Qwen35Bridge()
    bridge.hf_config = SimpleNamespace(quantization_config={"weight_block_size": [2, 2]})
    codes = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
    state = {"weight": codes, "weight_scale_inv": torch.tensor([[2.0, 3.0], [4.0, 5.0]])}
    expected = torch.tensor(
        [[2.0, 2.0, 3.0, 3.0], [2.0, 2.0, 3.0, 3.0], [4.0, 4.0, 5.0, 5.0], [4.0, 4.0, 5.0, 5.0]]
    )
    torch.testing.assert_close(bridge._load_hf_weights("weight", state), expected)
    already_dequantized = expected.to(torch.bfloat16)
    monkeypatch.setattr(bridge, "maybe_modify_loaded_hf_weight", lambda *_: already_dequantized)
    assert bridge._load_hf_weights("weight", state) is already_dequantized


def _dequantize_fp8_blocks_reference(codes, scale_inv, block_size):
    rows, cols = block_size
    out = codes.float()
    for i in range(scale_inv.shape[0]):
        for j in range(scale_inv.shape[1]):
            out[i * rows : (i + 1) * rows, j * cols : (j + 1) * cols] *= scale_inv[i, j]
    return out


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [((256, 384), (128, 128)), ((200, 320), (128, 128)), ((96, 80), (64, 32))],
)
def test_dequantize_fp8_scale_inv_scales_every_block_including_partial_ones(shape, block_size):
    torch.manual_seed(0)
    codes, scale_inv = _quantize_fp8_blocks(torch.randn(shape), block_size)

    result = dequantize_fp8_scale_inv(codes, scale_inv, block_size=block_size)

    assert result.dtype == torch.float32
    torch.testing.assert_close(
        result, _dequantize_fp8_blocks_reference(codes, scale_inv, block_size), rtol=0, atol=0
    )


def test_dequantize_fp8_scale_inv_applies_one_scale_to_the_whole_tensor():
    codes = torch.tensor([[1.5, -2.0], [0.5, 4.0]], dtype=torch.float8_e4m3fn)

    for scale_inv in (torch.tensor([[0.25]]), torch.tensor(0.25)):
        result = dequantize_fp8_scale_inv(codes, scale_inv, block_size=(128, 128))
        torch.testing.assert_close(result, codes.float() * 0.25, rtol=0, atol=0)


def test_dequantize_fp8_scale_inv_handles_stacked_expert_grids():
    torch.manual_seed(0)
    pairs = [_quantize_fp8_blocks(torch.randn(160, 128), (128, 128)) for _ in range(3)]
    codes = torch.stack([c for c, _ in pairs])
    scale_inv = torch.stack([s for _, s in pairs])

    result = dequantize_fp8_scale_inv(codes, scale_inv)

    expected = torch.stack([_dequantize_fp8_blocks_reference(c, s, (128, 128)) for c, s in pairs])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_dequantize_fp8_scale_inv_rejects_a_grid_that_does_not_match_the_block_size():
    codes = torch.ones(256, 256, dtype=torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="layer.weight.*128x128 blocks need \\(2, 2\\)"):
        dequantize_fp8_scale_inv(
            codes, torch.ones(4, 4), block_size=(128, 128), name="layer.weight"
        )
    with pytest.raises(ValueError, match="layer.bias.*at least two weight dimensions"):
        dequantize_fp8_scale_inv(
            torch.ones(8, dtype=torch.float8_e4m3fn), torch.ones(2), name="layer.bias"
        )


def test_fp8_weight_block_size_reads_the_quantization_config():
    assert fp8_weight_block_size(
        SimpleNamespace(quantization_config={"weight_block_size": [64, 32]})
    ) == (64, 32)
    to_dict_config = SimpleNamespace(
        to_dict=lambda: {"quant_method": "fp8", "weight_block_size": (128, 128)}
    )
    assert fp8_weight_block_size(SimpleNamespace(quantization_config=to_dict_config)) == (128, 128)
    assert (
        fp8_weight_block_size(SimpleNamespace(quantization_config={"quant_method": "fp8"})) is None
    )
    assert fp8_weight_block_size(SimpleNamespace()) is None
    assert fp8_weight_block_size(None) is None


def test_dequantize_fp8_scale_inv_weights_only_touches_fp8_tensors_with_a_companion():
    torch.manual_seed(0)
    codes, scale_inv = _quantize_fp8_blocks(torch.randn(130, 70), (128, 128))
    norm = torch.ones(70, dtype=torch.bfloat16)
    unscaled = torch.ones(2, 2, dtype=torch.float8_e4m3fn)
    state = {
        "q.weight": codes,
        "q.weight_scale_inv": scale_inv,
        "norm.weight": norm,
        "other.weight": unscaled,
    }

    single = dequantize_fp8_scale_inv_weights("q.weight", codes, state)
    torch.testing.assert_close(
        single, _dequantize_fp8_blocks_reference(codes, scale_inv, (128, 128)), rtol=0, atol=0
    )

    names = {"q": "q.weight", "norm": "norm.weight", "other": "other.weight"}
    loaded = {"q": codes, "norm": norm, "other": unscaled}
    compound = dequantize_fp8_scale_inv_weights(names, loaded, state)
    torch.testing.assert_close(compound["q"], single, rtol=0, atol=0)
    assert compound["norm"] is norm
    assert compound["other"] is unscaled

    plain = {"norm": norm}
    assert dequantize_fp8_scale_inv_weights({"norm": "norm.weight"}, plain, state) is plain
    assert dequantize_fp8_scale_inv_weights("norm.weight", norm, state) is norm


def test_quantize_fp8_e4m3fn_like_scale_roundtrips_scaled_weight():
    weight = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
    source_scale = torch.ones((1, 1), dtype=torch.float32)

    q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(weight, source_scale)
    result = dequantize_fp8_e4m3fn_with_scale(q_weight, q_scale)

    assert q_weight.dtype == torch.float8_e4m3fn
    assert q_scale.shape == source_scale.shape
    assert q_scale.dtype == source_scale.dtype
    assert torch.allclose(result.float(), weight.float())


@pytest.mark.parametrize(
    ("weight", "source_scale", "block_size"),
    [
        (torch.tensor([[1.0, -1.0], [2.0, -2.0]], dtype=torch.bfloat16), torch.ones(2), 128),
        (
            torch.tensor(
                [[2.0, -2.0, 2.0, -2.0], [2.0, -2.0, 2.0, -2.0], [4.0, -4.0, 4.0, -4.0]],
                dtype=torch.bfloat16,
            ),
            torch.ones(2),
            2,
        ),
        (
            torch.tensor([[1.0, -1.0, 2.0, -2.0], [3.0, -3.0, 4.0, -4.0]], dtype=torch.bfloat16),
            torch.ones(2, 2),
            128,
        ),
    ],
)
def test_quantize_fp8_e4m3fn_like_scale_roundtrips_supported_scale_layouts(
    weight, source_scale, block_size
):
    q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(weight, source_scale, block_size=block_size)
    result = dequantize_fp8_e4m3fn_with_scale(q_weight, q_scale, block_size=block_size)

    assert q_weight.dtype == torch.float8_e4m3fn
    assert q_scale.shape == source_scale.shape
    assert q_scale.dtype == source_scale.dtype
    assert torch.allclose(result.float(), weight.float())


@pytest.mark.parametrize(
    ("weight", "source_scale", "message"),
    [
        (torch.ones(2, 2, 2), torch.ones(2), "expects a 2-D weight"),
        (torch.ones(2, 4), torch.ones(1, 1, 1), "Unsupported FP8 scale rank"),
        (torch.ones(3, 4), torch.ones(4), "Unsupported 1-D FP8 scale geometry"),
        (torch.ones(2, 5), torch.ones(2, 2), "Unsupported per-row FP8 scale geometry"),
        (torch.ones(4, 4), torch.ones(3, 1), "Unsupported FP8 scale geometry"),
    ],
)
def test_quantize_fp8_e4m3fn_like_scale_rejects_unsupported_geometry(weight, source_scale, message):
    with pytest.raises(RuntimeError, match=message):
        quantize_fp8_e4m3fn_like_scale(weight, source_scale, block_size=2)


def test_dequantize_fp8_e4m3fn_with_scale_rejects_unsupported_geometry():
    fp8_weight = torch.ones(2, 3, dtype=torch.float8_e4m3fn)

    with pytest.raises(RuntimeError, match="Unsupported FP8 scale rank"):
        dequantize_fp8_e4m3fn_with_scale(fp8_weight, torch.ones(1, 1, 1))

    with pytest.raises(RuntimeError, match="FP8 dequant shape mismatch"):
        dequantize_fp8_e4m3fn_with_scale(fp8_weight, torch.ones(2, 2))


def _one_row_block_weight():
    """A 1x192 weight with 128x128 block scales [[2**-4, 2**-2]], a partial final block."""
    weight = torch.full((1, 192), 7.0)
    weight[:, 96:128] = 28.0
    weight[:, 128:] = 112.0
    return weight


def test_fp8_e4m3fn_scale_helpers_read_declared_blocks_for_a_one_row_weight():
    # A one-row weight's 128x128 block grid has the same shape as per-row K tiles.
    weight = _one_row_block_weight()
    codes, scale = _quantize_fp8_blocks(weight, (128, 128))
    assert torch.equal(scale, torch.tensor([[2.0**-4, 2.0**-2]]))

    decoded = dequantize_fp8_e4m3fn_with_scale(codes, scale, dtype=torch.float32, block_scales=True)
    q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(weight, torch.ones(1, 2), block_scales=True)

    torch.testing.assert_close(decoded, weight, rtol=0, atol=0)
    torch.testing.assert_close(q_scale, scale, rtol=0, atol=0)
    torch.testing.assert_close(
        _dequantize_fp8_blocks_reference(q_weight, q_scale, (128, 128)), weight, rtol=0, atol=0
    )

    # Undeclared, the grid is read as two 96-column tiles on import and on export.
    tiles = dequantize_fp8_e4m3fn_with_scale(codes, scale, dtype=torch.float32)
    _, tile_scale = quantize_fp8_e4m3fn_like_scale(weight, torch.ones(1, 2))
    assert torch.equal(tiles[:, 96:128], torch.full((1, 32), 112.0))
    assert torch.equal(tile_scale, torch.tensor([[2.0**-6, 2.0**-2]]))


def test_fp8_e4m3fn_scale_helpers_keep_per_row_tiles_unless_blocks_are_declared():
    weight = torch.full((2, 192), 7.0)
    weight[:, 96:] = 112.0

    q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(weight, torch.ones(2, 2))

    assert torch.equal(q_scale, torch.tensor([[2.0**-6, 2.0**-2]] * 2))
    torch.testing.assert_close(
        dequantize_fp8_e4m3fn_with_scale(q_weight, q_scale, dtype=torch.float32),
        weight,
        rtol=0,
        atol=0,
    )
    # Declared 128x128 blocks need a (1, 2) grid for this weight.
    with pytest.raises(RuntimeError, match=r"block scale geometry.*expected=\(1, 2\)"):
        dequantize_fp8_e4m3fn_with_scale(q_weight, q_scale, block_scales=True)
    with pytest.raises(RuntimeError, match=r"FP8 scale geometry.*expected=\(1, 2\)"):
        quantize_fp8_e4m3fn_like_scale(weight, q_scale, block_scales=True)
    with pytest.raises(RuntimeError, match="Unsupported FP8 scale rank"):
        dequantize_fp8_e4m3fn_with_scale(q_weight, torch.ones(2), block_scales=True)
    with pytest.raises(RuntimeError, match="Unsupported FP8 scale rank"):
        quantize_fp8_e4m3fn_like_scale(weight, torch.ones(2), block_scales=True)


def test_quantize_dequantize_mxfp4_e2m1_packed_roundtrips_representable_values():
    values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    ).repeat(2)
    weight = values.reshape(1, 32).to(torch.bfloat16)
    source_scale = torch.ones((1, 1), dtype=torch.float32)

    packed, scale = quantize_mxfp4_e2m1_like_scale(weight, source_scale)
    result = dequantize_mxfp4_e2m1_packed(packed, scale)

    assert packed.dtype == torch.int8
    assert packed.shape == (1, 16)
    assert scale.shape == source_scale.shape
    assert torch.equal(result.float(), weight.float())


def test_quantize_dequantize_mxfp4_e2m1_packed_supports_uint8_e8m0_scales():
    values = torch.tensor(
        [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, 0.0, 1.0, 2.0, 3.0],
        dtype=torch.float32,
    ).repeat(2)
    weight = values.reshape(1, 32).to(torch.bfloat16)
    source_scale = torch.full((1, 1), 127, dtype=torch.uint8)

    packed, scale = quantize_mxfp4_e2m1_like_scale(weight, source_scale)
    result = dequantize_mxfp4_e2m1_packed(packed, scale)

    assert scale.dtype == torch.uint8
    assert torch.equal(scale, source_scale)
    assert torch.equal(result.float(), weight.float())

    doubled = dequantize_mxfp4_e2m1_packed(packed, torch.full((1, 1), 128, dtype=torch.uint8))
    assert torch.equal(doubled.float(), weight.float() * 2)


def test_quantize_mxfp4_e2m1_rounds_midpoint_ties_to_even():
    # Midpoints between the E2M1 values 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and the even code of each pair.
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    even_codes = torch.tensor([0, 2, 2, 4, 4, 6, 6], dtype=torch.uint8)
    # 6.0 sets the block's E8M0 scale to 2**0, so the midpoints are quantized unscaled.
    values = torch.cat((midpoints, -midpoints, torch.tensor([6.0]), torch.zeros(17)))
    weight = values.reshape(1, 32).to(torch.bfloat16)
    source_scale = torch.full((1, 1), 127, dtype=torch.uint8)

    packed, scale = quantize_mxfp4_e2m1_like_scale(weight, source_scale)

    assert torch.equal(scale, source_scale)
    packed = packed.view(torch.uint8)[0]
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(-1)
    sign = torch.tensor(8, dtype=torch.uint8)
    expected = torch.cat(
        (
            even_codes,
            even_codes | sign,
            torch.tensor([7], dtype=torch.uint8),
            torch.zeros(17, dtype=torch.uint8),
        )
    )
    assert torch.equal(codes, expected)


def test_mxfp4_scale_geometry_checks_logical_unpacked_shape():
    weight = torch.ones(2, 64)

    assert is_mxfp4_e2m1_scale_geometry(weight, torch.ones(2, 2))
    assert not is_mxfp4_e2m1_scale_geometry(weight, torch.ones(2, 1))
    assert not is_mxfp4_e2m1_scale_geometry(torch.ones(2, 2, 32), torch.ones(2, 2))


def test_mxfp4_helpers_reject_unsupported_geometry():
    with pytest.raises(RuntimeError, match="Unsupported MXFP4 scale geometry"):
        dequantize_mxfp4_e2m1_packed(torch.zeros(1, 16, dtype=torch.int8), torch.ones(2, 1))

    with pytest.raises(RuntimeError, match="expects a 2-D weight"):
        quantize_mxfp4_e2m1_like_scale(torch.ones(1, 1, 32), torch.ones(1, 1))

    with pytest.raises(RuntimeError, match="Unsupported MXFP4 geometry"):
        quantize_mxfp4_e2m1_like_scale(torch.ones(1, 30), torch.ones(1, 1))


def test_maybe_dequantize_hf_quantized_weight_dispatches_by_dtype_and_sibling_scale():
    fp8_weight = torch.ones(2, 2, dtype=torch.float8_e4m3fn)
    mxfp4_weight = torch.zeros(1, 16, dtype=torch.int8)
    hf_state_dict = {
        "fp8.weight": fp8_weight,
        "fp8.scale": torch.ones(2),
        "fp8.activation": fp8_weight,
        "mxfp4.weight": mxfp4_weight,
        "mxfp4.scale": torch.ones(1, 1),
        "int8_without_scale.weight": mxfp4_weight,
        "bf16.weight": torch.ones(1, dtype=torch.bfloat16),
    }

    result = maybe_dequantize_hf_quantized_weight(
        {"fp8": "fp8.weight", "mxfp4": "mxfp4.weight"}, hf_state_dict, dtype=torch.float32
    )

    assert set(result) == {"fp8", "mxfp4"}
    assert result["fp8"].dtype == torch.float32
    assert result["mxfp4"].dtype == torch.float32
    assert (
        maybe_dequantize_hf_quantized_weight("fp8.activation", hf_state_dict).dtype
        == torch.bfloat16
    )
    assert (
        maybe_dequantize_hf_quantized_weight("int8_without_scale.weight", hf_state_dict).dtype
        == torch.bfloat16
    )
    assert (
        maybe_dequantize_hf_quantized_weight("bf16.weight", hf_state_dict)
        is hf_state_dict["bf16.weight"]
    )


def test_requantize_hf_weight_scale_pairs_emits_scale_siblings():
    weight_key = "layers.0.ffn.experts.0.w1.weight"
    scale_key = "layers.0.ffn.experts.0.w1.scale"
    weight = torch.ones((1, 32), dtype=torch.bfloat16)
    source_scale = torch.ones((1, 1), dtype=torch.float32)
    stale_scale = torch.full((1, 1), 9.0, dtype=torch.float32)

    result = requantize_hf_weight_scale_pairs(
        {weight_key: weight, scale_key: stale_scale},
        {scale_key: source_scale},
        use_mxfp4=lambda *_: True,
    )

    assert set(result) == {weight_key, scale_key}
    assert result[weight_key].dtype == torch.int8
    assert result[scale_key].shape == source_scale.shape
    assert not torch.equal(result[scale_key], stale_scale)


def test_requantize_hf_weight_scale_pairs_preserves_unscaled_weights_and_stale_scales():
    weight_key = "layers.0.self_attn.q_proj.weight"
    stale_scale_key = "layers.0.self_attn.k_proj.scale"
    scaled_weight_key = "layers.0.mlp.down_proj.weight"
    scaled_scale_key = "layers.0.mlp.down_proj.scale"
    unscaled_weight = torch.ones(1, 2, dtype=torch.bfloat16)
    stale_scale = torch.full((1, 1), 9.0)
    scaled_weight = torch.full((2, 4), 2.0, dtype=torch.bfloat16)
    source_scale = torch.ones(2)

    result = requantize_hf_weight_scale_pairs(
        {
            weight_key: unscaled_weight,
            stale_scale_key: stale_scale,
            scaled_weight_key: scaled_weight,
            scaled_scale_key: stale_scale,
            "metadata": torch.tensor(1.0),
        },
        {scaled_scale_key: source_scale},
    )

    assert result[weight_key] is unscaled_weight
    assert result["metadata"].item() == 1.0
    assert stale_scale_key in result
    assert scaled_scale_key in result
    assert result[scaled_weight_key].dtype == torch.float8_e4m3fn
    assert result[scaled_scale_key].shape == source_scale.shape


def test_hf_weight_scale_pair_helpers_pass_declared_fp8_blocks_through():
    weight_key = "layers.0.attn.wq_a.weight"
    scale_key = "layers.0.attn.wq_a.scale"
    weight = _one_row_block_weight()
    _, block_scale = _quantize_fp8_blocks(weight, (128, 128))

    exported = requantize_hf_weight_scale_pairs(
        {weight_key: weight}, {scale_key: torch.ones(1, 2)}, fp8_block_scales=True
    )
    restored = maybe_dequantize_hf_quantized_weight(
        {"q": weight_key}, exported, dtype=torch.float32, fp8_block_scales=True
    )

    torch.testing.assert_close(exported[scale_key], block_scale, rtol=0, atol=0)
    torch.testing.assert_close(restored["q"], weight, rtol=0, atol=0)


def test_scale_from_amax_clamps_subnormal_underflow_and_preserves_valid_subnormals():
    # FP32 subnormal amax where amax / 448.0 underflows to 0.0 without clamping.
    weight = torch.full((128, 128), 1e-43, dtype=torch.float32)
    q, scale = quantize_fp8_e4m3fn_like_scale(weight, torch.ones((1, 1)), block_scales=True)
    assert torch.isfinite(q.float()).all()
    assert (
        scale.item() == torch.finfo(torch.float32).smallest_normal * torch.finfo(torch.float32).eps
    )

    # Preserve valid FP16 subnormal scales and clamp underflow to the
    # smallest positive FP16 subnormal.
    fp16_sub = torch.tensor([6.0 * (2.0**-20)], dtype=torch.float32)
    assert scale_from_amax(fp16_sub, 6.0, torch.float16).item() == pytest.approx(
        2.0**-20, rel=0, abs=0
    )
    fp16_tiny = torch.tensor([1e-10], dtype=torch.float32)
    s_tiny = scale_from_amax(fp16_tiny, 6.0, torch.float16)
    assert s_tiny.item() == 2.0**-24

    # Zero blocks keep unit scale 1.0 and normal blocks are unaffected.
    zeros = torch.zeros((2,), dtype=torch.float32)
    torch.testing.assert_close(scale_from_amax(zeros, 448.0, torch.float32), torch.ones_like(zeros))
    normal = torch.tensor([44.8], dtype=torch.float32)
    torch.testing.assert_close(scale_from_amax(normal, 448.0, torch.float32), torch.tensor([0.1]))
