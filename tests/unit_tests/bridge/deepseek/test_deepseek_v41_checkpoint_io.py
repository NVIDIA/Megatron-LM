# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Quantized tensors of the released DeepSeek-V4.1 checkpoint layout. Runs on the CPU."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_io

E8M0 = getattr(torch, "float8_e8m0fnu", None)
pytestmark = pytest.mark.skipif(E8M0 is None, reason="torch.float8_e8m0fnu is unavailable")


def _quantized_state(name: str, weight: torch.Tensor, scale_shape: tuple[int, int]) -> dict:
    """A released weight/scale pair for ``weight``, quantized in the layout of ``scale_shape``."""
    template = {name[: -len(".weight")] + ".scale": torch.ones(scale_shape).to(E8M0)}
    return checkpoint_io.quantize_like_release(name, weight, template)


def _assert_same_values(name: str, exported: dict, state: dict) -> None:
    """``exported`` has the layout of ``state`` and dequantizes to exactly the same values.

    The stored bytes may differ: a block's scale is recomputed from its largest magnitude, and
    one value can be written with two (scale, code) pairs.
    """
    assert set(exported) == set(state)
    for key in state:
        assert exported[key].dtype == state[key].dtype and exported[key].shape == state[key].shape
    assert torch.equal(
        checkpoint_io.dequantize_released_weight(name, exported, dtype=torch.float32),
        checkpoint_io.dequantize_released_weight(name, state, dtype=torch.float32),
    )


@pytest.mark.parametrize(("rows", "cols"), [(64, 96), (70, 100), (1, 40)])
def test_attention_weights_use_32x32_fp8_blocks_and_round_trip(rows, cols):
    torch.manual_seed(0)
    name = "layers.3.attn.wq_a.weight"
    # Blocks of very different magnitude need their own scales.
    weight = torch.randn(rows, cols) * torch.logspace(-3, 1, cols)
    scale_shape = (-(-rows // 32), -(-cols // 32))
    state = _quantized_state(name, weight, scale_shape)

    assert state[name].dtype == torch.float8_e4m3fn
    assert state["layers.3.attn.wq_a.scale"].shape == scale_shape
    assert state["layers.3.attn.wq_a.scale"].dtype == E8M0

    restored = checkpoint_io.dequantize_released_weight(name, state)
    assert restored.dtype == torch.bfloat16 and restored.shape == weight.shape
    # FP8 E4M3 keeps three mantissa bits below each block's power-of-two scale.
    scale = quantization_utils.dequantize_fp8_e4m3fn_with_scale(
        torch.ones(rows, cols).to(torch.float8_e4m3fn),
        state["layers.3.attn.wq_a.scale"],
        block_size=32,
        dtype=torch.float32,
        block_scales=True,
    )
    assert bool(((restored.float() - weight).abs() <= 0.07 * weight.abs() + scale * 2**-6).all())

    # An unchanged weight exports to the very same values.
    _assert_same_values(name, checkpoint_io.quantize_like_release(name, restored, state), state)


def test_routed_experts_use_packed_fp4_with_row_tiles_and_round_trip():
    torch.manual_seed(1)
    name = "layers.0.ffn.experts.7.w1.weight"
    weight = torch.randn(6, 64)
    state = _quantized_state(name, weight, (6, 2))

    # Two FP4 values per byte, one scale per 32 columns of a row.
    assert state[name].dtype == torch.int8 and state[name].shape == (6, 32)
    restored = checkpoint_io.dequantize_released_weight(name, state)
    assert restored.dtype == torch.bfloat16 and restored.shape == (6, 64)
    # FP4 E2M1 has one mantissa bit below each tile's power-of-two scale.
    torch.testing.assert_close(restored.float(), weight, rtol=0.26, atol=0.3)
    _assert_same_values(name, checkpoint_io.quantize_like_release(name, restored, state), state)


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


@pytest.mark.parametrize(
    ("name", "shape", "scale_shape"),
    [
        ("layers.3.attn.wq_a.weight", (64, 96), (2, 3)),
        ("layers.0.ffn.experts.7.w1.weight", (6, 64), (6, 2)),
        ("layers.1.engram.embed.weight", (40, 64), (40, 2)),
    ],
    ids=["fp8-blocks", "packed-fp4", "engram-table"],
)
def test_untouched_weights_export_the_released_bytes(name, shape, scale_shape):
    torch.manual_seed(4)
    state = _quantized_state(name, torch.randn(shape), scale_shape)
    scale_name = name.removesuffix(".weight") + ".scale"
    if state[name].dtype == torch.float8_e4m3fn:
        # Store the same values under scales a requantization would not choose: half the
        # mantissas under twice the scales.
        state[name] = (state[name].float() * 0.5).to(torch.float8_e4m3fn)
        state[scale_name] = (state[scale_name].float() * 2).to(E8M0)
    imported = checkpoint_io.dequantize_released_weight(name, state)

    exported = checkpoint_io.quantize_like_release(name, imported, state)
    assert set(exported) == {name, scale_name}
    for key, tensor in exported.items():
        assert tensor.dtype == state[key].dtype and torch.equal(_bytes(tensor), _bytes(state[key]))
    # The comparison is with what import produces, whatever the parameter dtype.
    as_fp32 = checkpoint_io.quantize_like_release(name, imported.float(), state)
    assert torch.equal(_bytes(as_fp32[name]), _bytes(state[name]))

    # A weight that training changed is requantized from its new values.
    changed = imported.clone()
    changed[0, :32] *= 4
    requantized = checkpoint_io.quantize_like_release(name, changed, state)
    assert not torch.equal(_bytes(requantized[scale_name]), _bytes(state[scale_name]))
    restored = checkpoint_io.dequantize_released_weight(name, requantized)
    torch.testing.assert_close(restored[1:].float(), changed[1:].float(), rtol=0, atol=0)


def test_shared_experts_stay_fp8_even_with_fp4_like_shapes():
    name = "layers.0.ffn.shared_experts.w1.weight"
    state = _quantized_state(name, torch.randn(32, 64), (1, 2))
    assert state[name].dtype == torch.float8_e4m3fn and state[name].shape == (32, 64)


def test_engram_tables_use_per_row_tiles(monkeypatch):
    # Exercise full chunks and a final single row.
    monkeypatch.setattr(checkpoint_io, "ENGRAM_CHUNK_BYTES", 3 * 64 * 4)
    torch.manual_seed(2)
    name = "layers.1.engram.embed.weight"
    # Rows of very different magnitude: a square-block scale would not fit them.
    weight = torch.randn(40, 64) * torch.logspace(-2, 2, 40).unsqueeze(1)
    state = _quantized_state(name, weight, (40, 2))
    assert state[name].dtype == torch.float8_e4m3fn
    restored = checkpoint_io.dequantize_released_weight(name, state, dtype=torch.float32)
    torch.testing.assert_close(restored, weight, rtol=0.07, atol=1e-4)
    _assert_same_values(name, checkpoint_io.quantize_like_release(name, restored, state), state)


def test_unquantized_tensors_pass_through_unchanged():
    state = {
        "layers.0.attn.attn_sink": torch.randn(4),
        "layers.0.attn.compressor.wkv.weight": torch.randn(8, 16).bfloat16(),
        "layers.0.hc_attn_scale": torch.randn(3),
    }
    for name, tensor in state.items():
        assert checkpoint_io.dequantize_released_weight(name, state) is tensor
        assert checkpoint_io.quantize_like_release(name, tensor, state) == {name: tensor}


class _SafetensorsSource:
    """The two attributes of Bridge's safetensors state source that row reads rely on."""

    def __init__(self, path: Path, filename: str, keys: list[str]) -> None:
        self.path = path
        self.key_to_filename_map = dict.fromkeys(keys, filename)


class _State(dict):
    """A state dict that fails if a whole table is loaded while a file source is available."""

    def __init__(self, tensors: dict, source: _SafetensorsSource | None) -> None:
        super().__init__(tensors)
        self.source = source

    def __getitem__(self, name):
        if self.source is not None:
            raise AssertionError(f"{name} must be read through row slices of the file")
        return super().__getitem__(name)


@pytest.mark.parametrize("from_file", [True, False])
@pytest.mark.parametrize("quantized", [True, False])
def test_engram_row_source_reads_row_ranges_in_chunks(tmp_path, monkeypatch, from_file, quantized):
    torch.manual_seed(3)
    name = "layers.14.engram.embed.weight"
    weight = torch.randn(50, 64)
    tensors = _quantized_state(name, weight, (50, 2)) if quantized else {name: weight.bfloat16()}
    expected = checkpoint_io.dequantize_released_weight(name, tensors, dtype=torch.float32).float()

    source = None
    if from_file:
        save_file(tensors, tmp_path / "model-00001-of-00001.safetensors")
        source = _SafetensorsSource(tmp_path, "model-00001-of-00001.safetensors", list(tensors))
    reader = checkpoint_io.EngramRowSource(_State(tensors, source), name)

    # Three rows per chunk.
    monkeypatch.setattr(checkpoint_io, "ENGRAM_CHUNK_BYTES", 3 * 64 * 4)
    for row_start, rows in ((0, 50), (7, 20), (49, 1)):
        target = torch.full((rows, 64), float("nan"))
        reader.copy_rows_into(target, row_start)
        torch.testing.assert_close(target, expected[row_start : row_start + rows])

    with pytest.raises(ValueError, match="expected"):
        reader.copy_rows_into(torch.empty(10, 64), 45)
