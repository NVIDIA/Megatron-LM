# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from megatron.core.fp8_param_rounding import (
    E4M3_MAX,
    _blockwise_scales,
    _e4m3_cell,
    _threshold_offsets,
    fixed_threshold_e4m3,
    fp8_master_census,
    snap_master_shard,
)

BLOCK = 128


def _nearest_cast(flat, scale, rows, cols, start, block_len=BLOCK):
    """CPU stand-in for tex.fp8_block_scaling_partial_cast: round master * scale to nearest E4M3."""
    index = torch.arange(start, start + flat.numel())
    s = scale[(index // cols) // block_len, (index % cols) // block_len]
    return (flat.float() * s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _full(scale, rows, cols):
    return scale.repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]


@pytest.fixture
def bf16_master():
    torch.manual_seed(0)
    return (torch.randn(300, 520) * 0.02).to(torch.bfloat16).float()


class TestFixedThresholdRounding:
    def test_snap_then_nearest_is_fixed_threshold(self, bf16_master):
        rows, cols = bf16_master.shape
        scale = _blockwise_scales(bf16_master, BLOCK, power_of_two=True)
        offsets = _threshold_offsets(7, rows, cols, torch.arange(rows * cols)).view(rows, cols)
        expected = fixed_threshold_e4m3(bf16_master * _full(scale, rows, cols), offsets)
        snapped = snap_master_shard(bf16_master.reshape(-1), scale, rows, cols, 0, BLOCK, seed=7)
        assert torch.equal(_nearest_cast(snapped, scale, rows, cols, 0).view(rows, cols), expected)

    def test_shards_agree_with_full_cast(self, bf16_master):
        rows, cols = bf16_master.shape
        scale = _blockwise_scales(bf16_master, BLOCK, power_of_two=True)
        flat, cut = bf16_master.reshape(-1), 77_777
        full = _nearest_cast(
            snap_master_shard(flat, scale, rows, cols, 0, BLOCK, 7), scale, rows, cols, 0
        )
        first = _nearest_cast(
            snap_master_shard(flat[:cut], scale, rows, cols, 0, BLOCK, 7), scale, rows, cols, 0
        )
        second = _nearest_cast(
            snap_master_shard(flat[cut:], scale, rows, cols, cut, BLOCK, 7), scale, rows, cols, cut
        )
        assert torch.equal(torch.cat([first, second]), full)

    def test_grid_points_are_fixed(self, bf16_master):
        rows, cols = bf16_master.shape
        scale = _blockwise_scales(bf16_master, BLOCK, power_of_two=True)
        on_grid = _nearest_cast(bf16_master.reshape(-1), scale, rows, cols, 0) / _full(
            scale, rows, cols
        ).reshape(-1)
        snapped = snap_master_shard(on_grid, scale, rows, cols, 0, BLOCK, 7)
        assert torch.equal(snapped, on_grid)

    def test_unbiased_over_seeds(self):
        torch.manual_seed(1)
        master = torch.randn(64, 128) * 0.02
        scale = _blockwise_scales(master, BLOCK, power_of_two=True)
        full = _full(scale, 64, 128)
        mean = torch.stack(
            [
                _nearest_cast(
                    snap_master_shard(master.reshape(-1), scale, 64, 128, 0, BLOCK, seed),
                    scale,
                    64,
                    128,
                    0,
                ).view(64, 128)
                / full
                for seed in range(400)
            ]
        ).mean(0)
        relative_bias = ((mean - master).abs() / master.abs().clamp_min(1e-6)).median()
        assert relative_bias < 0.01

    def test_small_drift_changes_codes_in_proportion(self):
        """From a grid start, round to nearest moves no code for drift below half a cell; fixed threshold moves
        about drift / cell of them."""
        torch.manual_seed(2)
        master = torch.randn(256, 256) * 0.02
        scale = _blockwise_scales(master, BLOCK, power_of_two=True)
        on_grid = _nearest_cast(master.reshape(-1), scale, 256, 256, 0)
        start = on_grid / _full(scale, 256, 256).reshape(-1)
        _, width = _e4m3_cell(on_grid.abs())
        drifted = start + torch.sign(start) * 0.1 * width / _full(scale, 256, 256).reshape(-1)
        nearest_changed = (_nearest_cast(drifted, scale, 256, 256, 0) != on_grid).float().mean()
        fixed = _nearest_cast(
            snap_master_shard(drifted, scale, 256, 256, 0, BLOCK, 3), scale, 256, 256, 0
        )
        fixed_changed = (fixed != on_grid).float().mean()
        assert nearest_changed == 0
        assert 0.07 < fixed_changed < 0.13

    def test_census(self, bf16_master):
        rows, cols = bf16_master.shape
        scale = _blockwise_scales(bf16_master, BLOCK, power_of_two=True)
        grid_master = _nearest_cast(bf16_master.reshape(-1), scale, rows, cols, 0).view(
            rows, cols
        ) / _full(scale, rows, cols)
        assert 0.05 < fp8_master_census([bf16_master])["on_tie"] < 0.075
        assert fp8_master_census([bf16_master], power_of_two=False)["on_tie"] < 0.02
        assert fp8_master_census([grid_master])["on_grid"] > 0.99

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="blockwise FP8 needs Hopper or newer",
    )
    def test_matches_te_kernel(self, bf16_master):
        """The snapped shard through TE's own kernel gives the same E4M3 bytes as the CPU reference."""
        import transformer_engine.pytorch.tensor.utils as te_tensor_utils
        from transformer_engine.pytorch.constants import TE_DType

        tex = te_tensor_utils.tex

        master = bf16_master.cuda()
        rows, cols = master.shape
        scale = _blockwise_scales(master, BLOCK, power_of_two=True).cuda()
        out = torch.empty(
            rows * cols, dtype=torch.uint8, device="cuda"
        )  # whole tensor, start offset 0
        snapped = snap_master_shard(master.reshape(-1), scale, rows, cols, 0, BLOCK, seed=7)
        tex.fp8_block_scaling_partial_cast(
            snapped, out, scale.contiguous(), rows, cols, 0, BLOCK, TE_DType[torch.float8_e4m3fn]
        )
        te_values = out.view(torch.float8_e4m3fn).float().cpu()
        reference = _nearest_cast(snapped.cpu(), scale.cpu(), rows, cols, 0)
        assert torch.equal(te_values, reference)


def test_bf16_width_keeps_grid_values_and_breaks_bf16_ties():
    from megatron.core.fp8_param_rounding import _blockwise_scales, narrow_offset_shard

    torch.manual_seed(11)
    rows, cols, block = 256, 384, 128
    w = (torch.randn(rows, cols) * 0.02).bfloat16().float()
    scale = _blockwise_scales(w, block, power_of_two=True)
    full = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)[:rows, :cols]

    def nearest(x):
        return (x * full).clamp(-448, 448).to(torch.float8_e4m3fn).float() / full

    grid = nearest(w)
    on_grid = narrow_offset_shard(grid.flatten(), scale, rows, cols, 0, block).view(rows, cols)
    assert torch.equal(nearest(on_grid), grid)
    moved = nearest(narrow_offset_shard(w.flatten(), scale, rows, cols, 0, block).view(rows, cols)) != grid
    assert 0.02 < float(moved.float().mean()) < 0.045
    half = rows * cols // 2
    a = narrow_offset_shard(w.flatten()[:half], scale, rows, cols, 0, block)
    b = narrow_offset_shard(w.flatten()[half:], scale, rows, cols, half, block)
    assert torch.equal(torch.cat([a, b]), narrow_offset_shard(w.flatten(), scale, rows, cols, 0, block))


@pytest.mark.parametrize("rounding", ["fixed_threshold", "fixed_threshold_bf16"])
def test_fixed_threshold_dispatch_preserves_fp32_partial_master(monkeypatch, rounding):
    from megatron.core import fp8_utils

    class Float8BlockQuantizer:
        block_scaling_dim = 2

    class Weight:
        dtype = torch.bfloat16

        def __init__(self, quantizer):
            self.quantizer = quantizer
            self.init_cleared = False

        def _get_quantizer(self):
            return self.quantizer

        def clear_high_precision_init_val(self):
            self.init_cleared = True

    model = Weight(Float8BlockQuantizer())
    remote = Weight(Float8BlockQuantizer())
    other = Weight(object())
    shard = torch.tensor([0.03131, -0.02931, 0.0337, -0.0314])
    assert not torch.equal(shard, shard.bfloat16().float())
    group, fragment = object(), object()
    amax = []
    casts = []
    fallback = []

    def partial_cast(shard, out, scale, rows, cols, start, block_len, fp8_dtype):
        casts.append(shard.dtype)
        assert out is fragment and start == 17

    def blockwise_cast(records, process_group, sharded, manual_post_gather):
        assert process_group is group and sharded and manual_post_gather
        (weight, master, offset, dest), (remote_weight, remote_master, _, _) = records
        assert weight is model and master is shard and offset == 17 and dest is fragment
        assert remote_weight is remote and remote_master is None
        amax.append(master.abs().amax())
        te.tex.fp8_block_scaling_partial_cast(
            master, dest, torch.tensor([[448.0]]) / amax[-1], 128, 128, offset, 128, None
        )

    def stock_cast(models, masters, offsets, process_group, fsdp):
        (model,) = models
        (master,) = masters
        assert process_group is group and offsets == [17] and fsdp == [fragment]
        fallback.append((model, master.dtype))

    modules = {}
    for name in (
        "transformer_engine",
        "transformer_engine.pytorch",
        "transformer_engine.pytorch.tensor",
    ):
        modules[name] = ModuleType(name)
    te = ModuleType("transformer_engine.pytorch.tensor.utils")
    te.tex = SimpleNamespace(fp8_block_scaling_partial_cast=partial_cast)
    te._cast_master_weights_to_fp8_blockwise_scaling = blockwise_cast
    blockwise = ModuleType("transformer_engine.pytorch.tensor.float8_blockwise_tensor")
    blockwise.Float8BlockQuantizer = Float8BlockQuantizer
    modules.update({te.__name__: te, blockwise.__name__: blockwise})
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(fp8_utils, "HAVE_TE", True)
    monkeypatch.setattr(fp8_utils, "is_te_min_version", lambda version: version == "2.21")
    monkeypatch.setattr(fp8_utils, "te_post_all_gather_processing", object())
    monkeypatch.setattr(fp8_utils, "_quantize_param_shard_impl", stock_cast)

    fp8_utils.quantize_param_shard(
        [model, remote, other],
        [shard, None, shard],
        [17, 0, 17],
        group,
        [fragment, None, fragment],
        rounding=rounding,
        rounding_seed=36000,
    )
    assert model.init_cleared and remote.init_cleared
    assert amax == [shard.abs().amax()] and casts == [torch.float32]
    fp8_utils.quantize_param_shard([model], [shard], [17], group, [fragment])
    assert fallback == [(other, torch.float32), (model, torch.float32)]
    assert te.tex.fp8_block_scaling_partial_cast is partial_cast


def test_qwen3_fp8_master_replay(monkeypatch):
    from pathlib import Path

    harness = os.getenv("G83D_CPU_HARNESS")
    inputs = os.getenv("G83D_INPUTS")
    te_source = os.getenv("G83D_TE_UTILS")
    if not (harness and inputs and te_source):
        pytest.skip("Set G83D_CPU_HARNESS, G83D_INPUTS and G83D_TE_UTILS for the Qwen3 replay")
    monkeypatch.syspath_prepend(harness)
    from g83d_cpu_check import replay

    counts = replay(Path(inputs), Path(te_source))
    print(counts, flush=True)
    assert counts["fixed_threshold_load"] == 1_447
    assert counts["fixed_threshold_step1"] == 744_149
    assert counts["staged_fixed_load"] == 4_299_329
    assert counts["staged_fixed_step1"] == 1_528_150
    assert counts["amax_nearest_load"] == 0
