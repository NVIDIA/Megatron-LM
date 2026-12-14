# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bundle imports into padded Engram tables before and after MXFP8 materialization."""

from dataclasses import replace

import pytest
import torch

from megatron.core.models.engram.engram import Engram
from megatron.core.models.engram.mxfp8 import make_weight
from tools.engram.convert_deepseek_v41 import convert, load_into_engram

from ._test_utils import make_module_config, make_pg_collection
from .test_deepseek_v41_conversion import _HEAD_SIZES, _source, _target
from .test_qwen_ple_conversion import _fake_hf_state, convert_qwen_ple
from .test_qwen_variant import _qwen_config


def _bundle(tmp_path, variant):
    if variant == "deepseek_v41":
        rows = _source(tmp_path / "hf")[14]["embed"].split(_HEAD_SIZES[14])
        # File boundaries cut through the 32-row TE alignment.
        convert(tmp_path / "hf", tmp_path / "out", [14], chunk_rows=11)
        return _target(tmp_path, 14), rows, load_into_engram, tmp_path / "out/layer_14"

    host = make_module_config(dtype=torch.bfloat16)
    cfg = replace(_qwen_config(), memory_dim=128)
    source = Engram(host, cfg, 1, make_pg_collection())
    state = _fake_hf_state(source, hf_layer_index=0)
    bundle = convert_qwen_ple.convert_hf_ple_layer(
        state, state.__getitem__, 0, 0, table_sizes=cfg.table_sizes(1)
    )
    return source, bundle["tables"], convert_qwen_ple.load_bundle_into_engram, bundle


def test_rejected_qwen_width_preserves_all_parameters(tmp_path):
    model, tables, load, bundle = _bundle(tmp_path, "qwen")
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    bundle["key_projection.weight"].fill_(7)
    tables[0].fill_(7)
    tables[-1] = tables[-1][:, :1]  # A direct copy_ would silently broadcast this width.
    with pytest.raises(ValueError, match="Table shape mismatch"):
        load(model, bundle)
    for name, param in model.named_parameters():
        assert torch.equal(param, before[name])


@pytest.mark.parametrize("variant", ["qwen", "deepseek_v41"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.launch_on_gb200),
        pytest.param("deferred", marks=pytest.mark.launch_on_gb200),
    ],
)
def test_import_logical_rows(tmp_path, variant, device):
    if device != "cpu":
        if not torch.cuda.is_available():
            pytest.skip("Engram MXFP8 materialization requires CUDA")
        te = pytest.importorskip("transformer_engine.pytorch")
        supported, reason = te.is_mxfp8_available(return_reason=True)
        if not supported:
            pytest.skip(reason)
    source, expected, load, bundle = _bundle(tmp_path, variant)
    host = source.config
    host.fp8, host.fp8_recipe, host.fp8_param = "e4m3", "mxfp8", True
    cfg = replace(source.engram_config, table_storage="mxfp8")
    target = Engram(host, cfg, source.layer_number, make_pg_collection())
    if device == "cuda":
        target.cuda()
    load(target, bundle)
    if device == "deferred":
        target.cuda()

    for table, rows in zip(target.embedding.tables, expected):
        padded = torch.nn.functional.pad(rows, (0, 0, 0, table.weight.shape[0] - len(rows)))
        if device == "cpu":
            assert torch.equal(table.weight, padded)
            continue
        # The optimizer must see the imported, unquantized initializer, including zero padding.
        assert torch.equal(table.weight.get_high_precision_init_val(), padded)
        reference = make_weight(torch.nn.Parameter(padded.cuda())).dequantize()
        ids = torch.arange(len(rows), device="cuda")
        result = table(ids)
        assert torch.equal(result, reference[: len(rows)])
        result.sum().backward()
        assert torch.all(table.weight.grad[: len(rows)] == 1)
        assert torch.all(table.weight.grad[len(rows) :] == 0)
