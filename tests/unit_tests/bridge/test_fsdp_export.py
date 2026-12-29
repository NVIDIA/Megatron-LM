# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Storage gathering, version-specific TP layouts, and unsupported import paths."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.distributed.tensor import DTensor

from megatron.bridge.conversion import utils
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    RowParallelMapping,
    _module_uses_fsdp,
    _module_uses_fsdp_v1,
)
from megatron.bridge.conversion.quant_bridge import _uses_dtensor_or_fsdp
from megatron.core.distributed.fsdp.src.megatron_fsdp import experimental


class _Bridge(MegatronModelBridge):
    def mapping_registry(self):
        return MegatronMappingRegistry()


def test_version_and_rejection_detection(monkeypatch):
    plain = torch.nn.Parameter(torch.ones(2))
    v1 = Mock(spec=DTensor)
    v1.orig_param = plain
    v2_dtensor = Mock(spec=DTensor)
    v2_compute = torch.nn.Parameter(torch.ones(2))
    group = object()
    monkeypatch.setattr(
        utils,
        "_get_v2_parameter_group",
        lambda p: group if p is v2_dtensor or p is v2_compute else None,
    )
    for param, version in [(plain, 0), (v1, 1), (v2_dtensor, 2), (v2_compute, 2)]:
        assert utils._megatron_fsdp_version(param) == version
        module = torch.nn.Module()
        module._parameters["weight"] = param
        assert _module_uses_fsdp(module) == (version != 0)
        assert _module_uses_fsdp_v1(module) == (version == 1)
        assert _uses_dtensor_or_fsdp(param, module) == (version != 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.uint8])
def test_materialize_cached_bindings_reads_current_main_weights(monkeypatch, dtype):
    sharded, compute = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
    group = SimpleNamespace(
        dtype=dtype, fsdp_parameters=[SimpleNamespace(sharded=sharded, unsharded=compute)]
    )
    monkeypatch.setattr(utils, "_get_v2_parameter_group", lambda p: group)
    main = torch.tensor([1.003, 2.007, 3.011])

    def gather(param):
        assert param is sharded
        return main.clone()

    monkeypatch.setattr(experimental, "uneven_dtensor_to_full_tensor", gather)
    for scale in [1, 2]:
        main.mul_(scale)
        for param in [sharded, compute]:
            actual = utils._materialize_full_weight(param)
            expected_dtype = torch.float32 if dtype == torch.uint8 else dtype
            torch.testing.assert_close(actual, main.to(expected_dtype), rtol=0, atol=0)


def test_materialize_dependency_and_unsupported_plain_shard(monkeypatch):
    param = torch.nn.Parameter(torch.ones(2))
    group = SimpleNamespace(
        dtype=torch.bfloat16, fsdp_parameters=[SimpleNamespace(sharded=param, unsharded=param)]
    )
    monkeypatch.setattr(utils, "_get_v2_parameter_group", lambda p: group)
    # Detection alone does not promise support for a future plain-shard Core API.
    with pytest.raises(TypeError, match="DTensor"):
        utils._materialize_full_weight(param)
    monkeypatch.delattr(experimental, "uneven_dtensor_to_full_tensor")
    with pytest.raises(ImportError, match="NVIDIA/Megatron-LM#10324"):
        utils._materialize_full_weight(param)


def test_materialize_v1_and_plain(monkeypatch):
    from megatron.core.distributed.fsdp.src.megatron_fsdp import uneven_dtensor

    v1 = Mock(spec=DTensor)
    v1.is_meta = False
    expected = torch.arange(4)
    monkeypatch.setattr(uneven_dtensor, "uneven_dtensor_to_full_tensor", lambda p: expected)
    assert utils._materialize_full_weight(v1) is expected
    assert utils._materialize_full_weight(expected) is expected
    assert utils._materialize_full_weight(None) is None


def test_materialize_rejects_cached_meta_parameter():
    param = torch.nn.Parameter(torch.empty(2, device="meta"))
    with pytest.raises(ValueError, match="rebuild conversion tasks after wrapping"):
        utils._materialize_full_weight(param)


@pytest.mark.parametrize("remote_pp", [False, True])
def test_raw_fp8_detection_rejects_v2_without_scale_metadata(monkeypatch, remote_pp):
    model = torch.nn.Linear(2, 2, bias=False)
    monkeypatch.setattr(utils, "_get_v2_parameter_group", lambda param: object())
    path = "megatron.bridge.conversion.model_bridge"
    monkeypatch.setattr(f"{path}._megatron_local_name_to_global", lambda *args: "weight")
    monkeypatch.setattr(f"{path}.get_pg_size", lambda group: 2)

    def gather(layouts, local, **kwargs):
        assert local == ({} if remote_pp else {"weight": -2})
        layouts[:] = [{"weight": -2}, {}]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="raw FP8 export does not support Megatron-FSDP v2"):
        _Bridge()._detect_fp8_params(
            [] if remote_pp else [model], SimpleNamespace(), ["weight"], None, "rowwise_scale_inv"
        )


@pytest.mark.parametrize("version,local_rows", [(1, None), (2, None), (2, 1), (2, 0)])
@pytest.mark.parametrize(
    "mapping_type", [ColumnParallelMapping, RowParallelMapping, GatedMLPMapping]
)
def test_tp_mapping_reconstructs_v1_and_v2_layouts(monkeypatch, version, local_rows, mapping_type):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.zeros(4, 2))
    monkeypatch.setattr(utils, "_megatron_fsdp_version", lambda p: version)
    monkeypatch.setattr(
        "megatron.bridge.conversion.param_mapping._megatron_fsdp_version", lambda p: version
    )
    mapping = (
        mapping_type("weight", gate="gate", up="up")
        if mapping_type is GatedMLPMapping
        else mapping_type("weight", "hf.weight")
    )
    shards = [torch.arange(8).reshape(4, 2).float(), torch.arange(8, 16).reshape(4, 2).float()]
    dim = 1 if mapping_type is RowParallelMapping else 0
    full = torch.cat(shards, dim=dim)
    mapping.broadcast_from_pp_rank = lambda tensor, **kwargs: tensor
    mapping.gather_from_tp_ranks = Mock(return_value=shards)
    with patch.object(type(mapping), "tp_size", new_callable=lambda: property(lambda self: 2)):
        result = mapping.megatron_to_hf(full if version == 1 else shards[0], module)
    if mapping_type is GatedMLPMapping:
        expected = {
            "gate": torch.cat([s[:2] for s in shards]),
            "up": torch.cat([s[2:] for s in shards]),
        }
    else:
        expected = {"hf.weight": full}
    for name in expected:
        torch.testing.assert_close(result[name], expected[name], rtol=0, atol=0)
    assert mapping.gather_from_tp_ranks.call_count == (version == 2)

    # Import must reverse the TP layout before the FSDP buffer takes its DP slice.
    if local_rows is None:
        target = Mock(spec=DTensor, dtype=full.dtype, device=full.device)
        target.shape = full.shape if version == 1 else shards[0].shape
        if version == 1:
            target.orig_param = shards[0]
    else:
        target = torch.nn.Parameter(shards[0][:local_rows])
        target.global_shape = tuple(shards[0].shape)
        group = object()
        monkeypatch.setattr(
            utils, "_get_v2_parameter_group", lambda p: group if p is target else None
        )
    module._parameters["weight"] = target

    def scatter(splits, shape, dtype, device):
        assert shape == shards[0].shape
        for actual, wanted in zip(splits, shards, strict=True):
            torch.testing.assert_close(actual, wanted)
        return splits[0]

    mapping.scatter_to_tp_ranks = scatter
    monkeypatch.setattr(mapping_type, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(mapping_type, "tp_rank", property(lambda self: 0))
    imported = mapping.hf_to_megatron(
        result if mapping_type is GatedMLPMapping else result["hf.weight"], module
    )
    torch.testing.assert_close(imported, shards[0])


@pytest.mark.parametrize("wrapped", [False, True])
def test_v2_streaming_import_rejected_before_reading_weights(monkeypatch, wrapped):
    model = torch.nn.Linear(2, 2)
    if wrapped:
        model.ddp_config = SimpleNamespace(use_megatron_fsdp=True, megatron_fsdp_version=2)
    else:
        monkeypatch.setattr(utils, "_get_v2_parameter_group", lambda p: object())
    bridge = _Bridge()
    with pytest.raises(NotImplementedError, match="load_hf_weights"):
        list(bridge.stream_weights_hf_to_megatron(None, model))


def test_v2_cached_compute_parameters_keep_native_export_guards(monkeypatch):
    module = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    monkeypatch.setattr(utils, "_get_v2_parameter_group", lambda p: object())
    mapping = AutoMapping("weight", "hf.weight")
    with pytest.raises(ValueError, match="does not support DTensor/FSDP"):
        mapping.local_hf_params(module.weight, global_param_name="weight", megatron_module=module)
    with pytest.raises(ValueError, match="does not support DTensor/FSDP"):
        mapping.local_mxfp8_params(
            module.weight, torch.ones(32, 1), global_param_name="weight", megatron_module=module
        )
    task = SimpleNamespace(
        param_weight=module.weight, megatron_module=module, global_param_name="weight"
    )
    with pytest.raises(ValueError, match="does not support DTensor/FSDP"):
        list(_Bridge().iter_local_mxfp8_params([task]))
