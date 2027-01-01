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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/e779077354a8b0e3ab57024308fdc6f17231d8a3/tests/unit_tests/models/test_glu_interleave.py
# and the GLU tests that commit added to test_param_mapping.py and test_quant_bridge.py.
# Source license: Apache-2.0.

"""Hugging Face conversion of interleaved GLU FC1 rows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.bridge.conversion import quant_bridge
from megatron.bridge.conversion.glu import (
    classify_glu_fc1,
    deinterleave_glu_tensor,
    get_glu_interleave_size,
    interleave_glu_tensor,
)
from megatron.bridge.conversion.model_bridge import WeightConversionTask
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    DirectMapping,
    FusedGatedExpertMapping,
    GatedMLPMapping,
)
from tests.unit_tests.bridge.test_param_mapping import (  # noqa: F401  (pytest fixture)
    MockModule,
    mock_distributed_env,
)

ROUTED = "decoder.layers.0.mlp.experts.linear_fc1.weight0"
ROUTED_BIAS = "decoder.layers.0.mlp.experts.linear_fc1.bias0"
SEQUENTIAL = "decoder.layers.0.mlp.experts.local_experts.0.linear_fc1.weight"
SHARED_BIAS = "decoder.layers.0.mlp.shared_experts.linear_fc1.bias"
DENSE = "decoder.layers.0.mlp.linear_fc1.weight"


def _routed_config(size=2, **overrides):
    return SimpleNamespace(
        **{"gated_linear_unit": True, "moe_mlp_glu_interleave_size": size, **overrides}
    )


def _single_rank_expert_groups(mock_mpu):
    group = mock_mpu.get_tensor_model_parallel_group()
    mock_mpu.get_expert_tensor_parallel_group.return_value = group
    mock_mpu.get_expert_model_parallel_group.return_value = group


def _dense_module(config, size=2, weight_shape=(8, 4)):
    """A dense FC1 as TEFusedMLPWithGroupedLinear marks it."""
    module = MockModule(config, weight_shape=weight_shape)
    module.glu_interleave_size = size
    return module


def _fake_quant(tensor, block):
    """Deterministic block quantization: scaled data and per-block maxima."""
    rows, cols = tensor.shape
    blocks = tensor.reshape(rows // block[0], block[0], cols // block[1], block[1])
    return tensor * 2, blocks.amax(dim=(1, 3))


# --- layouts and classification -------------------------------------------------------------


def test_classify_glu_fc1():
    assert classify_glu_fc1(ROUTED) == "routed_expert"
    assert classify_glu_fc1(ROUTED.replace(".weight0", ".to_wrap.weight0")) == "routed_expert"
    assert classify_glu_fc1(SHARED_BIAS) == "shared_expert"
    assert classify_glu_fc1(DENSE) == "dense"
    assert classify_glu_fc1(SEQUENTIAL) is None
    assert classify_glu_fc1("decoder.layers.0.mlp.linear_fc2.weight") is None
    for suffix in ("_scale_inv", "_extra_state", ".lora_A.weight"):
        assert classify_glu_fc1(ROUTED + suffix) is None


def test_interleave_size_follows_each_fc1_kind():
    config = _routed_config(
        2, moe_shared_expert_glu_interleave_size=4, use_grouped_gemm_for_shared_expert=True
    )
    assert get_glu_interleave_size(config, ROUTED) == 2
    assert get_glu_interleave_size(config, SHARED_BIAS) == 4
    # Sequential experts keep [gate; up] rows whatever the grouped setting says.
    assert get_glu_interleave_size(config, SEQUENTIAL) is None
    # Dense FC1 follows its module, not the routed setting: a vision tower or TP>1 fallback MLP
    # with the same config has no marker.
    assert get_glu_interleave_size(config, DENSE, MockModule(config)) is None
    assert get_glu_interleave_size(config, DENSE, _dense_module(config, 32)) == 32
    # Shared experts interleave only with grouped GEMM, and nothing interleaves without GLU.
    config.use_grouped_gemm_for_shared_expert = False
    assert get_glu_interleave_size(config, SHARED_BIAS) is None
    assert get_glu_interleave_size(_routed_config(2, gated_linear_unit=False), ROUTED) is None


@pytest.mark.parametrize("size", [True, 0, -1, 1.5])
def test_interleave_size_rejects_invalid_config(size):
    with pytest.raises(ValueError, match="positive integer"):
        get_glu_interleave_size(_routed_config(size), ROUTED)


@pytest.mark.parametrize("shape,row_dim", [((12,), 0), ((3, 12, 5), 1)])
def test_layout_matches_explicit_three_block_row_order(shape, row_dim):
    logical = torch.arange(torch.Size(shape).numel()).reshape(shape)
    # Three blocks tell the permutation from its inverse.
    physical = logical.index_select(row_dim, torch.tensor([0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]))
    assert torch.equal(interleave_glu_tensor(logical, 2, row_dim=row_dim), physical)
    assert torch.equal(deinterleave_glu_tensor(physical, 2, row_dim=row_dim), logical)
    with pytest.raises(ValueError, match=r"rows \(12\) must be divisible"):
        interleave_glu_tensor(logical, 4, row_dim=row_dim)


# --- GatedMLPMapping ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["routed", "shared", "dense"])
def test_single_tp_round_trip(mock_distributed_env, kind):
    mock_mpu, _ = mock_distributed_env()
    _single_rank_expert_groups(mock_mpu)
    names = {
        "routed": "decoder.layers.0.mlp.experts.linear_fc1.weight0",
        "shared": "decoder.layers.0.mlp.shared_experts.linear_fc1.weight",
        "dense": DENSE,
    }
    config = _routed_config(
        None if kind != "routed" else 2,
        moe_shared_expert_glu_interleave_size=2,
        use_grouped_gemm_for_shared_expert=kind == "shared",
    )
    module = _dense_module(config) if kind == "dense" else MockModule(config, weight_shape=(8, 4))
    mapping = GatedMLPMapping(names[kind], gate="hf.gate_proj.weight", up="hf.up_proj.weight")
    gate, up = torch.arange(16).reshape(4, 4), torch.arange(100, 116).reshape(4, 4)

    physical = mapping.hf_to_megatron({"gate": gate, "up": up}, module)
    assert torch.equal(physical, interleave_glu_tensor(torch.cat((gate, up)), 2))
    exported = mapping.megatron_to_hf(physical, module)
    assert torch.equal(exported["hf.gate_proj.weight"], gate)
    assert torch.equal(exported["hf.up_proj.weight"], up)


def test_unmarked_dense_and_sequential_fc1_keep_gate_up_rows(mock_distributed_env):
    mock_mpu, _ = mock_distributed_env()
    _single_rank_expert_groups(mock_mpu)
    config = _routed_config(2)
    gate, up = torch.arange(16).reshape(4, 4), torch.arange(100, 116).reshape(4, 4)
    for name in (DENSE, SEQUENTIAL):
        mapping = GatedMLPMapping(name, gate="hf.gate", up="hf.up")
        module = MockModule(config, weight_shape=(8, 4))
        imported = mapping.hf_to_megatron({"gate": gate, "up": up}, module)
        assert torch.equal(imported, torch.cat((gate, up)))
        exported = mapping.megatron_to_hf(imported, module)
        assert torch.equal(exported["hf.gate"], gate) and torch.equal(exported["hf.up"], up)


def test_tensor_parallel_round_trip_converts_each_local_shard(mock_distributed_env):
    mock_distributed_env(tp_size=2, tp_rank=0)
    module = _dense_module(_routed_config(None), weight_shape=(8, 4))
    mapping = GatedMLPMapping(DENSE, gate="hf.gate", up="hf.up")
    gate, up = torch.arange(32).reshape(8, 4), torch.arange(100, 132).reshape(8, 4)
    logical = [torch.cat((gate[:4], up[:4])), torch.cat((gate[4:], up[4:]))]
    physical = [interleave_glu_tensor(shard, 2) for shard in logical]

    with patch.object(mapping, "scatter_to_tp_ranks", return_value=physical[0]) as scatter:
        local = mapping.hf_to_megatron({"gate": gate, "up": up}, module)
    for sent, expected in zip(scatter.call_args.args[0], physical):
        assert torch.equal(sent, expected)

    with patch.object(mapping, "gather_from_tp_ranks", return_value=logical) as gather:
        exported = mapping.megatron_to_hf(local, module)
    # Each rank restores its own [gate; up] rows before the TP gather.
    assert torch.equal(gather.call_args.args[0], logical[0])
    assert torch.equal(exported["hf.gate"], gate) and torch.equal(exported["hf.up"], up)


def test_fsdp_full_tensor_restores_each_tp_shard(mock_distributed_env):
    mock_distributed_env(tp_size=2, tp_rank=0)
    module = _dense_module(_routed_config(None), weight_shape=(16, 4))
    mapping = GatedMLPMapping(DENSE, gate="hf.gate", up="hf.up")
    gate, up = torch.arange(32).reshape(8, 4), torch.arange(100, 132).reshape(8, 4)
    # A gathered FSDP tensor concatenates the TP-local interleaved shards.
    full = torch.cat(
        [
            interleave_glu_tensor(torch.cat((gate[:4], up[:4])), 2),
            interleave_glu_tensor(torch.cat((gate[4:], up[4:])), 2),
        ]
    )
    with (
        patch("megatron.bridge.conversion.param_mapping._module_uses_fsdp_v1", return_value=True),
        patch.object(mapping, "gather_from_tp_ranks", side_effect=AssertionError("already full")),
    ):
        exported = mapping.megatron_to_hf(full, module)
    assert torch.equal(exported["hf.gate"], gate) and torch.equal(exported["hf.up"], up)


def test_pp_broadcast_carries_the_fsdp_full_tensor_flag(mock_distributed_env):
    # Non-owning PP ranks have no module, so they learn about FSDP from the tensor spec.
    _, dist = mock_distributed_env(pp_size=2, pp_rank=1)
    mapping = DirectMapping("weight", "weight")
    spec = (torch.Size((16, 16)), torch.float32, None, None, True)
    dist.all_gather_object.side_effect = lambda output, obj, group: output.__setitem__(
        slice(None), [spec, None]
    )
    dist.broadcast.side_effect = lambda tensor, src, group: None

    received = mapping.broadcast_from_pp_rank(None)
    assert received._megatron_bridge_fsdp_full_tensor is True


def test_quantized_export_quantizes_gate_up_rows(mock_distributed_env):
    mock_distributed_env()
    module = _dense_module(_routed_config(None), weight_shape=(24, 4))
    mapping = GatedMLPMapping(DENSE, gate="hf.gate", up="hf.up")
    gate = torch.arange(48, dtype=torch.float32).reshape(12, 4)
    up = gate + 100
    physical = interleave_glu_tensor(torch.cat((gate, up)), 2)

    result = mapping.megatron_to_hf_quant(physical, module, lambda _name: True, _fake_quant, (2, 2))

    for name, logical in (("hf.gate", gate), ("hf.up", up)):
        data, scale = _fake_quant(logical, (2, 2))
        assert torch.equal(result[name], data)
        assert torch.equal(result[f"{name}_scale_inv"], scale)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("block", [(2, 2), (4, 2)], ids=["halves-fit-blocks", "only-whole-fits"])
def test_fused_expert_quantized_export_emits_gate_up_rows(
    mock_distributed_env, monkeypatch, interleaved, block
):
    """At TP=1 the whole [gate; up] tensor is quantized, so 6-row halves need not fit 4-row blocks."""
    mock_mpu, _ = mock_distributed_env()
    _single_rank_expert_groups(mock_mpu)
    # MockModule is not a registered Megatron linear; the expert FC1 is column-parallel.
    monkeypatch.setattr(AutoMapping, "_detect_parallelism_type", lambda self, module: "column")
    mapping = FusedGatedExpertMapping(ROUTED, "hf.experts.gate_up_proj")
    config = _routed_config(2 if interleaved else None, num_moe_experts=1)
    module = MockModule(config, weight_shape=(12, 4))
    gate = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    logical = torch.cat((gate, gate + 100))
    stored = interleave_glu_tensor(logical, 2) if interleaved else logical

    result = mapping.megatron_to_hf_quant(stored, module, lambda _name: True, _fake_quant, block)

    data, scale = _fake_quant(logical, block)
    assert torch.equal(result["hf.experts.gate_up_proj"], data)
    assert torch.equal(result["hf.experts.gate_up_proj_scale_inv"], scale)


# --- refusals where rows cannot be reordered ---------------------------------------------------


@pytest.mark.parametrize("fused", [False, True])
def test_local_views_refuse_interleaved_rows(mock_distributed_env, fused):
    mock_distributed_env()
    mapping = (
        FusedGatedExpertMapping(ROUTED, "hf.experts.gate_up_proj")
        if fused
        else GatedMLPMapping(ROUTED, gate="hf.gate", up="hf.up")
    )
    module = MockModule(_routed_config(2), weight_shape=(12, 4))
    with pytest.raises(ValueError, match="interleaved GLU rows cannot be represented"):
        mapping.local_hf_params(
            torch.zeros(12, 4, dtype=torch.bfloat16),
            global_param_name=ROUTED,
            megatron_module=module,
        )
    owner = mapping._gated_mapping if fused else mapping
    with pytest.raises(ValueError, match="native MXFP8 export does not support interleaved"):
        mapping.local_mxfp8_params(
            torch.zeros(12, 4), torch.zeros(12, 1), global_param_name=ROUTED, megatron_module=module
        )
    assert owner._local_glu_interleave_size(module) == 2


def _quant_task(mapping, weight, module):
    return SimpleNamespace(
        global_param_name=mapping.megatron_param,
        mapping=mapping,
        megatron_module=module,
        param_weight=weight,
    )


def test_quantized_export_refuses_mappings_that_cannot_reorder_rows(mock_distributed_env):
    mock_distributed_env()
    module = MockModule(_routed_config(2), weight_shape=(12, 4))
    task = _quant_task(AutoMapping(ROUTED, "hf.gate_up_proj"), torch.zeros(12, 4), module)
    with pytest.raises(NotImplementedError, match="not implemented by AutoMapping"):
        quant_bridge._validate_interleaved_glu_quantized_export(
            [task], _routed_config(2), lambda _name: True
        )
    # Without interleaving, or for a gated mapping, nothing is refused.
    plain = MockModule(_routed_config(None), weight_shape=(12, 4))
    quant_bridge._validate_interleaved_glu_quantized_export(
        [_quant_task(AutoMapping(ROUTED, "hf.gate_up_proj"), torch.zeros(12, 4), plain)],
        _routed_config(None),
        lambda _name: True,
    )
    quant_bridge._validate_interleaved_glu_quantized_export(
        [_quant_task(GatedMLPMapping(ROUTED, gate="g", up="u"), torch.zeros(12, 4), module)],
        _routed_config(2),
        lambda _name: True,
    )


def test_quantized_export_fsdp_refusal_reaches_every_pp_rank(mock_distributed_env, monkeypatch):
    _, dist = mock_distributed_env(pp_size=2, pp_rank=1)
    # This rank does not own the parameter; the owning rank reports FSDP through the gather.
    mapping = GatedMLPMapping(ROUTED, gate="g", up="u")
    mapping.pp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    monkeypatch.setattr(quant_bridge, "get_pg_size", lambda group: group.size())
    owner_problem = "decoder...: does not support Megatron FSDP"
    monkeypatch.setattr(
        quant_bridge.torch.distributed,
        "all_gather_object",
        lambda output, local, group: output.__setitem__(slice(None), [owner_problem, local]),
    )
    with pytest.raises(NotImplementedError, match="does not support Megatron FSDP"):
        quant_bridge._validate_interleaved_glu_quantized_export(
            [_quant_task(mapping, None, None)], _routed_config(2), lambda _name: True
        )


def test_quantized_export_refuses_subclasses_that_change_the_hf_layout(mock_distributed_env):
    from megatron.bridge.models.inkling.inkling2.inkling2_bridge import (
        _InterleavedGatedExpertMapping,
    )

    mock_distributed_env()
    module = MockModule(_routed_config(2), weight_shape=(12, 4))
    # Inkling2 writes alternating gate and up rows but inherits the [gate; up] quantized export.
    mapping = _InterleavedGatedExpertMapping(ROUTED, "hf.experts.w13_weight")
    with pytest.raises(NotImplementedError, match="_InterleavedGatedExpertMapping"):
        quant_bridge._validate_interleaved_glu_quantized_export(
            [_quant_task(mapping, torch.zeros(12, 4), module)], _routed_config(2), lambda _: True
        )
    quant_bridge._validate_interleaved_glu_quantized_export(
        [_quant_task(FusedGatedExpertMapping(ROUTED, "hf.experts.gate_up_proj"), None, module)],
        _routed_config(2),
        lambda _: True,
    )


def test_quantized_export_refuses_plain_parameters_of_fsdp_modules(
    mock_distributed_env, monkeypatch
):
    from megatron.bridge.conversion import param_mapping

    mock_distributed_env()
    module = MockModule(_routed_config(2), weight_shape=(12, 4))
    # Megatron-FSDP v2 can hand out a plain compute parameter whose storage resharding releases.
    monkeypatch.setattr(param_mapping, "_module_uses_fsdp", lambda _module: True)
    task = _quant_task(GatedMLPMapping(ROUTED, gate="g", up="u"), torch.zeros(12, 4), module)
    with pytest.raises(NotImplementedError, match="does not support Megatron FSDP"):
        quant_bridge._validate_interleaved_glu_quantized_export(
            [task], _routed_config(2), lambda _: True
        )


# --- LoRA adapters ------------------------------------------------------------------------------


def _adapter_task(linear_out_mapping, linear_out, glu_interleave_size):
    from megatron.bridge.conversion.peft_bridge import AdapterWeightConversionTask

    def task(name, mapping, weight):
        return SimpleNamespace(
            param_name=name,
            global_param_name=name,
            mapping=mapping,
            megatron_module=None,
            param_weight=weight,
            vp_stage=0,
        )

    passthrough = SimpleNamespace(megatron_to_hf=lambda weight, _module: {"hf": weight})
    prefix = "decoder.layers.0.mlp.experts.linear_fc1"
    return AdapterWeightConversionTask(
        global_base_prefix=prefix,
        adapter_key=None,
        alpha=8,
        dim=4,
        linear_in_task=task(f"{prefix}.adapter.linear_in.weight", passthrough, torch.ones(4, 8)),
        linear_out_task=task(f"{prefix}.adapter.linear_out.weight", linear_out_mapping, linear_out),
        glu_interleave_size=glu_interleave_size,
    )


@pytest.mark.parametrize("interleaved", [True, False])
def test_lora_b_takes_the_exported_gate_up_row_order(interleaved):
    from megatron.bridge.conversion.peft_bridge import MegatronPeftBridge

    # 96 rows per projection in 32-row blocks: chunking the runtime rows in half would hand
    # gate row 32 the update of up row 0.
    gate, up = torch.randn(96, 4), torch.randn(96, 4)
    logical = torch.cat((gate, up))
    runtime = interleave_glu_tensor(logical, 32) if interleaved else logical
    passthrough = SimpleNamespace(megatron_to_hf=lambda weight, _module: {"hf": weight})
    task = _adapter_task(passthrough, runtime, 32 if interleaved else None)

    (materialized,) = MegatronPeftBridge().materialize_adapter_weights([task])
    exported_gate, exported_up = torch.chunk(materialized.linear_out_weight.weight, 2, dim=0)
    assert torch.equal(exported_gate, gate) and torch.equal(exported_up, up)


@pytest.mark.parametrize(
    "base_prefix, expected",
    [
        # Only FC1 adapters read the model config, so a model without one still builds the rest.
        ("decoder.layers.0.mixer.in_proj", None),
        ("decoder.layers.0.mlp.experts.linear_fc1", 32),
    ],
)
def test_adapter_tasks_read_the_glu_layout_only_for_fc1(monkeypatch, base_prefix, expected):
    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.conversion.param_mapping import AutoMapping
    from megatron.bridge.conversion.peft_bridge import MegatronPeftBridge
    from megatron.core import parallel_state

    # Grouped experts look up their base mapping under `weight0`.
    base_param = f"{base_prefix}.weight0" if expected is not None else f"{base_prefix}.weight"

    class Bridge(MegatronPeftBridge):
        def mapping_registry(self):
            return MegatronMappingRegistry(AutoMapping(base_param, "model.layer.weight"))

    model = torch.nn.Module()
    if expected is not None:
        model.config = _routed_config(expected)
    bridge = Bridge()
    adapter_info = (f"{base_prefix}.adapter", base_prefix, False, True, False, 8, 4, 1, 0)
    monkeypatch.setattr(
        bridge, "_megatron_global_adapters_info_all_pp_ranks", lambda _: [adapter_info]
    )
    # The adapter lives on another PP stage, so no local module is needed.
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)

    (task,) = bridge.build_adapter_conversion_tasks([model])[base_prefix]
    assert task.glu_interleave_size == expected


def test_lora_b_restores_gate_up_rows_within_each_tp_shard(mock_distributed_env):
    from megatron.bridge.conversion.param_mapping import ColumnParallelMapping
    from megatron.bridge.conversion.peft_bridge import MegatronPeftBridge

    mock_distributed_env(tp_size=2)
    mapping = ColumnParallelMapping(f"{DENSE[: -len('.weight')]}.adapter.linear_out.weight", "b")
    gate, up = torch.arange(32.0).reshape(8, 4), torch.arange(100.0, 132.0).reshape(8, 4)
    logical = [torch.cat((gate[:4], up[:4])), torch.cat((gate[4:], up[4:]))]
    gathered = torch.cat([interleave_glu_tensor(shard, 2) for shard in logical])
    # Like the base weight, each shard keeps [gate_i; up_i] for the TP-aware gate/up split.
    restored = MegatronPeftBridge._lora_b_to_gate_up_rows(gathered, 2, mapping)
    assert torch.equal(restored, torch.cat(logical))


def test_refit_combines_local_views_into_the_interleaved_layout():
    config = _routed_config(2)
    module = MockModule(config, weight_shape=(8, 4))
    mapping = GatedMLPMapping(ROUTED, gate="hf.gate", up="hf.up")
    task = WeightConversionTask(
        param_name=ROUTED,
        global_param_name=ROUTED,
        mapping=mapping,
        megatron_module=module,
        param_weight=module.weight,
    )
    gate, up = torch.arange(16).reshape(4, 4), torch.arange(100, 116).reshape(4, 4)
    combined = task.combine_local_hf_weights({"hf.gate": gate, "hf.up": up})
    assert torch.equal(combined, interleave_glu_tensor(torch.cat((gate, up)), 2))
    module.config = _routed_config(None)
    assert torch.equal(
        task.combine_local_hf_weights({"hf.gate": gate, "hf.up": up}), torch.cat((gate, up))
    )


@pytest.mark.parametrize("shape,row_dim", [((16, 3), 0), ((2, 16, 3), 1)])
def test_conversion_layout_matches_the_checkpoint_layout(shape, row_dim):
    # Megatron checkpoints convert FC1 rows with the same permutation, checked on GPU against
    # the interleaved kernels; HF conversion must produce the same rows.
    from megatron.training.ckpt.glu_checkpointing import _permute_glu_rows

    logical = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    physical = interleave_glu_tensor(logical, 2, row_dim=row_dim)
    assert torch.equal(physical, _permute_glu_rows(logical, 2, row_dim, interleave=True))
    assert torch.equal(
        deinterleave_glu_tensor(physical, 2, row_dim=row_dim),
        _permute_glu_rows(physical, 2, row_dim, interleave=False),
    )


def test_modelopt_export_pairs_gate_and_up_rows_with_their_scales(
    mock_distributed_env, monkeypatch
):
    """Calibrated per-row scales follow the same [gate; up] reordering as the exported weight."""
    from megatron.bridge.conversion import modelopt_utils

    mock_distributed_env()
    rows, size = 192, 32
    # A per-row scale state with a different scale on each interleaved block, as calibration
    # gives when the blocks differ in magnitude. ModelOpt selects and merges such states by row.
    scales = torch.arange(rows // size, dtype=torch.float32).repeat_interleave(size) + 1
    monkeypatch.setattr(modelopt_utils, "_gather_source_states", lambda source, *_: [source])
    monkeypatch.setattr(modelopt_utils, "_select_state", lambda state, dim, idx: state[idx])
    monkeypatch.setattr(modelopt_utils, "_merge_states", lambda states, dim: torch.cat(states, dim))
    task = SimpleNamespace(
        mapping=GatedMLPMapping(ROUTED, gate="hf.gate", up="hf.up"), global_param_name=ROUTED
    )

    for interleave in (size, None):
        source = modelopt_utils._SourceState(
            scales, (rows, 128), "gated", glu_interleave_size=interleave
        )
        exported = modelopt_utils._transform_source_state(task, source)
        logical = deinterleave_glu_tensor(scales, size) if interleave else scales
        assert torch.equal(exported["hf.gate"], logical[: rows // 2])
        assert torch.equal(exported["hf.up"], logical[rows // 2 :])


@pytest.mark.parametrize("remote_pp", [False, True])
def test_raw_fp8_detection_rejects_interleaved_glu_rows(monkeypatch, remote_pp):
    # -2 already marks Megatron-FSDP v2, so interleaved GLU needs its own marker and message.
    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.conversion.model_bridge import MegatronModelBridge

    class _Bridge(MegatronModelBridge):
        def mapping_registry(self):
            return MegatronMappingRegistry()

    model = torch.nn.Linear(2, 2, bias=False)
    model.glu_interleave_size = 32
    path = "megatron.bridge.conversion.model_bridge"
    monkeypatch.setattr(f"{path}._megatron_local_name_to_global", lambda *args: DENSE)
    monkeypatch.setattr(f"{path}.detect_fp8_export_layout", lambda *args, **kwargs: object())
    monkeypatch.setattr(f"{path}.get_pg_size", lambda group: 2)

    def gather(layouts, local, **kwargs):
        assert local == ({} if remote_pp else {DENSE: -3})
        layouts[:] = [{DENSE: -3}, {}]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="raw FP8 export does not support interleaved GLU rows"):
        _Bridge()._detect_fp8_params(
            [] if remote_pp else [model],
            SimpleNamespace(gated_linear_unit=True),
            [DENSE],
            None,
            "rowwise_scale_inv",
        )
