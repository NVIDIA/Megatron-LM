# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import inspect
from contextlib import nullcontext

import pytest
import torch

from megatron.core.extensions import transformer_engine as te_ext
from megatron.core.fp4_utils import validate_grouped_nvfp4_primary_weight
from megatron.core.fp8_utils import is_grouped_tensor
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig
from megatron.core.transformer.transformer_config import TransformerConfig

pytestmark = pytest.mark.skipif(
    not te_ext.HAVE_TE or not te_ext.is_te_min_version("1.9.0.dev0"),
    reason="TE GroupedLinear is only supported in TE 1.9.0.dev0 and later.",
)


@pytest.mark.skipif(not te_ext.is_te_min_version("2.14.0"), reason="TE grouped weights required")
@pytest.mark.parametrize(
    "global_recipe,primary,override,reject",
    [
        ("nvfp4", True, None, True),
        ("nvfp4", True, {}, False),
        ("nvfp4", True, {"fp8_quantization_recipe": "mxfp8", "fp8_param": True}, False),
        ("mxfp8", True, {"fp4_quantization_recipe": "nvfp4", "fp4_param": True}, True),
        ("nvfp4", True, {"inherit_model_init_context": True}, True),
        ("nvfp4", False, {"inherit_model_init_context": True}, False),
        (
            "nvfp4",
            False,
            {
                "fp4_quantization_recipe": "nvfp4",
                "fp4_param": True,
                "param_storage_follows_model_init": True,
            },
            False,
        ),
        ("nvfp4", True, {"fp4_quantization_recipe": "nvfp4", "fp4_param": False}, False),
    ],
)
def test_grouped_nvfp4_guard_uses_effective_primary_storage(
    monkeypatch, global_recipe, primary, override, reject
):
    """Resolve real TE init contexts and reject before allocating unsupported storage."""
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling

    class AllocationReached(Exception):
        pass

    def stop_before_allocation(self, *args, **kwargs):
        raise AllocationReached

    # The sentinel ensures this tests the MCore guard, not a later TE allocation failure.
    monkeypatch.setattr(
        te_ext,
        "_TE_GROUPED_LINEAR_INIT_PARAMS",
        set(inspect.signature(te_ext.te.pytorch.GroupedLinear.__init__).parameters),
        raising=False,
    )
    monkeypatch.setattr(te_ext.te.pytorch.GroupedLinear, "__init__", stop_before_allocation)
    recipe = RecipeConfig(
        [] if override is None else [GlobMatcher("*experts*", "experts")],
        {
            "experts": {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": override,
            }
        },
    )
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_grouped_gemm=True,
        moe_single_grouped_weight=True,
        moe_use_grouped_tensor=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        quant_recipe=recipe,
    )
    init_recipe = NVFP4BlockScaling() if global_recipe == "nvfp4" else MXFP8BlockScaling()
    expected = (
        pytest.raises(ValueError, match=r"experts.fc1.weight: NVFP4 primary weights")
        if reject
        else pytest.raises(AllocationReached)
    )
    with te_ext.fp8_model_init(enabled=primary, recipe=init_recipe), expected:
        te_ext.TEGroupedLinear(
            2,
            128,
            128,
            parallel_mode=None,
            config=config,
            init_method=torch.nn.init.zeros_,
            bias=False,
            skip_bias_add=False,
            is_expert=True,
            pg_collection=ProcessGroupCollection(expt_tp=None, expt_gtp_remat=None),
            name="experts.fc1",
        )


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not te_ext.is_te_min_version("2.14.0"), reason="TE grouped weights required")
@pytest.mark.parametrize(
    "recipe_name,grouped", [("nvfp4", True), ("nvfp4", False), ("mxfp8", True), ("bf16", True)]
)
def test_grouped_nvfp4_guard_checks_actual_primary_tensor(monkeypatch, recipe_name, grouped):
    """External TE parameters are checked without relying on MCore config flags."""
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Quantized grouped storage requires Blackwell")
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")
    recipe = MXFP8BlockScaling() if recipe_name == "mxfp8" else NVFP4BlockScaling()
    with te_ext.fp8_model_init(enabled=recipe_name != "bf16", recipe=recipe):
        module = te_ext.te.pytorch.GroupedLinear(
            2,
            128,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            device="cuda",
            single_grouped_weight=grouped,
            use_grouped_tensor=True,
        )
    assert module.single_grouped_weight == grouped
    assert all(is_grouped_tensor(param) == grouped for param in module.parameters())
    expected = (
        pytest.raises(ValueError, match=r"external.experts.weight: NVFP4 primary weights")
        if grouped and recipe_name == "nvfp4"
        else nullcontext()
    )
    with expected:
        for param in module.parameters():
            validate_grouped_nvfp4_primary_weight(param, param_name="external.experts.weight")


class _FakeGroupedCheckpointTensor:
    def __init__(self, members, quantized_tensors=None):
        self._members = members
        self.quantized_tensors = quantized_tensors

    def split_into_quantized_tensors(self):
        return self._members


def _grouped_linear_stub(
    num_gemms, *, use_bias=False, single_grouped_weight=False, single_grouped_bias=False
):
    module = te_ext.TEGroupedLinear.__new__(te_ext.TEGroupedLinear)
    module.num_gemms = num_gemms
    module.use_bias = use_bias
    module.single_grouped_weight = single_grouped_weight
    module.single_grouped_bias = single_grouped_bias
    return module


def _empty_load_args():
    """Standard load_state_dict pre-hook trailing arguments."""
    return {}, True, [], [], []


@pytest.mark.parametrize(("parallel_mode", "partition_dim"), (("column", 0), ("row", 1)))
def test_expert_parameter_attributes_use_expert_topology(parallel_mode, partition_dim):
    module = torch.nn.Module()
    module.register_parameter("weight0", torch.nn.Parameter(torch.empty(4, 4)))
    module.register_parameter("bias0", torch.nn.Parameter(torch.empty(4)))

    te_ext._set_expert_parameter_attributes(
        module, parallel_mode=parallel_mode, use_expert_pgs=True
    )

    assert module.weight0.allreduce is False
    assert module.weight0.tensor_model_parallel is True
    assert module.weight0.partition_dim == partition_dim
    assert module.bias0.allreduce is False
    assert module.bias0.tensor_model_parallel is (parallel_mode == "column")


@pytest.mark.parametrize(
    ("name", "is_partitioned"),
    (
        ("weight", True),
        ("weight12", True),
        ("bias", True),
        ("bias12", True),
        ("weight_scale", False),
        ("bias_extra", False),
    ),
)
def test_expert_parameter_attributes_match_parameter_names(name, is_partitioned):
    module = torch.nn.Module()
    module.register_parameter(name, torch.nn.Parameter(torch.empty(4)))

    te_ext._set_expert_parameter_attributes(module, parallel_mode="column", use_expert_pgs=True)

    param = module.get_parameter(name)
    assert getattr(param, "tensor_model_parallel", False) is is_partitioned


def test_split_empty_extra_state_for_stateless_recipe():
    module = _grouped_linear_stub(num_gemms=2)
    module.fp8_meta = {"fp8_checkpoint": True}
    module.fp8 = False
    module.fp8_calibration = False

    states = module._split_extra_state(torch.empty(0, dtype=torch.uint8))

    assert len(states) == 2
    assert all(state.dtype == torch.uint8 and state.numel() == 0 for state in states)


def test_split_grouped_checkpoint_tensor_uses_quantized_members():
    module = _grouped_linear_stub(num_gemms=2)
    members = [torch.tensor([1, 2]), torch.tensor([3, 4])]
    tensor = _FakeGroupedCheckpointTensor(members)

    splits = module._split_grouped_checkpoint_tensor(tensor, "weight")

    assert len(splits) == len(members)
    assert all(split is member for split, member in zip(splits, members))


def test_split_grouped_checkpoint_tensor_unbinds_grouped_first_dim():
    module = _grouped_linear_stub(num_gemms=3)
    tensor = torch.arange(12).view(3, 4)

    splits = module._split_grouped_checkpoint_tensor(tensor, "weight")

    assert len(splits) == 3
    for gemm_idx, split in enumerate(splits):
        torch.testing.assert_close(split, tensor[gemm_idx])


def test_split_grouped_checkpoint_tensor_chunks_packed_first_dim():
    module = _grouped_linear_stub(num_gemms=3)
    tensor = torch.arange(18).view(6, 3)

    splits = module._split_grouped_checkpoint_tensor(tensor, "weight")

    assert len(splits) == 3
    for split, expected in zip(splits, torch.chunk(tensor, 3, dim=0)):
        torch.testing.assert_close(split, expected)


def test_split_grouped_checkpoint_tensor_rejects_bad_group_count():
    module = _grouped_linear_stub(num_gemms=3)
    tensor = _FakeGroupedCheckpointTensor([torch.tensor([1]), torch.tensor([2])])

    with pytest.raises(RuntimeError, match="has 2 groups, expected 3"):
        module._split_grouped_checkpoint_tensor(tensor, "weight")


def test_split_grouped_checkpoint_tensor_rejects_unsplittable_first_dim():
    module = _grouped_linear_stub(num_gemms=3)
    tensor = torch.arange(8).view(4, 2)

    with pytest.raises(RuntimeError, match="Cannot split checkpoint tensor"):
        module._split_grouped_checkpoint_tensor(tensor, "weight")


def test_split_grouped_checkpoint_tensor_rejects_zero_dim():
    module = _grouped_linear_stub(num_gemms=2)
    tensor = torch.tensor(7)

    with pytest.raises(RuntimeError, match="Cannot split checkpoint tensor"):
        module._split_grouped_checkpoint_tensor(tensor, "weight")


def test_normalize_grouped_parameter_keys_indexed_to_grouped_weight_only():
    module = _grouped_linear_stub(num_gemms=3, use_bias=False, single_grouped_weight=True)
    indexed = [torch.tensor([float(i), float(i) + 0.5]) for i in range(3)]
    state_dict = {f"layer.weight{i}": indexed[i] for i in range(3)}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert set(state_dict.keys()) == {"layer.weight"}
    torch.testing.assert_close(state_dict["layer.weight"], torch.stack(indexed, dim=0))


def test_normalize_grouped_parameter_keys_indexed_to_grouped_with_bias():
    module = _grouped_linear_stub(
        num_gemms=2, use_bias=True, single_grouped_weight=True, single_grouped_bias=True
    )
    weights = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    biases = [torch.tensor([10.0]), torch.tensor([20.0])]
    state_dict = {
        "layer.weight0": weights[0],
        "layer.weight1": weights[1],
        "layer.bias0": biases[0],
        "layer.bias1": biases[1],
    }

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert set(state_dict.keys()) == {"layer.weight", "layer.bias"}
    torch.testing.assert_close(state_dict["layer.weight"], torch.stack(weights, dim=0))
    torch.testing.assert_close(state_dict["layer.bias"], torch.stack(biases, dim=0))


def test_normalize_grouped_parameter_keys_grouped_to_indexed_weight_only():
    module = _grouped_linear_stub(num_gemms=3, use_bias=False, single_grouped_weight=False)
    grouped = torch.arange(9, dtype=torch.float32).view(3, 3)
    state_dict = {"layer.weight": grouped}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert set(state_dict.keys()) == {"layer.weight0", "layer.weight1", "layer.weight2"}
    for i in range(3):
        torch.testing.assert_close(state_dict[f"layer.weight{i}"], grouped[i])


def test_normalize_grouped_parameter_keys_grouped_to_indexed_with_bias():
    module = _grouped_linear_stub(num_gemms=2, use_bias=True, single_grouped_weight=False)
    grouped_weight = torch.arange(8, dtype=torch.float32).view(2, 4)
    grouped_bias = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    state_dict = {"layer.weight": grouped_weight, "layer.bias": grouped_bias}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert set(state_dict.keys()) == {
        "layer.weight0",
        "layer.weight1",
        "layer.bias0",
        "layer.bias1",
    }
    torch.testing.assert_close(state_dict["layer.weight0"], grouped_weight[0])
    torch.testing.assert_close(state_dict["layer.weight1"], grouped_weight[1])
    torch.testing.assert_close(state_dict["layer.bias0"], grouped_bias[0])
    torch.testing.assert_close(state_dict["layer.bias1"], grouped_bias[1])


def test_normalize_grouped_parameter_keys_skips_bias_when_use_bias_false():
    module = _grouped_linear_stub(num_gemms=2, use_bias=False, single_grouped_weight=True)
    state_dict = {
        "layer.weight0": torch.zeros(2),
        "layer.weight1": torch.ones(2),
        "layer.bias0": torch.tensor([99.0]),
        "layer.bias1": torch.tensor([42.0]),
    }

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert "layer.weight" in state_dict
    assert state_dict["layer.bias0"].item() == 99.0
    assert state_dict["layer.bias1"].item() == 42.0


def test_normalize_grouped_parameter_keys_returns_when_target_layout_already_present():
    # single_grouped_weight=True and grouped key already present → no-op
    module = _grouped_linear_stub(num_gemms=2, use_bias=False, single_grouped_weight=True)
    grouped = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    state_dict = {"layer.weight": grouped, "layer.weight0": torch.zeros(2)}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    torch.testing.assert_close(state_dict["layer.weight"], grouped)
    torch.testing.assert_close(state_dict["layer.weight0"], torch.zeros(2))

    # single_grouped_weight=False and any indexed key present → no-op
    module = _grouped_linear_stub(num_gemms=2, use_bias=False, single_grouped_weight=False)
    grouped = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    state_dict = {"layer.weight": grouped, "layer.weight0": torch.tensor([99.0])}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    torch.testing.assert_close(state_dict["layer.weight"], grouped)
    torch.testing.assert_close(state_dict["layer.weight0"], torch.tensor([99.0]))


def test_normalize_grouped_parameter_keys_returns_when_indexed_set_incomplete():
    # single_grouped_weight=True needs ALL indexed keys to fold; partial → no-op
    module = _grouped_linear_stub(num_gemms=3, use_bias=False, single_grouped_weight=True)
    state_dict = {"layer.weight0": torch.zeros(2), "layer.weight2": torch.ones(2)}

    module._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert "layer.weight" not in state_dict
    assert set(state_dict.keys()) == {"layer.weight0", "layer.weight2"}


def test_normalize_grouped_parameter_keys_round_trips_via_chained_hooks():
    """Save in one layout, load in the other, then back: tensors survive intact."""
    members = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0])]

    # Start from indexed checkpoint, target a single-grouped model.
    state_dict = {f"layer.weight{i}": members[i] for i in range(2)}
    folder = _grouped_linear_stub(num_gemms=2, use_bias=False, single_grouped_weight=True)
    folder._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    grouped = state_dict["layer.weight"]
    torch.testing.assert_close(grouped, torch.stack(members, dim=0))

    # Now use that grouped checkpoint with an indexed model.
    splitter = _grouped_linear_stub(num_gemms=2, use_bias=False, single_grouped_weight=False)
    splitter._normalize_grouped_parameter_keys(state_dict, "layer.", *_empty_load_args())

    assert set(state_dict.keys()) == {"layer.weight0", "layer.weight1"}
    for i in range(2):
        torch.testing.assert_close(state_dict[f"layer.weight{i}"], members[i])
