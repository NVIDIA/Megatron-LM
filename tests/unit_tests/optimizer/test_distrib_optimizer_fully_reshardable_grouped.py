# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The fully_reshardable distributed-optimizer state of a grouped parameter (one parameter that
holds the weights of every GEMM of a grouped linear) is saved under each GEMM's checkpoint tensor,
as with one parameter per GEMM, and loads into either layout with each GEMM's own state."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

EXPERTS = 4
ROWS, COLUMNS = 3, 2
DENSE = 5
STATES = ("param", "exp_avg", "exp_avg_sq")
EXPERT_KEY = "decoder.layers.0.mlp.experts.linear_fc1.weight"


def _expert_params(layout: str) -> list[torch.nn.Parameter]:
    if layout == "per_gemm":
        return [torch.nn.Parameter(torch.zeros(ROWS, COLUMNS)) for _ in range(EXPERTS)]
    if layout == "stacked":
        return [torch.nn.Parameter(torch.zeros(EXPERTS, ROWS, COLUMNS))]
    grouped_tensor = pytest.importorskip("transformer_engine.pytorch.tensor.grouped_tensor")
    weight = grouped_tensor.GroupedTensor.make_grouped_tensor_with_shapes(
        num_tensors=EXPERTS,
        shapes=[(ROWS, COLUMNS)] * EXPERTS,
        quantizer=None,
        device="cpu",
        dtype=torch.float32,
    )
    return [torch.nn.Parameter(weight)]


def _gemm_tensors(layout: str, experts: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    """Each GEMM's weight as TEGroupedLinear._split_grouped_checkpoint_tensor hands it to the
    checkpoint."""
    if layout == "per_gemm":
        return experts
    if layout == "stacked":
        return list(experts[0].unbind(0))
    return list(experts[0].quantized_tensors)


class _Layout:
    """A dense parameter and the expert weights of one grouped linear in a gradient buffer of one
    bucket, in Megatron's order (the last parameter first), with a distributed optimizer that
    records the states it loads."""

    def __init__(self, layout: str):
        dense = torch.nn.Parameter(torch.zeros(DENSE))
        experts = _expert_params(layout)
        self.params = [dense, *experts]
        self.model_state = {
            "dense": ShardedTensor.from_rank_offsets("decoder.dense", dense, replica_id=(0, 0, 0))
        }
        for expert, weight in enumerate(_gemm_tensors(layout, experts)):
            self.model_state[f"weight{expert}"] = ShardedTensor.from_rank_offsets(
                EXPERT_KEY, weight, (0, expert, EXPERTS), replica_id=(0, 0, 0), prepend_axis_num=1
            )
        index_map, start = {}, 0
        for param in reversed(self.params):
            index_map[param] = (start, start + param.numel(), 0)
            start += param.numel()
        self.numel = start
        self.loaded = {}
        optimizer = object.__new__(DistributedOptimizer)
        optimizer.buffers = [SimpleNamespace(param_index_map=index_map, buckets=[])]
        optimizer.gbuf_ranges = [
            {
                torch.float32: [
                    {
                        "param_map": {
                            param: {"param": SimpleNamespace(start=0, end=param.numel())}
                            for param in self.params
                        }
                    }
                ]
            }
        ]
        optimizer.optimizer = None
        optimizer._set_main_param_and_optimizer_states = self.loaded.__setitem__
        self.optimizer = optimizer

    def sharded_state(self, state=None) -> dict:
        """The fully_reshardable sharded state of the flat buffer state `state`, or the template
        a load fills when `state` is None."""

        def dp_zero(use_gloo_comm, empty_data, return_on_all_ranks):
            flat = {key: torch.empty(self.numel) for key in STATES} if empty_data else state
            return {0: {torch.float32: dict(flat)}}

        self.optimizer.get_parameter_state_dp_zero = dp_zero
        return self.optimizer.sharded_param_state_fully_reshardable(
            self.model_state, is_loading=state is None, metadata={}
        )

    def flat_state(self, dense: dict, experts: dict) -> dict:
        """The buffer's flat state from the state of the dense parameter and of each expert."""
        flat = {}
        for key in STATES:
            buffer = torch.empty(self.numel)
            values = [dense[key]]
            values += [experts[key]] if len(self.params) == 2 else list(experts[key].unbind(0))
            for param, value in zip(self.params, values):
                start, end, _ = self.optimizer.buffers[0].param_index_map[param]
                buffer[start:end] = value.flatten()
            flat[key] = buffer
        return flat

    def loaded_expert_state(self, key: str) -> list[torch.Tensor]:
        experts = self.params[1:]
        if len(experts) == 1:
            return list(self.loaded[experts[0]][key].reshape(EXPERTS, ROWS, COLUMNS).unbind(0))
        return [self.loaded[param][key].reshape(ROWS, COLUMNS) for param in experts]


def _saved_tensors(sharded_state: dict) -> dict:
    """The checkpoint a save writes: each tensor by key and global offset."""
    return {(sh.key, sh.global_offset): sh.data for sh in nested_values(sharded_state)}


def _load(template: dict, saved: dict):
    """What dist_checkpointing.load returns for `template` from the checkpoint `saved`."""
    if isinstance(template, dict):
        return {key: _load(value, saved) for key, value in template.items()}
    if isinstance(template, list):
        return [_load(value, saved) for value in template]
    return saved[(template.key, template.global_offset)].clone()


def _states():
    generator = torch.Generator().manual_seed(0)
    dense = {key: torch.randn(DENSE, generator=generator) for key in STATES}
    experts = {key: torch.randn(EXPERTS, ROWS, COLUMNS, generator=generator) for key in STATES}
    return dense, experts


@pytest.mark.parametrize("layout", ["stacked", "grouped_tensor"])
def test_grouped_param_saves_the_checkpoint_of_per_gemm_params(layout):
    dense, experts = _states()
    grouped = _Layout(layout)
    per_gemm = _Layout("per_gemm")

    saved = _saved_tensors(grouped.sharded_state(grouped.flat_state(dense, experts)))
    expected = _saved_tensors(per_gemm.sharded_state(per_gemm.flat_state(dense, experts)))

    assert saved.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(saved[key], tensor), key


@pytest.mark.parametrize(
    "saved_layout, loaded_layout",
    [
        ("stacked", "per_gemm"),
        ("per_gemm", "stacked"),
        ("stacked", "stacked"),
        ("grouped_tensor", "per_gemm"),
        ("per_gemm", "grouped_tensor"),
    ],
)
def test_grouped_param_state_loads_into_either_layout(saved_layout, loaded_layout):
    dense, experts = _states()
    saving = _Layout(saved_layout)
    saved = _saved_tensors(saving.sharded_state(saving.flat_state(dense, experts)))

    loading = _Layout(loaded_layout)
    loading.optimizer.load_parameter_state_from_fully_reshardable(
        _load(loading.sharded_state(), saved)
    )

    for key in STATES:
        assert torch.equal(loading.loaded[loading.params[0]][key], dense[key]), key
        for expert, value in enumerate(loading.loaded_expert_state(key)):
            assert torch.equal(value, experts[key][expert]), f"{key} of expert {expert}"


def test_param_without_checkpoint_tensor_still_raises():
    layout = _Layout("stacked")
    # Only the first GEMM's tensor is in the checkpoint: the parameter does not match.
    for expert in range(1, EXPERTS):
        del layout.model_state[f"weight{expert}"]
    dense, experts = _states()
    with pytest.raises(ValueError, match="not in model_sharded_state_dict"):
        layout.sharded_state(layout.flat_state(dense, experts))
