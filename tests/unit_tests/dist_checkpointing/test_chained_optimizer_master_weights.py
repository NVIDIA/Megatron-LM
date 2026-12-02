# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checkpoint round-trips for chained BF16 and native FP32 parameters."""

import io

import pytest
import torch

from megatron.core.dist_checkpointing import LocalNonpersistentObject, ShardedTensor, load, save
from megatron.core.optimizer import ChainedOptimizer, OptimizerConfig
from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _make_chain(first_child_dtypes, initial_value):
    config = OptimizerConfig(optimizer="sgd", lr=0.1, bf16=True)
    model = torch.nn.ParameterDict()
    children = []

    def init_momentum(optimizer, _config):
        for group in optimizer.param_groups:
            for param in group["params"]:
                optimizer.state[param].setdefault("momentum_buffer", torch.zeros_like(param))

    for child_idx, dtypes in enumerate((first_child_dtypes, (torch.bfloat16,))):
        groups = []
        for group_idx, dtype in enumerate(dtypes):
            param = torch.nn.Parameter(
                torch.full((2, 2), initial_value, device="cuda", dtype=dtype)
            )
            model[f"child_{child_idx}_group_{group_idx}"] = param
            # Vary an identifying field so checkpoint matching can distinguish groups.
            groups.append({"params": [param], "wd_mult": float(group_idx)})
        children.append(
            Float16OptimizerWithFloat16Params(
                torch.optim.SGD(groups, lr=config.lr, momentum=0.9), config, None, init_momentum
            )
        )
    return model, ChainedOptimizer(children)


def _step_optimizer(optimizer, gradient_offset):
    for idx, param in enumerate(optimizer.get_parameters()):
        param.grad = torch.full_like(param, idx + gradient_offset)
    # Step the FP32 optimizer parameters and sync their rounded BF16 model copies.
    for child in optimizer.chained_optimizers:
        child.step_with_ready_grads()


def _model_state(model, use_factory):
    state = {
        name: ShardedTensor.from_rank_offsets(name, param, replica_id=Utils.rank)
        for name, param in model.named_parameters()
    }
    if use_factory:
        key = "child_0_group_1"
        state[key] = apply_swiglu_sharded_factory(state[key], ())
    return state


def _checkpoint_optimizer_state(optimizer, model_state, checkpoint_format):
    state = optimizer.sharded_state_dict(model_state)
    if checkpoint_format == "current":
        return state

    # Recreate the old save templates but keep the tensor keys and factory payloads.
    for child in state.values():
        groups = child.pop("fp32_from_fp16_params_by_group")
        if checkpoint_format == "legacy_list":
            groups = [
                value.unwrap() if isinstance(value, LocalNonpersistentObject) else value
                for value in groups.values()
            ]
        child["fp32_from_fp16_params"] = groups
    return state


@pytest.mark.parametrize("checkpoint_format", ["current", "legacy_list", "legacy_layerwise"])
@pytest.mark.parametrize(
    "first_child_dtypes,use_factory",
    [
        pytest.param((torch.bfloat16, torch.bfloat16), False, id="all-bf16"),
        pytest.param(
            (torch.float32, torch.bfloat16), False, id="native-fp32-before-one-bf16-group"
        ),
        pytest.param(
            (torch.float32, torch.bfloat16, torch.bfloat16),
            False,
            id="native-fp32-before-two-bf16-groups",
        ),
        pytest.param((torch.float32, torch.bfloat16), True, id="native-fp32-before-swiglu-factory"),
        pytest.param((torch.float32, torch.float32), False, id="child-with-no-masters"),
    ],
)
def test_chained_optimizer_distributed_round_trip(
    tmp_path_dist_ckpt, first_child_dtypes, use_factory, checkpoint_format
):
    Utils.initialize_model_parallel(1, 1)
    try:
        source_model, source = _make_chain(first_child_dtypes, initial_value=2.0)
        _step_optimizer(source, gradient_offset=1.0)

        dest_model, dest = _make_chain(first_child_dtypes, initial_value=-1.0)
        with TempNamedDir(tmp_path_dist_ckpt / "chained_master_weights", sync=True) as ckpt:
            source_state = _model_state(source_model, use_factory)
            optimizer_state = _checkpoint_optimizer_state(source, source_state, checkpoint_format)
            save({"model": source_state, "optimizer": optimizer_state}, ckpt)
            dest_state = _model_state(dest_model, use_factory)
            restored = load(
                {
                    "model": dest_state,
                    "optimizer": dest.sharded_state_dict(dest_state, is_loading=True),
                },
                ckpt,
            )
            # Assert the group index, not just successful load: missing groups can be
            # masked by torch_dist filling ordinary master tensors in place.
            groups = restored["optimizer"][0]["fp32_from_fp16_params_by_group"]
            assert {idx: len(params) for idx, params in groups.items()} == {
                idx: int(dtype == torch.bfloat16) for idx, dtype in enumerate(first_child_dtypes)
            }
            if checkpoint_format == "legacy_list" and torch.float32 in first_child_dtypes:
                assert restored["optimizer"][0]["fp32_from_fp16_params"] == [
                    [] for dtype in first_child_dtypes if dtype == torch.float32
                ]
            dest_model.load_state_dict(restored["model"])
            dest.load_state_dict(restored["optimizer"])

        for param, expected in zip(dest.get_parameters(), source.get_parameters(), strict=True):
            # Checking model weights or momentum alone would miss skipped FP32 master copies.
            torch.testing.assert_close(param, expected, rtol=0, atol=0)
        for expected_child, child in zip(
            source.chained_optimizers, dest.chained_optimizers, strict=True
        ):
            for expected, actual in zip(
                expected_child.get_parameters(), child.get_parameters(), strict=True
            ):
                torch.testing.assert_close(
                    child.optimizer.state[actual]["momentum_buffer"],
                    expected_child.optimizer.state[expected]["momentum_buffer"],
                    rtol=0,
                    atol=0,
                )

        # Replay the next step; a complete resume must match uninterrupted training.
        _step_optimizer(source, gradient_offset=0.5)
        _step_optimizer(dest, gradient_offset=0.5)
        for actual, expected in zip(dest.get_parameters(), source.get_parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name, expected in source_model.items():
            torch.testing.assert_close(dest_model[name], expected, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("missing_master_group", [False, True])
def test_plain_checkpoint_drops_trailing_native_fp32_group(missing_master_group):
    """Legacy lists may have unused trailing groups, but not omit a current group."""
    Utils.initialize_model_parallel(1, 1)
    try:
        source_model, source = _make_chain((torch.bfloat16, torch.float32), initial_value=2.0)
        dest_model, dest = _make_chain((torch.bfloat16,), initial_value=-1.0)
        _step_optimizer(source, gradient_offset=1.0)

        source_child = source.chained_optimizers[0]
        dest_child = dest.chained_optimizers[0]
        with io.BytesIO() as checkpoint:
            torch.save(source_child.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored = torch.load(checkpoint, weights_only=True)

        key = "child_0_group_0"
        with torch.no_grad():
            dest_model[key].copy_(source_model[key])
        if missing_master_group:
            restored["fp32_from_fp16_params"] = []
            with pytest.raises(ValueError, match="Checkpoint has fewer FP32 master groups"):
                dest_child.load_state_dict(restored)
            return

        dest_child.load_state_dict(restored)
        source_master = source_model[key].main_param
        dest_master = dest_model[key].main_param
        torch.testing.assert_close(dest_master, source_master, rtol=0, atol=0)
        torch.testing.assert_close(
            dest_child.optimizer.state[dest_master]["momentum_buffer"],
            source_child.optimizer.state[source_master]["momentum_buffer"],
            rtol=0,
            atol=0,
        )
        _step_optimizer(source, gradient_offset=0.5)
        _step_optimizer(dest, gradient_offset=0.5)
        torch.testing.assert_close(dest_master, source_master, rtol=0, atol=0)
        torch.testing.assert_close(dest_model[key], source_model[key], rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
