# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint GLU layout contracts, including optimizer-state ownership."""

from argparse import Namespace
from copy import deepcopy

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.training.ckpt.glu_checkpointing import (
    prepare_glu_checkpoint_for_load,
    prepare_glu_checkpoint_for_save,
    validate_glu_checkpoint_backend,
    validate_glu_dense_rows,
    validate_glu_optimizer_layout,
)

pytestmark = pytest.mark.launch_on_gb200

ROUTED = "decoder.layers.0.mlp.experts.linear_fc1."
SHARED = "decoder.layers.0.mlp.shared_experts.linear_fc1."


def _args(routed=None, shared=None, tp=1, etp=1):
    return Namespace(
        swiglu=True,
        moe_mlp_glu_interleave_size=routed,
        moe_shared_expert_glu_interleave_size=shared,
        use_grouped_gemm_for_shared_expert=shared is not None,
        tensor_model_parallel_size=tp,
        expert_tensor_parallel_size=etp,
        ckpt_format="torch_dist",
    )


def _interleaved(tensor, size, axis=0):
    """Reference layout: alternate complete gate and up channel blocks."""
    gate, up = tensor.chunk(2, dim=axis)
    blocks = [
        block
        for pair in zip(gate.split(size, dim=axis), up.split(size, dim=axis))
        for block in pair
    ]
    return torch.cat(blocks, dim=axis)


def _canonical(shape):
    return torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)


def _fc1_state(weights, biases, single_weight, single_bias):
    """Store weights and biases independently as grouped or per-expert tensors."""
    state = {}
    for name, tensors, single in (
        ("weight", weights, single_weight),
        ("bias", biases, single_bias),
    ):
        if single:
            state[ROUTED + name] = tensors
        else:
            state.update(
                {ROUTED + f"{name}{expert}": tensor for expert, tensor in enumerate(tensors)}
            )
    return state


def _expert_fc1(state, expert, single_weight, single_bias):
    weight = (
        state[ROUTED + "weight"][expert] if single_weight else state[ROUTED + f"weight{expert}"]
    )
    bias = state[ROUTED + "bias"][expert] if single_bias else state[ROUTED + f"bias{expert}"]
    return weight, bias


@pytest.mark.parametrize("size", [2, 32])
@pytest.mark.parametrize("single_weight", [False, True])
@pytest.mark.parametrize("single_bias", [False, True])
def test_loaded_fc1_preserves_complete_swiglu_mlp_output(size, single_weight, single_bias):
    """The checkpoint conversion must preserve FC1 activation and FC2 semantics."""
    experts, hidden = 3, 3
    intermediate = 2 * size
    fc1 = torch.linspace(-1, 1, experts * 2 * intermediate * hidden).reshape(
        experts, 2 * intermediate, hidden
    )
    bias = torch.linspace(0.1, 0.7, experts * 2 * intermediate).reshape(experts, -1)
    fc2 = torch.linspace(-0.5, 0.8, hidden * intermediate).reshape(hidden, intermediate)
    inputs = torch.linspace(-0.7, 0.9, experts * 5 * hidden).reshape(experts, 5, hidden)
    loaded = prepare_glu_checkpoint_for_load(
        {"model": _fc1_state(fc1, bias, single_weight, single_bias)}, _args(routed=size)
    )

    for expert in range(experts):
        gate, up = torch.nn.functional.linear(inputs[expert], fc1[expert], bias[expert]).chunk(
            2, dim=-1
        )
        expected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, fc2)
        loaded_weight, loaded_bias = _expert_fc1(
            loaded["model"], expert, single_weight, single_bias
        )
        projected = torch.nn.functional.linear(inputs[expert], loaded_weight, loaded_bias)
        blocks = projected.reshape(inputs.shape[1], intermediate // size, 2, size)
        actual_gate = blocks[:, :, 0, :].flatten(1)
        actual_up = blocks[:, :, 1, :].flatten(1)
        actual = torch.nn.functional.linear(torch.nn.functional.silu(actual_gate) * actual_up, fc2)

        # Reordered GEMM rows can change bias-add rounding by an FP32 ulp.
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("single_weight", [False, True])
@pytest.mark.parametrize("single_bias", [False, True])
def test_weight_and_bias_combinations_use_channel_axis(single_weight, single_bias):
    originals = _fc1_state(
        _canonical((3, 8, 3)), _canonical((3, 8)) + 1, single_weight, single_bias
    )
    snapshots = {key: tensor.clone() for key, tensor in originals.items()}
    checkpoint = {"model": originals}
    loaded = prepare_glu_checkpoint_for_load(checkpoint, _args(routed=2))

    for key, original in originals.items():
        axis = 1 if key in (ROUTED + "weight", ROUTED + "bias") else 0
        torch.testing.assert_close(
            loaded["model"][key], _interleaved(original, 2, axis), rtol=0, atol=0
        )
    saved = prepare_glu_checkpoint_for_save(loaded, _args(routed=2))
    assert saved["model"].keys() == originals.keys()
    for key, original in originals.items():
        torch.testing.assert_close(saved["model"][key], snapshots[key], rtol=0, atol=0)
        assert checkpoint["model"][key] is original
        torch.testing.assert_close(original, snapshots[key], rtol=0, atol=0)


def test_save_restores_canonical_model_without_mutating_master_or_moments():
    canonical = _canonical((8, 3))
    runtime = _interleaved(canonical, 2)
    optimizer = {
        "param_state": {
            "fp32_master": runtime.clone(),
            "exp_avg": runtime.clone() + 100,
            "exp_avg_sq": runtime.clone() + 200,
        }
    }
    snapshots = {key: value.clone() for key, value in optimizer["param_state"].items()}
    args = _args(routed=2)
    checkpoint = {
        "model": {ROUTED + "weight0": runtime},
        "optimizer": optimizer,
        "args": args,
        "iteration": 7,
        "rerun_state_machine": {"state": "snapshot"},
    }

    saved = prepare_glu_checkpoint_for_save(checkpoint, args)

    assert saved is not checkpoint
    assert saved["model"] is not checkpoint["model"]
    assert saved.keys() == checkpoint.keys()
    for key in checkpoint.keys() - {"model"}:
        assert saved[key] is checkpoint[key]
    assert checkpoint["model"][ROUTED + "weight0"] is runtime
    torch.testing.assert_close(runtime, _interleaved(canonical, 2), rtol=0, atol=0)
    torch.testing.assert_close(saved["model"][ROUTED + "weight0"], canonical, rtol=0, atol=0)
    for key, original in snapshots.items():
        torch.testing.assert_close(optimizer["param_state"][key], original, rtol=0, atol=0)


@pytest.mark.parametrize("as_factory", [False, True])
def test_sharded_save_transforms_data_without_changing_sharding_or_optimizer(as_factory):
    canonical = _canonical((8, 3))
    runtime = _interleaved(canonical, 2)
    shard_key = "decoder.layers.mlp.experts.linear_fc1.weight"

    def build(key, tensor, replica_id, flattened_range):
        assert flattened_range is None
        gate, up = tensor.chunk(2, dim=0)
        return [
            ShardedTensor.from_rank_offsets(key, gate, (0, 0, 2), replica_id=replica_id),
            ShardedTensor.from_rank_offsets(key, up, (0, 1, 2), replica_id=replica_id),
        ]

    if as_factory:
        original = ShardedTensorFactory(
            shard_key, runtime, build, lambda parts: torch.cat(parts, dim=0), replica_id=7
        )
    else:
        original = ShardedTensor.from_rank_offsets(shard_key, runtime, (0, 0, 1), replica_id=7)
    optimizer = {"model_factory_or_shard": original}
    checkpoint = {"model": {ROUTED + "weight0": original}, "optimizer": optimizer}

    saved = prepare_glu_checkpoint_for_save(checkpoint, _args(routed=2))
    transformed = saved["model"][ROUTED + "weight0"]

    assert transformed is not original
    assert type(transformed) is type(original)
    assert transformed.key == original.key
    assert transformed.replica_id == original.replica_id
    assert original.data is runtime
    assert saved["optimizer"] is optimizer
    assert optimizer["model_factory_or_shard"] is original
    torch.testing.assert_close(original.data, _interleaved(canonical, 2), rtol=0, atol=0)
    if as_factory:
        assert transformed.build_fn is original.build_fn
        assert transformed.merge_fn is original.merge_fn
        built = transformed.build()
        torch.testing.assert_close(built[0].data, canonical[:4], rtol=0, atol=0)
        torch.testing.assert_close(built[1].data, canonical[4:], rtol=0, atol=0)
    else:
        assert transformed.global_shape == original.global_shape
        assert transformed.global_offset == original.global_offset
        torch.testing.assert_close(transformed.data, canonical, rtol=0, atol=0)


def test_shared_experts_have_independent_layout_and_other_projections_are_untouched():
    tensors = {
        ROUTED + "weight0": _canonical((16, 3)),
        ROUTED + "bias0": _canonical((16,)),
        SHARED + "weight": _canonical((16, 3)),
        SHARED + "bias": _canonical((16,)),
        "decoder.layers.0.mlp.linear_fc1.weight": _canonical((16, 3)),
        "decoder.layers.0.mlp.experts.linear_fc2.weight0": _canonical((3, 8)),
        "decoder.layers.0.mixer.in_proj.weight": _canonical((16, 3)),
    }
    checkpoint = {"model0": tensors, "model1": {}}
    loaded = prepare_glu_checkpoint_for_load(checkpoint, _args(routed=2, shared=4))

    for key, tensor in tensors.items():
        if key.startswith(ROUTED):
            torch.testing.assert_close(loaded["model0"][key], _interleaved(tensor, 2))
        elif key.startswith(SHARED):
            torch.testing.assert_close(loaded["model0"][key], _interleaved(tensor, 4))
        else:
            assert loaded["model0"][key] is tensor
    assert loaded["model1"] == {}


def test_non_grouped_shared_expert_ignores_inactive_interleave_setting():
    args = _args(shared=2)
    args.use_grouped_gemm_for_shared_expert = False
    weight = _canonical((8, 3))
    checkpoint = {"model": {SHARED + "weight": weight}}

    loaded = prepare_glu_checkpoint_for_load(checkpoint, args)
    assert loaded["model"][SHARED + "weight"] is weight
    saved = prepare_glu_checkpoint_for_save(loaded, args)
    assert saved.keys() == checkpoint.keys()
    assert saved["model"][SHARED + "weight"] is weight
    validate_glu_optimizer_layout({"args": args}, _args(), loading_optimizer=True)


@pytest.mark.parametrize("single_weight", [False, True])
@pytest.mark.parametrize("single_bias", [False, True])
def test_non_glu_checkpoint_keeps_fc1_rows_despite_inactive_sizes(single_weight, single_bias):
    """A stale interleave setting must not alter ordinary, ungated FC1 projections."""
    args = _args(routed=2, shared=2)
    args.swiglu = False
    tensors = _fc1_state(_canonical((3, 8, 3)), _canonical((3, 8)) + 1, single_weight, single_bias)
    tensors.update({SHARED + "weight": _canonical((8, 3)), SHARED + "bias": _canonical((8,))})
    snapshots = {key: tensor.clone() for key, tensor in tensors.items()}
    checkpoint = {"model": tensors, "args": args}

    # Check both directions independently: a round trip could hide two wrong permutations.
    for converted in (
        prepare_glu_checkpoint_for_load(checkpoint, args),
        prepare_glu_checkpoint_for_save(checkpoint, args),
    ):
        assert converted.keys() == checkpoint.keys()
        for key, original in tensors.items():
            assert converted["model"][key] is original
            torch.testing.assert_close(original, snapshots[key], rtol=0, atol=0)

    no_interleave = _args(tp=2, etp=2)
    no_interleave.swiglu = False
    validate_glu_optimizer_layout(checkpoint, no_interleave, loading_optimizer=True)
    validate_glu_optimizer_layout({"args": no_interleave}, args, loading_optimizer=True)
    for ckpt_format in ("torch_dcp", "fsdp_dtensor"):
        validate_glu_checkpoint_backend(
            args, ckpt_format=ckpt_format, skip_load_to_model_and_opt=True
        )


@pytest.mark.parametrize("config_format", ["dict", "namespace"])
@pytest.mark.parametrize(
    "activation_flags,checkpoint_config_key",
    [
        pytest.param({"swiglu": True}, "args", id="mlm-cli-swiglu"),
        pytest.param({"quick_geglu": True}, "args", id="mlm-cli-quick-geglu"),
        pytest.param({"gated_linear_unit": True}, "cfg", id="core-bridge-gated-config"),
        pytest.param({"activation_func": "swiglu"}, "cfg", id="string-swiglu-config"),
    ],
)
def test_saved_activation_configs_enable_glu_conversion_and_guards(
    config_format, activation_flags, checkpoint_config_key
):
    config = vars(_args(routed=2, shared=2))
    del config["swiglu"]
    config.update(activation_flags)
    if config_format == "namespace":
        config = Namespace(**config)
    tensors = {ROUTED + "weight0": _canonical((8, 3)), SHARED + "bias": _canonical((8,))}
    checkpoint = {"model": tensors}
    if checkpoint_config_key == "args":
        checkpoint["args"] = config
    else:
        checkpoint["cfg"] = {"model": config}

    loaded = prepare_glu_checkpoint_for_load(checkpoint, config)
    for key, tensor in tensors.items():
        torch.testing.assert_close(loaded["model"][key], _interleaved(tensor, 2), rtol=0, atol=0)
    saved = prepare_glu_checkpoint_for_save(loaded, config)
    for key, tensor in tensors.items():
        torch.testing.assert_close(saved["model"][key], tensor, rtol=0, atol=0)

    # Resolve the saved activation flags as well as the current config on optimizer resume.
    validate_glu_optimizer_layout(checkpoint, _args(routed=2, shared=2), loading_optimizer=True)
    with pytest.raises(ValueError):
        validate_glu_optimizer_layout(checkpoint, _args(), loading_optimizer=True)
    with pytest.raises(NotImplementedError):
        validate_glu_checkpoint_backend(config, ckpt_format="fsdp_dtensor")


@pytest.mark.parametrize("config_format", ["dict", "namespace"])
@pytest.mark.parametrize(
    "activation_flags",
    [
        pytest.param(
            {"quick_geglu": True, "squared_relu": True}, id="mlm-cli-squared-relu-precedence"
        ),
        pytest.param(
            {"gated_linear_unit": False, "activation_func": torch.nn.functional.silu},
            id="ungated-silu-callable",
        ),
    ],
)
def test_ungated_activation_configs_do_not_infer_glu(config_format, activation_flags):
    config = vars(_args(routed=2, shared=2))
    del config["swiglu"]
    config.update(activation_flags)
    if config_format == "namespace":
        config = Namespace(**config)
    tensors = {ROUTED + "weight0": _canonical((8, 3)), SHARED + "bias": _canonical((8,))}
    checkpoint = {"model": tensors, "args": config}

    for converted in (
        prepare_glu_checkpoint_for_load(checkpoint, config),
        prepare_glu_checkpoint_for_save(checkpoint, config),
    ):
        for key, tensor in tensors.items():
            assert converted["model"][key] is tensor
    validate_glu_optimizer_layout(checkpoint, _args(), loading_optimizer=True)
    validate_glu_checkpoint_backend(config, ckpt_format="fsdp_dtensor")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_model_conversion_keeps_checkpoint_precision_for_master_initialization(dtype):
    weight = _canonical((8, 3)).to(dtype)
    checkpoint = {"model": {ROUTED + "weight0": weight}}
    loaded = prepare_glu_checkpoint_for_load(checkpoint, _args(routed=2))

    converted = loaded["model"][ROUTED + "weight0"]
    assert converted.dtype == dtype
    assert converted.data_ptr() != weight.data_ptr()
    torch.testing.assert_close(converted.float(), _interleaved(weight.float(), 2), rtol=0, atol=0)


def test_two_load_save_round_trips_do_not_double_interleave():
    canonical = _canonical((16, 3))
    args = _args(routed=2)
    checkpoint = {"model": {ROUTED + "weight0": canonical}, "args": args}
    for _ in range(2):
        loaded = prepare_glu_checkpoint_for_load(checkpoint, args)
        torch.testing.assert_close(
            loaded["model"][ROUTED + "weight0"], _interleaved(canonical, 2), rtol=0, atol=0
        )
        assert loaded["args"] is args
        checkpoint = prepare_glu_checkpoint_for_save(loaded, args)
        assert checkpoint.keys() == {"model", "args"}
        assert checkpoint["args"] is args
        torch.testing.assert_close(checkpoint["model"][ROUTED + "weight0"], canonical)


@pytest.mark.parametrize("target_size", [2, 4, None])
def test_model_layout_is_contiguous_regardless_of_saved_args(target_size):
    canonical = _canonical((16, 3))
    snapshot = canonical.clone()
    source_args = _args(routed=2)
    checkpoint = {"model": {ROUTED + "weight0": canonical}, "args": source_args}

    loaded = prepare_glu_checkpoint_for_load(checkpoint, _args(routed=target_size))

    expected = canonical if target_size is None else _interleaved(canonical, target_size)
    torch.testing.assert_close(loaded["model"][ROUTED + "weight0"], expected, rtol=0, atol=0)
    torch.testing.assert_close(canonical, snapshot, rtol=0, atol=0)
    assert loaded["args"] is source_args
    assert loaded.keys() == checkpoint.keys()


@pytest.mark.parametrize("source_size,target_size", [(None, 2), (2, None), (2, 4)])
@pytest.mark.parametrize("component", ["routed", "shared"])
def test_optimizer_layout_switch_requires_weights_only_load(source_size, target_size, component):
    source = {component: source_size}
    target = {component: target_size}
    checkpoint = {"args": _args(**source), "optimizer": {}}

    with pytest.raises(ValueError):
        validate_glu_optimizer_layout(checkpoint, _args(**target), loading_optimizer=True)
    validate_glu_optimizer_layout(checkpoint, _args(**target), loading_optimizer=False)


def test_optimizer_resume_accepts_matching_runtime_layout():
    checkpoint = {"args": _args(routed=2, shared=4), "optimizer": {}}
    validate_glu_optimizer_layout(checkpoint, _args(routed=2, shared=4), loading_optimizer=True)


@pytest.mark.parametrize(
    "source,target",
    [(_args(shared=2), _args(shared=2, tp=2)), (_args(routed=2), _args(routed=2, etp=2))],
)
def test_interleaved_optimizer_resharding_rejects_tp_or_etp_change(source, target):
    checkpoint = {"args": source, "optimizer": {}}

    with pytest.raises(ValueError):
        validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=True)
    validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=False)


def test_contiguous_optimizer_does_not_add_new_tp_resharding_restriction():
    checkpoint = {"args": _args(), "optimizer": {}}
    validate_glu_optimizer_layout(checkpoint, _args(tp=2, etp=2), loading_optimizer=True)


@pytest.mark.parametrize("config_format", ["args-dict", "bridge-dict", "bridge-namespace"])
def test_existing_checkpoint_config_describes_optimizer_only(config_format):
    source = _args(routed=2, shared=4)
    if config_format == "args-dict":
        checkpoint = {"args": vars(source)}
    elif config_format == "bridge-dict":
        checkpoint = {"cfg": {"model": vars(source)}}
    else:
        checkpoint = {"cfg": Namespace(model=source)}
    canonical = _canonical((16, 3))
    checkpoint["model"] = {ROUTED + "weight0": canonical}

    validate_glu_optimizer_layout(checkpoint, source, loading_optimizer=True)
    target = _args(routed=4, shared=4, tp=2, etp=2)
    with pytest.raises(ValueError):
        validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=True)
    validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=False)
    loaded = prepare_glu_checkpoint_for_load(checkpoint, target)
    torch.testing.assert_close(
        loaded["model"][ROUTED + "weight0"], _interleaved(canonical, 4), rtol=0, atol=0
    )
    assert loaded.keys() == checkpoint.keys()
    for key in checkpoint.keys() - {"model"}:
        assert loaded[key] is checkpoint[key]


@pytest.mark.parametrize("single_weight", [False, True])
@pytest.mark.parametrize("single_bias", [False, True])
def test_adam_update_and_resume_match_canonical_and_uninterrupted_training(
    single_weight, single_bias
):
    """Real FP32 parameters and Adam moments keep their channel ownership on resume."""
    size, experts, hidden, intermediate = 2, 3, 3, 4
    canonical = torch.linspace(-0.6, 0.8, experts * 2 * intermediate * hidden).reshape(
        experts, 2 * intermediate, hidden
    )
    canonical_bias = torch.linspace(0.1, 0.7, experts * 2 * intermediate).reshape(experts, -1)
    inputs = torch.linspace(-0.7, 0.9, experts * 5 * hidden).reshape(experts, 5, hidden)
    fc2 = torch.linspace(-0.5, 0.8, hidden * intermediate).reshape(hidden, intermediate)
    source = _fc1_state(canonical, canonical_bias, single_weight, single_bias)
    axes = {key: 1 if key in (ROUTED + "weight", ROUTED + "bias") else 0 for key in source}
    reference = {key: torch.nn.Parameter(tensor.clone()) for key, tensor in source.items()}
    runtime = {
        key: torch.nn.Parameter(_interleaved(tensor, size, axes[key]))
        for key, tensor in source.items()
    }
    reference_optimizer = torch.optim.Adam(reference.values(), lr=0.002)
    runtime_optimizer = torch.optim.Adam(runtime.values(), lr=0.002)

    def step(parameters, optimizer, interleaved):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for expert in range(experts):
            weight, bias = _expert_fc1(parameters, expert, single_weight, single_bias)
            projected = torch.nn.functional.linear(inputs[expert], weight, bias)
            if interleaved:
                blocks = projected.reshape(5, intermediate // size, 2, size)
                gate, up = blocks[:, :, 0, :].flatten(1), blocks[:, :, 1, :].flatten(1)
            else:
                gate, up = projected.chunk(2, dim=-1)
            output = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, fc2)
            losses.append(output.square().mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        return loss.detach()

    torch.testing.assert_close(
        step(reference, reference_optimizer, False), step(runtime, runtime_optimizer, True)
    )
    args = _args(routed=size)
    # Copying models an on-disk snapshot; optimizer.state_dict() itself contains aliases.
    checkpoint = deepcopy(
        prepare_glu_checkpoint_for_save(
            {
                "model": {key: parameter.detach() for key, parameter in runtime.items()},
                "optimizer": runtime_optimizer.state_dict(),
                "args": args,
            },
            args,
        )
    )
    for key, parameter in reference.items():
        torch.testing.assert_close(checkpoint["model"][key], parameter)
    validate_glu_optimizer_layout(checkpoint, args, loading_optimizer=True)
    loaded = prepare_glu_checkpoint_for_load(checkpoint, args)
    resumed = {key: torch.nn.Parameter(loaded["model"][key].clone()) for key in source}
    resumed_optimizer = torch.optim.Adam(resumed.values(), lr=0.002)
    resumed_optimizer.load_state_dict(loaded["optimizer"])

    expected_loss = step(reference, reference_optimizer, False)
    torch.testing.assert_close(step(runtime, runtime_optimizer, True), expected_loss)
    torch.testing.assert_close(step(resumed, resumed_optimizer, True), expected_loss)
    resumed_model = prepare_glu_checkpoint_for_save({"model": resumed}, args)["model"]
    for key, expected in reference.items():
        uninterrupted, restored = runtime[key], resumed[key]
        torch.testing.assert_close(resumed_model[key], expected)
        torch.testing.assert_close(restored, uninterrupted, rtol=0, atol=0)
        for moment in ("exp_avg", "exp_avg_sq"):
            expected_moment = _interleaved(
                reference_optimizer.state[expected][moment], size, axes[key]
            )
            torch.testing.assert_close(resumed_optimizer.state[restored][moment], expected_moment)
            torch.testing.assert_close(
                resumed_optimizer.state[restored][moment],
                runtime_optimizer.state[uninterrupted][moment],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("ckpt_format", ["torch_dcp", "fsdp_dtensor"])
def test_backend_guard_leaves_unrelated_layouts_unchanged(ckpt_format):
    validate_glu_checkpoint_backend(
        _args(), ckpt_format=ckpt_format, skip_load_to_model_and_opt=True
    )
    with pytest.raises(NotImplementedError):
        validate_glu_checkpoint_backend(_args(routed=2), ckpt_format=ckpt_format)


def test_interleaving_rejects_inplace_load_even_for_supported_checkpoint_format():
    with pytest.raises(NotImplementedError):
        validate_glu_checkpoint_backend(
            _args(routed=2), ckpt_format="torch_dist", skip_load_to_model_and_opt=True
        )


@pytest.mark.parametrize("size", [0, -2, 1.5])
def test_invalid_interleave_size_is_rejected(size):
    with pytest.raises(ValueError):
        prepare_glu_checkpoint_for_load({}, _args(routed=size))


DENSE = "decoder.layers.0.mlp.linear_fc1."


class _GroupedDenseMLP(torch.nn.Module):
    """Stands in for TEFusedMLPWithGroupedLinear, whose FC1 rows are interleaved at TP=1."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def fc1_glu_interleave_size(self):
        return self.size


def _model(**modules):
    """A module tree with the given modules at their dotted paths (state-dict prefixes)."""
    root = torch.nn.Module()
    for path, module in modules.items():
        parent = root
        *parents, leaf = path.split(".")
        for name in parents:
            if not hasattr(parent, name):
                parent.add_module(name, torch.nn.Module())
            parent = getattr(parent, name)
        parent.add_module(leaf, module)
    return root


def _dense_args(grouped=True, tp=1, fuser=True):
    args = _args(tp=tp, etp=tp)
    args.use_grouped_gemm_for_dense_mlp = grouped
    args.use_transformer_engine_op_fuser = fuser
    return args


@pytest.mark.parametrize("as_factory", [False, True])
def test_grouped_dense_fc1_rows_are_saved_as_gate_up_and_reloaded_interleaved(as_factory):
    # Only the module tells which mlp.linear_fc1 is interleaved: the other MLP and the vision
    # tower share the key names and keep their rows.
    model = _model(
        **{
            "decoder.layers.0.mlp": _GroupedDenseMLP(2),
            "decoder.layers.1.mlp": torch.nn.Module(),
            "vision_model.layers.0.mlp": torch.nn.Module(),
        }
    )
    canonical = _canonical((16, 3))
    runtime = _interleaved(canonical, 2)
    others = {
        "decoder.layers.1.mlp.linear_fc1.weight": _canonical((16, 3)) + 1,
        "vision_model.layers.0.mlp.linear_fc1.weight": _canonical((16, 3)) + 2,
    }
    dense = (
        ShardedTensorFactory(
            "dense", runtime, lambda *a: None, lambda parts: torch.cat(parts), replica_id=0
        )
        if as_factory
        else runtime
    )
    args = _dense_args()
    checkpoint = {"model": {DENSE + "weight": dense, **others}, "args": args}

    saved = prepare_glu_checkpoint_for_save(checkpoint, args, model=[model])
    saved_dense = saved["model"][DENSE + "weight"]
    torch.testing.assert_close(
        saved_dense.data if as_factory else saved_dense, canonical, rtol=0, atol=0
    )
    torch.testing.assert_close(runtime, _interleaved(canonical, 2), rtol=0, atol=0)
    for key, tensor in others.items():
        assert saved["model"][key] is tensor
    assert saved["glu_dense_fc1_rows"] == "gate_up"

    plain = {**saved, "model": {DENSE + "weight": canonical, **others}}
    loaded = prepare_glu_checkpoint_for_load(plain, args, model=[model])
    torch.testing.assert_close(loaded["model"][DENSE + "weight"], runtime, rtol=0, atol=0)
    for key, tensor in others.items():
        assert loaded["model"][key] is tensor
    # A run without the grouped dense MLP (or at TP>1) loads the [gate; up] rows unchanged.
    plain_model = _model(**{"decoder.layers.0.mlp": torch.nn.Module()})
    contiguous = prepare_glu_checkpoint_for_load(plain, _dense_args(tp=2), model=[plain_model])
    assert contiguous["model"][DENSE + "weight"] is canonical


def test_grouped_dense_rows_follow_each_pipeline_chunk():
    chunks = [
        _model(**{"decoder.layers.0.mlp": torch.nn.Module()}),
        _model(**{"decoder.layers.0.mlp": _GroupedDenseMLP(2)}),
    ]
    canonical = _canonical((8, 3))
    checkpoint = {"model0": {DENSE + "weight": canonical}, "model1": {DENSE + "weight": canonical}}

    loaded = prepare_glu_checkpoint_for_load(checkpoint, _dense_args(), model=chunks)
    assert loaded["model0"][DENSE + "weight"] is canonical
    torch.testing.assert_close(
        loaded["model1"][DENSE + "weight"], _interleaved(canonical, 2), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "source,target",
    [
        (_dense_args(), _dense_args(grouped=False)),
        (_dense_args(grouped=False), _dense_args()),
        (_dense_args(), _dense_args(tp=2)),
        (_dense_args(tp=2), _dense_args()),
    ],
)
def test_grouped_dense_optimizer_layout_switch_requires_weights_only_load(source, target):
    checkpoint = {"args": source, "optimizer": {}, "glu_dense_fc1_rows": "gate_up"}

    with pytest.raises(ValueError):
        validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=True)
    validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=False)
    validate_glu_dense_rows(checkpoint, target)


@pytest.mark.parametrize(
    "source,target",
    [
        # TP>1 and runs without the op fuser build TEFusedMLP, whose rows are [gate; up].
        (_dense_args(tp=2), _dense_args(grouped=False, tp=2)),
        (_dense_args(fuser=False), _dense_args(grouped=False)),
        (_dense_args(), _dense_args()),
    ],
)
def test_grouped_dense_optimizer_resume_accepts_matching_layout(source, target):
    checkpoint = {"args": source, "optimizer": {}}
    validate_glu_optimizer_layout(checkpoint, target, loading_optimizer=True)


def test_grouped_dense_requires_explicit_model_loading():
    with pytest.raises(NotImplementedError):
        validate_glu_checkpoint_backend(_dense_args(), ckpt_format="fsdp_dtensor")
    validate_glu_checkpoint_backend(_dense_args(tp=2), ckpt_format="fsdp_dtensor")


def test_older_grouped_dense_checkpoint_loads_only_into_its_saved_layout():
    # Saved before dense rows were stored as [gate; up]: no marker, rows as the run used them.
    model = _model(**{"decoder.layers.0.mlp": _GroupedDenseMLP(2)})
    runtime = _interleaved(_canonical((8, 3)), 2)
    checkpoint = {"model": {DENSE + "weight": runtime}, "args": _dense_args()}

    validate_glu_dense_rows(checkpoint, _dense_args())
    loaded = prepare_glu_checkpoint_for_load(checkpoint, _dense_args(), model=[model])
    assert loaded["model"][DENSE + "weight"] is runtime
    for target in (_dense_args(grouped=False), _dense_args(tp=2)):
        with pytest.raises(ValueError, match="same"):
            validate_glu_dense_rows(checkpoint, target)
    # The saved run config takes precedence over the checkpoint's own args.
    config = Namespace(model=Namespace(transformer=_dense_args(grouped=False)))
    validate_glu_dense_rows(checkpoint, _dense_args(grouped=False), checkpoint_config=config)
    # Checkpoints of runs without the grouped dense MLP always held [gate; up] rows.
    contiguous = {"model": {DENSE + "weight": runtime}, "args": _dense_args(grouped=False)}
    validate_glu_dense_rows(contiguous, _dense_args())
