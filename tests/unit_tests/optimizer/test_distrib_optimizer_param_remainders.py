# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""FP32 main weights that the precision-aware optimizer keeps as bf16 params and int16
remainders (`store_param_remainders`), in the formats that gather the optimizer state into fp32."""

import contextlib
import io
import logging
from copy import deepcopy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.dist_checkpointing import load, save
from megatron.core.dist_checkpointing.dict_utils import dict_list_map_outplace
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedBase
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, distrib_optimizer, get_megatron_optimizer
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.distrib_optimizer import (
    DistributedOptimizer,
    holds_param_remainders,
    join_param_remainder,
    split_main_param,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import make_sharded_tensor_for_checkpoint
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _fp32_with_every_low_half(high_halves):
    """FP32 values with each of `high_halves` as their high 16 bits and every low half,
    0x8000 (a tie) included."""
    low = torch.arange(1 << 16, dtype=torch.int64)
    high = torch.tensor(high_halves, dtype=torch.int64)
    bits = (high[:, None] << 16 | low).view(-1)
    return (bits - (bits >> 31 << 32)).to(torch.int32).view(torch.float32)


# 1.0 and the largest bf16 below it, their negatives, zero, negative zero, a subnormal, and the
# largest finite bf16 magnitude below the one that rounding up would carry into infinity.
_HIGH_HALVES = [0x3F80, 0x3F7F, 0xBF80, 0xBF7F, 0x0000, 0x8000, 0x0001, 0x7F7E, 0xFF7E, 0x4049]


def test_split_and_join_are_exact_inverses():
    main = _fp32_with_every_low_half(_HIGH_HALVES)
    param, remainder = split_main_param(main)
    assert param.dtype == torch.bfloat16 and remainder.dtype == torch.int16
    joined = join_param_remainder(param, remainder)
    assert torch.equal(joined.view(torch.int32), main.view(torch.int32))


def test_split_carries_out_of_the_finite_range_as_fused_adam_does():
    """Rounding up the high half adds one to it in int16, as FusedAdam's kernel does: from the
    largest finite bf16 into infinity, and from a NaN high half across the sign bit into -0
    (0x7FFF) or +0 (0xFFFF). The remainders still complete the main weight, NaN included, with
    the param they were split from."""
    high_halves = [0x7F7F, 0xFF7F, 0x7FFF, 0xFFFF]
    carried = [0x7F80, 0xFF80, 0x8000, 0x0000]
    main = _fp32_with_every_low_half(high_halves)
    param, remainder = split_main_param(main)
    joined = join_param_remainder(param, remainder)
    assert torch.equal(joined.view(torch.int32), main.view(torch.int32))
    bits = param.view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).view(len(high_halves), -1)
    up = remainder.lt(0).view(len(high_halves), -1)
    for row, (high, carry) in enumerate(zip(high_halves, carried)):
        assert bool(bits[row][~up[row]].eq(high).all())
        assert bool(bits[row][up[row]].eq(carry).all())


def test_split_rounds_to_nearest_and_away_from_zero_on_a_tie():
    main = _fp32_with_every_low_half(_HIGH_HALVES)
    param, _ = split_main_param(main)
    nearest_even = main.to(torch.bfloat16)
    tie = main.view(torch.int32).bitwise_and(0xFFFF).eq(0x8000)
    assert torch.equal(param[~tie].view(torch.int16), nearest_even[~tie].view(torch.int16))
    # A tie is half a unit in the last place from both neighbours; the param is the one farther
    # from zero.
    distance = (param[tie].float() - main[tie]).abs()
    assert torch.equal(distance, (nearest_even[tie].float() - main[tie]).abs())
    assert bool(param[tie].float().abs().gt(main[tie].abs()).all())


def test_holds_param_remainders_tells_remainders_from_main_weights():
    torch.manual_seed(0)
    main = torch.randn(4096) * 0.02
    param, remainder = split_main_param(main)
    assert holds_param_remainders([(remainder.float(), param)])
    assert not holds_param_remainders([(main, param)])
    assert not holds_param_remainders([(main, main.to(torch.bfloat16))])
    # Main weights that are integers in the int16 range are main weights of their own param.
    integers = torch.randint(-(1 << 15), 1 << 15, (4096,)).float()
    assert not holds_param_remainders([(integers, integers.to(torch.bfloat16))])
    zeros = torch.zeros(4096)
    assert not holds_param_remainders([(zeros, zeros.to(torch.bfloat16))])
    # -0 and +0 are one value.
    assert not holds_param_remainders([(zeros, zeros.neg().to(torch.bfloat16))])
    # Remainders that are all zero, of params that are not.
    assert holds_param_remainders([(zeros, param)])
    # States loaded together decide together: integers that their params are not a rounding of,
    # as main weights of 1.0 loaded over other model weights, are main weights next to a state
    # that is not integers, and remainders next to remainders.
    ones = torch.ones(4096)
    assert holds_param_remainders([(ones, param), (remainder.float(), param)])
    assert not holds_param_remainders([(ones, param), (main, param)])
    assert not holds_param_remainders([(main, param), (ones, param)])


def test_the_helpers_give_the_same_results_a_chunk_at_a_time(monkeypatch):
    """Join, split and the content check take a shard a chunk at a time, so that their
    temporaries stay small. Chunks that do not divide the shard give the same results, also when
    the join writes into a given tensor, and the content check sees every chunk."""
    main = _fp32_with_every_low_half(_HIGH_HALVES)
    param, remainder = split_main_param(main)
    monkeypatch.setattr(distrib_optimizer, "_REMAINDER_CHUNK_NUMEL", 4099)
    chunked_param, chunked_remainder = split_main_param(main)
    assert torch.equal(chunked_param.view(torch.int16), param.view(torch.int16))
    assert torch.equal(chunked_remainder, remainder)
    assert torch.equal(
        join_param_remainder(param, remainder).view(torch.int32), main.view(torch.int32)
    )
    out = torch.empty(main.shape)
    assert join_param_remainder(param, remainder, out=out) is out
    assert torch.equal(out.view(torch.int32), main.view(torch.int32))
    params = torch.zeros(3 * 4099 + 5, dtype=torch.bfloat16)
    # Integers that the params are a rounding of, but for one element of the last chunk.
    integers = torch.zeros(params.shape)
    integers[-1] = 7.0
    assert holds_param_remainders([(integers, params)])
    # Integers that the params are not a rounding of, but for one non-integer in the last chunk.
    sevens = torch.full(params.shape, 7.0)
    sevens[-1] = 0.5
    assert not holds_param_remainders([(sevens, params)])
    sevens[-1] = 7.0
    assert holds_param_remainders([(sevens, params)])


def test_join_matches_the_master_weights_of_fused_adam():
    """`join_param_remainder` reads from the param and remainders of FusedAdam with
    `store_param_remainders` the fp32 master weights that FusedAdam with an fp32 master copy keeps.

    The two are different kernels, so the test compares them to well below one bf16 unit in the
    last place (2**-8 of the value), by which a join that misreads the layout is off on some
    elements, and not bit for bit, which a change to the arithmetic of either kernel would break."""
    from transformer_engine.pytorch.optimizers import FusedAdam

    torch.manual_seed(0)
    init = (torch.randn(1 << 16, device="cuda") * 0.02).to(torch.bfloat16)
    grads = [(torch.randn(1 << 16, device="cuda") * 0.1).to(torch.bfloat16) for _ in range(4)]
    params, optimizers = [], []
    for store_param_remainders in (False, True):
        param = torch.nn.Parameter(init.clone())
        optimizer = FusedAdam(
            [param],
            lr=1e-3,
            weight_decay=0.1,
            master_weights=True,
            store_param_remainders=store_param_remainders,
        )
        for grad in grads:
            param.grad = grad.clone()
            optimizer.step()
        params.append(param)
        optimizers.append(optimizer)
    master = optimizers[0].get_unscaled_state(params[0], "master_param")
    remainder = optimizers[1].get_unscaled_state(params[1], "master_param")
    assert remainder.dtype == torch.int16
    joined = join_param_remainder(params[1].detach(), remainder)
    torch.testing.assert_close(joined, master, rtol=2**-16, atol=2**-30)


def _model_and_optimizer(
    store_param_remainders,
    weights,
    overlap_param_gather=False,
    precision_aware=True,
    cpu_offload=False,
    main_params_dtype=torch.float32,
):
    model = torch.nn.Module()
    model.weights = torch.nn.ParameterList(
        [torch.nn.Parameter(weight.clone()) for weight in weights]
    )
    ddp = DistributedDataParallel(
        TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=1, bf16=True),
        DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=overlap_param_gather,
            overlap_param_gather=overlap_param_gather,
        ),
        model,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-3,
            weight_decay=0.1,
            bf16=True,
            use_distributed_optimizer=True,
            use_precision_aware_optimizer=precision_aware,
            store_param_remainders=store_param_remainders,
            main_params_dtype=main_params_dtype,
            optimizer_cpu_offload=cpu_offload,
            optimizer_offload_fraction=1.0 if cpu_offload else 0.0,
            clip_grad=0.0,
        ),
        [ddp],
        use_gloo_process_groups=True,
    )
    if hasattr(optimizer, "chained_optimizers"):
        assert len(optimizer.chained_optimizers) == 1
        optimizer = optimizer.chained_optimizers[0]
    assert isinstance(optimizer, DistributedOptimizer)
    assert getattr(optimizer.optimizer, "store_param_remainders", False) == store_param_remainders
    return model, optimizer


def _step(model, optimizer, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for param in model.parameters():
        param.main_grad.copy_(
            torch.randn(param.main_grad.shape, device="cuda", generator=generator) * 0.1
        )
    assert optimizer.step()[0]


def _main_weights_and_states(model, optimizer):
    """The main weights and the other states of `optimizer` for the params of `model` it holds,
    with fp32 main weights in place of int16 remainders, as the fp32-gathered formats save them."""
    states = []
    for param in model.parameters():
        if param in optimizer.model_param_group_index_map:
            state = {
                key: value.detach().clone()
                for key, value in optimizer._get_main_param_and_optimizer_states(param).items()
            }
            if state["param"].dtype == torch.int16:
                state["param"] = optimizer._join_main_param(param, state["param"])
            states.append(state)
    return states


def _assert_bitwise_equal(states, expected):
    assert len(states) == len(expected)
    for state, expected_state in zip(states, expected):
        assert state.keys() == expected_state.keys()
        for key, value in state.items():
            assert value.dtype == expected_state[key].dtype, key
            assert torch.equal(value, expected_state[key]), key


def _assert_main_weights_and_moments_equal(states, expected):
    """Like `_assert_bitwise_equal` for the main weights and the moments, which optimizers of
    other kinds hold on other devices."""
    assert len(states) == len(expected)
    for state, expected_state in zip(states, expected):
        for key in ("param", "exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key].cpu(), expected_state[key].cpu()), key


def _shards(model, optimizer):
    """The shards of the model params that `optimizer` holds on this rank, in the order of
    `_main_weights_and_states`."""
    shards = []
    for param in model.parameters():
        if param in optimizer.model_param_group_index_map:
            param_range = optimizer._get_model_param_range_map(param)["param"]
            shards.append(param.detach().view(-1)[param_range.start : param_range.end])
    return shards


def _save_dp_zero(optimizer, recorded=True):
    """The state dict and the `get_parameter_state_dp_zero` state of `optimizer`, as the
    torch-format distributed optimizer file holds them, without the record that its "param" states
    hold main weights unless `recorded`."""
    metadata = deepcopy(optimizer.state_dict())
    checkpoint = optimizer.get_parameter_state_dp_zero()
    if checkpoint is not None:
        if not recorded:
            for key, gbuf_state in checkpoint.items():
                if key != "buckets_coalesced":
                    for dtype_state in gbuf_state.values():
                        del dtype_state["param_remainders"]
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
    return metadata, checkpoint


def _weights(seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        (torch.randn(shape, device="cuda", generator=generator) * 0.02).to(torch.bfloat16)
        for shape in [(256, 128), (512, 128), (1024,)]
    ]


@pytest.mark.parametrize("load_remainders", [False, True])
@pytest.mark.parametrize("save_remainders", [False, True])
def test_main_weights_round_trip_across_store_param_remainders(
    monkeypatch, save_remainders, load_remainders
):
    """The fp32-gathered formats save main weights, which load with and without
    `store_param_remainders` into the same main weights and optimizer states, also when the save
    joins and the load splits them in chunks smaller than a shard. In the setting they were saved
    with, the next step is the same too; across settings it runs another kernel."""
    monkeypatch.setattr(distrib_optimizer, "_REMAINDER_CHUNK_NUMEL", 1000)
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(save_remainders, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        saved = _main_weights_and_states(saved_model, saved_optimizer)
        assert all(state["param"].dtype == torch.float32 for state in saved)
        metadata, checkpoint = _save_dp_zero(saved_optimizer)

        # The model weights load before the optimizer state, as in a checkpoint load.
        model, optimizer = _model_and_optimizer(
            load_remainders, [param.detach() for param in saved_model.parameters()]
        )
        optimizer.load_state_dict(metadata)
        optimizer.load_parameter_state_from_dp_zero(checkpoint)
        _assert_bitwise_equal(_main_weights_and_states(model, optimizer), saved)
        if save_remainders != load_remainders:
            return

        _step(saved_model, saved_optimizer, seed=3)
        _step(model, optimizer, seed=3)
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
    finally:
        Utils.destroy_model_parallel()


def _model_sharded_state_dict(model):
    return {
        f"weights.{index}": make_sharded_tensor_for_checkpoint(param, f"weights.{index}")
        for index, param in enumerate(model.parameters())
    }


def _save_and_load(
    saved_model,
    saved_optimizer,
    model,
    optimizer,
    sharding_type,
    ckpt_root,
    recorded=True,
    remainders_as_main_weights=False,
):
    """Save the optimizer state of `saved_optimizer` in `sharding_type`, "dp_zero" for the
    `get_parameter_state_dp_zero` state of the torch-format file, and load it into `optimizer`,
    without the record of what its param state holds (`param_state_param_remainders`, or the
    "param_remainders" of the dp_zero state) unless `recorded`, as a checkpoint saved before
    checkpoints recorded it. With `remainders_as_main_weights`, the fp32-gathered formats save the
    int16 remainders cast to fp32 in place of the main weights, as they did under
    `store_param_remainders` before they joined the main weights."""
    saving = (
        mock.patch.object(
            distrib_optimizer,
            "join_param_remainder",
            lambda param, remainder, out: out.copy_(remainder),
        )
        if remainders_as_main_weights
        else contextlib.nullcontext()
    )
    if sharding_type == "dp_zero":
        with saving:
            metadata, checkpoint = _save_dp_zero(saved_optimizer, recorded)
        optimizer.load_state_dict(metadata)
        optimizer.load_parameter_state_from_dp_zero(checkpoint)
        return
    metadata = {"distrib_optim_sharding_type": sharding_type}
    with TempNamedDir(ckpt_root / f"test_param_remainders_{sharding_type}", sync=True) as ckpt_dir:
        with saving:
            save(
                saved_optimizer.sharded_state_dict(
                    _model_sharded_state_dict(saved_model), metadata=metadata
                ),
                ckpt_dir,
            )
        state_dict = load(
            optimizer.sharded_state_dict(
                _model_sharded_state_dict(model), metadata=metadata, is_loading=True
            ),
            ckpt_dir,
        )
    if not recorded:
        del state_dict["param_state_param_remainders"]
    optimizer.load_state_dict(state_dict)


@pytest.mark.parametrize("load_remainders", [False, True])
@pytest.mark.parametrize("save_remainders", [False, True])
def test_fully_reshardable_checkpoint_round_trips_main_weights(
    tmp_path_dist_ckpt, monkeypatch, save_remainders, load_remainders
):
    """A fully_reshardable checkpoint holds the main weights, which load with and without
    `store_param_remainders` into the same main weights and optimizer states. A load with it
    splits them into params, which it gathers, also where they are the params the model weights
    loaded; a load without it splits and gathers nothing."""
    gathered = []
    gather = DistributedOptimizer._gather_params_split_on_load

    def gather_and_count(optimizer):
        gathered.append(optimizer)
        gather(optimizer)

    monkeypatch.setattr(DistributedOptimizer, "_gather_params_split_on_load", gather_and_count)
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(save_remainders, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            load_remainders, [param.detach() for param in saved_model.parameters()]
        )
        _save_and_load(
            saved_model, saved_optimizer, model, optimizer, "fully_reshardable", tmp_path_dist_ckpt
        )
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
        assert gathered == ([optimizer] if load_remainders else [])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize(
    ("precision_aware", "store_param_remainders"), [(False, False), (True, False), (True, True)]
)
def test_a_fully_reshardable_load_keeps_the_states_of_a_param_the_checkpoint_does_not_provide(
    tmp_path_dist_ckpt, precision_aware, store_param_remainders, recorded, fresh
):
    """A fully_reshardable loading template holds this rank's current states in its own rows. A
    param whose optimizer entries a load keeps local, as it keeps those of the fresh layers of a
    GPT checkpoint loaded into a hybrid model (`retarget_sharded_state_dict_to_gpt_checkpoint`),
    keeps its main weights, its moments and its model weights bit for bit: those of the steps the
    optimizer took, or, unless it stepped (`fresh`), its params as main weights and zero moments,
    as FusedAdam initializes them. The other params load the checkpoint's states, also from a
    checkpoint saved the old way (unless `recorded`: under `store_param_remainders`, with the
    remainders cast to fp32 in place of the main weights and without the record). The kept param,
    whose main weights are not integers, is then left out of the content check, so the remainders
    of the other params of its rank still join with their params into the saved main weights."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(
            store_param_remainders or not recorded,
            _weights(seed=1),
            precision_aware=precision_aware or not recorded,
        )
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            store_param_remainders, _weights(seed=2), precision_aware=precision_aware
        )
        if not fresh:
            for seed in range(3, 5):
                _step(model, optimizer, seed)
        # The model weights load before the optimizer state, but those of the kept param.
        for param, saved_param in list(zip(model.parameters(), saved_model.parameters()))[1:]:
            param.detach().copy_(saved_param.detach())
        held = [
            index
            for index, param in enumerate(model.parameters())
            if param in optimizer.model_param_group_index_map
        ]
        before = None if fresh else _main_weights_and_states(model, optimizer)
        expected = dict(zip(held, _main_weights_and_states(saved_model, saved_optimizer)))
        fresh_weights = model.weights[0].detach().clone()

        def keep_local(entry):
            if isinstance(entry, ShardedBase) and entry.key.endswith(".weights.0"):
                return LocalNonpersistentObject(entry.data)
            return entry

        old_way = (
            contextlib.nullcontext()
            if recorded
            else mock.patch.object(
                distrib_optimizer,
                "join_param_remainder",
                lambda param, remainder, out: out.copy_(remainder),
            )
        )
        metadata = {"distrib_optim_sharding_type": "fully_reshardable"}
        with TempNamedDir(
            tmp_path_dist_ckpt / "test_param_remainders_kept_local", sync=True
        ) as ckpt_dir:
            with old_way:
                save(
                    saved_optimizer.sharded_state_dict(
                        _model_sharded_state_dict(saved_model), metadata=metadata
                    ),
                    ckpt_dir,
                )
            sharded_state_dict = optimizer.sharded_state_dict(
                _model_sharded_state_dict(model), metadata=metadata, is_loading=True
            )
            state_dict = load(dict_list_map_outplace(keep_local, sharded_state_dict), ckpt_dir)
        if not recorded:
            del state_dict["param_state_param_remainders"]
        optimizer.load_state_dict(state_dict)
        after = dict(zip(held, _main_weights_and_states(model, optimizer)))
        shards = dict(zip(held, _shards(model, optimizer)))
        for index in held:
            if index != 0:
                _assert_main_weights_and_moments_equal([after[index]], [expected[index]])
            elif fresh:
                kept = after[index]
                _assert_bitwise_equal(
                    [kept],
                    [
                        {
                            key: (
                                shards[index].float()
                                if key == "param"
                                else torch.zeros_like(kept[key])
                            )
                            for key in kept
                        }
                    ],
                )
            else:
                _assert_bitwise_equal([after[index]], [before[held.index(index)]])
        assert torch.equal(model.weights[0], fresh_weights)
    finally:
        Utils.destroy_model_parallel()


def _even_params_and_tied_main_weights(model, optimizer):
    """Clear the lowest bit of every model param, alike on every rank, and set the fp32 main
    weights of `optimizer`, which keeps them without `store_param_remainders`, to the ties that
    round to those params to nearest even. `split_main_param` rounds a tie away from zero, so
    every main weight splits into the next param."""
    for param in model.parameters():
        param.detach().view(torch.int16).bitwise_and_(~1)
    for group in optimizer.optimizer.param_groups:
        for shard in group["params"]:
            assert shard.dtype == torch.bfloat16
            bits = shard.detach().view(torch.int16).to(torch.int32) << 16 | 0x8000
            optimizer.optimizer.set_scaled_state(shard, "master_param", bits.view(torch.float32))


@pytest.mark.parametrize("overlap_param_gather", [False, True])
@pytest.mark.parametrize("sharding_type", ["dp_zero", "fully_reshardable"])
def test_a_load_that_splits_main_weights_sets_the_params_of_every_rank(
    tmp_path_dist_ckpt, sharding_type, overlap_param_gather
):
    """Main weights saved without `store_param_remainders` and loaded with it split into the
    params FusedAdam keeps for them, which differ from the saved params on a tie. Every DP rank
    holds those params after the load, not only the rank whose shard holds the main weights,
    also where the param all-gather otherwise overlaps the forward pass."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(False, _weights(seed=1))
        _step(saved_model, saved_optimizer, seed=0)
        _even_params_and_tied_main_weights(saved_model, saved_optimizer)
        saved = _main_weights_and_states(saved_model, saved_optimizer)
        model, optimizer = _model_and_optimizer(
            True, [param.detach() for param in saved_model.parameters()], overlap_param_gather
        )
        _save_and_load(
            saved_model, saved_optimizer, model, optimizer, sharding_type, tmp_path_dist_ckpt
        )
        _assert_bitwise_equal(_main_weights_and_states(model, optimizer), saved)
        for param, saved_param in zip(model.parameters(), saved_model.parameters()):
            # The next bf16 value away from zero: the bits of the magnitude plus one.
            next_param = saved_param.detach().view(torch.int16) + 1
            assert torch.equal(param.detach().view(torch.int16), next_param)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("in_flight", [False, True])
def test_a_load_gathers_the_bucket_groups_of_its_own_buffers(in_flight):
    """After a load that splits main weights into other params, each `DistributedOptimizer` of a
    chain gathers the bucket groups of its own buffers, dense or expert, and none of another
    optimizer's, such as the buckets of a layer-wise optimizer. A gather still in flight, which a
    forced sync only waits for, lands first, and the params are gathered again."""
    buffers = {name: SimpleNamespace(buckets=[object(), object()]) for name in ("dense", "expert")}
    layer_wise = SimpleNamespace(buckets=[object()], param_gather_handle=None)
    groups = {
        name: SimpleNamespace(buckets=buffer.buckets, param_gather_handle=None)
        for name, buffer in buffers.items()
    }
    gathered = []

    def start_bucket_group_param_sync(group, force_sync):
        gathered.append((group, force_sync))
        group.param_gather_handle = None

    model_chunk = SimpleNamespace(
        bucket_groups=[groups["dense"], layer_wise],
        expert_parallel_bucket_groups=[groups["expert"]],
        _start_bucket_group_param_sync=start_bucket_group_param_sync,
    )
    for name, buffer in buffers.items():
        optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
        optimizer.buffers, optimizer.model_chunks = [buffer], [model_chunk]
        gathered.clear()
        for group in (*groups.values(), layer_wise):
            group.param_gather_handle = object() if in_flight else None
        optimizer._gather_params_split_on_load()
        assert gathered == [(groups[name], True)] * (2 if in_flight else 1)


def _stand_in_optimizer(
    params, store_param_remainders=True, master_dtype=torch.float32, precision_aware=True, bf16=True
):
    """A `DistributedOptimizer` over buffers of `params` without a model, for the rules that read
    only its configuration and params. FusedAdam keeps remainders only with fp32 master copies."""
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.config = SimpleNamespace(
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=precision_aware, bf16=bf16
    )
    optimizer.optimizer = SimpleNamespace(
        store_param_remainders=(
            store_param_remainders and precision_aware and master_dtype == torch.float32
        ),
        name_to_dtype_map={"master_param": master_dtype},
    )
    optimizer.buffers = [
        SimpleNamespace(param_dtype=dtype, params=[p for p in params if p.dtype == dtype])
        for dtype in dict.fromkeys(param.dtype for param in params)
    ]
    return optimizer


# The params of one rank: bf16 only, bf16 and quantized, or no bf16 at all.
_RANK_PARAMS = ("bf16", "bf16 and quantized", "fp32")


def _rank_params(name, monkeypatch):
    bf16, quantized = torch.zeros(4, dtype=torch.bfloat16), torch.zeros(4, dtype=torch.bfloat16)
    monkeypatch.setattr(
        DistributedOptimizer,
        "_is_distopt_quantized_param",
        classmethod(lambda cls, tensor: tensor is quantized),
    )
    return {
        "bf16": [bf16],
        "bf16 and quantized": [bf16, quantized],
        "fp32": [torch.zeros(4, dtype=torch.float32)],
    }[name]


@pytest.mark.parametrize("rank_params", _RANK_PARAMS)
def test_a_checkpoint_records_remainders_by_the_configuration(monkeypatch, rank_params):
    """Global rank 0 saves the record for every rank, so the configuration alone decides it: a
    bf16 run with `store_param_remainders` records remainders on a rank whose params are partly
    quantized, or not bf16, as on one whose params are all bf16."""
    params = _rank_params(rank_params, monkeypatch)
    assert _stand_in_optimizer(params)._records_param_remainders() is True
    for optimizer in (
        _stand_in_optimizer(params, store_param_remainders=False),
        _stand_in_optimizer(params, master_dtype=torch.float16),
        _stand_in_optimizer(params, precision_aware=False),
        _stand_in_optimizer(params, bf16=False),
    ):
        assert optimizer._records_param_remainders() is False


@pytest.mark.parametrize("rank_params", _RANK_PARAMS)
def test_only_an_optimizer_that_joins_remainders_loads_a_checkpoint_of_them(
    monkeypatch, rank_params
):
    """Recorded remainders join with the params into main weights in an optimizer with fp32
    master copies, precision-aware or not; another one rejects them, as a run with remainders
    rejects main weights truncated to them. The record and the configuration decide it, so every
    rank loads or rejects alike, whatever params it holds."""
    params = _rank_params(rank_params, monkeypatch)
    for optimizer in (
        _stand_in_optimizer(params),
        _stand_in_optimizer(params, store_param_remainders=False),
        _stand_in_optimizer(params, precision_aware=False),
    ):
        assert optimizer._param_remainders_in_param_state("dp_reshardable", True) is True
    with pytest.raises(RuntimeError, match="Only an optimizer with fp32 master copies"):
        _stand_in_optimizer(params, master_dtype=torch.float16)._param_remainders_in_param_state(
            "dp_reshardable", True
        )
    with pytest.raises(RuntimeError, match="which truncates them"):
        _stand_in_optimizer(params)._param_remainders_in_param_state("dp_reshardable", False)
    for optimizer in (
        _stand_in_optimizer(params, store_param_remainders=False),
        _stand_in_optimizer(params, bf16=False),
    ):
        assert optimizer._param_remainders_in_param_state("dp_reshardable", False) is False


_UNRECORDED = "the load is right only if the checkpoint was saved with store_param_remainders on"


def test_only_a_load_that_cannot_tell_remainders_from_truncated_main_weights_warns(caplog):
    """A checkpoint without the record loads as before. Where the format holds the master copies
    in the dtype they were kept in and the optimizer keeps int16 remainders, torch DCP casts fp32
    main weights to them as well, which only the record could tell, so DP rank 0 warns; the
    configuration decides it, alike on every rank."""
    params = [torch.zeros(4, dtype=torch.bfloat16)]

    def warns(optimizer, sharding_type, data_parallel_rank=0):
        optimizer.data_parallel_group = SimpleNamespace(rank=lambda: data_parallel_rank)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            assert optimizer._param_remainders_in_param_state(sharding_type, None) is None
        return _UNRECORDED in caplog.text

    assert warns(_stand_in_optimizer(params), "dp_reshardable")
    assert warns(_stand_in_optimizer(params), "fully_sharded_model_space")
    assert not warns(_stand_in_optimizer(params), "dp_reshardable", data_parallel_rank=1)
    for sharding_type in ("fully_reshardable", "dp_zero_gather_scatter"):
        assert not warns(_stand_in_optimizer(params), sharding_type)
    for optimizer in (
        _stand_in_optimizer(params, store_param_remainders=False),
        _stand_in_optimizer(params, master_dtype=torch.float16),
        _stand_in_optimizer(params, bf16=False),
    ):
        assert not warns(optimizer, "dp_reshardable")


def test_a_param_state_of_remainders_joins_into_the_main_weights_they_were_split_from():
    """Int16 remainders cast to fp32 join with the param into the main weights they were split
    from, in a load whose param states hold remainders. Main weights load as they are, also in
    such a load, as FusedAdam keeps the master copy of a quantized param in fp32."""
    main = _fp32_with_every_low_half([0x3F80, 0xBF7F, 0x4049])
    param, remainder = split_main_param(main)
    optimizer = _stand_in_optimizer([param])
    optimizer._load_in_progress = distrib_optimizer._MainParamLoad(fp32_param_states=True)
    optimizer._load_in_progress.holds_remainders = True
    joined = optimizer._main_weights_from_param_state(param, remainder.float())
    assert torch.equal(joined.view(torch.int32), main.view(torch.int32))
    for holds_remainders in (True, False):
        optimizer._load_in_progress.holds_remainders = holds_remainders
        loaded = optimizer._main_weights_from_param_state(param, main)
        assert torch.equal(loaded.view(torch.int32), main.view(torch.int32))


@pytest.mark.parametrize("load_remainders", [False, True])
@pytest.mark.parametrize("save_remainders", [False, True])
def test_a_dp_reshardable_checkpoint_loads_its_master_copies_across_settings(
    tmp_path_dist_ckpt, save_remainders, load_remainders
):
    """A dp_reshardable checkpoint saves the master copies in the dtype the optimizer keeps them
    in and records whether that is int16 remainders. Remainders that torch DCP casts to the fp32
    master copies of a run without them join with the loaded params into the main weights. Main
    weights that it casts to the int16 master copies of a run with them are truncated, and the
    load is rejected."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(save_remainders, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            load_remainders, [param.detach() for param in saved_model.parameters()]
        )
        args = (saved_model, saved_optimizer, model, optimizer, "dp_reshardable")
        if load_remainders and not save_remainders:
            with pytest.raises(RuntimeError, match="which truncates them"):
                _save_and_load(*args, tmp_path_dist_ckpt)
            return
        _save_and_load(*args, tmp_path_dist_ckpt)
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
    finally:
        Utils.destroy_model_parallel()


def test_a_dp_reshardable_checkpoint_without_the_record_warns_and_gathers_nothing(
    tmp_path_dist_ckpt, monkeypatch, caplog
):
    """A dp_reshardable checkpoint of remainders without the record, loaded into a run that keeps
    them, loads them as they were saved. The load splits no main weights, so it gathers no
    params, and DP rank 0 warns that only the record could tell them from truncated main
    weights."""
    gathered = []
    monkeypatch.setattr(
        DistributedOptimizer, "_gather_params_split_on_load", lambda optimizer: gathered.append(1)
    )
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(True, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            True, [param.detach() for param in saved_model.parameters()]
        )
        args = (saved_model, saved_optimizer, model, optimizer, "dp_reshardable")
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(*args, tmp_path_dist_ckpt, recorded=False)
        assert (_UNRECORDED in caplog.text) == (optimizer.data_parallel_group.rank() == 0)
        assert gathered == []
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_a_dp_reshardable_checkpoint_of_remainders_loads_into_other_optimizers(
    tmp_path_dist_ckpt, cpu_offload
):
    """Remainders that torch DCP casts to the fp32 main weights of an optimizer that is not
    precision-aware, or of a `HybridDeviceOptimizer` (optimizer CPU offload), join with the
    loaded params into the main weights."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(True, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            False,
            [param.detach() for param in saved_model.parameters()],
            precision_aware=cpu_offload,
            cpu_offload=cpu_offload,
        )
        assert isinstance(optimizer.optimizer, HybridDeviceOptimizer) == cpu_offload
        args = (saved_model, saved_optimizer, model, optimizer, "dp_reshardable")
        _save_and_load(*args, tmp_path_dist_ckpt)
        _assert_main_weights_and_moments_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
    finally:
        Utils.destroy_model_parallel()


def _ones_as_main_weights(optimizer):
    """Set the fp32 main weights of `optimizer`, which keeps them without
    `store_param_remainders`, to 1.0, as norm weights are before the first step."""
    for group in optimizer.optimizer.param_groups:
        for shard in group["params"]:
            ones = torch.ones(shard.shape, dtype=torch.float32, device=shard.device)
            optimizer.optimizer.set_scaled_state(shard, "master_param", ones)


@pytest.mark.parametrize("load_remainders", [False, True])
@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize("sharding_type", ["dp_zero", "fully_reshardable"])
def test_only_a_checkpoint_without_the_record_is_read_for_remainders(
    tmp_path_dist_ckpt, sharding_type, recorded, load_remainders
):
    """A checkpoint that records what its param state holds, a distributed checkpoint or the
    torch-format file, loads main weights that are all integers over other model weights. Without
    the record, such main weights look like remainders saved in place of main weights, and they
    are joined with the params."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(False, _weights(seed=1))
        _step(saved_model, saved_optimizer, seed=0)
        _ones_as_main_weights(saved_optimizer)
        model, optimizer = _model_and_optimizer(load_remainders, _weights(seed=2))
        args = (saved_model, saved_optimizer, model, optimizer, sharding_type)
        _save_and_load(*args, tmp_path_dist_ckpt, recorded=recorded)
        # The record holds only for the load that read it, also one called directly.
        assert optimizer._load_in_progress is None
        states = _main_weights_and_states(model, optimizer)
        for state, shard in zip(states, _shards(model, optimizer)):
            ones = torch.ones_like(state["param"])
            expected = ones if recorded else join_param_remainder(shard, ones.to(torch.int16))
            assert torch.equal(state["param"].view(torch.int32), expected.view(torch.int32))
    finally:
        Utils.destroy_model_parallel()


_JOINED = "They were joined with the loaded model weights into the main weights"


@pytest.mark.parametrize("sharding_type", ["dp_zero", "fully_reshardable", "dp_reshardable"])
@pytest.mark.parametrize("precision_aware", [True, False])
def test_main_weights_without_the_record_load_as_they_are(
    tmp_path_dist_ckpt, caplog, sharding_type, precision_aware
):
    """A checkpoint of fp32 main weights saved before checkpoints recorded what their param state
    holds, as most checkpoints of a bf16 run are, loads them as they are over the model weights it
    was saved with, by an optimizer that is precision-aware or not: content detection finds no
    remainders and joins nothing."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(
            False, _weights(seed=1), precision_aware=precision_aware
        )
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            False,
            [param.detach() for param in saved_model.parameters()],
            precision_aware=precision_aware,
        )
        args = (saved_model, saved_optimizer, model, optimizer, sharding_type, tmp_path_dist_ckpt)
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(*args, recorded=False)
        assert _JOINED not in caplog.text
        _assert_main_weights_and_moments_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
        for param, saved_param in zip(model.parameters(), saved_model.parameters()):
            assert torch.equal(param.detach().view(torch.int16), saved_param.view(torch.int16))
    finally:
        Utils.destroy_model_parallel()


def test_states_set_outside_a_load_are_set_as_given():
    """Outside a load, as for a caller that sets the states itself, the fp32 "param" state of a
    bf16 param is set as given: it is not read for remainders or joined with the param, though
    it is integers that the params are not a rounding of."""
    Utils.initialize_model_parallel()
    try:
        model, optimizer = _model_and_optimizer(False, _weights(seed=1))
        _step(model, optimizer, seed=0)
        params = [param.detach().clone() for param in model.parameters()]
        for param in model.parameters():
            if param in optimizer.model_param_group_index_map:
                states = optimizer._get_main_param_and_optimizer_states(param)
                states["param"] = torch.full_like(states["param"], 7.0)
                optimizer._set_main_param_and_optimizer_states(param, states)
        for state in _main_weights_and_states(model, optimizer):
            assert torch.equal(state["param"], torch.full_like(state["param"], 7.0))
        for param, before in zip(model.parameters(), params):
            assert torch.equal(param.detach(), before)
    finally:
        Utils.destroy_model_parallel()


def test_a_load_acts_only_on_what_it_finds_after_one_that_raised(
    tmp_path_dist_ckpt, monkeypatch, caplog
):
    """A load that raised after it set some states, before `_finish_main_param_load`, has ended,
    also called directly, and leaves nothing of what it found, here remainders saved in place of
    main weights. The next load into the same optimizer acts only on what it finds itself, and
    finds none."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(True, _weights(seed=1))
        _step(saved_model, saved_optimizer, seed=0)
        model, optimizer = _model_and_optimizer(
            True, [param.detach() for param in saved_model.parameters()]
        )
        args = (saved_model, saved_optimizer, model, optimizer, "dp_zero", tmp_path_dist_ckpt)
        set_states = optimizer._set_main_param_and_optimizer_states

        def set_states_then_raise(model_param, tensors):
            set_states(model_param, tensors)
            raise KeyError("a state the checkpoint does not hold")

        with monkeypatch.context() as patch:
            patch.setattr(optimizer, "_set_main_param_and_optimizer_states", set_states_then_raise)
            with pytest.raises(KeyError, match="a state the checkpoint does not hold"):
                _save_and_load(*args, recorded=False, remainders_as_main_weights=True)
        assert optimizer._load_in_progress is None
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(*args)
        assert _JOINED not in caplog.text
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("found_on_rank_zero", [False, True])
def test_every_rank_gathers_the_params_after_a_load_that_can_split_main_weights(
    monkeypatch, found_on_rank_zero
):
    """Under `store_param_remainders`, every DP rank gathers the params after a load of a format
    that holds fp32 main weights, recorded or not, whatever its own shard held, and none after a
    load of a format that holds the master copies in the dtype they were kept in, which splits
    none: the format and the configuration decide it alike on every rank."""
    Utils.initialize_model_parallel()
    try:
        _, optimizer = _model_and_optimizer(True, _weights(seed=1))
        rank = optimizer.data_parallel_group.rank()
        gathered = []
        monkeypatch.setattr(optimizer, "_gather_params_split_on_load", lambda: gathered.append(1))
        for fp32_param_states, record, expected in (
            (True, False, [1]),
            (True, None, [1, 1]),
            (False, None, [1, 1]),
            (False, True, [1, 1]),
        ):
            load = distrib_optimizer._MainParamLoad(fp32_param_states)
            load.param_remainders = record
            load.found = record is None and found_on_rank_zero and rank == 0
            optimizer._load_in_progress = load
            optimizer._finish_main_param_load()
            optimizer._load_in_progress = None
            assert gathered == expected
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "sharding_type, load_remainders",
    [
        ("dp_zero", False),
        ("dp_zero", True),
        ("fully_reshardable", False),
        ("fully_reshardable", True),
        ("dp_reshardable", False),
    ],
)
def test_integer_main_weights_load_as_they_are_next_to_other_main_weights(
    tmp_path_dist_ckpt, caplog, sharding_type, load_remainders
):
    """A checkpoint of main weights without the record, in which one param keeps integer values
    (1.0, as an untouched norm weight), loads them as they are over other model weights than it
    was saved with: the other main weights that a rank loads with them are not integers, so they
    are main weights too, and nothing is joined."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(False, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        # The 1-D param, which the rank that holds it holds with a part of a matrix.
        norm = list(saved_model.parameters())[-1]
        if norm in saved_optimizer.model_param_group_index_map:
            group_index, group_order = saved_optimizer.model_param_group_index_map[norm]
            shard = saved_optimizer.optimizer.param_groups[group_index]["params"][group_order]
            saved_optimizer.optimizer.set_scaled_state(
                shard, "master_param", torch.ones(shard.shape, device=shard.device)
            )
        saved = _main_weights_and_states(saved_model, saved_optimizer)
        model, optimizer = _model_and_optimizer(load_remainders, _weights(seed=2))
        args = (saved_model, saved_optimizer, model, optimizer, sharding_type, tmp_path_dist_ckpt)
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(*args, recorded=False)
        assert _JOINED not in caplog.text
        _assert_main_weights_and_moments_equal(_main_weights_and_states(model, optimizer), saved)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "sharding_type, load_remainders, precision_aware",
    [
        ("dp_zero", False, True),
        ("dp_zero", True, True),
        ("fully_reshardable", False, True),
        ("fully_reshardable", True, True),
        ("fully_reshardable", False, False),
        ("dp_reshardable", False, True),
        ("dp_reshardable", False, False),
    ],
)
def test_joins_remainders_saved_in_place_of_main_weights(
    tmp_path_dist_ckpt, monkeypatch, caplog, sharding_type, load_remainders, precision_aware
):
    """A checkpoint that saved the int16 remainders cast to fp32 in place of the main weights, as
    these formats did under `store_param_remainders` before they joined the main weights and
    recorded it, loads the main weights that the remainders and the model weights join into, in
    either setting and into an optimizer that is not precision-aware. So does a dp_reshardable
    checkpoint of remainders without the record, which torch DCP casts to the fp32 main weights
    of a run without them, also when the load checks and joins them in chunks smaller than a
    shard. The model weights stay as they were loaded, and each rank says what it joined."""
    monkeypatch.setattr(distrib_optimizer, "_REMAINDER_CHUNK_NUMEL", 1000)
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(True, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        model, optimizer = _model_and_optimizer(
            load_remainders,
            [param.detach() for param in saved_model.parameters()],
            precision_aware=precision_aware,
        )
        args = (saved_model, saved_optimizer, model, optimizer, sharding_type, tmp_path_dist_ckpt)
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(*args, recorded=False, remainders_as_main_weights=True)
        assert _JOINED in caplog.text
        _assert_main_weights_and_moments_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(saved_model, saved_optimizer),
        )
        for param, saved_param in zip(model.parameters(), saved_model.parameters()):
            assert torch.equal(param.detach().view(torch.int16), saved_param.view(torch.int16))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("sharding_type", ["dp_zero", "fully_reshardable"])
def test_master_copies_of_another_dtype_take_the_main_weights_that_remainders_join_into(
    tmp_path_dist_ckpt, caplog, sharding_type
):
    """A precision-aware optimizer with fp16 master copies sets, from a checkpoint that saved the
    int16 remainders cast to fp32 in place of the main weights without the record, the main
    weights that they and the model weights join into, cast to its master copies, as it sets
    them from a checkpoint of those main weights, and not the remainders."""
    Utils.initialize_model_parallel()
    try:
        saved_model, saved_optimizer = _model_and_optimizer(True, _weights(seed=1))
        for seed in range(3):
            _step(saved_model, saved_optimizer, seed)
        weights = [param.detach() for param in saved_model.parameters()]
        reference_model, reference = _model_and_optimizer(
            False, weights, main_params_dtype=torch.float16
        )
        model, optimizer = _model_and_optimizer(False, weights, main_params_dtype=torch.float16)
        _save_and_load(
            saved_model,
            saved_optimizer,
            reference_model,
            reference,
            sharding_type,
            tmp_path_dist_ckpt,
        )
        with caplog.at_level(logging.WARNING, logger=distrib_optimizer.__name__):
            _save_and_load(
                saved_model,
                saved_optimizer,
                model,
                optimizer,
                sharding_type,
                tmp_path_dist_ckpt,
                recorded=False,
                remainders_as_main_weights=True,
            )
        assert _JOINED in caplog.text
        _assert_bitwise_equal(
            _main_weights_and_states(model, optimizer),
            _main_weights_and_states(reference_model, reference),
        )
    finally:
        Utils.destroy_model_parallel()
