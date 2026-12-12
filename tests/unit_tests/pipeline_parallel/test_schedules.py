# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from packaging import version
from pytest_mock import mocker

import megatron.core.pipeline_parallel.schedules as schedule
from megatron.core import ModelParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.pipeline_parallel.multimodule_communicator import MultiModulePipelineCommunicator
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.transformer.cuda_graphs import (
    convert_te_cuda_graph_schedule_table_to_order,
    get_te_cuda_graph_overlap_moe_expert_parallel_comm_order,
)
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from tests.unit_tests.test_utilities import Utils

rank = Utils.rank


@pytest.fixture(autouse=True)
def reset_dsa_loss_scale():
    yield
    DSAIndexerLossAutoScaler.main_loss_backward_scale = None


def test_reset_activation_offload_uses_language_model_group(mocker):
    reset = mocker.patch.object(schedule.off_interface, "reset")
    language_group = object()
    collection = MultiModuleProcessGroupCollection(
        module_pgs={
            "encoder_1": object(),
            "encoder_2": object(),
            "llm": SimpleNamespace(tp_dp_cp=language_group),
        },
        language_model_module_name="llm",
    )
    schedule._reset_activation_offload(collection)
    reset.assert_called_once_with(process_group=language_group)

    reset.reset_mock()
    collection = MultiModuleProcessGroupCollection(
        module_pgs={"encoder_1": object(), "encoder_2": object()}
    )
    schedule._reset_activation_offload(collection)
    reset.assert_not_called()


def _populate_embedding_and_position_groups(pp_group):
    """Create *new* embedding-related process groups from *pp_group* ranks."""

    pp_ranks = sorted(dist.get_process_group_ranks(pp_group))

    pos_embd_ranks = [pp_ranks[0]]
    embd_ranks = [pp_ranks[0]]
    if pp_ranks[-1] != pp_ranks[0]:
        embd_ranks.append(pp_ranks[-1])

    pos_embd_pg = dist.new_group(ranks=pos_embd_ranks)
    embd_pg = dist.new_group(ranks=embd_ranks)

    return pos_embd_pg, embd_pg


def test_get_forward_backward_func():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
    assert schedule.get_forward_backward_func() == schedule.forward_backward_no_pipelining
    Utils.destroy_model_parallel()
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=4)
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_without_interleaving
    )
    Utils.destroy_model_parallel()
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
    )
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_with_interleaving
    )
    Utils.destroy_model_parallel()
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=4,
    )
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_with_interleaving
    )
    Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "first_val_step, forward_only, expected",
    [
        (None, False, True),  # training
        (False, False, True),  # first_val_step does not apply to training
        (None, True, True),
        (True, True, True),
        (False, True, False),  # validation after its first step
    ],
)
def test_check_first_val_step(first_val_step, forward_only, expected):
    check = schedule.check_first_val_step
    assert check(first_val_step, forward_only, True) is expected
    # A microbatch that is not the first of its call never counts.
    assert check(first_val_step, forward_only, False) is False
    # A later call of an optimizer step has no first microbatch.
    assert check(first_val_step, forward_only, True, is_first_fwd_bwd_per_step=False) is False


class _FakeQuantizedModel(torch.nn.Module):
    """Stands in for a quantized Transformer Engine model: the weight gradient of a first
    microbatch is written over ``main_grad``, every other one is added to it."""

    model_type = 'unit-test'

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelParallelConfig(pipeline_model_parallel_size=1)
        self.is_first_microbatch = False
        self.main_grad = 0

    def set_is_first_microbatch(self):
        self.is_first_microbatch = True

    def set_input_tensor(self, input_tensor):
        pass

    def forward(self, weight_grad):
        self.main_grad = weight_grad if self.is_first_microbatch else self.main_grad + weight_grad
        self.is_first_microbatch = False
        return torch.zeros(1)


class _StopSchedule(Exception):
    """Raised by a fake to leave a schedule once its first microbatch decision is known."""


@pytest.mark.parametrize("num_microbatches", [1, 3])  # final microbatch only, loop + final
@pytest.mark.parametrize("is_first_fwd_bwd_per_step", [True, False])
def test_no_pipelining_later_call_of_a_step_keeps_gradients_of_earlier_call(
    monkeypatch, num_microbatches, is_first_fwd_bwd_per_step
):
    def forward_step_func(data_iterator, model):
        def loss_func(output_tensor):
            return 0, {}

        return model(next(data_iterator)), loss_func

    monkeypatch.setattr(schedule, "backward_step", lambda *_args, **_kwargs: None)
    model = _FakeQuantizedModel()
    pg_collection = SimpleNamespace(tp=None, cp=SimpleNamespace(size=lambda: 1))

    first_call = list(range(1, num_microbatches + 1))
    second_call = [10 * weight_grad for weight_grad in first_call]
    for weight_grads, is_first in ((first_call, True), (second_call, is_first_fwd_bwd_per_step)):
        schedule.forward_backward_no_pipelining(
            forward_step_func=forward_step_func,
            data_iterator=iter(weight_grads),
            model=model,
            num_microbatches=num_microbatches,
            seq_length=None,
            micro_batch_size=None,
            is_first_fwd_bwd_per_step=is_first,
            pg_collection=pg_collection,
        )

    # A second call that is itself the first of a step starts over.
    expected = sum(second_call) + (0 if is_first_fwd_bwd_per_step else sum(first_call))
    assert model.main_grad == expected


@pytest.mark.parametrize("is_first_fwd_bwd_per_step", [True, False])
def test_no_pipelining_overlap_schedule_gets_is_first_fwd_bwd_per_step(
    monkeypatch, is_first_fwd_bwd_per_step
):
    checks = []

    def fake_combined_schedule(*args):
        checks.append(args[-1])  # check_first_val_step with all but the condition bound
        return args[6], args[12]  # forward_data_store, total_num_tokens

    monkeypatch.setattr(
        schedule, "combined_1f1b_schedule_for_no_pipelining", fake_combined_schedule
    )
    model = _FakeQuantizedModel()
    model.config.overlap_moe_expert_parallel_comm = True

    schedule.forward_backward_no_pipelining(
        forward_step_func=None,
        data_iterator=None,
        model=model,
        num_microbatches=2,
        seq_length=None,
        micro_batch_size=None,
        is_first_fwd_bwd_per_step=is_first_fwd_bwd_per_step,
        pg_collection=SimpleNamespace(tp=None, cp=SimpleNamespace(size=lambda: 1)),
    )

    assert checks[0](True) is is_first_fwd_bwd_per_step


@pytest.mark.parametrize("pipeline_stages", [1, 2])  # first microbatch in steady state, in warmup
@pytest.mark.parametrize("is_first_fwd_bwd_per_step", [True, False])
def test_pipelining_without_interleaving_forwards_is_first_fwd_bwd_per_step(
    monkeypatch, pipeline_stages, is_first_fwd_bwd_per_step
):
    first_microbatch_flags = []

    def fake_forward_step(*_args, is_first_microbatch, **_kwargs):
        first_microbatch_flags.append(is_first_microbatch)
        return torch.tensor(1.0), torch.tensor(0)

    monkeypatch.setattr(schedule, "forward_step", fake_forward_step)
    monkeypatch.setattr(schedule, "backward_step", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(schedule, "deallocate_output_tensor", lambda *_args: None)

    model = _FakeQuantizedModel()
    model.config.variable_seq_lengths = True
    communicator = SimpleNamespace(
        config=model.config,
        total_stages=pipeline_stages,
        current_stage=0,
        is_pp_first_stage=True,
        is_pp_last_stage=pipeline_stages == 1,
        recv_forward=lambda *_args: None,
        send_forward=lambda *_args: None,
        send_forward_recv_backward=lambda *_args: None,
        send_backward_recv_forward=lambda *_args: None,
        recv_backward=lambda *_args: None,
        send_backward=lambda *_args: None,
    )
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SimpleNamespace(size=lambda: 1)
    pg_collection.cp = SimpleNamespace(size=lambda: 1)

    schedule.forward_backward_pipelining_without_interleaving(
        forward_step_func=None,
        data_iterator=None,
        model=model,
        num_microbatches=2,
        seq_length=1,
        micro_batch_size=1,
        is_first_fwd_bwd_per_step=is_first_fwd_bwd_per_step,
        p2p_communicator=communicator,
        pg_collection=pg_collection,
    )

    assert first_microbatch_flags == [is_first_fwd_bwd_per_step, False]


@pytest.mark.parametrize("overlap_moe_expert_parallel_comm", [False, True])
@pytest.mark.parametrize("is_first_fwd_bwd_per_step", [True, False])
def test_pipelining_with_interleaving_forwards_is_first_fwd_bwd_per_step(
    monkeypatch, overlap_moe_expert_parallel_comm, is_first_fwd_bwd_per_step
):
    # Both fakes stop the schedule at its first forward, which is a first microbatch.
    def stop_at_forward_step(*_args, is_first_microbatch, **_kwargs):
        raise _StopSchedule(is_first_microbatch)

    def stop_at_combined_schedule(*args, **_kwargs):
        raise _StopSchedule(args[12](True))  # check_first_val_step with the condition unbound

    monkeypatch.setattr(schedule, "forward_step", stop_at_forward_step)
    monkeypatch.setattr(
        schedule, "combined_1f1b_schedule_for_interleaved_pipelining", stop_at_combined_schedule
    )

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4,
        sequence_parallel=False,
        pipeline_dtype=torch.float,
        virtual_pipeline_model_parallel_size=2,
    )
    config.hidden_size = 8
    config.overlap_moe_expert_parallel_comm = overlap_moe_expert_parallel_comm
    communicator = SimpleNamespace(
        config=config,
        pp_group=SimpleNamespace(rank=lambda: 0, size=lambda: 4),
        virtual_pipeline_model_parallel_size=2,
        recv_forward=lambda *_args: None,
    )
    pg_collection = SimpleNamespace(
        tp=SimpleNamespace(size=lambda: 1), cp=SimpleNamespace(size=lambda: 1)
    )

    with pytest.raises(_StopSchedule) as stopped:
        schedule.forward_backward_pipelining_with_interleaving(
            forward_step_func=None,
            data_iterator=[None, None],
            model=[_FakeQuantizedModel(config), _FakeQuantizedModel(config)],
            num_microbatches=8,
            seq_length=8,
            micro_batch_size=1,
            is_first_fwd_bwd_per_step=is_first_fwd_bwd_per_step,
            p2p_communicator=communicator,
            pg_collection=pg_collection,
        )

    assert stopped.value.args[0] is is_first_fwd_bwd_per_step


def test_deallocate_output_tensor():
    out = torch.tensor([[1, 2, 3], [4, 5, 6]])
    schedule.deallocate_output_tensor(out)
    assert out.nelement() == 6


def test_deallocate_output_tensor_rejects_view():
    """The view guard is back: pseudo-freeing a view reclaims nothing."""
    base = torch.arange(6.0, requires_grad=True)
    out = base.view(2, 3)
    assert out._base is base
    with pytest.raises(AssertionError, match="counter-productive"):
        schedule.deallocate_output_tensor(out, deallocate_pipeline_outputs=True)


@pytest.mark.parametrize("calculate_per_token_loss,expected_scale", [(False, 6.0), (True, 3.0)])
def test_dsa_indexer_loss_scale_matches_schedule_cp_scaling(
    calculate_per_token_loss, expected_scale
):
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    config = SimpleNamespace(
        calculate_per_token_loss=calculate_per_token_loss,
        experimental_attention_variant_loss_scale_func=DSAIndexerLossAutoScaler.set_loss_scale,
        experimental_attention_variant='dsa',
        grad_scale_func=lambda tensor: tensor * 3.0,
        num_moe_experts=None,
        mtp_num_layers=None,
        timers=None,
    )
    forward_data_store = []

    def loss_func(output_tensor):
        return output_tensor.clone(), torch.tensor(4), {'loss_reduced': output_tensor.detach()}

    DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    schedule.forward_step_calc_loss(
        model=None,
        output_tensor=torch.tensor(8.0),
        loss_func=loss_func,
        config=config,
        vp_stage=None,
        collect_non_loss_data=False,
        num_microbatches=2,
        forward_data_store=forward_data_store,
        cp_group_size=4,
        is_last_stage=True,
    )

    torch.testing.assert_close(
        DSAIndexerLossAutoScaler.main_loss_backward_scale, torch.tensor([expected_scale])
    )


def test_dsa_indexer_loss_scale_accepts_dict_output_tensor():
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    config = SimpleNamespace(
        calculate_per_token_loss=True,
        experimental_attention_variant_loss_scale_func=DSAIndexerLossAutoScaler.set_loss_scale,
        experimental_attention_variant='dsa',
        grad_scale_func=lambda tensor: tensor * 5.0,
        num_moe_experts=None,
        mtp_num_layers=None,
        timers=None,
    )

    forward_data_store = []

    DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    schedule.forward_step_calc_loss(
        model=None,
        output_tensor={'loss': torch.tensor(8.0)},
        loss_func=None,
        config=config,
        vp_stage=None,
        collect_non_loss_data=False,
        num_microbatches=2,
        forward_data_store=forward_data_store,
        cp_group_size=4,
        is_last_stage=True,
    )

    assert len(forward_data_store) == 1
    torch.testing.assert_close(forward_data_store[0]['loss'], torch.tensor(8.0))
    torch.testing.assert_close(
        DSAIndexerLossAutoScaler.main_loss_backward_scale, torch.tensor([5.0])
    )


@pytest.mark.parametrize("variant", ["dsa", "dsv4_hybrid"])
def test_indexer_loss_scale_defaults_from_variant_without_mutating_config(variant):
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    config = SimpleNamespace(
        calculate_per_token_loss=True,
        experimental_attention_variant_loss_scale_func=None,
        experimental_attention_variant=variant,
        grad_scale_func=lambda tensor: tensor * 7.0,
        num_moe_experts=None,
        mtp_num_layers=None,
        timers=None,
    )

    DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    schedule.forward_step_calc_loss(
        model=None,
        output_tensor=torch.tensor(8.0),
        loss_func=None,
        config=config,
        vp_stage=None,
        collect_non_loss_data=False,
        num_microbatches=2,
        forward_data_store=[],
        cp_group_size=4,
        is_last_stage=True,
    )

    assert config.experimental_attention_variant_loss_scale_func is None
    torch.testing.assert_close(
        DSAIndexerLossAutoScaler.main_loss_backward_scale, torch.tensor([7.0])
    )


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    "pipeline_model_parallel_size,microbatch_group_size_per_vp_stage",
    [(1, 1), (2, 2), (2, 4), (4, 4), (4, 5), (8, 9), (8, 11)],
)
@pytest.mark.parametrize("num_microbatches", [8, 32])
@pytest.mark.parametrize("virtual_pipeline_model_parallel_size", [None, 2, 4, 8])
def test_get_pipeline_parallel_order(
    pipeline_model_parallel_size,
    virtual_pipeline_model_parallel_size,
    num_microbatches,
    microbatch_group_size_per_vp_stage,
):
    if pipeline_model_parallel_size == 1 and virtual_pipeline_model_parallel_size is not None:
        return

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
    )
    num_model_chunks = (
        virtual_pipeline_model_parallel_size
        if virtual_pipeline_model_parallel_size is not None
        else 1
    )

    _, _, num_warmup_microbatches, _ = schedule.get_pp_rank_microbatches(
        num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage, False
    )
    schedule_table = schedule.get_schedule_table(
        num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage
    )
    order = convert_te_cuda_graph_schedule_table_to_order(
        num_warmup_microbatches, num_model_chunks, schedule_table
    )

    assert max(order) == num_model_chunks
    assert len(order) == num_microbatches * num_model_chunks * 2
    order_cnt = {}
    accumulated_order = 0
    for o in order:
        order_cnt[o] = order_cnt.get(o, 0) + 1
        if o < 0:
            assert -o in order_cnt and order_cnt[-o] >= order_cnt[o]
        elif -o in order_cnt:
            assert order_cnt[-o] < order_cnt[o]
        accumulated_order += o
        assert accumulated_order >= 0
    assert accumulated_order == 0
    assert 0 not in order_cnt
    for k, v in order_cnt.items():
        assert -k in order_cnt and order_cnt[-k] == v

    layers_per_chunk = 2
    num_layers_per_chunk = [layers_per_chunk] * num_model_chunks
    # disable wgrad compute
    overlapped_order, chunk_id_list = get_te_cuda_graph_overlap_moe_expert_parallel_comm_order(
        order, num_layers_per_chunk, False
    )
    assert max(overlapped_order) == num_model_chunks * layers_per_chunk
    assert len(overlapped_order) == len(order) * layers_per_chunk
    assert len(chunk_id_list) == len(overlapped_order)
    order_cnt = {}
    accumulated_order = 0
    for o in overlapped_order:
        order_cnt[o] = order_cnt.get(o, 0) + 1
        if o < 0:
            assert -o in order_cnt and order_cnt[-o] >= order_cnt[o]
        elif -o in order_cnt:
            assert order_cnt[-o] < order_cnt[o]
        accumulated_order += o
        assert accumulated_order >= 0
    assert accumulated_order == 0

    # enable wgrad compute
    overlapped_order, chunk_id_list = get_te_cuda_graph_overlap_moe_expert_parallel_comm_order(
        order, num_layers_per_chunk, True
    )
    assert max(overlapped_order) == num_model_chunks * layers_per_chunk
    assert len(overlapped_order) == len(order) * layers_per_chunk * 3 // 2
    assert len(chunk_id_list) == len(overlapped_order)
    from math import ceil

    order_cnt = {}
    accumulated_order = 0
    prev_o = 0
    for o in overlapped_order:
        if ceil(o) != o:
            assert prev_o - 0.5 == o
        else:
            order_cnt[o] = order_cnt.get(o, 0) + 1
            if o < 0:
                assert -o in order_cnt and order_cnt[-o] >= order_cnt[o]
            elif -o in order_cnt:
                assert order_cnt[-o] < order_cnt[o]
        accumulated_order += o
        prev_o = o
    assert accumulated_order < 0

    Utils.destroy_model_parallel()


def test_forward_backward_func_without_pipeline_parallel(mocker):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)

    def forward_step_func(data_iterator, model):
        import os

        rank = int(os.environ['LOCAL_RANK'])
        dummy_data = torch.ones(1, 4)

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return model(dummy_data), loss_func

    model = torch.nn.Linear(4, 1)
    model.model_type = 'unit-test'

    def set_input_tensor(input_tensor):
        return None

    model.set_input_tensor = set_input_tensor

    forward_backward_func = get_forward_backward_func()
    assert schedule.get_forward_backward_func() == schedule.forward_backward_no_pipelining

    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
    config = ModelParallelConfig(pipeline_model_parallel_size=1)
    model.config = config

    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=range(0, 100),
        model=[model],
        num_microbatches=4,
        seq_length=None,
        micro_batch_size=None,
        forward_only=True,
    )

    loss_reduced_expected = [
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
    ]

    for i, j in zip(losses_reduced, loss_reduced_expected):
        assert i['loss_reduced'] == j['loss_reduced']
    Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "communicator_base,module_first_stage,pipeline_stages",
    [
        (P2PCommunicator, None, 1),
        (MultiModulePipelineCommunicator, True, 1),
        (MultiModulePipelineCommunicator, True, 2),
    ],
)
def test_schedule_enables_grad_sync_on_first_stage(
    monkeypatch, communicator_base, module_first_stage, pipeline_stages
):
    events = []

    @contextmanager
    def no_sync():
        events.append("enter_no_sync")
        try:
            yield
        finally:
            events.append("exit_no_sync")

    config = SimpleNamespace(
        overlap_p2p_comm=False,
        variable_seq_lengths=True,
        finalize_model_grads_func=None,
        timers=None,
        no_sync_func=no_sync,
        num_microbatches_with_partial_activation_checkpoints=None,
        deallocate_pipeline_outputs=False,
        grad_sync_func=lambda _parameters: events.append("grad_sync"),
        calculate_per_token_loss=False,
    )
    model = SimpleNamespace(config=config, parameters=lambda: [])

    is_multimodule = communicator_base is MultiModulePipelineCommunicator

    class FakeCommunicator(communicator_base):
        total_stages = pipeline_stages
        current_stage = 0
        is_pp_first_stage = not is_multimodule
        is_pp_last_stage = True

        def __init__(self):
            self.config = config
            if is_multimodule:
                self.rank_module_map = {"llm": SimpleNamespace(bridge_comms_as_dest_module=[])}

        def is_module_pp_first_stage(self, _module_name):
            return module_first_stage

        @staticmethod
        def recv_forward(*_args):
            return {"llm": None} if is_multimodule else None

        @staticmethod
        def send_forward_recv_backward(*_args):
            return None

        @staticmethod
        def send_forward(*_args):
            return None

        @staticmethod
        def recv_backward(*_args):
            return None

        @staticmethod
        def send_backward(*_args):
            return None

    monkeypatch.setattr(
        schedule,
        "forward_step",
        lambda *_args, **_kwargs: (
            {"llm": torch.tensor(1.0)} if is_multimodule else torch.tensor(1.0),
            torch.tensor(0),
        ),
    )
    monkeypatch.setattr(
        schedule, "backward_step", lambda *_args, **_kwargs: events.append("backward") or None
    )
    monkeypatch.setattr(
        schedule,
        "backward_step_multimodule",
        lambda *_args, **_kwargs: events.append("backward") or {"llm": None},
    )
    monkeypatch.setattr(schedule, "deallocate_output_tensor", lambda *_args: None)
    real_zeros = torch.zeros
    monkeypatch.setattr(
        schedule.torch,
        "zeros",
        lambda *args, **kwargs: real_zeros(
            *args, **{key: value for key, value in kwargs.items() if key != "device"}
        ),
    )

    if is_multimodule:
        pg_collection = SimpleNamespace(
            has_language_model=lambda: False, language_model_module_name=None
        )
    else:
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = SimpleNamespace(size=lambda: 1)
        pg_collection.cp = SimpleNamespace(size=lambda: 1)

    schedule.forward_backward_pipelining_without_interleaving(
        forward_step_func=None,
        data_iterator=None,
        model=model,
        num_microbatches=1,
        seq_length=1,
        micro_batch_size=1,
        p2p_communicator=FakeCommunicator(),
        pg_collection=pg_collection,
    )

    assert events == ["enter_no_sync", "exit_no_sync", "backward"]


def test_forward_backward_func_with_pipeline_parallel(mocker):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=4)

    def forward_step_func(data_iterator, model):
        import os

        rank = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return torch.rand(512, 8, 256).cuda(), loss_func

    model = torch.nn.Linear(4, 1)
    model.model_type = 'unit-test'

    def set_input_tensor(input_tensor):
        return None

    model.set_input_tensor = set_input_tensor

    forward_backward_func = get_forward_backward_func()
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_without_interleaving
    )

    sequence_length = 512
    micro_batch_size = 8
    hidden_size = 256

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4, sequence_parallel=False, pipeline_dtype=torch.float
    )
    config.hidden_size = hidden_size
    model.config = config

    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=None,
        model=[model],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        forward_only=True,
    )

    loss_reduced_expected = [
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
    ]
    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(losses_reduced)
        assert i['loss_reduced'] == j['loss_reduced']
    Utils.destroy_model_parallel()


@pytest.mark.internal
def test_forward_backward_func_with_interleaving(mocker):
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
    )

    def forward_step_func(data_iterator, model):
        import os

        rank = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return torch.rand(512, 8, 256).cuda(), loss_func

    model = torch.nn.Linear(4, 1)

    def set_input_tensor(input_tensor):
        return None

    model.set_input_tensor = set_input_tensor

    forward_backward_func = get_forward_backward_func()
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_with_interleaving
    )

    sequence_length = 512
    micro_batch_size = 8
    hidden_size = 256

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4,
        sequence_parallel=False,
        pipeline_dtype=torch.float,
        virtual_pipeline_model_parallel_size=2,
    )
    config.hidden_size = hidden_size
    model.config = config

    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)

    loss_reduced_expected = [
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
    ]

    model.model_type = ModelType.encoder_or_decoder
    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=[range(0, 100), range(0, 100)],
        model=[model, model],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=256,
        forward_only=True,
    )

    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(f"losses_reduced: {i} loss_reduced_expected: {j}")
        assert i['loss_reduced'] == j['loss_reduced']

    with pytest.raises(RuntimeError):
        model.model_type = ModelType.encoder_or_decoder
        forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=[range(0, 100), range(0, 100)],
            model=[model, model],
            num_microbatches=7,
            seq_length=sequence_length,
            micro_batch_size=micro_batch_size,
            decoder_seq_length=512,
            forward_only=True,
        )

    model.model_type = ModelType.encoder_or_decoder
    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=[range(0, 100), range(0, 100)],
        model=[model, model],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=sequence_length,
        forward_only=True,
    )

    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(f"losses_reduced: {i} loss_reduced_expected: {j}")
        assert i['loss_reduced'] == j['loss_reduced']

    Utils.destroy_model_parallel()


def test_forward_backward_func_with_interleaving_fixed_packed_p2p_shape(mocker):
    """Packed P2P buffers come from max_seqlen_per_dp_cp_rank without a shape exchange."""
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
    )
    try:
        packed_length, hidden_size = 16, 256
        mocker.patch.object(
            P2PCommunicator,
            "_communicate_shapes",
            side_effect=AssertionError("pipeline shape exchange should be skipped"),
        )
        received_shapes = []

        def forward_step_func(data_iterator, model):
            def loss_func(output_tensor):
                return 0, {'loss_reduced': 0}

            return torch.rand(packed_length, 1, hidden_size).cuda(), loss_func

        def set_input_tensor(input_tensor):
            if isinstance(input_tensor, list):
                input_tensor = input_tensor[0]
            if input_tensor is not None:
                received_shapes.append(tuple(input_tensor.shape))

        model = torch.nn.Linear(4, 1)
        model.set_input_tensor = set_input_tensor
        model.model_type = ModelType.encoder_or_decoder
        config = ModelParallelConfig(
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float,
            pipeline_p2p_fixed_shape=True,
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=packed_length,
            pad_packed_seq_alignment="max",
        )
        config.hidden_size = hidden_size
        model.config = config

        schedule.get_forward_backward_func()(
            forward_step_func=forward_step_func,
            data_iterator=[range(0, 100), range(0, 100)],
            model=[model, model],
            num_microbatches=8,
            # Unrelated to the packed activation on purpose: the fixed packed shape must not
            # be derived from seq_length or micro_batch_size.
            seq_length=512,
            micro_batch_size=8,
            forward_only=True,
        )

        assert received_shapes
        assert set(received_shapes) == {(packed_length, 1, hidden_size)}
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
def test_forward_backward_func_with_uneven_interleaving(mocker):
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
    )

    def forward_step_func(data_iterator, model):
        import os

        rank = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return torch.rand(512, 8, 256).cuda(), loss_func

    model_a = torch.nn.Linear(4, 1)
    model_b = torch.nn.Linear(8, 1)
    model_a.vp_stage = 0
    model_b.vp_stage = 1

    def set_input_tensor(input_tensor):
        return None

    model_a.set_input_tensor = set_input_tensor
    model_b.set_input_tensor = set_input_tensor

    forward_backward_func = get_forward_backward_func()
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_with_interleaving
    )

    sequence_length = 512
    micro_batch_size = 8
    hidden_size = 256

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4,
        sequence_parallel=False,
        pipeline_dtype=torch.float,
        virtual_pipeline_model_parallel_size=2,
    )
    config.hidden_size = hidden_size
    model_a.config = config
    model_b.config = config

    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)

    loss_reduced_expected = [
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
    ]

    model_a.model_type = ModelType.encoder_or_decoder
    model_b.model_type = ModelType.encoder_or_decoder
    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=[range(0, 100), range(0, 100)],
        model=[model_a, model_b],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=256,
        forward_only=True,
    )

    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(f"losses_reduced: {i} loss_reduced_expected: {j}")
        assert i['loss_reduced'] == j['loss_reduced']

    with pytest.raises(RuntimeError):
        model_a.model_type = ModelType.encoder_or_decoder
        model_b.model_type = ModelType.encoder_or_decoder
        forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=[range(0, 100)],
            model=[model_a, model_b],
            num_microbatches=7,
            seq_length=sequence_length,
            micro_batch_size=micro_batch_size,
            decoder_seq_length=512,
            forward_only=True,
        )

    model_a.model_type = ModelType.encoder_or_decoder
    model_b.model_type = ModelType.encoder_or_decoder
    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=[range(0, 100), range(0, 100)],
        model=[model_a, model_b],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=sequence_length,
        forward_only=True,
    )

    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(f"losses_reduced: {i} loss_reduced_expected: {j}")
        assert i['loss_reduced'] == j['loss_reduced']

    Utils.destroy_model_parallel()


@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse('2.3.0'),
    reason="Device mesh feature requires PyTorch 2.3 or later",
)
@pytest.mark.internal
def test_forward_backward_pipelining_without_interleaving_with_custom_pgs(mocker):
    """Test that forward_backward_pipelining_without_interleaving produces the same output
    with and without explicit process group parameters."""

    # Initialize model parallel with pipeline parallelism (no interleaving)
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=4)

    def dummy_step_func(data_iterator, model):
        rank = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return torch.rand(512, 8, 256).cuda(), loss_func

    # Create model
    model = torch.nn.Linear(4, 1)
    model.model_type = 'unit-test'

    def return_none(input_tensor):
        return None

    model.set_input_tensor = return_none

    sequence_length = 512
    micro_batch_size = 8
    hidden_size = 256

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4, sequence_parallel=False, pipeline_dtype=torch.float
    )
    config.hidden_size = hidden_size
    config.finalize_model_grads_func = finalize_model_grads
    model.config = config

    # Mock custom_backward to avoid actual computation
    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)

    # Common arguments for both calls
    common_args = {
        'forward_step_func': dummy_step_func,
        'data_iterator': None,
        'model': [model],
        'num_microbatches': micro_batch_size,
        'seq_length': sequence_length,
        'micro_batch_size': micro_batch_size,
        'forward_only': True,
    }

    # First call: without providing process group parameters (they'll be created internally)
    losses_reduced_default = schedule.forward_backward_pipelining_without_interleaving(
        **common_args
    )

    grid = HyperCommGrid([2, 1, 4, 1], ["tp", "cp", "pp", "dp"])

    pp_group = grid.create_pg("pp")
    p2p_communicator = P2PCommunicator(pp_group=pp_group, config=config)
    pos_embd_pg, embd_pg = _populate_embedding_and_position_groups(pp_group)
    pos_embd_pg = pos_embd_pg if is_pp_first_stage(pp_group) else None
    embd_pg = embd_pg if (is_pp_last_stage(pp_group) or is_pp_first_stage(pp_group)) else None
    dp_cp_group = grid.create_pg(["dp", "cp"])

    pg_collection = ProcessGroupCollection()
    pg_collection.tp = grid.create_pg("tp")
    pg_collection.pp = pp_group
    pg_collection.embd = embd_pg
    pg_collection.pos_embd = pos_embd_pg
    pg_collection.dp_cp = dp_cp_group
    pg_collection.cp = grid.create_pg("cp")

    losses_reduced_explicit = schedule.forward_backward_pipelining_without_interleaving(
        p2p_communicator=p2p_communicator, pg_collection=pg_collection, **common_args
    )

    assert len(losses_reduced_default) == len(
        losses_reduced_explicit
    ), "Output lengths should be identical"

    for i, (default_loss, explicit_loss) in enumerate(
        zip(losses_reduced_default, losses_reduced_explicit)
    ):
        assert (
            default_loss == explicit_loss
        ), f"Loss at index {i} should be identical between default and explicit PG calls"
    Utils.destroy_model_parallel()


@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse('2.3.0'),
    reason="Device mesh feature requires PyTorch 2.3 or later",
)
@pytest.mark.internal
def test_forward_backward_pipelining_with_interleaving_with_custom_pgs(mocker):
    """Test that forward_backward_pipelining_with_interleaving produces the same output
    with and without explicit process group parameters."""

    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
    )

    def forward_step_func(data_iterator, model):
        import os

        rank = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank, {'loss_reduced': rank}

        return torch.rand(512, 8, 256).cuda(), loss_func

    model = torch.nn.Linear(4, 1)

    def set_input_tensor(input_tensor):
        return None

    model.set_input_tensor = set_input_tensor

    forward_backward_func = get_forward_backward_func()
    assert (
        schedule.get_forward_backward_func()
        == schedule.forward_backward_pipelining_with_interleaving
    )

    sequence_length = 512
    micro_batch_size = 8
    hidden_size = 256

    config = ModelParallelConfig(
        pipeline_model_parallel_size=4,
        sequence_parallel=False,
        pipeline_dtype=torch.float,
        virtual_pipeline_model_parallel_size=2,
    )
    config.hidden_size = hidden_size
    model.config = config

    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)

    loss_reduced_expected = [
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
        {'loss_reduced': rank},
    ]

    grid = HyperCommGrid([1, 1, 4, 2], ["tp", "cp", "pp", "dp"])
    pp_group = grid.create_pg("pp")
    p2p_communicator = P2PCommunicator(pp_group=pp_group, config=config)
    pos_embd_pg, embd_pg = _populate_embedding_and_position_groups(pp_group)
    pos_embd_pg = pos_embd_pg if is_pp_first_stage(pp_group) else None
    embd_pg = embd_pg if (is_pp_last_stage(pp_group) or is_pp_first_stage(pp_group)) else None

    pg_collection = ProcessGroupCollection()
    pg_collection.tp = grid.create_pg("tp")
    pg_collection.cp = grid.create_pg("cp")
    pg_collection.pp = pp_group
    pg_collection.embd = embd_pg
    pg_collection.pos_embd = pos_embd_pg
    pg_collection.dp_cp = grid.create_pg(["dp", "cp"])

    model.model_type = ModelType.encoder_or_decoder
    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=[range(0, 100), range(0, 100)],
        model=[model, model],
        num_microbatches=micro_batch_size,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=256,
        forward_only=True,
        pg_collection=pg_collection,
        p2p_communicator=p2p_communicator,
    )

    for i, j in zip(losses_reduced, loss_reduced_expected):
        print(f"losses_reduced: {i} loss_reduced_expected: {j}")
        assert i['loss_reduced'] == j['loss_reduced']

    Utils.destroy_model_parallel()


def test_forward_backward_no_pipelining_with_custom_pgs(mocker):
    """Validate no-pipeline schedule when explicit custom PGs are provided."""

    from megatron.core.pipeline_parallel import get_forward_backward_func

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    def forward_step_func(data_iterator, model):
        import os

        rank_local = int(os.environ['LOCAL_RANK'])

        def loss_func(output_tensor):
            return rank_local, {'loss_reduced': rank_local}

        dummy_inp = torch.ones(1, 4)
        return model(dummy_inp), loss_func

    # Simple model.
    model = torch.nn.Linear(4, 1)
    model.model_type = 'unit-test'
    model.set_input_tensor = lambda _tensor: None  # type: ignore[assignment]

    # Minimal config.
    config = ModelParallelConfig(pipeline_model_parallel_size=1)
    model.config = config

    grid = HyperCommGrid([2, 1, 1, 4], ["tp", "cp", "pp", "dp"])

    pp_group = grid.create_pg("pp")
    tp_group = grid.create_pg("tp")
    cp_group = grid.create_pg("cp")
    pos_embd_pg, embd_pg = _populate_embedding_and_position_groups(pp_group)
    dp_cp_group = grid.create_pg(["dp", "cp"])

    pg_collection = ProcessGroupCollection()
    pg_collection.tp = tp_group
    pg_collection.cp = cp_group
    pg_collection.embd = embd_pg
    pg_collection.pos_embd = pos_embd_pg
    pg_collection.pp = pp_group
    pg_collection.dp_cp = dp_cp_group

    forward_backward_func = get_forward_backward_func()
    assert forward_backward_func == schedule.forward_backward_no_pipelining

    mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)

    losses_reduced = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=range(0, 10),
        model=[model],
        num_microbatches=4,
        seq_length=None,
        micro_batch_size=None,
        forward_only=True,
        pg_collection=pg_collection,
    )

    expected = {'loss_reduced': Utils.rank}
    for l in losses_reduced:
        assert l['loss_reduced'] == expected['loss_reduced']

    Utils.destroy_model_parallel()
