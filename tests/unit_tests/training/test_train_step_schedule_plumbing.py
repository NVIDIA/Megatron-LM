# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Training-loop plumbing regression tests."""

import inspect
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.enums import ModelType
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.training import training as training_mod
from megatron.training.models import ModelConfig
from megatron.training.state import TrainState


@pytest.fixture(autouse=True)
def training_config(run_config):
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 1


class _Rerun:
    """Run the forward/backward body once, then ask train_step to exit before optimizer.step."""

    _ran = False

    def should_run_forward_backward(self, data_iterator):
        run, self._ran = not self._ran, True
        return run

    def should_checkpoint_and_exit(self):
        return False, True, 0  # (checkpoint, exit, code)


class _RerunThroughOptimizer(_Rerun):
    """Run one forward/backward body and continue through the optimizer step."""

    def should_checkpoint_and_exit(self):
        return False, False, 0


def _run(
    *, args_overrides=None, model=None, optimizer=None, config=None, return_result=False, **kwargs
):
    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    for name, value in (args_overrides or {}).items():
        setattr(args, name, value)
    captured = {}
    model = model or [SimpleNamespace(force_all_reduce=False, zero_grad_buffer=lambda: None)]
    optimizer = optimizer or SimpleNamespace(zero_grad=lambda: None, chained_optimizers=[])
    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=_Rerun()),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
    ):
        kwargs.setdefault("forward_step_func", lambda *a, **k: None)
        kwargs.setdefault("forward_backward_func", lambda **kw: captured.update(kw) or [])
        result = training_mod.train_step(
            data_iterator=iter([]),
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=None,
            config=config or SimpleNamespace(),
            iteration=0,
            **kwargs,
        )
    # Dev's 12-field result with main's scheduled microbatch count appended.
    assert len(result) == 13
    assert result[-2] is None  # early exit before optimizer/sample accounting
    captured['returned_num_microbatches'] = result[-1]
    return result if return_result else captured


def test_train_step_early_exit_keeps_normal_result_field_order():
    # Dev's 12-field train_step result, with main's scheduled microbatch count
    # (ea99fdfce) appended as the 13th field.
    result = _run(return_result=True)
    assert len(result) == 13
    assert result[:5] == ({}, True, False, True, 0)
    assert result[5:8] == (None, None, None)
    assert result[8] == 1  # num_microbatches, not an exit-path placeholder
    assert result[11] is None  # samples_seen is not computed before early exit
    assert result[12] == 1  # main's appended scheduled microbatch count


def test_train_step_returns_scheduled_microbatch_count():
    packed_iterator = iter([1, 2, 3])
    with (
        mock.patch.object(
            training_mod, 'wrap_data_iterator', return_value=(packed_iterator, 3, 60, 1200)
        ),
        mock.patch.object(training_mod, 'get_attr_wrapped_model', return_value=object()),
        mock.patch.object(training_mod, 'set_seqlen_stats_in_iteration'),
    ):
        captured = _run(config=SimpleNamespace(sequence_packing_scheduler='default_dynamic_cp'))
    assert captured['num_microbatches'] == captured['returned_num_microbatches'] == 3
    assert captured['data_iterator'] is packed_iterator


@pytest.mark.parametrize("scheduler", [None, "dp_balanced"])
def test_train_step_records_packed_stats_once_on_replay(scheduler):
    batch_stats = torch.tensor([7, 25], dtype=torch.float64)  # Document lengths 3 and 4.

    def forward_step(data_iterator, model):
        if scheduler is None:
            training_mod.accumulate_seqlen_stats(batch_stats)

    def run_schedule(forward_step_func, data_iterator, model, **kwargs):
        forward_step_func(data_iterator, model[0])

    schedule = mock.Mock(side_effect=run_schedule)
    with (
        mock.patch.object(_Rerun, "should_run_forward_backward", side_effect=[True, True, False]),
        mock.patch.object(training_mod, "wrap_data_iterator", side_effect=[(iter([]), 1, 7, 25)]),
        mock.patch.object(training_mod.mpu, "model_parallel_is_initialized", return_value=False),
    ):
        _run(
            model=[mock.Mock(vp_stage=0)],
            config=SimpleNamespace(sequence_packing_scheduler=scheduler),
            forward_step_func=forward_step,
            forward_backward_func=schedule,
        )
        assert training_mod.consume_seqlen_stats_in_iteration() == (7, 25)
    assert schedule.call_count == 2


def test_train_step_forwards_schedule_plumbing():
    p2p, pg = object(), object()
    captured = _run(p2p_communicator=p2p, pg_collection=pg)
    assert captured["p2p_communicator"] is p2p and captured["pg_collection"] is pg


def test_train_step_defaults_to_none():
    captured = _run()
    assert captured["p2p_communicator"] is None and captured["pg_collection"] is None


@pytest.mark.parametrize("cli_args", [True, False], ids=["cli_args", "config_only"])
def test_train_step_drives_chunked_optimizer_state_offload_lifecycle(cli_args, run_config):
    """MXFP8 staging must offload state first, then masters, through one API.

    Config-only training runs with get_args() returning None, so the delayed master offload
    must follow the optimizer DDP configs rather than CLI arguments.
    """
    if not cli_args:
        # Config-only runs take the data width from the run config.
        run_config.model.transformer.max_seq_length_per_sample = 8
    events = []

    class FakeOptimizer:
        config = SimpleNamespace(chunked_optimizer_state_offload=True)

        def offload_optimizer_state_for_forward(self, offload_master=True):
            events.append(f"offload:{offload_master}")

        def prefetch_optimizer_state_for_gradient_finalization(self):
            events.append("prefetch")

        def optimizer_state_offload_requires_pre_forward_param_sync(self):
            return False

        def zero_grad(self):
            events.append("zero_grad")

    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        overlap_param_gather=True,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    optimizer = FakeOptimizer()
    # The delayed master offload follows the DistributedOptimizer whose MXFP8 parameter
    # buffer reuses the gradient buffer with an overlapped gather.
    distopt_child = DistributedOptimizer.__new__(DistributedOptimizer)
    distopt_child.ddp_config = SimpleNamespace(
        reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True
    )
    optimizer.chained_optimizers = [distopt_child]
    model = [
        SimpleNamespace(
            force_all_reduce=False,
            zero_grad_buffer=lambda: events.append("zero_grad_buffer"),
            remove_forward_pre_hook_handles=[],
        )
    ]
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        finalize_model_grads_func=lambda *args, **kwargs: events.append("finalize"),
    )

    def forward_backward(**kwargs):
        events.append("forward_backward")
        config.finalize_model_grads_func()
        return []

    with (
        mock.patch.object(training_mod, "get_args", return_value=args if cli_args else None),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=_Rerun()),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "get_moe_router_tracer", return_value=None),
    ):
        training_mod.train_step(
            forward_step_func=lambda *args, **kwargs: None,
            data_iterator=iter([]),
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=None,
            config=config,
            forward_backward_func=forward_backward,
            iteration=0,
        )

    assert events == [
        "offload:False",
        "zero_grad_buffer",
        "zero_grad",
        "offload:True",
        "forward_backward",
        "prefetch",
        "finalize",
    ]


def test_train_step_rebinds_finalize_prefetch_without_nesting_optimizers():
    """A new optimizer must replace the prefetch binding while preserving the base hook."""

    events = []

    class FakeOptimizer:
        config = SimpleNamespace(chunked_optimizer_state_offload=True)

        def __init__(self, name):
            self.name = name

        def offload_optimizer_state_for_forward(self, offload_master=True):
            pass

        def prefetch_optimizer_state_for_gradient_finalization(self):
            events.append(f"prefetch:{self.name}")

        def optimizer_state_offload_requires_pre_forward_param_sync(self):
            return False

        def zero_grad(self):
            pass

    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    model = [SimpleNamespace(force_all_reduce=False, zero_grad_buffer=lambda: None)]

    def base_finalize_model_grads(*args, **kwargs):
        events.append("finalize")

    config = SimpleNamespace(
        sequence_packing_scheduler=None, finalize_model_grads_func=base_finalize_model_grads
    )

    def forward_backward(**kwargs):
        config.finalize_model_grads_func()
        return []

    optimizers = [FakeOptimizer("a"), FakeOptimizer("b")]
    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", side_effect=_Rerun),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "get_moe_router_tracer", return_value=None),
    ):
        for optimizer in optimizers:
            training_mod.train_step(
                forward_step_func=lambda *args, **kwargs: None,
                data_iterator=iter([]),
                model=model,
                optimizer=optimizer,
                opt_param_scheduler=None,
                config=config,
                forward_backward_func=forward_backward,
                iteration=0,
            )

    assert events == ["prefetch:a", "finalize", "prefetch:b", "finalize"]
    wrapper = config.finalize_model_grads_func
    assert wrapper._chunked_optimizer_state_offload_wrapped_optimizer is optimizers[-1]
    assert (
        wrapper._chunked_optimizer_state_offload_base_finalize_model_grads_func
        is base_finalize_model_grads
    )


def test_mxfp8_staging_delegates_master_restore_to_distributed_optimizer():
    """The second MXFP8 staging pass delegates master restoration to its DistOpt entry."""

    events = []

    class FakeDistributedOptimizer:
        ddp_config = SimpleNamespace(
            reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True
        )

        def ensure_master_weights_for_param_sync(self):
            raise AssertionError("train_step must not restore DistOpt masters separately")

        def _copy_main_params_to_param_buffer(self):
            events.append("distopt_stage")

    class FakeOptimizer:
        config = SimpleNamespace(chunked_optimizer_state_offload=True)

        def __init__(self):
            self.chained_optimizers = [SimpleNamespace(), FakeDistributedOptimizer()]

        def offload_optimizer_state_for_forward(self, offload_master=True):
            events.append(f"offload:{offload_master}")

        def prefetch_optimizer_state_for_gradient_finalization(self):
            events.append("prefetch")

        def optimizer_state_offload_requires_pre_forward_param_sync(self):
            return False

        def ensure_master_weights_for_param_sync(self):
            raise AssertionError("must not restore the whole optimizer chain")

        def zero_grad(self):
            events.append("zero_grad")

    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        overlap_param_gather=True,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    model = [
        SimpleNamespace(
            force_all_reduce=False,
            zero_grad_buffer=lambda: events.append("zero_grad_buffer"),
            remove_forward_pre_hook_handles=[object()],
        )
    ]
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        finalize_model_grads_func=lambda *args, **kwargs: events.append("finalize"),
    )

    def forward_backward(**kwargs):
        events.append("forward_backward")
        config.finalize_model_grads_func()
        return []

    with (
        mock.patch.object(training_mod, "DistributedOptimizer", FakeDistributedOptimizer),
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=_Rerun()),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "get_moe_router_tracer", return_value=None),
    ):
        training_mod.train_step(
            forward_step_func=lambda *args, **kwargs: None,
            data_iterator=iter([]),
            model=model,
            optimizer=FakeOptimizer(),
            opt_param_scheduler=None,
            config=config,
            forward_backward_func=forward_backward,
            iteration=0,
        )

    assert events == [
        "offload:False",
        "zero_grad_buffer",
        "zero_grad",
        "distopt_stage",
        "offload:True",
        "forward_backward",
        "prefetch",
        "finalize",
    ]


def test_train_step_pre_forward_sync_only_uses_layerwise_bucket_subset():
    """Master-dependent FP8 sync must not dispatch sibling DistOpt bucket groups."""
    events = []

    class FakeOptimizer:
        config = SimpleNamespace(chunked_optimizer_state_offload=True)

        def optimizer_state_offload_requires_pre_forward_param_sync(self):
            return True

        def ensure_master_weights_for_pre_forward_param_sync(self):
            events.append("ensure_master")

        def ensure_master_weights_for_param_sync(self):
            raise AssertionError("train_step must use the pre-forward subset restore API")

        def start_param_sync_for_bucket_group_subset(self, force_sync=False):
            assert force_sync
            events.append("layerwise_param_sync")

        def offload_optimizer_state_for_forward(self, offload_master=True):
            events.append("offload")

        def prefetch_optimizer_state_for_gradient_finalization(self):
            events.append("prefetch")

        def zero_grad(self):
            events.append("zero_grad")

    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    whole_model_sync = mock.Mock(side_effect=AssertionError("must not sync all DDP buckets"))
    model = [
        SimpleNamespace(
            force_all_reduce=False,
            zero_grad_buffer=lambda: events.append("zero_grad_buffer"),
            start_param_sync=whole_model_sync,
        )
    ]
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        finalize_model_grads_func=lambda *args, **kwargs: events.append("finalize"),
    )

    def forward_backward(**kwargs):
        events.append("forward_backward")
        config.finalize_model_grads_func()
        return []

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=_Rerun()),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "get_moe_router_tracer", return_value=None),
    ):
        training_mod.train_step(
            forward_step_func=lambda *args, **kwargs: None,
            data_iterator=iter([]),
            model=model,
            optimizer=FakeOptimizer(),
            opt_param_scheduler=None,
            config=config,
            forward_backward_func=forward_backward,
            iteration=0,
        )

    whole_model_sync.assert_not_called()
    assert events == [
        "zero_grad_buffer",
        "zero_grad",
        "ensure_master",
        "layerwise_param_sync",
        "offload",
        "forward_backward",
        "prefetch",
        "finalize",
    ]


def test_train_step_wraps_sequence_packing_after_rerun_check():
    """The rerun machine must see the original iterator before dynamic-CP packs it."""
    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        global_batch_size=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
    )
    original_iterator = object()
    # Non-TP0 ranks legitimately receive no local packed iterator. None must not be
    # mistaken for "not wrapped yet" when the rerun state machine repeats the step.
    packed_iterator = None
    config = SimpleNamespace(sequence_packing_scheduler="default_dynamic_cp")
    captured = {}
    forwarded_iterators = []
    # wrap_data_iterator takes pg_collection from the model (main ea99fdfce), so the
    # mock has to carry one for the plumbing assertion below.
    model_pg_collection = object()
    model = [
        SimpleNamespace(
            force_all_reduce=False, zero_grad_buffer=lambda: None, pg_collection=model_pg_collection
        )
    ]
    rerun = mock.MagicMock()
    rerun.should_run_forward_backward.side_effect = [True, True, False]
    rerun.should_checkpoint_and_exit.return_value = (False, True, 0)

    def forward_backward(**kwargs):
        captured.update(kwargs)
        forwarded_iterators.append(kwargs["data_iterator"])
        return []

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=rerun),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(
            training_mod, "wrap_data_iterator", return_value=(packed_iterator, 3, 12.0, 34.0)
        ) as wrap_data_iterator,
    ):
        result = training_mod.train_step(
            forward_step_func=lambda *a, **k: None,
            data_iterator=original_iterator,
            model=model,
            optimizer=SimpleNamespace(zero_grad=lambda: None),
            opt_param_scheduler=None,
            config=config,
            forward_backward_func=forward_backward,
            iteration=0,
        )

    assert rerun.should_run_forward_backward.call_args_list[0].args[0] is original_iterator
    assert rerun.should_run_forward_backward.call_args_list[1].args[0] is packed_iterator
    assert rerun.should_run_forward_backward.call_args_list[2].args[0] is packed_iterator
    wrap_data_iterator.assert_called_once_with(
        original_iterator, config, 1, pg_collection=model_pg_collection
    )
    assert forwarded_iterators == [packed_iterator, packed_iterator]
    assert captured["num_microbatches"] == 3
    assert len(result) == 13
    assert result[8:] == (3, 12.0, 34.0, None, 3)


@pytest.mark.parametrize("layer_wise", [True, False])
@pytest.mark.parametrize("wrap_with_ddp", [True, False])
@pytest.mark.parametrize(
    ("dsa_indexer_loss_coeff", "expect_tracker_init"), [(0.1, True), (None, False)]
)
def test_config_container_forwards_layer_wise_optimizer_to_model_builder(
    dsa_indexer_loss_coeff, expect_tracker_init, layer_wise, wrap_with_ddp
):
    """The config-container path must preserve Muon's layer-wise DDP routing flag.

    Only LayerWise wrapping receives the layout keyword. Other optimizers can use
    builders written against the earlier ``build_distributed_models`` signature.
    """
    args = SimpleNamespace(
        skip_train=not wrap_with_ddp,
        freeze_all_layers=False,
        freeze_base_model_for_mtp=False,
        perform_rl_step=False,
        no_load_optim=True,
        logits_save_dir=None,
        logits_load_dir=None,
        moe_use_upcycling=False,
        load=None,
        pretrained_checkpoint=None,
        data_parallel_size=1,
        gtp_weight_remat_size=1,
        micro_batch_size=1,
        fp16=False,
        ckpt_convert_format=None,
        dsa_indexer_loss_coeff=dsa_indexer_loss_coeff,
    )
    builder = mock.Mock()
    wrapped_model = mock.Mock()
    unwrapped_model = SimpleNamespace()
    builder.build_distributed_models.return_value = [wrapped_model]
    builder_cls = mock.Mock(return_value=builder)
    # setup_model_and_optimizer builds through a typed ModelConfig and reads the MTP-freeze
    # and GTP weight-remat settings from its transformer config.
    model_config = mock.Mock(spec=ModelConfig)
    model_config.get_builder_cls.return_value = builder_cls
    model_config.transformer = mock.Mock(
        freeze_base_model_for_mtp=False,
        gtp_weight_remat_size=1,
        expert_gtp_weight_remat_size=1,
        use_mup=False,
    )
    cfg = SimpleNamespace(
        model=model_config,
        profiling=mock.Mock(),
        ddp=SimpleNamespace(use_megatron_fsdp=False),
        optimizer=OptimizerConfig(
            optimizer="muon" if layer_wise else "adam",
            use_layer_wise_distributed_optimizer=layer_wise,
            layer_wise_param_layout="compact" if layer_wise else "padded",
        ),
        dist=SimpleNamespace(
            use_megatron_fsdp=False, use_torch_fsdp2=False, use_gloo_process_groups=True
        ),
        rng=SimpleNamespace(data_parallel_random_init=False),
        # The optimizer build reads the param-group map dump path from the logger section (#9625).
        logger=SimpleNamespace(dump_param_to_param_group_map=None),
        rl=SimpleNamespace(perform_rl_step=False),
        validation=SimpleNamespace(skip_train=not wrap_with_ddp),
        # The model-builder path reads the all-layer freeze from the train section (#9635).
        train=SimpleNamespace(micro_batch_size=1, freeze_all_layers=False),
        # setup_model_and_optimizer reads the load policy from the checkpoint section (#8558).
        checkpoint=SimpleNamespace(
            load=None, pretrained_checkpoint=None, load_optim=False, ckpt_convert_format=None
        ),
        # Without MPU, the batch-size guard reads the DP size from the config (#8234).
        get_batch_parallel_size=lambda: 1,
        # The model-builder path checks for ModelOpt distillation on the container (#8340).
        distillation=None,
        # setup_model_and_optimizer reads the offline logits distillation section (#9635).
        offline_distillation=None,
        # setup_model_and_optimizer asks the container whether it builds the optimizer (#9871).
        builds_optimizer=lambda: wrap_with_ddp,
    )
    pg_collection = mock.Mock()

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "get_megatron_optimizer") as make_optimizer,
        mock.patch.object(training_mod, "get_optimizer_param_scheduler") as make_scheduler,
        mock.patch.object(training_mod, "report_memory"),
        mock.patch.object(training_mod, "get_timers", return_value=mock.Mock()),
        mock.patch.object(training_mod, "get_one_logger", return_value=None),
        mock.patch.object(training_mod, "get_train_state", return_value=TrainState()),
        mock.patch.object(training_mod, "unwrap_model", return_value=[unwrapped_model]),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "get_current_global_batch_size", return_value=1),
        mock.patch.object(training_mod.mpu, "model_parallel_is_initialized", return_value=False),
        mock.patch.object(training_mod, "initialize_dsa_metric_tracker") as initialize_tracker,
        mock.patch("megatron.training.utils.start_memory_history_recording"),
        # report_memory prints the global rank, which needs the default process group;
        # without this the test passes only after another test has initialized it.
        mock.patch.object(training_mod, "report_memory"),
    ):
        model, optimizer, scheduler = training_mod.setup_model_and_optimizer(
            ModelType.encoder_or_decoder, cfg_container=cfg, pg_collection=pg_collection
        )

    assert model == [wrapped_model]
    assert optimizer is (make_optimizer.return_value if wrap_with_ddp else None)
    assert scheduler is (make_scheduler.return_value if wrap_with_ddp else None)
    if expect_tracker_init:
        initialize_tracker.assert_called_once_with([unwrapped_model], pg_collection)
    else:
        initialize_tracker.assert_not_called()
    builder_cls.assert_called_once_with(model_config)
    builder.build_distributed_models.assert_called_once_with(
        pg_collection=pg_collection,
        ddp_config=cfg.ddp,
        overlap_param_gather_with_optimizer_step=False,
        use_megatron_fsdp=False,
        use_torch_fsdp2=False,
        wrap_with_ddp=wrap_with_ddp,
        data_parallel_random_init=False,
        use_layer_wise_distributed_optimizer=layer_wise,
        **({"layer_wise_param_layout": "compact"} if layer_wise and wrap_with_ddp else {}),
    )


def test_dynamic_cp_cuda_graph_upper_bound_uses_dp_cp_and_sp_padding():
    args = SimpleNamespace(
        seq_length=1000,
        use_varlen_dataset=False,
        sft=False,
        context_parallel_size=4,
        dynamic_context_parallel=True,
        data_parallel_size=8,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
    )

    # ceil(1000 / (DP=8 * CP=4 * 2 * SP=2)) * 128
    assert training_mod._get_thd_sequence_length_upper_bound(args) == 1024


def test_train_step_uses_optimizer_ddp_config_for_mxfp8_staging():
    class _DistributedOptimizer:
        def __init__(self, overlap_param_gather):
            self.ddp_config = SimpleNamespace(
                reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=overlap_param_gather
            )
            self._copy_main_params_to_param_buffer = mock.Mock()

    overlapped = _DistributedOptimizer(overlap_param_gather=True)
    nonoverlapped = _DistributedOptimizer(overlap_param_gather=False)
    optimizer = SimpleNamespace(
        zero_grad=lambda: None, chained_optimizers=[overlapped, nonoverlapped]
    )
    model = [
        SimpleNamespace(
            force_all_reduce=False,
            zero_grad_buffer=lambda: None,
            remove_forward_pre_hook_handles={object(): object()},
        )
    ]

    with mock.patch.object(training_mod, "DistributedOptimizer", _DistributedOptimizer):
        # Global args intentionally disagree; the optimizer DDP config is authoritative.
        _run(
            args_overrides={
                "reuse_grad_buf_for_mxfp8_param_ag": False,
                "overlap_param_gather": False,
            },
            model=model,
            optimizer=optimizer,
        )

    overlapped._copy_main_params_to_param_buffer.assert_called_once_with()
    nonoverlapped._copy_main_params_to_param_buffer.assert_not_called()


def test_train_step_supports_bare_distributed_optimizer_for_mxfp8_staging():
    class _DistributedOptimizer:
        def __init__(self):
            self.ddp_config = SimpleNamespace(
                reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True
            )
            self._copy_main_params_to_param_buffer = mock.Mock()

        def zero_grad(self):
            pass

    optimizer = _DistributedOptimizer()
    model = [
        SimpleNamespace(
            force_all_reduce=False,
            zero_grad_buffer=lambda: None,
            remove_forward_pre_hook_handles={object(): object()},
        )
    ]

    with mock.patch.object(training_mod, "DistributedOptimizer", _DistributedOptimizer):
        _run(model=model, optimizer=optimizer)

    optimizer._copy_main_params_to_param_buffer.assert_called_once_with()


def test_model_process_groups_fall_back_when_attribute_is_missing_or_none():
    fallback = object()
    with mock.patch.object(
        training_mod.ProcessGroupCollection, "use_mpu_process_groups", return_value=fallback
    ) as use_mpu_process_groups:
        assert training_mod._get_model_pg_collection(SimpleNamespace()) is fallback
        assert (
            training_mod._get_model_pg_collection(SimpleNamespace(pg_collection=None)) is fallback
        )

    assert use_mpu_process_groups.call_count == 2


def test_model_process_groups_are_found_through_model_wrappers():
    pg_collection = object()
    wrapped_model = SimpleNamespace(module=SimpleNamespace(pg_collection=pg_collection))

    assert training_mod._get_model_pg_collection(wrapped_model) is pg_collection


def test_train_step_invokes_tensor_metric_observer_before_optimizer():
    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        vision_pretraining=False,
        qk_clip=False,
        log_num_zeros_in_grad=False,
        data_parallel_size=1,
        gtp_weight_remat_size=1,
    )
    events = []
    pg_collection = SimpleNamespace(mp=object(), pp=object(), dp_cp=object(), dp_cp_gtp_remat=None)
    model = [
        SimpleNamespace(
            force_all_reduce=False, zero_grad_buffer=lambda: None, pg_collection=pg_collection
        )
    ]
    optimizer = SimpleNamespace(
        zero_grad=lambda: None, step=lambda: events.append("optimizer") or (True, 1.0, 0)
    )
    scheduler = mock.MagicMock()

    def observer(**kwargs):
        events.append("observer")
        assert model[0].force_all_reduce is False
        assert kwargs == {
            "model": model,
            "optimizer": optimizer,
            "iteration": 7,
            "pg_collection": pg_collection,
        }

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(
            training_mod, "get_rerun_state_machine", return_value=_RerunThroughOptimizer()
        ),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "is_pp_last_stage", return_value=False),
        mock.patch.object(training_mod, "_get_samples_seen_in_iteration", return_value=1),
        mock.patch.object(
            training_mod,
            "logical_and_across_model_parallel_group",
            side_effect=lambda value, group: value,
        ),
        mock.patch.object(
            training_mod,
            "reduce_max_stat_across_model_parallel_group",
            side_effect=lambda value, group: value,
        ),
    ):
        training_mod.train_step(
            forward_step_func=lambda *a, **k: None,
            data_iterator=iter([]),
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=scheduler,
            config=SimpleNamespace(barrier_with_L1_time=False, log_max_attention_logit=False),
            forward_backward_func=lambda **kw: [],
            iteration=7,
            tensor_metric_observer=observer,
        )

    assert events == ["observer", "optimizer"]
    assert model[0].force_all_reduce is False
    scheduler.step.assert_called_once_with(increment=1)


def test_train_step_scopes_forward_tensor_observation_around_schedule():
    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        vision_pretraining=False,
        qk_clip=False,
        log_num_zeros_in_grad=False,
        data_parallel_size=1,
        gtp_weight_remat_size=1,
    )
    events = []
    pg_collection = SimpleNamespace(mp=object(), pp=object(), dp_cp=object(), dp_cp_gtp_remat=None)
    model = [
        SimpleNamespace(
            force_all_reduce=False, zero_grad_buffer=lambda: None, pg_collection=pg_collection
        )
    ]
    optimizer = SimpleNamespace(
        zero_grad=lambda: None, step=lambda: events.append("optimizer") or (True, 1.0, 0)
    )

    class Observer:
        @contextmanager
        def observe_forward_backward(self, **kwargs):
            assert kwargs == {"model": model, "iteration": 7, "pg_collection": pg_collection}
            events.append("observe-enter")
            yield
            events.append("observe-exit")

        def __call__(self, **kwargs):
            events.append("commit")

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(
            training_mod, "get_rerun_state_machine", return_value=_RerunThroughOptimizer()
        ),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=1),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "is_pp_last_stage", return_value=False),
        mock.patch.object(training_mod, "_get_samples_seen_in_iteration", return_value=1),
        mock.patch.object(
            training_mod,
            "logical_and_across_model_parallel_group",
            side_effect=lambda value, group: value,
        ),
        mock.patch.object(
            training_mod,
            "reduce_max_stat_across_model_parallel_group",
            side_effect=lambda value, group: value,
        ),
    ):
        training_mod.train_step(
            forward_step_func=lambda *a, **k: None,
            data_iterator=iter([]),
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=mock.MagicMock(),
            config=SimpleNamespace(barrier_with_L1_time=False, log_max_attention_logit=False),
            forward_backward_func=lambda **kw: events.append("forward-backward") or [],
            iteration=7,
            tensor_metric_observer=Observer(),
        )

    assert events == ["observe-enter", "forward-backward", "observe-exit", "commit", "optimizer"]


@pytest.mark.parametrize(
    "suppress, scheduler, expected",
    [(False, None, False), (True, None, True), (False, "dp_balanced", True)],
)
def test_batch_size_transition_checkpoint_skip_reads_model_config(suppress, scheduler, expected):
    """Batch-size transitions read the packing scheduler from the model config, not CLI args."""
    config = SimpleNamespace(sequence_packing_scheduler=scheduler)
    with mock.patch.object(training_mod, "get_args", return_value=None):
        assert training_mod._skips_batch_size_transition_checkpoint(config, suppress) is expected
