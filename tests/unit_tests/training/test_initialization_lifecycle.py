# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for config construction before training runtime initialization."""

import io
import logging
import runpy
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from megatron.core.distributed import TorchFullyShardedDataParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.transformer import TransformerConfig
from megatron.training import arguments, global_vars, initialize
from megatron.training.argument_utils import (
    _default_config_from_args,
    gpt_config_from_args,
    hybrid_config_from_args,
    inference_cfg_container_from_args,
    model_config_from_args,
    pretrain_cfg_container_from_args,
    resolve_tokenizer_vocab_size,
)
from megatron.training.config import DistributedInitConfig
from megatron.training.config.training_config import TokenizerConfig, ValidationConfig
from megatron.training.models import (
    BertModelConfig,
    GPTModelConfig,
    LLaVAModelConfig,
    MimoBuildConfig,
    T5ModelConfig,
)
from megatron.training.vocab_utils import (
    build_tokenizer_and_pad_vocab_size,
    calculate_padded_vocab_size,
    model_vocab_size,
)


@pytest.fixture
def isolated_globals(monkeypatch):
    """Avoid changing services owned by the distributed test harness."""
    for name in ("_GLOBAL_ARGS", "_GLOBAL_RUN_CONFIG", "_GLOBAL_TOKENIZER", "_GLOBAL_TRAIN_STATE"):
        monkeypatch.setattr(global_vars, name, None)


def _runtime_args():
    return Namespace(
        rank=0,
        world_size=2,
        global_batch_size=8,
        micro_batch_size=2,
        data_parallel_size=2,
        gtp_weight_remat_size=1,
        decrease_batch_size_if_needed=False,
        step_batch_size_schedule=None,
        seq_length=32,
        padded_vocab_size=None,
        enable_experimental=False,
        exit_signal_handler=False,
        exit_signal_handler_for_training=False,
        disable_jit_fuser=False,
    )


@pytest.mark.parametrize(
    "source,expected_world_size",
    [("process_group", 12), ("environment", 8), ("slurm", 16), ("default", 1)],
)
def test_batch_finalization_uses_core_world_size(
    monkeypatch, run_config, source, expected_world_size
):
    # The container already exists; launch metadata is resolved at runtime, not captured in it.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: source == "process_group")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 12)
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    if source in ("slurm", "default"):
        monkeypatch.delenv("WORLD_SIZE")
    if source == "default":
        monkeypatch.delenv("SLURM_NTASKS")
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    run_config.train.micro_batch_size = 2

    warning = (
        pytest.warns(UserWarning, match="Defaulting to world size 1")
        if source == "default"
        else nullcontext()
    )
    with warning:
        run_config.finalize()
    assert run_config.train.global_batch_size == 2 * expected_world_size
    assert run_config.validation.eval_global_batch_size == 2 * expected_world_size


@pytest.mark.parametrize(
    "vocab_size,pad,expected",
    [
        (None, True, None),
        (None, False, None),
        (261, False, 261),
        (261, True, 512),
        (512, True, 512),
        (768, False, 768),
    ],
)
def test_model_vocab_size(vocab_size, pad, expected):
    kwargs = dict(
        vocab_size=vocab_size,
        should_pad_vocab=pad,
        make_vocab_size_divisible_by=128,
        tensor_model_parallel_size=2,
    )
    if expected is None:
        with pytest.raises(ValueError, match="Model vocabulary must be resolved"):
            model_vocab_size(**kwargs)
    else:
        assert model_vocab_size(**kwargs) == expected
        assert model_vocab_size(**kwargs) == expected


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize(
    "overrides", [None, "overlap.yaml", {"qkv_fprop": {"method": "ring_exchange"}}]
)
def test_tp_user_buffer_overrides_reach_model_config(adapter, overrides):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.tp_comm_overlap_cfg = overrides
    config = adapter(
        args, config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4)
    )
    assert config.tp_comm_overlap_cfg == overrides


@pytest.mark.parametrize("te_version", ["1.8.0", "1.9.0", "2.7.0"])
@pytest.mark.parametrize(
    "fp8,bf16_layers,bf16_mtp",
    [
        (None, 0, False),
        ("hybrid", 0, False),
        ("hybrid", 1, False),
        ("hybrid", 0, True),
        (None, 0, True),
    ],
)
@pytest.mark.parametrize("override_source", ["none", "dict", "file"])
def test_tp_user_buffers_use_config_and_explicit_batch_shape(
    monkeypatch, tmp_path, te_version, fp8, bf16_layers, bf16_mtp, override_source
):
    from transformer_engine.pytorch import module as te_module

    config = TransformerConfig(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=8,
        tensor_model_parallel_size=2,
        context_parallel_size=2,
        fp8=fp8,
        fp8_recipe="tensorwise",
        first_last_layers_bf16=bool(bf16_layers),
        num_layers_at_start_in_bf16=bf16_layers,
        mtp_num_layers=1 if bf16_mtp else None,
        keep_mtp_in_bf16=bf16_mtp,
        tp_comm_bootstrap_backend="gloo",
    )
    overrides = {"qkv_fprop": {"method": "ring_exchange"}}
    source = overrides if override_source == "dict" else None
    if override_source == "file":
        path = tmp_path / "overlap.yaml"
        path.write_text("qkv_fprop:\n  method: ring_exchange\n")
        source = str(path)
    initialize_ub, create_group = Mock(), Mock()
    modes = SimpleNamespace(NONE="none", FP8="fp8")
    monkeypatch.setattr(te_module.base, "initialize_ub", initialize_ub)
    monkeypatch.setattr(te_module.base, "UserBufferQuantizationMode", modes, raising=False)
    monkeypatch.setattr(initialize, "create_group", create_group)
    monkeypatch.setattr(
        initialize, "get_args", Mock(side_effect=AssertionError("global args read"))
    )
    monkeypatch.setattr(initialize, "get_te_version", lambda: te_version)
    monkeypatch.setattr(
        initialize,
        "is_te_min_version",
        lambda minimum: tuple(map(int, te_version.split(".")))
        >= tuple(map(int, minimum.split("."))),
    )
    warning = (
        pytest.warns(UserWarning, match="supports only MPI")
        if te_version == "1.8.0"
        else nullcontext()
    )
    with warning:
        initialize._initialize_tp_communicators(
            config, sequence_length=96, micro_batch_size=3, tp_comm_overlap_cfg=source
        )
    expected = dict(shape=[144, 128], tp_size=2, ub_cfgs={} if source is None else overrides)
    if te_version == "2.7.0":
        expected["quantization_modes"] = [modes.FP8 if fp8 else modes.NONE]
        if fp8 and (bf16_layers or bf16_mtp):
            expected["quantization_modes"].append(modes.NONE)
    else:
        expected["use_fp8"] = fp8 is not None
    if te_version == "1.8.0":
        create_group.assert_called_once_with(backend="mpi", group_desc="TP_BOOTSTRAP_GROUP_MPI")
    else:
        expected["bootstrap_backend"] = "gloo"
        create_group.assert_not_called()
    initialize_ub.assert_called_once_with(**expected)


@pytest.mark.parametrize("bf16_layers,bf16_mtp", [(1, False), (0, True)])
def test_bf16_tp_user_buffers_drop_atomic_gemm(monkeypatch, bf16_layers, bf16_mtp):
    """Atomic GEMM is FP8 only: the BF16 buffers of an FP8 model register first, without it."""
    from transformer_engine.pytorch import module as te_module

    config = TransformerConfig(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=8,
        tensor_model_parallel_size=2,
        fp8="hybrid",
        fp8_recipe="tensorwise",
        first_last_layers_bf16=bool(bf16_layers),
        num_layers_at_start_in_bf16=bf16_layers,
        mtp_num_layers=1 if bf16_mtp else None,
        keep_mtp_in_bf16=bf16_mtp,
    )
    overrides = {
        "qkv_fprop": {"method": "ring_exchange", "atomic_gemm": 1},
        "proj_fprop": {"method": "ring_exchange", "atomic_gemm": 1},
        "fc1_fprop": {"method": "ring_exchange", "aggregate": 0},
    }
    initialize_ub = Mock()
    modes = SimpleNamespace(NONE="none", FP8="fp8")
    monkeypatch.setattr(te_module.base, "initialize_ub", initialize_ub)
    monkeypatch.setattr(te_module.base, "UserBufferQuantizationMode", modes, raising=False)
    monkeypatch.setattr(initialize, "is_te_min_version", lambda minimum: True)

    initialize._initialize_tp_communicators(
        config, sequence_length=96, micro_batch_size=3, tp_comm_overlap_cfg=overrides
    )

    bf16_overrides = {
        "qkv_fprop": {"method": "ring_exchange"},
        "proj_fprop": {"method": "ring_exchange"},
        "fc1_fprop": {"method": "ring_exchange", "aggregate": 0},
    }
    initialize_ub.assert_called_once_with(
        shape=[288, 128],
        tp_size=2,
        quantization_modes=[modes.NONE, modes.FP8],
        ub_cfgs=[bf16_overrides, overrides],
        bootstrap_backend=config.tp_comm_bootstrap_backend,
    )


@pytest.mark.parametrize("dist_ag", [False, True])
@pytest.mark.parametrize("ag_source", ["config", "cli"])
@pytest.mark.parametrize(
    "external_mapping,bind_to_numa_node",
    [
        pytest.param(None, True, id="None"),
        pytest.param(False, True, id="False"),
        pytest.param(True, True, id="True"),
        pytest.param(None, False, id="no-numa-binding"),
    ],
)
def test_distributed_initialization_prefers_config_to_args(
    monkeypatch, run_config, dist_ag, ag_source, external_mapping, bind_to_numa_node
):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    # Explicit config wins over opposite CLI values; CLI-derived config reaches bootstrap.
    cli_ag = dist_ag if ag_source == "cli" else not dist_ag
    args = parser.parse_args(["--create-separate-param-all-gather-groups"] if cli_ag else [])
    args.rank, args.world_size = 0, 999
    # These topology values are normally resolved by validate_args.
    args.gtp_weight_remat_size = args.expert_gtp_weight_remat_size = 1
    args.gtp_remat_num_sequence_shards = 1
    args.virtual_pipeline_model_parallel_size = None
    args.expert_tensor_parallel_size = 1
    original_args = vars(args).copy()
    # Keep the legacy defaults different so an accidental args read is detected.
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    run_config.dist = DistributedInitConfig(
        distributed_backend="gloo",
        distributed_timeout_minutes=37,
        local_rank=1,
        use_sharp=True,
        sharp_enabled_group="dp_replica",
        use_gloo_process_groups=False,
        high_priority_stream_groups=["tp"],
        use_tp_pp_dp_mapping=True,
        nccl_communicator_config_path="owned.yaml",
        create_separate_param_all_gather_groups=dist_ag,
    )
    if ag_source == "cli":
        run_config.dist.create_separate_param_all_gather_groups = _default_config_from_args(
            DistributedInitConfig, args
        ).create_separate_param_all_gather_groups
    if external_mapping is not None:
        run_config.dist.external_gpu_device_mapping = external_mapping
    run_config.dist.bind_to_gpu_numa_node = bind_to_numa_node
    monkeypatch.setattr(initialize, "get_args", lambda: args)
    monkeypatch.setattr(initialize, "print_rank_0", Mock())
    monkeypatch.setattr(initialize.torch.cuda, "device_count", lambda: 2)
    device_calls = Mock()
    set_device = device_calls.set_device
    monkeypatch.setattr(initialize.torch.cuda, "set_device", set_device)
    monkeypatch.setattr(initialize, "_bind_to_device_numa_node", device_calls.bind)
    monkeypatch.setattr(initialize.torch.distributed, "is_initialized", lambda: False)
    pg_collection = ProcessGroupCollection()
    pg_collection.dp_cp_ag = object() if dist_ag else None
    pg_collection.expt_dp_ag = None
    init_pg, init_mpu = Mock(), Mock(return_value=pg_collection)
    monkeypatch.setattr(initialize.torch.distributed, "init_process_group", init_pg)
    force_init = Mock()
    monkeypatch.setattr(initialize.inprocess_restart, "maybe_force_nccl_backend_init", force_init)
    monkeypatch.setattr(initialize.mpu, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(initialize.mpu, "initialize_model_parallel", init_mpu)
    for name in (
        "get_tensor_model_parallel_world_size",
        "get_pipeline_model_parallel_world_size",
        "get_gtp_weight_remat_world_size",
    ):
        monkeypatch.setattr(initialize.mpu, name, lambda: 1)
    for name in ("TORCH_FR_DUMP_TEMP_FILE", "TORCH_NCCL_DEBUG_INFO_TEMP_FILE"):
        monkeypatch.delenv(name, raising=False)
    store = object()

    result = initialize._initialize_distributed(None, None, store)
    assert result is pg_collection

    expected_device = 0 if external_mapping else 1
    set_device.assert_called_once_with(expected_device)
    # The rank is bound to its GPU's NUMA node before the device is selected, unless turned off.
    bind = [call.bind(expected_device, 0)] if bind_to_numa_node else []
    assert device_calls.mock_calls == bind + [call.set_device(expected_device)]
    force_init.assert_called_once_with(torch.device(f"cuda:{expected_device}"))
    init_pg.assert_called_once_with(
        backend="gloo", store=store, world_size=4, rank=0, timeout=timedelta(minutes=37)
    )
    kwargs = init_mpu.call_args.kwargs
    assert kwargs["distributed_timeout_minutes"] == 37
    assert kwargs["nccl_communicator_config_path"] == "owned.yaml"
    assert kwargs["order"] == "tp-cp-ep-pp-dp"
    assert kwargs["high_priority_stream_groups"] == ["tp"]
    assert kwargs["use_sharp"] is True
    assert kwargs["create_separate_param_all_gather_groups"] is dist_ag
    assert kwargs["gtp_remat_num_sequence_shards"] == 1
    assert kwargs["sharp_enabled_group"] == "dp_replica"
    assert kwargs["create_gloo_process_groups"] is False
    assert vars(args) == original_args


@pytest.mark.parametrize("case", ["bound", "lazy-callback", "no-numa-binding", "no-gpu"])
def test_numa_binding_uses_active_device_of_initialized_group(monkeypatch, run_config, case):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    run_config.dist.lazy_mpu_init = case == "lazy-callback"
    run_config.dist.bind_to_gpu_numa_node = case != "no-numa-binding"
    monkeypatch.setattr(run_config, "finalize", Mock())
    monkeypatch.setattr(initialize, "get_args", lambda: args)
    for name in ("initialize_runtime_services", "setup_logging", "set_default_log_ranks"):
        monkeypatch.setattr(initialize, name, Mock())
    monkeypatch.setattr(initialize.tuning, "install", Mock())
    for name in ("set_tensor_model_parallel_world_size", "set_tensor_model_parallel_rank"):
        monkeypatch.setattr(initialize.mpu, name, Mock())
    # The group's owner selected device 1 for rank 3.
    calls = Mock()
    calls.current_device.return_value = 1
    monkeypatch.setattr(initialize.torch.cuda, "device_count", lambda: 0 if case == "no-gpu" else 2)
    monkeypatch.setattr(initialize.torch.cuda, "current_device", calls.current_device)
    monkeypatch.setattr(initialize.torch.cuda, "set_device", calls.set_device)
    monkeypatch.setattr(initialize, "_bind_to_device_numa_node", calls.bind)
    monkeypatch.setattr(initialize.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(initialize.torch.distributed, "get_rank", lambda: 3)
    monkeypatch.setattr(initialize.torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(initialize.torch.distributed, "init_process_group", calls.init_pg)

    finish = initialize.initialize_megatron(
        allow_no_cuda=True, skip_model_parallel_init=True, skip_random_seed=True
    )
    if case == "lazy-callback":
        finish()

    # Only the binding is added, on the active device: no device is selected, no group created.
    bind = [call.current_device(), call.bind(1, 3)] if case in ("bound", "lazy-callback") else []
    assert calls.mock_calls == bind


@pytest.mark.parametrize("vp_size", [None, 2])
@pytest.mark.parametrize(
    "separate_ag,explicit_pipeline_groups",
    [
        pytest.param(False, False, id="default"),
        pytest.param(True, False, id="default-ag"),
        pytest.param(True, True, id="explicit-ag"),
    ],
)
def test_pretrain_keeps_bootstrap_groups_out_of_default_pipeline_schedule(
    monkeypatch, run_config, separate_ag, explicit_pipeline_groups, vp_size
):
    from megatron.training import training

    class TrainReached(Exception):
        pass

    # Exercise pretrain through the train/evaluation handoff without GPU work.
    model_config = object()
    initialized = ProcessGroupCollection()
    initialized.dp_cp_ag = object() if separate_ag else None
    initialized.expt_dp_ag = object() if separate_ag else None
    supplied = ProcessGroupCollection() if explicit_pipeline_groups else None
    # The run loads as rank 1 of 2, while the global sampler would use rank 0 of 4.
    groups = supplied if supplied is not None else initialized
    groups.dp_gtp_remat = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
    monkeypatch.setattr(training.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(training.mpu, "get_data_parallel_world_size", lambda: 4)
    monkeypatch.setattr(training.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    communicator = SimpleNamespace(config=model_config) if supplied is not None else None
    run_config.dist.create_separate_param_all_gather_groups = separate_ag
    run_config.model.transformer.pipeline_model_parallel_size = 2
    run_config.model.transformer.virtual_pipeline_model_parallel_size = vp_size
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 8
    run_config.train.train_iters = 1
    monkeypatch.setattr(run_config, "validate", Mock())
    monkeypatch.setattr(run_config, "finalize", Mock())
    monkeypatch.setattr(training, "_STARTUP_TIMESTAMPS", {"program_start": None})
    monkeypatch.setattr(training, "_LEGACY_TRAIN_START_TIME", 0)
    monkeypatch.setattr(training, "get_args", lambda: Namespace(train_full_dataset=False))
    monkeypatch.setattr(
        training,
        "get_train_state",
        lambda: SimpleNamespace(
            iteration=0,
            consumed_train_samples=0,
            consumed_valid_samples=0,
            do_train=True,
            do_valid=False,
            do_test=False,
        ),
    )
    monkeypatch.setattr(training, "initialize_megatron", Mock(return_value=initialized))
    monkeypatch.setattr(training.ft_integration, "setup", Mock())
    monkeypatch.setattr(training, "one_logger_utils", Mock())
    monkeypatch.setattr(training, "get_timers", Mock(return_value=Mock()))
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr(training, "get_wandb_writer", lambda: None)
    monkeypatch.setattr(training, "_otel_telemetry_active", lambda: False)
    monkeypatch.setattr(training, "_otel_managed_span", lambda *a, **k: nullcontext())
    for name in (
        "set_jit_fusion_options",
        "warmup_training_kernels",
        "_start_otel_job_spans",
        "_end_otel_job_spans",
        "_backdated_otel_span",
        "set_startup_timestamps",
        "print_rank_0",
        "print_datetime",
    ):
        monkeypatch.setattr(training, name, Mock())
    monkeypatch.setattr(training.mpu, "get_tensor_model_parallel_group", Mock())
    monkeypatch.setattr(training.torch, "tensor", Mock(return_value=Mock(item=lambda: 0)))
    monkeypatch.setattr(training.torch.distributed, "all_reduce", Mock())
    # Exercise iterator construction and the real sampler without starting loader workers.
    monkeypatch.setattr(training, "broadcast_data_flags", Mock())
    monkeypatch.setattr(
        torch.utils.data, "DataLoader", lambda dataset, *, batch_sampler, **kwargs: batch_sampler
    )

    def datasets(num_samples, vp_stage=None):
        return range(8), None, None

    chunks = [SimpleNamespace(pg_collection=groups) for _ in range(vp_size or 1)]
    setup_model = Mock(return_value=(chunks, Mock(), Mock()))
    monkeypatch.setattr(training, "setup_model_and_optimizer", setup_model)
    monkeypatch.setattr(training, "get_model_config", lambda model: model_config)

    def train(
        forward_step_func,
        model,
        optimizer,
        opt_param_scheduler,
        train_data_iterator,
        *args,
        pg_collection,
        p2p_communicator,
        run_eval,
        **kwargs,
    ):
        model_groups = setup_model.call_args.kwargs["pg_collection"]
        assert model_groups is (supplied if supplied is not None else initialized)
        assert model_groups.dp_cp_ag is initialized.dp_cp_ag
        assert model_groups.expt_dp_ag is initialized.expt_dp_ag
        assert pg_collection is supplied
        assert p2p_communicator is communicator
        assert run_eval.keywords["pg_collection"] is supplied
        assert run_eval.keywords["p2p_communicator"] is communicator
        iterators = train_data_iterator if vp_size else [train_data_iterator]
        assert len(iterators) == len(chunks)
        for iterator in iterators:
            assert list(iterator.iterable) == [[1], [3], [5], [7]]
        raise TrainReached

    monkeypatch.setattr(training, "train", train)
    with pytest.raises(TrainReached):
        training.pretrain(
            run_config,
            datasets,
            None,
            Mock(),
            pg_collection=supplied,
            p2p_communicator=communicator,
        )


@pytest.mark.parametrize(
    "numa_node,rank_cpus,level,outcome",
    [
        pytest.param(
            "1\n",
            {0, 1, 2, 3, 8},
            logging.INFO,
            "bound 2 threads to CPUs 2-3,8-11 of NUMA node 1, kept 3 of 5 CPUs",
            id="bound",
        ),
        # An even spread of 10 CPUs over the machine's 24 puts 2.5 on the node; 1 is under half.
        pytest.param(
            "1\n",
            {0, 1, 4, 5, 6, 7, 8, 12, 13, 14},
            logging.WARNING,
            "CPU affinity unchanged (only 1 of 10 CPUs are on the GPU's NUMA node 1, "
            "CPUs 2-3,8-11)",
            id="few-cpus-on-the-node",
        ),
        pytest.param(
            "1\n",
            {20, 21},
            logging.WARNING,
            "CPU affinity unchanged (only 0 of 2 CPUs are on the GPU's NUMA node 1, "
            "CPUs 2-3,8-11)",
            id="no-cpus-on-the-node",
        ),
        pytest.param(
            "-1\n",
            {0, 1, 2, 3, 8},
            logging.INFO,
            "CPU affinity unchanged (the GPU reports no NUMA node)",
            id="no-numa-node",
        ),
        pytest.param(
            None,
            {0, 1, 2, 3, 8},
            logging.INFO,
            "CPU affinity unchanged (FileNotFoundError: [Errno 2] No such file or directory: "
            "'/sys/bus/pci/devices/0008:06:00.0/numa_node')",
            id="unreadable",
        ),
    ],
)
def test_numa_binding_narrows_each_thread_and_never_raises(
    monkeypatch, caplog, numa_node, rank_cpus, level, outcome
):
    files = {"/sys/devices/system/node/node1/cpulist": "2-3,8-11\n"}
    if numa_node is not None:
        files["/sys/bus/pci/devices/0008:06:00.0/numa_node"] = numa_node
    # Thread 1 is the rank's main thread. Thread 3 has exited since it was listed; thread 4 was
    # bound elsewhere by its launcher.
    affinity = {1: rank_cpus, 2: {8, 9}, 4: {20}}
    expected = dict(affinity)
    if outcome.startswith("bound"):
        # Each thread keeps the CPUs it already had on the node; none gains a CPU.
        expected[1] = {2, 3, 8}

    def read(path):
        if path not in files:
            raise FileNotFoundError(2, "No such file or directory", path)
        return io.StringIO(files[path])

    def affinity_of(thread):
        thread = thread or 1  # 0 is the calling thread
        if thread not in affinity:
            raise ProcessLookupError(thread)
        return affinity[thread]

    properties = SimpleNamespace(pci_domain_id=8, pci_bus_id=6, pci_device_id=0)
    monkeypatch.setattr(initialize.torch.cuda, "get_device_properties", lambda index: properties)
    monkeypatch.setattr(initialize, "open", read, raising=False)
    listdir = initialize.os.listdir
    monkeypatch.setattr(
        initialize.os,
        "listdir",
        lambda path: ["1", "2", "3", "4"] if path == "/proc/self/task" else listdir(path),
    )
    monkeypatch.setattr(initialize.os, "sysconf", lambda name: 24)
    monkeypatch.setattr(initialize.os, "sched_getaffinity", affinity_of)
    monkeypatch.setattr(initialize.os, "sched_setaffinity", affinity.__setitem__)

    with caplog.at_level(logging.INFO, logger=initialize.logger.name):
        initialize._bind_to_device_numa_node(1, 5)
    assert affinity == expected
    # Every outcome is one line; only a rank left off its GPU's node by its CPUs is a warning.
    assert caplog.record_tuples == [(initialize.logger.name, level, f"rank 5, cuda:1: {outcome}")]


@pytest.mark.parametrize("experimental", [False, True])
def test_parse_only_prepares_args(monkeypatch, isolated_globals, experimental):
    args = Namespace(use_checkpoint_args=False, yaml_cfg=None, enable_experimental=experimental)
    monkeypatch.setattr(arguments, "parse_args", Mock(return_value=args))
    monkeypatch.setattr(arguments, "validate_args", Mock())
    services = Mock()
    experimental_flag = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", services)
    monkeypatch.setattr(arguments, "set_experimental_flag", experimental_flag)

    assert arguments.parse_and_validate_args() is args
    assert global_vars.get_args() is args
    assert global_vars._GLOBAL_TRAIN_STATE is None
    services.assert_not_called()
    if experimental:
        experimental_flag.assert_called_once_with(True)
    else:
        experimental_flag.assert_not_called()

    replacement_args = deepcopy(args)
    monkeypatch.setattr(arguments, "parse_args", Mock(return_value=replacement_args))
    with pytest.raises(AssertionError, match="args is already initialized"):
        arguments.parse_and_validate_args()
    assert global_vars.get_args() is args
    services.assert_not_called()


@pytest.mark.parametrize("aliases", [None, False, True])
def test_explicit_inference_bootstrap_preserves_sparse_args(monkeypatch, isolated_globals, aliases):
    args = _runtime_args()
    # Sparse legacy namespaces must not acquire new checkpoint requirements.
    if aliases is not None:
        for name in ("save_optim", "save_rng", "load_optim", "load_rng"):
            setattr(args, f"no_{name}", aliases)
        args.ckpt_fully_parallel_save = aliases
        args.ckpt_fully_parallel_load = aliases
        args.profile = aliases
    initialize = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", initialize)
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    global_vars.set_global_variables(args, cfg)
    assert global_vars.get_args() is args
    assert global_vars.get_run_config() is cfg
    assert cfg.model is None
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    cfg.validate()
    cfg.finalize()
    cfg.finalize()
    assert cfg.to_dict() == before
    assert cfg.checkpoint.save_optim is (not aliases)
    assert cfg.checkpoint.save_rng is (not aliases)
    assert cfg.checkpoint.load_optim is (not aliases)
    assert cfg.checkpoint.load_rng is (not aliases)
    assert cfg.checkpoint.fully_parallel_save is (True if aliases is None else aliases)
    assert cfg.checkpoint.fully_parallel_load is bool(aliases)
    assert cfg.profiling.use_nsys_profiler is bool(aliases)
    initialize.assert_called_once_with(args, build_tokenizer=True, training=False)
    with pytest.raises(AssertionError, match="already initialized"):
        global_vars.set_global_variables(args, cfg)


def test_inference_can_defer_model_even_with_dimensions(monkeypatch):
    args = _runtime_args()
    args.num_layers = 2
    args.hidden_size = 32
    args.num_attention_heads = 4
    builder = Mock(side_effect=AssertionError("model discovery has not finished"))
    monkeypatch.setattr("megatron.training.argument_utils.model_config_from_args", builder)
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    assert cfg.model is None
    builder.assert_not_called()


def test_explicit_training_bootstrap_preserves_config(monkeypatch, isolated_globals, run_config):
    args = _runtime_args()
    cfg = run_config
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    cfg.train.train_iters = 7
    cfg.train.micro_batch_size = 2
    cfg.logger.log_interval = 3
    initialize = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", initialize)

    global_vars.set_global_variables(args, cfg, build_tokenizer=False)

    assert global_vars.get_args() is args
    assert global_vars.get_run_config() is cfg
    assert global_vars.get_run_config().train.train_iters == 7
    assert global_vars.get_run_config().logger.log_interval == 3
    initialize.assert_called_once_with(args, build_tokenizer=False, training=True)


def test_bootstrap_rejects_registered_config_before_setting_args(monkeypatch, isolated_globals):
    args = _runtime_args()
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    global_vars.set_run_config(cfg)
    initialize = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", initialize)

    with pytest.raises(AssertionError, match="run config is already initialized"):
        global_vars.set_global_variables(args, cfg)

    assert global_vars._GLOBAL_ARGS is None
    assert global_vars.get_run_config() is cfg
    initialize.assert_not_called()


def test_parse_restores_checkpoint_args_before_validation_and_config(monkeypatch, isolated_globals):
    from megatron.training import checkpointing

    args = Namespace(
        use_checkpoint_args=True,
        yaml_cfg=None,
        enable_experimental=False,
        load="resume",
        pretrained_checkpoint="pretrained",
        non_persistent_ckpt_type=None,
        padded_vocab_size=None,
    )
    events = []
    monkeypatch.setattr(arguments, "parse_args", Mock(return_value=args))

    def restore(received_args, load_arg="load"):
        assert received_args is args
        events.append(load_arg)
        if load_arg == "load":
            received_args.padded_vocab_size = 512

    def validate(received_args, defaults):
        assert received_args.padded_vocab_size == 512
        events.append("validate")

    monkeypatch.setattr(checkpointing, "load_args_from_checkpoint", restore)
    monkeypatch.setattr(arguments, "validate_args", validate)
    runtime = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", runtime)

    assert arguments.parse_and_validate_args() is args
    assert events == ["pretrained_checkpoint", "load", "validate"]
    assert global_vars.get_args().padded_vocab_size == 512
    runtime.assert_not_called()


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize("checkpoint_vocab", [None, 256])
def test_vocabulary_resolves_after_config_construction(
    monkeypatch, isolated_globals, adapter, checkpoint_vocab
):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.padded_vocab_size = checkpoint_vocab
    args.vocab_size = None
    model_cfg = adapter(
        args,
        config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4),
        vocab_size_from_tokenizer=True,
    )
    assert model_cfg.vocab_size == checkpoint_vocab
    cfg = SimpleNamespace(
        model=model_cfg, tokenizer=_default_config_from_args(TokenizerConfig, args)
    )
    global_vars.set_args(args)

    def initialize_services(received_args):
        # Config construction has finished without creating a tokenizer.
        assert cfg.model.vocab_size == checkpoint_vocab
        assert received_args is args
        if cfg.tokenizer.padded_vocab_size is None:
            cfg.tokenizer.padded_vocab_size = 128

    initialize = Mock(side_effect=initialize_services)
    monkeypatch.setattr(global_vars, "initialize_runtime_services", initialize)
    global_vars.initialize_runtime_services(args)
    resolve_tokenizer_vocab_size(cfg)

    assert model_cfg.vocab_size == (128 if checkpoint_vocab is None else checkpoint_vocab)
    assert model_cfg.should_pad_vocab is False
    assert cfg.tokenizer.padded_vocab_size == model_cfg.vocab_size
    initialize.assert_called_once_with(args)


@pytest.mark.parametrize("use_bootstrap", [False, True])
@pytest.mark.parametrize("dataset_length", [None, 16])
def test_runtime_service_order_and_microbatch_inputs(
    monkeypatch, isolated_globals, use_bootstrap, dataset_length, run_config
):
    args = _runtime_args()
    cfg = run_config
    monkeypatch.setattr(global_vars, "safe_get_rank", lambda: 0)
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 2
    # Runtime services must use the container even when legacy args disagree.
    args.global_batch_size = 99
    args.micro_batch_size = 99
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            max_seq_length_per_sample=dataset_length or 32,
        ),
        seq_length=32,
        vocab_size=128,
    )
    if dataset_length is not None:
        from megatron.core.datasets.gpt_dataset import GPTDatasetConfig

        cfg.data.dataset = GPTDatasetConfig(
            random_seed=1234,
            sequence_length=dataset_length,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        )
    if not use_bootstrap:
        global_vars.set_args(args)
        global_vars.set_run_config(cfg)
    calls = []
    microbatches = Mock(side_effect=lambda **kwargs: calls.append("microbatches"))
    monkeypatch.setattr(global_vars, "init_num_microbatches_calculator", microbatches)

    for name in (
        "_build_tokenizer",
        "_set_tensorboard_writer",
        "_set_wandb_writer",
        "_set_one_logger",
        "_set_adlr_autoresume",
        "_set_timers",
        "_set_energy_monitor",
        "_set_telemetry",
    ):

        if name == "_set_adlr_autoresume":

            def record(service=name):
                calls.append(service)

        elif name == "_build_tokenizer":

            def record(_, received_args, service=name, **kwargs):
                assert received_args is args
                assert kwargs == ({"include_training": True} if service == "_set_telemetry" else {})
                calls.append(service)

        else:

            def record(received_args, service=name, **kwargs):
                assert received_args is args
                assert kwargs == ({"include_training": True} if service == "_set_telemetry" else {})
                calls.append(service)

        monkeypatch.setattr(global_vars, name, record)

    initialize_train_state = global_vars._set_train_state

    def record_train_state():
        assert global_vars.get_args() is args
        calls.append("_set_train_state")
        initialize_train_state()

    monkeypatch.setattr(global_vars, "_set_train_state", record_train_state)
    assert global_vars._GLOBAL_TRAIN_STATE is None
    if use_bootstrap:
        global_vars.set_global_variables(args, cfg)
    else:
        global_vars.initialize_runtime_services(args, training=True)
    assert isinstance(global_vars.get_train_state(), global_vars.TrainState)
    assert calls == [
        "_build_tokenizer",
        "_set_wandb_writer",
        "_set_telemetry",
        "microbatches",
        "_set_tensorboard_writer",
        "_set_one_logger",
        "_set_adlr_autoresume",
        "_set_timers",
        "_set_energy_monitor",
        "_set_train_state",
    ]
    microbatches.assert_called_once_with(
        rank=0,
        rampup_batch_size=None,
        global_batch_size=8,
        micro_batch_size=2,
        data_parallel_size=2,
        decrease_batch_size_if_needed=False,
        step_batch_size_schedule=None,
        seq_length=dataset_length or 32,
    )


def test_vlm_length_resolution_includes_images_and_parallel_padding():
    from pretrain_vlm import resolve_vlm_sequence_lengths

    args = SimpleNamespace(
        dataloader_seq_length=24,
        seq_length=32,
        img_h=28,
        img_w=28,
        patch_dim=14,
        disable_vision_class_token=False,
        context_parallel_size=2,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        decoder_seq_length=None,
        max_seq_length_per_sample=None,
        max_position_embeddings=24,
        position_embedding_type="rope",
    )
    # 24 text + 4 patches + one class token, padded to a multiple of 2 * CP.
    assert resolve_vlm_sequence_lengths(args) == (24, 3)
    assert args.max_seq_length_per_sample == args.max_position_embeddings == 32


def test_custom_model_config_does_not_receive_vocabulary(monkeypatch, isolated_globals):
    custom_model = SimpleNamespace()
    cfg = SimpleNamespace(model=custom_model, tokenizer=TokenizerConfig(padded_vocab_size=128))
    resolve_tokenizer_vocab_size(cfg)
    assert vars(custom_model) == {}


@pytest.mark.parametrize(
    "world_size, mimo_llm_world_size, parallel_kwargs, expected_dp, expected_batch",
    [
        (8, None, {"tensor_model_parallel_size": 2}, 4, 4),
        (16, 8, {"tensor_model_parallel_size": 2}, 4, 4),
        (
            32,
            None,
            {
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 2,
                "pipeline_dtype": torch.float32,
                "context_parallel_size": 2,
            },
            4,
            4,
        ),
        (
            16,
            None,
            {
                "tensor_model_parallel_size": 2,
                "tensor_parallel_num_weight_shards": 8,
                "sequence_parallel": True,
                "tensor_parallel_num_sequence_shards": 4,
                "context_parallel_size": 4,
            },
            1,
            2,
        ),
        (
            64,
            32,
            {
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 2,
                "pipeline_dtype": torch.float32,
                "tensor_parallel_num_weight_shards": 8,
                "sequence_parallel": True,
                "tensor_parallel_num_sequence_shards": 4,
                "context_parallel_size": 4,
            },
            1,
            2,
        ),
    ],
)
def test_training_batch_topology_uses_model_config(
    monkeypatch,
    run_config,
    world_size,
    mimo_llm_world_size,
    parallel_kwargs,
    expected_dp,
    expected_batch,
):
    from examples.mimo.training.builder import MimoBuildConfig
    from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
    from megatron.training.config import DataConfig

    args = _runtime_args()
    args.world_size = args.mimo_llm_world_size = 999
    args.data_parallel_size = args.batch_parallel_size = 999
    args.global_batch_size = args.micro_batch_size = args.train_iters = 999
    original_args = vars(args).copy()
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size", lambda: world_size
    )
    monkeypatch.setattr(global_vars, "safe_get_world_size", lambda: world_size)
    run_config.train.micro_batch_size = 2
    run_config.train.train_iters = 10
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    run_config.model = MimoBuildConfig(
        transformer=TransformerConfig(
            num_layers=2, hidden_size=32, num_attention_heads=4, **parallel_kwargs
        ),
        seq_length=32,
        vocab_size=128,
        mimo_llm_world_size=mimo_llm_world_size,
    )
    run_config.data = DataConfig(
        dataset_type=MockGPTDataset,
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=32,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
    )
    microbatches = Mock()
    monkeypatch.setattr(global_vars, "init_num_microbatches_calculator", microbatches)
    for name in (
        "_set_wandb_writer",
        "_set_telemetry",
        "_set_tensorboard_writer",
        "_set_one_logger",
        "_set_adlr_autoresume",
        "_set_timers",
        "_set_energy_monitor",
        "_set_train_state",
    ):
        monkeypatch.setattr(global_vars, name, Mock())
    monkeypatch.setattr(global_vars, "_detect_gpu_identity", Mock(return_value={}))
    telemetry = []
    monkeypatch.setattr(
        global_vars,
        "_set_telemetry",
        lambda args, **kwargs: telemetry.append(global_vars.build_telemetry_resource_attrs(args)),
    )
    run_config.finalize()
    global_vars.initialize_runtime_services(args, build_tokenizer=False, training=True)
    assert vars(args) == original_args
    assert run_config.get_model_world_size() == (mimo_llm_world_size or world_size)
    assert run_config.get_data_parallel_size() == expected_dp
    assert run_config.get_batch_parallel_size() == expected_batch
    assert run_config.data.dataset.data_parallel_size == expected_dp
    assert (
        run_config.data.dataset.context_parallel_size
        == run_config.model.transformer.context_parallel_size
    )
    assert microbatches.call_args.kwargs['data_parallel_size'] == expected_batch
    assert telemetry[0]['dl.data_parallel.size'] == expected_dp
    assert telemetry[0]['dl.tensor_parallel.size'] == 2
    assert telemetry[0]['megatron.hidden_size'] == 32
    assert telemetry[0]['dl.batch_size'] == run_config.train.global_batch_size
    assert telemetry[0]['megatron.micro_batch_size'] == 2
    assert telemetry[0]['megatron.train_iters'] == 10
    assert telemetry[0] == global_vars.build_telemetry_resource_attrs(args)

    # Explicit layout inspection must not depend on the actual launch or mutate the config.
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("Explicit layout must not discover world size")),
    )
    before = deepcopy(run_config.to_dict())
    layout = run_config.get_parallel_layout(2 * (mimo_llm_world_size or world_size))
    assert layout.dp == 2 * expected_dp
    assert layout.batch_parallel_size == 2 * expected_batch
    assert run_config.to_dict() == before


@pytest.mark.parametrize("spec", [None, ["local"], ["custom_module", "custom_spec"]])
def test_bert_spec_is_resolved_at_config_boundary(monkeypatch, tmp_path, run_config, spec):
    import megatron.training.argument_utils as adapters
    from megatron.core.models.bert.bert_layer_specs import bert_layer_local_spec

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.spec = spec
    args.max_position_embeddings = 32
    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    monkeypatch.setattr(adapters, "core_transformer_config_from_args", lambda args: transformer)
    imported = Mock(return_value=bert_layer_local_spec)
    monkeypatch.setattr(adapters, "import_module", imported)
    model = model_config_from_args(args, model_config_cls=BertModelConfig)
    assert model.transformer_layer_spec is (None if spec is None else bert_layer_local_spec)
    assert imported.call_count == int(spec is not None and spec[0] != "local")
    run_config.model = model
    restored = type(run_config).from_dict(run_config.to_dict())
    assert restored.to_dict() == run_config.to_dict()
    path = tmp_path / "bert.yaml"
    run_config.to_yaml(path)
    restored = type(run_config).from_yaml(path)
    assert restored.to_dict() == run_config.to_dict()
    if spec is not None:
        original_mlp = model.transformer_layer_spec.submodules.mlp
        restored_mlp = restored.model.transformer_layer_spec.submodules.mlp
        assert restored_mlp.func == original_mlp.func
        for name in ("linear_fc1", "linear_fc2"):
            assert getattr(restored_mlp.keywords["submodules"], name) is getattr(
                original_mlp.keywords["submodules"], name
            )


@pytest.mark.parametrize("model_cls", [BertModelConfig, T5ModelConfig])
@pytest.mark.parametrize("untie", [False, True])
def test_callback_model_defaults_preserve_cli_policy(monkeypatch, model_cls, untie):
    import megatron.training.argument_utils as adapters

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args(["--untie-embeddings-and-output-weights"] if untie else [])
    args.max_position_embeddings = 32
    args.encoder_num_layers = 2
    args.rotary_seq_len_interpolation_factor = 2.0
    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    monkeypatch.setattr(adapters, "core_transformer_config_from_args", lambda args: transformer)
    kwargs = {"encoder_num_layers": 2} if model_cls is T5ModelConfig else {}
    assert not model_cls(
        transformer=transformer, seq_length=32, **kwargs
    ).share_embeddings_and_output_weights
    model = model_config_from_args(args, model_config_cls=model_cls)
    assert model.share_embeddings_and_output_weights is (not untie)
    if model_cls is T5ModelConfig:
        assert model.seq_len_interpolation_factor == 2.0


@pytest.mark.parametrize("known_vocab", [None, 512])
@pytest.mark.parametrize(
    "model_cls", [BertModelConfig, T5ModelConfig, LLaVAModelConfig, MimoBuildConfig]
)
def test_callback_model_config_owns_shared_inputs(
    monkeypatch, isolated_globals, run_config, known_vocab, model_cls
):
    """Callback applications keep a typed model without selecting a GPT/Hybrid builder."""
    import megatron.training.argument_utils as adapters
    from megatron.training.config import PretrainConfigContainer

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.max_position_embeddings = 2048
    args.mimo_llm_world_size = 8
    args.encoder_num_layers = 3
    args.padded_vocab_size = known_vocab
    transformer = TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4)
    convert = Mock(return_value=transformer)
    monkeypatch.setattr(adapters, "core_transformer_config_from_args", convert)
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 16)

    model = model_config_from_args(args, model_config_cls=model_cls)
    convert.assert_called_once_with(args)
    cfg = run_config
    cfg.model = model
    cfg.tokenizer.padded_vocab_size = 256
    resolve_tokenizer_vocab_size(cfg)
    args.padded_vocab_size = 999
    args.max_position_embeddings = 32

    assert type(cfg.model) is model_cls
    assert cfg.model.transformer is transformer
    assert cfg.model.seq_length == 2048
    if model_cls is MimoBuildConfig:
        assert cfg.model.mimo_llm_world_size == 8
        assert cfg.get_model_world_size() == 8
    else:
        assert not hasattr(cfg.model, "mimo_llm_world_size")
        assert cfg.get_model_world_size() == 16
    if model_cls is BertModelConfig:
        assert cfg.model.bert_binary_head == args.bert_binary_head
        assert not hasattr(cfg.model, "hybrid_layer_pattern")
        assert not hasattr(cfg.model, "rotary_percent")
    if model_cls is T5ModelConfig:
        assert cfg.model.encoder_num_layers == 3
        assert not hasattr(cfg.model, "hybrid_layer_pattern")
    assert cfg.model.vocab_size == (256 if known_vocab is None else known_vocab)
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert type(restored.model) is model_cls
    assert restored.to_dict() == cfg.to_dict()


@pytest.mark.parametrize(
    "section, name, value, error",
    [
        ("checkpoint", "ckpt_format", "torch", "requires torch_dist"),
        ("ddp", None, TorchFullyShardedDataParallelConfig(), "not FSDP"),
        ("ddp", "use_megatron_fsdp", True, "not FSDP"),
        ("dist", "use_tp_pp_dp_mapping", True, "TP-PP-DP mapping"),
    ],
)
def test_native_gtp_sequence_sharding_validates_cross_config_inputs(
    run_config, section, name, value, error
):
    run_config.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            tensor_parallel_num_weight_shards=8,
            sequence_parallel=True,
            tensor_parallel_num_sequence_shards=4,
            context_parallel_size=4,
        ),
        seq_length=32,
    )
    run_config.validate()
    if name is None:
        setattr(run_config, section, value)
    else:
        owner = getattr(run_config, section)
        assert hasattr(owner, name)
        setattr(owner, name, value)
    with pytest.raises(ValueError, match=error):
        run_config.validate()


@pytest.mark.parametrize(
    "wrap_with_ddp, retained_collection", [(False, False), (True, False), (True, True)]
)
def test_get_model_requires_retained_ag_groups_only_for_wrapped_models(
    monkeypatch, run_config, wrap_with_ddp, retained_collection
):
    from megatron.training import training

    run_config.dist.create_separate_param_all_gather_groups = True
    monkeypatch.setattr(training, "get_args", lambda: Namespace())
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    groups = ProcessGroupCollection()
    if retained_collection:
        groups.dp_cp_ag = object()
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", Mock(return_value=groups))

    class ReachedModelProvider(Exception):
        pass

    provider = Mock(side_effect=ReachedModelProvider)
    missing_training_groups = wrap_with_ddp and not retained_collection
    error = RuntimeError if missing_training_groups else ReachedModelProvider
    match = "Attach the returned AG handles" if missing_training_groups else None
    with pytest.raises(error, match=match):
        training.get_model(
            provider,
            wrap_with_ddp=wrap_with_ddp,
            pg_collection=groups if retained_collection else None,
        )
    if missing_training_groups:
        provider.assert_not_called()
    else:
        assert provider.call_args.kwargs["pg_collection"] is groups


def test_callback_upcycling_uses_temporary_dense_config(monkeypatch, run_config):
    from megatron.training import training

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.skip_train = True
    run_config.validation.skip_train = True
    args.moe_use_upcycling = True
    args.moe_upcycling_granularity = 2
    args.num_experts = 2
    args.expert_model_parallel_size = 1
    args.ffn_hidden_size = 64
    run_config.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
        ),
        seq_length=16,
        vocab_size=128,
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(training, "unwrap_model", lambda model: model)
    monkeypatch.setattr(training, "checkpoint_exists", lambda path: False)
    # This setup stub builds no process groups for the new startup memory reports.
    monkeypatch.setattr(training, "_get_model_pg_collection", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "report_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "barrier", Mock())
    built_configs = []

    class ReachedDenseModel(Exception):
        pass

    def build(*unused, config, **kwargs):
        built_configs.append(config)
        if len(built_configs) == 2:
            raise ReachedDenseModel
        return [SimpleNamespace()]

    monkeypatch.setattr(training, "get_model", build)
    with pytest.raises(ReachedDenseModel):
        training.setup_model_and_optimizer(
            Mock(), model_provider_func=Mock(), cfg_container=run_config
        )
    assert built_configs[0] is run_config.model.transformer
    assert built_configs[1].num_moe_experts is None
    assert built_configs[1].expert_model_parallel_size == 1
    assert built_configs[1].ffn_hidden_size == 128
    assert run_config.model.transformer.num_moe_experts == 2
    assert run_config.model.transformer.ffn_hidden_size == 64


def test_sample_generator_provider_forwards_get_model_inputs(monkeypatch, run_config):
    from examples.academic_paper_scripts.detxoify_lm import generate_samples_gpt as provider

    args = Mock(transformer_impl="local")
    args.spec = None
    monkeypatch.setattr(provider, "get_args", lambda: args)
    monkeypatch.setattr(provider, "get_gpt_layer_local_spec", Mock())
    build = Mock()
    monkeypatch.setattr(provider, "GPTModel", build)

    config = run_config.model.transformer
    groups = Mock()
    provider.model_provider(
        pre_process=False, post_process=True, config=config, pg_collection=groups, vp_stage=1
    )

    assert build.call_args.kwargs["config"] is config
    assert build.call_args.kwargs["pg_collection"] is groups
    assert build.call_args.kwargs["vp_stage"] == 1


@pytest.mark.parametrize("family", ["bert", "t5"])
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("binary_head", [False, True])
def test_callbacks_construct_from_registered_model_config(
    monkeypatch, isolated_globals, family, inference, binary_head
):
    """Direct callbacks, including converters that bypass get_model, use the same owner."""
    import importlib

    provider = importlib.import_module(f"examples.{family}.pretrain_{family}")
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 32, 4
    args.max_position_embeddings, args.padded_vocab_size = 64, 128
    args.params_dtype = torch.float32
    args.main_grads_dtype = args.main_params_dtype = torch.float32
    args.exp_avg_dtype = args.exp_avg_sq_dtype = torch.float32
    args.encoder_num_layers = 2
    args.relative_attention_num_buckets = 32
    args.relative_attention_max_distance = 128
    args.bert_binary_head = binary_head
    model_cls = BertModelConfig if family == "bert" else T5ModelConfig
    model = model_config_from_args(args, model_config_cls=model_cls)
    cfg = (
        inference_cfg_container_from_args(args, model)
        if inference
        else pretrain_cfg_container_from_args(args, model)
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", cfg)
    monkeypatch.setattr(provider, "get_args", lambda: args)
    build = Mock()
    monkeypatch.setattr(provider, "BertModel" if family == "bert" else "T5Model", build)
    # Both callbacks resolve the global process groups themselves and pass them on.
    global_groups = Mock()
    monkeypatch.setattr(
        provider.ProcessGroupCollection, "use_mpu_process_groups", Mock(return_value=global_groups)
    )
    for name in (
        "hidden_size",
        "num_layers",
        "padded_vocab_size",
        "max_position_embeddings",
        "untie_embeddings_and_output_weights",
        "fp16_lm_cross_entropy",
        "position_embedding_type",
        "rotary_percent",
        "bert_binary_head",
        "encoder_num_layers",
        "relative_attention_num_buckets",
        "relative_attention_max_distance",
    ):
        delattr(args, name)

    provider.model_provider()

    assert build.call_args.kwargs["config"] is cfg.model.transformer
    assert build.call_args.kwargs["vocab_size"] == 128
    assert build.call_args.kwargs["max_sequence_length"] == 64
    assert build.call_args.kwargs["share_embeddings_and_output_weights"] is True
    assert build.call_args.kwargs["pg_collection"] is global_groups
    if family == "bert":
        assert build.call_args.kwargs["add_binary_head"] is binary_head
        assert build.call_args.kwargs["num_tokentypes"] == (2 if binary_head else 0)
        batch = tuple(object() for _ in range(6))
        monkeypatch.setattr(provider, "get_batch", lambda _: batch)
        monkeypatch.setattr(provider, "get_timers", Mock())
        forward = Mock()
        provider.forward_step(None, forward)
        assert forward.call_args.kwargs["tokentype_ids"] is (batch[1] if binary_head else None)

        dataset_config = Mock()
        monkeypatch.setattr(provider, "BERTMaskedWordPieceDatasetConfig", dataset_config)
        monkeypatch.setattr(provider, "get_tokenizer", Mock())
        dataset_builder = Mock()
        dataset_builder.return_value.build.return_value = (None, None, None)
        monkeypatch.setattr(provider, "BlendedMegatronDatasetBuilder", dataset_builder)
        provider.train_valid_test_datasets_provider([1, 1, 1], sequence_length=64)
        assert dataset_config.call_args.kwargs["classification_head"] is binary_head
    else:
        assert build.call_args.kwargs["encoder_config"].num_layers == 2
        assert build.call_args.kwargs["relative_attention_num_buckets"] == 32
        assert build.call_args.kwargs["relative_attention_max_distance"] == 128
        assert build.call_args.kwargs["pg_collection"] is global_groups


@pytest.mark.parametrize("fp8_recipe", ["delayed", "tensorwise"])
def test_model_precision_is_derived_centrally(monkeypatch, run_config, fp8_recipe):
    from megatron.core.optimizer import OptimizerConfig

    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 1)
    run_config.train.micro_batch_size = 1

    run_config.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp8="hybrid",
            fp8_recipe=fp8_recipe,
        ),
        seq_length=64,
    )
    run_config.optimizer = OptimizerConfig(use_precision_aware_optimizer=True, fp8_recipe="delayed")
    assert run_config.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8
    run_config.finalize()
    assert run_config.optimizer.bf16 and not run_config.optimizer.fp16
    assert run_config.optimizer.params_dtype is torch.bfloat16
    assert run_config.optimizer.fp8_recipe == fp8_recipe
    # The recipe also changes an optimizer-derived precision flag, not just metadata.
    assert run_config.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is (
        fp8_recipe == "delayed"
    )


@pytest.mark.parametrize("missing_model", [False, True])
@pytest.mark.parametrize("consumer", ["model", "dataset", "batch", "mimo_data", "radio"])
def test_vlm_consumers_reject_incompatible_model_config(
    monkeypatch, run_config, consumer, missing_model
):
    import pretrain_vlm
    from examples.mimo.model_providers.radio_encoder import radio_vision_encoder_spec
    from examples.mimo.training.data import build_train_valid_test_data_loaders

    if missing_model:
        run_config.model = None
    # The default fixture supplies GPTModelConfig: valid for training, not vision consumers.
    args = Namespace()
    monkeypatch.setattr(pretrain_vlm, "get_args", lambda: args)
    calls = {
        "model": lambda: pretrain_vlm.model_provider(mp_padding_needed=0),
        "dataset": lambda: pretrain_vlm.train_valid_test_datasets_provider([], sequence_length=16),
        "batch": lambda: pretrain_vlm.get_batch(None),
        "mimo_data": lambda: build_train_valid_test_data_loaders(args, None),
        "radio": lambda: radio_vision_encoder_spec(args, None, None),
    }
    with pytest.raises(TypeError, match="Expected .*Config.*got (GPTModelConfig|NoneType)"):
        calls[consumer]()


@pytest.mark.parametrize(
    "cp_size,qkv_format,decoder_length,expected_model_length,transformer_impl",
    [
        (1, "sbhd", None, 20, "transformer_engine"),
        (2, "sbhd", None, 20, "transformer_engine"),
        (2, "thd", None, 40, "transformer_engine"),
        (1, "sbhd", 32, 32, "transformer_engine"),
        (2, "thd", 32, 64, "transformer_engine"),
        (1, "sbhd", None, 20, "local"),
        (1, "sbhd", 32, 32, "local"),
    ],
)
@pytest.mark.parametrize("inference", [False, True])
def test_llava_callback_consumes_its_model_config(
    monkeypatch,
    isolated_globals,
    run_config,
    cp_size,
    qkv_format,
    decoder_length,
    expected_model_length,
    transformer_impl,
    inference,
):
    import pretrain_vlm
    from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.utils import attention_mask_func

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    pretrain_vlm.add_vlm_extra_args(parser)
    args = parser.parse_args([])
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 32, 4
    args.encoder_num_layers = 1
    args.max_position_embeddings, args.padded_vocab_size = 64, 128
    args.seq_length, args.decoder_seq_length = 16, decoder_length
    args.context_parallel_size, args.micro_batch_size = cp_size, 2
    args.params_dtype = torch.float32
    args.ckpt_format = "torch"
    args.transformer_impl = transformer_impl
    monkeypatch.setattr(pretrain_vlm, "get_num_image_embeddings", lambda *a, **kw: 4)
    _, padding_needed = pretrain_vlm.resolve_vlm_sequence_lengths(args)
    cfg = run_config
    cfg.checkpoint.ckpt_format = "torch"
    cfg.model = model_config_from_args(args, model_config_cls=LLaVAModelConfig)
    cfg.model.rotary_base = 12345
    cfg.model.rope_scaling = True
    cfg.model.img_h, cfg.model.img_w, cfg.model.patch_dim = 32, 48, 8
    cfg.model.drop_vision_class_token = True
    cfg.model.freeze_language_model = True
    cfg.model.freeze_vision_model = True
    if inference:
        cfg = inference_cfg_container_from_args(args, cfg.model)
        monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", cfg)
    else:
        cfg.train.micro_batch_size = 2
        args.micro_batch_size = (
            999  # Training must use the config; inference keeps its CLI adapter.
        )
    monkeypatch.setattr(pretrain_vlm, "get_args", lambda: args)
    monkeypatch.setattr(pretrain_vlm, "get_num_image_embeddings", lambda *a, **kw: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(pretrain_vlm.context_parallel, "get_padding", lambda *a: 0)
    monkeypatch.setattr(pretrain_vlm.parallel_state, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(pretrain_vlm.parallel_state, "is_pipeline_last_stage", lambda: True)
    build = Mock()
    monkeypatch.setattr(pretrain_vlm, "LLaVAModel", build)
    # The VLM callback resolves the global process groups itself and passes them on.
    global_groups = Mock()
    monkeypatch.setattr(
        pretrain_vlm.ProcessGroupCollection,
        "use_mpu_process_groups",
        Mock(return_value=global_groups),
    )
    args.rotary_base = 999
    args.use_rope_scaling = False
    args.padded_vocab_size = 999

    args.use_packed_sequence = qkv_format == "thd"
    for name in (
        "img_h",
        "img_w",
        "patch_dim",
        "disable_vision_class_token",
        "freeze_LM",
        "freeze_ViT",
    ):
        delattr(args, name)
    pretrain_vlm.model_provider(mp_padding_needed=padding_needed)

    assert build.call_args.kwargs["language_vocab_size"] == 128
    assert build.call_args.kwargs["language_rotary_base"] == 12345
    assert build.call_args.kwargs["language_rope_scaling"] is True
    assert build.call_args.kwargs["language_transformer_config"].hidden_size == 32
    assert build.call_args.kwargs["vision_transformer_config"].num_layers == 1
    assert build.call_args.kwargs["pg_collection"] is global_groups
    assert cfg.model.transformer.num_layers == 2
    assert build.call_args.kwargs["img_h"] == 32
    assert build.call_args.kwargs["img_w"] == 48
    assert build.call_args.kwargs["patch_dim"] == 8
    assert build.call_args.kwargs["drop_vision_class_token"] is True
    assert build.call_args.kwargs["language_max_sequence_length"] == expected_model_length
    mask_type = build.call_args.kwargs[
        "language_transformer_layer_spec"
    ].submodules.self_attention.params["attn_mask_type"]
    if transformer_impl == "local":
        softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=mask_type,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )
        probs = softmax(torch.zeros(1, 1, 2, 2, device="cuda"), None)
        torch.testing.assert_close(
            probs[0, 0], torch.tensor([[1.0, 0.0], [0.5, 0.5]], device="cuda")
        )
        assert mask_type == AttnMaskType.causal
    else:
        assert mask_type == (
            AttnMaskType.padding_causal if decoder_length is not None else AttnMaskType.causal
        )
    build.return_value.freeze.assert_called_once_with(
        freeze_language_model=True, freeze_vision_model=True, freeze_vision_projection=False
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("objective", ["classify", "inpaint", "dino"])
def test_vision_objective_preserves_cli_master_switch(enabled, objective):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    flags = ["--vision-pretraining-type", objective]
    if enabled:
        flags.append("--vision-pretraining")
    args = parser.parse_args(flags)
    args.main_grads_dtype = args.main_params_dtype = torch.float32
    args.params_dtype = torch.float32
    args.exp_avg_dtype = args.exp_avg_sq_dtype = torch.float32
    model = GPTModelConfig(
        transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
        seq_length=64,
    )
    cfg = pretrain_cfg_container_from_args(args, model)
    assert cfg.train.vision_pretraining_type == (objective if enabled else None)


@pytest.mark.parametrize(
    "overlap,decoder_length,expected",
    [
        (True, None, 2050),
        (True, 4096, 4096),
        (False, None, 2050),
        (False, 4096, 4096),
        (True, 2048, "must be at least"),
        (False, 4095, "must be divisible"),
    ],
)
@pytest.mark.parametrize("explicit_text_length", [False, True])
def test_mock_vlm_resolves_padding_before_startup(
    overlap, decoder_length, expected, explicit_text_length
):
    import pretrain_vlm

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    pretrain_vlm.add_vlm_extra_args(parser)
    args = parser.parse_args(
        [
            "--img-h",
            "256",
            "--img-w",
            "256",
            "--patch-dim",
            "16",
            "--dataloader-seq-length",
            "1792",
            "--seq-length",
            "2048",
            "--tensor-model-parallel-size",
            "2",
            "--sequence-parallel",
        ]
        + (["--tp-comm-overlap"] if overlap else [])
        + (["--decoder-seq-length", str(decoder_length)] if decoder_length is not None else [])
    )
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 32, 4
    args.max_position_embeddings, args.params_dtype = 4096, torch.float32
    if not explicit_text_length:
        # The inference caller does not register the mock-training data-length flag.
        del args.dataloader_seq_length
        args.seq_length = 1792
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            pretrain_vlm.resolve_vlm_sequence_lengths(args)
        return
    text_length, _ = pretrain_vlm.resolve_vlm_sequence_lengths(args)
    model = model_config_from_args(args, model_config_cls=LLaVAModelConfig)
    assert model.transformer.tp_comm_overlap == overlap
    assert text_length == 1792
    assert model.transformer.max_seq_length_per_sample == expected


@pytest.mark.parametrize("eval_batch_sizes", [None, (16, 4)])
@pytest.mark.parametrize("schedule", [None, "0:8 32:16"])
@pytest.mark.parametrize("rl", [False, True])
def test_native_batch_defaults_preserve_explicit_eval_sizes(
    monkeypatch, run_config, eval_batch_sizes, schedule, rl
):
    run_config.train.micro_batch_size = 2
    run_config.train.step_batch_size_schedule = schedule
    run_config.rl.perform_rl_step = rl
    if eval_batch_sizes is not None:
        (
            run_config.validation.eval_global_batch_size,
            run_config.validation.eval_micro_batch_size,
        ) = eval_batch_sizes
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    before = deepcopy(run_config.to_dict())
    run_config.validate()
    run_config.validate()
    assert run_config.to_dict() == before
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    run_config.finalize()
    # Runtime re-entry must not apply derivations a second time.
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    run_config.finalize()
    assert run_config.train.global_batch_size == 4
    assert (
        run_config.validation.eval_global_batch_size,
        run_config.validation.eval_micro_batch_size,
    ) == (eval_batch_sizes or (4, 2))


@pytest.mark.parametrize("mode", ["constant", "decrease", "schedule"])
def test_training_batch_divisibility_preserves_calculator_modes(monkeypatch, run_config, mode):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    run_config.train.micro_batch_size = 2
    run_config.train.global_batch_size = 10
    run_config.train.decrease_batch_size_if_needed = mode == "decrease"
    run_config.train.step_batch_size_schedule = "0:10 32:16" if mode == "schedule" else None
    run_config.validation.eval_global_batch_size = 8
    before = deepcopy(run_config.to_dict())
    if mode == "constant":
        with pytest.raises(AssertionError, match="Training global batch size must be divisible"):
            run_config.finalize()
        assert not run_config._finalized
        assert run_config.to_dict() == before
    else:
        run_config.finalize()
        assert run_config.train.global_batch_size == 10
        assert run_config.validation.eval_micro_batch_size == 2


@pytest.mark.parametrize("invalid_policy", ["eval", "rl"])
def test_derived_batch_validation_precedes_config_mutation(monkeypatch, run_config, invalid_policy):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    run_config.train.micro_batch_size = 3
    if invalid_policy == "eval":
        run_config.validation.eval_micro_batch_size = 4
        error, message = AssertionError, "Evaluation global batch size must be divisible"
    else:
        run_config.rl.perform_rl_step = True
        error, message = ValueError, "divisible by global_batch_size"
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    before = deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before
    with pytest.raises(error, match=message):
        run_config.finalize()
    assert run_config.to_dict() == before
    assert not run_config._finalized


@pytest.mark.parametrize("world_size, mimo_llm_world_size", [(0, None), (-1, None), (4, 8), (4, 0)])
def test_training_topology_rejects_invalid_rank_counts(
    monkeypatch, run_config, world_size, mimo_llm_world_size
):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size", lambda: world_size
    )
    run_config.model = MimoBuildConfig(
        transformer=run_config.model.transformer,
        seq_length=run_config.model.seq_length,
        mimo_llm_world_size=mimo_llm_world_size,
    )
    run_config.train.micro_batch_size = 1
    before = deepcopy(run_config.to_dict())
    message = (
        "MIMO language-model world size must be positive"
        if mimo_llm_world_size == 0
        else "Training model world size must fit"
    )
    with pytest.raises(ValueError, match=message):
        run_config.finalize()
    assert run_config.to_dict() == before
    assert not run_config._finalized


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"tensor_model_parallel_size": 0}, "Parallel sizes must be positive"),
        ({"pipeline_model_parallel_size": 0}, "Parallel sizes must be positive"),
        ({"context_parallel_size": 0}, "Parallel sizes must be positive"),
        ({"gtp_weight_remat_size": 0}, "Parallel sizes must be positive"),
        ({"tensor_parallel_num_sequence_shards": 0}, "must be positive"),
        (
            {"tensor_parallel_num_sequence_shards": 2, "gtp_weight_remat_size": 2},
            "Runtime context-parallel size",
        ),
        (
            {
                "context_parallel_size": 2,
                "gtp_weight_remat_size": 3,
                "tensor_parallel_num_sequence_shards": 2,
            },
            "must divide",
        ),
        ({"tensor_model_parallel_size": 3}, "world_size .* must be divisible"),
    ],
)
def test_parallel_size_helpers_reject_invalid_topology(monkeypatch, run_config, overrides, error):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 8)
    for name, value in overrides.items():
        monkeypatch.setattr(run_config.model.transformer, name, value)
    before = deepcopy(run_config.to_dict())
    for helper in (
        run_config.get_data_parallel_size,
        run_config.get_batch_parallel_size,
        lambda: run_config.get_parallel_layout(8),
    ):
        with pytest.raises(ValueError, match=error):
            helper()
    assert run_config.to_dict() == before


@pytest.mark.parametrize("model_world_size", [0, -1])
def test_parallel_layout_rejects_nonpositive_world_size(run_config, model_world_size):
    with pytest.raises(ValueError, match="Parallel sizes must be positive"):
        run_config.get_parallel_layout(model_world_size)


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize("pad_vocab,checkpoint_vocab", [(True, None), (True, 512), (False, None)])
def test_config_first_matches_legacy_tokenizer_and_model_inputs(
    monkeypatch, isolated_globals, adapter, pad_vocab, checkpoint_vocab
):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 133
    args.pad_vocab_size = pad_vocab
    args.padded_vocab_size = checkpoint_vocab
    args.tensor_model_parallel_size = 2
    transformer = TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4)

    legacy_args = deepcopy(args)
    legacy_tokenizer = build_tokenizer(legacy_args)
    # Reproduce the legacy tokenizer-first padding update on args.
    if legacy_args.pad_vocab_size and legacy_args.padded_vocab_size is None:
        legacy_args.padded_vocab_size = calculate_padded_vocab_size(
            legacy_tokenizer.vocab_size,
            legacy_args.make_vocab_size_divisible_by,
            legacy_args.tensor_model_parallel_size,
            logging_enabled=False,
        )
    legacy_model = adapter(legacy_args, config=deepcopy(transformer))

    model = adapter(args, config=deepcopy(transformer), vocab_size_from_tokenizer=True)
    cfg = SimpleNamespace(model=model, tokenizer=_default_config_from_args(TokenizerConfig, args))
    global_vars.set_args(args)
    global_vars._build_tokenizer(cfg, args)
    resolve_tokenizer_vocab_size(cfg)
    assert model.as_dict() == legacy_model.as_dict()
    assert cfg.tokenizer.padded_vocab_size == legacy_args.padded_vocab_size
    assert global_vars.get_tokenizer().vocab_size == legacy_tokenizer.vocab_size


@pytest.mark.parametrize(
    "adapter", [gpt_config_from_args, hybrid_config_from_args, BertModelConfig, LLaVAModelConfig]
)
@pytest.mark.parametrize("pad_vocab", [False, True])
@pytest.mark.parametrize("padded_vocab", [None, 768])
def test_training_tokenizer_padding_uses_model_inputs(
    monkeypatch, isolated_globals, adapter, pad_vocab, padded_vocab
):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank, args.world_size = 0, 2
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 129
    args.pad_vocab_size = pad_vocab
    args.padded_vocab_size = padded_vocab
    args.max_position_embeddings = 64
    args.tensor_model_parallel_size = 1
    args.make_vocab_size_divisible_by = 128
    transformer = TransformerConfig(
        num_layers=2, hidden_size=128, num_attention_heads=4, tensor_model_parallel_size=2
    )
    if adapter in (BertModelConfig, LLaVAModelConfig):
        model = adapter(
            transformer=transformer,
            seq_length=64,
            vocab_size=padded_vocab if padded_vocab is not None or pad_vocab else args.vocab_size,
        )
    else:
        model = adapter(args, config=transformer)
    model.make_vocab_size_divisible_by = 256
    cfg = SimpleNamespace(
        model=model,
        tokenizer=_default_config_from_args(TokenizerConfig, args),
        dist=DistributedInitConfig(),
    )
    global_vars.set_args(args)
    global_vars.set_run_config(cfg)
    for service in ("_set_wandb_writer", "_set_telemetry", "initialize_training_runtime_services"):
        monkeypatch.setattr(global_vars, service, Mock())

    global_vars.initialize_runtime_services(args, training=True)
    resolve_tokenizer_vocab_size(cfg)

    expected = padded_vocab if padded_vocab is not None else (512 if pad_vocab else None)
    assert cfg.tokenizer.padded_vocab_size == expected
    assert args.padded_vocab_size == padded_vocab
    assert cfg.model.vocab_size == (129 if expected is None else expected)
    assert global_vars.get_tokenizer().vocab_size == 129
    assert args.tensor_model_parallel_size == 1
    assert args.make_vocab_size_divisible_by == 128


@pytest.mark.parametrize("share_embeddings", [False, True])
def test_gpt_embedding_groups_use_registered_model(monkeypatch, isolated_globals, share_embeddings):
    import pretrain_gpt

    cfg = SimpleNamespace(
        model=GPTModelConfig(
            transformer=TransformerConfig(
                num_layers=3,
                hidden_size=128,
                num_attention_heads=4,
                pipeline_model_parallel_size=3,
                pipeline_dtype=torch.float32,
                pipeline_model_parallel_layout="Et*3|m|L",
                mtp_num_layers=1,
            ),
            seq_length=64,
            share_embeddings_and_output_weights=share_embeddings,
        )
    )
    global_vars.set_run_config(cfg)
    global_vars.set_args(Namespace(untie_embeddings_and_output_weights=share_embeddings))

    assert pretrain_gpt.get_embedding_ranks([0, 2, 4]) == (
        [0, 2, 4] if share_embeddings else [0, 2]
    )
    assert pretrain_gpt.get_embedding_ranks([7]) == [7]


@pytest.mark.parametrize("module_name", ["pretrain_gpt", "pretrain_hybrid"])
@pytest.mark.parametrize("sequence_packing_scheduler", [None, "dp_balanced", "default_dynamic_cp"])
def test_dataset_helpers_use_registered_model(
    monkeypatch, isolated_globals, run_config, module_name, sequence_packing_scheduler
):
    import importlib

    from megatron.training.argument_utils import gpt_data_config_from_args
    from megatron.training.datasets import providers

    entrypoint = importlib.import_module(module_name)
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.seq_length = 32
    args.sft = True
    args.data_parallel_size = 999
    args.sequence_packing_scheduler = None if sequence_packing_scheduler else "dp_balanced"
    transformer = TransformerConfig(
        num_layers=3,
        hidden_size=128,
        num_attention_heads=4,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        context_parallel_size=2,
        dynamic_context_parallel=sequence_packing_scheduler == "default_dynamic_cp",
        sequence_packing_scheduler=sequence_packing_scheduler,
        max_seqlen_per_dp_cp_rank=32,
        calculate_per_token_loss=True,
        pipeline_model_parallel_size=3,
        pipeline_dtype=torch.float32,
        pipeline_model_parallel_layout="Et*3|m|L",
        mtp_num_layers=1,
    )
    cfg = run_config
    cfg.model = GPTModelConfig(transformer=transformer, seq_length=64)
    cfg.train.micro_batch_size = 1
    cfg.data = gpt_data_config_from_args(args)
    # TP=2, PP=3, CP=2 gives DP=2 independently of the stale CLI topology.
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 24)
    global_vars.set_args(args)
    cfg.finalize()
    dataset = cfg.data.dataset
    assert dataset.context_parallel_size == 2
    assert dataset.sequence_parallel_size == 2
    assert dataset.dynamic_context_parallel is (sequence_packing_scheduler == "default_dynamic_cp")
    assert dataset.data_parallel_size == 2
    assert dataset.sequence_length == 32  # Actual data length, not position capacity.

    monkeypatch.setattr(entrypoint.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(entrypoint.mpu, "get_pipeline_model_parallel_rank", lambda: 1)
    # The dataset predicate places MTP by the global pipeline group, not by the rank accessor.
    monkeypatch.setattr(
        entrypoint.mpu,
        "get_pipeline_model_parallel_group",
        lambda: SimpleNamespace(rank=lambda: 1, size=lambda: 3),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        entrypoint.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None
    )
    monkeypatch.setattr(
        "megatron.training.utils.is_first_or_last_pipeline_stage", lambda stage: False
    )
    # MTP requires data here; packing also requires data on every pipeline stage.
    assert entrypoint.is_dataset_built_on_rank()
    assert entrypoint.is_dataset_built_on_rank(is_packed_sequence=True)
    monkeypatch.setattr(providers, "mtp_on_this_rank", lambda **kwargs: False)
    assert entrypoint.is_dataset_built_on_rank() is (sequence_packing_scheduler is not None)
    assert entrypoint.is_dataset_built_on_rank(is_packed_sequence=True)
    monkeypatch.setattr(entrypoint.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    assert not entrypoint.is_dataset_built_on_rank()
    assert not entrypoint.is_dataset_built_on_rank(is_packed_sequence=True)
    assert args.data_parallel_size == 999
    assert args.context_parallel_size == args.tensor_model_parallel_size == 1
    assert args.mtp_num_layers is None


def test_explicit_model_vocabulary_is_not_overwritten(monkeypatch, isolated_globals):
    from megatron.training.models import GPTModelConfig

    args = _runtime_args()
    global_vars.set_args(args)
    monkeypatch.setattr(global_vars, "initialize_runtime_services", Mock())
    model = GPTModelConfig(
        transformer=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4),
        vocab_size=512,
        should_pad_vocab=False,
    )
    resolve_tokenizer_vocab_size(
        SimpleNamespace(model=model, tokenizer=TokenizerConfig(padded_vocab_size=128))
    )
    assert model.vocab_size == 512
    assert model.should_pad_vocab is False


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
def test_missing_tokenizer_vocabulary_fails_before_model_construction(adapter):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    model = adapter(
        args,
        config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4),
        vocab_size_from_tokenizer=True,
    )
    cfg = SimpleNamespace(model=model, tokenizer=TokenizerConfig())
    with pytest.raises(ValueError, match="vocabulary must be resolved"):
        resolve_tokenizer_vocab_size(cfg)


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize("raw_vocab", [None, 133])
@pytest.mark.parametrize("padded_vocab_present", [False, True])
@pytest.mark.parametrize("vocab_kwargs", [{}, {"vocab_size_from_tokenizer": True}])
def test_tokenizer_vocabulary_is_authoritative_when_padding(
    monkeypatch, isolated_globals, adapter, raw_vocab, padded_vocab_present, vocab_kwargs
):
    """Tokenizer metadata/special tokens may differ from an optional CLI size."""
    from megatron.core.tokenizers import MegatronTokenizer

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    args.tokenizer_type = "HuggingFaceTokenizer"
    args.vocab_size = raw_vocab
    args.tensor_model_parallel_size = 2
    args.make_vocab_size_divisible_by = 128
    if not padded_vocab_present:
        # YAML namespaces do not inherit argparse's None default for this field.
        del args.padded_vocab_size
    tokenizer = SimpleNamespace(vocab_size=261)
    factory = Mock(return_value=tokenizer)
    monkeypatch.setattr(MegatronTokenizer, "from_pretrained", factory)
    model = adapter(
        args,
        config=TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            tensor_model_parallel_size=args.tensor_model_parallel_size,
        ),
        **vocab_kwargs,
    )
    assert model.vocab_size is None
    factory.assert_not_called()
    cfg = SimpleNamespace(model=model, tokenizer=_default_config_from_args(TokenizerConfig, args))
    global_vars.set_args(args)

    global_vars._build_tokenizer(cfg, args)
    resolve_tokenizer_vocab_size(cfg)
    assert model.vocab_size == cfg.tokenizer.padded_vocab_size == 512
    assert model.should_pad_vocab is False
    assert global_vars.get_tokenizer() is tokenizer
    factory.assert_called_once()


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize("cli_vocab,expected", [(None, 512), (768, 768)])
def test_checkpoint_vocabulary_precedence_survives_runtime_setup(
    monkeypatch, isolated_globals, adapter, cli_vocab, expected
):
    """Exercise real checkpoint-argument restoration, not a prefilled namespace."""
    from megatron.training import checkpointing

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    args.load = "checkpoint"
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 133
    args.padded_vocab_size = cli_vocab
    args.tensor_model_parallel_size = 2
    checkpoint_args = Namespace(padded_vocab_size=512)
    state = {"args": checkpoint_args, "checkpoint_version": 3.0}
    monkeypatch.setattr(
        checkpointing,
        "_load_base_checkpoint",
        Mock(return_value=(state, "checkpoint", False, None)),
    )

    checkpointing.load_args_from_checkpoint(args)
    model = adapter(
        args, config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4)
    )
    assert model.vocab_size == expected
    cfg = SimpleNamespace(model=model, tokenizer=_default_config_from_args(TokenizerConfig, args))
    global_vars.set_args(args)
    global_vars._build_tokenizer(cfg, args)
    resolve_tokenizer_vocab_size(cfg)

    assert model.vocab_size == cfg.tokenizer.padded_vocab_size == expected
    assert model.should_pad_vocab is False
    assert global_vars.get_tokenizer().vocab_size == 133


@pytest.mark.parametrize("adapter", [gpt_config_from_args, hybrid_config_from_args])
@pytest.mark.parametrize("padded_vocab_present", [False, True])
@pytest.mark.parametrize(
    "pad_vocab,vocab_kwargs", [(False, {}), (True, {"vocab_size_from_tokenizer": False})]
)
def test_known_unpadded_vocabulary_needs_no_tokenizer_for_config(
    adapter, padded_vocab_present, pad_vocab, vocab_kwargs
):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.vocab_size = 133
    args.pad_vocab_size = pad_vocab
    if not padded_vocab_present:
        del args.padded_vocab_size
    model = adapter(
        args,
        config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4),
        **vocab_kwargs,
    )
    assert model.vocab_size == 133
    # Preserve the existing model-builder padding policy for raw vocabulary.
    assert model.should_pad_vocab is True


def test_vocabulary_resolution_neither_reads_globals_nor_initializes_services(monkeypatch):
    monkeypatch.setattr(
        global_vars, "get_args", Mock(side_effect=AssertionError("global args read"))
    )
    initialize = Mock(side_effect=AssertionError("runtime initialization"))
    monkeypatch.setattr(global_vars, "initialize_runtime_services", initialize)
    cfg = SimpleNamespace(model=None, tokenizer=TokenizerConfig())
    resolve_tokenizer_vocab_size(cfg)
    initialize.assert_not_called()


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("vocabulary", ["tokenizer", "checkpoint", "explicit", "custom"])
def test_initialize_megatron_finalizes_before_services_and_resolves_vocabulary(
    monkeypatch, isolated_globals, training, vocabulary
):
    """The shared startup owns validation, tokenization, and runtime derivation."""
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.rank = 0
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 133
    args.padded_vocab_size = 512 if vocabulary == "checkpoint" else None
    args.batch_parallel_size = 2
    args.world_size = 2
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 128, 4
    args.params_dtype = torch.float32
    args.micro_batch_size = 2
    args.main_grads_dtype = torch.float32
    args.main_params_dtype = torch.float32
    args.exp_avg_dtype = torch.float32
    args.exp_avg_sq_dtype = torch.float32
    model = gpt_config_from_args(
        args, config=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4)
    )
    if vocabulary == "explicit":
        model.vocab_size = 768
    elif vocabulary == "custom":
        model = None
        args.pad_vocab_size = False
    cfg = (
        pretrain_cfg_container_from_args(args, model)
        if training
        else inference_cfg_container_from_args(args, build_model_config=False)
    )
    if model is not None or not training:
        cfg.model = model
    if training:
        # Native recipe edits must win over stale or absent legacy CLI settings.
        cfg.rerun_state_machine.rerun_mode = "report_determinism_stats"
        cfg.rerun_state_machine.error_injection_rate = 17
        cfg.rerun_state_machine.error_injection_type = "correct_result"
        for name in (
            "rerun_mode",
            "error_injection_rate",
            "error_injection_type",
            "result_rejected_tracker_filename",
        ):
            delattr(args, name)
    global_vars.set_args(args)
    global_vars.set_run_config(cfg)
    events = []
    finalize = cfg.finalize

    def finalize_inputs():
        finalize()
        # Stand in for a centralized derivation: services must see its result.
        cfg.logger.log_interval = 17
        events.append("finalize")

    monkeypatch.setattr(cfg, "finalize", finalize_inputs)
    build = global_vars._build_tokenizer

    def tokenize(received_cfg, received_args):
        assert events == ["finalize"]
        assert cfg.logger.log_interval == 17
        events.append("tokenizer")
        return build(received_cfg, received_args)

    monkeypatch.setattr(global_vars, "_build_tokenizer", tokenize)
    expected_vocab = {"tokenizer": 256, "checkpoint": 512, "explicit": 768}
    expected_tokenizer_vocab = {
        "tokenizer": 256,
        "checkpoint": 512,
        "explicit": 256,
        "custom": None,
    }

    def writer(received_args):
        assert received_args is args
        assert cfg.logger.log_interval == 17
        if training:
            assert cfg.train.global_batch_size == cfg.validation.eval_global_batch_size == 4
            assert cfg.validation.eval_micro_batch_size == 2
        if model is not None:
            assert model.vocab_size == expected_vocab[vocabulary]
        assert cfg.tokenizer.padded_vocab_size == expected_tokenizer_vocab[vocabulary]
        events.append("writer")

    monkeypatch.setattr(global_vars, "_set_wandb_writer", writer)
    monkeypatch.setattr(global_vars, "_set_telemetry", Mock())
    training_services = Mock(side_effect=lambda args: events.append("training"))
    monkeypatch.setattr(global_vars, "initialize_training_runtime_services", training_services)
    monkeypatch.setattr(initialize, "setup_logging", Mock())
    initialize_rerun = Mock()
    monkeypatch.setattr(initialize, "initialize_rerun_state_machine", initialize_rerun)
    monkeypatch.setattr(initialize.tuning, "install", Mock())

    initialize.initialize_megatron(
        allow_no_cuda=True,
        skip_mpu_initialization=True,
        training=training,
        build_tokenizer=vocabulary != "custom",
    )

    assert events == (
        ["finalize"]
        + (["tokenizer"] if vocabulary != "custom" else [])
        + ["writer"]
        + (["training"] if training else [])
    )
    assert training_services.call_count == int(training)
    assert initialize_rerun.call_count == int(training)
    if training:
        settings = initialize_rerun.call_args.kwargs
        assert settings["mode"].value == "report_determinism_stats"
        assert settings["error_injector"].error_injection_rate == 17
        assert settings["error_injector"].error_injection_type.value == "correct_result"
        assert settings["result_rejected_tracker_filename"] is None
    assert (global_vars._GLOBAL_TOKENIZER is None) == (vocabulary == "custom")


@pytest.mark.parametrize("bootstrap", [False, True])
def test_invalid_config_stops_before_runtime_services(monkeypatch, isolated_globals, bootstrap):
    args = _runtime_args()
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    cfg.profiling.use_nsys_profiler = True
    cfg.profiling.use_pytorch_profiler = True
    services = Mock(side_effect=AssertionError("runtime services must not start"))
    monkeypatch.setattr(global_vars, "initialize_runtime_services", services)
    monkeypatch.setattr(initialize, "initialize_runtime_services", services)
    with pytest.raises(ValueError, match="mutually exclusive"):
        if bootstrap:
            global_vars.set_global_variables(args, cfg)
        else:
            global_vars.set_args(args)
            global_vars.set_run_config(cfg)
            initialize.initialize_megatron(allow_no_cuda=True)
    services.assert_not_called()


@pytest.mark.parametrize("rollout_only", [False, True])
def test_rl_entrypoint_leaves_runtime_setup_to_pretrain(
    monkeypatch, isolated_globals, run_config, rollout_only
):
    import megatron.training as training_package
    from megatron.rl import rl_utils
    from megatron.rl.callbacks import RLCheckpointCallback, RLLoggingCallback
    from megatron.rl.training_setup import RLSetupCallback
    from megatron.training import argument_utils, utils

    args = Namespace(
        reset_attention_mask=False,
        batch_invariant_mode=False,
        perform_rl_step=True,
        no_load_optim=False,
        # A YAML run: the entrypoint leaves the transformer config to gpt_config_from_args.
        yaml_cfg="rl.yaml",
    )
    model = Mock()
    # The real RL callback derives its rollout interval from these batch values.
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 8
    # The entrypoint branches on the container; the namespace carries the matching attrs
    # anyway so the test stays green under a raw-args read as well.
    cfg.rl.perform_rl_step = True
    cfg.rl.rl_rollout_only = rollout_only
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    monkeypatch.setattr(logging, "basicConfig", Mock())
    monkeypatch.setattr(arguments, "parse_and_validate_args", Mock(return_value=args))
    monkeypatch.setattr(utils, "is_hybrid_model", lambda args: False)
    monkeypatch.setattr(argument_utils, "gpt_config_from_args", Mock(return_value=model))
    monkeypatch.setattr(argument_utils, "pretrain_cfg_container_from_args", Mock(return_value=cfg))
    services = Mock(side_effect=AssertionError("entrypoint initialized services before pretrain"))
    monkeypatch.setattr(global_vars, "initialize_runtime_services", services)
    pretrain = Mock()
    monkeypatch.setattr(training_package, "pretrain", pretrain)
    # The entrypoint's finally owns the shutdown; the real one would os._exit the test process.
    shutdown = Mock()
    monkeypatch.setattr(rl_utils, "rl_inference_interface_shutdown", shutdown)

    runpy.run_path(str(Path(__file__).resolve().parents[3] / "train_rl.py"), run_name="__main__")

    pretrain.assert_called_once()
    assert pretrain.call_args.args[0] is cfg
    assert pretrain.call_args.args[1] is None  # RL builds no datasets
    assert pretrain.call_args.args[4] is None  # Training uses the native model config builder.
    kwargs = pretrain.call_args.kwargs
    assert [type(callback) for callback in kwargs["callbacks"]] == [
        RLSetupCallback,
        RLLoggingCallback,
        RLCheckpointCallback,
    ]
    assert kwargs["run_train_loop_without_updates"] is rollout_only
    assert kwargs["suppress_microbatch_rampup_handling"] is True
    assert callable(kwargs["next_train_iterator"]) and callable(kwargs["run_eval"])
    assert global_vars.get_run_config() is cfg
    assert global_vars._GLOBAL_TOKENIZER is None
    services.assert_not_called()
