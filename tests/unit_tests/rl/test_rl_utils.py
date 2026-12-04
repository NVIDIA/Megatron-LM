# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import io
import itertools
import math
import tempfile
import traceback
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core import parallel_state, process_groups_config
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.inference.inference_request import FinishedRequestRecord
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    get_num_microbatches,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from megatron.core.tensor_parallel.random import (
    initialize_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    create_cudagraphs,
    delete_cuda_graphs,
)
from megatron.core.transformer.enums import CudaGraphModule, InferenceCudaGraphScope
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.utils import get_pg_size
from megatron.rl import rl_utils, training_setup
from megatron.rl.agent.api import Rollout, RolloutGroup, TokenRollout
from megatron.rl.inference import ReturnsRaw
from megatron.rl.sequence_packing_utils import get_default_packed_seq_params
from megatron.training.argument_utils import (
    _default_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_args, validate_args
from megatron.training.callbacks import CallbackContext
from megatron.training.config import RLConfig
from megatron.training.config.training_config import TokenizerConfig
from megatron.training.global_vars import destroy_global_vars, set_global_variables
from megatron.training.state import TrainState
from megatron.training.training import _pop_samples_seen
from tests.unit_tests.test_utilities import Utils

BATCH = 2
SEQ = 4
VOCAB = 768


def test_disagg_refit_reads_migrated_rl_config(monkeypatch):
    """Refit uses RLConfig while shard layout remains a launch argument."""
    rl_config = RLConfig(refit_method="nccl", refit_execution_batch_bytes=4096)
    monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=rl_config))
    args = SimpleNamespace(inference_shards="tp=1,role=prefill+tp=1,role=decode", world_size=2)
    model, inference_model = object(), object()
    with (
        patch.object(rl_utils, "disagg_refit_pools", return_value=(2, 1)) as pools,
        patch.object(rl_utils, "prepare_swap_model_weights") as prepare,
        patch.object(rl_utils, "swap_model_weights") as swap,
    ):
        assert rl_utils.refit_inference_model(model, inference_model, args) == 2
    pools.assert_called_once_with(args.inference_shards, args.world_size)
    prepare.assert_called_once_with(
        src_model=model,
        target_model=inference_model,
        num_dst_pools=2,
        dst_pool_index=1,
        execution_batch_bytes=4096,
    )
    swap.assert_called_once_with(
        model,
        inference_model,
        "nccl",
        num_dst_pools=2,
        dst_pool_index=1,
        execution_batch_bytes=4096,
    )
    with rl_utils.inference_model_alloc_context():
        pass


def test_setup_callback_rejects_dp_alone_with_a_gtp_weight_remat_axis(monkeypatch):
    """dp does not hold the ranks of a GTP weight-remat axis. on_data_init_start rejects such a
    collection as prepare_data_for_update() does, instead of sizing the calculator with dp."""
    run_config = SimpleNamespace(validation=SimpleNamespace(skip_train=False))
    pg_collection = ProcessGroupCollection(
        dp=SimpleNamespace(size=lambda: 2), gtp_remat=SimpleNamespace(size=lambda: 2)
    )
    reinitialize = MagicMock()
    # The stand-in groups have a size only for an initialized torch.distributed.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(training_setup, "get_args", SimpleNamespace)
    monkeypatch.setattr(training_setup, "get_run_config", lambda: run_config)
    monkeypatch.setattr(training_setup, "get_model_config", lambda chunk: None)
    monkeypatch.setattr(training_setup, "get_attr_wrapped_model", lambda chunk, name: pg_collection)
    monkeypatch.setattr(training_setup, "build_rl_inference_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(training_setup, "load_reference_state_dict", lambda *args, **kwargs: {})
    monkeypatch.setattr(training_setup, "reinitialize_grpo_microbatch_calculator", reinitialize)
    callback = training_setup.RLSetupCallback(RLConfig(), model_provider=None, model_type=None)

    with pytest.raises(ValueError, match="pg_collection to set dp_gtp_remat"):
        callback.on_data_init_start(
            CallbackContext(model=["chunk"], optimizer=None, checkpointing_context=None)
        )

    reinitialize.assert_not_called()


@pytest.mark.parametrize("separate", [False, True])
def test_colocated_inference_finishes_param_gathers_before_the_offload(monkeypatch, separate):
    """An overlapped chunk holds the previous step in other ranks' shards until its gather. The
    gathers finish while the optimizer state and the gradient buffers are on the device, once:
    the inference mode is given no optimizer to synchronize again."""
    events = []

    class Entered(Exception):
        pass

    def inference_mode(inference_model, optimizer, *args, **kwargs):
        events.append(("inference", optimizer))
        raise Entered

    def training_chunk(overlap):
        chunk = MagicMock(spec=DistributedDataParallel)
        chunk.ddp_config = SimpleNamespace(overlap_param_gather=overlap)
        chunk.start_param_sync.side_effect = lambda force_sync: events.append(
            ("gather", force_sync)
        )
        return chunk

    model, optimizer = [training_chunk(True), training_chunk(False)], MagicMock()
    optimizer.prepare_model_params_for_param_sync.side_effect = lambda: events.append("stage")
    model[0].offload_grad_buffers.side_effect = lambda: events.append("offload gradients")
    optimizer.offload_to_cpu.side_effect = lambda: events.append("offload optimizer")
    rl_config = RLConfig(rl_offload_optimizer_during_inference=True)
    monkeypatch.setattr(rl_utils, "get_args", lambda: SimpleNamespace(cuda_graph_impl="none"))
    monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=rl_config))
    monkeypatch.setattr(rl_utils, "get_train_state", MagicMock())
    monkeypatch.setattr(rl_utils, "get_nvtx_range", lambda: lambda *a, **k: nullcontext())
    monkeypatch.setattr(rl_utils, "get_asyncio_loop", MagicMock())
    monkeypatch.setattr(rl_utils, "unwrap_model", MagicMock())
    monkeypatch.setattr(rl_utils, "_maybe_prefetch_separate_inference_model_weights", MagicMock())
    monkeypatch.setattr(rl_utils, "refit_inference_model", lambda *a: events.append("refit") or 1)
    monkeypatch.setattr(rl_utils, "megatron_rl_inference_mode", inference_mode)

    with pytest.raises(Entered):
        rl_utils.colocated_inference(
            model, ["inference"] if separate else None, optimizer, n_prompts=2, samples_per_group=1
        )
    assert events == [
        "stage",
        ("gather", True),  # the overlapped chunk alone
        "offload gradients",
        "offload optimizer",
        *(["refit"] if separate else []),
        ("inference", None),
    ]


@pytest.mark.parametrize("data_parallel_fields", [("dp_gtp_remat", "dp"), ("dp",)])
@pytest.mark.parametrize(
    "skip_train, rollout_only, optimizer, skip_logprobs, mode",
    [
        (False, False, "optimizer", False, ("train", "built", "run")),
        (False, True, "optimizer", False, ("rollout-only", "built", "run")),
        # --rl-skip-optimizer still builds the GRPO state.
        (False, True, None, False, ("rollout-only", "not built", "run")),
        # --rl-skip-trainer-logprobs keeps no reference weights.
        (False, True, "optimizer", True, ("rollout-only", "built", "not run")),
        (True, False, None, False, ("eval-only (--skip-train)", "not built", "not run")),
    ],
)
def test_setup_callback(
    monkeypatch,
    caplog,
    skip_train,
    rollout_only,
    optimizer,
    skip_logprobs,
    mode,
    data_parallel_fields,
):
    """on_data_init_start keeps the loop's model and optimizer, builds the inference model, logs
    the run mode, and loads the reference weights and reinitializes the GRPO calculator unless
    --skip-train makes the run eval-only. The calculator gets the size of the model's dp_gtp_remat
    group, or of dp for a collection that predates that field and has no GTP weight-remat axis."""
    calls = []
    args = SimpleNamespace()
    run_config = SimpleNamespace(validation=SimpleNamespace(skip_train=skip_train))
    monkeypatch.setattr(training_setup, "get_args", lambda: args)
    monkeypatch.setattr(training_setup, "get_run_config", lambda: run_config)
    monkeypatch.setattr(training_setup, "get_model_config", lambda chunk: f"config({chunk})")
    # The inference model's default sizes and the calculator come from the model's groups. The
    # group that sizes the calculator has 4 ranks; dp has 2 when dp_gtp_remat is set as well.
    sized_by, *others = data_parallel_fields
    pg_collection = ProcessGroupCollection(
        **{sized_by: SimpleNamespace(size=lambda: 4)},
        **{field: SimpleNamespace(size=lambda: 2) for field in others},
        gtp_remat=None,
    )
    monkeypatch.setattr(
        training_setup,
        "get_attr_wrapped_model",
        lambda chunk, name: pg_collection if name == "pg_collection" else None,
    )
    monkeypatch.setattr(
        training_setup,
        "build_rl_inference_model",
        lambda *a, **k: calls.append(("inference", a, k)) or "inference_model",
    )
    monkeypatch.setattr(
        training_setup,
        "load_reference_state_dict",
        lambda *a, **k: calls.append(("ref", a, k)) or {"w": 1},
    )
    monkeypatch.setattr(
        training_setup,
        "reinitialize_grpo_microbatch_calculator",
        lambda *a: calls.append(("mb", a)),
    )
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    caplog.set_level("INFO", logger=training_setup.__name__)
    cfg = RLConfig(rl_rollout_only=rollout_only, rl_skip_trainer_logprobs=skip_logprobs)
    callback = training_setup.RLSetupCallback(cfg, model_provider="provider", model_type="type")

    callback.on_data_init_start(
        CallbackContext(model=["chunk"], optimizer=optimizer, checkpointing_context={"ckpt": 1})
    )

    loop_runs = not skip_train
    loads_reference = loop_runs and not skip_logprobs
    expected = [
        (
            "inference",
            (cfg, args, "config(chunk)", "provider", "type"),
            {"training_pg_collection": pg_collection},
        )
    ]
    if loads_reference:
        expected.append(("ref", (["chunk"], {"ckpt": 1}, args), {"rollout_only": rollout_only}))
    if loop_runs:
        expected.append(("mb", (args, 4)))
    assert calls == expected
    assert (callback.model, callback.optimizer) == (["chunk"], optimizer)
    assert callback.inference_model == "inference_model"
    assert callback.ref_state_dict == ({"w": 1} if loads_reference else None)
    line = "RL run mode: {}; optimizer: {}; trainer log-prob passes: {}.".format(*mode)
    assert [r.getMessage() for r in caplog.records if r.name == training_setup.__name__] == [line]


def test_build_rl_inference_model_forwards_the_training_collection(monkeypatch):
    """The inference grid takes the sizes that the RL config leaves unset from the trained
    model's collection, and the inference model is built on the collection of that grid."""
    seen = {}
    run_config = SimpleNamespace(
        model=SimpleNamespace(transformer=SimpleNamespace(context_parallel_size=1)),
        dist=SimpleNamespace(use_tp_pp_dp_mapping=False),
    )
    inference_model = [MagicMock()]

    def build_grid(world_size, **kwargs):
        seen["grid"] = (world_size, kwargs)
        return "inference_pg_collection"

    def get_model(model_provider, model_type, **kwargs):
        seen["model"] = (model_provider, model_type, kwargs)
        return inference_model

    monkeypatch.setattr(training_setup, "get_run_config", lambda: run_config)
    monkeypatch.setattr(training_setup, "safe_get_world_size", lambda: 8)
    monkeypatch.setattr(training_setup, "build_inference_pg_collection", build_grid)
    monkeypatch.setattr(training_setup, "inference_model_alloc_context", nullcontext)
    monkeypatch.setattr(training_setup, "get_model", get_model)
    training_pg_collection = object()

    built = training_setup.build_rl_inference_model(
        RLConfig(rl_inference_tensor_model_parallel_size=2),
        SimpleNamespace(inference_shards=None),
        SimpleNamespace(tensor_model_parallel_size=1),
        "provider",
        "type",
        training_pg_collection=training_pg_collection,
    )

    assert built is inference_model
    world_size, grid_kwargs = seen["grid"]
    assert world_size == 8
    assert grid_kwargs["training_pg_collection"] is training_pg_collection
    # Only the TP size is set; the grid takes the others from the training collection.
    assert grid_kwargs["tp_size"] == 2
    assert [grid_kwargs[name] for name in ("pp_size", "cp_size", "ep_size", "expt_tp_size")] == [
        None
    ] * 4
    model_provider, model_type, model_kwargs = seen["model"]
    assert (model_provider, model_type) == ("provider", "type")
    assert model_kwargs["pg_collection"] == "inference_pg_collection"
    assert model_kwargs["config"].tensor_model_parallel_size == 2


@pytest.mark.parametrize(
    "optimizer, packing, correction, offload",
    [(None, True, False, True), ("optimizer", False, True, False)],
)
def test_next_rollout_iterator_forwards_the_grpo_schedule(
    monkeypatch, optimizer, packing, correction, offload
):
    """The data hook rebuilds rollouts through get_grpo_data_iterator with the section's knobs,
    the current iterator as the buffer and grad disabled; the CUDA cache is released only when
    the run has no optimizer (--rl-rollout-only --rl-skip-optimizer)."""
    seen = {}

    def grpo_iterator(model, inference_model, opt, iteration, ref, **kwargs):
        seen.update(kwargs, head=(model, inference_model, opt, iteration, ref))
        seen["grad_enabled"] = torch.is_grad_enabled()
        return "iterator"

    empty_cache = MagicMock()
    monkeypatch.setattr(rl_utils, "get_grpo_data_iterator", grpo_iterator)
    monkeypatch.setattr(rl_utils.torch.cuda, "empty_cache", empty_cache)
    rl_config = RLConfig(
        grpo_iterations=1,
        grpo_prompts_per_step=4,
        grpo_group_size=3,
        rl_use_sequence_packing=packing,
        rl_inference_logprobs_is_correction=correction,
        rl_offload_optimizer_during_inference=offload,
    )

    result = rl_utils.next_rollout_iterator(
        7,
        "buffer",
        model=["model"],
        inference_model=None,
        optimizer=optimizer,
        ref_state_dict={"ref": 1},
        rl_config=rl_config,
        train_config=SimpleNamespace(global_batch_size=12),
    )

    assert result == "iterator"
    assert seen == dict(
        head=(["model"], None, optimizer, 7, {"ref": 1}),
        grad_enabled=False,
        grpo_iterations=1,
        grpo_prompts_per_step=4,
        grpo_group_size=3,
        global_batch_size=12,
        sequence_packing=packing,
        buffered_rollouts="buffer",
        is_correction=correction,
        optimizer_is_on_cpu=offload,
    )
    assert empty_cache.called is (optimizer is None)


@pytest.mark.parametrize("separate", [False, True])
def test_evaluate_rollouts_refits_before_scoring(monkeypatch, separate):
    """With a separate inference model the eval hook prefetches its weights and refits them from
    the training model before scoring, then scores the inference model with the training model
    attached; without one it scores the training model as-is."""
    calls = []
    inf_core = object()
    optimizer = MagicMock()
    optimizer.prepare_model_params_for_param_sync.side_effect = lambda: calls.append("stage")
    monkeypatch.setattr(rl_utils, "get_args", lambda: "args")
    monkeypatch.setattr(
        rl_utils, "unwrap_model", lambda chunk: calls.append(("unwrap", chunk)) or inf_core
    )
    monkeypatch.setattr(
        rl_utils,
        "_maybe_prefetch_separate_inference_model_weights",
        lambda core, *, to_cpu: calls.append(("prefetch", core, to_cpu)),
    )
    monkeypatch.setattr(
        rl_utils, "refit_inference_model", lambda m, im, a: calls.append(("refit", m, im, a))
    )

    def evaluate(*args, **kwargs):
        # The positional tail is (model, optimizer, iteration); anything before it is not contract.
        calls.append(("eval", args[-3:], kwargs))

    monkeypatch.setattr(rl_utils, "evaluate_and_print_results_rl", evaluate)

    rl_utils.evaluate_rollouts(
        model=["train"],
        inference_model=["inf"] if separate else None,
        optimizer=optimizer,
        prefix="iteration 3 on validation set",
        iteration=3,
        verbose=True,
        write_to_tensorboard=False,
    )

    eval_kwargs = {"write_to_tensorboard": False, "training_model": ["train"] if separate else None}
    if separate:
        assert calls == [
            ("unwrap", "inf"),
            ("prefetch", inf_core, False),
            "stage",  # the training weights' gathers finish before the refit reads them
            ("refit", ["train"], ["inf"], "args"),
            ("eval", (["inf"], optimizer, 3), eval_kwargs),
        ]
    else:
        assert calls == [("eval", (["train"], optimizer, 3), eval_kwargs)]


def test_rl_inference_interface_shutdown_returns_and_clears_resources(monkeypatch):
    """Teardown returns (no hard exit), closes rollouts before killing the interface, clears
    the globals, and is a no-op when called again."""
    events = []

    async def close_rollouts():
        events.append("close")

    async def kill_interface():
        events.append("kill")

    loop = asyncio.new_event_loop()
    monkeypatch.setattr(rl_utils, "get_asyncio_loop", lambda: loop)
    monkeypatch.setattr(rl_utils, "_ROLLOUT_GENERATOR", SimpleNamespace(aclose=close_rollouts))
    monkeypatch.setattr(rl_utils, "_ROLLOUT_PIPELINE", object())
    monkeypatch.setattr(rl_utils, "_INFERENCE_INTERFACE", SimpleNamespace(kill=kill_interface))
    monkeypatch.setattr(rl_utils.os, "_exit", lambda code: pytest.fail("shutdown must return"))
    try:
        assert rl_utils.rl_inference_interface_shutdown() is None
        assert rl_utils._ROLLOUT_GENERATOR is None
        assert rl_utils._ROLLOUT_PIPELINE is None
        assert rl_utils._INFERENCE_INTERFACE is None
        assert rl_utils.rl_inference_interface_shutdown() is None
        assert events == ["close", "kill"]
    finally:
        loop.close()


class MockModel(LanguageModule):
    def __init__(self, batch=BATCH, seq=SEQ, vocab=VOCAB, dtype=torch.float32):
        self.batch = batch
        self.seq = seq
        self.vocab = vocab
        self.dtype = dtype
        self.pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.config = TransformerConfig(
            num_attention_heads=8, num_layers=8, pipeline_dtype=torch.bfloat16
        )
        self.model_type = ModelType.encoder_or_decoder

    def __call__(self, x, position_ids, attention_mask, runtime_gather_output=True, **kwargs):
        del position_ids
        del attention_mask
        batch, seq = x.shape
        tp_size = get_pg_size(self.pg_collection.tp)
        width = self.vocab if runtime_gather_output else self.vocab // tp_size
        mock_model_outputs = torch.ones((batch, seq, width), device=x.device, dtype=self.dtype)
        return mock_model_outputs

    def load_state_dict(self, params):
        del params

    def train(self, mode=True):
        del mode

    def state_dict(self):
        return {}

    def set_input_tensor(self, input_tensor):
        pass


class StatefulMockModel(MockModel):
    state_dict = torch.nn.Module.state_dict
    load_state_dict = torch.nn.Module.load_state_dict

    def __init__(self, weight, offset):
        torch.nn.Module.__init__(self)  # MockModel skips it; parameters and buffers need it.
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(weight))
        self.register_buffer("offset", torch.tensor(offset))

    def __call__(self, *args, **kwargs):
        logits = super().__call__(*args, **kwargs)
        logits[..., 0] += self.weight + self.offset
        return logits


class MockTokenizer:
    def __init__(self):
        self.pad = 42
        self.eod = 43
        self.vocab_size = VOCAB
        self.bos = None
        self.library = None

    def detokenize(self, tokens):
        return [str(tok) for tok in tokens]


_NEXT_CID = itertools.count()


def _mint_cids(num_turns):
    return [f"cid-{next(_NEXT_CID)}" for _ in range(num_turns)]


def make_token_rollout(
    trajectory, logprobs, generation_mask=None, reward=1.0, problem_id="p", completion_ids=None
):
    return TokenRollout(
        trajectory=trajectory,
        reward=reward,
        generation_mask=generation_mask,
        logprobs=logprobs,
        env_id='MEGAENV',
        problem_id=problem_id,
        completion_ids=_mint_cids(len(trajectory)) if completion_ids is None else completion_ids,
    )


def _ledger_for(*rollouts, epoch=0):
    """A uniform-epoch finished-request record per turn, keyed by completion id."""
    return {cid: _ledger_record(epoch) for r in rollouts for cid in r.completion_ids}


class DummyConfigModule(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config


class DummyLogprobsModel(torch.nn.Module):
    def __init__(self, config, layer_config):
        super().__init__()
        self.config = config
        self.layer = DummyConfigModule(layer_config)
        self.pg_collection = SimpleNamespace(pp=object(), cp=None)
        self.config_values_during_forward = None

    def forward(self, tokens, position_ids, attention_mask, **kwargs):
        del position_ids, attention_mask, kwargs
        self.config_values_during_forward = (
            self.config.flash_decode,
            self.layer.config.flash_decode,
        )
        return torch.ones((tokens.shape[0], tokens.shape[1], VOCAB))


class DummyLangModule(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rotary_pos_emb = None
        self.eval = MagicMock()
        self.train = MagicMock()


class DummyMoELayer:
    def __init__(self, use_partial_cudagraphs):
        self.use_partial_cudagraphs = use_partial_cudagraphs
        self.transition_calls = []

    def transition_cudagraph_scope(self, mode):
        self.transition_calls.append(mode)
        self.use_partial_cudagraphs = mode == "partial"


# parallel_state accessors that are not reads of the global grid.
_NOT_GLOBAL_GRID_READS = {
    "get_nccl_options",
    "get_all_ranks",
    "get_global_memory_buffer",
    "get_virtual_pipeline_model_parallel_rank",
    "get_virtual_pipeline_model_parallel_world_size",
}


@contextmanager
def forbid_global_grid():
    """Make every parallel_state accessor of the global grid raise inside the block.

    Covers the group, rank and size accessors and the pipeline-stage predicates, so the
    ProcessGroupCollection.use_mpu_process_groups() shim raises too.
    """

    def forbidden(name):
        def read_global_grid(*args, **kwargs):
            raise AssertionError(f"parallel_state.{name}() reads the global parallel grid")

        return read_global_grid

    suffixes = ("_group", "_groups", "_gloo", "_rank", "_ranks", "_world_size", "_src_rank")
    names = [
        name
        for name, value in vars(parallel_state).items()
        if callable(value)
        and (
            (name.startswith("get_") and name.endswith(suffixes))
            or name in ("is_pipeline_first_stage", "is_pipeline_last_stage")
        )
        and name not in _NOT_GLOBAL_GRID_READS
    ]
    with pytest.MonkeyPatch.context() as patcher:
        for name in names:
            patcher.setattr(parallel_state, name, forbidden(name))
        yield


@pytest.fixture
def initialize_model_parallel(request, monkeypatch):
    """Fixture to initialize and destroy model parallel.

    Parameters are passed via request.param as a tuple: (tp, pp) or (tp, pp, cp)
    Skips if world_size < tp * pp * cp.
    """
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("LOG_TO_WANDB", "false")

    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)

    tp, pp = request.param[:2]
    cp = request.param[2] if len(request.param) > 2 else 1
    world_size = Utils.world_size
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp, context_parallel_size=cp
    )
    model_parallel_cuda_manual_seed(123)
    dp = world_size // (tp * pp * cp)
    yield world_size, dp, tp, pp
    Utils.destroy_model_parallel()
    destroy_global_vars()
    destroy_num_microbatches_calculator()


@pytest.fixture
def own_process_groups():
    """A list for the process groups a test creates itself; they are destroyed after the test.

    Request it after initialize_model_parallel, so that these groups go before the grid's.
    """
    groups = []
    yield groups
    # Every rank finishes its collectives before any communicator goes away.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dist.barrier()
    for group in groups:
        dist.destroy_process_group(group)


@pytest.fixture(autouse=True)
def cleanup_global_state():
    """Ensure global state is correctly cleaned up after every test."""
    yield
    destroy_global_vars()
    destroy_num_microbatches_calculator()


# (dtype, chunk_tokens, sliced, batch_invariant) cases shared by the in-process and spawned-TP2
# parity runs.
_VP_CASES = [
    (dtype, chunk_tokens, sliced, batch_invariant)
    for dtype in (torch.float32, torch.bfloat16)
    for chunk_tokens in (None, 3)
    for sliced in (False, True)
    for batch_invariant in (False, True)
]


def _vp_inputs(dtype, sliced, out_dtype):
    """Deterministic parity inputs; the spawned TP2 workers rebuild the identical tensors."""
    torch.manual_seed(0)
    batch, seq, vocab = 2, 17, 64
    logits = torch.randn(batch, seq, vocab, dtype=dtype)
    tokens = torch.randint(0, vocab, (batch, seq))
    grad_out = torch.randn(batch, seq - 1 if sliced else seq, dtype=out_dtype)
    return logits, tokens, grad_out


def _vp_view(logits, tokens, sliced):
    """The call-site shape get_logprobs uses: logits[:, :-1, :] against the shifted tokens."""
    return (logits[:, :-1, :], tokens[:, 1:]) if sliced else (logits, tokens)


def _vp_tp2_worker(rank, world_size, store_path, result_queue):
    """One rank of a gloo TP group: forward logprobs and local-shard grads for every case."""
    try:
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
        tp_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        results = {}
        for dtype, chunk_tokens, sliced, batch_invariant in _VP_CASES:
            out_dtype = torch.float32 if batch_invariant else dtype
            logits, tokens, grad_out = _vp_inputs(dtype, sliced, out_dtype)
            partition = logits.size(-1) // world_size
            shard = slice(rank * partition, (rank + 1) * partition)
            local = logits[..., shard].clone().requires_grad_(True)
            with patch.object(
                rl_utils, "is_batch_invariant_mode_enabled", return_value=batch_invariant
            ):
                got = rl_utils.vocab_parallel_selective_log_softmax(
                    *_vp_view(local, tokens, sliced), tp_group=tp_group, chunk_tokens=chunk_tokens
                )
                with torch.no_grad():  # the first sequence alone, for the batch-invariance check
                    prefix = rl_utils.vocab_parallel_selective_log_softmax(
                        *_vp_view(local[:1], tokens[:1], sliced),
                        tp_group=tp_group,
                        chunk_tokens=chunk_tokens,
                    )
            got.backward(grad_out)
            results[(dtype, chunk_tokens, sliced, batch_invariant)] = (
                got.detach(),
                local.grad,
                prefix,
            )
        # Ship plain bytes: shared-memory tensor handles would dangle once this process exits.
        buffer = io.BytesIO()
        torch.save(results, buffer)
        result_queue.put(("ok", rank, buffer.getvalue()))
    except Exception:  # pragma: no cover
        result_queue.put(("err", rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def vp_tp2_results():
    """{rank: {case: (logprobs, shard_grad)}} from a single 2-process gloo run over _VP_CASES."""
    world_size = 2
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.NamedTemporaryFile(delete=True) as f:
        store_path = f.name + ".store"
    procs = [
        ctx.Process(target=_vp_tp2_worker, args=(rank, world_size, store_path, queue))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    by_rank = {}
    for _ in procs:
        status, rank, payload = queue.get(timeout=300)
        assert status == "ok", f"rank {rank} failed:\n{payload}"
        by_rank[rank] = torch.load(io.BytesIO(payload))
    for p in procs:
        p.join(timeout=120)
    return by_rank


class TestRLUtils:
    """Test class for RL utilities."""

    def teardown_method(self, method):
        # Runs even when a test fails: leaked capture state otherwise wedges the
        # session-end distributed barrier into the 60-minute job timeout.
        delete_cuda_graphs()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        CudaGraphManager.global_mempool = None
        CudaGraphManager.fwd_mempools = None
        CudaGraphManager.bwd_mempools = None

    def create_test_args(self, **kwargs):
        destroy_global_vars()
        destroy_num_microbatches_calculator()

        args = parse_args(ignore_unknown_args=True)
        args.num_layers = 8
        args.num_attention_heads = 8
        args.hidden_size = 128
        args.max_position_embeddings = 256
        args.seq_length = 256
        args.wandb_project = None

        args.micro_batch_size = 1
        args.eval_micro_batch_size = 1

        for key, value in kwargs.items():
            setattr(args, key, value)

        args = validate_args(args)
        cfg = pretrain_cfg_container_from_args(args)
        cfg.tokenizer = TokenizerConfig(vocab_size=VOCAB)
        set_global_variables(args, cfg, build_tokenizer=False)
        return args

    @pytest.mark.parametrize(
        "traj_len, last_token, cap, generated, ok",
        [
            pytest.param(8, 99, None, 8, True, id="ends_in_eod"),
            pytest.param(16, 7, None, 8, True, id="truncated_at_seq_len"),
            pytest.param(8, 7, 5, 5, True, id="stopped_exactly_at_cap"),
            pytest.param(8, 7, 5, 4, False, id="under_cap_is_corruption"),
            pytest.param(8, 7, None, 8, False, id="uncapped_stays_strict"),
            pytest.param(0, None, 5, 0, False, id="empty_turn_rejected"),
        ],
    )
    def test_single_turn_termination_ok(self, traj_len, last_token, cap, generated, ok):
        """The eod tripwire admits exactly-at-cap stops (verified from the
        generation mask, not a label) and stays strict everywhere else — the
        2026-07-30 workplace_assistant rollout (prompt + exactly
        max_output_tokens_per_step generated, no eod) is the admit case."""
        eod, seq_len = 99, 16
        traj = [1] * (traj_len - 1) + [last_token] if traj_len else []
        mask = [False] * (traj_len - generated) + [True] * generated
        rollout = TokenRollout(
            trajectory=[traj],
            generation_mask=[mask],
            reward=0.0,
            env_id="cap-test",
            generation_cap=cap,
        )
        assert rl_utils.single_turn_termination_ok(rollout, traj, seq_len, eod) is ok

    def test_single_turn_termination_without_generation_cap(self):
        """Production rollouts that do not stamp a cap retain strict EOD validation."""
        rollout = TokenRollout(
            trajectory=[[1, 2, 3]],
            generation_mask=[[False, True, True]],
            reward=0.0,
            env_id="uncapped-test",
        )

        assert rollout.generation_cap is None
        assert not rl_utils.single_turn_termination_ok(
            rollout, rollout.trajectory[-1], seq_len=16, eod=99
        )

    @pytest.mark.parametrize("last_token, ok", [(2, True), (7, False)])
    def test_compute_group_stats_single_turn_end_tokens(self, last_token, ok):
        """A single-turn rollout may end in any end token the model declares, and in no other."""
        tokenizer = MockTokenizer()
        tokenizer.eod, tokenizer.generation_config = 11, {"eos_token_id": [2, 11]}
        rollout = make_token_rollout([[1, 5, last_token]], [[0.1, 0.2]], [[False, True, True]])
        with nullcontext() if ok else pytest.raises(AssertionError, match="must end in eod"):
            rl_utils.compute_group_stats([[rollout]], tokenizer, 8, _ledger_for(rollout))

    def test_rl_granularity_defaults(self):
        args = self.create_test_args(perform_rl_step=True, grpo_prompts_per_step=8)
        cfg = _default_config_from_args(RLConfig, args)

        assert cfg.rl_submission_granularity == "B"
        assert cfg.rl_consumption_granularity == "B"
        assert cfg.rl_generation_lag == 0
        # The derived lag lives on the section; validate_args leaves the parsed flag untouched.
        assert args.rl_generation_lag is None
        assert not hasattr(args, "grpo_samples_per_iteration")
        assert not hasattr(args, "rl_parallel_generation_tasks")

    @pytest.mark.parametrize(
        "submission_granularity",
        [
            pytest.param("B", id="batch"),
            pytest.param("G", id="group"),
            pytest.param("R", id="rollout"),
        ],
    )
    def test_get_rollout_generator_keeps_num_groups_at_trainer_batch_size(
        self, monkeypatch, submission_granularity
    ):
        """Regression for the removed ``num_groups=1`` streaming override.

        Previously ``get_rollout_generator`` forced ``num_groups`` to 1 whenever it
        streamed with a non-batch submission granularity, collapsing the per-env
        group layout so some environments received zero groups. ``num_groups``
        must stay at the trainer batch size (``n_prompts``) regardless of
        submission granularity.
        """
        n_prompts = 8
        captured = {}
        rollout_generator = object()
        agent = MagicMock()

        class FakePipeline:
            def __init__(
                self, agent, request, parallel_generation_tasks, bank=None, initial_batch_id=0
            ):
                captured["agent"] = agent
                captured["request"] = request
                captured["parallel_generation_tasks"] = parallel_generation_tasks
                self.gate = SimpleNamespace(capacity=parallel_generation_tasks)
                captured["bank"] = bank
                captured["initial_batch_id"] = initial_batch_id

            def run(self):
                return rollout_generator

        monkeypatch.setattr(rl_utils, "_ROLLOUT_GENERATOR", None)
        monkeypatch.setattr(rl_utils, "_ROLLOUT_PIPELINE", None)
        monkeypatch.setattr(rl_utils, "_ROLLOUT_AGENT", None)
        monkeypatch.setattr(rl_utils, "_ROLLOUT_BANK", None)
        monkeypatch.setattr(rl_utils, "get_agent", lambda _env_config_path: agent)
        monkeypatch.setattr(rl_utils, "RolloutPipeline", FakePipeline)

        generation_lag = 0
        result = rl_utils.get_rollout_generator(
            ReturnsRaw(),
            n_prompts,
            4,
            generation_args={'temperature': 1.0, 'max_tokens': 128, 'top_p': 1.0, 'top_k': 0},
            filter_groups_with_same_reward=False,
            submission_granularity=submission_granularity,
            consumption_granularity="B",
            generation_lag=generation_lag,
            env_config_path="unused.yaml",
            current_iteration=17,
        )

        assert result is rollout_generator
        assert captured["agent"] is agent
        assert captured["request"].num_groups == n_prompts
        # The gate depth handed to the pipeline is lag + 1 trainer batches,
        # independent of submission granularity.
        assert captured["parallel_generation_tasks"] == generation_lag + 1
        assert captured["request"].submission_granularity == submission_granularity
        assert captured["initial_batch_id"] == 17

    @pytest.mark.parametrize(
        "ready_batches, expected_skip",
        [
            pytest.param(1, True, id="banked_batch_skips"),
            pytest.param(0, False, id="empty_bank_runs_inference"),
            pytest.param(None, False, id="no_pipeline_runs_inference"),
        ],
    )
    def test_can_skip_inference_routes_rollout_collection(
        self, monkeypatch, ready_batches, expected_skip
    ):
        """can_skip_inference cold-reads the pipeline bank; a skip routes
        get_environment_rollouts to consume banked groups without inference."""
        n_prompts = 4
        fake_groups = [[f"group_{i}"] for i in range(n_prompts)]
        train_state = TrainState(iteration=1)
        loop = asyncio.new_event_loop()

        async def gen():
            for group in fake_groups:
                yield group

        rollout_generator = gen()
        colocated = MagicMock(return_value=(list(fake_groups), {}))
        pipeline = (
            None if ready_batches is None else SimpleNamespace(settle=lambda loop: ready_batches)
        )
        monkeypatch.setattr(rl_utils, "_ROLLOUT_PIPELINE", pipeline)
        monkeypatch.setattr(rl_utils, "colocated_inference", colocated)
        monkeypatch.setattr(rl_utils, "_ROLLOUT_GENERATOR", rollout_generator)
        monkeypatch.setattr(rl_utils, "get_asyncio_loop", lambda: loop)
        monkeypatch.setattr(rl_utils, "get_args", lambda: SimpleNamespace())
        monkeypatch.setattr(rl_utils, "get_train_state", lambda: train_state)
        monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=RLConfig()))
        monkeypatch.setattr(
            rl_utils, "get_nvtx_range", lambda: lambda *args, **kwargs: nullcontext()
        )
        monkeypatch.setattr(rl_utils, "lang_rl_log_dir", None)
        try:
            with (
                patch("torch.distributed.get_rank", return_value=0),
                patch("torch.distributed.broadcast_object_list"),
                patch("torch.are_deterministic_algorithms_enabled", return_value=False),
            ):
                skip = rl_utils.can_skip_inference()
                assert skip == expected_skip
                rollouts, fresh_ledger = rl_utils.get_environment_rollouts(
                    [MagicMock()],
                    inference_model=None,
                    optimizer=MagicMock(),
                    n_prompts=n_prompts,
                    samples_per_group=1,
                    run_inference=not skip,
                )
            assert rollouts == fake_groups
            assert fresh_ledger == {}
            assert colocated.called != expected_skip
        finally:
            loop.run_until_complete(rollout_generator.aclose())
            loop.close()

    @pytest.mark.parametrize(
        "overrides, match",
        [
            pytest.param(
                {"rl_generation_lag": 1},
                "--rl-generation-lag requires --rl-partial-rollouts",
                id="lag_requires_partial_rollouts",
            ),
            pytest.param({"rl_generation_lag": -2}, "must be >= -1", id="lag_below_minimum"),
            pytest.param(
                {
                    "rl_generation_lag": 1,
                    "rl_max_inflight_requests": 64,
                    "rl_partial_rollouts": True,
                },
                "mutually exclusive",
                id="lag_and_max_inflight_exclusive",
            ),
            pytest.param(
                {"rl_max_inflight_requests": 128},
                "requires --rl-partial-rollouts",
                id="max_inflight_above_batch_requires_partial_rollouts",
            ),
            pytest.param(
                {"rl_max_inflight_requests": 0, "rl_partial_rollouts": True},
                "must be >= 1",
                id="max_inflight_below_minimum",
            ),
            pytest.param(
                {"rl_submission_granularity": "R"},
                "--rl-submission-granularity R requires --rl-partial-rollouts",
                id="rollout_submission_requires_partial_rollouts",
            ),
            pytest.param(
                {"rl_submission_granularity": "G", "rl_consumption_granularity": "G"},
                "--rl-submission-granularity G requires --rl-partial-rollouts",
                id="group_submission_requires_partial_rollouts",
            ),
            pytest.param(
                {"rl_consumption_granularity": "R"},
                "--rl-consumption-granularity R is not currently supported",
                id="rollout_consumption_unsupported",
            ),
        ],
    )
    def test_rl_granularity_validation_rejects_unsupported_modes(self, overrides, match):
        with pytest.raises(AssertionError, match=match):
            self.create_test_args(perform_rl_step=True, **overrides)

    def test_rl_optimizer_offload_configures_grad_buffer_layout(self):
        args = self.create_test_args(
            perform_rl_step=True,
            nccl_ub=True,
            rl_offload_optimizer_during_inference=True,
            rl_training_cuda_graphs=False,
        )
        cfg = pretrain_cfg_container_from_args(args)
        assert not cfg.ddp.grad_buffer_offload
        cfg.rl.rl_offload_optimizer_during_inference = False
        cfg.validate()
        assert not cfg.ddp.grad_buffer_offload
        cfg.rl.rl_offload_optimizer_during_inference = True
        cfg.validate()
        assert not cfg.ddp.grad_buffer_offload
        cfg.finalize()
        assert cfg.ddp.grad_buffer_offload

    def test_rl_optimizer_offload_rejects_mxfp8_grad_buffer_aliasing(self):
        # The MXFP8 parameter all-gather stages parameters in the gradient buffer, which the
        # optimizer offload releases; validate_args derives the flag, so setup already rejects it.
        with pytest.raises(ValueError, match="parameters share the gradient-buffer storage"):
            self.create_test_args(
                perform_rl_step=True,
                rl_offload_optimizer_during_inference=True,
                rl_training_cuda_graphs=False,
                fp8_param_gather=True,
                use_distributed_optimizer=True,
                fp8="hybrid",
                fp8_recipe="mxfp8",
            )

    @pytest.mark.parametrize(
        "flag", ["--rl-submission-granularity", "--rl-consumption-granularity"]
    )
    def test_rl_granularity_choices_reject_unknown_value(self, monkeypatch, flag):
        monkeypatch.setattr("sys.argv", ["test", flag, "X"])
        with pytest.raises(SystemExit):
            parse_args(ignore_unknown_args=False)

    def _patch_rl_inference_mode_deps(self, monkeypatch, args, rl_config, *, iteration=0):
        interface = MagicMock()
        interface.resume.return_value = object()
        interface.suspend.return_value = object()
        loop = SimpleNamespace(run_until_complete=MagicMock())
        train_state = TrainState(iteration=iteration)

        monkeypatch.setattr(rl_utils, "get_args", lambda: args)
        monkeypatch.setattr(rl_utils, "get_train_state", lambda: train_state)
        monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=rl_config))
        monkeypatch.setattr(rl_utils, "get_asyncio_loop", lambda: loop)
        monkeypatch.setattr(
            rl_utils, "get_nvtx_range", lambda: (lambda *args, **kwargs: nullcontext())
        )
        # Records the models the interface is requested for.
        interface.get_interface = MagicMock(return_value=interface)
        monkeypatch.setattr(rl_utils, "get_inference_interface", interface.get_interface)
        monkeypatch.setattr(
            rl_utils,
            "unwrap_model",
            lambda model: model.module if hasattr(model, "module") else model,
        )
        monkeypatch.setattr(
            rl_utils, "_maybe_prefetch_separate_inference_model_weights", MagicMock()
        )
        monkeypatch.setattr(rl_utils, "set_decode_expert_padding", MagicMock())
        monkeypatch.setattr(rl_utils.dist, "get_rank", lambda: 0)
        cached = []

        def allocate(*_args, **_kwargs):
            if cached:
                raise MemoryError(f"training cache is still reserved: {cached}")

        monkeypatch.setattr(rl_utils.torch.cuda, "empty_cache", cached.clear)
        return interface, SimpleNamespace(cached=cached, allocate=allocate)

    def _make_toggle_cuda_graphs_mock(self):
        def _toggle(lang_module, set_to):
            assert set_to in {"none", "local"}, f"Invalid CUDA graph implementation: {set_to}"
            lang_module.config.cuda_graph_impl = set_to

        return MagicMock(side_effect=_toggle)

    @pytest.mark.parametrize(
        "share_config",
        [pytest.param(True, id="shared-config"), pytest.param(False, id="distinct-config")],
    )
    @pytest.mark.parametrize("num_experts", [None, 8], ids=["dense", "moe"])
    @pytest.mark.parametrize("has_optimizer", [False, True], ids=["no-optimizer", "optimizer"])
    @pytest.mark.parametrize("separate_training_model", [False, True])
    @pytest.mark.parametrize("initialize_model_parallel", [(1, 1)], indirect=True)
    def test_megatron_rl_inference_mode_restores_training_cuda_graph_state(
        self,
        monkeypatch,
        initialize_model_parallel,
        share_config,
        num_experts,
        has_optimizer,
        separate_training_model,
    ):
        config = SimpleNamespace(
            cuda_graph_impl="none",
            cuda_graph_modules=[CudaGraphModule.attn],
            inference_cuda_graph_scope=InferenceCudaGraphScope.none,
        )
        layer_config = (
            config
            if share_config
            else SimpleNamespace(
                cuda_graph_impl="none",
                cuda_graph_modules=[CudaGraphModule.attn],
                inference_cuda_graph_scope=InferenceCudaGraphScope.none,
            )
        )
        lang_module = DummyLangModule(layer_config)
        lang_module.rotary_pos_emb = RotaryEmbedding(32, 1.0)
        model = [SimpleNamespace(config=config, module=lang_module)]
        training_lang_module = lang_module
        training_model = None
        if separate_training_model:
            training_lang_module = DummyLangModule(config)
            training_lang_module.rotary_pos_emb = YarnRotaryEmbedding(32, 1.0)
            training_model = [SimpleNamespace(module=training_lang_module)]

        def cached_embedding_refs():
            refs = []
            for module in (lang_module, training_lang_module):
                embedding = module.rotary_pos_emb(16)
                refs.append(
                    weakref.ref(embedding[0] if isinstance(embedding, tuple) else embedding)
                )
            return refs

        args = SimpleNamespace(
            num_experts=num_experts,
            cuda_graph_impl="local",
            cuda_graph_modules=[CudaGraphModule.attn],
            inference_cuda_graph_scope=InferenceCudaGraphScope.block,
        )
        interface, _ = self._patch_rl_inference_mode_deps(
            monkeypatch, args, RLConfig(rl_training_cuda_graphs=False), iteration=11
        )
        loop = rl_utils.get_asyncio_loop()
        toggle_cuda_graphs = self._make_toggle_cuda_graphs_mock()
        monkeypatch.setattr(rl_utils, "toggle_cuda_graphs", toggle_cuda_graphs)

        # --rl-rollout-only --rl-skip-optimizer runs the loop with no optimizer: no param sync.
        optimizer = MagicMock() if has_optimizer else None
        training_refs = cached_embedding_refs()
        with rl_utils.megatron_rl_inference_mode(
            model, optimizer, "local", False, training_model=training_model
        ) as result:
            assert result is interface
            assert all(ref() is None for ref in training_refs)
            generation_refs = cached_embedding_refs()
            for current_config in (config, layer_config):
                assert current_config.cuda_graph_impl == "local"
                assert current_config.cuda_graph_modules == []
                assert current_config.inference_cuda_graph_scope == InferenceCudaGraphScope.block

        assert all(ref() is None for ref in generation_refs)
        assert toggle_cuda_graphs.call_args_list == [
            call(lang_module, "local"),
            call(lang_module, "none"),
        ]
        # The interface serves the inference model; its warmup gets the model being trained.
        interface.get_interface.assert_called_once_with(
            args, loop, model, training_model if separate_training_model else model
        )
        interface.set_generation_epoch.assert_called_once_with(11)
        expected_modules = (
            [
                CudaGraphModule.mamba,
                CudaGraphModule.attn,
                CudaGraphModule.moe_router,
                CudaGraphModule.moe_preprocess,
            ]
            if num_experts is not None
            else [CudaGraphModule.attn]
        )
        for current_config in (config, layer_config):
            assert current_config.cuda_graph_impl == "local"
            assert current_config.cuda_graph_modules == expected_modules
            assert current_config.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        lang_module.eval.assert_called_once()
        training_lang_module.train.assert_called_once()
        if separate_training_model:
            lang_module.train.assert_not_called()
        if has_optimizer and not separate_training_model:
            optimizer.prepare_model_params_for_param_sync.assert_called_once_with()
        elif has_optimizer:
            optimizer.prepare_model_params_for_param_sync.assert_not_called()

    def test_megatron_rl_inference_mode_releases_training_cache(self, monkeypatch):
        """Optimizer and gradient-buffer offload leave their bytes in the training cache, which is
        released before the engine's resume allocates."""
        args = SimpleNamespace(
            num_experts=None,
            cuda_graph_impl="none",
            cuda_graph_modules=[],
            inference_cuda_graph_scope=InferenceCudaGraphScope.none,
        )
        interface, allocator = self._patch_rl_inference_mode_deps(
            monkeypatch, args, RLConfig(rl_training_cuda_graphs=False)
        )
        interface.resume.side_effect = allocator.allocate
        config = SimpleNamespace()
        model = [MagicMock(config=config, module=DummyLangModule(config))]
        model[0].offload_grad_buffers.side_effect = lambda: allocator.cached.append("gradients")
        optimizer = MagicMock()
        optimizer.offload_to_cpu.side_effect = lambda: allocator.cached.append("optimizer")

        with rl_utils.megatron_rl_inference_mode(model, optimizer, "none", True):
            interface.resume.assert_called_once_with()
        assert model[0].offload_grad_buffers.called and optimizer.offload_to_cpu.called

    @pytest.mark.parametrize(
        "offload, uvm_level, paused, to_cpu, calls, released",
        [
            pytest.param(True, 0, True, False, ["resume"], True, id="saver-resume"),
            pytest.param(True, 1, False, False, ["advise", "prefetch"], True, id="uvm-prefetch"),
            pytest.param(False, 0, True, False, [], False, id="offload-disabled"),
            pytest.param(True, 0, False, True, ["pause"], False, id="cpu-offload"),
            pytest.param(True, 0, False, False, [], False, id="saver-already-active"),
        ],
    )
    def test_prefetch_inference_model_weights_releases_training_cache(
        self, monkeypatch, offload, uvm_level, paused, to_cpu, calls, released
    ):
        """Bringing offloaded inference-model weights back to the device allocates, so the training
        cache is released first; every other path leaves the cache alone."""
        prefetch_weights = rl_utils._maybe_prefetch_separate_inference_model_weights  # mocked below
        rl_config = RLConfig(
            rl_offload_inference_model_weights=offload,
            rl_inference_model_unified_memory_level=uvm_level,
        )
        _, allocator = self._patch_rl_inference_mode_deps(monkeypatch, None, rl_config)
        driver = MagicMock()
        driver.resume.side_effect = allocator.allocate
        driver.prefetch.side_effect = lambda *args, **kwargs: allocator.allocate() or 0
        monkeypatch.setattr(rl_utils, "HAVE_TORCH_MEMORY_SAVER", True)
        monkeypatch.setattr(rl_utils, "torch_memory_saver", driver, raising=False)
        monkeypatch.setattr(rl_utils, "_INFERENCE_MODEL_IS_PAUSED", paused)
        monkeypatch.setattr(rl_utils, "device_memory_summary", lambda: "")
        monkeypatch.setattr(
            rl_utils, "advise_managed_module_parameters_preferred_location", driver.advise
        )
        monkeypatch.setattr(rl_utils, "prefetch_managed_module_parameters", driver.prefetch)
        monkeypatch.setattr(rl_utils.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(rl_utils.torch.cuda, "synchronize", lambda: None)
        allocator.cached.append("training")

        prefetch_weights(object(), to_cpu=to_cpu)

        assert [name for name, _, _ in driver.mock_calls] == calls
        assert bool(allocator.cached) is not released

    @pytest.mark.parametrize("do_train", [True, False], ids=["training", "eval_only"])
    def test_evaluate_and_print_results_rl_wandb_step_handling(self, monkeypatch, do_train):
        """Only eval-only runs (--skip-train never enters the loop, so do_train=False) take the
        decoupled eval_only/* wandb path; training and --rl-rollout-only runs log against the
        global step (see PR #6043)."""
        args = SimpleNamespace(world_size=1, cuda_graph_impl="none", seq_length=SEQ)
        train_state = TrainState(do_train=do_train)
        rl_config = RLConfig(
            rl_prompts_per_eval=1,
            rl_default_temperature=1.0,
            rl_default_top_p=1.0,
            rl_default_top_k=0,
        )
        response = SimpleNamespace(env_id="env", metrics=lambda: {"reward": [1.0, 0.5]}, results=[])
        agent = SimpleNamespace(run_evaluation=lambda request: [response])
        wandb_writer = MagicMock()

        monkeypatch.setattr(rl_utils, "get_args", lambda: args)
        monkeypatch.setattr(rl_utils, "get_train_state", lambda: train_state)
        monkeypatch.setattr(
            rl_utils,
            "get_run_config",
            lambda: SimpleNamespace(
                rl=rl_config,
                model=SimpleNamespace(transformer=SimpleNamespace(max_seq_length_per_sample=SEQ)),
            ),
        )
        monkeypatch.setattr(
            rl_utils, "megatron_rl_inference_mode", lambda *_a, **_k: nullcontext(MagicMock())
        )
        monkeypatch.setattr(
            rl_utils, "get_nvtx_range", lambda: (lambda *args, **kwargs: nullcontext())
        )
        monkeypatch.setattr(rl_utils, "get_agent", lambda *_args: agent)
        monkeypatch.setattr(
            rl_utils, "get_asyncio_loop", lambda: SimpleNamespace(run_until_complete=lambda r: r)
        )
        monkeypatch.setattr(
            rl_utils, "EvaluationRequest", lambda **kwargs: SimpleNamespace(**kwargs)
        )
        monkeypatch.setattr(rl_utils, "get_wandb_writer", lambda: wandb_writer)
        monkeypatch.setattr(rl_utils, "lang_rl_log_dir", None)
        monkeypatch.setattr(rl_utils.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(
            rl_utils.dist, "gather_object", lambda obj, lst, dst=0: lst.__setitem__(0, obj)
        )

        rl_utils.evaluate_and_print_results_rl(
            model=[MagicMock()], optimizer=MagicMock(), iteration=7, write_to_tensorboard=False
        )

        if do_train:
            wandb_writer.log.assert_called_once_with({"env_eval_mean_reward": 0.75}, step=7)
            wandb_writer.define_metric.assert_not_called()
        else:
            wandb_writer.define_metric.assert_called_once_with(
                "eval_only/*", step_metric="eval_checkpoint_iter"
            )
            wandb_writer.log.assert_called_once_with(
                {"eval_checkpoint_iter": 7, "eval_only/env_eval_mean_reward": 0.75}
            )

    @pytest.mark.parametrize("template_dtype", [torch.float32, torch.bfloat16])
    def test_align_unpacked_inference_logprobs_rides_in_float32(self, template_dtype):
        """Under bf16 training old_logprobs arrives bf16 while wire inference
        logprobs are float32; the alignment must not silently downcast them
        into the template's dtype (the IS-correction ratio is
        precision-sensitive), and the aligned result rides in float32 like
        pack_inference_logprobs' packed twin."""
        old_logprobs = torch.full((2, 6), -1.0, dtype=template_dtype)
        # Two generated tokens at positions 3,4: the logprob of the token at
        # position p lives at index p-1, so the filled slots are 2,3.
        gen_masks = torch.zeros((2, 7), dtype=torch.bool)
        gen_masks[:, 3:5] = True
        inference_logprobs = [torch.tensor([-0.5, -0.25], dtype=torch.float32) for _ in range(2)]
        aligned = rl_utils.align_unpacked_inference_logprobs(
            inference_logprobs=inference_logprobs,
            old_logprobs_for_data=old_logprobs,
            generation_masks=gen_masks,
            group_stats=SimpleNamespace(),
        )
        assert aligned.dtype == torch.float32
        assert aligned[0, 2].item() == pytest.approx(-0.5)
        assert aligned[0, 3].item() == pytest.approx(-0.25)
        # Slots without inference logprobs keep the template's values.
        assert aligned[0, 0].item() == pytest.approx(-1.0)

    @pytest.mark.parametrize(
        "share_config",
        [pytest.param(True, id="shared-config"), pytest.param(False, id="distinct-config")],
    )
    def test_get_logprobs_updates_all_model_configs(self, monkeypatch, share_config):
        config = SimpleNamespace(flash_decode=True)
        layer_config = config if share_config else SimpleNamespace(flash_decode=True)
        model = DummyLogprobsModel(config, layer_config)
        monkeypatch.setattr(rl_utils, "get_args", lambda: SimpleNamespace(fp16=False, bf16=False))
        monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=RLConfig()))
        monkeypatch.setattr(
            rl_utils, "get_nvtx_range", lambda: (lambda *args, **kwargs: nullcontext())
        )
        monkeypatch.setattr(
            rl_utils, "get_attr_wrapped_model", lambda model, name: getattr(model, name)
        )
        monkeypatch.setattr(rl_utils, "is_pp_last_stage", lambda _group: False)

        output = rl_utils.get_logprobs(
            model,
            torch.ones((1, 2), dtype=torch.long),
            position_ids=None,
            packed_seq_params=object(),
        )

        assert output.shape == (1, 2, VOCAB)
        assert model.config_values_during_forward == (False, False)
        assert config.flash_decode is True
        assert layer_config.flash_decode is True

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((tp, pp), id=f"tp{tp}-pp{pp}")
            for tp, pp in itertools.product([1, 2, 4, 8], [1, 2, 4, 8])
            if tp * pp <= Utils.world_size
        ],
        indirect=["initialize_model_parallel"],
    )
    @pytest.mark.parametrize("use_sequence_packing", [False])
    @pytest.mark.parametrize("batch_invariant", [False, True])
    def test_get_logprobs(
        self, initialize_model_parallel, use_sequence_packing, batch_invariant, monkeypatch
    ):
        """get_logprobs runs end to end and honors the output-dtype contract that
        compute_logprobs_batch asserts: fp32 under --batch-invariant-mode, the logits dtype
        otherwise."""
        self.create_test_args(rl_use_sequence_packing=use_sequence_packing)
        monkeypatch.setattr(rl_utils, "is_batch_invariant_mode_enabled", lambda: batch_invariant)

        model = MockModel(dtype=torch.bfloat16)
        # CUDA tokens (MockModel follows x.device): the vocab-parallel path
        # all-reduces over the NCCL-only TP group, which rejects CPU tensors.
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # Spread the ids over the vocab so the targets land on every TP rank's shard.
        num_tokens = BATCH * SEQ
        tokens = torch.arange(num_tokens, device=device).view(BATCH, SEQ) * (VOCAB // num_tokens)
        logprobs = rl_utils.get_logprobs(
            model, tokens, position_ids=None, sequence_packing=use_sequence_packing
        )
        if is_pp_last_stage(model.pg_collection.pp):
            # We chop off 1 element from the sequence dimension.
            assert logprobs.shape == (BATCH, SEQ - 1)
            assert logprobs.dtype == (torch.float32 if batch_invariant else torch.bfloat16)
            # Uniform logits: every token has logprob -log(VOCAB), whichever rank owns its id.
            torch.testing.assert_close(logprobs, torch.full_like(logprobs, -math.log(VOCAB)))
        else:
            # Non-last stages return the model output as is: get_logprobs never gathers the
            # logits, so they stay vocab-sharded in either mode.
            vocab = VOCAB // get_pg_size(model.pg_collection.tp)
            assert logprobs.shape == (BATCH, SEQ, vocab)

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((tp, 1), id=f"tp{tp}-pp1") for tp in [1, 2, 4] if tp <= Utils.world_size],
        indirect=["initialize_model_parallel"],
    )
    def test_get_logprobs_mtp(self, initialize_model_parallel):
        """An MTP model trained through get_logprobs (main logits kept vocab-parallel) must give
        the same logprobs, MTP loss, acceptance counts and MTP-layer gradients as the same
        forward with the main logits gathered across TP: process_mtp_loss keeps its own logits
        vocab-sharded either way, so the vocab-parallel cross-entropy never sees a TP-times
        larger vocabulary (loss +ln(TP), wrong gradients). RL derives the MTP labels from the
        tokens, so the metrics must cover every position but the two rolled off the end of the
        sequence."""
        _, _, tp, _ = initialize_model_parallel
        self.create_test_args(tensor_model_parallel_size=tp, bf16=True)

        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=tp,
            use_cpu_initialization=True,
            mtp_num_layers=1,
            # Both passes run in training mode (process_mtp_loss records its metrics and
            # attaches the loss only then), so they must see identical activations.
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec()
        torch.manual_seed(0)  # Identical CPU-initialized weights (and tokens) on every rank.
        gpt_model = GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            mtp_block_spec=get_gpt_mtp_block_spec(config, layer_spec, use_transformer_engine=True),
            vocab_size=VOCAB,
            max_sequence_length=32,
        ).cuda()
        # Float16Module takes get_logprobs' fp32_output argument, as in RL training.
        model = Float16Module(config, gpt_model)
        mtp_params = {name: p for name, p in model.named_parameters() if "mtp.layers." in name}
        assert mtp_params

        # batch 1: get_logprobs' default PackedSeqParams describe a single thd sequence.
        batch_size, seq_length = 1, 32
        tokens = torch.randint(0, VOCAB, (batch_size, seq_length), dtype=torch.long).cuda()
        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1).cuda()

        def gathered_reference():
            """The forward get_logprobs issues (one thd sequence, bf16 logits), but with the
            logits gathered across TP and the logprobs read off the gathered rows."""
            cu_seqlens = torch.tensor([0, seq_length], dtype=torch.int32, device=tokens.device)
            packed_seq_params = PackedSeqParams(
                qkv_format='thd',
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=seq_length,
                max_seqlen_kv=seq_length,
                pad_between_seqs=False,
            )
            logits = model(
                tokens,
                position_ids,
                None,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=True,
                fp32_output=False,
            )
            return rl_utils.selective_log_softmax(logits[:, :-1, :], tokens[:, 1:])

        def train_step(forward):
            model.zero_grad(set_to_none=True)
            MTPLossLoggingHelper.clean_metrics_in_tracker()
            logprobs = forward()
            logprobs.sum().backward()
            tracker = MTPLossLoggingHelper.tracker
            assert all(p.grad is not None for p in mtp_params.values())
            return (
                logprobs.detach().float(),
                {k: tracker[k].clone() for k in ("loss_values", "correct_values", "total_values")},
                {name: p.grad.clone() for name, p in mtp_params.items()},
            )

        vp_logprobs, vp_metrics, vp_grads = train_step(
            lambda: rl_utils.get_logprobs(model, tokens, position_ids=position_ids)
        )
        gathered_logprobs, gathered_metrics, gathered_grads = train_step(gathered_reference)
        assert vp_logprobs.shape == (batch_size, seq_length - 1)
        # bf16 logits: the same tolerance as test_vocab_parallel_selective_log_softmax.
        torch.testing.assert_close(vp_logprobs, gathered_logprobs, atol=5e-2, rtol=5e-2)
        # One MTP layer: the labels roll once (derived from the tokens), the layer rolls again.
        expected_total = torch.full_like(vp_metrics["total_values"], batch_size * (seq_length - 2))
        torch.testing.assert_close(vp_metrics["total_values"], expected_total)
        for key in ("loss_values", "correct_values", "total_values"):
            torch.testing.assert_close(vp_metrics[key], gathered_metrics[key], atol=1e-3, rtol=1e-3)
        # MTP-layer parameters get their gradient from the MTP loss alone.
        for name, grad in vp_grads.items():
            torch.testing.assert_close(grad, gathered_grads[name], atol=1e-5, rtol=2e-2)

    @pytest.mark.parametrize("dtype, chunk_tokens, sliced, batch_invariant", _VP_CASES)
    @pytest.mark.parametrize("tp_world", [1, 2])
    def test_vocab_parallel_selective_log_softmax(
        self, dtype, chunk_tokens, sliced, batch_invariant, tp_world, vp_tp2_results, monkeypatch
    ):
        """Parity with selective_log_softmax (forward, backward, output dtype), in-process and
        on TP-sharded logits over a spawned gloo pair, where both ranks must agree bitwise and
        the first sequence alone must reproduce its rows bitwise (batch invariance). Covers
        chunking, the sliced view get_logprobs passes and --batch-invariant-mode."""
        monkeypatch.setattr(rl_utils, "is_batch_invariant_mode_enabled", lambda: batch_invariant)
        out_dtype = torch.float32 if batch_invariant else dtype
        logits, tokens, grad_out = _vp_inputs(dtype, sliced, out_dtype)
        # Outputs: under batch-invariant mode both paths compute fp32 statistics and agree
        # tightly; otherwise selective_log_softmax's native bf16 log_softmax diverges from the
        # vp path's fp32 statistics by more than reduction-order noise (vp is the accurate one).
        out_atol = 1e-5 if out_dtype == torch.float32 else 5e-2
        # Grads land in the (bf16) input dtype on both sides, so they can differ by a bf16 ulp.
        grad_atol = 1e-5 if dtype == torch.float32 else 5e-2

        reference = logits.clone().requires_grad_(True)
        want = rl_utils.selective_log_softmax(*_vp_view(reference, tokens, sliced))
        assert want.dtype == out_dtype
        want.backward(grad_out)

        if tp_world == 1:
            local = logits.clone().requires_grad_(True)
            got = rl_utils.vocab_parallel_selective_log_softmax(
                *_vp_view(local, tokens, sliced), chunk_tokens=chunk_tokens
            )
            with torch.no_grad():  # the first sequence alone, for the batch-invariance check
                prefix = rl_utils.vocab_parallel_selective_log_softmax(
                    *_vp_view(local[:1], tokens[:1], sliced), chunk_tokens=chunk_tokens
                )
            got.backward(grad_out)
            torch.testing.assert_close(local.detach(), logits)  # forward must not mutate the input
            shards = {0: (got.detach(), local.grad, prefix)}
        else:
            case = (dtype, chunk_tokens, sliced, batch_invariant)
            shards = {rank: results[case] for rank, results in vp_tp2_results.items()}
            # The cross-rank combine is deterministic and identical on every rank, so the ranks
            # must agree bitwise, not merely within tolerance.
            assert torch.equal(shards[0][0], shards[1][0])

        partition = logits.size(-1) // len(shards)
        for rank, (got, grad, prefix) in shards.items():
            # Batch invariance: a sequence's logprobs do not depend on what else is in the batch.
            assert torch.equal(got[:1], prefix)
            assert got.dtype == out_dtype
            torch.testing.assert_close(got.float(), want.float(), atol=out_atol, rtol=out_atol)
            want_grad = reference.grad[..., rank * partition : (rank + 1) * partition]
            torch.testing.assert_close(
                grad.float(), want_grad.float(), atol=grad_atol, rtol=grad_atol
            )
            if sliced:
                assert torch.all(grad[:, -1, :] == 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_vocab_parallel_selective_log_softmax_writes_gradient_into_logits(
        self, dtype, monkeypatch
    ):
        """Owning the logits of a model (an intermediate result of the graph), the backward pass
        writes their gradient into their own storage and allocates no second tensor of their
        size. Log-probs and gradients equal, bit for bit, those of the allocating path, which a
        leaf still takes, called with the slice logits[:, :-1, :] as get_logprobs called it."""
        monkeypatch.setattr(rl_utils, "is_batch_invariant_mode_enabled", lambda: False)
        torch.manual_seed(0)
        # Chunks of 3 rows over 9 positions a sequence: a chunk spans both sequences.
        batch, seq, vocab, chunk = 2, 9, 32, 3
        values = torch.randn(batch, seq, vocab, dtype=dtype)
        tokens = torch.randint(0, vocab, (batch, seq))
        grad_out = torch.randn(batch, seq - 1, dtype=dtype)

        def sliced(logits):
            return rl_utils.vocab_parallel_selective_log_softmax(
                logits[:, :-1, :], tokens[:, 1:], chunk_tokens=chunk
            )

        def whole(logits, **kwargs):
            """As get_logprobs calls it: a dummy label for the last position, dropped after."""
            labels = torch.cat([tokens[:, 1:], tokens[:, -1:]], dim=1)
            return rl_utils.vocab_parallel_selective_log_softmax(
                logits, labels, chunk_tokens=chunk, **kwargs
            )[:, :-1]

        def owned(logits):
            return whole(logits, owns_logits=True)

        # A leaf, or a view of one, is the caller's tensor: it keeps its values.
        leaf = values.clone().requires_grad_(True)
        want = sliced(leaf)
        want.backward(grad_out)
        assert torch.equal(leaf.detach(), values)
        for logits_of in (lambda kept: kept, lambda kept: kept.view_as(kept)):
            kept = values.clone().requires_grad_(True)
            owned(logits_of(kept)).backward(grad_out)
            assert torch.equal(kept.detach(), values) and torch.equal(kept.grad, leaf.grad)

        source = values.clone().requires_grad_(True)
        logits = source.clone()
        got = owned(logits)
        assert got.dtype == want.dtype and torch.equal(got, want)
        got.backward(grad_out, retain_graph=True)
        assert torch.equal(source.grad, leaf.grad)
        assert torch.all(source.grad[:, -1] == 0)
        # The logits' storage now holds their gradient.
        assert torch.equal(logits.detach(), source.grad)
        # Autograd knows: it refuses a backward pass that would read the logits again.
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            got.backward(grad_out)

        # A second consumer of the logits whose backward pass does not read them.
        grads = []
        for function, logits_of in ((sliced, lambda leaf: leaf), (owned, torch.clone)):
            source = values.clone().requires_grad_(True)
            logits = logits_of(source)
            other = (logits.float() * 0.5).sum()
            torch.autograd.backward([function(logits), other], [grad_out, torch.ones(())])
            grads.append(source.grad)
        assert torch.equal(grads[1], grads[0])

        # Not owned (the default), the logits stay as they are for whoever saved them for its
        # own backward pass: their producer (tanh) or a second loss (square).
        for produce, other_of in ((torch.tanh, torch.zeros_like), (torch.clone, torch.square)):
            grads = []
            for function in (sliced, whole):
                source = values.clone().requires_grad_(True)
                logits = produce(source)
                (other_of(logits).sum() + (function(logits) * grad_out).sum()).backward()
                grads.append(source.grad)
            assert torch.equal(grads[1], grads[0])

        # Only the dropped position overflows (finite hidden state and weight, infinite logits):
        # its normalizer is NaN, and it still adds exactly zero to the gradients.
        hidden = values.clone()
        hidden[:, -1] = torch.finfo(dtype).max
        weight = torch.tensor(2.0, dtype=dtype, requires_grad=True)
        results = []
        for function in (sliced, owned):
            logits = hidden * weight
            logprobs = function(logits)
            weight_grad, logits_grad = torch.autograd.grad(logprobs, [weight, logits], grad_out)
            assert torch.all(logits_grad[:, -1] == 0)
            results.append((logprobs, weight_grad, logits_grad))
        assert all(torch.equal(got, want) for got, want in zip(results[1], results[0]))

    @pytest.mark.parametrize(
        "ratio, advantage, clamp_eps, kl_beta, entropy_weight, expected",
        [
            # All policies equal: clamping inactive, unit ratios, zero loss and kl.
            pytest.param(
                1.0,
                0.0,
                0.1,
                0.1,
                0.0,
                dict(loss=0.0, kl_term=0.0, ratios=1.0, entropy_term=-torch.e),
                id="all_pi_eq",
            ),
            # Current probs 2x old; eps 2.1 > ratio keeps clamping inactive; kl_beta 0 leaves
            # only the policy term, and pi == pi_ref keeps the kl term zero anyway.
            pytest.param(
                2.0, 1.0, 2.1, 0.0, 0.0, dict(loss=-2.0, kl_term=0.0, ratios=2.0), id="2x_ratios"
            ),
            # kl_beta 0, entropy_weight 1: the loss is exactly the negated entropy term.
            pytest.param(
                1.0, 0.0, 0.1, 0.0, 1.0, dict(loss=torch.e, entropy_term=-torch.e), id="entropy"
            ),
        ],
    )
    def test_grpo_loss_calculation(
        self, ratio, advantage, clamp_eps, kl_beta, entropy_weight, expected
    ):
        outputs = rl_utils.calculate_grpo_loss(
            current_logprobs=torch.ones(BATCH, SEQ),
            old_logprobs=torch.ones(BATCH, SEQ) - torch.log(torch.tensor(ratio)),
            ref_logprobs=torch.ones(BATCH, SEQ),
            advantages=torch.full((BATCH,), advantage),
            clamp_eps_lower=clamp_eps,
            clamp_eps_upper=clamp_eps,
            kl_beta=kl_beta,
            entropy_weight=entropy_weight,
        )
        outputs = dict(zip(("loss", "kl_term", "ratios", "entropy_term"), outputs))
        for name, want in expected.items():
            torch.testing.assert_close(outputs[name], torch.full_like(outputs[name], want))

    @pytest.mark.parametrize(
        "current, old, expected_above, expected_below",
        [
            # Ratios uniformly above the clamp window: everything truncates from above.
            pytest.param(
                torch.ones(BATCH, SEQ),
                0.5 * torch.ones(BATCH, SEQ),
                torch.full((BATCH, SEQ), True),
                torch.full((BATCH, SEQ), False),
                id="all_above",
            ),
            # Ratios uniformly below the clamp window: everything truncates from below.
            pytest.param(
                0.01 * torch.ones(BATCH, SEQ),
                torch.ones(BATCH, SEQ),
                torch.full((BATCH, SEQ), False),
                torch.full((BATCH, SEQ), True),
                id="all_below",
            ),
            # Mixed: above, below, above, and a unit ratio truncates neither way.
            pytest.param(
                torch.ones(2, 2),
                torch.tensor([[0.5, 2.0], [0.05, 1.0]]),
                torch.tensor([[True, False], [True, False]]),
                torch.tensor([[False, True], [False, False]]),
                id="mixed",
            ),
        ],
    )
    def test_grpo_loss_truncation(self, current, old, expected_above, expected_below):
        *_, truncated_from_above, truncated_from_below = rl_utils.calculate_grpo_loss(
            current_logprobs=current,
            old_logprobs=old,
            ref_logprobs=old,
            advantages=torch.zeros(current.shape[0]),
            clamp_eps_lower=0.1,
            clamp_eps_upper=0.1,
            kl_beta=0.1,
            entropy_weight=0.0,
        )
        torch.testing.assert_close(truncated_from_above, expected_above)
        torch.testing.assert_close(truncated_from_below, expected_below)

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="train_rl.py's loss_func runs on CUDA"
    )
    @pytest.mark.parametrize("packing", [False, True])
    def test_forward_step_reports_samples_seen(self, monkeypatch, run_config, packing):
        """train_rl.py's loss function reports the microbatch's sequence count as _samples_seen:
        the sequences packed into the bin, or the batch size; the loop sums the reports."""
        with patch("logging.basicConfig"):  # train_rl.py reconfigures the root logger on import
            import train_rl

        class Timer:  # the straggler detector: a context manager that also takes bdata=
            def __call__(self, **kwargs):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        tokens = torch.zeros(3, SEQ + 1, dtype=torch.long, device="cuda")
        values = torch.zeros(3, SEQ, device="cuda")
        monkeypatch.setattr(train_rl, "stimer", Timer())
        monkeypatch.setattr(train_rl, "get_timers", MagicMock)
        monkeypatch.setattr(train_rl, "get_rerun_state_machine", MagicMock)
        monkeypatch.setattr(train_rl, "get_rl_runtime_state", rl_utils.RLRuntimeState)
        stage_groups = []
        monkeypatch.setattr(
            train_rl, "is_pp_last_stage", lambda pp_group: stage_groups.append(pp_group) or True
        )
        monkeypatch.setattr(train_rl, "get_logprobs", lambda *a, **k: values)
        monkeypatch.setattr(train_rl, "calculate_grpo_loss", lambda **k: (values,) * 6)
        run_config.rl.rl_use_sequence_packing = packing
        run_config.rerun_state_machine.check_for_nan_in_loss = False
        monkeypatch.setattr(train_rl, "get_args", SimpleNamespace)
        if packing:
            seq_indices = [11, 12, 13, 14, 15]
            monkeypatch.setattr(
                train_rl,
                "load_packed_data_by_index",
                lambda *a: (tokens, values, values, values, tokens, values, None, [0], [SEQ])
                + (seq_indices, MagicMock()),
            )
            batch, expected = (torch.tensor(0),), len(seq_indices)
        else:
            mask = torch.zeros(3, SEQ + 1, device="cuda")  # forward_step drops its first column
            batch, expected = (tokens, values, mask, tokens, values, values, values), 3

        model = MagicMock()
        _, loss_fn = train_rl.forward_step(iter([batch]), model)
        report = loss_fn(values)[2]

        # The last-stage check uses the pipeline group of the model being trained.
        assert stage_groups == [model.pg_collection.pp]
        assert report["_samples_seen"].item() == expected
        assert _pop_samples_seen([report, dict(report)]).item() == 2 * expected

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((tp, pp), id=f"tp{tp}-pp{pp}")
            for tp, pp in itertools.product([1, 2, 4, 8], [1, 2, 4, 8])
            if tp * pp <= Utils.world_size
        ],
        indirect=["initialize_model_parallel"],
    )
    @pytest.mark.parametrize("skip_logprobs", [False, True])
    def test_prepare_data_for_update(self, monkeypatch, initialize_model_parallel, skip_logprobs):
        """Logprobs path runs; single-turn EOD guard holds; multi-turn rollouts collapse to one
        row each, padded to a DP*microbatch multiple to size the microbatch calculator. Under
        --rl-skip-trainer-logprobs no pass runs and the batch carries no log-probs."""
        world_size, dp, tp, pp = initialize_model_parallel
        # Here I assume that we will be consuming all data in one step.
        group_size = 2
        self.create_test_args(
            micro_batch_size=2,
            seq_length=4,
            curr_iteration=1,
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            global_batch_size=dp * 2,
            grpo_prompts_per_step=dp,
            grpo_group_size=group_size,
            rl_skip_trainer_logprobs=skip_logprobs,
        )

        model = MockModel()
        tokenizer = MockTokenizer()
        passes = MagicMock(wraps=rl_utils.compute_logprobs_batch)
        monkeypatch.setattr(rl_utils, "compute_logprobs_batch", passes)

        # A single-turn rollout whose only turn is short and lacks eod must be rejected:
        # a single-turn completion has no tool-call boundary to justify stopping early.
        # (The eod tripwire fires before the ledger join, so no record is needed.)
        bad = make_token_rollout(
            [[1, 2, 3]], [[0.1, 0.2, 0.3]], [[False, True, True]], reward=3.14, problem_id="2"
        )
        with pytest.raises(AssertionError, match="must end in eod"):
            rl_utils.prepare_data_for_update(
                [model],
                {},
                [[bad] for _ in range(dp)],
                tokenizer,
                sequence_packing=False,
                is_correction=False,
                request_ledger={},
            )

        # Multi-turn rollouts with uneven turn counts: each collapses to ONE combined row
        # (the final turn) regardless of turn count, so a group of 2 rollouts yields 2 rows.
        # token_ids are cumulative and each turn generates the newly-added tokens (no overlap),
        # so the combined generation mask / logprobs are well-formed.
        def mt1():
            return make_token_rollout(
                [[1, 2, 3], [1, 2, 3, 4]],
                [[-0.1, -0.2], [-0.3]],
                [[False, True, True], [False, False, False, True]],
                problem_id="1",
            )

        def mt2():
            return make_token_rollout(
                [[1, 2], [1, 2, 3], [1, 2, 3, 4]],
                [[-0.1], [-0.2], [-0.3]],
                [[False, True], [False, False, True], [False, False, False, True]],
                reward=0.0,
                problem_id="3",
            )

        # Every rollout is a distinct engine request with its own completion ids,
        # so each dp group gets freshly-built rollouts and the ledger one record
        # per turn.
        mt_rollouts = [[mt1(), mt2()] for _ in range(dp)]
        mt_ledger = _ledger_for(*(r for g in mt_rollouts for r in g))
        rl_utils.prepare_data_for_update(
            [model],
            {},
            mt_rollouts,
            tokenizer,
            sequence_packing=False,
            is_correction=False,
            request_ledger=mt_ledger,
        )
        # 2 rollouts/group * dp groups = 2*dp rows (already a multiple of micro_batch_size*dp);
        # 2*dp / (micro_batch_size 2 * dp) = 1 microbatch.
        assert get_num_microbatches() == 1

        def r1():
            return make_token_rollout(
                torch.tensor([[1, 2, 3, tokenizer.eod]], dtype=torch.float).cuda(),
                torch.tensor([[-0.2, -0.3, -3.2]]).cuda(),
                torch.tensor([[False, True, True, True]], dtype=torch.float).cuda(),
                reward=3.14,
                problem_id="2",
            )

        def r2():
            return make_token_rollout(
                torch.tensor([[1, 2, 234, tokenizer.eod]], dtype=torch.float).cuda(),
                torch.tensor([[-0.2, -0.3, -1.2]]),
                torch.tensor([[False, True, True, True]], dtype=torch.float).cuda(),
                reward=0.14,
                problem_id="2",
            )

        rollouts = [[r1(), r2()] for _ in range(dp)]
        request_ledger = _ledger_for(*(r for g in rollouts for r in g))
        data_iter, group_stats, _ = rl_utils.prepare_data_for_update(
            [model],
            {},
            rollouts,
            tokenizer,
            sequence_packing=False,
            is_correction=False,
            request_ledger=request_ledger,
        )

        assert passes.called is not skip_logprobs
        if skip_logprobs:
            # No log-prob columns and none of the statistics the old-policy pass fills in.
            assert len(next(data_iter)) == 4 and group_stats.mean_inf_prob is None
            return
        _, _, _, _, old_logprobs, _, _ = next(data_iter)
        # All logits are ones in the MockModel.
        # All probabilities should be uniform.
        torch.testing.assert_close(old_logprobs.exp(), torch.ones_like(old_logprobs) / VOCAB)

    def test_prepare_data_for_update_follows_logit_dtype(self, monkeypatch):
        """bf16 with --output-logit-dtype fp32: both logprob passes get fp32 from the model."""
        self.create_test_args(
            bf16=True,
            logit_dtype="fp32",
            micro_batch_size=2,
            seq_length=4,
            curr_iteration=1,
            global_batch_size=2 * Utils.world_size,
            grpo_prompts_per_step=Utils.world_size,
            grpo_group_size=2,
            rl_inference_logprobs_is_correction=True,
        )
        tokenizer = MockTokenizer()
        logprobs = torch.tensor([[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]])
        rollouts = [
            make_token_rollout([[1, 2, 3, tokenizer.eod]], [row], [[False, True, True, True]])
            for row in logprobs.tolist()
        ]
        monkeypatch.setattr(
            rl_utils, "get_forward_backward_func", lambda **_: lambda **kwargs: [logprobs]
        )
        monkeypatch.setattr(
            rl_utils,
            "get_model_config",
            lambda model: SimpleNamespace(virtual_pipeline_model_parallel_size=None),
        )
        monkeypatch.setattr(rl_utils, "P2PCommunicator", lambda **kwargs: None)
        monkeypatch.setattr(rl_utils, "is_pp_last_stage", lambda group: True)
        monkeypatch.setattr(rl_utils, "get_pg_size", lambda group: 1)
        monkeypatch.setattr(
            rl_utils,
            "get_training_data_parallel_group",
            lambda pg_collection: SimpleNamespace(size=lambda: 1, rank=lambda: 0),
        )
        monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        model = DummyLogprobsModel(SimpleNamespace(), SimpleNamespace())
        # prepare_data_for_update sizes the forward-backward schedule from the model's pp group.
        model.pg_collection.pp = SimpleNamespace(size=lambda: 1)
        data_iterator, _, _ = rl_utils.prepare_data_for_update(
            [model],
            {},
            [rollouts],
            tokenizer,
            sequence_packing=False,
            is_correction=True,
            request_ledger=_ledger_for(*rollouts),
        )
        *_, ref_logprobs, _ = next(data_iterator)
        assert ref_logprobs.dtype == torch.float32

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    @pytest.mark.parametrize("scenario", ["fallback_and_pad", "oversampling", "empty_rollout"])
    def test_prepare_data_for_update_row_accounting(self, initialize_model_parallel, scenario):
        """Rows = one per rollout, except non-prefix rollouts fall back to one row per turn
        and zero-turn placeholders (failed episodes) contribute no row at all.
        The (padded) row count -- not the rollout count -- sizes the microbatch calculator, and
        oversampling (ratio < 1) consumes a fraction of the rows per step."""
        world_size, dp, tp, pp = initialize_model_parallel
        tokenizer = MockTokenizer()
        model = MockModel()

        def single(problem_id, reward):
            return make_token_rollout(
                [[1, 2, 3, tokenizer.eod]],
                [[-0.1, -0.2, -0.3]],
                [[False, True, True, True]],
                reward=reward,
                problem_id=problem_id,
            )

        if scenario == "fallback_and_pad":
            # group = [collapsible single-turn, NON-prefix 2-turn] -> 1 + 2 = 3 rows/group.
            # 3*dp rows padded up to the next multiple of micro_batch_size*dp (= 2*dp) -> 4*dp;
            # 4*dp / (2 * dp) = 2 microbatches.
            self.create_test_args(
                micro_batch_size=2,
                seq_length=4,
                curr_iteration=1,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                global_batch_size=dp * 2,
                grpo_prompts_per_step=dp,
                grpo_group_size=2,
            )

            def non_prefix():
                return make_token_rollout(
                    [[1, 2, 3, tokenizer.eod], [7, 8, 9, tokenizer.eod]],
                    [[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]],
                    [[False, True, True, True], [False, True, True, True]],
                    reward=0.0,
                    problem_id="x",
                )

            rollouts = [[single("a", 1.0), non_prefix()] for _ in range(dp)]
            expected_microbatches = 2
        elif scenario == "empty_rollout":
            # group = [2 single-turn, 1 zero-turn placeholder (failed episode)] -> 2 rows/group:
            # the placeholder is skipped (keeping it would crash indexing trajectory[-1], and
            # counting it would give 3*dp rows -> 3 microbatches).
            # 2*dp rows / (micro_batch_size 1 * dp) -> 2 microbatches.
            # micro_batch_size must be 1: the microbatch calculator is first built from the
            # raw args, and global_batch_size (3*dp) must be divisible by mbs*dp.
            self.create_test_args(
                micro_batch_size=1,
                seq_length=4,
                curr_iteration=1,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                global_batch_size=dp * 3,
                grpo_prompts_per_step=dp,
                grpo_group_size=3,
            )
            rollouts = [
                [single("a", 1.0), single("b", 0.0), make_token_rollout([], [], [], reward=0.0)]
                for _ in range(dp)
            ]
            expected_microbatches = 2
        else:  # oversampling: ratio = global_batch_size/(prompts*group) = 2*dp/(dp*4) = 0.5.
            # 4*dp single-turn rows (already a multiple of 2*dp); ceil(0.5 * 4*dp) = 2*dp;
            # 2*dp / (2 * dp) = 1 microbatch.
            self.create_test_args(
                micro_batch_size=2,
                seq_length=4,
                curr_iteration=1,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                global_batch_size=dp * 2,
                grpo_prompts_per_step=dp,
                grpo_group_size=4,
            )
            rollouts = [[single(str(i), float(i % 2)) for i in range(4)] for _ in range(dp)]
            expected_microbatches = 1

        request_ledger = _ledger_for(*(r for g in rollouts for r in g))
        rl_utils.prepare_data_for_update(
            [model],
            {},
            rollouts,
            tokenizer,
            sequence_packing=False,
            is_correction=False,
            request_ledger=request_ledger,
        )
        assert get_num_microbatches() == expected_microbatches

    def test_get_training_data_parallel_group(self, monkeypatch):
        """The rollouts are spread over dp_gtp_remat. A collection that predates the GTP
        weight-remat fields carries only dp, which serves when there is no GTP weight-remat
        axis: in the collection's gtp_remat or, for a collection that does not set it, in the
        global parallel state, where the model's layers then look. A collection without a
        data-parallel group is rejected."""
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
        dp, dp_gtp_remat = SimpleNamespace(size=lambda: 2), SimpleNamespace(size=lambda: 4)
        gtp_remat = SimpleNamespace(size=lambda: 2)
        select = rl_utils.get_training_data_parallel_group

        def rejected():
            return pytest.raises(ValueError, match="pg_collection to set dp_gtp_remat")

        # A collection that sets gtp_remat does not look at the global parallel state.
        monkeypatch.setattr(
            parallel_state, "get_gtp_weight_remat_group", lambda **kwargs: gtp_remat
        )
        full = ProcessGroupCollection(dp=dp, dp_gtp_remat=dp_gtp_remat, gtp_remat=gtp_remat)
        assert select(full) is dp_gtp_remat
        assert select(ProcessGroupCollection(dp=dp, gtp_remat=None)) is dp
        for groups in ({"dp": dp, "gtp_remat": gtp_remat}, {"dp": None, "gtp_remat": None}):
            with rejected():
                select(ProcessGroupCollection(**groups))

        # A collection that does not set gtp_remat has the axis of the global parallel state.
        with pytest.warns(ProcessGroupFallbackWarning, match="pg_collection.gtp_remat"):
            with rejected():
                select(ProcessGroupCollection(dp=dp))
        monkeypatch.setattr(parallel_state, "get_gtp_weight_remat_group", lambda **kwargs: None)
        assert select(ProcessGroupCollection(dp=dp)) is dp

    @pytest.mark.skipif(
        Utils.world_size < 4 or Utils.world_size % 4 != 0, reason="needs a multiple of 4 ranks"
    )
    @pytest.mark.parametrize("dp_field", ["dp_gtp_remat", "dp"])
    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    def test_prepare_data_for_update_uses_training_model_groups(
        self, initialize_model_parallel, own_process_groups, dp_field
    ):
        """The rollouts are split over the data-parallel group of the model being trained, which
        need not be the global one, and the logprobs pass selects and runs its schedule on the
        model's process groups: no global grid accessor is read. The group is dp_gtp_remat, or
        dp in a collection that does not set dp_gtp_remat."""
        world_size, _, _, _ = initialize_model_parallel
        tokenizer = MockTokenizer()
        self.create_test_args(
            micro_batch_size=1,
            seq_length=4,
            curr_iteration=1,
            global_batch_size=world_size,
            grpo_prompts_per_step=world_size // 2,
            grpo_group_size=2,
        )
        model = MockModel()
        # The global data-parallel group spans every rank; the model's groups are rank pairs.
        model_dp_group, _ = dist.new_subgroups_by_enumeration(
            [[rank, rank + 1] for rank in range(0, world_size, 2)]
        )
        own_process_groups.append(model_dp_group)
        model.pg_collection.dp_gtp_remat = None
        setattr(model.pg_collection, dp_field, model_dp_group)

        def rollout(row):
            # The second token identifies the row.
            return make_token_rollout(
                [[1, 100 + row, 200 + row, tokenizer.eod]],
                [[-0.1, -0.2, -0.3]],
                [[False, True, True, True]],
                reward=float(row % 2),
                problem_id=str(row // 2),
            )

        rollouts = [[rollout(row), rollout(row + 1)] for row in range(0, world_size, 2)]
        request_ledger = _ledger_for(*(r for g in rollouts for r in g))
        rows_per_rank = world_size // 2
        with forbid_global_grid():
            data_iter, _, _ = rl_utils.prepare_data_for_update(
                [model],
                {},
                rollouts,
                tokenizer,
                sequence_packing=False,
                is_correction=False,
                request_ledger=request_ledger,
            )
            # world_size rows over the 2 ranks of the pair, one row per microbatch.
            assert get_num_microbatches() == rows_per_rank
            rows = [int(next(data_iter)[0][0, 1]) - 100 for _ in range(rows_per_rank)]

        first_row = model_dp_group.rank() * rows_per_rank
        assert rows == list(range(first_row, first_row + rows_per_rank))

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    def test_eager_train_comm_warmup_uses_given_groups(
        self, initialize_model_parallel, own_process_groups, monkeypatch
    ):
        """The communicator warmup all-reduces once over each group of the collection it is
        given, in order, skips the groups the collection does not hold, and reads no global
        grid accessor."""
        world_size, _, _, _ = initialize_model_parallel
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        # A distinct communicator over the ranks of the global data-parallel group.
        pg_collection.dp_gtp_remat = dist.new_group(ranks=list(range(world_size)))
        own_process_groups.append(pg_collection.dp_gtp_remat)
        pg_collection.expt_tp = None
        reduced_groups = []
        all_reduce = dist.all_reduce

        def recording_all_reduce(tensor, group=None, **kwargs):
            reduced_groups.append(group)
            return all_reduce(tensor, group=group, **kwargs)

        monkeypatch.setattr(rl_utils.dist, "all_reduce", recording_all_reduce)
        with forbid_global_grid():
            rl_utils._eager_train_comm_warmup(pg_collection)

        names = (
            "dp_gtp_remat",
            "dp_cp_gtp_remat",
            "cp",
            "mp",
            "tp_dp_cp",
            "expt_dp_gtp_remat",
            "ep",
        )
        assert reduced_groups == [getattr(pg_collection, name) for name in names]

    def test_get_inference_interface_warms_up_training_model_groups(self, monkeypatch):
        """The first call warms up the communicators of the model being trained, not those of
        the separate inference model it launches the interface for; later calls reuse it."""
        training_model = [SimpleNamespace(pg_collection=object())]
        inference_model = [SimpleNamespace(pg_collection=object())]
        interface = object()
        warmed, launched = [], []
        monkeypatch.setattr(rl_utils, "_INFERENCE_INTERFACE", None)
        monkeypatch.setattr(rl_utils, "_eager_train_comm_warmup", warmed.append)
        monkeypatch.setattr(
            rl_utils,
            "MegatronLocal",
            SimpleNamespace(launch=lambda model, **kwargs: launched.append(model)),
        )
        loop = SimpleNamespace(run_until_complete=lambda _: interface)
        args = SimpleNamespace(inference_text_gen_server_logging=False)

        for _ in range(2):
            assert (
                rl_utils.get_inference_interface(args, loop, inference_model, training_model)
                is interface
            )

        assert warmed == [training_model[0].pg_collection]
        assert launched == [inference_model[0]]

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    def test_prepare_data_for_update_restores_policy_weights(self, initialize_model_parallel):
        """The reference logprobs come from the reference weights; the policy's parameter, buffer
        and output are then restored exactly, from a snapshot kept on the weights' device."""
        _, dp, _, _ = initialize_model_parallel
        self.create_test_args(
            micro_batch_size=2,
            seq_length=4,
            global_batch_size=dp * 2,
            grpo_prompts_per_step=dp,
            grpo_group_size=2,
        )
        tokenizer = MockTokenizer()
        # Token 0's logit exceeds the others by weight + offset: 0 under the policy (uniform
        # probabilities), log(VOCAB + 1) under the reference (the others at half of uniform).
        policy = {"weight": 1.0, "offset": -1.0}
        model = StatefulMockModel(**policy).cuda()
        ref_state_dict = {"weight": torch.tensor(0.0), "offset": torch.tensor(math.log(VOCAB + 1))}
        tokens = torch.zeros(BATCH, SEQ, dtype=torch.long, device="cuda")
        policy_output = model(tokens, None, None)
        model.load_state_dict = MagicMock(wraps=model.load_state_dict)

        def rollout():
            return make_token_rollout(
                [[1, 2, 3, tokenizer.eod]], [[-0.1, -0.2, -0.3]], [[False, True, True, True]]
            )

        rollouts = [[rollout(), rollout()] for _ in range(dp)]
        data_iter, _, _ = rl_utils.prepare_data_for_update(
            [model],
            ref_state_dict,
            rollouts,
            tokenizer,
            sequence_packing=False,
            is_correction=False,
            request_ledger=_ledger_for(*(r for g in rollouts for r in g)),
        )

        _, _, _, _, _, ref_logprobs, _ = next(data_iter)
        torch.testing.assert_close(ref_logprobs.exp(), torch.ones_like(ref_logprobs) / (2 * VOCAB))
        assert {k: v.item() for k, v in model.state_dict().items()} == policy
        assert torch.equal(model(tokens, None, None), policy_output)
        # The restoring load is the last one, and the only place the snapshot is visible.
        snapshot = model.load_state_dict.call_args.args[0]
        assert {v.device for v in snapshot.values()} == {model.weight.device}

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    @pytest.mark.parametrize("recompute_module", ["moe", "layernorm"])
    def test_prepare_data_for_update_restores_moe_recompute(
        self, initialize_model_parallel, recompute_module
    ):
        """A MoE layer built with the engine's local CUDA graphs does not checkpoint itself.
        Preparing the update switches the graphs off and restores a selective "moe"
        recomputation: the trainer's eager pass checkpoints the layer and an eval pass does not.
        A layer that recomputes another module is never checkpointed."""
        world_size, dp, tp, pp = initialize_model_parallel
        self.create_test_args(
            micro_batch_size=2,
            seq_length=4,
            curr_iteration=1,
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            global_batch_size=dp * 2,
            grpo_prompts_per_step=dp,
            grpo_group_size=2,
            cuda_graph_impl="local",
        )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_grouped_gemm=False,
            add_bias_linear=False,
            hidden_dropout=0.0,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            cuda_graph_impl="local",
            recompute_granularity="selective",
            recompute_modules=[recompute_module],
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=2, moe_grouped_gemm=False)
        moe_layer = spec.submodules.mlp(config).cuda()
        assert not moe_layer.moe_layer_recompute

        tokenizer = MockTokenizer()
        model = MockModel()
        # As under a lower-precision wrapper: MockModel cannot register a submodule itself.
        model.module = SimpleNamespace(module=moe_layer)
        rollouts = [
            [
                make_token_rollout(
                    [[1, 2, 3, tokenizer.eod]], [[-0.1, -0.2, -0.3]], [[False, True, True, True]]
                )
                for _ in range(2)
            ]
            for _ in range(dp)
        ]
        rl_utils.prepare_data_for_update(
            [model],
            {},
            rollouts,
            tokenizer,
            sequence_packing=False,
            is_correction=False,
            request_ledger=_ledger_for(*(r for g in rollouts for r in g)),
        )

        hidden = torch.randn(SEQ, BATCH, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        with patch(
            "megatron.core.transformer.moe.moe_layer.precision_aware_checkpoint"
        ) as checkpoint:
            moe_layer.train()(hidden)
            assert checkpoint.called is (recompute_module == "moe")
            checkpoint.reset_mock()
            moe_layer.eval()(hidden)
            checkpoint.assert_not_called()

    def test_prepare_trajectories(self):
        """Every row kind becomes one padded training row in a single batch: a single-turn
        rollout (one contiguous generated region), a multi-turn rollout collapsed to its final
        sequence (multi-region mask with a gap at the observation, per-turn logprobs
        concatenated), the per-turn fallback rows of a NON-prefix rollout (each trained on its own
        tokens/mask), and an inert PAD_ROW."""
        seq_length = 8
        self.create_test_args(rl_skip_bos_token=False, micro_batch_size=1, seq_length=seq_length)
        tokenizer = MockTokenizer()
        eod, pad = tokenizer.eod, tokenizer.pad

        # Single-turn rollout: one contiguous generated region.
        single = make_token_rollout(
            [[1, 2, 3, eod]],
            [[0.1, 0.2, 0.3]],
            [[False, True, True, True]],
            reward=3.14,
            problem_id="1",
        )
        # Multi-turn prefix chain: turn 0 generates [2, 3, eod]; an observation (token 5) is
        # appended; turn 1 generates [6, eod]. token_ids are cumulative, so this collapses to the
        # final sequence with TWO generated regions (a gap at the observation) and per-turn
        # logprobs concatenated.
        multi = make_token_rollout(
            [[1, 2, 3, eod], [1, 2, 3, eod, 5, 6, eod]],
            [[0.4, 0.5, 0.6], [0.7, 0.75]],
            [[False, True, True, True], [False, False, False, False, False, True, True]],
            reward=0.14,
            problem_id="2",
        )
        # Non-prefix rollout: turn 1 is not a prefix-extension of turn 0, so it is trained as
        # per-turn fallback rows (rollout, turn_idx) -- each on its own tokens/mask.
        non_prefix = make_token_rollout(
            [[1, 2, 3, eod], [7, 8, 9, eod]],
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[False, True, True, True], [False, True, True, True]],
            problem_id="3",
        )

        rows = [single, multi, (non_prefix, 0), (non_prefix, 1), rl_utils.PAD_ROW]
        trajs, genmask, inference_logprobs = rl_utils.prepare_trajectories(
            rows, tokenizer, seq_length, skip_bos_token=False
        )

        expected_trajs = torch.tensor(
            [
                [1, 2, 3, eod] + [pad] * 4,
                [1, 2, 3, eod, 5, 6, eod] + [pad] * 1,
                [1, 2, 3, eod] + [pad] * 4,
                [7, 8, 9, eod] + [pad] * 4,
                [pad] * 8,
            ],
            dtype=torch.long,
            device=trajs.device,
        )
        assert torch.equal(trajs, expected_trajs)

        expected_genmask = torch.tensor(
            [
                [False, True, True, True, False, False, False, False],
                # union of both turns' generated spans, with a gap at the observation (pos 4)
                [False, True, True, True, False, True, True, False],
                [False, True, True, True, False, False, False, False],
                [False, True, True, True, False, False, False, False],
                [False] * 8,  # inert PAD_ROW
            ],
            dtype=torch.bool,
            device=genmask.device,
        )
        assert torch.equal(genmask, expected_genmask)

        # Per-row list: unpadded tensor per real row, None for the pad row. (Packing-mode
        # densification happens at the call site via _pad_nonnull_with_zeros, tested separately.)
        expected_logprobs = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6, 0.7, 0.75],
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            None,
        ]
        assert len(inference_logprobs) == len(expected_logprobs)
        for got, exp in zip(inference_logprobs, expected_logprobs):
            if exp is None:
                assert got is None
            else:
                exp_t = torch.tensor(exp, dtype=torch.float32, device=got.device)
                torch.testing.assert_close(got, exp_t, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "trajectory, logprobs, generation_mask, collapsible",
        [
            pytest.param([[1, 2, 3]], [[0.1, 0.2]], [[False, True, True]], True, id="single_turn"),
            pytest.param(
                [[1, 2], [1, 2, 3, 4]],
                [[0.1], [0.2, 0.3]],
                [[False, True], [False, False, True, True]],
                True,
                id="prefix_chain",
            ),
            pytest.param(
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
                [[False, True, True, True], [False, True, True, True]],
                False,
                id="non_prefix",
            ),
            pytest.param(
                [[1, 2, 3], [1, 2]],
                [[0.1, 0.2], [0.1]],
                [[False, True, True], [False, True]],
                False,
                id="later_turn_shorter",
            ),
            pytest.param(
                [[1, 2], [1, 2, 3, 4]],
                [[0.1], [0.2]],
                [[False, True], [False, False, True, True]],
                True,
                id="final_turn_short_one_eod",
            ),
            pytest.param(
                [[1, 2], [1, 2, 3, 4]],
                [[0.1], [0.2, 0.3]],
                [[True, True], [False, False, True, True]],
                False,
                id="nonfinal_turn_short_one",
            ),
            pytest.param(
                [[1, 2], [1, 2, 3, 4]],
                [[0.1], [0.2]],
                [[False, True], [False, True, True, True]],
                False,
                id="final_turn_short_two",
            ),
            pytest.param(
                [[1, 2], [1, 2, 3, 4]],
                [[0.1], [0.2, 0.3]],
                [[False, True], [False, False, False, True]],
                False,
                id="extra_logprobs",
            ),
        ],
    )
    def test_is_collapsible_rollout(self, trajectory, logprobs, generation_mask, collapsible):
        """A rollout collapses to one combined row only when each turn's token_ids is an exact
        prefix of the next AND each turn's logprob count matches its generated-token count
        (the final turn may be short one: train-side-appended eod); otherwise it must fall
        back to one row per turn."""
        rollout = make_token_rollout(trajectory, logprobs, generation_mask)
        assert rl_utils._is_collapsible_rollout(rollout) is collapsible

    @pytest.mark.parametrize(
        "rewards, num_turns, expected",
        [
            pytest.param(
                [[-1, 1], [4, 4]],
                [[1, 1], [1, 1]],
                [-1.0, 1.0, 0.0, 0.0],
                id="normalized_and_zero_variance",
            ),
            pytest.param([[2, 2, 2]], [[1, 2, 3]], [0.0, 0.0, 0.0], id="all_equal"),
            pytest.param(
                [[0, 1, 0]], [[0, 1, 1]], [0.0, 1.0, -1.0], id="placeholder_masked_from_stats"
            ),
            pytest.param([[0, 0]], [[0, 0]], [0.0, 0.0], id="all_placeholder_group"),
        ],
    )
    def test_calculate_grpo_advantages(self, rewards, num_turns, expected):
        """One group-normalized advantage per rollout (independent of turn counts), flattened
        group-major; zero-turn placeholders are masked out of the group statistics and pinned
        to advantage 0.0, so their synthetic rewards manufacture no advantage."""
        advs = rl_utils.calculate_grpo_advantages(rewards, num_turns)
        torch.testing.assert_close(torch.tensor(advs), torch.tensor(expected), atol=3e-4, rtol=1e-5)

    def test_bounded_artifact_key(self):
        short = "env_rollout_table"
        assert rl_utils._bounded_artifact_key(short) == short
        long_key = "nemo_gym:" + "x" * 120 + "_staleness_hist"
        bounded = rl_utils._bounded_artifact_key(long_key)
        assert len(bounded) == 100
        assert bounded.startswith(long_key[:91])
        # Deterministic, and distinct keys stay distinct after bounding.
        assert bounded == rl_utils._bounded_artifact_key(long_key)
        assert bounded != rl_utils._bounded_artifact_key(long_key + "y")

    def test_advantage_shape_mismatch_raises(self):
        with pytest.raises(AssertionError, match="matching shape"):
            rl_utils.calculate_grpo_advantages([[1.0, 0.0]], [[1, 1, 1]])

    @pytest.mark.parametrize(
        "scenario, expected_turn_lens, expected_traj_lens, expected_num_turns",
        [
            pytest.param("single_turn_only", [[4, 3]], [[4, 3]], [[1, 1]], id="single_turn_only"),
            pytest.param(
                "multi_and_single", [[4, 3, 4]], [[7, 4]], [[2, 1]], id="multi_and_single"
            ),
        ],
    )
    def test_compute_group_stats(
        self, scenario, expected_turn_lens, expected_traj_lens, expected_num_turns
    ):
        """Length metrics: single-turn rollouts use the plain per-turn length, while a multi-turn
        TokenRollout re-encodes the prior conversation, so its per-turn lengths are reported
        incrementally and its trajectory length is the final conversation length (not the inflated
        overlap sum)."""
        tokenizer = MockTokenizer()
        eod = tokenizer.eod

        def single(traj, reward):
            return make_token_rollout(
                [traj], [[0.0]], [[False] * len(traj)], reward=reward, problem_id="s"
            )

        if scenario == "single_turn_only":
            group = [single([1, 2, 3, eod], 1.0), single([1, 2, eod], 0.0)]
            request_ledger = _ledger_for(*group)
        else:
            # Cumulative per-turn lengths 4 then 7 -> turn 1 adds 3 tokens; trajectory length is
            # the full conversation (7), not 4 + 7 = 11.
            multi = make_token_rollout(
                [[1, 2, 3, eod], [1, 2, 3, eod, 9, 8, eod]],
                [[0.1, 0.2], [0.3, 0.4]],
                [[False, False, True, True], [False, False, False, False, False, True, True]],
                problem_id="m",
            )
            group = [multi, single([1, 2, 3, eod], 0.0)]
            request_ledger = _ledger_for(*group)

        stats = rl_utils.compute_group_stats(
            [group], tokenizer, seq_len=8, request_ledger=request_ledger
        )
        assert stats.turn_lens == expected_turn_lens
        assert stats.traj_lens == expected_traj_lens
        assert stats.num_turns == expected_num_turns

    @pytest.mark.parametrize(
        "lengths, max_len, expected_shape",
        [
            pytest.param([2, 3, 4], 5, (3, 5), id="normal"),
            pytest.param([5, 5], 5, (2, 5), id="full_size"),
            pytest.param([None, 5], 5, (2, 5), id="some_nones"),
            # All-None (all-PAD rank): still a zero [num_rows, max_len] tensor, so every DP rank
            # produces the same shape and joins the sequence-packing all_gather.
            pytest.param([None, None, None], 42, (3, 42), id="all_nones"),
            pytest.param([5], 4, "larger length", id="too_long_raises"),
        ],
    )
    def test_pad_nonnull_with_zeros(self, lengths, max_len, expected_shape):
        data = [None if l is None else torch.zeros(l) for l in lengths]
        if isinstance(expected_shape, str):
            with pytest.raises(ValueError, match=expected_shape):
                rl_utils._pad_nonnull_with_zeros(data, max_len)
            return
        padded = rl_utils._pad_nonnull_with_zeros(data, max_len)
        assert padded.shape == expected_shape
        assert (padded == 0).all()  # zero inputs and zero-filled padding/None rows

    def test_align_unpacked_inference_logprobs(self):
        """Scatter positions: a generated token at position p lands at index p-1, hopping
        observation gaps; a short logprob list leaves trailing generated slots at old_logprobs
        (train-side eod); all-False (PAD) rows are untouched and never dereference their
        (None) list entry."""
        width = 7
        # Distinct value per cell so any wrong-position write breaks exact equality.
        old = -0.5 - 0.01 * torch.arange(4 * width, dtype=torch.float32).reshape(4, width)
        # Masks are seq_length (width + 1) wide, as in the pipeline: exercises the stats clip.
        masks = torch.tensor(
            [
                [False, True, True, False, True, True, False, False],  # multi-region, gap at 3
                [False, True, True, True, False, False, False, False],  # contiguous, 3 gen slots
                [True, True, False, False, False, False, False, False],  # gen at 0: target -1
                [False] * 8,  # PAD row
            ]
        )
        logprobs = [
            torch.tensor([-0.11, -0.12, -0.21, -0.22]),  # two turns' logprobs, concatenated
            torch.tensor([-0.31, -0.32]),  # one short: the eod slot keeps old_logprobs
            torch.tensor([-0.41, -0.42]),  # first pairs with the dropped target -1
            None,  # PAD: must not be touched
        ]
        expected = old.clone()
        expected[0, [0, 1, 3, 4]] = torch.tensor([-0.11, -0.12, -0.21, -0.22])
        expected[1, [0, 1]] = torch.tensor([-0.31, -0.32])  # index 2 keeps old (ratio 1)
        expected[2, 0] = -0.42

        aligned = rl_utils.align_unpacked_inference_logprobs(
            logprobs, old, masks, SimpleNamespace()
        )
        torch.testing.assert_close(aligned, expected, rtol=0, atol=0)

    def test_grad_buffer_offload_deregistration_failure_preserves_storage(self):
        buffers = [
            MagicMock(nccl_mem_pool=object(), nccl_grad_pool_is_separate=True) for _ in range(3)
        ]
        pools = [buffer.nccl_mem_pool for buffer in buffers]
        error = RuntimeError("second pool deregistration failed")
        buffers[1].deregister_grad_pool_for_offload.side_effect = error
        model = SimpleNamespace(buffers=buffers[:1], expert_parallel_buffers=buffers[1:])

        with pytest.raises(RuntimeError, match="second pool deregistration failed") as exc_info:
            DistributedDataParallel.offload_grad_buffers(
                model, synchronize=False, empty_cache=False
            )

        assert exc_info.value is error
        assert any("abort this run and do not retry" in note for note in error.__notes__)
        buffers[0].deregister_grad_pool_for_offload.assert_called_once_with()
        buffers[1].deregister_grad_pool_for_offload.assert_called_once_with()
        buffers[2].deregister_grad_pool_for_offload.assert_not_called()
        for buffer, pool in zip(buffers, pools):
            buffer.offload_to_cpu.assert_not_called()
            buffer.release_offloaded_grad_pool.assert_not_called()
            assert buffer.nccl_mem_pool is pool

    @pytest.mark.parametrize(
        "initialize_model_parallel,nccl_ub,grad_buffer_offload,registration_failure",
        [
            *[
                pytest.param((tp, pp), False, True, None, id=f"ordinary-tp{tp}-pp{pp}")
                for tp, pp in itertools.product([1, 2], [1, 2])
                if tp * pp <= Utils.world_size
            ],
            pytest.param((1, 1), True, True, None, id="nccl-ub-offload-layout"),
            pytest.param(
                (1, 1), True, True, "gradient", id="nccl-ub-gradient-registration-failure"
            ),
            pytest.param(
                (1, 1),
                True,
                True,
                "gradient-cleanup",
                id="nccl-ub-gradient-registration-cleanup-failure",
            ),
            pytest.param(
                (1, 1), True, True, "parameter", id="nccl-ub-parameter-registration-failure"
            ),
            pytest.param((1, 1), True, False, None, id="nccl-ub-shared-pool-rejected"),
        ],
        indirect=["initialize_model_parallel"],
    )
    def test_grad_buffer_offload(
        self, initialize_model_parallel, nccl_ub, grad_buffer_offload, registration_failure
    ):
        """Test that grad buffer offload/restore correctly frees and restores GPU memory."""
        world_size, dp, tp, pp = initialize_model_parallel
        self.create_test_args(tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp)

        model_parallel_cuda_manual_seed(123)

        # Create a realistic GPTModel as used in RL training
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True
        )
        gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=256,
            max_sequence_length=32,
        ).cuda()

        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            use_distributed_optimizer=True,
            overlap_grad_reduce=False,
            bucket_size=None,  # Single bucket for simplicity
            nccl_ub=nccl_ub,
            grad_buffer_offload=grad_buffer_offload,
        )

        if registration_failure is not None:
            registration_error = RuntimeError(
                f"initial {registration_failure.split('-')[0]} registration failed"
            )
            register_side_effect = (
                [None, registration_error]
                if registration_failure == "parameter"
                else registration_error
            )
            deregister_side_effect = (
                RuntimeError("registration cleanup failed")
                if registration_failure == "gradient-cleanup"
                else None
            )
            with (
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.register_mem_pool",
                    side_effect=register_side_effect,
                ) as register_mock,
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.deregister_mem_pool",
                    side_effect=deregister_side_effect,
                ) as deregister_mock,
            ):
                with pytest.raises(RuntimeError, match=str(registration_error)) as exc_info:
                    DistributedDataParallel(
                        transformer_config, ddp_config=ddp_config, module=gpt_model
                    )
                assert exc_info.value is registration_error
                assert "Failed to register NCCL memory pool." in exc_info.value.__notes__
            if registration_failure == "parameter":
                assert register_mock.call_count == 2
                failed_param_pool = register_mock.call_args_list[1].args[0]
                registered_grad_pool = register_mock.call_args_list[0].args[0]
                assert deregister_mock.call_args_list == [
                    call(failed_param_pool, register_mock.call_args_list[1].args[1]),
                    call(registered_grad_pool, register_mock.call_args_list[0].args[1]),
                ]
            else:
                assert register_mock.call_count == 1
                deregister_mock.assert_called_once_with(
                    register_mock.call_args.args[0], register_mock.call_args.args[1]
                )
            return

        ddp_model = DistributedDataParallel(
            transformer_config, ddp_config=ddp_config, module=gpt_model
        )

        all_buffers = ddp_model.buffers + ddp_model.expert_parallel_buffers

        # Verify initial storage is allocated
        initial_sizes = [buf.grad_data.storage().size() for buf in all_buffers]
        assert all(size > 0 for size in initial_sizes), "Expected non-zero initial storage"
        initial_grad_pool_ids = [
            buf.nccl_mem_pool.id if buf.nccl_mem_pool is not None else None for buf in all_buffers
        ]
        initial_param_pool_ids = [
            buf.param_nccl_mem_pool.id if buf.param_nccl_mem_pool is not None else None
            for buf in all_buffers
        ]

        if nccl_ub and not grad_buffer_offload:
            with pytest.raises(RuntimeError, match="requires a separate NCCL gradient pool"):
                ddp_model.offload_grad_buffers()
            assert [buf.grad_data.storage().size() for buf in all_buffers] == initial_sizes
            for buf in all_buffers:
                buf.deregister_nccl_mem_pools()
            return

        # Offload grad buffers to CPU
        ddp_model.offload_grad_buffers()

        # Verify storage is released
        for buf in all_buffers:
            assert buf.grad_data.storage().size() == 0, "Expected zero storage after offload"
        if nccl_ub:
            assert all(buf.nccl_mem_pool is None for buf in all_buffers)
            assert [buf.param_nccl_mem_pool.id for buf in all_buffers] == initial_param_pool_ids

            restore_error = torch.cuda.OutOfMemoryError("registration failed")
            with (
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.register_mem_pool",
                    side_effect=restore_error,
                ) as register_mock,
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.deregister_mem_pool"
                ) as deregister_mock,
            ):
                with pytest.raises(
                    torch.cuda.OutOfMemoryError, match="registration failed"
                ) as exc_info:
                    ddp_model.restore_grad_buffers()
                assert exc_info.value is restore_error
                assert "Failed to register NCCL memory pool." in exc_info.value.__notes__
                assert (
                    "Failed to reload gradient buffer into NCCL memory pool."
                    in exc_info.value.__notes__
                )
            deregister_mock.assert_called_once_with(
                register_mock.call_args.args[0], register_mock.call_args.args[1]
            )
            assert all(buf.grad_data.storage().size() == 0 for buf in all_buffers)
            assert all(buf.nccl_mem_pool is None for buf in all_buffers)

            with (
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.register_mem_pool",
                    side_effect=RuntimeError("original registration failed"),
                ),
                patch(
                    "megatron.core.distributed.param_and_grad_buffer.nccl_allocator.deregister_mem_pool",
                    side_effect=RuntimeError("registration cleanup failed"),
                ),
            ):
                with pytest.raises(RuntimeError, match="original registration failed"):
                    ddp_model.restore_grad_buffers()
            assert all(buf.grad_data.storage().size() == 0 for buf in all_buffers)
            assert all(buf.nccl_mem_pool is None for buf in all_buffers)

        # Restore grad buffers to GPU
        ddp_model.restore_grad_buffers()

        # Verify storage is restored
        restored_sizes = [buf.grad_data.storage().size() for buf in all_buffers]
        assert (
            initial_sizes == restored_sizes
        ), f"Expected restored sizes {restored_sizes} to match initial {initial_sizes}"
        if nccl_ub:
            assert all(
                buf.nccl_mem_pool.id != initial_id
                for buf, initial_id in zip(all_buffers, initial_grad_pool_ids)
            )
            assert [buf.param_nccl_mem_pool.id for buf in all_buffers] == initial_param_pool_ids
            for buf in all_buffers:
                grad_ptr = buf.grad_data.data_ptr()
                grad_bytes = buf.grad_data.untyped_storage().nbytes()
                pool_ranges = [
                    (
                        (segment["address"], segment["total_size"])
                        if isinstance(segment, dict)
                        else (segment.address, segment.total_size)
                    )
                    for segment in buf.nccl_mem_pool.snapshot()
                ]
                assert any(
                    begin <= grad_ptr and grad_ptr + grad_bytes <= begin + size
                    for begin, size in pool_ranges
                )

        # Exercise the real DDP collective path after restore, not only allocator metadata.
        for buf in all_buffers:
            rank = torch.distributed.get_rank(group=buf.data_parallel_group)
            buf.grad_data.fill_(rank + 1)
        ddp_model.finish_grad_sync()
        for buf in all_buffers:
            rank = torch.distributed.get_rank(group=buf.data_parallel_group)
            world_size = torch.distributed.get_world_size(group=buf.data_parallel_group)
            shard_size = buf.grad_data.numel() // world_size
            local_shard = buf.grad_data.narrow(0, rank * shard_size, shard_size)
            expected = torch.full_like(local_shard, (world_size + 1) / 2)
            torch.testing.assert_close(local_shard, expected, rtol=0, atol=0)

        if nccl_ub:
            for buf in all_buffers:
                buf.deregister_nccl_mem_pools()

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((tp, pp), id=f"tp{tp}-pp{pp}")
            for tp, pp in itertools.product([1, 2], [1, 2])
            if tp * pp <= Utils.world_size
        ],
        indirect=["initialize_model_parallel"],
    )
    def test_optimizer_offload(self, initialize_model_parallel):
        """Test that optimizer offload_to_cpu/restore_from_cpu correctly moves state to/from CPU."""
        world_size, dp, tp, pp = initialize_model_parallel
        self.create_test_args(tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp)
        model_parallel_cuda_manual_seed(123)

        # Create a realistic GPTModel as used in RL training
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True
        )
        gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=256,
            max_sequence_length=32,
        ).cuda()

        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            use_distributed_optimizer=True,
            overlap_grad_reduce=False,
            bucket_size=None,  # Single bucket for simplicity
        )

        ddp_model = DistributedDataParallel(
            transformer_config, ddp_config=ddp_config, module=gpt_model
        )

        # Create optimizer
        optimizer_config = OptimizerConfig(
            optimizer='adam', bf16=True, use_distributed_optimizer=True
        )
        optimizer = get_megatron_optimizer(
            optimizer_config,
            [ddp_model],
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        # Manually initialize optimizer state (simulating what happens after first step)
        # This avoids needing to run a full forward/backward/step cycle
        for opt in optimizer.chained_optimizers:
            if hasattr(opt, 'optimizer') and opt.optimizer is not None:
                for group in opt.optimizer.param_groups:
                    for p in group['params']:
                        if len(opt.optimizer.state[p]) == 0:
                            # Initialize Adam state (exp_avg and exp_avg_sq) on GPU
                            opt.optimizer.state[p]['exp_avg'] = torch.rand_like(p.data)
                            opt.optimizer.state[p]['exp_avg_sq'] = torch.rand_like(p.data)
                            opt.optimizer.state[p]['step'] = torch.tensor(1)

        # Helper to check if optimizer state tensors are on GPU or CPU
        def get_optimizer_state_devices():
            devices = set()
            for opt in optimizer.chained_optimizers:
                if hasattr(opt, 'optimizer') and opt.optimizer is not None:
                    for state_dict in opt.optimizer.state.values():
                        for v in state_dict.values():
                            if isinstance(v, torch.Tensor):
                                devices.add(str(v.device))
            return devices

        # Verify optimizer state is initially on GPU
        initial_devices = get_optimizer_state_devices()
        assert any(
            'cuda' in d for d in initial_devices
        ), f"Expected optimizer state on GPU initially, got devices: {initial_devices}"

        # Record GPU memory before offload
        torch.cuda.synchronize()
        memory_before_offload = torch.cuda.memory_allocated()

        # Offload optimizer state to CPU
        optimizer.offload_to_cpu()

        # Verify GPU memory decreased (optimizer state should be freed)
        torch.cuda.synchronize()
        memory_after_offload = torch.cuda.memory_allocated()
        assert memory_after_offload < memory_before_offload, (
            f"Expected GPU memory to decrease after offload. "
            f"Before: {memory_before_offload}, After: {memory_after_offload}"
        )

        # Verify optimizer state is now on CPU
        offloaded_devices = get_optimizer_state_devices()
        assert all(
            'cpu' in d for d in offloaded_devices
        ), f"Expected all optimizer state on CPU after offload, got devices: {offloaded_devices}"

        # Restore optimizer state to GPU
        optimizer.restore_from_cpu()

        # Verify optimizer state is back on GPU
        restored_devices = get_optimizer_state_devices()
        assert any(
            'cuda' in d for d in restored_devices
        ), f"Expected optimizer state on GPU after restore, got devices: {restored_devices}"

        # Verify GPU memory increased after restore (optimizer state reallocated)
        torch.cuda.synchronize()
        memory_after_restore = torch.cuda.memory_allocated()
        assert memory_after_restore > memory_after_offload, (
            f"Expected GPU memory to increase after restore. "
            f"After offload: {memory_after_offload}, After restore: {memory_after_restore}"
        )

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((tp, pp), id=f"tp{tp}-pp{pp}")
            for tp, pp in itertools.product([1, 2, 4], [1, 2])
            if tp * pp <= Utils.world_size
        ],
        indirect=["initialize_model_parallel"],
    )
    def test_gpt_logprobs(self, initialize_model_parallel):
        """Test get logprobs on an actual model, not on a mocked one.

        This can be useful for quick benchmarking/analyzing regressions too.
        """

        world_size, dp, tp, pp = initialize_model_parallel
        micro_batch_size = 1
        self.create_test_args(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            bf16=True,
            micro_batch_size=micro_batch_size,
        )
        model_parallel_cuda_manual_seed(123)

        transformer_config = TransformerConfig(
            num_layers=10,
            hidden_size=128,
            num_attention_heads=16,
            use_cpu_initialization=True,
            embedding_init_method_std=1.0,
            bf16=True,
            pipeline_dtype=torch.bfloat16,  # Without this, pp!=1 runs will fail.
        )
        vocab_size = 10_000
        pp_group = ProcessGroupCollection.use_mpu_process_groups().pp
        gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=vocab_size,
            max_sequence_length=4192,
            pre_process=is_pp_first_stage(pp_group),
            post_process=is_pp_last_stage(pp_group),
        ).cuda()
        sequence_length = gpt_model.max_sequence_length

        gpt_model = Float16Module(gpt_model.config, gpt_model)

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()

        with torch.no_grad():
            logprobs = rl_utils.compute_logprobs_batch(
                model=gpt_model,
                data_loader=[(input_ids, position_ids)],
                forward_backward_func=get_forward_backward_func(pp_size=pp),
                packing_context=None,
                trajs_batch_size=micro_batch_size,
                seq_length=sequence_length,
                logprobs_batch_size=micro_batch_size,
                dtype=torch.bfloat16,
                pp_group=gpt_model.pg_collection.pp,
                is_correction=False,
                collect_non_loss_data=True,
            )
        if is_pp_last_stage(pp_group):
            assert logprobs.shape == (micro_batch_size, sequence_length - 1)

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((1, 1), id="tp1-pp1"),
            pytest.param((2, 1), id="tp2-pp1"),
            pytest.param((1, 2), id="tp1-pp2"),
            pytest.param((1, 1, 2), id="tp1-pp1-cp2"),
        ],
        indirect=["initialize_model_parallel"],
    )
    def test_get_logprobs_cuda_graphs(self, initialize_model_parallel):
        """Training CUDA graphs recorded and reused through get_logprobs.

        The training-style pass goes through get_logprobs exactly like train_rl.py's
        forward_step, so the recorded runners see the shapes production sees — under CP
        that is the seq // cp local scatter and the explicit pad_between_seqs flag, and
        capture includes TE's ring-P2P context-parallel attention. The reference-logprobs
        pass must then replay those graphs without recording new runners.
        """
        world_size, dp, tp, pp = initialize_model_parallel
        cp = world_size // (dp * tp * pp)
        self.create_test_args(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=cp,
            rl_training_cuda_graphs=True,
            cuda_graph_impl="local",
            bf16=True,
            rl_sequence_packing_max_sequences_per_bin=4,
        )

        # Create a model with training CUDA graphs enabled
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=cp,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            bf16=True,
            pipeline_dtype=torch.bfloat16,
        )
        model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=256,
            max_sequence_length=32,
        ).cuda()

        # Wrap in Float16Module so it accepts fp32_output argument from get_logprobs
        wrapped_model = Float16Module(transformer_config, model)
        # Cudagraph backward capture assumes the model has DDP so create main_grads for params
        for param in wrapped_model.parameters():
            param.main_grad = torch.zeros_like(param)

        # batch_size=1 required for thd format with sequence packing; seq_length divisible
        # by 2 * cp, as TE's THD partitioning requires.
        batch_size = 1
        seq_length = 32
        tokens = torch.randint(0, 256, (batch_size, seq_length), dtype=torch.long).cuda()
        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1).cuda()

        # Training-style forward pass: like train_rl.py's forward_step it goes through
        # get_logprobs (which scatters to seq // cp under CP), recording the runners.
        output = rl_utils.get_logprobs(
            wrapped_model, tokens, position_ids=position_ids, no_grad=False, sequence_packing=True
        )

        # Run backward to reset runner status from BWD_READY back to FWD_READY
        output.sum().backward()

        # Collect all CudaGraphManager instances and their runners
        cudagraph_managers = []
        for module in wrapped_model.modules():
            if hasattr(module, 'cudagraph_manager') and module.cudagraph_manager is not None:
                cudagraph_managers.append(module.cudagraph_manager)
        assert cudagraph_managers, "Expected CUDA graph managers on the transformer layers"

        # Record runner count before creating graphs
        runners_before = {id(mgr): len(mgr.cudagraph_runners) for mgr in cudagraph_managers}

        create_cudagraphs()

        # Verify that each runner has a fwd_graph created
        for mgr in cudagraph_managers:
            for runner in mgr.cudagraph_runners:
                assert runner.fwd_graph is not None, (
                    "Expected runner to have fwd_graph created after create_cudagraphs(), "
                    "but fwd_graph is None"
                )

        # Now test `get_logprobs`; this should reuse the existing CUDA graphs
        # We do not pass packed_seq_params; it should be created within `get_logprobs`
        logprobs = rl_utils.get_logprobs(
            wrapped_model, tokens, position_ids=position_ids, sequence_packing=True
        )

        # Verify that no new runners were created and graph was reused
        runners_after = {id(mgr): len(mgr.cudagraph_runners) for mgr in cudagraph_managers}
        for mgr_id, count_before in runners_before.items():
            count_after = runners_after[mgr_id]
            assert count_after == count_before, (
                f"Expected runner count to remain {count_before} after `get_logprobs`, "
                f"but got {count_after}. `get_logprobs` should not create new runners."
            )

        # Verify outputs are valid; only the last pipeline stage returns logprobs.
        assert output is not None, "Training forward pass should return valid output"
        if is_pp_last_stage(model.pg_collection.pp):
            assert logprobs.shape == (batch_size, seq_length - 1)
        else:
            assert logprobs is not None, "get_logprobs should return valid output"

    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((1, 1), id="tp1-pp1")],
        indirect=["initialize_model_parallel"],
    )
    @pytest.mark.parametrize(
        "inject_placeholders", [False, True], ids=["clean", "with_placeholders"]
    )
    def test_prep_wandb_metrics(self, initialize_model_parallel, inject_placeholders):
        # This tests the computation and makes us fail noisily if
        # inputs assumptions are changed, e.g. we expect rewards to come in groups (list[list[int]]).
        traj_lens = [[3, 3], [1, 2]]
        turn_lens = [[1, 2, 1, 1, 1], [1, 2]]
        rewards = [[1, 1], [-1, 2]]
        num_turns = [[42, 2], [10, 8]]
        advantages = [0, 1]
        # Per-rollout (epoch, token_count) segments, grouped by group then rollout
        seg = rl_utils.EpochSegment
        policy_epoch_segments = [
            [[seg(4, 1), seg(5, 2)], [seg(2, 2), seg(3, 1)]],
            [[seg(5, 1)], [seg(0, 3), seg(1, 1)]],
        ]
        kv_cache_epoch_segments = [
            [[seg(4, 2), seg(5, 1)], [seg(3, 1), seg(4, 2)]],
            [[seg(5, 1)], [seg(1, 2), seg(2, 2)]],
        ]
        # Per-turn max epoch stamps (when each turn completed)
        completed_epochs = [[5, 3], [5, 1]]
        num_evictions = [[0, 1], [0, 0]]
        # "env/timeout" sits outside KNOWN_ROLLOUT_STATUSES and needs key sanitization.
        rollout_statuses = [["graded", "ok"], ["env/timeout", "ok"]]
        failure_reasons = [[None, None], [None, None]]
        current_iteration = 6
        if inject_placeholders:
            for lst, sentinel in (
                (traj_lens, 0),
                (rewards, 0.0),
                (num_turns, 0),
                (num_evictions, 0),
            ):
                for group in lst:
                    group.append(sentinel)
                lst.append([sentinel, sentinel])  # the fully failed extra group
            for lst in (policy_epoch_segments, kv_cache_epoch_segments):
                for group in lst:
                    # Placeholders pop no ledger records, so their epoch rows are empty.
                    group.append([])
                lst.append([[], []])
            for group in rollout_statuses:
                group.append("placeholder")
            rollout_statuses.append(["placeholder", "placeholder"])
            for group in failure_reasons:
                group.append("http_500")
            failure_reasons.append(["http_500", "http_500"])
            # Placeholders contribute no turns, and compute_group_stats already
            # excludes them from completed_epochs; the failed group adds empty
            # inner lists, which the group-level stats must skip, not crash on.
            turn_lens.append([])
            completed_epochs.append([])
            # advantages stay [0, 1]: prep treats them as an opaque flat vector
            # (production pins placeholder entries to 0.0; alignment is not prep's concern).
        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            traj_lens,
            turn_lens,
            rewards,
            num_turns,
            advantages,
            policy_epoch_segments=policy_epoch_segments,
            kv_cache_epoch_segments=kv_cache_epoch_segments,
            completed_epochs=completed_epochs,
            num_evictions=num_evictions,
            current_iteration=current_iteration,
            rollout_statuses=rollout_statuses,
            failure_reasons=failure_reasons,
        )
        assert metrics["failed_rollouts/count"] == (4 if inject_placeholders else 0)
        assert metrics["failed_rollouts/ratio"] == (0.5 if inject_placeholders else 0.0)
        assert metrics["rollout/count"] == (8 if inject_placeholders else 4)
        assert metrics["rollout/placeholder_count"] == (4 if inject_placeholders else 0)
        assert metrics["rollout/placeholder_rate"] == (0.5 if inject_placeholders else 0.0)
        # Statuses in KNOWN_ROLLOUT_STATUSES always emit a series, zeros included...
        assert metrics["rollout/ok_count"] == 2
        assert metrics["rollout/ok_rate"] == (0.25 if inject_placeholders else 0.5)
        assert metrics["rollout/masked_count"] == 0
        assert metrics["rollout/masked_rate"] == 0.0
        assert metrics["rollout/graded_count"] == 1
        # ...and statuses beyond the vocabulary are still counted, under a
        # wandb-safe key.
        assert metrics["rollout/env_timeout_count"] == 1
        assert metrics["rollout/env_timeout_rate"] == (0.125 if inject_placeholders else 0.25)
        assert not any(k.startswith("rollout/failure_reason/") for k in metrics)
        assert "failure_reason_table" in metrics
        reason_table_calls = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns") == ["failure_reason", "count", "rate"]
        ]
        assert len(reason_table_calls) == 1
        expected_reason_rows = [["http_500", 4, 0.5]] if inject_placeholders else []
        assert reason_table_calls[0].kwargs["data"] == expected_reason_rows
        # The raw delivery aggregate keeps the placeholder zeros (mean of group
        # means becomes 1/3 instead of 0.75); the valid view masks them. The
        # pair diverging is the infrastructure-failure signature.
        assert np.isclose(metrics["mean_reward"], 1 / 3 if inject_placeholders else 0.75)
        assert metrics["valid_mean_reward"] == 0.75
        # Group means/stds mirror GRPO normalization: real rollouts only, 0.0
        # rows for all-placeholder groups.
        group_table_calls = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns") == ["group_means", "group_stds"]
        ]
        assert len(group_table_calls) == 1
        expected_group_rows = [[1.0, 0.0], [0.5, 1.5]]
        if inject_placeholders:
            expected_group_rows.append([0.0, 0.0])
        assert group_table_calls[0].kwargs["data"] == expected_group_rows
        assert metrics["mean_advantage"] == 0.5
        # The rollout table lists real rollouts only, in either case.
        rollout_table_calls = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns", [None])[:2] == ["reward", "traj_length"]
        ]
        assert len(rollout_table_calls) == 1
        rows = rollout_table_calls[0].kwargs["data"]
        assert [r[3] for r in rows] == [2, 4, 1, 6]  # policy_staleness column
        # policy_avg_staleness column is token-weighted: rollout 4 covers epochs
        # (0 x3 tokens, 1 x1 token) -> 6 - 1/4 = 5.75.
        assert rows[3][7] == 5.75
        assert metrics["nonzero_groups_ratio"] == 0.5
        assert metrics["max_traj_length"] == 3
        assert metrics["min_traj_length"] == 1
        assert metrics["mean_traj_length"] == 2.25
        assert metrics["mean_traj_length_std"] == 0.25
        assert metrics["max_turn_length"] == 2
        assert metrics["min_turn_length"] == 1
        assert metrics["mean_turn_length"] == 1.35
        assert np.isclose(metrics["mean_turn_length_std"], 0.45)
        assert metrics["mean_num_turns"] == 15.5
        assert metrics["max_num_turns"] == 42
        assert metrics["min_num_turns"] == 2
        # true_policy_staleness = [6-4, 6-2, 6-5, 6-0] = [2, 4, 1, 6] -> mean=3.25, max=6, min=1
        assert metrics["mean_policy_staleness"] == np.mean([2, 4, 1, 6])
        assert metrics["max_policy_staleness"] == 6
        assert metrics["min_policy_staleness"] == 1
        # true_kv_staleness = [6-4, 6-3, 6-5, 6-1] = [2, 3, 1, 5] -> mean=2.75, max=5, min=1
        assert metrics["mean_kv_cache_staleness"] == np.mean([2, 3, 1, 5])
        assert metrics["max_kv_cache_staleness"] == 5
        assert metrics["min_kv_cache_staleness"] == 1
        # last_token (max epoch per rollout): policy=[5, 3, 5, 1] -> staleness=[1, 3, 1, 5]
        assert metrics["mean_policy_last_token_staleness"] == np.mean([1, 3, 1, 5])
        assert metrics["max_policy_last_token_staleness"] == 5
        assert metrics["min_policy_last_token_staleness"] == 1
        # last_token (max epoch per rollout): kv=[5, 4, 5, 2] -> staleness=[1, 2, 1, 4]
        assert metrics["mean_kv_cache_last_token_staleness"] == np.mean([1, 2, 1, 4])
        assert metrics["max_kv_cache_last_token_staleness"] == 4
        assert metrics["min_kv_cache_last_token_staleness"] == 1
        assert metrics["total_eviction_count"] == 1
        assert metrics["max_num_evictions"] == 1
        # mean_completion_gap = mean([6-5, 6-3, 6-5, 6-1]) = mean([1, 3, 1, 5]) = 2.5
        assert metrics["mean_completion_gap"] == 2.5

        # Case where every episode has failed: the wave still reports the failure
        # counters (now status series + reason table) and skips the rollout tables.
        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            traj_lens=[],
            turn_lens=[],
            rewards=[],
            num_turns=[],
            advantages=[],
            policy_epoch_segments=[],
            kv_cache_epoch_segments=[],
            completed_epochs=[],
            num_evictions=[],
            current_iteration=6,
        )
        assert metrics['rollout/count'] == 0
        assert metrics['failed_rollouts/count'] == 0
        assert metrics['failed_rollouts/ratio'] == 0.0
        # Unstamped wave: the known-status series still emit, zeroed.
        assert metrics['rollout/placeholder_count'] == 0
        assert metrics['rollout/placeholder_rate'] == 0.0
        assert 'rollout_table' not in metrics and 'mean_reward' not in metrics
        assert [c.kwargs['data'] for c in writer.Table.call_args_list] == [[]]

        # All-placeholder wave: rewards exist (placeholders carry 0.0) but every
        # rollout is a zero-turn pad, so the masked stats have nothing to reduce
        # over; the guard must still report the failure counters.
        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            traj_lens=[[0, 0]],
            turn_lens=[[]],
            rewards=[[0.0, 0.0]],
            num_turns=[[0, 0]],
            advantages=[0.0, 0.0],
            policy_epoch_segments=[[[], []]],
            kv_cache_epoch_segments=[[[], []]],
            completed_epochs=[[]],
            num_evictions=[[0, 0]],
            current_iteration=6,
            rollout_statuses=[["placeholder", "placeholder"]],
            failure_reasons=[["http_500", None]],
        )
        assert metrics['rollout/count'] == 2
        assert metrics['failed_rollouts/count'] == 2
        assert metrics['failed_rollouts/ratio'] == 1.0
        assert metrics['rollout/placeholder_count'] == 2
        assert metrics['rollout/placeholder_rate'] == 1.0
        assert 'rollout_table' not in metrics and 'mean_reward' not in metrics
        reason_calls = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns") == ["failure_reason", "count", "rate"]
        ]
        assert len(reason_calls) == 1
        assert reason_calls[0].kwargs["data"] == [["http_500", 1, 0.5]]

    def test_compute_group_stats_excludes_placeholders_from_metric_fields(self):
        def real_rollout(tokens, problem_id):
            return TokenRollout(
                trajectory=[tokens],
                generation_mask=[[True] * len(tokens)],
                reward=1.0,
                logprobs=[[0.0] * len(tokens)],
                env_id="swe",
                problem_id=problem_id,
                completion_ids=_mint_cids(1),
            )

        def placeholder(rollout_status="ok", failure_reason=None):
            return TokenRollout(
                trajectory=[],
                generation_mask=[],
                reward=0.0,
                logprobs=[],
                env_id="swe",
                problem_id="placeholder",
                rollout_status=rollout_status,
                failure_reason=failure_reason,
            )

        eod = MockTokenizer().eod
        first = real_rollout([1, 2, eod], problem_id="p0")
        second = real_rollout([1, 2, 3, eod], problem_id="p0")
        rollouts = [
            [first, second, placeholder()],
            [
                placeholder(rollout_status="masked", failure_reason="judge_unparseable"),
                placeholder(failure_reason="http_500"),
                placeholder(),
            ],
        ]
        # Placeholders have no turns (and no completion ids): they pop no records.
        ledger = {
            first.completion_ids[0]: _ledger_record(5),
            second.completion_ids[0]: _ledger_record(6),
        }
        stats = rl_utils.compute_group_stats(
            rollouts, MockTokenizer(), seq_len=16, request_ledger=ledger
        )

        # Per-rollout lists keep the placeholder entries: alignment with rewards
        # and num_turns is what lets prep_wandb_metrics mask them downstream.
        # Placeholders join no records, so their epoch rows are empty.
        assert stats.num_turns == [[1, 1, 0], [0, 0, 0]]
        seg = rl_utils.EpochSegment
        assert stats.policy_epoch_segments == [[[seg(5, 3)], [seg(6, 4)], []], [[], [], []]]
        assert stats.traj_lens == [[3, 4, 0], [0, 0, 0]]
        # Per-turn lists exclude placeholders entirely: no sentinel epoch-0 stamp
        # in completed_epochs, no fake 0-length turn for all-placeholder groups.
        assert stats.completed_epochs == [[5, 6], []]
        assert stats.turn_lens == [[3, 4], []]
        # Rewards keep the placeholder zeros: the lists stay rectangular for
        # alignment; GRPO normalization masks them by num_turns downstream.
        assert stats.rewards == [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        # Which the advantages reflect: one entry per rollout, placeholders pinned to 0.0;
        # both real rollouts earned 1.0, so with the placeholders masked from the group
        # statistics there is no contrast left anywhere.
        assert stats.advantages == [0.0] * 6
        # Adapter stamps pass through; bare empties are inferred to 'placeholder'.
        assert stats.rollout_statuses == [
            ["ok", "ok", "placeholder"],
            ["masked", "placeholder", "placeholder"],
        ]
        assert stats.failure_reasons == [
            [None, None, None],
            ["judge_unparseable", "http_500", None],
        ]

        # End to end: the placeholder rows never reach the staleness metrics.
        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            stats.traj_lens,
            stats.turn_lens,
            stats.rewards,
            stats.num_turns,
            stats.advantages,
            policy_epoch_segments=stats.policy_epoch_segments,
            kv_cache_epoch_segments=stats.kv_cache_epoch_segments,
            completed_epochs=stats.completed_epochs,
            num_evictions=stats.num_evictions,
            current_iteration=7,
            rollout_statuses=stats.rollout_statuses,
            failure_reasons=stats.failure_reasons,
        )
        assert metrics["max_policy_staleness"] == 2  # 7 - 5, not a placeholder sentinel
        assert metrics["min_traj_length"] == 3
        assert metrics["min_num_turns"] == 1
        assert metrics["mean_completion_gap"] == np.mean([2, 1])
        assert metrics["failed_rollouts/count"] == 4
        assert np.isclose(metrics["failed_rollouts/ratio"], 4 / 6)
        # GRPO-facing reward views mask the placeholders; raw delivery keeps them.
        assert metrics["valid_mean_reward"] == 1.0
        assert np.isclose(metrics["mean_reward"], 1 / 3)
        group_rows = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns") == ["group_means", "group_stds"]
        ][0].kwargs["data"]
        assert group_rows == [[1.0, 0.0], [0.0, 0.0]]
        # The stamped taxonomy decomposes the structural zero-turn count.
        assert metrics["rollout/count"] == 6
        assert metrics["rollout/ok_count"] == 2
        assert metrics["rollout/placeholder_count"] == 3
        assert metrics["rollout/masked_count"] == 1
        assert metrics["rollout/graded_count"] == 0
        assert (
            metrics["rollout/placeholder_count"] + metrics["rollout/masked_count"]
            == metrics["failed_rollouts/count"]
        )
        reason_rows = [
            c
            for c in writer.Table.call_args_list
            if c.kwargs.get("columns") == ["failure_reason", "count", "rate"]
        ][0].kwargs["data"]
        assert reason_rows == [["http_500", 1, 1 / 6], ["judge_unparseable", 1, 1 / 6]]

    def test_request_ledger_join(self):
        """compute_group_stats joins finished-request records to rollouts by each
        turn's completion id: records pop exactly once (identical token content
        joins independently, text rollouts join nothing) and an unknown id is a
        hard error. Downstream, prep_wandb_metrics filters staleness/eviction
        telemetry to joined rollouts and emits none when nothing joined."""
        eod = MockTokenizer().eod

        def token_rollout(turns, masks, completion_ids=None):
            return TokenRollout(
                trajectory=turns,
                reward=1.0,
                generation_mask=masks,
                logprobs=[[0.1] * len(t) for t in turns],
                env_id='MEGAENV',
                completion_ids=_mint_cids(len(turns)) if completion_ids is None else completion_ids,
            )

        # Multi-turn: each turn's stream is the full conversation prefix plus that
        # turn's generation; the mask's False-prefix marks the prompt.
        multi_turn = token_rollout(
            [[1, 2, 3, eod], [1, 2, 3, eod, 4, 5, eod]],
            [[False, True, True, True], [False] * 5 + [True, True]],
        )
        # Identical sampled token content: distinct requests, distinct ids,
        # independent records.
        twin_a = token_rollout([[8, 9, eod]], [[False, True, True]])
        twin_b = token_rollout([[8, 9, eod]], [[False, True, True]])
        other = token_rollout([[4, 4, eod]], [[False, True, True]])
        # Text rollouts carry no token ids: they join nothing and need no records.
        # (Groups are kept the same size: the advantage calculation the stats now
        # run rejects ragged group shapes.)
        text = Rollout(trajectory=["hello"], reward=1.0, env_id='MEGAENV')
        text2 = Rollout(trajectory=["world"], reward=1.0, env_id='MEGAENV')

        ledger = {
            multi_turn.completion_ids[0]: _ledger_record(7, num_evictions=1),
            multi_turn.completion_ids[1]: _ledger_record(8),
            twin_a.completion_ids[0]: _ledger_record(5),
            twin_b.completion_ids[0]: _ledger_record(6),
            other.completion_ids[0]: _ledger_record(9),
        }
        rollouts = [
            RolloutGroup(rollouts=[multi_turn, twin_a, text]),
            RolloutGroup(rollouts=[twin_b, other, text2]),
        ]
        stats = rl_utils.compute_group_stats(rollouts, MockTokenizer(), 8, ledger)

        assert stats.policy_epoch_segments == [
            [[(7, 4), (8, 7)], [(5, 3)], []],
            [[(6, 3)], [(9, 3)], []],
        ]
        assert stats.kv_cache_epoch_segments == [
            [[(7, 4), (8, 7)], [(5, 3)], []],
            [[(6, 3)], [(9, 3)], []],
        ]
        assert stats.completed_epochs == [[7, 8, 5], [6, 9]]
        assert stats.num_evictions == [[1, 0, 0], [0, 0, 0]]
        assert not ledger  # all records consumed

        # An id matching no record raises KeyError at the join.
        unknown = token_rollout([[6, 6, eod]], [[False, True, True]])
        with pytest.raises(KeyError, match="cid-"):
            rl_utils.compute_group_stats([RolloutGroup(rollouts=[unknown])], MockTokenizer(), 8, {})

        # Text (non-token) rollouts join no finished-request records and yield
        # empty epoch rows; staleness/eviction telemetry filters them out while
        # keeping the rollout table row-aligned.
        seg = rl_utils.EpochSegment
        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            traj_lens=[[3, 7]],
            turn_lens=[[3, 7]],
            rewards=[[1.0, -1.0]],
            num_turns=[[1, 1]],
            advantages=[0.5],
            policy_epoch_segments=[[[seg(4, 1), seg(5, 1)], []]],
            kv_cache_epoch_segments=[[[seg(4, 1), seg(5, 1)], []]],
            completed_epochs=[[5]],
            num_evictions=[[2, 0]],
            current_iteration=6,
        )
        # Only the joined rollout counts: staleness [6-4], evictions [2].
        assert metrics["mean_policy_staleness"] == 2
        assert metrics["max_policy_staleness"] == 2
        assert metrics["total_eviction_count"] == 2
        assert metrics["max_num_evictions"] == 2
        rollout_table = next(
            c for c in writer.Table.call_args_list if "traj_length" in c.kwargs.get("columns", [])
        )
        (row,) = rollout_table.kwargs["data"]
        assert dict(zip(rollout_table.kwargs["columns"], row)) == {
            "reward": 1.0,
            "traj_length": 3,
            "num_evictions": 2,
            "policy_staleness": 2,
            "kv_staleness": 2,
            "policy_last_token_staleness": 1,
            "kv_last_token_staleness": 1,
            "policy_avg_staleness": 1.5,
            "kv_avg_staleness": 1.5,
            "policy_staleness_std": 0.5,
            "kv_staleness_std": 0.5,
            "rollout_status": 'ok',
        }

        # A window where nothing joined emits no staleness/eviction metrics at all.
        metrics = rl_utils.prep_wandb_metrics(
            MagicMock(),
            traj_lens=[[3]],
            turn_lens=[[3]],
            rewards=[[1.0]],
            num_turns=[[1]],
            advantages=[0.5],
            policy_epoch_segments=[[[]]],
            kv_cache_epoch_segments=[[[]]],
            completed_epochs=[[]],
            num_evictions=[[0]],
            current_iteration=6,
        )
        assert metrics["mean_reward"] == 1.0
        assert "mean_policy_staleness" not in metrics
        assert "total_eviction_count" not in metrics
        assert "rollout_table" not in metrics
        assert "per_token_table" not in metrics

    def test_epoch_segment_helpers(self):
        expand, merge = rl_utils.expand_epoch_segments, rl_utils.merge_epoch_segments
        seg, aligned = rl_utils.EpochSegment, rl_utils.AlignedEpochSegment
        # expand: boundaries -> (epoch, token_count). Multi-turn boundaries index
        # each turn's full CUMULATIVE sequence; boundary-less turns contribute nothing.
        assert expand([[(0, 3), (4, 4)]], [6]) == [seg(3, 4), seg(4, 2)]
        assert expand([[(0, 5)], [(0, 5), (4, 6)]], [4, 7]) == [seg(5, 4), seg(5, 4), seg(6, 3)]
        assert expand([[], [(0, 2)]], [3, 5]) == [seg(2, 5)]
        # Per-turn lists of mismatched lengths raise instead of silently dropping turns.
        with pytest.raises(ValueError):
            expand([[(0, 9)]], [])
        # merge: (policy, kv, token_count) runs aligned by token position, not an
        # index-wise zip of the two segment lists; a tail covered by only one
        # stream (disagreeing totals) is dropped rather than misattributed.
        assert list(merge([seg(10, 4)], [seg(9, 2), seg(8, 2)])) == [
            aligned(10, 9, 2),
            aligned(10, 8, 2),
        ]
        assert list(merge([seg(7, 3)], [seg(6, 1)])) == [aligned(7, 6, 1)]
        assert list(merge([], [seg(1, 2)])) == []

    def test_per_token_staleness_is_token_weighted(self):
        # One turn, 10 tokens: 9 at epoch 1 + 1 at epoch 5. Per-segment accounting
        # scores both halves equally; per-token, the stale run must dominate.
        eod = MockTokenizer().eod
        rollout = TokenRollout(
            trajectory=[[7] * 9 + [eod]],
            generation_mask=[[False] + [True] * 9],
            logprobs=[[0.0] * 10],
            reward=1.0,
            env_id="w",
            problem_id="p",
            completion_ids=_mint_cids(1),
        )
        ledger = {
            rollout.completion_ids[0]: FinishedRequestRecord(
                policy_epoch=[(0, 1), (9, 5)], kv_cache_epoch=[(0, 5)], num_evictions=0
            )
        }
        stats = rl_utils.compute_group_stats(
            [[rollout]], MockTokenizer(), seq_len=16, request_ledger=ledger
        )
        seg = rl_utils.EpochSegment
        assert stats.policy_epoch_segments == [[[seg(1, 9), seg(5, 1)]]]
        assert stats.kv_cache_epoch_segments == [[[seg(5, 10)]]]

        writer = MagicMock()
        metrics = rl_utils.prep_wandb_metrics(
            writer,
            stats.traj_lens,
            stats.turn_lens,
            stats.rewards,
            stats.num_turns,
            stats.advantages,
            policy_epoch_segments=stats.policy_epoch_segments,
            kv_cache_epoch_segments=stats.kv_cache_epoch_segments,
            completed_epochs=stats.completed_epochs,
            num_evictions=stats.num_evictions,
            current_iteration=6,
        )
        # First/last-token scalars: a segment's first/last epoch is its first/last token's.
        assert metrics["max_policy_staleness"] == 5  # 6 - 1
        assert metrics["min_policy_last_token_staleness"] == 1  # 6 - 5
        tables = [c.kwargs for c in writer.Table.call_args_list]
        # per_token_table rows are (rollout, policy, kv, token_count) runs merged
        # over positions; 'rollout' indexes rollout_table's rows.
        assert [t["data"] for t in tables if "token_count" in t.get("columns", [])] == [
            [(0, 5, 1, 9), (0, 1, 1, 1)]
        ]
        # rollout_table carries the within-rollout dispersion: token-weighted avg
        # 6 - (1*9 + 5*1)/10 = 4.6 and std sqrt((9*0.4^2 + 3.6^2)/10) = 1.2 for
        # policy; kv is a single epoch, so avg 1.0 and std 0.
        rollout_tbl = next(t for t in tables if "policy_staleness_std" in t.get("columns", []))
        (rollout_row,) = rollout_tbl["data"]
        row_by_col = dict(zip(rollout_tbl["columns"], rollout_row))
        assert row_by_col.pop("rollout_status") == 'ok'
        assert row_by_col == pytest.approx(
            {
                "reward": 1.0,
                "traj_length": 10,
                "num_evictions": 0,
                "policy_staleness": 5,
                "kv_staleness": 1,
                "policy_last_token_staleness": 1,
                "kv_last_token_staleness": 1,
                "policy_avg_staleness": 4.6,
                "kv_avg_staleness": 1.0,
                "policy_staleness_std": 1.2,
                "kv_staleness_std": 0.0,
            }
        )
        # Histogram feed = the same exact token-weighted per-rollout averages
        # (a per-segment mean would say 3.0 for policy).
        hists = [t["data"] for t in tables if t.get("columns") == ["staleness"]]
        assert [[4.6]] in hists and [[1.0]] in hists


def _ledger_record(epoch, num_evictions=0):
    return FinishedRequestRecord(
        policy_epoch=[(0, epoch)], kv_cache_epoch=[(0, epoch)], num_evictions=num_evictions
    )
