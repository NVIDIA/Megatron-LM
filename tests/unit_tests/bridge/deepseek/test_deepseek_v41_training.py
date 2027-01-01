# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The Bridge-local DeepSeek-V4.1 model in Megatron's config-driven training loop."""

import json
import math
from functools import partial

import pytest
import torch

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.deepseek.deepseek_v41.packed_step import packed_forward_step
from megatron.core import num_microbatches_calculator, rerun_state_machine
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, StaticBufferLoader
from megatron.core.optimizer.emerging_optimizers import HAVE_EMERGING_OPTIMIZERS
from megatron.core.tensor_parallel import random
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from megatron.training import global_vars
from megatron.training.api import pretrain
from megatron.training.callbacks import CallbackManager
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.datasets.varlen_dataset import MockVarlenDataset
from megatron.training.forward_steps.llm_step import forward_step
from tests.unit_tests.bridge.deepseek.test_deepseek_v41_conversion import (
    VOCAB,
    _cosine,
    _toy_checkpoint,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# Tokens per context-parallel rank: several sliding windows of the toy model.
TOKENS_PER_RANK = 32
# Parameters that stay in the model's dtype with FP8 weights, one per kind of layer. The indexer
# gets its gradient from the supervision loss alone.
TRAINED_PARTS = (
    "self_attention.linear_o_group_proj",
    "indexer.linear_weights_proj",
    "engram.embedding",
    "mlp.router",
)


def _dataset(tokens, **settings):
    return GPTDatasetConfig(
        random_seed=1234,
        sequence_length=tokens,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        **settings,
    )


def _train(tmp_path, monkeypatch, name, steps, configure, data, start_from=None):
    """Run ``steps`` optimizer steps of the toy model in Megatron's training loop.

    Args:
        tmp_path: Directory shared by the ranks.
        monkeypatch: Restores the training services this run replaces.
        name: Names the run's directory.
        steps: Optimizer steps.
        configure: Called with the run config and the tokens of a microbatch.
        data: Returns the ``DataConfig`` for that many tokens.
        start_from: Weights to start from instead of the model's own initialization.

    Returns:
        This rank's weights before training, its weights after, and the logged values of
        every step.
    """
    # Isolate training services from neighboring tests; monkeypatch restores them.
    for attribute in vars(global_vars):
        if attribute.startswith("_GLOBAL_"):
            monkeypatch.setattr(global_vars, attribute, None)
    monkeypatch.setattr(num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    # The schedule keeps the backward scale of the indexer loss in a class attribute.
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
    # A full-iteration CUDA graph reads its inputs from buffers kept on the class, and needs
    # the random-number tracker of its own run.
    monkeypatch.setattr(StaticBufferLoader, "static_buffers", {"training": [], "validation": []})
    monkeypatch.setattr(random, "_CUDA_RNG_STATE_TRACKER", None)
    monkeypatch.setattr(random, "_CUDA_RNG_STATE_TRACKER_INITIALIZED", False)
    Utils.initialize_distributed()
    world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
    cp_size = 2 if world_size % 2 == 0 else 1
    tokens = TOKENS_PER_RANK * cp_size

    with TempNamedDir(tmp_path / f"deepseek_v41_training_{name}") as directory:
        if rank == 0:
            _toy_checkpoint(directory)
        torch.distributed.barrier()
        cfg = _pretrain_common()
        cfg.model = AutoBridge.from_hf_pretrained(directory / "checkpoint").get_model_config()
        cfg.model.seq_length = tokens
        transformer = cfg.model.transformer
        transformer.context_parallel_size = cp_size
        transformer.linear_cp_layout = transformer.attention_cp_layout = "contiguous"
        transformer.calculate_per_token_loss = True
        transformer.dsa_indexer_loss_coeff = 0.1
        cfg.ddp.average_in_collective = False
        cfg.train.train_iters = steps
        cfg.train.micro_batch_size = 1
        cfg.train.global_batch_size = 2 * world_size // cp_size
        cfg.optimizer.lr = 1e-3
        cfg.optimizer.min_lr = 0.0
        cfg.scheduler.lr_warmup_iters = 0
        cfg.scheduler.lr_decay_iters = steps
        cfg.validation.eval_iters = 0
        cfg.logger.log_interval = 1
        cfg.logger.enable_one_logger = False
        cfg.logger.log_throughput = False
        cfg.logger.log_progress = False
        cfg.logger.tensorboard_dir = None
        cfg.checkpoint.save = cfg.checkpoint.load = None
        cfg.tokenizer.tokenizer_type = "NullTokenizer"
        cfg.tokenizer.vocab_size = VOCAB
        configure(cfg, tokens)
        cfg.data = data(tokens)

        callbacks = CallbackManager()
        initial, logged = {}, []

        def before_training(context):
            parameters = dict(context.model[0].named_parameters())
            if start_from is not None:
                with torch.no_grad():
                    for parameter_name, parameter in parameters.items():
                        parameter.copy_(start_from[parameter_name])
            initial.update((key, value.detach().clone()) for key, value in parameters.items())

        def after_step(context):
            assert not context.skipped_iter
            assert math.isfinite(context.grad_norm) and context.grad_norm > 0
            step = {key: value.item() for key, value in context.loss_dict.items()}
            step["captured"] = FullCudaGraphWrapper.cuda_graph["training"] is not None
            logged.append(step)

        callbacks.register("on_train_start", before_training)
        callbacks.register("on_train_step_end", after_step)
        try:
            step = (
                packed_forward_step
                if transformer.sequence_packing_scheduler
                and transformer.cuda_graph_impl == "full_iteration"
                else forward_step
            )
            pretrain(cfg, step, callbacks=callbacks)
            assert len(logged) == steps
            assert all(math.isfinite(step["lm loss"]) and step["lm loss"] > 0 for step in logged)
            trained = {
                key: value.detach().clone()
                for key, value in callbacks.callback_context.model[0].named_parameters()
            }
        finally:
            Utils.destroy_model_parallel()
    return initial, trained, logged


def _assert_parts_trained(initial, trained):
    for part in TRAINED_PARTS:
        names = [name for name in initial if part in name]
        assert names, part
        assert any(not torch.equal(initial[name], trained[name]) for name in names), part


@pytest.mark.parametrize(
    "setup",
    [
        "bf16",
        "bf16-recompute",
        pytest.param("mxfp8-weights", marks=pytest.mark.launch_on_gb200),
        pytest.param(
            "mxfp8-muon",
            marks=[
                pytest.mark.launch_on_gb200,
                pytest.mark.skipif(
                    not HAVE_EMERGING_OPTIMIZERS, reason="Muon needs emerging_optimizers"
                ),
            ],
        ),
    ],
)
def test_trains_on_scheduler_packed_documents(tmp_path_dist_ckpt, monkeypatch, setup):
    """Three optimizer steps on documents that the packing scheduler lays over the CP ranks.

    The loop wraps the model for data parallelism, feeds it the scheduler's contiguous slices
    and updates the weights: the Engram tables, and the indexer, which only its own supervision
    loss trains, included. ``bf16-recompute`` recomputes all layers in backward, in chunks
    whose last has no indexer. ``mxfp8-weights`` computes in MXFP8 on MXFP8 weights, which the
    data-parallel wrapper gathers as such. ``mxfp8-muon`` also updates the matrices with Muon
    in its compact layout, which reduces the gradients of all of them in one collective.
    """
    fp8_param = setup in ("mxfp8-weights", "mxfp8-muon")
    if fp8_param and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 needs a Blackwell GPU")

    def configure(cfg, tokens):
        transformer = cfg.model.transformer
        transformer.sequence_packing_scheduler = "dp_balanced"
        transformer.max_seqlen_per_dp_cp_rank = TOKENS_PER_RANK
        transformer.max_seq_length_per_sample = tokens
        if fp8_param:
            transformer.fp8, transformer.fp8_recipe, transformer.fp8_param = "e4m3", "mxfp8", True
            transformer.moe_router_padding_for_quantization = True
            cfg.ddp.fp8_param_gather = True
            cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag = True
        if setup == "mxfp8-muon":
            cfg.optimizer.optimizer = "muon"
            cfg.optimizer.muon_tp_mode = "duplicated"
            cfg.optimizer.layer_wise_param_layout = "compact"
            # BF16 gradient buffers, as in the recipes: a Muon matrix kept in FP32 would bring
            # a second precision into that collective.
            cfg.ddp.grad_reduce_in_fp32 = False
        if setup == "bf16-recompute":
            transformer.recompute_granularity = "full"
            transformer.recompute_method = "uniform"
            transformer.recompute_num_layers = 1

    def data(tokens):
        # Documents shorter than a microbatch: the scheduler packs several into one.
        documents = {
            "mode": "distribution",
            "type": "lognormal",
            "format": "thd",
            "min_seq_len": tokens // 4,
            "max_seq_len": tokens,
            "mean_seq_len": tokens // 2,
            "lognormal_sigma": 1.1,
        }
        return DataConfig(
            dataset=_dataset(tokens, varlen_mock_dataset_config_json=json.dumps(documents)),
            dataset_type=MockVarlenDataset,
            dataloader=DataloaderConfig(num_workers=0),
        )

    # The third step starts the parameter gathers of the second: none may be left pending.
    initial, trained, _ = _train(tmp_path_dist_ckpt, monkeypatch, setup, 3, configure, data)
    _assert_parts_trained(initial, trained)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("packed", [False, True])
def test_replays_training_steps_from_a_cuda_graph(tmp_path_dist_ckpt, monkeypatch, packed):
    """A full-iteration CUDA graph trains the model as the eager training loop does.

    The loop runs the first step eagerly, captures the second and replays it for the third
    and fourth, each on its own microbatches. A replay repeats the captured kernels and
    messages only: whatever a step read back from the device, or sized by its data, would
    stay as captured. The rows are split over context-parallel ranks, which fetch their
    halos, and the Engram tables over expert-parallel ranks, which exchange rows and row
    gradients.
    """
    steps = 4

    def configure(graph, cfg, tokens):
        transformer = cfg.model.transformer
        if torch.distributed.get_world_size() % 2 == 0:
            transformer.expert_model_parallel_size = 2
        # Megatron Core's token dispatcher sends messages of a fixed size, as a graph needs,
        # when every expert's input is padded to a capacity. (The megakernel, which the
        # recipe uses, is not in the test image.)
        transformer.moe_expert_capacity_factor = 2.0
        transformer.moe_pad_expert_input_to_capacity = True
        # As with the megakernel: the Engram tables add their row gradients to the gradient
        # buffers themselves.
        transformer.gradient_accumulation_fusion = True
        if packed:
            transformer.sequence_packing_scheduler = "dp_balanced"
            transformer.max_seqlen_per_dp_cp_rank = TOKENS_PER_RANK
            transformer.max_seq_length_per_sample = tokens
            if graph:
                transformer.cuda_graph_thd_max_packed_sequences = 2
        if graph:
            transformer.cuda_graph_impl = "full_iteration"
            transformer.cuda_graph_warmup_steps = 1
            # The graph replays the random streams of Transformer Engine's tracker.
            cfg.rng.te_rng_tracker = True

    def data(tokens):
        if packed:
            docs = dict(
                mode="distribution",
                type="lognormal",
                format="thd",
                min_seq_len=tokens // 2,
                max_seq_len=tokens // 2,
                mean_seq_len=tokens // 2,
                lognormal_sigma=1.1,
            )
            return DataConfig(
                dataset=_dataset(tokens, varlen_mock_dataset_config_json=json.dumps(docs)),
                dataset_type=MockVarlenDataset,
                dataloader=DataloaderConfig(num_workers=0),
            )
        return DataConfig(
            dataset=_dataset(tokens),
            dataset_type=MockGPTDataset,
            dataloader=DataloaderConfig(num_workers=0, dataloader_type="single"),
        )

    start, expected, eager = _train(
        tmp_path_dist_ckpt, monkeypatch, "eager", steps, partial(configure, False), data
    )
    initial, trained, replayed = _train(
        tmp_path_dist_ckpt,
        monkeypatch,
        "cuda_graph",
        steps,
        partial(configure, True),
        data,
        start_from=start,
    )
    assert [step["captured"] for step in replayed] == [False, True, True, True]
    assert not any(step["captured"] for step in eager)
    for step, (graph, plain) in enumerate(zip(replayed, eager)):
        assert graph["lm loss"] == pytest.approx(plain["lm loss"], rel=1e-3), step
    _assert_parts_trained(initial, trained)
    # The same rows of the tables and the same weights moved, the same way.
    for name in initial:
        if any(part in name for part in TRAINED_PARTS):
            moved, reference = trained[name] - initial[name], expected[name] - start[name]
            if reference.count_nonzero():
                assert _cosine(moved, reference) > 0.9, name
