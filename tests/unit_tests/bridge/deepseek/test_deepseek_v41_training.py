# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The Bridge-local DeepSeek-V4.1 model in Megatron's config-driven training loop."""

import json
import math

import pytest
import torch

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.core import num_microbatches_calculator, rerun_state_machine
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from megatron.training import global_vars
from megatron.training.api import pretrain
from megatron.training.callbacks import CallbackManager
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.datasets.varlen_dataset import MockVarlenDataset
from megatron.training.forward_steps.llm_step import forward_step
from tests.unit_tests.bridge.deepseek.test_deepseek_v41_conversion import VOCAB, _toy_checkpoint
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


@pytest.mark.parametrize(
    "setup",
    ["bf16", "bf16-recompute", pytest.param("mxfp8-weights", marks=pytest.mark.launch_on_gb200)],
)
def test_trains_on_scheduler_packed_documents(tmp_path_dist_ckpt, monkeypatch, setup):
    """Three optimizer steps on documents that the packing scheduler lays over the CP ranks.

    The loop wraps the model for data parallelism, feeds it the scheduler's contiguous slices
    and updates the weights: the Engram tables, and the indexer, which only its own supervision
    loss trains, included. ``bf16-recompute`` recomputes all layers in backward, in chunks
    whose last has no indexer. ``mxfp8-weights`` computes in MXFP8 on MXFP8 weights, which the
    data-parallel wrapper gathers as such.
    """
    fp8_param = setup == "mxfp8-weights"
    if fp8_param and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 needs a Blackwell GPU")
    # Isolate training services from neighboring tests; monkeypatch restores them.
    for name in vars(global_vars):
        if name.startswith("_GLOBAL_"):
            monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    # The schedule keeps the backward scale of the indexer loss in a class attribute.
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
    Utils.initialize_distributed()
    world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
    cp_size = 2 if world_size % 2 == 0 else 1
    tokens = TOKENS_PER_RANK * cp_size

    name = f"deepseek_v41_training_{setup}"
    with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
        if rank == 0:
            _toy_checkpoint(directory)
        torch.distributed.barrier()
        cfg = _pretrain_common()
        cfg.model = AutoBridge.from_hf_pretrained(directory / "checkpoint").get_model_config()
        cfg.model.seq_length = tokens
        transformer = cfg.model.transformer
        transformer.context_parallel_size = cp_size
        transformer.linear_cp_layout = transformer.attention_cp_layout = "contiguous"
        transformer.sequence_packing_scheduler = "dp_balanced"
        transformer.max_seqlen_per_dp_cp_rank = TOKENS_PER_RANK
        transformer.max_seq_length_per_sample = tokens
        transformer.calculate_per_token_loss = True
        transformer.dsa_indexer_loss_coeff = 0.1
        if fp8_param:
            transformer.fp8, transformer.fp8_recipe, transformer.fp8_param = "e4m3", "mxfp8", True
            transformer.moe_router_padding_for_quantization = True
            cfg.ddp.fp8_param_gather = True
            cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag = True
        if setup == "bf16-recompute":
            transformer.recompute_granularity = "full"
            transformer.recompute_method = "uniform"
            transformer.recompute_num_layers = 1
        cfg.ddp.average_in_collective = False
        # The third step starts the parameter gathers of the second: none may be left pending.
        cfg.train.train_iters = 3
        cfg.train.micro_batch_size = 1
        cfg.train.global_batch_size = 2 * world_size // cp_size
        cfg.optimizer.lr = 1e-3
        cfg.optimizer.min_lr = 0.0
        cfg.scheduler.lr_warmup_iters = 0
        cfg.scheduler.lr_decay_iters = 3
        cfg.validation.eval_iters = 0
        cfg.logger.log_interval = 1
        cfg.logger.enable_one_logger = False
        cfg.logger.log_throughput = False
        cfg.logger.log_progress = False
        cfg.logger.tensorboard_dir = None
        cfg.checkpoint.save = cfg.checkpoint.load = None
        cfg.data = DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=tokens,
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
                create_attention_mask=False,
                # Documents shorter than a microbatch: the scheduler packs several into one.
                varlen_mock_dataset_config_json=json.dumps(
                    {
                        "mode": "distribution",
                        "type": "lognormal",
                        "format": "thd",
                        "min_seq_len": tokens // 4,
                        "max_seq_len": tokens,
                        "mean_seq_len": tokens // 2,
                        "lognormal_sigma": 1.1,
                    }
                ),
            ),
            dataset_type=MockVarlenDataset,
            dataloader=DataloaderConfig(num_workers=0),
        )
        cfg.tokenizer.tokenizer_type = "NullTokenizer"
        cfg.tokenizer.vocab_size = VOCAB

        callbacks = CallbackManager()
        initial, losses = {}, []

        def before_training(context):
            initial.update(
                (name, parameter.detach().clone())
                for name, parameter in context.model[0].named_parameters()
                if any(part in name for part in TRAINED_PARTS)
            )

        def after_step(context):
            assert not context.skipped_iter
            assert math.isfinite(context.grad_norm) and context.grad_norm > 0
            losses.append({name: value.item() for name, value in context.loss_dict.items()})

        callbacks.register("on_train_start", before_training)
        callbacks.register("on_train_step_end", after_step)
        try:
            pretrain(cfg, forward_step, callbacks=callbacks)
            assert len(losses) == 3
            assert all(math.isfinite(step["lm loss"]) and step["lm loss"] > 0 for step in losses)
            trained = dict(callbacks.callback_context.model[0].named_parameters())
            for part in TRAINED_PARTS:
                names = [name for name in initial if part in name]
                assert names, part
                assert any(not torch.equal(initial[name], trained[name]) for name in names), part
        finally:
            Utils.destroy_model_parallel()
