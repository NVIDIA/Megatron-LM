# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real native teacher/student workflows, including async publication and validation."""

import copy
import json
import math

import pytest
import torch

from megatron.core import num_microbatches_calculator, rerun_state_machine
from megatron.core.datasets.gpt_dataset import (
    GPTDatasetConfig,
    MockGPTDataset,
    MockGPTLowLevelDataset,
)
from megatron.training import async_utils, global_vars
from megatron.training.api import pretrain
from megatron.training.callbacks import CallbackManager
from megatron.training.config import (
    DataConfig,
    DataloaderConfig,
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
    TokenizerConfig,
)
from megatron.training.distillation import runtime as v3_runtime
from megatron.training.forward_steps.llm_step import forward_step
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _reset_native_services(monkeypatch):
    """Start another real run after the previous API call drained its async worker."""
    v3_runtime.reset_runtime()
    if async_utils._async_calls_queue is not None:
        async_utils.reset_persistent_async_worker()
    for name in vars(global_vars):
        if name.startswith("_GLOBAL_"):
            monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    monkeypatch.setattr(async_utils, "_async_calls_queue", None)
    Utils.initialize_distributed()


def _tiny_config(template):
    cfg = copy.deepcopy(template)
    cfg.model.transformer.max_seq_length_per_sample = 16
    cfg.model.transformer.cross_entropy_loss_fusion = False
    cfg.model.transformer.hidden_dropout = 0.0
    cfg.model.transformer.attention_dropout = 0.0
    cfg.train.train_iters = 2
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = torch.distributed.get_world_size()
    cfg.optimizer.lr, cfg.optimizer.min_lr = 1e-3, 0.0
    cfg.scheduler.lr_decay_iters = 2
    cfg.validation.eval_iters, cfg.validation.eval_interval = 1, 2
    cfg.logger.log_interval = 1
    cfg.logger.enable_one_logger = False
    cfg.logger.log_throughput = False
    cfg.logger.log_progress = False
    cfg.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=16,
            split="80,10,10",
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
        dataset_type=MockGPTDataset,
        dataloader=DataloaderConfig(num_workers=0),
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    return cfg


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("v2", marks=pytest.mark.skip(reason="V2 dumping is disabled")),
        "replay",
        "corpus",
    ],
)
def test_native_teacher_dump_and_student_kd_without_args(
    run_config, monkeypatch, tmp_path_dist_ckpt, mode
):
    """Exercise actual GPU hooks, workers, loaders and losses through the public API."""
    pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    pytest.importorskip("zstandard")
    if mode != "v2":
        pytest.importorskip("pyarrow")

    def reject_args(*args, **kwargs):
        pytest.fail("Native offline KD must not register a legacy argument namespace")

    monkeypatch.setattr(global_vars, "set_args", reject_args)
    _reset_native_services(monkeypatch)
    # A complete corpus epoch must stay tiny; scoring and sampling still use the real dataset.
    if mode == "corpus":
        monkeypatch.setattr(MockGPTLowLevelDataset, "size", 4 * torch.distributed.get_world_size())
        monkeypatch.setattr(MockGPTLowLevelDataset, "max_sequence_length", 33)
    template = _tiny_config(run_config)
    try:
        with TempNamedDir(tmp_path_dist_ckpt / f"native_offline_kd_{mode}") as root:
            dump = root / "logits"
            teacher = copy.deepcopy(template)
            teacher.train.freeze_all_layers = True
            teacher.validation.eval_iters = 0
            teacher.checkpoint.save = str(root / "teacher_progress")
            teacher.checkpoint.save_interval = 1
            teacher.checkpoint.async_save = True
            teacher.checkpoint.use_persistent_ckpt_worker = True
            teacher.offline_distillation = OfflineDistillationConfig(
                teacher_save=LogitsSaveConfig(
                    directory=str(dump),
                    top_k=32,
                    dtype="fp32",
                    corpus_source="web" if mode == "corpus" else None,
                )
            )
            pretrain(teacher, forward_step)
            assert global_vars.get_args() is None
            teacher_iteration = global_vars.get_train_state().iteration
            tracker = root / "teacher_progress" / "latest_checkpointed_iteration.txt"
            assert int(tracker.read_text()) == teacher_iteration
            assert teacher_iteration > 0
            if mode == "v2":
                assert list(dump.glob("dp*__*.tar"))
            else:
                source = dump / "web" if mode == "corpus" else dump
                indexes = sorted(
                    source.glob("chunk-*/index.json" if mode == "corpus" else "replay-*/index.json")
                )
                assert indexes
                payloads = [json.loads(path.read_text()) for path in indexes]
                assert all(payload["parts"] for payload in payloads)
                assert list(source.glob("*/*.arrow"))
                if mode == "corpus":
                    rows = sum(
                        block["rows"]
                        for payload in payloads
                        for part in payload["parts"]
                        for block in part["blocks"]
                    )
                    assert rows == payloads[0]["settings"]["contract"]["num_samples"]

            Utils.destroy_model_parallel()
            _reset_native_services(monkeypatch)
            student = copy.deepcopy(template)
            student.rng.seed = (
                4321  # Different weights; the dataset's independent seed is unchanged.
            )
            student.offline_distillation = OfflineDistillationConfig(
                student_load=LogitsLoadConfig(
                    directory=str(dump),
                    format=2 if mode == "v2" else 3,
                    loss_alpha=0.5,
                    corpus_blend=str(root / "blend.json") if mode == "corpus" else None,
                )
            )
            if mode == "corpus":
                if torch.distributed.get_rank() == 0:
                    (root / "blend.json").write_text(
                        json.dumps(
                            {
                                "corpus": str(dump),
                                "sources": {"web": 1},
                                "lanes": torch.distributed.get_world_size(),
                                "seed": 1234,
                            }
                        )
                    )
                torch.distributed.barrier()
            callbacks = CallbackManager()
            initial_weights, kd_losses, eval_losses = [], [], []

            def before_training(context):
                assert global_vars.get_args() is None
                initial_weights.extend(p.detach().clone() for p in context.model[0].parameters())

            def after_step(context):
                assert global_vars.get_args() is None
                assert not context.skipped_iter
                assert math.isfinite(context.grad_norm) and context.grad_norm > 0
                kd_losses.append(context.loss_dict["logits distillation loss"].item())

            def after_eval(context):
                assert "logits distillation loss" not in context.total_loss_dict
                eval_losses.append(context.total_loss_dict["lm loss"].item())

            callbacks.register("on_train_start", before_training)
            callbacks.register("on_train_step_end", after_step)
            callbacks.register("on_eval_end", after_eval)
            pretrain(student, forward_step, callbacks=callbacks)
            assert global_vars.get_args() is None
            assert len(kd_losses) == 2 and all(
                math.isfinite(loss) and loss > 0 for loss in kd_losses
            )
            assert eval_losses and all(math.isfinite(loss) and loss > 0 for loss in eval_losses)
            assert any(
                not torch.equal(before, after)
                for before, after in zip(
                    initial_weights, callbacks.callback_context.model[0].parameters(), strict=True
                )
            )
            v3_runtime.reset_runtime()
    finally:
        v3_runtime.reset_runtime()
        if async_utils._async_calls_queue is not None:
            async_utils.reset_persistent_async_worker()
        Utils.destroy_model_parallel()
