# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Small GPU training/resume check for Hybrid wrappers and optional FLOP estimates.

Run with torchrun -m tests.functional_tests.test_cases.hybrid.hybrid_bridge_runtime.train
--output DIR [--missing-estimator] [--wrapped] [--resume] [--iterations 4].
The scheduler always uses eight steps, so a four-step run can resume and match
an uninterrupted eight-step run. Each rank saves weights and losses for comparison.
"""

import argparse
import math
from functools import partial
from pathlib import Path

import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    LoggerConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
    target_allowlist,
)
from megatron.training.datasets.providers import build_gpt_datasets
from megatron.training.forward_steps.llm_step import forward_step
from megatron.training.global_vars import set_run_config
from megatron.training.models.hybrid import HybridModelBuilder, HybridModelConfig
from megatron.training.training import pretrain
from tests.unit_tests.models.hybrid.external_layer import ExternalGainConfig
from tests.unit_tests.training.test_hybrid_flops_distributed import UncountedGainConfig


class LanguageWrapper(MegatronModule):
    """Minimal Bridge-style wrapper containing a real trainable Hybrid decoder."""

    def __init__(self, language_model):
        super().__init__(language_model.config)
        self.language_model = language_model
        for name in (
            "pg_collection",
            "cp_required_layouts",
            "pre_process",
            "post_process",
            "vp_stage",
            "share_embeddings_and_output_weights",
        ):
            setattr(self, name, getattr(language_model, name))
        self.add_decoder = True

    def set_input_tensor(self, input_tensor):
        self.language_model.set_input_tensor(input_tensor)

    def shared_embedding_or_output_weight(self):
        return self.language_model.shared_embedding_or_output_weight()

    def forward(self, *args, **kwargs):
        return self.language_model(*args, **kwargs)


class CheckTraining(Callback):
    """Check real optimizer updates and record restart-comparable results."""

    def __init__(self, output, missing):
        self.output = output
        self.missing = missing
        self.losses = []

    def on_train_start(self, context):
        self.initial = {
            key: value.detach().cpu().clone()
            for key, value in unwrap_model(context.model)[0].named_parameters()
        }

    def on_train_step_end(self, context):
        assert not context.skipped_iter
        assert context.grad_norm is not None and math.isfinite(context.grad_norm)
        loss = float(context.loss_dict["lm loss"])
        assert math.isfinite(loss) and loss > 0
        self.losses.append((context.train_state.iteration, loss))

    def on_log(self, context):
        if self.missing:
            assert context.throughput is None
        else:
            assert context.throughput is not None and context.throughput > 0

    def on_train_end(self, context):
        weights = {
            key: value.detach().cpu().clone()
            for key, value in unwrap_model(context.model)[0].named_parameters()
        }
        assert all(torch.isfinite(value).all() for value in weights.values())
        assert any(not torch.equal(value, self.initial[key]) for key, value in weights.items())
        flops = context.train_state.num_floating_point_operations_so_far
        assert math.isnan(flops) if self.missing else math.isfinite(flops) and flops > 0
        rank = torch.distributed.get_rank()
        torch.save(
            {
                "weights": weights,
                "losses": self.losses,
                "iteration": context.train_state.iteration,
                "flops": flops,
                "optimizer": context.optimizer.state_dict(),
                "scheduler": context.scheduler.state_dict(),
            },
            self.output / f"result-{rank}.pt",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--missing-estimator", action="store_true")
    parser.add_argument("--wrapped", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iterations", type=int, default=8)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    layer_type = UncountedGainConfig if options.missing_estimator else ExternalGainConfig
    root = layer_type(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        max_seq_length_per_sample=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        gradient_accumulation_fusion=False,
    )
    model_config = HybridModelConfig(
        transformer=root, hybrid_layer_config_list=[root, root], vocab_size=128, seq_length=32
    )
    config = PretrainConfigContainer(
        model=model_config,
        train=TrainingConfig(
            train_iters=options.iterations, micro_batch_size=2, global_batch_size=4
        ),
        validation=ValidationConfig(eval_iters=1, eval_interval=4),
        optimizer=OptimizerConfig(lr=0.001, min_lr=0.0001, weight_decay=0.01),
        scheduler=SchedulerConfig(max_steps=8, lr_decay_style="cosine"),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=32,
                split="80,10,10",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
            ),
            dataset_type=MockGPTDataset,
            dataloader=DataloaderConfig(num_workers=0),
        ),
        logger=LoggerConfig(
            log_interval=1,
            log_throughput=True,
            log_timers_to_tensorboard=True,
            tensorboard_dir=str(options.output / "tensorboard"),
            enable_one_logger=False,
        ),
        checkpoint=CheckpointConfig(
            save=str(options.output / "checkpoints"),
            save_interval=4,
            load=str(options.output / "checkpoints") if options.resume else None,
        ),
        tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=127),
    )

    def provider(pre_process, post_process, pg_collection, **kwargs):
        model = HybridModelBuilder(model_config).build_model(
            pg_collection, pre_process=pre_process, post_process=post_process
        )
        return LanguageWrapper(model) if options.wrapped else model

    datasets = partial(build_gpt_datasets, data_config=config.data)
    datasets.is_distributed = True
    target_allowlist.add_prefix("tests.")
    try:
        config.validate()
        set_run_config(config)
        pretrain(
            config,
            datasets,
            ModelType.encoder_or_decoder,
            forward_step,
            model_provider=provider,
            callbacks=[CheckTraining(options.output, options.missing_estimator)],
        )
    finally:
        target_allowlist.remove_prefix("tests.")
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
