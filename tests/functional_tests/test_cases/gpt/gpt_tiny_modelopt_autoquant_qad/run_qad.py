# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Restore a pre-generated ModelOpt AutoQuant checkpoint and make one QAD update."""

from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader

from megatron.bridge.conversion.checkpoint import load_model_config
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.dist_checkpointing import load_common_state_dict
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.training.api import pretrain
from megatron.training.checkpointing import get_load_checkpoint_path
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    LoggerConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
)
from megatron.training.forward_steps.llm_step import distillation_forward_step
from megatron.training.models.distillation import DistillationConfig
from megatron.training.models.transforms import ModelTransformConfig


def _checkpoint_contents(checkpoint: Path) -> tuple[set[str], dict[str, torch.Tensor]]:
    modes = load_common_state_dict(str(checkpoint / "modelopt_state"))[
        "modelopt_state_dict"
    ]
    assert any(mode == "auto_quantize" for mode, _ in modes)
    reader = FileSystemReader(str(checkpoint))
    metadata = reader.read_metadata().state_dict_metadata
    scales = {
        key for key in metadata if "_quantizer." in key and key.endswith("._amax")
    }
    assert scales, "Missing calibrated AutoQuant scales"
    weights = {
        key: torch.empty(value.size, dtype=value.properties.dtype)
        for key, value in metadata.items()
        if key.endswith(".mlp.linear_fc1.weight")
    }
    assert weights, "Missing decoder weights"
    dcp.load(weights, storage_reader=reader)
    return scales, weights


def run(fixture: Path, output: Path) -> None:
    """Run the native training API against the immutable synthetic fixture."""
    fixture, output = fixture.resolve(), output.resolve()
    student_path, teacher_path = fixture / "student", fixture / "teacher"
    policy = CheckpointConfig(
        pretrained_checkpoint=str(student_path), save=str(output), save_interval=1
    )
    student_iter = Path(get_load_checkpoint_path(str(student_path), policy))
    teacher_iter = Path(get_load_checkpoint_path(str(teacher_path), policy))
    student, _ = load_model_config(student_iter)
    teacher, _ = load_model_config(teacher_iter)
    scales, weights = _checkpoint_contents(student_iter)

    if student.transformations is None:
        student.transformations = ModelTransformConfig(
            default_te_spec=student.transformer.transformer_impl == "transformer_engine"
        )
    student.transformer.gradient_accumulation_fusion = False
    config = PretrainConfigContainer(
        model=student,
        checkpoint=policy,
        distillation=DistillationConfig(
            teacher_load=str(teacher_path), teacher_model=teacher
        ),
        train=TrainingConfig(train_iters=1, micro_batch_size=1, global_batch_size=1),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=1234,
                sequence_length=16,
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
            )
        ),
        tokenizer=TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model=str(student_iter / "tokenizer"),
        ),
        optimizer=OptimizerConfig(optimizer="adam", lr=0.001, bf16=True),
        scheduler=SchedulerConfig(
            lr_decay_style="constant", lr_decay_iters=1, lr_warmup_iters=0
        ),
        ddp=DistributedDataParallelConfig(
            grad_reduce_in_fp32=True, check_for_nan_in_grad=True
        ),
        logger=LoggerConfig(log_interval=1, enable_one_logger=False),
    )
    pretrain(config, distillation_forward_step)
    after = Path(get_load_checkpoint_path(str(output), CheckpointConfig()))
    assert after.name == "iter_0000001"
    updated_scales, updated_weights = _checkpoint_contents(after)
    assert scales == updated_scales
    assert weights.keys() == updated_weights.keys()
    assert all(torch.isfinite(weight).all() for weight in updated_weights.values())
    assert any(
        not torch.equal(weights[key], updated_weights[key]) for key in weights
    ), "The QAD step left all tested decoder weights unchanged"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.fixture, args.output)
