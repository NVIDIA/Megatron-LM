# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native GPT/Hybrid offline KD using the shared text batching and model step."""

from functools import partial

from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.distillation.config import paired_phases
from megatron.training.forward_steps import llm_step
from megatron.training.global_vars import get_run_config
from megatron.training.losses import build_loss_func
from megatron.training.models.hybrid import HybridModelConfig


def _before_forward(cp_batch, vp_stage, *, replay: bool) -> None:
    """Stage paired targets and preserve V2/V3 savers' packed-document boundaries."""
    if replay:
        from megatron.training.distillation.runtime import stage_targets

        stage_targets(vp_stage=vp_stage)
    # Legacy readers bind their producer layout in llm_step. Rebinding only the
    # boundaries here would erase that layout before the output hook consumes it.
    if not paired_phases(get_run_config())[0]:
        return
    from megatron.training.distillation.saver import get_logits_saver

    saver = get_logits_saver()
    if saver is not None:
        batch = cp_batch.get_batch()
        boundaries = batch.get("cu_seqlens_padded")
        if boundaries is None:
            boundaries = batch.get("cu_seqlens")
        saver.set_current_cu_seqlens(boundaries)


def build_forward_step(config):
    """Create one run-owned loss callback, retaining the V2 reader across microbatches.

    The native training API calls this once per launch. Direct loop callers may use
    the returned callable as their forward step without creating a CLI namespace.
    """
    if config.offline_distillation is None or config.distillation is not None:
        raise ValueError("The offline KD step requires offline_distillation without online KD")
    return partial(forward_step, loss_func=build_loss_func(config))


def forward_step(data_iterator, model, return_schedule_plan=False, *, loss_func):
    """Run a V2/V3 teacher or student microbatch; bind with build_forward_step first."""
    cfg = get_run_config()
    offline = cfg.offline_distillation
    replay = offline.student_load is not None and offline.student_load.paired_inputs
    paired_dump = offline.teacher_save is not None
    # Evaluation still uses the ordinary validation dataset and LM loss. In particular,
    # its sequence layout may differ from the replay training cache's contract.
    replay_training = replay and model.training
    options = {}
    if (paired_dump and model.training) or replay_training:
        from megatron.training.distillation.runtime import on_tp0_batch

        options["_tp0_batch_transform"] = partial(
            on_tp0_batch, hybrid=isinstance(cfg.model, HybridModelConfig)
        )
    if replay_training:
        from megatron.training.distillation.runtime import replay_batch_options

        options["_batch_options"] = replay_batch_options()
    elif not model.training and cfg.data.dataset is not None:
        options["_batch_options"] = {
            "seq_length": get_dataset_input_length(cfg.data.dataset),
            "micro_batch_size": cfg.validation.eval_micro_batch_size or cfg.train.micro_batch_size,
            "has_cu_seqlens": cfg.data.has_cu_seqlens(),
            "create_attention_mask_in_dataloader": cfg.data.creates_attention_mask(),
            "use_per_sequence_balancing": cfg.data.use_per_sequence_balancing(),
        }
    return llm_step.forward_step(
        data_iterator,
        model,
        return_schedule_plan,
        _before_forward=partial(_before_forward, replay=replay_training),
        _loss_func=loss_func,
        **options,
    )
