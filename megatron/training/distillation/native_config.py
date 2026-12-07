# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Validate and normalize native recipes without consulting the legacy CLI namespace."""

import os
from typing import Any


def _paired(config: Any, field: str) -> bool:
    return config is not None and bool(config.inputs or getattr(config, field))


def validate_native_config(cfg: Any) -> None:
    """Check V3 cross-section requirements without changing the recipe or reading dumps."""
    offline = cfg.offline_distillation
    if offline is None:
        return
    save, load = offline.teacher_save, offline.student_load
    saving, loading = _paired(save, "corpus_source"), _paired(load, "corpus_blend")
    if load is not None and load.shuffle_shards is not None and not loading:
        raise ValueError("shuffle_shards requires V3 paired inputs")
    if not (saving or loading):
        return

    from megatron.training.models.gpt import GPTModelConfig
    from megatron.training.models.hybrid import HybridModelConfig

    if type(cfg.model) not in (GPTModelConfig, HybridModelConfig):
        raise ValueError("Offline KD V3 requires a text GPTModelConfig or HybridModelConfig")
    transformer, dataset = cfg.model.transformer, cfg.data.dataset
    if transformer.sequence_packing_scheduler or transformer.dynamic_context_parallel:
        raise ValueError("Offline KD V3 does not support runtime packing or dynamic CP")
    if cfg.data._family() == "varlen":
        raise ValueError("Offline KD V3 does not support variable-length datasets")
    if transformer.mtp_num_layers:
        raise ValueError("Offline KD V3 does not support MTP")
    if (
        transformer.cuda_graph_impl != "none"
        or transformer.enable_cuda_graph
        or transformer.external_cuda_graph
        or transformer.overlap_moe_expert_parallel_comm
    ):
        raise ValueError(
            "Offline KD V3 requires ordinary execution without CUDA graphs or MoE overlap"
        )

    if loading:
        if cfg.data.dataloader.dataloader_type not in (None, "single"):
            raise ValueError("Offline KD V3 loading requires dataloader_type='single'")
        if load.ignore_errors:
            raise ValueError("Offline KD V3 loading does not support ignore_errors")
        if cfg.train.phase_transition_iterations:
            raise ValueError("Offline KD V3 loading does not support dataset phase transitions")
        if cfg.checkpoint.override_ckpt_iteration is not None:
            raise ValueError("A V3 student cursor cannot be rewound with override_ckpt_iteration")
        if load.corpus_blend and load.shuffle_shards is not None:
            raise ValueError("A corpus blend uses its own seed; omit shuffle_shards")
        width = transformer.max_seq_length_per_sample
        if width is None and dataset is not None:
            from megatron.training.datasets.utils import get_dataset_input_length

            width = get_dataset_input_length(dataset)
        if not isinstance(width, int) or width <= 0:
            raise ValueError(
                "A V3 student requires a positive model.transformer.max_seq_length_per_sample"
            )
        if cfg.model.seq_length < width:
            raise ValueError(
                "V3 student execution length exceeds model.seq_length position capacity"
            )
        if transformer.context_parallel_size > 1 and width % (
            2 * transformer.context_parallel_size
        ):
            raise ValueError(
                "V3 student execution length must be divisible by 2 * context_parallel_size"
            )
    if not saving:
        return
    if transformer.recompute_granularity == "full":
        raise ValueError("Paired teacher dumping does not support full-layer recomputation")
    if cfg.train.iterations_to_skip:
        raise ValueError("Paired teacher dumping does not support iterations_to_skip")
    interval = cfg.checkpoint.save_interval
    if not cfg.checkpoint.save or not interval or interval < 1:
        raise ValueError(
            "Paired teacher dumping requires checkpoint.save and positive save_interval"
        )
    if cfg.train.exit_interval and cfg.train.exit_interval % interval:
        raise ValueError(
            "Paired teacher dumping requires exit_interval to be a multiple of save_interval"
        )
    if cfg.train.freeze_all_layers:
        stochastic = [
            name
            for name in (
                "hidden_dropout",
                "attention_dropout",
                "moe_input_jitter_eps",
                "moe_expert_capacity_factor",
                "moe_token_dropping",
            )
            if getattr(transformer, name)
        ]
        if stochastic:
            raise ValueError("A frozen V3 teacher must disable " + ", ".join(stochastic))
        start = cfg.checkpoint.override_ckpt_iteration
        if start is not None and start % interval:
            raise ValueError(
                "Paired teacher dumping requires override_ckpt_iteration to align with save_interval"
            )
    if not save.corpus_source:
        return
    name = save.corpus_source
    if name in (".", "..") or os.sep in name or (os.altsep and os.altsep in name):
        raise ValueError("corpus_source must be a plain directory name")
    if not cfg.train.freeze_all_layers:
        raise ValueError("Corpus dumps require train.freeze_all_layers")
    if cfg.train.train_samples:
        raise ValueError("Corpus dumps size themselves to one epoch; omit train_samples")
    if cfg.train.phase_transition_iterations:
        raise ValueError("Corpus dumps do not support dataset phase transitions")
    if cfg.data.dataloader.dataloader_type not in (None, "single"):
        raise ValueError("Corpus dumps require dataloader_type='single'")
    eval_iters = cfg.validation.eval_iters
    has_evaluation = any(eval_iters) if isinstance(eval_iters, list) else bool(eval_iters)
    if has_evaluation:
        raise ValueError("Corpus dumps require validation.eval_iters=0")
    if cfg.validation.skip_train:
        raise ValueError("Corpus dumps require training, not validation.skip_train")
    if dataset is None:
        raise ValueError("Corpus dumps require data.dataset")
    if dataset.blend_per_split:
        raise ValueError("Corpus dumps do not support blend_per_split")
    if dataset.blend is not None:
        paths, weights = dataset.blend
        if len(paths) != 1 or weights is not None:
            raise ValueError("Corpus dumps require exactly one unweighted data source")


def prepare_native_config(cfg: Any) -> None:
    """Apply idempotent corpus defaults before deriving scheduler and dataset settings.

    The declared save directory remains the corpus root; runtime options append the
    source name. The temporary iteration budget is replaced by the actual epoch size
    after dataset construction and before the teacher starts scoring.
    """
    offline = cfg.offline_distillation
    if offline is None:
        return
    save, load = offline.teacher_save, offline.student_load
    if save is not None and save.corpus_source:
        save.inputs = True
        if cfg.data.dataset is not None:
            cfg.data.dataset.split = "100,0,0"
        global_batch_size = cfg.train.global_batch_size or cfg._resolve_batch_sizes()[0]
        cfg.train.train_iters = (1 << 40) // global_batch_size
    if load is not None and load.corpus_blend:
        from .format.blend import load_config

        load.inputs = True
        if not load.directory:
            load.directory = load_config(load.corpus_blend)["corpus"]
