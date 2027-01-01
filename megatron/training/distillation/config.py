# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Offline KD option view and native recipe validation/normalization.

Legacy callers may still supply argparse settings. Native recipes never construct
or install an argparse namespace; the aliases here bridge the V3 runtime.
"""

import os
from typing import Any

_STATE_ALIASES = {
    "logits_load_replay_end": "offline_kd_replay_end",
    "logits_load_corpus_manifest_hash": "offline_kd_corpus_manifest_hash",
    "logits_save_corpus_samples": "offline_kd_corpus_samples",
}
_SAVE_ALIASES = {"directory": "directory", "corpus_source": "corpus_source"}
_LOAD_ALIASES = {
    "directory": "directory",
    "format": "format",
    "corpus_blend": "corpus_blend",
    "shuffle_shards": "shuffle_shards",
    "ignore_errors": "ignore_errors",
    "ignore_hash": "ignore_hash",
    "decode_threads": "decode_threads",
    "msc_prefetch_depth": "msc_prefetch_depth",
}


def paired_phases(config: Any) -> tuple[bool, bool]:
    """Return whether a run dumps or reads a V3 paired cache, from its run configuration.

    Teachers always dump V3; students read V3 unless their format is 1 or 2.
    """
    offline = getattr(config, "offline_distillation", None)
    if offline is None:
        return False, False
    save, load = offline.teacher_save, offline.student_load
    return save is not None, load is not None and load.paired_inputs


class _RunOptions:
    def __init__(self, args: Any, config: Any, state: Any):
        object.__setattr__(self, "_args", args)
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_state", state)

    @property
    def native(self) -> bool:
        return self._args is None

    def _phase(self, name):
        offline = getattr(self._config, "offline_distillation", None)
        return getattr(offline, name, None)

    def _alias(self, name):
        for prefix, phase, fields in (
            ("logits_save_", "teacher_save", _SAVE_ALIASES),
            ("logits_load_", "student_load", _LOAD_ALIASES),
        ):
            suffix = name.removeprefix(prefix)
            if name.startswith(prefix) and suffix in fields:
                owner = self._phase(phase)
                if owner is not None:
                    return owner, fields[suffix]
        return None

    def _owner(self, name: str) -> Any:
        if name in (
            "iteration",
            "consumed_train_samples",
            "consumed_valid_samples",
            "skipped_train_samples",
        ):
            if self._state is None:
                raise RuntimeError(f"V3 runtime option {name} requires TrainState")
            return self._state
        if name == "seq_length":
            return self._config.model
        if name == "padded_vocab_size":
            return self._config.tokenizer
        for section in ("train", "validation", "checkpoint", "rng"):
            owner = getattr(self._config, section)
            if hasattr(owner, name):
                return owner
        if hasattr(self._config.model.transformer, name):
            return self._config.model.transformer
        data = self._config.data
        if hasattr(data.dataloader, name):
            return data.dataloader
        if data.dataset is not None and hasattr(data.dataset, name):
            return data.dataset
        return self._args

    def __getattr__(self, name: str) -> Any:
        if name == "transformer_config":
            return self._config.model.transformer
        if name in _STATE_ALIASES and self._state is not None:
            # Legacy setup initializes the corpus epoch before a run-owned state exists.
            if name == "logits_save_corpus_samples" and not self.native:
                return getattr(self._args, name, getattr(self._state, _STATE_ALIASES[name]))
            return getattr(self._state, _STATE_ALIASES[name])
        alias = self._alias(name)
        if alias is not None:
            owner, field = alias
            value = getattr(owner, field)
            if name == "logits_save_directory" and self.native and owner.corpus_source:
                from os.path import join

                value = join(value, owner.corpus_source)
            return value
        if self.native:
            save, load = self._phase("teacher_save"), self._phase("student_load")
            if name == "logits_save_corpus_root":
                return save.directory if save is not None and save.corpus_source else None
            if name == "logits_save_inputs":
                return paired_phases(self._config)[0]
            if name == "logits_load_inputs":
                return paired_phases(self._config)[1]
            if name in ("logits_load_corpus_blend", "logits_save_corpus_source"):
                return None
            if name == "seq_length":
                if load is not None and load.paired_inputs:
                    return self._config.model.transformer.max_seq_length_per_sample
                from megatron.training.datasets.utils import get_training_data_sequence_length

                return get_training_data_sequence_length(self._config)
            layout_names = {
                "sft",
                "dataloader_inter_document_masking",
                "reset_attention_mask",
                "create_attention_mask_in_dataloader",
            }
            data = self._config.data
            if name in layout_names:
                if load is not None and load.paired_inputs:
                    from .runtime import _PLAN

                    if _PLAN is None:
                        raise RuntimeError("Initialize V3 replay before resolving its batch layout")
                    mode = _PLAN["metadata"]["contract"]["attention_mode"]
                    return {
                        "sft": mode == "isolated_segments",
                        "dataloader_inter_document_masking": False,
                        "reset_attention_mask": mode == "causal_eod_reset",
                        "create_attention_mask_in_dataloader": mode == "causal_eod_reset",
                    }[name]
                return {
                    "sft": data.is_sft(),
                    "dataloader_inter_document_masking": getattr(
                        data.dataset, "inter_document_masking", False
                    ),
                    "reset_attention_mask": getattr(data.dataset, "reset_attention_mask", False),
                    "create_attention_mask_in_dataloader": data.creates_attention_mask(),
                }[name]
            if name == "use_varlen_dataset":
                return data._family() == "varlen"
            if name == "mock_data":
                return getattr(data.dataset, "mock", False)
            if name == "data_path":
                blend = getattr(data.dataset, "blend", None)
                return blend[0] if blend is not None else None
        return getattr(self._owner(name), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _STATE_ALIASES and self._state is not None:
            setattr(self._state, _STATE_ALIASES[name], value)
            if self._args is not None:
                setattr(self._args, name, value)
            return
        alias = self._alias(name)
        if alias is not None:
            owner, field = alias
            setattr(owner, field, value)
            return
        setattr(self._owner(name), name, value)


def runtime_options(args: Any) -> Any:
    """Resolve V3 settings through the initialized run, retaining legacy standalone use."""
    if isinstance(args, _RunOptions):
        return args
    try:
        from megatron.training.global_vars import (
            get_run_config,
            get_train_state,
            is_run_config_initialized,
        )
    except ImportError:
        return args
    if not is_run_config_initialized():
        return args
    return _RunOptions(args, get_run_config(), get_train_state())


def get_args() -> Any:
    """Return the local compatibility view; global get_args remains None in native runs."""
    from megatron.training import get_args as get_namespace

    return runtime_options(get_namespace())


def validate_native_config(cfg: Any) -> None:
    """Check V3 cross-section requirements without changing the recipe or reading dumps."""
    offline = cfg.offline_distillation
    if offline is None:
        return
    save, load = offline.teacher_save, offline.student_load
    # Teachers always dump V3; students read V3 unless student_load.format selects 1 or 2.
    saving, loading = save is not None, load is not None and load.paired_inputs
    if load is not None and not loading and (load.corpus_blend or load.shuffle_shards is not None):
        raise ValueError("student_load.corpus_blend and shuffle_shards require format 3")
    if not (saving or loading):
        return

    from megatron.training.models import is_text_model_config

    from .format.arrow import require_pyarrow

    require_pyarrow()

    if not is_text_model_config(cfg.model):
        raise ValueError("Offline KD V3 requires a text GPTModelConfig or HybridModelConfig")
    transformer, dataset = cfg.model.transformer, cfg.data.dataset
    if transformer.sequence_packing_scheduler or transformer.dynamic_context_parallel:
        raise ValueError("Offline KD V3 does not support runtime packing or dynamic CP")
    if cfg.data._family() == "varlen":
        raise ValueError("Offline KD V3 does not support variable-length datasets")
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
        if cfg.data.dataset is not None:
            cfg.data.dataset.split = "100,0,0"
        global_batch_size = cfg.train.global_batch_size or cfg._resolve_batch_sizes()[0]
        cfg.train.train_iters = (1 << 40) // global_batch_size
    if load is not None and load.corpus_blend:
        from .format.blend import load_config

        if not load.directory:
            load.directory = load_config(load.corpus_blend)["corpus"]
