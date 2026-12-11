# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Local V3 option view backed by typed run configuration and mutable TrainState.

Legacy callers may still supply argparse settings. Native recipes never construct
or install an argparse namespace; the aliases here bridge the existing V3 codec.
"""

from typing import Any

_STATE_ALIASES = {
    "logits_load_replay_end": "offline_kd_replay_end",
    "logits_load_corpus_manifest_hash": "offline_kd_corpus_manifest_hash",
    "logits_save_corpus_samples": "offline_kd_corpus_samples",
}
_SAVE_ALIASES = {
    "directory": "directory",
    "corpus_source": "corpus_source",
    "shared_memory_gb": "shared_memory_gb",
}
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
                    from .v3_runtime import _PLAN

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
