# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/builders/gpt_sft.py
# Source license: Apache-2.0.
# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serializable config and runtime builder for text-only GPT SFT datasets."""

import hashlib
import json
import logging
import math
import re
import time
import warnings
from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional, Union

import torch

from megatron.bridge.data.base import (
    DatasetBuildContext,
    SFTDatasetConfig,
    validate_declarative_mapping,
    with_native_sft_collators,
)
from megatron.bridge.data.conversation_processing import get_processor_tokenizer
from megatron.bridge.data.datasets.gpt_sft import (
    GPTSFTBlendDataset,
    GPTSFTChatDataset,
    GPTSFTDataset,
    get_dataset_root,
)
from megatron.bridge.data.packing import PackedSequenceSpecs
from megatron.bridge.data.packing.paths import (
    is_packed_parquet_spec,
    resolve_packed_parquet_paths,
    resolve_packed_parquet_paths_with_retry,
)
from megatron.bridge.data.sft_processing import (
    ChatSFTPreprocessingConfig,
    PromptCompletionSFTPreprocessingConfig,
    SFTPreprocessingConfig,
    normalize_sft_examples,
    validate_sft_preprocessing_config,
)
from megatron.bridge.data.sources.hf import (
    HFDatasetSourceConfig,
    hf_dataset_supports_split,
    load_and_adapt_hf_dataset,
    resolve_hf_dataset_source,
)
from megatron.core._rank_utils import safe_get_rank as get_rank_safe
from megatron.core.msc_utils import MultiStorageClientFeature
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tokenizers.base_tokenizer import MegatronTokenizerBase as MegatronTokenizer
from megatron.core.tokenizers.text.libraries import HuggingFaceTokenizer
from megatron.training.utils import print_rank_0

logger = logging.getLogger(__name__)

_SHARED_FS_DIRECTORY_RESTAT_ATTEMPTS = 3
_SHARED_FS_DIRECTORY_RESTAT_DELAY_S = 0.1

_SEMANTIC_DATASET_KWARGS = {
    "add_bos",
    "add_eos",
    "add_sep",
    "answer_only_loss",
    "chat",
    "chat_loss_mode",
    "label_key",
    "prompt_completion_config",
    "prompt_template",
    "truncation_field",
    "truncation_method",
    "use_hf_tokenizer_chat_template",
}


def _default_gpt_sft_preprocessing() -> PromptCompletionSFTPreprocessingConfig:
    """Return preprocessing compatible with the established local JSONL schema."""
    return PromptCompletionSFTPreprocessingConfig(
        prompt_column="input", completion_column="output", separator=" "
    )


@dataclass(frozen=True)
class _GPTSFTDataBlend:
    """Resolved JSONL sources and optional relative weights for one split."""

    paths: tuple[str, ...]
    weights: tuple[float, ...] | None


def _parse_gpt_sft_data_blend(value: Any, *, split_name: str) -> _GPTSFTDataBlend:
    """Parse paths; an even-length list with numeric even-index entries is weight/path pairs."""
    if isinstance(value, str):
        entries = value.split()
    elif isinstance(value, list):
        entries = value
    else:
        raise TypeError(f"The {split_name!r} SFT data entry must be a string or list.")
    if not entries:
        raise ValueError(f"The {split_name!r} SFT data entry must name at least one JSONL path.")

    weights: tuple[float, ...] | None = None
    path_entries: list[Any] = entries
    if len(entries) % 2 == 0:
        parsed_weights: list[float | None] = []
        for raw_weight in entries[::2]:
            try:
                parsed_weights.append(float(raw_weight))
            except (TypeError, ValueError):
                parsed_weights.append(None)
        if all(weight is not None for weight in parsed_weights):
            weights = tuple(weight for weight in parsed_weights if weight is not None)
            path_entries = entries[1::2]
        elif any(weight is not None for weight in parsed_weights):
            raise ValueError(
                f"The {split_name!r} SFT blend must consistently alternate weight and JSONL path entries."
            )

    paths: list[str] = []
    for raw_path in path_entries:
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError(
                f"The {split_name!r} SFT blend contains an empty or invalid JSONL path."
            )
        path = str(raw_path).strip()
        if path.lower().endswith(".npy") or is_packed_parquet_spec(path):
            raise ValueError(
                f"The {split_name!r} SFT blend accepts raw JSONL sources, not packed data: {path}"
            )
        paths.append(path)

    if weights is not None:
        if any(not math.isfinite(weight) or weight <= 0.0 for weight in weights):
            raise ValueError(
                f"The {split_name!r} SFT blend weights must be positive finite numbers."
            )
        if not math.isfinite(sum(weights)):
            raise ValueError(f"The {split_name!r} SFT blend weights must have a finite sum.")
    return _GPTSFTDataBlend(paths=tuple(paths), weights=weights)


def _load_gpt_sft_data_blends(config: "GPTSFTDatasetConfig") -> dict[str, _GPTSFTDataBlend]:
    """Load and validate an MLM-compatible per-split SFT data source manifest."""
    path = config.per_split_data_source_manifest_path
    if path is None:
        return {}
    try:
        with Path(path).open(encoding="utf-8") as input_file:
            raw_splits = json.load(input_file)
    except OSError as error:
        raise FileNotFoundError(
            f"Could not read per_split_data_source_manifest_path: {path}"
        ) from error
    if not isinstance(raw_splits, dict):
        raise TypeError(
            "per_split_data_source_manifest_path must contain a JSON object with train/valid/test entries."
        )

    required_splits = ["train"]
    if config.do_validation:
        required_splits.append("valid")
    if config.do_test:
        required_splits.append("test")
    missing_splits = [split for split in required_splits if split not in raw_splits]
    if missing_splits:
        missing = ", ".join(missing_splits)
        raise ValueError(
            f"per_split_data_source_manifest_path is missing enabled SFT splits: {missing}."
        )
    return {
        split: _parse_gpt_sft_data_blend(raw_splits[split], split_name=split)
        for split in required_splits
    }


def _gpt_sft_blend_identity(config: "GPTSFTDatasetConfig") -> dict[str, Any] | None:
    """Return cache identity from the per-split JSONL paths, sizes, and weights."""
    if config.per_split_data_source_manifest_path is None:
        return None
    split_blends = _load_gpt_sft_data_blends(config)
    identity: dict[str, Any] = {}
    for split, blend in split_blends.items():
        sources = []
        for source_path in blend.paths:
            try:
                file_identity = {"size": Path(source_path).stat().st_size}
            except OSError:
                file_identity = None
            sources.append({"path": source_path, "file": file_identity})
        identity[split] = {"sources": sources, "weights": blend.weights}
    return identity


def _packing_fingerprint(
    config: "GPTSFTDatasetConfig",
    dataset_kwargs: dict[str, Any] | None,
    tokenizer: MegatronTokenizer,
) -> str:
    """Fingerprint every setting that can change builder-managed packed rows."""
    preprocessing = resolve_gpt_sft_preprocessing(config)
    # Metadata can override the HF template without changing the tokenizer path.
    # Include all named HF templates: individual rows can select the tool-use template.
    chat_templates = {}
    for name, owner in (("wrapper", tokenizer), ("hf", get_processor_tokenizer(tokenizer))):
        template = getattr(owner, "chat_template", None)
        if isinstance(template, str):
            chat_templates[name] = template
        elif isinstance(template, Mapping) and all(
            isinstance(key, str) and isinstance(value, str) for key, value in template.items()
        ):
            chat_templates[name] = dict(template)
        else:
            chat_templates[name] = None
    packing_identity = {
        "format_version": 2,  # Store unpadded lengths independently of loss supervision.
        "seq_length": config.seq_length,
        "seed": config.seed,
        "preprocessing_explicit": config.preprocessing is not None,
        "preprocessing_type": type(preprocessing).__name__,
        "preprocessing": asdict(preprocessing),
        "dataset_kwargs": dataset_kwargs,
        "chat_templates": chat_templates,
        "data_blends": _gpt_sft_blend_identity(config),
    }
    if (
        config.offline_packing_specs is not None
        and config.offline_packing_specs.max_single_sequence_length is not None
    ):
        packing_identity["max_single_sequence_length"] = (
            config.offline_packing_specs.max_single_sequence_length
        )
    return hashlib.sha256(
        json.dumps(packing_identity, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    ).hexdigest()[:12]


@dataclass(kw_only=True)
class GPTSFTDatasetConfig(SFTDatasetConfig):
    """Serializable configuration for text-only ``GPTSFTDataset`` construction.

    Exactly one source is required: ``dataset_root`` selects existing local
    JSONL/packed artifacts, ``per_split_data_source_manifest_path`` selects MLM-style
    JSONL blends, and ``hf_dataset`` selects a declarative Hugging Face source
    that is materialized before construction. New callers should set
    ``preprocessing`` explicitly. ``None`` preserves the established local
    prompt-completion and Hugging Face chat defaults for compatibility.
    """

    seq_length: int
    dataset_root: str | Path | None = None
    per_split_data_source_manifest_path: str | Path | None = None
    hf_dataset: HFDatasetSourceConfig | None = None
    hf_validation_dataset: HFDatasetSourceConfig | None = None
    hf_test_dataset: HFDatasetSourceConfig | None = None
    hf_output_root: str | Path | None = None
    hf_validation_proportion: float | None = None
    hf_rewrite: bool = False
    seed: int = 1234
    memmap_workers: int = 1
    max_train_samples: int | None = None
    preprocessing: SFTPreprocessingConfig | None = None
    enable_in_batch_packing: bool = False
    in_batch_packing_pad_to_multiple_of: int = 1
    enable_offline_packing: bool = False
    offline_packing_specs: PackedSequenceSpecs | None = None
    enable_global_batch_packing: bool = False
    """Yield unpacked per-sample rows (identity collate) for Megatron-Core's online packing
    scheduler, which packs the global batch per step across DP x CP ranks. With
    ``enable_offline_packing``, each offline packed row yields its sequences, so the global batch
    counts packed rows and offline packing decides which sequences share a step."""
    global_batch_packing_pad_to_multiple_of: int = 1
    """Per-sequence alignment multiple for CP THD slicing; ``ConfigContainer.validate`` sets it."""
    fold_alignment_padding: bool = False
    """Report the alignment padding as part of each sequence (loss-masked) so packed bins carry no
    padding between sequences. Set it when attention runs on FlashAttention under context
    parallelism, e.g. head dimension 256 on Blackwell; see
    ``megatron.bridge.data.packing.global_batch.fold_alignment_padding``."""
    dataset_kwargs: dict[str, Any] | None = None
    do_validation: bool = True
    do_test: bool = True

    @property
    def yields_unpacked_samples(self) -> bool:
        """Whether the built datasets yield the per-sample dicts global-batch packing consumes."""
        return self.enable_global_batch_packing

    def build_datasets(self, context: DatasetBuildContext) -> tuple[Any, Any, Any]:
        """Build this dataset family's native splits when invoked directly."""
        return gpt_sft_train_valid_test_datasets_provider(
            context.sample_counts, self, native_context=context
        )

    def validate(self) -> None:
        """Validate source selection and text-only SFT settings."""
        if self.offline_packing_specs is not None:
            self.offline_packing_specs.validate()
        has_local_source = self.dataset_root is not None
        has_blend_source = self.per_split_data_source_manifest_path is not None
        has_hf_source = self.hf_dataset is not None
        if sum((has_local_source, has_blend_source, has_hf_source)) != 1:
            raise ValueError(
                "Exactly one text-only SFT source must be set: dataset_root, "
                "per_split_data_source_manifest_path, or hf_dataset."
            )
        if has_local_source and not str(self.dataset_root).strip():
            raise ValueError("dataset_root must be a non-empty path.")
        if has_blend_source and not str(self.per_split_data_source_manifest_path).strip():
            raise ValueError("per_split_data_source_manifest_path must be a non-empty path.")
        hf_only_fields_set = (
            any(
                value is not None
                for value in (
                    self.hf_validation_dataset,
                    self.hf_test_dataset,
                    self.hf_output_root,
                    self.hf_validation_proportion,
                )
            )
            or self.hf_rewrite
        )
        if not has_hf_source and hf_only_fields_set:
            raise ValueError(
                "Hugging Face split and materialization settings require hf_dataset, not a local JSONL source."
            )
        if self.hf_dataset is not None:
            self.hf_dataset.validate()
        if self.hf_validation_dataset is not None:
            self.hf_validation_dataset.validate()
        if self.hf_test_dataset is not None:
            self.hf_test_dataset.validate()
        if self.hf_output_root is not None and not str(self.hf_output_root).strip():
            raise ValueError("hf_output_root must be a non-empty path when set.")
        if (
            self.hf_validation_proportion is not None
            and not 0.0 < self.hf_validation_proportion < 1.0
        ):
            raise ValueError("hf_validation_proportion must be between 0 and 1.")
        if self.hf_validation_dataset is not None and self.hf_validation_proportion is not None:
            raise ValueError(
                "Set either hf_validation_dataset or hf_validation_proportion, not both."
            )
        if (
            self.hf_dataset is not None
            and self.do_validation
            and self.hf_validation_dataset is None
            and self.hf_validation_proportion is None
            and not hf_dataset_supports_split(self.hf_dataset, "validation")
        ):
            raise ValueError(
                "The selected Hugging Face source has no validation split; disable validation or set one."
            )
        if (
            self.hf_dataset is not None
            and self.do_test
            and self.hf_test_dataset is None
            and not hf_dataset_supports_split(self.hf_dataset, "test")
        ):
            raise ValueError(
                "The selected Hugging Face source has no test split; disable test or set one."
            )
        if not self.do_validation and (
            self.hf_validation_dataset is not None or self.hf_validation_proportion is not None
        ):
            raise ValueError("Hugging Face validation settings require do_validation=True.")
        if not self.do_test and self.hf_test_dataset is not None:
            raise ValueError("hf_test_dataset requires do_test=True.")
        if self.seq_length <= 0:
            raise ValueError("seq_length must be greater than 0.")
        validate_sft_preprocessing_config(resolve_gpt_sft_preprocessing(self))
        if self.enable_offline_packing and self.enable_in_batch_packing:
            raise ValueError(
                "enable_offline_packing and enable_in_batch_packing are mutually exclusive."
            )
        if self.in_batch_packing_pad_to_multiple_of <= 0:
            raise ValueError("in_batch_packing_pad_to_multiple_of must be greater than 0.")
        if self.enable_global_batch_packing and self.enable_in_batch_packing:
            raise ValueError(
                "enable_global_batch_packing and enable_in_batch_packing are mutually exclusive."
            )
        if (
            self.enable_global_batch_packing
            and self.offline_packing_specs is not None
            and self.offline_packing_specs.pad_cu_seqlens
        ):
            raise ValueError(
                "offline_packing_specs.pad_cu_seqlens is for CUDA graphs, which global-batch packing does not support."
            )
        if self.global_batch_packing_pad_to_multiple_of <= 0:
            raise ValueError("global_batch_packing_pad_to_multiple_of must be greater than 0.")
        if self.enable_offline_packing and self.offline_packing_specs is None:
            raise ValueError("offline_packing_specs must be set when enable_offline_packing=True.")
        if self.enable_offline_packing and self.do_test:
            raise ValueError(
                "Offline packed SFT requires do_test=False: the test split is unpacked, "
                "but native training uses one packed-batch contract for all splits. "
                "Evaluate the test split in a separate unpacked run."
            )
        if self.offline_packing_specs is not None and not self.enable_offline_packing:
            raise ValueError(
                "enable_offline_packing must be True when offline_packing_specs is set."
            )
        if (
            self.offline_packing_specs is not None
            and self.offline_packing_specs.packed_sequence_size <= 0
        ):
            raise ValueError("offline_packing_specs.packed_sequence_size must be greater than 0.")
        if (
            self.offline_packing_specs is not None
            and self.offline_packing_specs.max_single_sequence_length is None
            and self.seq_length > self.offline_packing_specs.packed_sequence_size
        ):
            raise ValueError(
                "seq_length must not exceed offline_packing_specs.packed_sequence_size."
            )
        if self.hf_rewrite and self.offline_packing_specs is not None:
            explicit_packed_paths = (
                self.offline_packing_specs.packed_train_data_path,
                self.offline_packing_specs.packed_val_data_path,
                self.offline_packing_specs.packed_metadata_path,
            )
            if any(path is not None for path in explicit_packed_paths):
                raise ValueError(
                    "hf_rewrite cannot safely replace explicit packed data paths; use builder-managed packed paths."
                )
        validate_declarative_mapping(self.dataset_kwargs, field_name="dataset_kwargs")
        if self.dataset_kwargs is not None and "max_num_samples" in self.dataset_kwargs:
            raise ValueError(
                "Set max_train_samples directly; dataset_kwargs must not contain max_num_samples."
            )
        typed_packing_kwargs = {
            "enable_in_batch_packing",
            "in_batch_packing_pad_to_multiple_of",
        }.intersection(self.dataset_kwargs or {})
        if typed_packing_kwargs:
            keys = ", ".join(sorted(typed_packing_kwargs))
            raise ValueError(f"Set {keys} directly on GPTSFTDatasetConfig, not in dataset_kwargs.")
        if (
            self.enable_in_batch_packing
            and (self.dataset_kwargs or {}).get("get_attention_mask_from_fusion") is False
        ):
            raise ValueError("In-batch packing requires get_attention_mask_from_fusion=True.")
        semantic_kwargs = _SEMANTIC_DATASET_KWARGS.intersection(self.dataset_kwargs or {})
        if semantic_kwargs:
            keys = ", ".join(sorted(semantic_kwargs))
            if self.preprocessing is not None:
                raise ValueError(
                    f"Do not combine explicit preprocessing with deprecated semantic dataset_kwargs: {keys}."
                )
            warnings.warn(
                "SFT preprocessing through dataset_kwargs is deprecated; set preprocessing to "
                "ChatSFTPreprocessingConfig or PromptCompletionSFTPreprocessingConfig instead. "
                f"Deprecated keys: {keys}.",
                DeprecationWarning,
                stacklevel=2,
            )

    def finalize(self) -> None:
        """Validate the dataset after recipe overrides."""
        self.validate()


# =============================================================================
# Deprecated compatibility APIs
# =============================================================================


@dataclass(kw_only=True)
class FinetuningDatasetConfig(GPTSFTDatasetConfig):
    """Deprecated compatibility name for :class:`GPTSFTDatasetConfig`."""

    def __post_init__(self) -> None:
        warnings.warn(
            "FinetuningDatasetConfig is deprecated; use megatron.bridge.data.builders.GPTSFTDatasetConfig instead.",
            DeprecationWarning,
            stacklevel=2,
        )


def resolve_gpt_sft_preprocessing(config: GPTSFTDatasetConfig) -> SFTPreprocessingConfig:
    """Resolve explicit preprocessing or source-compatible legacy defaults."""
    if config.preprocessing is not None:
        return config.preprocessing
    if config.hf_dataset is not None:
        return ChatSFTPreprocessingConfig()
    return _default_gpt_sft_preprocessing()


def resolve_gpt_sft_dataset_root(config: GPTSFTDatasetConfig) -> str | Path:
    """Resolve the local artifact root for the configured source."""
    config.validate()
    if config.dataset_root is not None:
        return config.dataset_root
    if config.per_split_data_source_manifest_path is not None:
        blend_identity = _gpt_sft_blend_identity(config)
        encoded_identity = json.dumps(
            blend_identity, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        fingerprint = hashlib.sha256(encoded_identity).hexdigest()[:16]
        return get_dataset_root(f"jsonl-sft-blend-{fingerprint}")

    source = config.hf_dataset
    assert source is not None
    if config.hf_output_root is not None:
        return Path(config.hf_output_root)
    preprocessing = resolve_gpt_sft_preprocessing(config)
    materialization_identity = {
        "source": asdict(resolve_hf_dataset_source(source)),
        "validation_source": (
            asdict(resolve_hf_dataset_source(config.hf_validation_dataset))
            if config.hf_validation_dataset
            else None
        ),
        "test_source": (
            asdict(resolve_hf_dataset_source(config.hf_test_dataset))
            if config.hf_test_dataset
            else None
        ),
        "validation_proportion": config.hf_validation_proportion,
        "validation_seed": config.seed if config.hf_validation_proportion is not None else None,
        "do_validation": config.do_validation,
        "do_test": config.do_test,
        "preprocessing": asdict(preprocessing),
        "preprocessing_type": type(preprocessing).__name__,
    }
    encoded_identity = json.dumps(
        materialization_identity, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    fingerprint = hashlib.sha256(encoded_identity).hexdigest()[:16]
    resolved_source = resolve_hf_dataset_source(source)
    adapter_name = re.sub(
        r"[^A-Za-z0-9_.-]+", "-", resolved_source.schema_adapter or "native"
    ).strip("-")
    return get_dataset_root(f"hf-sft-{adapter_name}-{fingerprint}")


def normalize_gpt_sft_dataset_kwargs(config: GPTSFTDatasetConfig) -> dict[str, Any]:
    """Return runtime dataset kwargs for the selected preprocessing variant."""
    config.validate()
    dataset_kwargs = dict(config.dataset_kwargs or {})
    if config.preprocessing is None:
        if config.hf_dataset is not None:
            return {"chat": True, "use_hf_tokenizer_chat_template": True, **dataset_kwargs}
        return dataset_kwargs
    preprocessing = resolve_gpt_sft_preprocessing(config)
    if isinstance(preprocessing, ChatSFTPreprocessingConfig):
        preprocessing_kwargs = {
            "chat": True,
            "use_hf_tokenizer_chat_template": True,
            "chat_loss_mode": preprocessing.loss_mode,
        }
    else:
        preprocessing_kwargs = {"chat": False, "prompt_completion_config": preprocessing}
    return {**preprocessing_kwargs, **dataset_kwargs}


def _load_hf_examples(
    source: HFDatasetSourceConfig, preprocessing: SFTPreprocessingConfig
) -> list[dict[str, Any]]:
    return normalize_sft_examples(load_and_adapt_hf_dataset(source), preprocessing)


def _ensure_hf_output_root(root: Path) -> None:
    """Create the HF output root despite transient shared-filesystem metadata races."""
    try:
        root.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, FileNotFoundError):
        # Shared filesystems can briefly report a concurrently created parent as both existing and missing.
        for attempt in range(_SHARED_FS_DIRECTORY_RESTAT_ATTEMPTS):
            if root.is_dir():
                return
            if attempt + 1 < _SHARED_FS_DIRECTORY_RESTAT_ATTEMPTS:
                time.sleep(_SHARED_FS_DIRECTORY_RESTAT_DELAY_S)
        raise


def _write_hf_examples(
    root: Path,
    output_name: str,
    examples: list[dict[str, Any]],
    index_mapping_dir: str | None = None,
) -> None:
    output_path = root / f"{output_name}.jsonl"
    _ensure_hf_output_root(root)
    for index_path in _hf_jsonl_index_paths(output_path, index_mapping_dir):
        index_path.unlink(missing_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for example in examples:
            output_file.write(json.dumps(example, ensure_ascii=False) + "\n")
    print_rank_0(f"Prepared Hugging Face text SFT {output_name} data at {output_path}")


def _hf_jsonl_index_paths(output_path: Path, index_mapping_dir: str | None = None) -> list[Path]:
    """Return this split's memmap and global sample-map caches for rewrites."""
    from megatron.bridge.data.datasets.utils import _index_fn

    bases = {_index_fn(str(output_path), directory) for directory in (None, index_mapping_dir)}
    paths = [Path(base + suffix) for base in bases for suffix in (".npy", ".info")]
    # _get_samples_mapping keys by path/settings, not source contents. All
    # variants for this exact split become stale when its JSONL is rewritten.
    prefix = re.escape(f"{output_path.name}_{output_path.name}_indexmap_")
    pattern = re.compile(prefix + r"(?:\d+ep_)?(?:\d+mns_)?\d+msl_\d+\.\d{2}ssp_\d+s\.npy")
    directories = {output_path.parent}
    if index_mapping_dir is not None:
        directories.add(Path(index_mapping_dir))
    for directory in directories:
        if directory.is_dir():
            paths.extend(path for path in directory.iterdir() if pattern.fullmatch(path.name))
    return paths


def _remove_hf_materialized_split(
    root: Path, output_name: str, index_mapping_dir: str | None = None
) -> None:
    """Remove one materialized split and any stale memmap index sidecars."""
    output_path = root / f"{output_name}.jsonl"
    output_path.unlink(missing_ok=True)
    for index_path in _hf_jsonl_index_paths(output_path, index_mapping_dir):
        index_path.unlink(missing_ok=True)


def _needs_hf_write(config: GPTSFTDatasetConfig, root: Path, output_name: str) -> bool:
    output_path = root / f"{output_name}.jsonl"
    if output_path.exists() and not config.hf_rewrite:
        print_rank_0(
            f"Skipping Hugging Face text SFT {output_name} preparation - already exists: {output_path}"
        )
        return False
    return True


def _materialize_hf_split(
    config: GPTSFTDatasetConfig, source: HFDatasetSourceConfig, root: Path, *, output_name: str
) -> None:
    if _needs_hf_write(config, root, output_name):
        _write_hf_examples(
            root,
            output_name,
            _load_hf_examples(source, resolve_gpt_sft_preprocessing(config)),
            (config.dataset_kwargs or {}).get("index_mapping_dir"),
        )


def materialize_hf_dataset(
    config: GPTSFTDatasetConfig, root: Path, num_samples: list[int | None] | None = None
) -> None:
    """Materialize and normalize a Hugging Face source as JSONL splits."""
    source = config.hf_dataset
    if source is None:
        raise ValueError("materialize_hf_dataset requires an hf_dataset source.")
    index_mapping_dir = (config.dataset_kwargs or {}).get("index_mapping_dir")
    requested = [count != 0 for count in num_samples] if num_samples is not None else [True] * 3
    if config.hf_rewrite:
        if not config.do_validation:
            _remove_hf_materialized_split(root, "validation", index_mapping_dir)
        if not config.do_test:
            _remove_hf_materialized_split(root, "test", index_mapping_dir)

    derive_validation = (
        config.do_validation
        and config.hf_validation_proportion is not None
        and config.hf_validation_dataset is None
    )
    if derive_validation:
        write_train = requested[0] and _needs_hf_write(config, root, "training")
        write_validation = requested[1] and _needs_hf_write(config, root, "validation")
        if write_train or write_validation:
            from datasets import Dataset

            examples = _load_hf_examples(source, resolve_gpt_sft_preprocessing(config))
            # Split indices so Arrow cannot coerce heterogeneous nested JSON payloads.
            split_indices = Dataset.from_dict({"index": range(len(examples))}).train_test_split(
                test_size=config.hf_validation_proportion, seed=config.seed
            )
            if write_train:
                _write_hf_examples(
                    root,
                    "training",
                    [examples[index] for index in split_indices["train"]["index"]],
                    index_mapping_dir,
                )
            if write_validation:
                _write_hf_examples(
                    root,
                    "validation",
                    [examples[index] for index in split_indices["test"]["index"]],
                    index_mapping_dir,
                )
    elif requested[0]:
        _materialize_hf_split(config, source, root, output_name="training")

    if config.do_validation and requested[1] and not derive_validation:
        validation_source = config.hf_validation_dataset or source.with_split("validation")
        _materialize_hf_split(config, validation_source, root, output_name="validation")
    if config.do_test and requested[2]:
        test_source = config.hf_test_dataset or source.with_split("test")
        _materialize_hf_split(config, test_source, root, output_name="test")


def build_gpt_sft_split(
    path: str | Path | _GPTSFTDataBlend,
    *,
    tokenizer: MegatronTokenizer,
    seq_length: int,
    memmap_workers: int,
    seed: int,
    packed_sequence_size: int,
    pack_metadata_path: str | Path | None = None,
    pad_cu_seqlens: bool = False,
    pad_seq_to_mult: int | None = None,
    enable_in_batch_packing: bool = False,
    in_batch_packing_pad_to_multiple_of: int = 1,
    enable_global_batch_packing: bool = False,
    global_batch_packing_pad_to_multiple_of: int = 1,
    fold_alignment_padding: bool = False,
    is_test: bool = False,
    dataset_kwargs: dict[str, Any] | None = None,
) -> Any | None:
    """Build one GPT SFT split from a local JSONL or packed-data path."""
    if isinstance(path, _GPTSFTDataBlend):
        if len(path.paths) == 1:
            return build_gpt_sft_split(
                path.paths[0],
                tokenizer=tokenizer,
                seq_length=seq_length,
                memmap_workers=memmap_workers,
                seed=seed,
                packed_sequence_size=packed_sequence_size,
                pack_metadata_path=pack_metadata_path,
                pad_cu_seqlens=pad_cu_seqlens,
                pad_seq_to_mult=pad_seq_to_mult,
                enable_in_batch_packing=enable_in_batch_packing,
                in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
                enable_global_batch_packing=enable_global_batch_packing,
                global_batch_packing_pad_to_multiple_of=global_batch_packing_pad_to_multiple_of,
                fold_alignment_padding=fold_alignment_padding,
                is_test=is_test,
                dataset_kwargs=dataset_kwargs,
            )

        blend_options = dict(dataset_kwargs or {})
        blend_size = blend_options.pop("max_num_samples", None)
        source_datasets = [
            build_gpt_sft_split(
                source_path,
                tokenizer=tokenizer,
                seq_length=seq_length,
                memmap_workers=memmap_workers,
                seed=seed,
                packed_sequence_size=packed_sequence_size,
                pack_metadata_path=pack_metadata_path,
                pad_cu_seqlens=pad_cu_seqlens,
                pad_seq_to_mult=pad_seq_to_mult,
                enable_in_batch_packing=enable_in_batch_packing,
                in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
                enable_global_batch_packing=enable_global_batch_packing,
                global_batch_packing_pad_to_multiple_of=global_batch_packing_pad_to_multiple_of,
                fold_alignment_padding=fold_alignment_padding,
                is_test=is_test,
                dataset_kwargs=blend_options,
            )
            for source_path in path.paths
        ]
        missing_paths = [
            source_path
            for source_path, dataset in zip(path.paths, source_datasets)
            if dataset is None
        ]
        if missing_paths:
            missing = ", ".join(missing_paths)
            raise FileNotFoundError(f"GPT SFT blend source paths do not exist: {missing}")
        return GPTSFTBlendDataset(source_datasets, path.weights, size=blend_size, seed=seed)

    path_str = str(path)
    if is_packed_parquet_spec(path_str):
        try:
            # Retry with directory-metadata refresh: on NFS filesystems a non-producer
            # node can transiently see zero files right after rank 0 wrote them (#4207).
            path_exists = bool(resolve_packed_parquet_paths_with_retry(path_str))
        except ValueError:
            path_exists = False
    elif MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        path_exists = msc.Path(path_str).exists()
    else:
        path_exists = Path(path_str).exists()

    if not path_exists:
        print_rank_0(f"Warning: Dataset path {path} does not exist")
        return None

    is_not_packing = packed_sequence_size <= 0
    if enable_in_batch_packing and not is_not_packing:
        raise ValueError("Offline packed data cannot also use in-batch packing.")
    # Only fixed-shape boundaries (pad_cu_seqlens) read the packing metadata. Supplied
    # NumPy and Parquet packs need none otherwise.
    effective_metadata_path = pack_metadata_path if pad_cu_seqlens and not is_not_packing else None

    options = dict(dataset_kwargs or {})
    chat = options.pop("chat", False)
    chat_template = options.pop("chat_template", None)
    if chat and chat_template and is_not_packing:
        # The native tokenizer wrapper owns rendering. Keep overrides local to this split;
        # packed readers already contain rendered tokens and only consume the option.
        tokenizer = copy(tokenizer)
        tokenizer.chat_template = chat_template
    use_hf_tokenizer_chat_template = options.pop("use_hf_tokenizer_chat_template", True)
    chat_loss_mode = options.pop("chat_loss_mode", "assistant")
    tool_schemas = options.pop("tool_schemas", None)
    dataset_init_kwargs = {
        "file_path": path_str,
        "tokenizer": tokenizer,
        "max_seq_length": seq_length if is_not_packing else packed_sequence_size,
        "memmap_workers": memmap_workers,
        "hf_dataset": options.pop("hf_dataset", False),
        "global_sample_mapping": options.pop("global_sample_mapping", False),
        "add_bos": options.pop("add_bos", False),
        "add_eos": options.pop("add_eos", True),
        "add_sep": options.pop("add_sep", False),
        "seed": seed,
        "label_key": options.pop("label_key", "output"),
        "answer_only_loss": options.pop("answer_only_loss", True),
        "truncation_field": options.pop("truncation_field", "input"),
        "pad_to_max_length": options.pop("pad_to_max_length", False),
        "index_mapping_dir": options.pop("index_mapping_dir", None),
        "prompt_template": options.pop("prompt_template", "{input} {output}"),
        "truncation_method": options.pop("truncation_method", "right"),
        "get_attention_mask_from_fusion": options.pop("get_attention_mask_from_fusion", True),
        "prompt_completion_config": options.pop("prompt_completion_config", None),
        "is_test": is_test,
    }

    # Offline packed rows are split back into their sequences for the global-batch scheduler.
    packed_global_batch_kwargs = {
        "enable_global_batch_packing": enable_global_batch_packing,
        "global_batch_packing_pad_to_multiple_of": global_batch_packing_pad_to_multiple_of,
        "fold_alignment_padding": fold_alignment_padding,
    }
    if path_str.lower().endswith(".npy"):
        from megatron.bridge.data.packing.gpt_sft import GPTSFTPackedDataset

        return GPTSFTPackedDataset(
            pack_metadata_file_path=effective_metadata_path,
            pad_cu_seqlens=pad_cu_seqlens,
            pad_seq_to_mult=pad_seq_to_mult,
            **packed_global_batch_kwargs,
            **dataset_init_kwargs,
            **options,
        )

    if is_packed_parquet_spec(path_str):
        from megatron.bridge.data.packing.parquet import GPTSFTPackedParquetDataset

        return GPTSFTPackedParquetDataset(
            pack_metadata_file_path=effective_metadata_path,
            pad_cu_seqlens=pad_cu_seqlens,
            pad_seq_to_mult=pad_seq_to_mult,
            **packed_global_batch_kwargs,
            **dataset_init_kwargs,
            **options,
        )

    if chat:
        return GPTSFTChatDataset(
            **dataset_init_kwargs,
            use_hf_tokenizer_chat_template=use_hf_tokenizer_chat_template,
            loss_mode=chat_loss_mode,
            tool_schemas=tool_schemas,
            enable_in_batch_packing=enable_in_batch_packing,
            in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
            enable_global_batch_packing=enable_global_batch_packing,
            global_batch_packing_pad_to_multiple_of=global_batch_packing_pad_to_multiple_of,
            fold_alignment_padding=fold_alignment_padding,
            **options,
        )
    return GPTSFTDataset(
        **dataset_init_kwargs,
        enable_in_batch_packing=enable_in_batch_packing,
        in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
        enable_global_batch_packing=enable_global_batch_packing,
        global_batch_packing_pad_to_multiple_of=global_batch_packing_pad_to_multiple_of,
        fold_alignment_padding=fold_alignment_padding,
        **options,
    )


class GPTSFTDatasetBuilder:
    """Runtime builder for :class:`GPTSFTDatasetConfig`.

    The config remains serializable and declarative. This builder resolves the
    selected source, performs any Hugging Face materialization or offline
    packing, and constructs the runtime GPT SFT datasets.

    Args:
        config: Serializable GPT SFT dataset configuration.
        tokenizer: Tokenizer used to preprocess text.
    """

    def __init__(self, config: GPTSFTDatasetConfig, tokenizer: MegatronTokenizer) -> None:
        if tokenizer is None:
            raise ValueError("GPTSFTDatasetBuilder requires an initialized tokenizer.")
        config.validate()
        dataset_root = resolve_gpt_sft_dataset_root(config)
        self._source_root = Path(dataset_root) if config.hf_dataset is not None else None
        self._split_blends = _load_gpt_sft_data_blends(config)

        if MultiStorageClientFeature.is_enabled():
            msc = MultiStorageClientFeature.import_package()
            self.dataset_root = msc.Path(dataset_root)
        else:
            self.dataset_root = Path(dataset_root)
        self.tokenizer = tokenizer
        self.config = config
        self.seq_length = config.seq_length
        self.seed = config.seed
        self.memmap_workers = config.memmap_workers
        self.max_train_samples = config.max_train_samples
        self.enable_in_batch_packing = config.enable_in_batch_packing
        self.in_batch_packing_pad_to_multiple_of = config.in_batch_packing_pad_to_multiple_of
        self.enable_global_batch_packing = config.enable_global_batch_packing
        self.global_batch_packing_pad_to_multiple_of = (
            config.global_batch_packing_pad_to_multiple_of
        )
        self.fold_alignment_padding = config.fold_alignment_padding
        self.enable_offline_packing = config.enable_offline_packing
        self.offline_packing_specs = config.offline_packing_specs
        self.packed_sequence_size = (
            -1
            if config.offline_packing_specs is None
            else config.offline_packing_specs.packed_sequence_size
        )
        self._max_single_sequence_length = (
            None
            if config.offline_packing_specs is None
            else config.offline_packing_specs.max_single_sequence_length
        )
        self.dataset_kwargs = normalize_gpt_sft_dataset_kwargs(config)
        self._pad_cu_seqlens = (
            False
            if config.offline_packing_specs is None
            else config.offline_packing_specs.pad_cu_seqlens
        )
        self._pad_seq_to_mult = (
            None
            if config.offline_packing_specs is None
            else config.offline_packing_specs.pad_seq_to_mult
        )
        self._num_tokenizer_workers = (
            -1
            if config.offline_packing_specs is None
            else config.offline_packing_specs.num_tokenizer_workers
        )
        self._rewrite_packed_data = config.hf_dataset is not None and config.hf_rewrite
        self._packing_fingerprint = _packing_fingerprint(config, config.dataset_kwargs, tokenizer)

        self.do_validation = config.do_validation
        self.do_test = config.do_test

        print_rank_0(f"Building GPTSFTDatasetBuilder with root={self.dataset_root}")

        if self.packed_sequence_size > 0:
            print_rank_0(f"Using packed sequences with size {self.packed_sequence_size}")

    def prepare_data(self, num_samples: list[int | None] | None = None) -> None:
        """Materialize the selected source and prepare packed data if needed.

        Call this entry point on one rank before dataset construction. It is
        also used by the standalone pre-packing script.
        """
        if self.config.hf_dataset is not None:
            assert self._source_root is not None
            materialize_hf_dataset(self.config, self._source_root, num_samples)
        self.prepare_packed_data(num_samples)

    def prepare_packed_data(self, num_samples: list[int | None] | None = None) -> None:
        """Prepare packed sequence data files if configured.

        Skips preparation if:
        - packed_sequence_size <= 0 (packing disabled)
        - packed data files already exist (parquet or legacy .npy), unless
          ``hf_rewrite`` requested regeneration
        """
        if self.packed_sequence_size <= 0:
            return

        if self._rewrite_packed_data:
            metadata_path = self.pack_metadata
            if metadata_path.exists():
                with metadata_path.open("w") as metadata_file:
                    json.dump([], metadata_file)
            if not self.do_validation:
                self._remove_packed_path(self.validation_path_packed)

        if num_samples is None or num_samples[0] != 0:
            self._prepare_packed_split(
                split_name="training",
                packed_path=self.train_path_packed,
                input_path=self.train_path,
            )

        if not self.do_validation or (num_samples is not None and num_samples[1] == 0):
            return

        self._prepare_packed_split(
            split_name="validation",
            packed_path=self.validation_path_packed,
            input_path=self.validation_path,
        )

    def _prepare_packed_split(
        self, split_name: str, packed_path: Union[str, Path], input_path: Path | _GPTSFTDataBlend
    ) -> None:
        """Prepare a single packed data split if it doesn't already exist.

        Args:
            split_name: Name of the split (for logging).
            packed_path: Output path for the packed data.
            input_path: Input path to the raw dataset.
        """
        from megatron.bridge.data.packing.offline import prepare_gpt_sft_packed_data

        if self._packed_path_exists(packed_path) and not self._rewrite_packed_data:
            print_rank_0(
                f"Skipping packed {split_name} data preparation - already exists: {packed_path}"
            )
            return

        packed_path_str = str(packed_path)
        if packed_path_str.lower().endswith(".npy"):
            warnings.warn(
                "Automatic .npy packed sequence preparation is deprecated and will be removed in the next release. "
                "Please use packed parquet format instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            return

        print_rank_0(f"Preparing packed {split_name} data at {packed_path}")
        prepare_gpt_sft_packed_data(
            input_path=input_path,
            output_path=packed_path,
            output_metadata_path=self.pack_metadata,
            packed_sequence_size=self.packed_sequence_size,
            tokenizer=self.tokenizer,
            max_seq_length=self._max_single_sequence_length or self.seq_length,
            seed=self.seed,
            dataset_kwargs=self.dataset_kwargs,
            pad_seq_to_mult=self._pad_seq_to_mult,
            num_tokenizer_workers=self._num_tokenizer_workers,
            dataset_builder=build_gpt_sft_split,
        )

    def _packed_path_exists(self, path: Union[str, Path]) -> bool:
        """Check if a packed data path exists.

        For .npy files: check file exists
        For packed parquet specs: check if resolution returns non-empty

        Args:
            path: The path to check

        Returns:
            True if the packed data exists
        """
        path_str = str(path)

        # For packed parquet specs, check if resolution returns files
        if is_packed_parquet_spec(path_str):
            try:
                resolved = resolve_packed_parquet_paths(path_str)
                return len(resolved) > 0
            except ValueError:
                return False

        # For .npy or other files, check existence
        if MultiStorageClientFeature.is_enabled():
            msc = MultiStorageClientFeature.import_package()
            return msc.Path(path_str).is_file()
        else:
            return Path(path_str).is_file()

    def _remove_packed_path(self, path: Union[str, Path]) -> None:
        """Remove one builder-managed packed artifact if it exists."""
        path_str = str(path)
        if MultiStorageClientFeature.is_enabled():
            msc = MultiStorageClientFeature.import_package()
            path_obj = msc.Path(path_str)
            if path_obj.exists():
                path_obj.unlink()
        else:
            Path(path_str).unlink(missing_ok=True)

    def build(self, num_samples: list[int | None] | None = None) -> list[Optional[Any]]:
        """Build train, validation, and test datasets.

        This method creates the necessary datasets based on the configuration.
        It first ensures data preparation (e.g., packing) is done (on rank 0),
        then builds the datasets potentially using the prepared files.

        Returns:
            A list containing the train, validation, and test datasets.
            Elements can be None if the corresponding data file doesn't exist
            or if dataset building is skipped for the split.
        """
        # Dataset-root resolution runs on every rank. Wait for those mkdir calls to
        # finish before rank 0 materializes files in the shared root.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Prepare packed data if needed
        if get_rank_safe() == 0:
            self.prepare_data(num_samples)

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # This needs to be called on all ranks
        datasets: list[Optional[Any]] = self._build_datasets(num_samples)
        return datasets

    def _build_datasets(self, num_samples: list[int | None] | None = None) -> list[Optional[Any]]:
        """Internal method to build all datasets.

        Returns:
            list[Optional[Any]]: The train, validation, and test datasets.
        """
        counts = num_samples if num_samples is not None else [self.max_train_samples, None, None]

        def options(index: int) -> dict[str, Any]:
            if num_samples is not None:
                return {**self.dataset_kwargs, "max_num_samples": counts[index]}
            return (
                {"max_num_samples": self.max_train_samples, **self.dataset_kwargs}
                if index == 0
                else self.dataset_kwargs
            )

        train_ds = (
            build_gpt_sft_split(
                self.train_path if self.packed_sequence_size <= 0 else self.train_path_packed,
                tokenizer=self.tokenizer,
                seq_length=self.seq_length,
                memmap_workers=self.memmap_workers,
                seed=self.seed,
                packed_sequence_size=self.packed_sequence_size,
                pack_metadata_path=None if self.packed_sequence_size <= 0 else self.pack_metadata,
                pad_cu_seqlens=self._pad_cu_seqlens,
                pad_seq_to_mult=self._pad_seq_to_mult,
                enable_in_batch_packing=self.enable_in_batch_packing,
                in_batch_packing_pad_to_multiple_of=self.in_batch_packing_pad_to_multiple_of,
                enable_global_batch_packing=self.enable_global_batch_packing,
                global_batch_packing_pad_to_multiple_of=self.global_batch_packing_pad_to_multiple_of,
                fold_alignment_padding=self.fold_alignment_padding,
                dataset_kwargs=options(0),
            )
            if counts[0] != 0
            else None
        )

        if self.do_validation and counts[1] != 0:
            valid_ds = build_gpt_sft_split(
                (
                    self.validation_path
                    if self.packed_sequence_size <= 0
                    else self.validation_path_packed
                ),
                tokenizer=self.tokenizer,
                seq_length=self.seq_length,
                memmap_workers=self.memmap_workers,
                seed=self.seed,
                packed_sequence_size=self.packed_sequence_size,
                pack_metadata_path=None if self.packed_sequence_size <= 0 else self.pack_metadata,
                pad_cu_seqlens=self._pad_cu_seqlens,
                pad_seq_to_mult=self._pad_seq_to_mult,
                enable_in_batch_packing=self.enable_in_batch_packing,
                in_batch_packing_pad_to_multiple_of=self.in_batch_packing_pad_to_multiple_of,
                enable_global_batch_packing=self.enable_global_batch_packing,
                global_batch_packing_pad_to_multiple_of=self.global_batch_packing_pad_to_multiple_of,
                fold_alignment_padding=self.fold_alignment_padding,
                is_test=True,
                dataset_kwargs=options(1),
            )
        else:
            valid_ds = None

        if self.do_test and counts[2] != 0:
            test_ds = build_gpt_sft_split(
                self.test_path,
                tokenizer=self.tokenizer,
                seq_length=self.seq_length,
                memmap_workers=self.memmap_workers,
                seed=self.seed,
                packed_sequence_size=-1,
                enable_in_batch_packing=self.enable_in_batch_packing,
                in_batch_packing_pad_to_multiple_of=self.in_batch_packing_pad_to_multiple_of,
                enable_global_batch_packing=self.enable_global_batch_packing,
                global_batch_packing_pad_to_multiple_of=self.global_batch_packing_pad_to_multiple_of,
                fold_alignment_padding=self.fold_alignment_padding,
                is_test=True,
                dataset_kwargs=options(2),
            )
        else:
            test_ds = None

        return [train_ds, valid_ds, test_ds]

    @property
    def train_path(self) -> Path | _GPTSFTDataBlend:
        """Training JSONL path or resolved multi-source blend."""
        if self._split_blends:
            return self._split_blends["train"]
        return self.dataset_root / "training.jsonl"

    @property
    def default_pack_path(self) -> Path:
        """The default directory path for storing packed sequence files.

        Constructed based on the dataset root and tokenizer model name.
        Creates the directory if it doesn't exist.

        Returns:
            The Path object for the default packing directory.
        """
        tokenizer_model_name = self._extract_tokenizer_model_name()
        default_pack_path = (
            self.dataset_root
            / "packed"
            / (
                f"{tokenizer_model_name}_pad_seq_to_mult{self._pad_seq_to_mult}_sft_{self._packing_fingerprint}"
            )
        )
        if not default_pack_path.exists():
            try:
                # Shared filesystems can expose stale parent-dir state despite exist_ok=True.
                default_pack_path.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, FileNotFoundError):
                pass
            logger.info(f"Using default path for packing files: {str(default_pack_path)}")

        return default_pack_path

    @property
    def pack_metadata(self) -> Path:
        """Path to the metadata file for packed sequences.

        Determined by `offline_packing_specs` or defaults based on the
        `default_pack_path` and `packed_sequence_size`.

        Returns:
            The Path object for the packed sequence metadata file.

        Raises:
            ValueError: If packed sequences are not configured.
        """
        if self.packed_sequence_size > 0:
            if self.offline_packing_specs.packed_metadata_path is not None:
                path = self.offline_packing_specs.packed_metadata_path
                if MultiStorageClientFeature.is_enabled():
                    return MultiStorageClientFeature.import_package().Path(str(path))
                return Path(path)
            return self.default_pack_path / f"{self.packed_sequence_size}_metadata.jsonl"
        else:
            raise ValueError("pack_metadata invalid since packed sequence size is not specified.")

    @property
    def train_path_packed(self) -> Path:
        """Path to the packed training dataset file.

        Determined by `offline_packing_specs` or defaults based on the
        `default_pack_path` and `packed_sequence_size`.

        Returns:
            The Path object for the packed training data file.

        Raises:
            ValueError: If packed sequences are not configured.
        """
        if self.packed_sequence_size > 0:
            if self.offline_packing_specs.packed_train_data_path is not None:
                return self.offline_packing_specs.packed_train_data_path
            return self.default_pack_path / f"training_{self.packed_sequence_size}.idx.parquet"
        else:
            raise ValueError(
                "`train_path_packed` invalid since packed sequence size is not specified."
            )

    @property
    def validation_path_packed(self) -> Path:
        """Path to the packed validation dataset file.

        Determined by `offline_packing_specs` or defaults based on the
        `default_pack_path` and `packed_sequence_size`.

        Returns:
            The Path object for the packed validation data file.

        Raises:
            ValueError: If packed sequences are not configured.
        """
        if self.packed_sequence_size > 0:
            if self.offline_packing_specs.packed_val_data_path is not None:
                return self.offline_packing_specs.packed_val_data_path
            return self.default_pack_path / f"validation_{self.packed_sequence_size}.idx.parquet"
        else:
            raise ValueError(
                "`validation_path_packed` invalid since packed sequence size is not specified."
            )

    @property
    def validation_path(self) -> Path | _GPTSFTDataBlend:
        """Validation JSONL path or resolved multi-source blend."""
        if self._split_blends:
            return self._split_blends["valid"]
        return self.dataset_root / "validation.jsonl"

    @property
    def test_path(self) -> Path | _GPTSFTDataBlend:
        """Test JSONL path or resolved multi-source blend."""
        if self._split_blends:
            return self._split_blends["test"]
        return self.dataset_root / "test.jsonl"

    def _extract_tokenizer_model_name(self) -> str:
        """Automatically get the model name from model path."""
        # Legacy tokenizer compatibility
        tokenizer_cls = HuggingFaceTokenizer
        tokenizer_instance = getattr(self.tokenizer, "_tokenizer", self.tokenizer)

        if (
            self.offline_packing_specs
            and self.offline_packing_specs.tokenizer_model_name is not None
        ):
            return self.offline_packing_specs.tokenizer_model_name
        elif isinstance(tokenizer_instance, tokenizer_cls):
            name = self.tokenizer.path

            if name.endswith("context/nemo_tokenizer"):
                # NEMO_HOME/hf_org/hf_model/context/nemo_tokenizer => hf_org--hf_model
                tokenizer_model_name = "--".join(name.split("/")[-4:-2])
            elif name.endswith("nemo_tokenizer"):
                # NEMO_HOME/hf_org/hf_model/nemo_tokenizer => hf_org--hf_model
                tokenizer_model_name = "--".join(name.split("/")[-3:-1])
            else:
                # hf_org/hf_model => hf_org--hf_model
                tokenizer_model_name = name.replace("/", "--")
            return tokenizer_model_name
        else:
            identifiers = getattr(self.tokenizer, "unique_identifiers", None)
            if not isinstance(identifiers, dict):
                identifiers = {
                    "class": f"{type(self.tokenizer).__module__}.{type(self.tokenizer).__qualname__}"
                }
            encoded_identifiers = json.dumps(
                identifiers, sort_keys=True, separators=(",", ":"), default=str
            )
            fingerprint = hashlib.sha256(encoded_identifiers.encode("utf-8")).hexdigest()[:12]
            return f"unknown_tokenizer_{fingerprint}"


def gpt_sft_train_valid_test_datasets_provider(
    train_val_test_num_samples: list[int],
    dataset_config: GPTSFTDatasetConfig,
    tokenizer: MegatronTokenizer | None = None,
    pg_collection: ProcessGroupCollection | None = None,
    *,
    native_context: DatasetBuildContext | None = None,
) -> tuple[Any | None, Any | None, Any | None]:
    """Build text-only SFT datasets through the canonical runtime builder."""
    del pg_collection
    config = dataset_config
    if native_context is not None:
        config.check_native_packing()
        train_val_test_num_samples = native_context.sample_counts
        tokenizer = native_context.tokenizer
        config = replace(
            config, dataset_kwargs={**(config.dataset_kwargs or {}), "pad_to_max_length": True}
        )
        if getattr(native_context.dataloader, "dataloader_type", None) == "cyclic":
            train_val_test_num_samples = [
                None if count is None or count > 0 else 0 for count in train_val_test_num_samples
            ]
    if tokenizer is None:
        raise ValueError("GPTSFTDatasetBuilder requires an initialized tokenizer.")
    datasets = tuple(GPTSFTDatasetBuilder(config, tokenizer).build(train_val_test_num_samples))
    if native_context is not None:
        return with_native_sft_collators(datasets, dataset_config)
    return datasets


# =============================================================================
# Deprecated compatibility APIs
# =============================================================================


class FinetuningDatasetBuilder(GPTSFTDatasetBuilder):
    """Deprecated constructor-compatible adapter for :class:`GPTSFTDatasetBuilder`."""

    def __init__(
        self,
        dataset_root: str | Path,
        tokenizer: MegatronTokenizer,
        seq_length: int = 2048,
        seed: int = 1234,
        memmap_workers: int = 1,
        max_train_samples: int | None = None,
        enable_offline_packing: bool = False,
        offline_packing_specs: PackedSequenceSpecs | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        do_validation: bool = True,
        do_test: bool = True,
    ) -> None:
        legacy_dataset_kwargs = dict(dataset_kwargs or {})
        validate_declarative_mapping(legacy_dataset_kwargs, field_name="dataset_kwargs")
        warnings.warn(
            "FinetuningDatasetBuilder is deprecated; use megatron.bridge.data.builders.GPTSFTDatasetBuilder instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            config=GPTSFTDatasetConfig(
                dataset_root=dataset_root,
                seq_length=seq_length,
                seed=seed,
                memmap_workers=memmap_workers,
                max_train_samples=max_train_samples,
                enable_offline_packing=enable_offline_packing,
                offline_packing_specs=offline_packing_specs,
                dataset_kwargs=legacy_dataset_kwargs,
                do_validation=do_validation,
                do_test=do_test,
            ),
            tokenizer=tokenizer,
        )
