# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/builders/direct_hf_sft.py
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Serializable config and runtime builder for direct Hugging Face SFT."""

import importlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import torch
from transformers import AutoProcessor, AutoTokenizer

from megatron.bridge.data.base import (
    DatasetBuildContext,
    DatasetConfig,
    validate_declarative_mapping,
)
from megatron.bridge.data.collators.sft import (
    text_chat_collate_fn,
    text_prompt_completion_collate_fn,
)
from megatron.bridge.data.conversation_processing import (
    get_processor_tokenizer,
    is_text_only_chat_example,
)
from megatron.bridge.data.datasets.direct_sft import DirectSFTDataset
from megatron.bridge.data.sft_processing import (
    ChatSFTPreprocessingConfig,
    PromptCompletionSFTPreprocessingConfig,
    SFTPreprocessingConfig,
    is_text_only_prompt_completion_example,
    normalize_sft_example,
    normalize_sft_examples,
    validate_sft_preprocessing_config,
)
from megatron.bridge.data.sources.hf import (
    HFDatasetSourceConfig,
    as_hf_dataset_source,
    hf_dataset_supports_split,
    load_and_adapt_hf_dataset,
    load_and_adapt_hf_dataset_lazily,
    load_and_blend_hf_datasets,
    prepare_hf_dataset_sources,
    resolve_blend_weights,
)
from megatron.bridge.models.hf_pretrained.utils import is_safe_repo
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tokenizers.base_tokenizer import MegatronTokenizerBase as MegatronTokenizer

logger = logging.getLogger(__name__)

CollateFunction = Callable[..., dict[str, torch.Tensor]]
_DEEPSEEK_V4_TOKENIZER_SIZE = 129280
_DEEPSEEK_V4_ASSISTANT_TOKEN = "<｜Assistant｜>"
_DEEPSEEK_V4_ASSISTANT_TOKEN_ID = 128804


@dataclass(kw_only=True)
class DirectHFSFTDatasetConfig(DatasetConfig):
    """Serializable configuration for direct Hugging Face SFT datasets.

    Chat preprocessing is the compatibility default for multimodal and
    conversation sources. New text recipes should select chat or paired-text
    preprocessing explicitly.

    ``source`` takes one source or a list of them. A list blends the training
    rows across the sources, weighted by ``source_weights``.

    ``lazy_examples`` keeps each split as its memory-mapped Hugging Face dataset
    and adapts a row when it is read, instead of holding every row as Python
    objects in each rank (a one-source training split only).

    ``hf_processor_class`` names the processor class that loads ``hf_processor_path``,
    as an import path such as ``"package.module.ProcessorClass"``. By default
    ``AutoProcessor`` chooses the class from the checkpoint's model type; naming
    it keeps a recipe on its processor when a Transformers release registers a
    different class for that model type.
    """

    trust_remote_code: bool | None = None
    """Trust policy for this dataset\'s Hugging Face processor."""
    seq_length: int
    source: HFDatasetSourceConfig | list[HFDatasetSourceConfig]
    source_weights: list[float] | None = None
    blend_seed: int = 1234
    validation_source: HFDatasetSourceConfig | None = None
    test_source: HFDatasetSourceConfig | None = None
    preprocessing: SFTPreprocessingConfig = field(default_factory=ChatSFTPreprocessingConfig)
    hf_processor_path: str | None = None
    hf_processor_class: str | None = None
    hf_processor_kwargs: dict[str, Any] | None = None
    do_validation: bool = True
    do_test: bool = True
    skip_getting_attention_mask_from_dataset: bool = True
    enable_in_batch_packing: bool = False
    defer_in_batch_packing_to_step: bool = False
    pad_to_max_length: bool = False
    pad_to_multiple_of: int = 128
    in_batch_packing_pad_to_multiple_of: int = 1
    lazy_examples: bool = False
    megatron_mimo_scalable_dp: bool = False
    megatron_mimo_intra_microbatch_reorder: bool = False
    # Reorder cost = encoder_weight * image patches + language_weight * real tokens; only the ratio matters.
    megatron_mimo_reorder_encoder_cost_weight: float = 1.0
    megatron_mimo_reorder_language_cost_weight: float = 0.0
    megatron_mimo_reorder_overlap: bool = True
    megatron_mimo_reorder_window_size: int = 1

    def build_datasets(self, context: DatasetBuildContext) -> tuple[Any, Any, Any]:
        """Preserve the native loader context when dispatching this builder."""
        return DirectHFSFTDatasetBuilder(self).build(context)

    def validate(self) -> None:
        """Validate declarative source and dataset settings."""
        if self.seq_length <= 0:
            raise ValueError("seq_length must be greater than 0.")
        validate_sft_preprocessing_config(self.preprocessing)
        self._validate_sources()
        if self.do_validation and self.validation_source is not None:
            self._resolved_split_source(self.validation_source).validate()
        if self.do_test and self.test_source is not None:
            self._resolved_split_source(self.test_source).validate()
        if self.hf_processor_path is not None and not self.hf_processor_path.strip():
            raise ValueError("hf_processor_path must be a non-empty string when set.")
        if self.megatron_mimo_intra_microbatch_reorder:
            if not self.megatron_mimo_scalable_dp:
                raise ValueError(
                    "megatron_mimo_intra_microbatch_reorder requires megatron_mimo_scalable_dp=True; the "
                    "per-sample exchange rebalances canonical-grid shards."
                )
            if (
                self.megatron_mimo_reorder_encoder_cost_weight < 0
                or self.megatron_mimo_reorder_language_cost_weight < 0
            ):
                raise ValueError("megatron_mimo_reorder_*_cost_weight must be >= 0.")
            if (
                self.megatron_mimo_reorder_encoder_cost_weight == 0
                and self.megatron_mimo_reorder_language_cost_weight == 0
            ):
                raise ValueError(
                    "megatron_mimo_intra_microbatch_reorder requires megatron_mimo_reorder_encoder_cost_weight > 0 "
                    "or megatron_mimo_reorder_language_cost_weight > 0; a zero cost has nothing to balance."
                )
            if self.megatron_mimo_reorder_window_size < 1:
                raise ValueError("megatron_mimo_reorder_window_size must be >= 1.")
        validate_declarative_mapping(self.hf_processor_kwargs, field_name="hf_processor_kwargs")
        if self.hf_processor_class is not None:
            module_name, _, class_name = self.hf_processor_class.rpartition(".")
            if not module_name or not class_name:
                raise ValueError(
                    "hf_processor_class must be an import path such as 'package.module.Class', "
                    f"got {self.hf_processor_class!r}."
                )
            if self.hf_processor_path is None:
                raise ValueError("hf_processor_class requires hf_processor_path.")
        if self.hf_processor_kwargs is not None and "trust_remote_code" in self.hf_processor_kwargs:
            raise ValueError(
                "hf_processor_kwargs must not override trust_remote_code; use the dataset trust policy instead."
            )
        if self.pad_to_multiple_of <= 0:
            raise ValueError("pad_to_multiple_of must be greater than 0.")
        if self.in_batch_packing_pad_to_multiple_of <= 0:
            raise ValueError("in_batch_packing_pad_to_multiple_of must be greater than 0.")
        if self.lazy_examples and (
            len(self.training_sources) > 1 or self.source_weights is not None
        ):
            raise ValueError("lazy_examples supports one training source without source_weights.")

    @property
    def training_sources(self) -> list[HFDatasetSourceConfig]:
        """The sources the training rows are drawn from, blended or not."""
        sources = self.source if isinstance(self.source, list) else [self.source]
        return [as_hf_dataset_source(source) for source in sources]

    @property
    def split_source(self) -> HFDatasetSourceConfig | None:
        """The source that derives validation and test splits, if one is unambiguous."""
        sources = self.training_sources
        return sources[0] if len(sources) == 1 else None

    def _validate_sources(self) -> None:
        """Validate the training sources and any blend weights."""
        sources = self.training_sources
        if isinstance(self.source, list) or self.source_weights is not None:
            resolve_blend_weights(sources, self.source_weights)
            # random.Random(None) reseeds from system entropy, so an unset seed
            # would give every rank and every rebuild a different blend order.
            if not isinstance(self.blend_seed, int) or isinstance(self.blend_seed, bool):
                raise ValueError(f"blend_seed must be an integer, got {self.blend_seed!r}.")
        for entry in sources:
            entry.validate()

        if len(sources) > 1:
            for name, split_source in (
                ("validation_source", self.validation_source),
                ("test_source", self.test_source),
            ):
                enabled = self.do_validation if name == "validation_source" else self.do_test
                if enabled and split_source is None:
                    raise ValueError(
                        f"A blended source has no single split to derive from; set {name} or disable that split."
                    )

    def _resolved_split_source(self, split_source: HFDatasetSourceConfig) -> HFDatasetSourceConfig:
        """Resolve inherited adapter arguments without changing either source."""
        split_source = as_hf_dataset_source(split_source)
        source = self.split_source
        if (
            source is None
            or split_source.dataset_name != source.dataset_name
            or not source.adapter_kwargs
        ):
            return split_source
        split_adapter_kwargs = dict(split_source.adapter_kwargs or {})
        for key, value in source.adapter_kwargs.items():
            if split_adapter_kwargs.get(key) is None:
                split_adapter_kwargs[key] = value
        return replace(split_source, adapter_kwargs=split_adapter_kwargs)

    def finalize(self) -> None:
        """Commit source normalization and inherited split-adapter settings."""
        self.validate()
        self.source = (
            self.training_sources if isinstance(self.source, list) else self.training_sources[0]
        )
        if self.validation_source is not None:
            self.validation_source = self._resolved_split_source(self.validation_source)
        if self.test_source is not None:
            self.test_source = self._resolved_split_source(self.test_source)


def normalize_direct_hf_sft_processor(processor: Any) -> Any:
    """Ensure the runtime tokenizer can pad batched conversation text."""
    tokenizer = get_processor_tokenizer(processor)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return processor

    eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token is not None:
        tokenizer.pad_token = eos_token
    else:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            tokenizer.pad_token_id = eos_token_id
    return processor


def load_direct_hf_sft_processor(config: DirectHFSFTDatasetConfig, tokenizer: Any | None) -> Any:
    """Load the configured HF processor or adapt the training tokenizer."""
    if config.hf_processor_path is None:
        if tokenizer is None:
            raise ValueError(
                "hf_processor_path must be set when no tokenizer is available in build context."
            )
        return normalize_direct_hf_sft_processor(get_processor_tokenizer(tokenizer))

    trust_remote_code = is_safe_repo(
        trust_remote_code=config.trust_remote_code, hf_path=config.hf_processor_path
    )
    processor_kwargs = dict(config.hf_processor_kwargs or {})
    if config.hf_processor_class is not None:
        module_name, _, class_name = config.hf_processor_class.rpartition(".")
        processor_class = getattr(importlib.import_module(module_name), class_name)
        return normalize_direct_hf_sft_processor(
            processor_class.from_pretrained(
                config.hf_processor_path, trust_remote_code=trust_remote_code, **processor_kwargs
            )
        )
    try:
        return normalize_direct_hf_sft_processor(
            AutoProcessor.from_pretrained(
                config.hf_processor_path, trust_remote_code=trust_remote_code, **processor_kwargs
            )
        )
    except (OSError, ValueError):
        logger.debug(
            "AutoProcessor.from_pretrained failed for %s; falling back to AutoTokenizer.",
            config.hf_processor_path,
            exc_info=True,
        )
        return normalize_direct_hf_sft_processor(
            AutoTokenizer.from_pretrained(
                config.hf_processor_path, trust_remote_code=trust_remote_code, **processor_kwargs
            )
        )


def load_direct_hf_sft_examples(
    source: HFDatasetSourceConfig, preprocessing: SFTPreprocessingConfig
) -> list[dict[str, Any]]:
    """Load and normalize one declarative Hugging Face source."""
    return normalize_sft_examples(load_and_adapt_hf_dataset(source), preprocessing)


def load_direct_hf_sft_examples_lazily(
    source: HFDatasetSourceConfig, preprocessing: SFTPreprocessingConfig
) -> Sequence[dict[str, Any]]:
    """Like :func:`load_direct_hf_sft_examples`, but adapt and normalize each row on access."""
    return load_and_adapt_hf_dataset_lazily(
        source, partial(normalize_sft_example, preprocessing=preprocessing)
    )


def _load_split_examples(
    config: "DirectHFSFTDatasetConfig", source: HFDatasetSourceConfig
) -> Sequence[dict[str, Any]]:
    load = (
        load_direct_hf_sft_examples_lazily if config.lazy_examples else load_direct_hf_sft_examples
    )
    return load(source, config.preprocessing)


def select_direct_hf_sft_collate(
    examples: Sequence[dict[str, Any]],
    preprocessing: SFTPreprocessingConfig | None = None,
    collate_impl: CollateFunction | None = None,
) -> CollateFunction | None:
    """Select a shared text collator for the explicit preprocessing variant."""
    if collate_impl is not None:
        return collate_impl
    preprocessing = preprocessing or ChatSFTPreprocessingConfig()
    validate_sft_preprocessing_config(preprocessing)
    if isinstance(preprocessing, ChatSFTPreprocessingConfig):
        if all(is_text_only_chat_example(example) for example in examples):
            return partial(text_chat_collate_fn, loss_mode=preprocessing.loss_mode)
        if preprocessing.loss_mode != "assistant":
            raise ValueError(
                "Multimodal direct-HF collators currently support only assistant chat loss."
            )
        return None
    if all(is_text_only_prompt_completion_example(example, preprocessing) for example in examples):
        return partial(text_prompt_completion_collate_fn, preprocessing=preprocessing)
    raise ValueError("Prompt-completion preprocessing supports text-only examples.")


def _model_collate_key(processor: Any) -> str:
    tokenizer = get_processor_tokenizer(processor)
    name_or_path = getattr(tokenizer, "name_or_path", "")
    convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
    try:
        has_deepseek_v4_fingerprint = len(tokenizer) == _DEEPSEEK_V4_TOKENIZER_SIZE and (
            callable(convert_tokens_to_ids)
            and convert_tokens_to_ids(_DEEPSEEK_V4_ASSISTANT_TOKEN)
            == _DEEPSEEK_V4_ASSISTANT_TOKEN_ID
        )
    except TypeError:
        has_deepseek_v4_fingerprint = False
    if (
        isinstance(name_or_path, str)
        and "deepseek-v4" in name_or_path.lower().replace("_", "-")
        and has_deepseek_v4_fingerprint
    ):
        return "deepseek-v4"
    return type(processor).__name__


def load_direct_hf_sft_train_examples(config: DirectHFSFTDatasetConfig) -> Sequence[dict[str, Any]]:
    """Load the training rows, blending them when the config names several sources."""
    sources = config.training_sources
    if len(sources) == 1 and config.source_weights is None:
        return _load_split_examples(config, sources[0])
    rows = load_and_blend_hf_datasets(sources, config.source_weights, seed=config.blend_seed)
    return normalize_sft_examples(rows, config.preprocessing)


def build_direct_hf_sft_split(
    config: DirectHFSFTDatasetConfig,
    source: HFDatasetSourceConfig,
    target_length: int | None,
    processor: Any,
    *,
    collate_impl: CollateFunction | None = None,
    examples: Sequence[dict[str, Any]] | None = None,
) -> DirectSFTDataset | None:
    """Build a split; None uses all prepared examples, zero disables it."""
    if target_length is not None and target_length <= 0:
        return None
    from megatron.bridge.data.collators.registry import (
        always_use_model_collate,
        resolve_model_collate,
    )

    if examples is None:
        examples = _load_split_examples(config, source)
    if not len(examples):
        raise ValueError("The requested direct-HF SFT split contains no examples.")
    if target_length is None:
        target_length = len(examples)
    selected_collate: CollateFunction | None
    collate_key = _model_collate_key(processor)
    if collate_impl is None and always_use_model_collate(collate_key):
        if not isinstance(config.preprocessing, ChatSFTPreprocessingConfig):
            raise ValueError(
                f"Processor type '{type(processor).__name__}' requires chat preprocessing through its "
                "model-owned collator."
            )
        if collate_key == "deepseek-v4":
            selected_collate = partial(
                resolve_model_collate(collate_key), loss_mode=config.preprocessing.loss_mode
            )
        else:
            # The remaining model-owned collators (Nemotron Omni) build assistant-only loss masks.
            if config.preprocessing.loss_mode != "assistant":
                raise ValueError(
                    f"Processor type '{type(processor).__name__}' supports only assistant chat loss through its "
                    "model-owned collator."
                )
            selected_collate = None
    else:
        selected_collate = select_direct_hf_sft_collate(
            examples, config.preprocessing, collate_impl
        )
    return DirectSFTDataset(
        base_examples=examples,
        target_length=target_length,
        processor=processor,
        collate_impl=selected_collate,
        sequence_length=config.seq_length,
        pad_to_max_length=config.pad_to_max_length,
        pad_to_multiple_of=config.pad_to_multiple_of,
        enable_in_batch_packing=config.enable_in_batch_packing,
        defer_in_batch_packing_to_step=config.defer_in_batch_packing_to_step,
        in_batch_packing_pad_to_multiple_of=config.in_batch_packing_pad_to_multiple_of,
    )


class DirectHFSFTDatasetBuilder:
    """Build runtime SFT datasets from declarative Hugging Face sources."""

    def __init__(
        self, config: DirectHFSFTDatasetConfig, *, collate_impl: CollateFunction | None = None
    ) -> None:
        config.finalize()
        self.config = config
        self._collate_impl = collate_impl

    def build(
        self, context: DatasetBuildContext
    ) -> tuple[DirectSFTDataset | None, DirectSFTDataset | None, DirectSFTDataset | None]:
        """Build train, validation, and test datasets for requested sample counts."""
        # Native cyclic loaders iterate finite splits. Single retains schedule lengths.
        # None also carries the native full-validation request independently of loader type.
        cyclic = getattr(context.dataloader, "dataloader_type", None) == "cyclic"

        def requested(samples: int | None) -> bool:
            return samples is None or samples > 0

        def split_length(samples: int | None) -> int | None:
            return None if cyclic and requested(samples) else samples

        if (
            self.config.do_validation
            and requested(context.valid_samples)
            and self.config.validation_source is None
            and not hf_dataset_supports_split(self.config.split_source, "validation")
        ):
            raise ValueError(
                "The selected Hugging Face source has no validation split; disable validation or set one."
            )
        if (
            self.config.do_test
            and requested(context.test_samples)
            and self.config.test_source is None
            and not hf_dataset_supports_split(self.config.split_source, "test")
        ):
            raise ValueError(
                "The selected Hugging Face source has no test split; disable test or set one."
            )
        split_source = self.config.split_source
        validation_source = self.config.validation_source or (
            split_source.with_split("validation") if split_source is not None else None
        )
        test_source = self.config.test_source or (
            split_source.with_split("test") if split_source is not None else None
        )
        requested_sources = []
        if requested(context.train_samples):
            requested_sources.extend(self.config.training_sources)
        if self.config.do_validation and requested(context.valid_samples):
            requested_sources.append(validation_source)
        if self.config.do_test and requested(context.test_samples):
            requested_sources.append(test_source)
        prepare_hf_dataset_sources(requested_sources)

        processor = load_direct_hf_sft_processor(self.config, context.tokenizer)
        if (
            self.config.hf_processor_path is None
            and self._collate_impl is None
            and isinstance(self.config.preprocessing, PromptCompletionSFTPreprocessingConfig)
            and getattr(context.tokenizer, "library", None) in {"sentencepiece", "tiktoken"}
        ):
            processor = normalize_direct_hf_sft_processor(context.tokenizer)
        train_examples = (
            load_direct_hf_sft_train_examples(self.config)
            if requested(context.train_samples)
            else None
        )
        train_dataset = build_direct_hf_sft_split(
            self.config,
            self.config.training_sources[0],
            split_length(context.train_samples),
            processor,
            collate_impl=self._collate_impl,
            examples=train_examples,
        )
        valid_dataset = (
            build_direct_hf_sft_split(
                self.config,
                validation_source,
                split_length(context.valid_samples),
                processor,
                collate_impl=self._collate_impl,
            )
            if self.config.do_validation
            else None
        )
        test_dataset = (
            build_direct_hf_sft_split(
                self.config,
                test_source,
                split_length(context.test_samples),
                processor,
                collate_impl=self._collate_impl,
            )
            if self.config.do_test
            else None
        )
        return train_dataset, valid_dataset, test_dataset


def direct_hf_sft_train_valid_test_datasets_provider(
    train_val_test_num_samples: list[int | None],
    dataset_config: DirectHFSFTDatasetConfig,
    tokenizer: MegatronTokenizer | None = None,
    pg_collection: ProcessGroupCollection | None = None,
) -> tuple[DirectSFTDataset | None, DirectSFTDataset | None, DirectSFTDataset | None]:
    """Build direct-HF SFT datasets through the canonical runtime builder."""
    context = DatasetBuildContext(
        train_samples=train_val_test_num_samples[0],
        valid_samples=train_val_test_num_samples[1],
        test_samples=train_val_test_num_samples[2],
        tokenizer=tokenizer,
        pg_collection=pg_collection,
    )
    return DirectHFSFTDatasetBuilder(dataset_config).build(context)
