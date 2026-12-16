# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# DatasetBuildContext adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/base.py

"""Dataset-only contracts for pipelines outside the indexed GPT dataset builder."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tokenizers.base_tokenizer import MegatronTokenizerBase
    from megatron.training.config.dataset_config import DataloaderConfig


@dataclass(frozen=True)
class DatasetBuildContext:
    """Runtime inputs; none of these are serialized as dataset settings."""

    # None requests the complete split; zero disables it.
    train_samples: int | None
    valid_samples: int | None
    test_samples: int | None
    tokenizer: "MegatronTokenizerBase | PreTrainedTokenizerBase | ProcessorMixin | None" = None
    pg_collection: "ProcessGroupCollection | None" = None
    dataloader: "DataloaderConfig | None" = None
    micro_batch_size: int | None = None

    @property
    def sample_counts(self) -> list[int | None]:
        """Return the train, validation and test counts in provider order."""
        return [self.train_samples, self.valid_samples, self.test_samples]


class CustomDatasetConfig(ABC):
    """Extension interface for datasets outside the indexed GPT dataset builder.

    Implementations own source preparation and collation. The data container owns
    loader compatibility checks; the run container owns model/data consistency.
    Implementations may live in Bridge or in user packages; loader settings remain
    in the training DataloaderConfig.
    """

    allowed_dataloader_types = ("single", "cyclic", "external")
    requires_drop_last = False
    required_micro_batch_size: int | None = None
    """Fixed microbatch size required by the dataset's batch representation, if any."""
    is_sft = False
    has_cu_seqlens = False
    creates_attention_mask = False
    yields_unpacked_samples = False

    @property
    @abstractmethod
    def sequence_length(self) -> int:
        """Content length before optional packing and padding."""

    @property
    def output_sequence_length(self) -> int:
        """Maximum row width for model buffers and token accounting."""
        return self.sequence_length

    @abstractmethod
    def validate(self) -> None:
        """Check dataset settings without changing them or creating runtime assets."""

    def finalize(self) -> None:
        """Resolve dataset-local defaults after recipe overrides."""

    def validate_alignment(self, required_multiple: int) -> None:
        """Check prepared data against the run's CP/SP alignment without mutation.

        Training supplies the required token multiple. Implementations that own
        prepacked artifacts must check their padding here, before datasets are built.
        """

    def finalize_alignment(self, required_multiple: int) -> None:
        """Resolve dataset-local padding for the run's CP/SP token multiple.

        Called during run finalization before dataset.finalize(). Only adjust
        preparation settings; do not build data or rewrite existing artifacts.
        """

    @abstractmethod
    def build_datasets(self, context: DatasetBuildContext) -> tuple[Any, Any, Any]:
        """Build train, validation and test datasets (or external loaders)."""


# Dataset packages register their provider when their configs are imported.
DATASET_PROVIDERS: dict[type, Callable] = {}


def get_dataset_provider(dataset_config: object, *, for_pretrain: bool = False) -> Callable | None:
    """Find the first registered provider. Recipes may supply their own build_datasets instead."""
    for cls, provider in DATASET_PROVIDERS.items():
        if isinstance(dataset_config, cls):
            if for_pretrain and isinstance(dataset_config, CustomDatasetConfig):
                build = getattr(dataset_config.build_datasets, "__func__", None)
                if build is not getattr(cls, "build_datasets", None):
                    return None
            return provider
    if for_pretrain:
        return None
    raise KeyError(type(dataset_config))
