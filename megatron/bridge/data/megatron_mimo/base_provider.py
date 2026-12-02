# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/megatron_mimo/base_provider.py
# Source license: Apache-2.0.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
"""Base class for MegatronMIMO dataset providers."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

from torch.utils.data import Dataset

from megatron.bridge.data.base import DatasetBuildContext, DatasetProvider


@dataclass(kw_only=True)
class MegatronMIMODatasetProvider(DatasetProvider):
    """Abstract base class for MegatronMIMO dataset providers.

    All MegatronMIMO dataset providers must inherit from this class and implement
    the required methods. This ensures a consistent interface for MegatronMIMO
    data loading.

    Required methods:
        - build_datasets: Build train/valid/test datasets
        - get_collate_fn: Return the collate function for batching

    Example:
        >>> class MyMegatronMIMOProvider(MegatronMIMODatasetProvider):
        ...     def build_datasets(self, context):
        ...         # Build and return datasets
        ...         return train_ds, valid_ds, test_ds
        ...
        ...     def get_collate_fn(self):
        ...         # Return collate function
        ...         return my_collate_fn
    """

    # Override the DataloaderConfig default (None → "single") so MegatronMIMO
    # providers get a concrete sampler that honors train_state.consumed_train_samples
    # on checkpoint resume. "batch" is excluded because it requires global_batch_size
    # plumbing that MegatronMIMO data loading does not set up.
    dataloader_type: Optional[Literal["single", "cyclic", "external"]] = "single"
    """Dataloader type: 'single' (default, sequential + resume-aware),
    'cyclic' (shuffled across epochs, also resume-aware), or 'external' (pass-through)."""

    @abstractmethod
    def build_datasets(
        self, context: DatasetBuildContext
    ) -> Tuple[Optional[Dataset], Optional[Dataset], Optional[Dataset]]:
        """Build train, validation, and test datasets.

        Args:
            context: Build context with sample counts.

        Returns:
            Tuple of (train_dataset, valid_dataset, test_dataset).
            Any element can be None if not needed.
        """
        ...

    @abstractmethod
    def get_collate_fn(self) -> Callable:
        """Return the collate function for batching.

        The collate function should handle the modality_inputs dict
        and batch them appropriately for the model.

        Returns:
            Callable that takes a list of samples and returns a batch dict.
        """
        ...
