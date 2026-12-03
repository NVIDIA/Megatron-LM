# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/base.py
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

"""Shared dataset configuration and runtime build contracts."""

from abc import abstractmethod
from pathlib import Path
from typing import Any

from megatron.training.datasets.base import DatasetBuildContext
from megatron.training.datasets.base import DatasetConfig as NativeDatasetConfig


class DatasetConfig(NativeDatasetConfig):
    """Shared dataset capabilities for Bridge's SFT builders; no loader settings."""

    is_sft = True

    def validate(self) -> None:
        """Check the common length bound without changing settings."""
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")

    @property
    def sequence_length(self) -> int:
        """Output row width, including offline packing when selected."""
        specs = getattr(self, "offline_packing_specs", None)
        return specs.packed_sequence_size if specs is not None else self.seq_length

    @property
    def allowed_dataloader_types(self) -> tuple[str, ...]:
        """Online packing and MIMO routing consume microbatches, not global batches."""
        if (
            getattr(self, "enable_in_batch_packing", False)
            or getattr(self, "enable_global_batch_packing", False)
            or getattr(self, "megatron_mimo_scalable_dp", False)
        ):
            return ("single", "cyclic")
        return ("single", "cyclic", "batch")

    @property
    def requires_drop_last(self) -> bool:
        """MIMO routing needs equal-sized shards on every rank."""
        return getattr(self, "megatron_mimo_scalable_dp", False)

    @property
    def has_cu_seqlens(self) -> bool:
        """Packed datasets emit document boundaries."""
        return (
            getattr(self, "enable_offline_packing", False)
            or getattr(self, "enable_in_batch_packing", False)
        ) and not self.yields_unpacked_samples

    def build_datasets(self, context: DatasetBuildContext) -> tuple[Any, Any, Any]:
        """Dispatch to the existing dataset-specific builder."""
        from megatron.bridge.data.utils import get_dataset_provider

        provider = get_dataset_provider(self)
        return provider(
            [context.train_samples, context.valid_samples, context.test_samples],
            self,
            tokenizer=context.tokenizer,
            pg_collection=context.pg_collection,
        )

    def collate_batch(self, dataset: Any, samples: list) -> Any:
        """Keep Bridge metadata and expose the native GPT batch names and mask dtype."""
        batch = dataset.collate_fn(samples)
        if batch.get("loss_mask") is not None:
            batch["loss_mask"] = batch["loss_mask"].float()
        if batch.get("cu_seqlens_q") is not None:
            batch["cu_seqlens"] = batch["cu_seqlens_q"]
            batch["cu_seqlens_padded"] = batch.get("cu_seqlens_q_padded")
            batch["max_seqlen"] = batch["max_seqlen_q"].reshape(-1)
        return batch


class DatasetProvider(DatasetConfig):
    """Deprecated custom-provider name; implement build_datasets directly."""

    @abstractmethod
    def build_datasets(self, context: DatasetBuildContext) -> tuple[Any, Any, Any]:
        """Build datasets using explicit runtime inputs."""
        raise NotImplementedError


def validate_declarative_mapping(value: dict[str, Any] | None, *, field_name: str) -> None:
    """Reject runtime objects from mappings stored in serializable configs."""

    def _validate(item: Any, path: str) -> None:
        if item is None or isinstance(item, (bool, int, float, str, Path)):
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                _validate(child, f"{path}[{index}]")
            return
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"{path} keys must be strings, got {type(key).__name__}.")
                _validate(child, f"{path}.{key}")
            return
        raise TypeError(
            f"{path} must contain only declarative values (scalars, paths, lists, tuples, or mappings), "
            f"got {type(item).__name__}."
        )

    if value is not None:
        if not isinstance(value, dict):
            raise TypeError(f"{field_name} must be a mapping, got {type(value).__name__}.")
        _validate(value, field_name)
