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

import math
from abc import abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import MethodType
from typing import Any

from megatron.training.datasets.base import CustomDatasetConfig, DatasetBuildContext


class SFTDatasetConfig(CustomDatasetConfig):
    """Shared dataset capabilities for Bridge's SFT builders; no loader settings."""

    is_sft = True

    @property
    def required_micro_batch_size(self) -> int | None:
        """Offline-packed rows cannot be merged using their unpadded boundaries."""
        return 1 if getattr(self, "enable_offline_packing", False) else None

    def validate(self) -> None:
        """Check the common length bound without changing settings."""
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")

    def validate_alignment(self, required_multiple: int) -> None:
        """Check explicit packed artifacts without changing their recorded alignment."""
        specs = getattr(self, "offline_packing_specs", None)
        if specs is not None and (
            specs.packed_train_data_path is not None or specs.packed_val_data_path is not None
        ):
            if (specs.pad_seq_to_mult or 1) % required_multiple:
                raise ValueError(
                    "Explicit packed artifacts must already satisfy CP/SP padding alignment; "
                    "rebuild them with a compatible offline_packing_specs.pad_seq_to_mult."
                )

    def finalize_alignment(self, required_multiple: int) -> None:
        """Align Bridge's per-document padding without rewriting explicit packed artifacts."""
        for name in (
            "in_batch_packing_pad_to_multiple_of", "global_batch_packing_pad_to_multiple_of"
        ):
            if hasattr(self, name):
                setattr(self, name, math.lcm(getattr(self, name), required_multiple))
        specs = getattr(self, "offline_packing_specs", None)
        if specs is not None and (
            specs.packed_train_data_path is None and specs.packed_val_data_path is None
        ):
            specs.pad_seq_to_mult = math.lcm(specs.pad_seq_to_mult or 1, required_multiple)

    @property
    def sequence_length(self) -> int:
        """Content length used by the dataset's tokenization/truncation."""
        return self.seq_length

    @property
    def output_sequence_length(self) -> int:
        """Output row width, including offline packing when selected."""
        specs = getattr(self, "offline_packing_specs", None)
        return specs.packed_sequence_size if specs is not None else self.seq_length

    @property
    def allowed_dataloader_types(self) -> tuple[str, ...]:
        """Native TP transport cannot receive a flattened, variable-width microbatch."""
        self.check_native_packing()
        return ("single", "cyclic")

    def check_native_packing(self) -> None:
        """Reject in-collator packing before native ranks enter fixed-shape collectives."""
        if getattr(self, "enable_in_batch_packing", False):
            raise ValueError(
                "Native dataloader_type single/cyclic does not support in-batch packing: "
                "TP transport requires fixed-width microbatch rows. Use offline packing "
                "or global-batch packing with a sequence packing scheduler instead."
            )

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

        self.check_native_packing()
        provider = get_dataset_provider(self)
        datasets = provider(
            [context.train_samples, context.valid_samples, context.test_samples],
            self,
            tokenizer=context.tokenizer,
            pg_collection=context.pg_collection,
        )
        return with_native_sft_collators(datasets, self)


def collate_native_sft(collate_fn: Callable, config: SFTDatasetConfig, samples: list) -> Any:
    """Keep Bridge batch fields and supply the names and mask dtype used by MLM."""
    config.check_native_packing()
    batch = collate_fn(samples)
    if isinstance(batch, list):
        # The global packing scheduler consumes the per-sequence records directly.
        return batch
    if batch.get("loss_mask") is not None:
        batch["loss_mask"] = batch["loss_mask"].float()
    if batch.get("cu_seqlens_q") is not None:
        batch["cu_seqlens"] = batch["cu_seqlens_q"]
        batch["cu_seqlens_padded"] = batch.get("cu_seqlens_q_padded")
        batch["max_seqlen"] = batch["max_seqlen_q"].reshape(-1)
    return batch


def with_native_sft_collators(
    datasets: Sequence, config: SFTDatasetConfig, *, collate: Callable = collate_native_sft
) -> tuple:
    """Configure the runtime SFT splits returned to the MLM dataloader."""
    for dataset in datasets:
        if dataset is None:
            continue
        collate_fn = dataset.collate_fn
        if isinstance(collate_fn, MethodType):
            # Spawned workers pickle bound methods by name. Bind the original
            # function explicitly before replacing dataset.collate_fn.
            collate_fn = partial(collate_fn.__func__, collate_fn.__self__)
        dataset.collate_fn = partial(collate, collate_fn, config)
    return tuple(datasets)


class DatasetProvider(SFTDatasetConfig):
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
