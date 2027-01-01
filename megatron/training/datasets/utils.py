# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Shared utilities for training-side dataset helpers."""

import json
import os
from typing import TYPE_CHECKING, Any, Optional

from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.msc_utils import maybe_msc
from megatron.training.datasets.base import CustomDatasetConfig

if TYPE_CHECKING:
    from megatron.training.config import PretrainConfigContainer


Blend = tuple[list[str], list[float] | None]


def get_blend_and_blend_per_split(
    *,
    data_paths: list[str] | None = None,
    data_args_path: str | None = None,
    train_data_paths: list[str] | None = None,
    valid_data_paths: list[str] | None = None,
    test_data_paths: list[str] | None = None,
    per_split_data_args_path: str | None = None,
) -> tuple[Blend | None, list[Blend | None] | None]:
    """Parse inline/file-backed blends without an args namespace.

    Shared by the CLI adapter and Python recipes. A global blend takes precedence
    over per-split sources, preserving the existing loader's behavior. File-backed
    per-split input is JSON with train/valid/test values (lists, strings or null).
    """
    use_data_path = data_paths is not None or data_args_path is not None
    use_per_split_data_path = (
        any(elt is not None for elt in [train_data_paths, valid_data_paths, test_data_paths])
        or per_split_data_args_path is not None
    )

    blend = None
    blend_per_split = None
    if use_data_path:
        if data_args_path is not None:
            assert data_paths is None
            with maybe_msc.open(data_args_path, 'r') as f:
                blend = get_blend_from_list(f.read().split())
        else:
            assert data_paths is not None
            blend = get_blend_from_list(data_paths)
    elif use_per_split_data_path:
        if per_split_data_args_path is not None:
            with maybe_msc.open(per_split_data_args_path, 'r') as f:
                per_split_data_args = json.load(f)
                # Each element in blend_per_split should be a list of files (and optional
                # weights), so split string if needed.
                for split in ["train", "valid", "test"]:
                    if isinstance(per_split_data_args[split], str):
                        per_split_data_args[split] = per_split_data_args[split].split()

                blend_per_split = [
                    get_blend_from_list(per_split_data_args["train"]),
                    get_blend_from_list(per_split_data_args["valid"]),
                    get_blend_from_list(per_split_data_args["test"]),
                ]
        else:
            blend_per_split = [
                get_blend_from_list(train_data_paths),
                get_blend_from_list(valid_data_paths),
                get_blend_from_list(test_data_paths),
            ]
    else:
        blend, blend_per_split = None, None

    return blend, blend_per_split


def get_dataset_input_length(dataset: BlendedMegatronDatasetConfig | CustomDatasetConfig) -> int:
    """Return a dataset's output row width, using the derived physical pack width for SFT."""
    from megatron.training.datasets.sft_dataset import SFTDatasetConfig

    if isinstance(dataset, CustomDatasetConfig):
        return dataset.output_sequence_length
    if isinstance(dataset, SFTDatasetConfig):
        return dataset.packed_sequence_length or dataset.sequence_length
    return dataset.sequence_length


def get_training_data_sequence_length(cfg: "PretrainConfigContainer") -> int | None:
    """Return the data width for token accounting and batch-size schedules.

    Paired offline KD owns its training width; its optional dataset is validation-only.
    Otherwise prefer the dataset's row/pack width. Callback datasets have no dataset config:
    use T5's encoder width, or the model's training width for the other callbacks.
    This is not the expanded model input width used for pipeline buffers.
    """
    from megatron.training.models import T5ModelConfig

    offline = getattr(cfg, "offline_distillation", None)
    if (
        offline is not None
        and offline.student_load is not None
        and offline.student_load.paired_inputs
    ):
        return cfg.model.transformer.max_seq_length_per_sample
    if cfg.data.dataset is not None:
        return get_dataset_input_length(cfg.data.dataset)
    if isinstance(cfg.model, T5ModelConfig):
        return cfg.model.encoder_seq_length
    return cfg.model.transformer.max_seq_length_per_sample


def load_json_arg(spec: Optional[str]) -> Optional[Any]:
    """Parse a CLI JSON argument that may be either a JSON literal or a path
    to a JSON file.

    The argument is interpreted as a file path when ``spec`` points to an
    existing regular file on the local filesystem; otherwise it is parsed as
    a JSON literal string. Returns ``None`` when ``spec`` itself is ``None``,
    so callers can use it transparently for optional CLI flags.

    Used by the ``--sft-mock-dataset-config-json`` and
    ``--varlen-mock-dataset-config-json`` flags, which both accept either an
    inline JSON snippet or the path to a file containing the same JSON
    document.
    """
    if spec is None:
        return None
    if os.path.isfile(spec):
        with open(spec, "r") as f:
            return json.load(f)
    return json.loads(spec)
