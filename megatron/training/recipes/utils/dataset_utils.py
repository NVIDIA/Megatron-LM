# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/recipes/utils/dataset_utils.py

"""Recipe blend selection using MLM's shared data-path parser."""

from megatron.training.datasets.utils import Blend, get_blend_and_blend_per_split


def get_blend_fields_from_data_paths(
    data_paths: list[str] | None = None,
    data_args_path: str | None = None,
    train_data_path: list[str] | None = None,
    valid_data_path: list[str] | None = None,
    test_data_path: list[str] | None = None,
    per_split_data_args_path: str | None = None,
    mock: bool = False,
) -> tuple[Blend | None, list[Blend | None] | None, str | None]:
    """Return blend, blend_per_split and split for cfg.data.dataset.

    Explicit mock mode ignores data sources, matching Bridge recipes. Otherwise,
    use MLM's parser for prefixes or weight/prefix pairs, including file-backed
    inputs. A single blend takes precedence over per-split sources. Missing data
    selects mock GPT data; this does not initialize a tokenizer or build datasets.
    """
    if mock or not any(
        (
            data_paths,
            data_args_path,
            train_data_path,
            valid_data_path,
            test_data_path,
            per_split_data_args_path,
        )
    ):
        return None, None, "1,1,1"
    blend, per_split = get_blend_and_blend_per_split(
        data_paths=data_paths,
        data_args_path=data_args_path,
        train_data_paths=train_data_path,
        valid_data_paths=valid_data_path,
        test_data_paths=test_data_path,
        per_split_data_args_path=per_split_data_args_path,
    )
    if per_split is not None:
        return blend, per_split, None
    return blend, per_split, "9999,8,2" if blend is not None else "1,1,1"
