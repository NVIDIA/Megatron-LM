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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/53c20f81cb575f19af34ff0ae1749fb13b07999b/src/megatron/bridge/utils/common_utils.py
# Source license: Apache-2.0.
# resolve_path ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/utils/common_utils.py
# Source license: Apache-2.0.

import re
from pathlib import Path


def resolve_path(path: str) -> Path:
    """Resolve a path to an absolute path."""
    return Path(path).expanduser().absolute().resolve()


def extract_expert_number_from_param(param_name: str) -> int:
    """Extract the expert number from a parameter name.

    Args:
        param_name: The parameter name to extract the expert number from.

    Returns:
        The expert number.
    """
    patterns = (r"local_experts\.(\d+)", r"(?:weight|bias)(\d+)", r"experts\.(\d+)")
    for pattern in patterns:
        match = re.search(pattern, param_name)
        if match:
            return int(match.group(1))
    raise ValueError(
        f"No expert number found in parameter name: {param_name}. "
        f"Please update the regex patterns {patterns} if necessary."
    )
