#!/usr/bin/env bash
# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/88c69034ade976b6fa21e9851c4d56b1274cb2ee/docker/Dockerfile.ci
# Source license: Apache-2.0. Original notices are retained below.

# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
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

set -euo pipefail

if [ "${APPLY_PYTORCH_LIBRARY_FINALIZER_PATCH:-False}" != "True" ]; then
    exit 0
fi

TORCH_SITE_PACKAGES=$(python -c 'from pathlib import Path; import torch.library; print(Path(torch.library.__file__).parent.parent)')
patch -d "${TORCH_SITE_PACKAGES}" -p1 < "${1:?Usage: apply_pytorch_library_finalizer_patch.sh PATCH}"
python - <<'CHECK'
import torch
from torch.library import Library, _clear_torch_ops_cache

namespace_name = "_mbridge_finalizer_test"
library = Library(namespace_name, "DEF")
library.define("uncached_op() -> None")
namespace = getattr(torch.ops, namespace_name)
original_getattr = type(namespace).__getattr__


def fail_getattr(self, name):
    raise AssertionError(f"Torch op cache cleanup called __getattr__ for {name}")


type(namespace).__getattr__ = fail_getattr
try:
    _clear_torch_ops_cache({f"{namespace_name}::uncached_op"})
finally:
    type(namespace).__getattr__ = original_getattr
CHECK
