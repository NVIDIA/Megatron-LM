# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge
# Revision: 88c69034ade976b6fa21e9851c4d56b1274cb2ee
# Source path: docker/common/check_flash_attn_4.py
# Source license: Apache-2.0. Original notices are retained below.

# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Fail when the FlashAttention-4 code Python imports is not the version its metadata reports.

flash-attn-4 ships only ``flash_attn/cute``, inside the ``flash_attn`` directory of the site
directory it is installed in. ``/opt/venv`` also sees the base image's system site-packages,
where flash-attn 2 owns ``flash_attn`` as a regular package whose own directory comes first in
``flash_attn.__path__``. A flash-attn-4 copy there therefore shadows the one uv installed into
the venv, while Transformer Engine and Megatron Core gate FlashAttention-4 on the venv's
metadata version and ``quack`` resolves to the venv.

The check imports only flash-attn 2's ``flash_attn`` package, which needs no GPU, and locates
the checked modules without executing them, so it can run during a Docker build.
"""

import importlib.metadata
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# (distribution, module): the distribution whose metadata version consumers read, and the
# module whose code Python imports for it.
CHECKS = (("flash-attn-4", "flash_attn.cute"), ("quack-kernels", "quack"))


def imported_origin(module: str) -> Path | None:
    """Locate the file Python loads for a module without executing that module.

    Args:
        module: Dotted module name. Its parent packages are imported.

    Returns:
        The resolved path of the module's origin, or None if the module cannot be found.

    Raises:
        ImportError: If a parent package fails to import.
    """
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve()


def owning_version(distribution: str, origin: Path) -> str | None:
    """Find the version of the installed distribution copy that ships a file.

    Args:
        distribution: Distribution name, for example ``flash-attn-4``.
        origin: Resolved path of an installed file.

    Returns:
        The version of the copy whose RECORD lists ``origin``, or None if no copy does.
    """
    for dist in importlib.metadata.distributions(name=distribution):
        for file in dist.files or ():
            if Path(dist.locate_file(file)).resolve() == origin:
                return dist.version
    return None


def find_mismatches() -> list[str]:
    """Compare each checked module's imported code with its distribution's metadata version.

    Returns:
        One message per installed distribution whose module is missing or comes from a
        different version than ``importlib.metadata.version`` reports.
    """
    problems = []
    for distribution, module in CHECKS:
        try:
            expected = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        try:
            origin = imported_origin(module)
        except ImportError as error:
            problems.append(
                f"{distribution} {expected} is installed, but importing {module} failed: {error}"
            )
            continue
        if origin is None:
            problems.append(
                f"{distribution} {expected} is installed, but {module} is not importable"
            )
            continue
        actual = owning_version(distribution, origin)
        if actual != expected:
            owner = f"{distribution} {actual}" if actual is not None else f"no {distribution} copy"
            problems.append(
                f"{module} loads {origin} from {owner}, "
                f"but {distribution} metadata reports {expected}"
            )
    return problems


def main() -> int:
    """Log any mismatch and return the process exit code.

    Returns:
        1 if any checked module disagrees with its metadata, otherwise 0.
    """
    problems = find_mismatches()
    for problem in problems:
        logger.error(problem)
    if not problems:
        logger.info(
            "Imported FlashAttention-4 and quack code match their installed metadata versions."
        )
    return 1 if problems else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.exit(main())
