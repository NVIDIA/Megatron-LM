# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Preserve models-first registration for direct conversion imports without making
# dataset-only imports load the conversion families.
from megatron.bridge import models  # noqa: F401
