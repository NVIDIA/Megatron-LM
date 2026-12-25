# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified entrypoint for the Megatron-owned Dynamo backend."""

try:
    from dynamo.common.backend.run import run

    HAVE_DYNAMO = True
except ImportError:
    HAVE_DYNAMO = False

from megatron.inference.integrations.dynamo.llm_engine import MegatronLLMEngine


def main() -> None:
    if not HAVE_DYNAMO:
        raise ImportError(
            "ai-dynamo is required to run the Megatron Dynamo backend. "
            "Install via `pip install ai-dynamo`."
        )
    run(MegatronLLMEngine)


if __name__ == "__main__":
    main()
