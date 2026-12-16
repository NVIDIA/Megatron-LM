# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/builders/__init__.py
# Source license: Apache-2.0.
"""Canonical dataset Config + Builder APIs."""

from megatron.bridge.data.builders import gpt_sft as _gpt_sft
from megatron.bridge.data.builders.direct_hf_sft import (
    DirectHFSFTDatasetBuilder,
    DirectHFSFTDatasetConfig,
    direct_hf_sft_train_valid_test_datasets_provider,
)
from megatron.bridge.data.builders.energon import (
    EnergonDatasetBuilder,
    EnergonDatasetConfig,
    EnergonTaskEncoderConfig,
    HFEnergonTaskEncoderConfig,
    energon_train_valid_test_datasets_provider,
)
from megatron.bridge.data.builders.gpt_sft import (
    GPTSFTDatasetBuilder,
    GPTSFTDatasetConfig,
    gpt_sft_train_valid_test_datasets_provider,
)
from megatron.bridge.data.builders.mock_gpt_sft import (
    MockGPTSFTDatasetBuilder,
    MockGPTSFTDatasetConfig,
    mock_gpt_sft_train_valid_test_datasets_provider,
)
from megatron.bridge.data.builders.mock_vlm_sft import (
    MockVLMSFTDatasetBuilder,
    MockVLMSFTDatasetConfig,
    mock_vlm_sft_train_valid_test_datasets_provider,
)
from megatron.bridge.data.sft_processing import (
    ChatSFTPreprocessingConfig,
    PromptCompletionSFTPreprocessingConfig,
    SFTPreprocessingConfig,
)
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.training.datasets.base import DATASET_PROVIDERS

DATASET_PROVIDERS.update(
    {
        GPTSFTDatasetConfig: gpt_sft_train_valid_test_datasets_provider,
        DirectHFSFTDatasetConfig: direct_hf_sft_train_valid_test_datasets_provider,
        EnergonDatasetConfig: energon_train_valid_test_datasets_provider,
        MockVLMSFTDatasetConfig: mock_vlm_sft_train_valid_test_datasets_provider,
        MockGPTSFTDatasetConfig: mock_gpt_sft_train_valid_test_datasets_provider,
    }
)

# =============================================================================
# Deprecated compatibility exports
# =============================================================================
FinetuningDatasetBuilder = _gpt_sft.FinetuningDatasetBuilder
FinetuningDatasetConfig = _gpt_sft.FinetuningDatasetConfig


__all__ = [
    "GPTSFTDatasetBuilder",
    "GPTSFTDatasetConfig",
    "ChatSFTPreprocessingConfig",
    "HFDatasetSourceConfig",
    "DirectHFSFTDatasetBuilder",
    "DirectHFSFTDatasetConfig",
    "EnergonDatasetBuilder",
    "EnergonDatasetConfig",
    "EnergonTaskEncoderConfig",
    "HFEnergonTaskEncoderConfig",
    "MockGPTSFTDatasetBuilder",
    "MockGPTSFTDatasetConfig",
    "MockVLMSFTDatasetBuilder",
    "MockVLMSFTDatasetConfig",
    "PromptCompletionSFTPreprocessingConfig",
    "SFTPreprocessingConfig",
    "gpt_sft_train_valid_test_datasets_provider",
    "direct_hf_sft_train_valid_test_datasets_provider",
    "energon_train_valid_test_datasets_provider",
    "mock_gpt_sft_train_valid_test_datasets_provider",
    "mock_vlm_sft_train_valid_test_datasets_provider",
    # Deprecated compatibility exports.
    "FinetuningDatasetBuilder",
    "FinetuningDatasetConfig",
]
