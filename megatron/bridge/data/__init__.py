# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/__init__.py
# Source license: Apache-2.0.
"""Public data configuration and builder APIs."""

from megatron.bridge.data.base import DatasetBuildContext, DatasetProvider
from megatron.bridge.data.builders import (
    ChatSFTPreprocessingConfig,
    DirectHFSFTDatasetBuilder,
    DirectHFSFTDatasetConfig,
    EnergonDatasetBuilder,
    EnergonDatasetConfig,
    EnergonTaskEncoderConfig,
    GPTSFTDatasetBuilder,
    GPTSFTDatasetConfig,
    HFDatasetSourceConfig,
    HFEnergonTaskEncoderConfig,
    MockGPTSFTDatasetBuilder,
    MockGPTSFTDatasetConfig,
    MockVLMSFTDatasetBuilder,
    MockVLMSFTDatasetConfig,
    PromptCompletionSFTPreprocessingConfig,
    SFTPreprocessingConfig,
    direct_hf_sft_train_valid_test_datasets_provider,
    energon_train_valid_test_datasets_provider,
    gpt_sft_train_valid_test_datasets_provider,
    mock_gpt_sft_train_valid_test_datasets_provider,
    mock_vlm_sft_train_valid_test_datasets_provider,
)
from megatron.bridge.data.utils import get_dataset_provider

__all__ = [
    "get_dataset_provider",
    "DatasetBuildContext",
    "DatasetProvider",
    "ChatSFTPreprocessingConfig",
    "GPTSFTDatasetBuilder",
    "GPTSFTDatasetConfig",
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
]
