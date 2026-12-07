# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Data and training policies for diffusion-transformer entrypoints."""

from dataclasses import dataclass, field

from megatron.core.models.dit.noise import DiTNoiseConfig
from megatron.training.config.dataset_config import DataConfig
from megatron.training.config.training_config import TrainingConfig
from megatron.training.config.utils import serialize_dataclass


@dataclass(kw_only=True)
class DiTDataConfig(DataConfig):
    """Raw dataset root and native loader settings.

    The reader owns sample geometry. The dataset-provider callback builds samples;
    dataset and dataset_type remain unset.
    """

    path: str

    def __post_init__(self):
        """Reject invalid data policies when constructing a section."""
        self.validate()

    def validate(self) -> None:
        """Require a supported raw source and the native single dataloader."""
        if self.dataset is not None or self.dataset_type is not None:
            raise ValueError("DiT datasets are built by the native dataset-provider callback")
        super().validate()
        if self.dataloader.dataloader_type not in (None, "single"):
            raise ValueError("DiT requires the native single dataloader")
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("DiT requires a nonempty dataset path")

    def yields_unpacked_samples(self) -> bool:
        """Keep variable-length sample dictionaries as a list for batch preparation."""
        return True

    def to_cfg_dict(self) -> dict:
        """Serialize the complete data section, including the dataset root."""
        return serialize_dataclass(self)


@dataclass(kw_only=True)
class DiTTrainingConfig(TrainingConfig):
    """Native training-loop settings plus the flow-matching noise policy."""

    noise: DiTNoiseConfig = field(default_factory=DiTNoiseConfig)
    """Timestep sampling and modality shifts, independent of model weights."""
