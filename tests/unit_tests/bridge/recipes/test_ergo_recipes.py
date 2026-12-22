# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the native Ergo recipe configuration without loading weights or data."""

import pytest

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.ergo.recipes.gb300.ergo import ergo_128k_sft_config
from megatron.training.config import PretrainConfigContainer

pytest.importorskip("transformers", minversion="5.25.0")


def test_ergo_packed_sft_round_trip(launch_size, monkeypatch):
    launch_size(128)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    cfg = ergo_128k_sft_config()
    cfg.validate()
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    restored.finalize()

    assert restored.ddp.use_megatron_fsdp and restored.ddp.megatron_fsdp_version == 2
    assert restored.ddp.data_parallel_sharding_strategy == "optim_grads_params"
    assert not restored.optimizer.use_distributed_optimizer
    assert restored.checkpoint.ckpt_format == "fsdp_dtensor"

    dataset = restored.data.dataset
    assert isinstance(dataset, GPTSFTDatasetConfig)
    assert dataset.hf_dataset.schema_adapter == "coderforge"
    assert dataset.enable_offline_packing
    assert dataset.offline_packing_specs.packed_sequence_size == 131072
    assert (
        dataset.offline_packing_specs.pad_seq_to_mult
        == 2 * restored.model.transformer.context_parallel_size
    )
    assert restored.data.dataloader.dataloader_type == "cyclic"
    assert restored.train.global_batch_size == 2 * restored.get_data_parallel_size()
