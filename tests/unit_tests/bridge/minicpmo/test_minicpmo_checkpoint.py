# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
from transformers import PretrainedConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion import checkpoint as checkpoint_module
from megatron.bridge.models.minicpmo import MiniCPMOBridge, MiniCPMOModelConfig


class _MiniCPMOConfig(PretrainedConfig):
    model_type = "minicpmo"


def _hf_config():
    # The structure of openbmb/MiniCPM-o-4_5's config.json at toy size: nested encoder and
    # TTS configs with lists, None values and floats, as the remote config serializes them.
    return _MiniCPMOConfig.from_dict(
        dict(
            architectures=["MiniCPMO"],
            version="4.5",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            rope_theta=1000000,
            rope_scaling=None,
            tie_word_embeddings=False,
            torch_dtype="bfloat16",
            init_vision=True,
            init_audio=True,
            init_tts=True,
            stream_input=True,
            audio_pool_step=5,
            audio_chunk_length=1.0,
            query_num=64,
            slice_config={"max_slice_nums": 9, "model_type": "minicpmv", "patch_size": 14},
            auto_map={
                "AutoConfig": "configuration_minicpmo.MiniCPMOConfig",
                "AutoModel": "modeling_minicpmo.MiniCPMO",
            },
            vision_config={
                "hidden_size": 32,
                "image_size": 980,
                "num_hidden_layers": 2,
                "model_type": "siglip_vision_model",
                "patch_size": 14,
            },
            audio_config={
                "d_model": 32,
                "encoder_layers": 2,
                "begin_suppress_tokens": [220, 50257],
                "forced_decoder_ids": None,
                "model_type": "whisper",
                "activation_dropout": 0.0,
            },
            tts_config={"hidden_size": 16, "model_type": "minicpmtts", "top_p": 0.85},
        )
    )


def _model_config(*, trust_remote_code):
    bridge = AutoBridge.from_hf_config(_hf_config())
    bridge.trust_remote_code = trust_remote_code
    return bridge.get_model_config()


def _write_run_config(model_config, path):
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
    from megatron.training.config import (
        CheckpointConfig,
        InferenceConfigContainer,
        InferenceSetupConfig,
    )

    InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(path), save_optim=False, save_rng=False),
    ).to_yaml(checkpoint_module.get_checkpoint_run_config_filename(str(path)))


def test_run_config_round_trip_keeps_the_nested_minicpmo_config(tmp_path):
    model_config = _model_config(trust_remote_code=True)
    _write_run_config(model_config, tmp_path)
    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        loaded, _ = checkpoint_module.load_model_config(tmp_path)

    assert type(loaded) is MiniCPMOModelConfig
    assert loaded.minicpmo_config == model_config.minicpmo_config
    assert loaded.minicpmo_config["audio_config"]["begin_suppress_tokens"] == [220, 50257]
    assert MiniCPMOBridge.megatron_to_hf_config(loaded) == MiniCPMOBridge.megatron_to_hf_config(
        model_config
    )


def test_export_config_takes_the_saved_precision(tmp_path):
    # The source checkpoint is BF16; the converted model is saved in FP32.
    model_config = _model_config(trust_remote_code=False)
    assert model_config.minicpmo_config["dtype"] == "bfloat16"
    model_config.params_dtype = torch.float32
    model_config.bf16 = False
    _write_run_config(model_config, tmp_path)
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        loaded, _ = checkpoint_module.load_model_config(tmp_path)

    exported = MiniCPMOBridge.megatron_to_hf_config(loaded)

    assert exported["dtype"] == exported["torch_dtype"] == "float32"
    reimported = AutoBridge.from_hf_config(_MiniCPMOConfig.from_dict(exported)).get_model_config()
    assert reimported.params_dtype == torch.float32
    # The saved source config itself is left as it was.
    assert loaded.minicpmo_config["dtype"] == "bfloat16"


class _StopBeforeBuild(Exception):
    pass


@pytest.mark.parametrize("caller_trusts", [False, True])
@pytest.mark.parametrize("saved_trust", [False, True])
def test_loading_takes_remote_code_trust_from_the_caller(tmp_path, saved_trust, caller_trusts):
    _write_run_config(_model_config(trust_remote_code=saved_trust), tmp_path)
    built = []

    class Caller:
        trust_remote_code = caller_trusts

        def get_model(self, model_config, **kwargs):
            built.append(model_config.trust_remote_code)
            raise _StopBeforeBuild

    with (
        patch.object(
            checkpoint_module.dist_checkpointing,
            "check_is_distributed_checkpoint",
            return_value=True,
        ),
        pytest.raises(_StopBeforeBuild),
    ):
        checkpoint_module.load_megatron_model(Caller(), tmp_path)

    assert built == [caller_trusts]
