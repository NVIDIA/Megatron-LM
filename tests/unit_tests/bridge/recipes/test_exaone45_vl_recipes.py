# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""The EXAONE 4.5 VL SFT recipe builds, serializes and finalizes as a native MLM config, offline."""

from copy import deepcopy

import pytest
from transformers import Exaone4_5_Config

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.collators.registry import resolve_model_collate
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.exaone.exaone45.exaone45_collate import exaone45_collate_fn
from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig
from megatron.bridge.models.exaone.exaone45.recipes.h100 import exaone45
from megatron.core._rank_utils import safe_get_rank
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

HF_ID = "LGAI-EXAONE/EXAONE-4.5-33B"
RECIPE = "exaone45_vl_33b_sft_16gpu_h100_bf16_config"
WORLD_SIZE = 16
NUM_LAYERS = 64
# Embedding rows of the checkpoint.
CHECKPOINT_VOCAB = 153600


def _exaone45_33b_hf_config() -> Exaone4_5_Config:
    """The Hugging Face config of LGAI-EXAONE/EXAONE-4.5-33B at revision 570aa4b15a4f.

    The recipe pins no revision, as Bridge's does.
    """
    return Exaone4_5_Config(
        architectures=["Exaone4_5_ForConditionalGeneration"],
        text_config={
            "model_type": "exaone4_5_text",
            "architectures": ["Exaone4ForCausalLM"],
            "vocab_size": 153600,
            "hidden_size": 5120,
            "intermediate_size": 27392,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "initializer_range": 0.02,
            "attention_dropout": 0.0,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * (NUM_LAYERS // 4),
            "sliding_window": 4096,
            "sliding_window_pattern": "LLLG",
            "num_nextn_predict_layers": 1,
            "_num_mtp_layers": 1,
            "mtp_loss_scaling_factor": 0.05,
            "mtp_share_layers": True,
            "use_cache": True,
            "bos_token_id": 1,
            "eos_token_id": 53,
            "pad_token_id": 0,
            "dtype": "bfloat16",
        },
        vision_config={
            "depth": 28,
            "hidden_size": 2048,
            "intermediate_size": 5120,
            "num_heads": 32,
            "num_key_value_heads": 8,
            "hidden_act": "silu",
            "in_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 112,
            "fullatt_block_indexes": [6, 13, 20, 27],
            "out_hidden_size": 5120,
            "tokens_per_second": 2,
            "initializer_range": 0.02,
            "dtype": "bfloat16",
        },
        image_token_id=67,
        video_token_id=68,
        vision_token_id=67,
        vision_start_token_id=73,
        vision_end_token_id=74,
        vocab_size=153600,
        tie_word_embeddings=False,
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the checkpoint's Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        config = _exaone45_33b_hf_config()
        config._name_or_path = str(path)
        return config

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 16 GPUs the recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


def _finalized() -> PretrainConfigContainer:
    cfg = getattr(exaone45, RECIPE)()
    cfg.finalize()
    return cfg


def test_recipe_validates_serializes_and_finalizes(
    launch_size, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = getattr(exaone45, RECIPE)()
    # Like Bridge, the recipe reads the repository's default revision without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    assert type(cfg.model) is Exaone45ModelConfig
    # The recipe runner trains with the VLM step, which reads its own batch on every rank.
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(exaone45, RECIPE)().to_dict() == before  # Every call builds fresh sections.

    # Run configs are saved as YAML, which stores the Hugging Face vision config through its own
    # to_dict() and from_dict().
    cfg.to_yaml(str(tmp_path / "run_config.yaml"))
    restored = PretrainConfigContainer.from_yaml(str(tmp_path / "run_config.yaml"))
    assert restored.model.vision_config.to_dict() == cfg.model.vision_config.to_dict()
    restored.finalize()
    assert type(restored.model) is Exaone45ModelConfig
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    assert restored.get_data_parallel_size() == 1
    assert restored.train.micro_batch_size == 1 and restored.train.global_batch_size == 32
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_fine_tunes_on_cord_v2_with_the_checkpoint_vocabulary(launch_size):
    cfg = _finalized()
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert isinstance(dataset.preprocessing, ChatSFTPreprocessingConfig)
    assert dataset.hf_processor_path == HF_ID
    # Native loaders take fixed-width rows; in-batch packing would be rejected at dataset build.
    dataset.check_native_packing()
    assert cfg.data.dataloader.dataloader_type in dataset.allowed_dataloader_types
    # The null tokenizer's 32000 tokens must not resize the model: the pretrained checkpoint has
    # the full EXAONE 4.5 vocabulary.
    cfg.tokenizer.padded_vocab_size = 32000
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"
    assert cfg.model.vocab_size == CHECKPOINT_VOCAB and not cfg.model.should_pad_vocab


def test_recipe_trains_every_part_of_the_checkpoint(launch_size):
    cfg = _finalized()
    model = cfg.model
    assert not model.freeze_language_model and not model.freeze_vision_model
    assert not model.freeze_vision_projection and not model.freeze_mtp_model
    transformer = model.transformer
    assert transformer.num_layers == NUM_LAYERS
    assert transformer.mtp_num_layers == 1
    assert transformer.tensor_model_parallel_size == 4
    assert transformer.pipeline_model_parallel_size == 4
    # Three sliding-window layers, then one full-attention layer without RoPE, as in the checkpoint.
    assert transformer.window_attn_skip_freq == [1, 1, 1, 0] * (NUM_LAYERS // 4)
    assert transformer.no_rope_freq == [0, 0, 0, 1] * (NUM_LAYERS // 4)


def test_checkpoint_processor_resolves_the_exaone45_collator():
    # The checkpoint ships Exaone4_5_Processor, which the direct Hugging Face dataset looks up.
    assert resolve_model_collate("Exaone4_5_Processor") is exaone45_collate_fn


def test_run_recipe_dry_run(capsys):
    from examples.bridge.recipes import run_recipe

    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.models.exaone.exaone45.recipes.h100.exaone45:{RECIPE}",
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "Exaone45ModelConfig" in output
        assert "'train_iters': 50" in output
