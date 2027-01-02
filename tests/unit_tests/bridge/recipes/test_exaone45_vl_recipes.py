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

"""The EXAONE 4.5 VL SFT and PEFT recipes build, serialize and finalize as native MLM configs,
offline; on GPU, the PEFT recipe's adapters train every part of a toy EXAONE 4.5."""

from collections import Counter
from copy import deepcopy

import pytest
import torch
from transformers import Exaone4_5_Config

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.collators.registry import resolve_model_collate
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.exaone.exaone45.exaone45_collate import exaone45_collate_fn
from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig
from megatron.bridge.models.exaone.exaone45.recipes.h100 import exaone45
from megatron.core._rank_utils import safe_get_rank
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.peft.wrappers import AdapterWrapper
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.test_utilities import Utils

HF_ID = "LGAI-EXAONE/EXAONE-4.5-33B"
RECIPE = "exaone45_vl_33b_sft_16gpu_h100_bf16_config"
WORLD_SIZE = 16
PEFT_RECIPE = "exaone45_vl_33b_peft_4gpu_h100_bf16_config"
PEFT_WORLD_SIZE = 4
NUM_LAYERS = 64
IMAGE, VIDEO, VISION_START, VISION_END = 67, 68, 73, 74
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


def _toy_exaone45_config() -> Exaone4_5_Config:
    """Four LLLG decoder layers and one MTP layer; a two-block windowed vision tower; FP32."""
    return Exaone4_5_Config(
        architectures=["Exaone4_5_ForConditionalGeneration"],
        text_config={
            "model_type": "exaone4",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
            "sliding_window": 8,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            "num_nextn_predict_layers": 1,
            "mtp_loss_scaling_factor": 0.05,
            "mtp_share_layers": True,
            "dtype": "float32",
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 8,
            "num_key_value_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 16,
            "out_hidden_size": 64,
            "fullatt_block_indexes": [1],
            "dtype": "float32",
        },
        tie_word_embeddings=False,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
        vision_token_id=IMAGE,
        dtype="float32",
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


@pytest.fixture
def peft_launch_size(monkeypatch):
    """Finalize against the 4 GPUs the PEFT recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: PEFT_WORLD_SIZE)


def test_peft_recipe_needs_a_base_checkpoint_then_validates_serializes_and_finalizes(
    peft_launch_size, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = getattr(exaone45, PEFT_RECIPE)()
    assert hf_config_reads == [(HF_ID, False, None)]
    assert type(cfg.model) is Exaone45ModelConfig
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    # The adapters train on a frozen base, which the launch names.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = str(tmp_path / "base")
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(exaone45, PEFT_RECIPE)().model.peft == cfg.model.peft

    # The LoRA settings are saved with the model config in the run's YAML.
    cfg.to_yaml(str(tmp_path / "run_config.yaml"))
    restored = PretrainConfigContainer.from_yaml(str(tmp_path / "run_config.yaml"))
    assert restored.model.peft == cfg.model.peft
    restored.finalize()
    transformer = restored.model.transformer
    assert transformer.tensor_model_parallel_size == 4
    assert transformer.pipeline_model_parallel_size == 1
    assert restored.get_data_parallel_size() == 1
    assert restored.train.micro_batch_size == 1 and restored.train.global_batch_size == 32
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    # The MTP layer stays in the model and trains its own adapters; native PEFT rejects
    # freeze_base_model_for_mtp, which would run the backbone without adapter gradients.
    assert transformer.mtp_num_layers == 1 and not transformer.freeze_base_model_for_mtp
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaone45PeftAdapters:
    """The PEFT recipe's adapters cover the parts of EXAONE 4.5 that Bridge's LoRA adapts."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_adapters_train_the_decoder_mtp_layer_vision_tower_and_projection(self):
        lora = getattr(exaone45, PEFT_RECIPE)().model.peft
        Utils.initialize_model_parallel(1, 1)
        # Attention enters the model-parallel RNG tracker's fork even without dropout.
        model_parallel_cuda_manual_seed(123)
        config = _toy_exaone45_config()
        bridge = AutoBridge.from_hf_config(config)
        model_config = bridge.get_model_config()
        # Without DDP there are no main_grad buffers for fused weight-gradient accumulation.
        model_config.transformer.gradient_accumulation_fusion = False
        (model,) = bridge.get_model(
            model_config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
        )
        assert len(model.language_model.decoder.layers) == config.text_config.num_hidden_layers
        apply_lora([model], lora, pg_collection=model.pg_collection)

        # Every attention and MLP projection is adapted: in the decoder, the MTP layer, the
        # vision tower's blocks and the vision projection.
        adapted = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, AdapterWrapper)
        }
        projections = [
            name
            for name, _ in model.named_modules()
            if name.rsplit(".", 1)[-1] in lora.target_modules
        ]
        assert sorted(adapted) == sorted(projections)
        assert Counter(".".join(name.split(".")[:2]) for name in adapted) == {
            "language_model.decoder": 4 * 4,
            "language_model.mtp": 4,
            "vision_model.decoder": 2 * 4,
            "vision_model.merger": 2,
        }
        trainable = {name for name, param in model.named_parameters() if param.requires_grad}
        assert trainable == {name for name, _ in model.named_parameters() if ".adapter." in name}

        # One image between text tokens, so the vision adapters reach the loss too.
        merge = config.vision_config.spatial_merge_size
        grid = torch.tensor([[1, 8, 8]])
        input_ids = torch.tensor(
            [[5, 6, VISION_START] + [IMAGE] * (int(grid.prod()) // merge**2) + [VISION_END, 7, 8]]
        ).cuda()
        vision = config.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        pixel_values = torch.randn(
            int(grid.prod()), patch_dim, generator=torch.Generator().manual_seed(7)
        ).cuda()
        loss = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid.cuda(),
            labels=torch.roll(input_ids, -1, dims=1),
        )
        loss.sum().backward()
        # B starts at zero, so only B has a gradient after the first backward pass. The MTP
        # layer's adapters get theirs from the MTP loss.
        for name, wrapper in adapted.items():
            assert torch.count_nonzero(wrapper.adapter.linear_out.weight.grad) > 0, name
            assert not torch.count_nonzero(wrapper.adapter.linear_in.weight.grad), name


@pytest.mark.parametrize(
    ("recipe", "overrides"),
    [(RECIPE, []), (PEFT_RECIPE, ["checkpoint.pretrained_checkpoint=/checkpoints/exaone45-33b"])],
    ids=["sft", "peft"],
)
def test_run_recipe_dry_run(capsys, recipe, overrides):
    from examples.bridge.recipes import run_recipe

    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.models.exaone.exaone45.recipes.h100.exaone45:{recipe}",
            "--dry-run",
            "train.train_iters=50",
            *overrides,
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "Exaone45ModelConfig" in output
        assert "'train_iters': 50" in output
