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

"""The DiffusionGemma SFT recipe and the entry point that trains it with MLM's training loop."""

import pytest

from megatron.bridge.models.gemma.diffusion_gemma import training
from megatron.bridge.models.gemma.diffusion_gemma.data import DiffusionGemmaDataConfig
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
)
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_step import forward_step
from megatron.core.enums import ModelType

pytestmark = pytest.mark.unit


@pytest.fixture
def hf_checkpoint_dir(tmp_path):
    """A local DiffusionGemma config, so building the recipe needs no download."""
    pytest.importorskip("transformers.models.diffusion_gemma")
    from transformers.models.diffusion_gemma import DiffusionGemmaConfig

    DiffusionGemmaConfig(
        architectures=["DiffusionGemmaForBlockDiffusion"],
        canvas_length=256,
        text_config={
            "vocab_size": 1024,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_global_key_value_heads": 1,
            "sliding_window": 32,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            "use_bidirectional_attention": "vision",
            "num_experts": 8,
            "top_k_experts": 2,
            "moe_intermediate_size": 16,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
    ).save_pretrained(tmp_path / "checkpoint")
    return str(tmp_path / "checkpoint")


def test_recipe_is_the_bridge_sft_setup_on_native_configs(hf_checkpoint_dir):
    from megatron.bridge.models.gemma.recipes.gb200.diffusion_gemma import (
        diffusion_gemma_26b_sft_config,
    )

    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    transformer = cfg.model.transformer
    assert isinstance(cfg.model, DiffusionGemmaModelConfig)
    assert (transformer.tensor_model_parallel_size, transformer.expert_model_parallel_size) == (
        1,
        8,
    )
    assert transformer.recompute_granularity == "full" and transformer.recompute_num_layers == 1
    assert transformer.moe_use_grouped_tensor is True
    assert cfg.model.diffusion_self_conditioning_prob == 0.5
    # As Megatron Bridge's recipe: text-only microbatches leave the vision tower without gradients.
    assert not cfg.ddp.overlap_grad_reduce and not cfg.optimizer.overlap_param_gather
    assert cfg.model.diffusion_encoder_loss_weight == 1.0
    # Megatron Core's Adam beta2, as Megatron Bridge's recipe, not _pretrain_common's 0.95.
    assert cfg.optimizer.adam_beta2 == 0.999
    assert cfg.optimizer.lr == 5e-5 and cfg.optimizer.weight_decay == 0.0
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (8, 1)
    assert cfg.data.dataset is None and cfg.data.dataloader.dataloader_type == "cyclic"
    assert cfg.tokenizer.vocab_size == 1024
    cfg.validate()


def test_recipe_finetunes_from_the_pretrained_checkpoint_once_then_resumes(
    hf_checkpoint_dir, tmp_path
):
    from megatron.bridge.models.gemma.recipes.gb200.diffusion_gemma import (
        diffusion_gemma_26b_sft_config,
    )
    from megatron.training.checkpointing import (
        get_checkpoint_tracker_filename,
        read_metadata,
        resolve_checkpoint_load_dir,
    )

    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    run_dir, pretrained_dir = tmp_path / "run", tmp_path / "pretrained"
    run_dir.mkdir()
    pretrained_dir.mkdir()
    cfg.checkpoint.load = cfg.checkpoint.save = str(run_dir)
    cfg.checkpoint.pretrained_checkpoint = str(pretrained_dir)
    (pretrained_dir / "latest_checkpointed_iteration.txt").write_text("release")

    # First launch: the run has no checkpoint, so the pretrained weights load as a finetune.
    assert resolve_checkpoint_load_dir(cfg.checkpoint) == (str(pretrained_dir), True)

    # Restart after saving iteration 100: the run's own checkpoint loads, and without the recipe
    # forcing finetune, its iteration and optimizer state are restored.
    tracker = get_checkpoint_tracker_filename(str(run_dir))
    with open(tracker, "w") as f:
        f.write("100")
    assert resolve_checkpoint_load_dir(cfg.checkpoint) == (str(run_dir), False)
    assert not cfg.checkpoint.finetune
    assert read_metadata(tracker) == (100, False)


def test_data_recipe_uses_synthetic_examples_without_train_files():
    from megatron.bridge.models.gemma.recipes.gb200.diffusion_gemma import (
        diffusion_gemma_data_config,
    )

    data = diffusion_gemma_data_config()
    assert data.train_path is None and data.hf_processor_path is None
    assert data.pad_to_multiple_of == 8
    data.validate()
    real = diffusion_gemma_data_config(train_path="train.jsonl", hf_processor_path="processor")
    assert real.hf_processor_path == "processor"


def test_pretrain_runs_the_training_loop_with_the_diffusion_gemma_step(
    hf_checkpoint_dir, monkeypatch
):
    from megatron.bridge.models.gemma.recipes.gb200.diffusion_gemma import (
        diffusion_gemma_26b_sft_config,
    )

    calls = []
    monkeypatch.setattr(training, "set_run_config", lambda config: calls.append(("set", config)))
    monkeypatch.setattr(
        training,
        "pretrain_loop",
        lambda config, provider, model_type, step, callbacks=None: calls.append(
            ("loop", config, provider, model_type, step)
        ),
    )
    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    training.pretrain_diffusion_gemma(cfg, DiffusionGemmaDataConfig(completion_length=4))

    (_, set_config), (_, config, provider, model_type, step) = calls
    assert set_config is cfg and config is cfg
    assert provider.is_distributed is True
    assert model_type is ModelType.encoder_or_decoder and step is forward_step
    # BOS + 32 prompt tokens padded to 40, plus the clean and noisy 256-token canvases.
    assert cfg.model.transformer.max_seq_length_per_sample == 40 + 2 * 256


def test_pretrain_rejects_configs_it_cannot_train(hf_checkpoint_dir):
    from megatron.bridge.models.gemma.recipes.gb200.diffusion_gemma import (
        diffusion_gemma_26b_sft_config,
    )

    data = DiffusionGemmaDataConfig()
    with pytest.raises(TypeError, match="PretrainConfigContainer"):
        training.pretrain_diffusion_gemma(object(), data)
    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    cfg.train.micro_batch_size = 2
    with pytest.raises(ValueError, match="use micro_batch_size=1"):
        training.pretrain_diffusion_gemma(cfg, data)
    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    cfg.validation.eval_micro_batch_size = 2
    with pytest.raises(ValueError, match="use eval_micro_batch_size=1"):
        training.pretrain_diffusion_gemma(cfg, data)
    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    cfg.data.dataset = object()
    with pytest.raises(ValueError, match="own data"):
        training.pretrain_diffusion_gemma(cfg, data)
    cfg = diffusion_gemma_26b_sft_config(hf_checkpoint_dir)
    cfg.model = object()
    with pytest.raises(TypeError, match="DiffusionGemmaModelConfig"):
        training.pretrain_diffusion_gemma(cfg, data)
