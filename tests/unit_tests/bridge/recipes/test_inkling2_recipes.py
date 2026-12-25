# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Inkling 2 Small recipes build, serialize and finalize as native MLM configs, offline."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, PreTrainedTokenizerFast

pytest.importorskip("transformers", minversion="5.23")

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.datasets.utils import _chat_preprocess
from megatron.bridge.models.inkling.inkling2 import Inkling2ModelConfig
from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import (
    INKLING2_BOS_TOKEN,
    INKLING2_EOS_TOKEN,
    Inkling2MegatronTokenizer,
    inkling2_tokenizer_metadata,
)
from megatron.bridge.models.inkling.inkling2.recipes.gb200 import inkling2
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig

HF_ID = "thinkingmachines/Inkling-2-Small"
# LoRA recipe -> launch size, data-parallel size, decoder blocks per pipeline stage.
TEXT_PEFT_RECIPES = {
    "inkling2_small_peft_32gpu_gb200_bf16_config": (32, 8, [48]),
    "inkling2_small_peft_16gpu_gb200_bf16_config": (16, 8, [48]),
}
MULTIMODAL_PEFT_RECIPE = "inkling2_small_peft_32gpu_gb200_bf16_multimodal_config"
PEFT_RECIPES = {**TEXT_PEFT_RECIPES, MULTIMODAL_PEFT_RECIPE: (32, 4, [24, 24])}
# The frozen base a LoRA run loads; validation only requires one to be named.
BASE_CHECKPOINT = "/checkpoints/inkling2-small-base"
# config.json of the release, thinkingmachines/Inkling-2-Small at revision 78cb6c0e.
RELEASE_CONFIG = (
    Path(__file__).parents[1] / "inkling" / "fixtures" / "inkling2_small_78cb6c0e_config.json"
)
# chat_template of the same release, and the structural tokens it renders.
RELEASE_CHAT_TEMPLATE = RELEASE_CONFIG.with_name("inkling2_small_78cb6c0e_chat_template.jinja")
CHAT_MARKERS = [
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch, tmp_path_factory):
    """Serve the release's Hugging Face config locally and record each read's path and options."""
    snapshot = tmp_path_factory.mktemp("inkling2_small")
    (snapshot / "config.json").write_text(RELEASE_CONFIG.read_text())
    hf_config = AutoConfig.from_pretrained(snapshot)
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return hf_config

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the GPUs each recipe targets."""

    def set_size(size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: size)

    return set_size


def _stage_blocks(pattern):
    """Inkling 2 decoder blocks (attention + MoE layer pairs) per pipeline stage."""
    return [len(stage) // 2 for stage in pattern.split("|")]


@pytest.mark.parametrize("name", TEXT_PEFT_RECIPES)
def test_recipe_reads_the_release_config_and_tokenizer(name, hf_config_reads):
    cfg = getattr(inkling2, name)()
    # Like Bridge, the recipe reads the repository's default revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.tokenizer.metadata_path == inkling2_tokenizer_metadata()
    # The image encoder is built but frozen; text batches never run it.
    assert cfg.model.vision_config
    assert not cfg.model.hf_model_text_only
    assert not cfg.model.freeze_language_model


@pytest.mark.parametrize("name", TEXT_PEFT_RECIPES)
def test_recipe_tokenizer_config_builds_the_inkling2_tokenizer(name, tmp_path):
    specials = ["[UNK]", "hello", "world", INKLING2_EOS_TOKEN, INKLING2_BOS_TOKEN]
    vocab = {token: index for index, token in enumerate(specials)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(tmp_path)

    cfg = getattr(inkling2, name)()
    cfg.tokenizer.tokenizer_model = str(tmp_path)
    tokenizer = build_tokenizer(cfg.tokenizer)
    assert type(tokenizer) is Inkling2MegatronTokenizer
    assert tokenizer.eod == vocab[INKLING2_EOS_TOKEN]


@pytest.mark.parametrize("name", TEXT_PEFT_RECIPES)
def test_sft_recipe_tokenizer_masks_the_assistant_turn(name, tmp_path):
    words = ["[UNK]", "hello", "world", INKLING2_EOS_TOKEN, INKLING2_BOS_TOKEN, *CHAT_MARKERS]
    vocab = {token: index for index, token in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", additional_special_tokens=CHAT_MARKERS
    )
    hf_tokenizer.chat_template = RELEASE_CHAT_TEMPLATE.read_text()
    hf_tokenizer.save_pretrained(tmp_path)

    cfg = getattr(inkling2, name)()
    cfg.tokenizer.tokenizer_model = str(tmp_path)
    tokenizer = build_tokenizer(cfg.tokenizer)
    # The template has no {% generation %} block, so the recipes' assistant-only preprocessing
    # takes the turn boundaries from the tokenizer.
    conversation = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    row = _chat_preprocess({"messages": conversation}, tokenizer)
    supervised = row["input_ids"][row["loss_mask"]].tolist()
    # The loss covers the assistant turn, from its header through the end-of-sampling token.
    assert supervised[0] == vocab["<|message_model|>"]
    assert supervised[-1] == vocab["<|content_model_end_sampling|>"]
    assert vocab["world"] in supervised and vocab["hello"] not in supervised


def test_runner_trains_the_multimodal_recipe_with_the_vlm_step():
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    cfg = inkling2.inkling2_small_peft_32gpu_gb200_bf16_multimodal_config()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step


@pytest.mark.parametrize("name", TEXT_PEFT_RECIPES)
def test_runner_trains_with_the_text_step(name):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(inkling2, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_peft_recipe_validates_serializes_and_finalizes_with_its_base(
    name, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    size, data_parallel_size, stage_blocks = PEFT_RECIPES[name]
    launch_size(size)
    cfg = getattr(inkling2, name)()
    assert type(cfg.model) is Inkling2ModelConfig
    # LoRA trains adapters on a frozen base, which the launch has to name.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    assert isinstance(restored.model.peft, LoRAConfig)
    restored.finalize()
    assert restored.get_data_parallel_size() == data_parallel_size
    assert _stage_blocks(restored.model.hybrid_layer_pattern) == stage_blocks
    if name == MULTIMODAL_PEFT_RECIPE:
        # Image-text rows go through the checkpoint's processor, unpacked, one receipt per row.
        assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
        assert not restored.data.has_cu_seqlens()
        assert get_training_data_sequence_length(restored) == 4096
    else:
        # The text recipes use fixed-width 8K packs with sequence boundaries.
        assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
        assert restored.data.has_cu_seqlens()
        assert get_training_data_sequence_length(restored) == 8192
    # Building and finalizing write nothing.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_shorter_peft_run_keeps_the_decay_horizon(name, launch_size):
    launch_size(PEFT_RECIPES[name][0])
    cfg = getattr(inkling2, name)()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_runner_dry_run_needs_the_frozen_base(name, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(PEFT_RECIPES[name][0])
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    recipe = f"{inkling2.__name__}:{name}"
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        run_recipe.main(["--recipe", recipe, "--dry-run"])
    capsys.readouterr()
    run_recipe.main(
        ["--recipe", recipe, "--dry-run", f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}"]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA for Transformer Engine")
@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_lora_adapts_every_attention_projection_and_nothing_else(name):
    """Apply the recipe's LoRA settings to a small Inkling 2 with Core's adapters."""
    from megatron.bridge.conversion.auto_bridge import AutoBridge
    from megatron.bridge.models.inkling.inkling2 import Inkling2Config
    from megatron.bridge.models.inkling.inkling2.modeling.attention import Inkling2Attention
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.peft.lora import LoRALinear
    from megatron.training.peft.transform import apply_lora
    from tests.unit_tests.bridge.inkling.test_inkling2_bridge import TEXT, VISION
    from tests.unit_tests.test_utilities import Utils

    peft = getattr(inkling2, name)().model.peft
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        hf_config = Inkling2Config.from_dict(
            dict(
                text_config=dict(TEXT),
                vision_config=dict(VISION),
                image_token_id=500,
                architectures=["Inkling2ForConditionalGeneration"],
            )
        )
        bridge = AutoBridge.from_hf_config(hf_config)
        model_config = bridge.get_model_config()
        model_config.transformer.gradient_accumulation_fusion = False
        model = bridge.get_model(
            model_config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
        )[0]
        apply_lora([model], peft, pg_collection=model.pg_collection)

        attention = [
            path for path, module in model.named_modules() if isinstance(module, Inkling2Attention)
        ]
        assert len(attention) == TEXT["num_hidden_layers"]
        wrapped = {
            path: module for path, module in model.named_modules() if isinstance(module, LoRALinear)
        }
        # Inkling 2's separate Q, K and V projections and the output projection of every attention
        # layer; no other attention projection, expert, router or image-encoder linear.
        projections = ("linear_q", "linear_k", "linear_v", "linear_proj")
        assert set(wrapped) == {f"{path}.{leaf}" for path in attention for leaf in projections}
        trainable = {key for key, param in model.named_parameters() if param.requires_grad}
        assert trainable == {
            f"{path}.adapter.{linear}.weight"
            for path in wrapped
            for linear in ("linear_in", "linear_out")
        }
        for path, module in wrapped.items():
            out_features, in_features = module.to_wrap.weight.shape
            adapter = module.adapter
            # Rank 8, scaled by alpha / rank = 16 / 8, without dropout.
            assert adapter.linear_in.weight.shape == (8, in_features), path
            assert adapter.linear_out.weight.shape == (out_features, 8), path
            assert adapter.alpha / adapter.dim == 2
            assert isinstance(adapter.dropout, torch.nn.Identity)
            # Zero-initialized B leaves the projection's output unchanged until training updates it.
            assert torch.count_nonzero(adapter.linear_out.weight) == 0, path
            assert torch.count_nonzero(adapter.linear_in.weight) > 0, path
            inputs = torch.randn(
                16, 1, in_features, device="cuda", dtype=module.to_wrap.weight.dtype
            )
            output, _ = module(inputs)
            with torch.no_grad():
                expected, _ = module.to_wrap(inputs)
            torch.testing.assert_close(output, expected, rtol=0, atol=0, msg=path)
            output.float().square().sum().backward()
            assert module.to_wrap.weight.grad is None, path
            assert torch.count_nonzero(adapter.linear_out.weight.grad) > 0, path
    finally:
        Utils.destroy_model_parallel()
