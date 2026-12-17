# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Beam pretraining, SFT and LoRA recipes build, serialize and finalize as native MLM configs,
offline."""

import dataclasses
import functools
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BeamConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.beam.beam_config import BeamModelConfig
from megatron.bridge.models.beam.modeling.model import beam_hybrid_stack_spec
from megatron.bridge.models.beam.recipes.gb200 import beam as gb200_beam
from megatron.bridge.models.beam.recipes.h200 import beam as h200_beam
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.peft.utils import is_grouped_expert_linear
from megatron.training import vocab_utils
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig
from megatron.training.peft.utils import selected_components

HF_ID = "reflection/Beam-1.0-501B-A23B"
HF_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret
TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret
# The config.json of that revision, byte for byte.
HF_CONFIG = Path(__file__).parents[1] / "beam" / "fixtures" / "config.json"
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"

GB200 = (gb200_beam, "beam_pretrain_64gpu_gb200_bf16_config", 64)
H200 = (h200_beam, "beam_pretrain_128gpu_h200_bf16_config", 128)
RECIPES = [pytest.param(*GB200, id="gb200"), pytest.param(*H200, id="h200")]
GB200_SFT = (gb200_beam, "beam_sft_64gpu_gb200_bf16_config", 64)
H200_SFT = (h200_beam, "beam_sft_128gpu_h200_bf16_config", 128)
SFT_RECIPES = [pytest.param(*GB200_SFT, id="gb200-sft"), pytest.param(*H200_SFT, id="h200-sft")]
ALL_RECIPES = [*RECIPES, *SFT_RECIPES]
GB200_PEFT = (gb200_beam, "beam_peft_32gpu_gb200_bf16_config", 32)
H200_PEFT = (h200_beam, "beam_peft_16gpu_h200_bf16_config", 16)
H200_EXPERT_PEFT = (h200_beam, "beam_peft_32gpu_h200_bf16_config", 32)
PEFT_RECIPES = [
    pytest.param(*GB200_PEFT, id="gb200-peft"),
    pytest.param(*H200_PEFT, id="h200-peft"),
    pytest.param(*H200_EXPERT_PEFT, id="h200-expert-peft"),
]
ATTENTION_ADAPTERS = ["self_attention.linear_proj", "self_attention.linear_qkv"]


def _build(module, name):
    """Build a recipe. A LoRA recipe also gets the frozen base checkpoint that native PEFT requires
    before it validates; the recipes leave it to the user, as Bridge's do."""
    cfg = getattr(module, name)()
    if cfg.model.peft is not None:
        cfg.checkpoint.pretrained_checkpoint = "beam-base"
    return cfg


def _spec_paths(spec, prefix=""):
    """Return the dotted path of every leaf a module spec builds, named by its submodule fields."""
    if isinstance(spec, functools.partial):
        submodules = spec.keywords.get("submodules")
    else:
        submodules = getattr(spec, "submodules", None)
    if submodules is None or not dataclasses.is_dataclass(submodules):
        return [prefix]
    paths = []
    for field in dataclasses.fields(submodules):
        value = getattr(submodules, field.name)
        if value is not None:
            paths += _spec_paths(value, f"{prefix}.{field.name}" if prefix else field.name)
    return paths


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the pinned Hugging Face config locally and record each read's path and revision."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("revision")))
        return BeamConfig.from_dict(json.loads(HF_CONFIG.read_text()))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


@pytest.mark.parametrize("module,name,world_size", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    module, name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(module, name)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is BeamModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("module,name,world_size", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(
    module, name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(module, name)
    cfg = recipe()
    assert type(cfg.model) is BeamModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    # Offline packing: fixed 8192-token rows that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == 8192
    transformer = restored.model.transformer
    assert transformer.max_seq_length_per_sample == 8192
    # Each conversation is padded to the sequence-parallel TP size, as Bridge's recipe pads it.
    specs = restored.data.dataset.offline_packing_specs
    assert specs.pad_seq_to_mult == transformer.tensor_model_parallel_size == 8
    # The bf16_mixed preset resolves at finalize.
    assert transformer.bf16 and restored.optimizer.bf16
    assert transformer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize(
    "module,name,world_size",
    [
        *SFT_RECIPES,
        pytest.param(*GB200_PEFT, id="gb200-peft"),
        pytest.param(*H200_PEFT, id="h200-peft"),
    ],
)
def test_sft_recipe_trains_on_the_whole_pinned_tulu3_slice(module, name, world_size):
    """As in Bridge: Tulu 3's first 10,000 rows at a pinned revision, none held out, for full SFT
    and the LoRA recipes that keep its data."""
    dataset = getattr(module, name)().data.dataset
    source = dataset.hf_dataset
    assert (source.dataset_name, source.split) == ("tulu3", "train[:10000]")
    assert source.load_kwargs == {"revision": TULU3_REVISION}
    assert dataset.hf_validation_proportion is None
    assert not dataset.do_validation and not dataset.do_test


def test_expert_lora_recipe_validates_on_the_next_tulu3_rows():
    """As in Bridge's 32-GPU H200 LoRA recipe: train on Tulu 3's first 100,000 rows and validate
    on the next 2,048, at the same pinned revision."""
    dataset = h200_beam.beam_peft_32gpu_h200_bf16_config().data.dataset
    splits = {
        (source.dataset_name, source.split, source.load_kwargs["revision"])
        for source in (dataset.hf_dataset, dataset.hf_validation_dataset)
    }
    assert splits == {
        ("tulu3", "train[:100000]", TULU3_REVISION),
        ("tulu3", "train[100000:102048]", TULU3_REVISION),
    }
    assert dataset.hf_validation_proportion is None
    assert dataset.do_validation and not dataset.do_test


@pytest.mark.parametrize("module,name,world_size", [*SFT_RECIPES, *PEFT_RECIPES])
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(
    module, name, world_size, launch_size
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(world_size)
    cfg = _build(module, name)
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize("module,name,world_size", PEFT_RECIPES)
def test_peft_recipe_validates_serializes_and_finalizes(
    module, name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(module, name)
    cfg = recipe()
    assert type(cfg.model) is BeamModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    assert isinstance(cfg.model.peft, LoRAConfig)
    # Native LoRA trains adapters on a frozen base, which the user supplies, as in Bridge.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = str(tmp_path / "base")
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    fresh = recipe()  # Every call builds fresh config sections.
    fresh.checkpoint.pretrained_checkpoint = str(tmp_path / "base")
    assert fresh.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    assert restored.model.peft == cfg.model.peft
    restored.finalize()
    # Offline packing: fixed-width rows that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert restored.data.has_cu_seqlens()
    seq_length = restored.model.seq_length
    assert get_training_data_sequence_length(restored) == seq_length
    transformer = restored.model.transformer
    assert transformer.max_seq_length_per_sample == seq_length
    # Each conversation is padded to a multiple of the TP size, as Bridge's recipes pad it, so
    # sequence-parallel ranks split it evenly (no padding at TP1).
    specs = restored.data.dataset.offline_packing_specs
    assert specs.packed_sequence_size == seq_length
    assert specs.pad_seq_to_mult == transformer.tensor_model_parallel_size
    # The adapters take the model's precision, which the bf16_mixed preset resolves at finalize.
    assert restored.model.peft.lora_dtype is None
    assert transformer.bf16 and restored.optimizer.bf16
    # Nothing is downloaded, packed or written before training starts.
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize(
    "module,name,world_size,adapted",
    [
        pytest.param(
            *GB200_PEFT,
            {"attention_layer": ATTENTION_ADAPTERS, "mlp_layer": [], "moe_layer": []},
            id="gb200-peft",
        ),
        pytest.param(
            *H200_PEFT,
            {"attention_layer": ATTENTION_ADAPTERS, "mlp_layer": [], "moe_layer": []},
            id="h200-peft",
        ),
        pytest.param(
            *H200_EXPERT_PEFT,
            {
                "attention_layer": ATTENTION_ADAPTERS,
                "mlp_layer": ["mlp.linear_fc1", "mlp.linear_fc2"],
                "moe_layer": ["mlp.experts.linear_fc1", "mlp.experts.linear_fc2"],
            },
            id="h200-expert-peft",
        ),
    ],
)
def test_lora_adapts_the_projections_bridge_adapts(module, name, world_size, adapted):
    """As Bridge's LoRA does: the attention projections in every recipe (linear_qkv also produces
    Beam's attention output gate), plus the dense MLPs and the routed experts in the 32-GPU H200
    recipe. The router and the attention internals stay frozen."""
    cfg = getattr(module, name)()
    lora = cfg.model.peft
    lora.validate()
    stack = beam_hybrid_stack_spec(cfg.model).submodules
    # Beam has no shared experts, so its MoE layers build none of the spec's shared-expert
    # projections.
    assert not cfg.model.transformer.moe_shared_expert_intermediate_size
    found = {
        layer: sorted(
            path
            for path in _spec_paths(getattr(stack, layer))
            if ".shared_experts." not in f".{path}" and selected_components(lora, path)[0]
        )
        for layer in adapted
    }
    assert found == adapted
    assert any(path.endswith(".router") for path in _spec_paths(stack.moe_layer))
    # Bridge's expert recipe gives each routed expert its own adapter pair rather than one shared
    # by the experts of an expert-parallel rank.
    experts = found["moe_layer"]
    assert all(is_grouped_expert_linear(path) for path in experts)
    if experts:
        assert not lora.share_expert_adapters


@pytest.mark.parametrize(
    "module,name,world_size,vocab_size",
    [
        pytest.param(*GB200, None, id="gb200"),
        pytest.param(*H200, None, id="h200"),
        pytest.param(*GB200_SFT, 151936, id="gb200-sft"),
        pytest.param(*H200_SFT, 151936, id="h200-sft"),
        pytest.param(*GB200_PEFT, 151936, id="gb200-peft"),
        pytest.param(*H200_PEFT, 151936, id="h200-peft"),
        pytest.param(*H200_EXPERT_PEFT, 151936, id="h200-expert-peft"),
    ],
)
def test_recipe_reads_the_pinned_hub_config(module, name, world_size, vocab_size, hf_config_reads):
    cfg = getattr(module, name)()
    # Like Bridge, the model config comes from the pinned revision of the released checkpoint.
    assert hf_config_reads == [(HF_ID, HF_REVISION)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.model.vocab_size == vocab_size


@pytest.mark.parametrize(
    "module,name,world_size,rows",
    [
        pytest.param(*GB200, 152064, id="gb200"),
        pytest.param(*H200, 151808, id="h200"),
        pytest.param(*GB200_SFT, 151936, id="gb200-sft"),
        pytest.param(*H200_SFT, 151936, id="h200-sft"),
        pytest.param(*GB200_PEFT, 151936, id="gb200-peft"),
        pytest.param(*H200_PEFT, 151936, id="h200-peft"),
        pytest.param(*H200_EXPERT_PEFT, 151936, id="h200-expert-peft"),
    ],
)
def test_vocabulary_is_the_tokenizers_as_in_bridge(
    module, name, world_size, rows, launch_size, monkeypatch
):
    """As in Bridge: pretraining sizes the vocabulary from the tokenizer's 151,681 tokens, padded
    for TP; SFT and LoRA keep the checkpoint's 151,936 rows so that its weights load."""
    monkeypatch.setattr(
        vocab_utils, "build_tokenizer", lambda config: SimpleNamespace(vocab_size=151681)
    )
    launch_size(world_size)
    cfg = _build(module, name)
    cfg.finalize()
    tp = cfg.model.transformer.tensor_model_parallel_size
    vocab_utils.build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, tp
    )
    resolve_tokenizer_vocab_size(cfg)
    assert (cfg.model.vocab_size, cfg.model.should_pad_vocab) == (rows, False)


@pytest.mark.parametrize(
    "module,name,world_size,fused_adam_masters",
    [
        pytest.param(*GB200, False, id="gb200"),
        pytest.param(*H200, True, id="h200"),
        pytest.param(*GB200_SFT, False, id="gb200-sft"),
        pytest.param(*H200_SFT, False, id="h200-sft"),
        pytest.param(*GB200_PEFT, False, id="gb200-peft"),
        pytest.param(*H200_PEFT, False, id="h200-peft"),
        pytest.param(*H200_EXPERT_PEFT, False, id="h200-expert-peft"),
    ],
)
def test_optimizer_master_weights(module, name, world_size, fused_adam_masters, launch_size):
    """With FP8 off, the precision-aware optimizer's FP32 master weights live in TE FusedAdam.

    That is Bridge's path with mixed_precision.fp8_recipe=delayed; Bridge's default recipe keeps
    them in the distributed optimizer instead. Recipes without the precision-aware optimizer
    keep them in the distributed optimizer in both frameworks.
    """
    launch_size(world_size)
    cfg = _build(module, name)
    cfg.finalize()
    assert cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8 == fused_adam_masters


@pytest.mark.parametrize("module,name,world_size", ALL_RECIPES)
def test_runner_dry_run_validates_recipe(module, name, world_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_recipe.main(["--recipe", f"{module.__name__}:{name}", "--dry-run"])
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.parametrize("module,name,world_size", PEFT_RECIPES)
def test_runner_dry_run_takes_the_lora_base_checkpoint(
    module, name, world_size, monkeypatch, capsys, tmp_path
):
    """A LoRA recipe validates once the launch names its frozen base."""
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    recipe = f"{module.__name__}:{name}"
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        run_recipe.main(["--recipe", recipe, "--dry-run"])
    capsys.readouterr()
    run_recipe.main(
        ["--recipe", recipe, "--dry-run", f"checkpoint.pretrained_checkpoint={tmp_path}"]
    )
    output = capsys.readouterr().out
    assert "Recipe config (not finalized)" in output
    assert f"'pretrained_checkpoint': '{tmp_path}'" in output


@pytest.mark.parametrize("module,name,world_size", [*ALL_RECIPES, *PEFT_RECIPES])
def test_runner_trains_with_the_text_step(module, name, world_size):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(module, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
