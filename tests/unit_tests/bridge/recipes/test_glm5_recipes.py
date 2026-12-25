# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5 and GLM-5.2 LoRA recipes build, serialize and finalize as native MLM configs, offline."""

import dataclasses
import functools
import json
from copy import deepcopy
from pathlib import Path

import pytest
from transformers import GlmMoeDsaConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.sources.hf import resolve_hf_dataset_source
from megatron.bridge.models.glm.glm5.glm5_config import GLM5ModelConfig
from megatron.bridge.models.glm.glm5.modeling.hybrid_stack import glm_hybrid_stack_spec
from megatron.bridge.models.glm.glm5.recipes.gb200 import glm5 as gb200_recipes
from megatron.bridge.models.glm.glm5.recipes.h100 import glm5 as h100_recipes
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.core.tokenizers.utils.build_tokenizer import vocab_size_with_padding
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig
from megatron.training.peft.utils import selected_components

GLM52_ID = "zai-org/GLM-5.2"
GLM5_ID = "zai-org/GLM-5"
# Hugging Face model -> (revision the recipes pin, as Bridge's do; the config.json these tests serve
# for it). Each fixture is that revision's config.json, and its file name carries the revision.
HF_CONFIGS = {
    GLM52_ID: ("4d67f66cc64d3219133b767c253b2ad1425c6c88", "glm52_4d67f66c_config.json"),
    GLM5_ID: ("4e6698ba8e85059d749020e3c4d2123719f23926", "glm5_4e6698ba_config.json"),
}
# The tokenizer has fewer tokens than the checkpoint's embedding table.
GLM_TOKENIZER_VOCAB_SIZE = 154856

# (LoRA recipe name, GPUs it is written for, Hugging Face model it reads). Each trains on 2,048-token
# Tulu 3 packs for 100 iterations.
PEFT_RECIPES = [
    ("glm52_peft_208gpu_h100_bf16_config", 208, GLM52_ID),
    ("glm52_peft_192gpu_gb200_bf16_config", 192, GLM52_ID),
    ("glm5_peft_192gpu_gb200_bf16_config", 192, GLM5_ID),
]
PEFT_PARAMS = [pytest.param(name, size, hf_id, id=name) for name, size, hf_id in PEFT_RECIPES]
# One recipe module per GPU, as in Bridge's recipes/glm/<gpu>/glm5.py.
RECIPE_MODULES = {"h100": h100_recipes, "gb200": gb200_recipes}
# Decoder layers per pipeline stage. The last stage also holds the MTP layer and the loss heads.
STAGES = {
    "glm52_peft_208gpu_h100_bf16_config": [6, 4] + [8] * 6 + [4] * 5,
    "glm52_peft_192gpu_gb200_bf16_config": [14, 12, 12, 12, 12, 16],
    "glm5_peft_192gpu_gb200_bf16_config": [14, 12, 12, 12, 12, 16],
}


def _recipe(name):
    """Return recipe ``name`` from the module of the GPU it is written for (``<n>gpu_<gpu>``)."""
    gpu = name.split("gpu_")[1].split("_")[0]
    return getattr(RECIPE_MODULES[gpu], name)


def _build(name):
    """Supply the frozen base checkpoint required for LoRA validation."""
    cfg = _recipe(name)()
    cfg.checkpoint.pretrained_checkpoint = "glm-base"
    return cfg


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipes' Hugging Face configs locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        revision, fixture = HF_CONFIGS[str(path)]
        requested = kwargs.get("revision")
        assert requested == revision, f"{path} read at revision {requested}"
        # The config has no auto_map, so it needs no remote code.
        assert not kwargs.get("trust_remote_code")
        reads.append(str(path))
        config_dict = json.loads((Path(__file__).parent / "fixtures" / fixture).read_text())
        return GlmMoeDsaConfig.from_dict(config_dict)

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def no_fused_dsa_package_check(monkeypatch):
    """Fused DSA kernel packages belong to the training environment, not to a recipe."""
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_architecture_comes_from_the_pinned_hf_config(name, world_size, hf_id, hf_config_reads):
    cfg = _recipe(name)()
    assert hf_config_reads == [hf_id]
    revision = HF_CONFIGS[hf_id][0]
    assert cfg.model.extra_checkpoint_metadata == {
        "hf_model_id": hf_id,
        "hf_model_revision": revision,
    }
    model = cfg.model.transformer
    assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (6144, 64, 256)
    assert (model.q_lora_rank, model.kv_lora_rank) == (2048, 512)
    assert (model.dsa_indexer_n_heads, model.dsa_indexer_head_dim, model.dsa_indexer_topk) == (
        32,
        128,
        2048,
    )
    # GLM-5.2 computes DSA top-k indices in layers 0-2 and every fourth layer from layer 6 on, and
    # the layers in between reuse them. GLM-5 computes them in every layer.
    if hf_id == GLM52_ID:
        assert (model.dsa_indexer_topk_freq, model.dsa_indexer_skip_topk_offset) == (4, 3)
        assert model.rotary_base == 8_000_000
    else:
        assert (model.dsa_indexer_topk_freq, model.dsa_indexer_skip_topk_offset) == (1, 0)
        assert model.rotary_base == 1_000_000


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_pipeline_stages_start_on_dsa_topk_layers(name, world_size, hf_id, launch_size):
    """Each stage keeps whole attention/MLP pairs and starts on a layer that computes its top-k."""
    launch_size(world_size)
    cfg = _build(name)
    cfg.finalize()
    model = cfg.model.transformer
    main_pattern, _, mtp_pattern = cfg.model.hybrid_layer_pattern.partition(Symbols.MTP_SEPARATOR)
    assert mtp_pattern == "DE"
    assert parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).mtp_num_depths == 1
    segments = main_pattern.split(Symbols.PIPE)
    assert [len(segment) // 2 for segment in segments] == STAGES[name]
    assert len(segments) == model.pipeline_model_parallel_size
    layers = sum(STAGES[name])
    assert model.num_layers == 2 * layers
    # Three dense layers, then MoE layers.
    assert "".join(segments) == "D-" * 3 + "DE" * (layers - 3)
    first_layer = 0
    for count in STAGES[name]:
        assert not is_dsa_skip_topk_layer(
            first_layer + 1, model.dsa_indexer_skip_topk_offset, model.dsa_indexer_topk_freq
        )
        first_layer += count


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_vocabulary_matches_the_checkpoint(name, world_size, hf_id, launch_size):
    """Keep all 154,880 rows of the frozen base's embedding table at startup."""
    launch_size(world_size)
    cfg = _build(name)
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.tokenizer_model) == (
        "HuggingFaceTokenizer",
        hf_id,
    )
    assert cfg.model.vocab_size == 154880
    cfg.finalize()
    # Simulate startup with the padded tokenizer vocabulary.
    cfg.tokenizer.padded_vocab_size = vocab_size_with_padding(
        GLM_TOKENIZER_VOCAB_SIZE,
        cfg.model.make_vocab_size_divisible_by,
        cfg.model.transformer.tensor_model_parallel_size,
        logging_enabled=False,
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 154880


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_shorter_runs_keep_the_decay_horizon(name, world_size, hf_id, launch_size):
    """As in Bridge, the learning-rate decay horizon is fixed when the recipe is built."""
    launch_size(world_size)
    cfg = _build(name)
    cfg.train.train_iters = 10
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(
    name, world_size, hf_id, launch_size
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(world_size)
    cfg = _build(name)
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_tulu3_recipes_read_the_pinned_dataset_revision(name, world_size, hf_id):
    """Use the first 10,000 Tulu 3 conversations at the dataset revision Bridge pins."""
    source = resolve_hf_dataset_source(_recipe(name)().data.dataset.hf_dataset)
    assert source.path_or_dataset == "allenai/tulu-3-sft-mixture"
    assert source.split == "train[:10000]"
    assert source.load_kwargs == {"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"}


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_runner_dry_run_takes_a_pretrained_checkpoint(
    name, world_size, hf_id, monkeypatch, capsys, tmp_path
):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    module = _recipe(name).__module__
    run_recipe.main(
        [
            "--recipe",
            f"{module}:{name}",
            "--dry-run",
            f"checkpoint.pretrained_checkpoint={tmp_path}",
        ]
    )
    output = capsys.readouterr().out
    assert "Recipe config (not finalized)" in output
    assert f"'pretrained_checkpoint': '{tmp_path}'" in output


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_peft_recipe_validates_serializes_and_finalizes(
    name, world_size, hf_id, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = _recipe(name)
    cfg = recipe()
    assert type(cfg.model) is GLM5ModelConfig
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    assert isinstance(cfg.model.peft, LoRAConfig)
    # Native LoRA trains adapters on a frozen base, which the user supplies.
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
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == restored.model.seq_length == 2048
    assert restored.model.transformer.max_seq_length_per_sample == 2048
    # The adapters take the model's precision, which the bf16_mixed preset resolves at finalize.
    assert restored.model.peft.lora_dtype is None
    assert restored.model.transformer.bf16 and restored.optimizer.bf16
    # Nothing is downloaded, packed or written before training starts.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_peft_packs_keep_bridges_padding(name, world_size, hf_id, launch_size):
    """Bridge pads each conversation to a multiple of 4 in these recipes. Without context or
    sequence parallelism finalization needs no larger multiple and keeps it, so the packs are the
    ones Bridge builds."""
    launch_size(world_size)
    cfg = _build(name)
    specs = cfg.data.dataset.offline_packing_specs
    cfg.finalize()
    model = cfg.model.transformer
    assert (model.context_parallel_size, model.tensor_model_parallel_size) == (1, 1)
    assert specs.pad_seq_to_mult == 4
    assert specs.packed_sequence_size == 2048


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


@pytest.mark.parametrize("name,world_size,hf_id", PEFT_PARAMS)
def test_lora_adapts_the_mla_projections_only(name, world_size, hf_id):
    """As Bridge's LoRA does, the adapters go on the MLA projections of the DSA attention layers,
    the MTP layer's included (it is built from the same spec). The DSA indexer, the dense MLP and
    the experts stay frozen."""
    cfg = _recipe(name)()
    lora = cfg.model.peft
    lora.validate()
    stack = glm_hybrid_stack_spec(cfg.model).submodules
    adapted = {
        layer: sorted(
            path
            for path in _spec_paths(getattr(stack, layer))
            if selected_components(lora, path)[0]
        )
        for layer in ("dsa_layer", "mlp_layer", "moe_layer")
    }
    assert adapted == {
        "dsa_layer": [
            "self_attention.linear_kv_down_proj",
            "self_attention.linear_kv_up_proj",
            "self_attention.linear_proj",
            "self_attention.linear_q_down_proj",
            "self_attention.linear_q_up_proj",
        ],
        "mlp_layer": [],
        "moe_layer": [],
    }
    indexer = [path for path in _spec_paths(stack.dsa_layer) if ".indexer." in path]
    assert indexer and not any(selected_components(lora, path)[0] for path in indexer)
