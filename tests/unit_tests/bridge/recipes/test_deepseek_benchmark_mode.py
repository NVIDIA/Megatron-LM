# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek recipes with a benchmark mode validate in both modes and differ only by the run."""

import pytest
import torch

from megatron.bridge.models.common.recipes.common import _benchmark_common
from megatron.bridge.models.deepseek.deepseek_v3.recipes.gb200 import deepseek_v3 as v3_gb200
from megatron.bridge.models.deepseek.deepseek_v3.recipes.gb300 import deepseek_v3 as v3_gb300
from megatron.bridge.models.deepseek.deepseek_v3.recipes.vrnvl72 import deepseek_v3 as v3_vrnvl72
from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb300 import deepseek_v4 as v4_gb300
from megatron.bridge.models.deepseek.deepseek_v4.recipes.vrnvl72 import deepseek_v4 as v4_vrnvl72
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.utils import is_te_min_version
from megatron.training.config import PretrainConfigContainer, TokenizerConfig

RECIPES = [
    pytest.param(recipe, id=name)
    for module in (v3_gb200, v3_gb300, v3_vrnvl72, v4_gb300, v4_vrnvl72)
    for name, recipe in vars(module).items()
    if name.endswith("_config") and getattr(recipe, "__module__", None) == module.__name__
]
# What a throughput measurement changes; the model, its parallelism and precision are not here.
BENCHMARK_ONLY = {
    "train.train_iters",
    "train.manual_gc_interval",
    "scheduler.lr_warmup_iters",
    "scheduler.lr_decay_iters",
    "validation.eval_iters",
    "checkpoint.save",
    "checkpoint.load",
    "logger.log_interval",
    "logger.tensorboard_dir",
    "ddp.check_for_nan_in_grad",
    "ddp.check_for_large_grads",
    "rerun_state_machine.check_for_nan_in_loss",
    "rerun_state_machine.rerun_mode",
    "model.transformer.moe_router_force_load_balancing",
    # A training run sizes the model by its tokenizer; a benchmark keeps the model's own size.
    "model.vocab_size",
}


@pytest.fixture(autouse=True)
def blackwell(monkeypatch):
    """Answer DeepSeek-V4's GPU queries as a Blackwell GPU with the fused DSA kernels installed."""
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))


def _fields(value, path=""):
    """Map dotted field paths to values, with quantization recipes (no ``==``) as mappings."""
    if isinstance(value, RecipeConfig):
        value = value.as_dict()
    if isinstance(value, dict):
        return {
            name: leaf
            for key, item in value.items()
            for name, leaf in _fields(item, f"{path}.{key}" if path else key).items()
        }
    return {path: [_fields(item) for item in value] if isinstance(value, list) else value}


@pytest.mark.parametrize("benchmark_mode", [False, True], ids=["training", "benchmark"])
@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    recipe, benchmark_mode, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(256)
    cfg = recipe(benchmark_mode=benchmark_mode)
    model = cfg.model.transformer
    packed_te_graphs = model.sequence_packing_scheduler and model.cuda_graph_impl
    if packed_te_graphs == "transformer_engine" and not is_te_min_version("2.18.0"):
        pytest.skip("Packed Transformer Engine graphs need Transformer Engine 2.18")
    cfg.validate()
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert _fields(restored.to_dict()) == _fields(cfg.to_dict())
    restored.finalize()
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe", RECIPES)
def test_benchmark_mode_keeps_the_model_and_its_parallelism(recipe):
    training, benchmark = _fields(recipe().to_dict()), _fields(
        recipe(benchmark_mode=True).to_dict()
    )
    changed = {
        name
        for name in training.keys() | benchmark.keys()
        if training.get(name) != benchmark.get(name)
    }
    assert changed <= BENCHMARK_ONLY
    run = {"train.train_iters", "checkpoint.save"}
    assert run | {"model.transformer.moe_router_force_load_balancing"} <= changed
    assert recipe.launch_env  # Both modes are launched with the same process environment.


# Generated token ids must fit the model: a small model bounds the mock tokenizer.
@pytest.mark.parametrize("model_vocab,mock_vocab", [(129280, 32000), (1000, 1000)])
def test_benchmark_replaces_a_corpus_with_generated_tokens(model_vocab, mock_vocab, launch_size):
    launch_size(256)
    cfg = v3_gb300.deepseek_v3_pretrain_256gpu_gb300_bf16_config()
    cfg.data.dataset.blend = (["/data/corpus"], None)
    cfg.tokenizer = TokenizerConfig(tokenizer_type="HuggingFaceTokenizer", tokenizer_model="x")
    cfg.model.vocab_size = model_vocab
    _benchmark_common(cfg)
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", mock_vocab)
    cfg.finalize()
    assert cfg.data.dataset_type is MockGPTDataset
