# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4 recipes build, serialize and finalize as native MLM configs, offline."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import DeepseekV4Config

from megatron.bridge.models.deepseek.deepseek_v4 import deepseek_v4_bridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb200 import deepseek_v4 as gb200_recipes
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.core.optimizer.optimizer_config import resolve_layer_wise_distributed_optimizer
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.determinism import ARG_VALUES_REQUIRED_FOR_DETERMINISM
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

FLASH_ID = "deepseek-ai/DeepSeek-V4-Flash"
# The config.json the recipes read; the fixture name carries the Hugging Face revision it was
# copied from.
HF_FIXTURES = {FLASH_ID: "deepseek_v4_flash_60d8d707_config.json"}

# (recipe name, GPUs it is written for)
RECIPES = [
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config", 64),
    ("deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config", 8),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config", 64),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config", 64),
    ("deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config", 8),
]
NAMES = [name for name, _ in RECIPES]
LAUNCH_SIZES = dict(RECIPES)
# Deterministic recipes pin fused cuTile mHC; the others follow the GPU that builds them.
DETERMINISTIC_NAMES = [name for name in NAMES if "deterministic" in name]
HOST_FOLLOWING_NAMES = [name for name in NAMES if name not in DETERMINISTIC_NAMES]
# Deterministic recipe -> the base recipe it wraps without changing the topology.
_P = "deepseek_v4_flash_pretrain_64gpu_gb200_"
_PROXY = "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_"
DETERMINISTIC_BASES = {
    f"{_P}bf16_deterministic_config": f"{_P}bf16_config",
    f"{_P}fp8mx_deterministic_config": f"{_P}fp8mx_config",
    f"{_P}fp8mx_library_deterministic_config": f"{_P}fp8mx_library_config",
    f"{_PROXY}deterministic_config": f"{_PROXY}config",
}
# The deterministic recipe whose parameter all-gather stays overlapped.
OVERLAPPED_PARAM_GATHER = {f"{_P}fp8mx_library_deterministic_config"}
RECIPE_PARAMS = [pytest.param(name, size, id=name) for name, size in RECIPES]
NULL_TOKENIZER_PARAMS = [param for param in RECIPE_PARAMS if "proxy" not in param.values[0]]
MUON_PARAMS = [param for param in RECIPE_PARAMS if "muon" in param.values[0]]


def _recipe(name):
    """Return the recipe function ``name``."""
    return getattr(gb200_recipes, name)


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipes' Hugging Face config locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append(str(path))
        # Like Bridge, the recipes read the repository's default revision. The config has no
        # auto_map, so it needs no remote code.
        assert kwargs.get("revision") is None and not kwargs.get("trust_remote_code")
        fixture = Path(__file__).parent / "fixtures" / HF_FIXTURES[str(path)]
        return DeepseekV4Config.from_dict(json.loads(fixture.read_text()))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    """Answer the recipes', the converter's and finalization's GPU queries as a Hopper GPU, unless
    a test says otherwise.

    Fused DSA kernel packages belong to the training environment, not to a recipe, so the config
    check for them is skipped here.
    """
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )

    def set_gpu(*, blackwell, fused_dsa_kernels=False):
        capability = (10, 0) if blackwell else (9, 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
        for module in (gb200_recipes, deepseek_v4_bridge):
            monkeypatch.setattr(
                module, "deepseek_v4_supports_blackwell_fused_kernels", lambda: blackwell
            )
        monkeypatch.setattr(
            deepseek_v4_bridge, "deepseek_v4_supports_fused_dsa_kernels", lambda: fused_dsa_kernels
        )

    set_gpu(blackwell=False)
    return set_gpu


@pytest.fixture(autouse=True)
def te_v1_offload(monkeypatch):
    """Launch as Bridge does: the 64-GPU PP8 recipes offload activations through TE's v1 path."""
    monkeypatch.setenv("NVTE_CPU_OFFLOAD_V1", "1")


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


def _comparable(value):
    """A serialized config with quantization recipes as mappings (RecipeConfig has no ``==``)."""
    if isinstance(value, RecipeConfig):
        return value.as_dict()
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    return value


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = _recipe(name)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is DeepSeekV4ModelConfig
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = _comparable(deepcopy(cfg.to_dict()))
    cfg.validate()
    assert _comparable(cfg.to_dict()) == before
    assert _comparable(recipe().to_dict()) == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert _comparable(restored.to_dict()) == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", NAMES)
def test_architecture_comes_from_the_hf_config(name, hf_config_reads):
    cfg = _recipe(name)()
    assert hf_config_reads == [FLASH_ID]
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": FLASH_ID}
    model = cfg.model.transformer
    assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (4096, 64, 256)
    assert model.moe_router_topk_scaling_factor == 1.5
    assert model.moe_router_score_function == "sqrtsoftplus"
    assert model.mtp_hybrid_override_pattern == "WE"
    # One entry per hybrid layer of the main decoder and the MTP depth (attention, then MoE).
    assert len(model.csa_compress_ratios) == model.num_layers + 2


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_pipeline_segments_keep_attention_and_moe_pairs(name, world_size, launch_size):
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    model = cfg.model.transformer
    main_pattern, _, mtp_pattern = cfg.model.hybrid_layer_pattern.partition(Symbols.MTP_SEPARATOR)
    assert mtp_pattern == "WE"
    assert parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).mtp_num_depths == 1
    segments = main_pattern.split(Symbols.PIPE)
    stages = model.pipeline_model_parallel_size * (model.virtual_pipeline_model_parallel_size or 1)
    assert len(segments) == stages
    assert all(len(segment) % 2 == 0 and set(segment[1::2]) == {"E"} for segment in segments)
    blocks = sum(len(segment) for segment in segments) // 2
    # DeepSeek-V4-Flash has 43 blocks; the proxy keeps six.
    assert blocks == (6 if "proxy" in name else 43)
    assert model.num_layers == 2 * blocks
    # Hash-routed MoE layers read token IDs, which only the embedding stage holds.
    assert len(segments[0]) // 2 >= model.moe_num_hash_layers
    if stages == 1:
        assert model.pipeline_model_parallel_layout is None
    else:
        layout = model.pipeline_model_parallel_layout.input_data
        assert layout[0][0] == "embedding" and layout[-1][-2:] == ["mtp", "loss"]
        assert [stage.count("decoder") for stage in layout] == [len(s) for s in segments]


@pytest.mark.parametrize("blackwell", [False, True], ids=["hopper", "blackwell"])
@pytest.mark.parametrize("name", HOST_FOLLOWING_NAMES)
def test_fused_kernels_follow_the_gpu(name, blackwell, gpu):
    """As in Bridge, fused mHC is on only when built on Blackwell; DSA always uses cuDNN."""
    gpu(blackwell=blackwell, fused_dsa_kernels=blackwell)
    model = _recipe(name)().model.transformer
    assert model.use_fused_mhc is blackwell
    assert model.mhc_norm_eps_inside_sqrt is not blackwell  # Fused mHC adds eps outside the sqrt.
    assert model.dsa_kernel_backend == "cudnn"


@pytest.mark.parametrize("name,world_size", NULL_TOKENIZER_PARAMS)
def test_mock_vocabulary_is_the_model_vocabulary(name, world_size, launch_size):
    """As in Bridge, a NullTokenizer the size of DeepSeek-V4's 129,280-token vocabulary is used."""
    launch_size(world_size)
    cfg = _recipe(name)()
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 129280)
    cfg.finalize()
    # What MLM does at startup: build the tokenizer, then bind its padded size if the model has
    # none.
    tokenizer = build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, 1
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 129280 and tokenizer.eod == 129279


@pytest.mark.parametrize("name,world_size", MUON_PARAMS)
def test_muon_runs_without_the_layer_wise_optimizer(name, world_size, launch_size):
    """As in Bridge, Muon runs on each data-parallel rank, not as the layer-wise optimizer."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    optimizer = cfg.optimizer
    assert resolve_layer_wise_distributed_optimizer(
        optimizer.optimizer,
        optimizer.use_distributed_optimizer,
        optimizer.use_layer_wise_distributed_optimizer,
    ) == ("muon", False)
    assert not cfg.ddp.use_distributed_optimizer


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_shorter_runs_keep_the_bridge_decay_horizon(name, world_size, launch_size):
    """Bridge fixes a tuned recipe's decay horizon when built; base recipes follow train_iters."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.train.train_iters = 100
    cfg.scheduler.lr_warmup_iters = 10
    cfg.finalize()
    fixed = cfg.optimizer.lr == 2.7e-4  # The tuned Adam and Muon recipes.
    assert cfg.scheduler.lr_decay_iters == (1_000_000 if fixed else 100)


def test_mxfp8_library_recomputes_whole_moe_block(launch_size):
    launch_size(64)
    cfg = gb200_recipes.deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config()
    cfg.finalize()
    assert cfg.model.transformer.recompute_granularity == "selective"
    assert cfg.model.transformer.recompute_modules == ["mla_up_proj", "moe"]


def test_module_exports_its_recipes():
    assert sorted(gb200_recipes.__all__) == sorted(NAMES)


@pytest.mark.parametrize("name,base", DETERMINISTIC_BASES.items())
def test_deterministic_recipe_changes_only_determinism_settings(name, base):
    cfg = _recipe(name)().to_dict()
    expected = _recipe(base)().to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True,
        cross_entropy_loss_fusion=False,
        moe_router_aux_loss_fusion=False,
        tp_comm_overlap=False,
        use_fused_mhc=True,
        mhc_norm_eps_inside_sqrt=False,
        mhc_fused_backend="cutile",
    )
    overlapped = name in OVERLAPPED_PARAM_GATHER
    expected["optimizer"]["overlap_param_gather"] = overlapped
    expected["comm_overlap"].update(tp_comm_overlap=False, overlap_param_gather=overlapped)
    assert _comparable(cfg) == _comparable(expected)


@pytest.mark.parametrize(
    "name,topology",
    [
        pytest.param(
            f"{_P}bf16_ep4_deterministic_config", {"expert_model_parallel_size"}, id="ep4"
        ),
        pytest.param(
            f"{_P}bf16_vpp_deterministic_config",
            {
                "pipeline_model_parallel_size",
                "virtual_pipeline_model_parallel_size",
                "expert_model_parallel_size",
                "pipeline_model_parallel_layout",
            },
            id="vpp",
        ),
    ],
)
def test_deterministic_topology_variant_changes_only_topology(name, topology):
    cfg = _recipe(name)().to_dict()
    reference = _recipe(f"{_P}bf16_deterministic_config")().to_dict()
    changed_transformer = {
        key
        for key, value in cfg["model"]["transformer"].items()
        if reference["model"]["transformer"].get(key) != value
    }
    assert changed_transformer <= topology and "expert_model_parallel_size" in changed_transformer
    changed_model = {
        key
        for key in cfg["model"]
        if key != "transformer" and cfg["model"][key] != reference["model"][key]
    }
    assert changed_model <= {"hybrid_layer_pattern"}
    del cfg["model"], reference["model"]
    assert cfg == reference


@pytest.mark.parametrize("blackwell", [False, True], ids=["hopper", "blackwell"])
@pytest.mark.parametrize("name", DETERMINISTIC_NAMES)
def test_deterministic_recipe_pins_cutile_mhc_on_any_build_host(name, blackwell, gpu, launch_size):
    gpu(blackwell=blackwell, fused_dsa_kernels=blackwell)
    launch_size(LAUNCH_SIZES[name])
    cfg = _recipe(name)()
    cfg.finalize()
    model = cfg.model.transformer
    assert (model.use_fused_mhc, model.mhc_norm_eps_inside_sqrt, model.mhc_fused_backend) == (
        True,
        False,
        "cutile",
    )


@pytest.mark.parametrize("name", DETERMINISTIC_NAMES)
def test_deterministic_recipe_satisfies_runtime_checks(name, launch_size):
    """The runtime only verifies these settings, so the recipe must set them."""
    launch_size(LAUNCH_SIZES[name])
    cfg = _recipe(name)()
    cfg.finalize()
    model = cfg.model.transformer
    assert model.deterministic_mode is True
    for option, required in ARG_VALUES_REQUIRED_FOR_DETERMINISM.items():
        assert getattr(model, option) == required, option
    assert model.moe_router_aux_loss_fusion is False and model.tp_comm_overlap is False
    # Fused TopK routing and the permute fusion stay on.
    assert model.moe_router_fusion and model.moe_permute_fusion


@pytest.mark.parametrize("name", DETERMINISTIC_NAMES)
def test_deterministic_recipe_param_gather_overlap(name, launch_size):
    """Finalization keeps the optimizer's parameter all-gather setting in the DDP config."""
    launch_size(LAUNCH_SIZES[name])
    cfg = _recipe(name)()
    cfg.finalize()
    overlapped = name in OVERLAPPED_PARAM_GATHER
    assert cfg.optimizer.overlap_param_gather is overlapped
    assert cfg.ddp.overlap_param_gather is overlapped
    assert cfg.ddp.overlap_grad_reduce is True


def test_activation_offloading_requires_te_v1_offload(launch_size, monkeypatch):
    """Without NVTE_CPU_OFFLOAD_V1=1, TE >= 2.10 would also offload weights; validation refuses."""
    monkeypatch.setattr(container, "is_te_min_version", lambda version: True)
    launch_size(64)
    cfg = gb200_recipes.deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    cfg.validate()
    monkeypatch.delenv("NVTE_CPU_OFFLOAD_V1")
    with pytest.raises(ValueError, match="NVTE_CPU_OFFLOAD_V1=1"):
        cfg.validate()


@pytest.mark.parametrize("name", [f"{_PROXY}config", f"{_PROXY}deterministic_config"])
def test_runner_dry_run_with_text_step(name, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 8)
    run_recipe.main(["--recipe", f"{gb200_recipes.__name__}:{name}", "--dry-run"])
    assert "Recipe config (not finalized)" in capsys.readouterr().out
