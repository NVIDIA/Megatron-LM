# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4-Flash GB200 recipes build, serialize and finalize as native MLM configs."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers import DeepseekV4Config

from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.bridge.models.deepseek.recipes.gb200 import deepseek_v4
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.determinism import ARG_VALUES_REQUIRED_FOR_DETERMINISM

MODULE = "megatron.bridge.models.deepseek.recipes.gb200.deepseek_v4"

# Recipe name -> GPU count it is written for.
RECIPES = {
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config": 64,
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config": 8,
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config": 64,
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config": 64,
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config": 8,
}

# Deterministic recipe -> the base recipe it wraps without changing the topology.
_P = "deepseek_v4_flash_pretrain_64gpu_gb200_"
_PROXY = "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_"
DETERMINISTIC = {
    f"{_P}bf16_deterministic_config": f"{_P}bf16_config",
    f"{_P}fp8mx_deterministic_config": f"{_P}fp8mx_config",
    f"{_P}fp8mx_library_deterministic_config": f"{_P}fp8mx_library_config",
    f"{_PROXY}deterministic_config": f"{_PROXY}config",
}
DETERMINISTIC_RECIPES = [name for name in RECIPES if "deterministic" in name]
BF16_64GPU = {
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
}
LIBRARY = {
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config",
}
MXFP8 = LIBRARY | {
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config",
}
PROXY = {
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config",
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config",
}

# DeepSeek-V4-Flash's Hugging Face config (values from the repository's config.json), served at
# AutoBridge's config-loading boundary so the tests stay offline.
FLASH = dict(
    architectures=["DeepseekV4ForCausalLM"],
    hidden_size=4096,
    moe_intermediate_size=2048,
    num_hidden_layers=43,
    num_attention_heads=64,
    num_key_value_heads=1,
    head_dim=512,
    q_lora_rank=1024,
    qk_rope_head_dim=64,
    n_routed_experts=256,
    n_shared_experts=1,
    num_experts_per_tok=6,
    scoring_func="sqrtsoftplus",
    norm_topk_prob=True,
    routed_scaling_factor=1.5,
    vocab_size=129280,
    max_position_embeddings=1048576,
    rope_theta=10000,
    compress_rope_theta=160000,
    rope_scaling={
        "type": "yarn",
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "beta_fast": 32,
        "beta_slow": 1,
    },
    # Per-layer compression ratios plus the MTP layer.
    compress_ratios=[0, 0] + [4, 128] * 20 + [4, 0],
    num_hash_layers=3,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    swiglu_limit=10.0,
    sliding_window=128,
    o_groups=8,
    o_lora_rank=1024,
    index_n_heads=64,
    index_head_dim=128,
    index_topk=512,
    num_nextn_predict_layers=1,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    torch_dtype="bfloat16",
)


@pytest.fixture(autouse=True)
def offline_hf_configs(monkeypatch):
    """Keep the tests offline while exercising the real Bridge config conversion."""

    def load(path, *args, **kwargs):
        assert path == deepseek_v4.DEEPSEEK_V4_FLASH_HF_PATH
        return DeepseekV4Config(**FLASH)

    monkeypatch.setattr("megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load)


@pytest.fixture(autouse=True)
def build_host(monkeypatch):
    """Build as on an SM10x host by default; the CPU or H100 test host would turn fused mHC off."""
    monkeypatch.setattr(deepseek_v4, "deepseek_v4_supports_blackwell_fused_kernels", lambda: True)
    # The BF16 and MXFP8 64-GPU recipes offload activations, which needs the TE v1 offload path.
    monkeypatch.setenv("NVTE_CPU_OFFLOAD_V1", "1")

    def set_fused_kernels(supported):
        monkeypatch.setattr(
            deepseek_v4, "deepseek_v4_supports_blackwell_fused_kernels", lambda: supported
        )

    return set_fused_kernels


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


def build(name, launch_size, finalize=True):
    """Build a recipe; finalize it without the cuDNN DSA check, which needs an SM10x GPU."""
    launch_size(RECIPES[name])
    cfg = getattr(deepseek_v4, name)()
    if finalize:
        cfg.model.dsa_kernel_backend = "none"
        cfg.finalize()
    return cfg


def comparable(config_dict):
    """Return a config dict whose quantization recipe compares by value, not identity."""
    config_dict = deepcopy(config_dict)
    transformer = config_dict["model"]["transformer"]
    if transformer.get("quant_recipe") is not None:
        transformer["quant_recipe"] = transformer["quant_recipe"].as_dict()
    return config_dict


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launch_size(RECIPES[name])
    cfg = getattr(deepseek_v4, name)()
    assert isinstance(cfg.model, DeepSeekV4ModelConfig)
    assert cfg.model.dsa_kernel_backend == "cudnn"
    # The cuDNN DSA check in validation and finalization needs an SM10x GPU.
    cfg.model.dsa_kernel_backend = "none"
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert comparable(cfg.to_dict()) == comparable(before)
    fresh = getattr(deepseek_v4, name)()
    fresh.model.dsa_kernel_backend = "none"
    assert comparable(fresh.to_dict()) == comparable(before)  # Every call builds fresh sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert restored.ddp.use_distributed_optimizer
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize(
    "name,pp,vpp,ep,blocks_per_stage",
    [
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config",
            8,
            None,
            8,
            [6, 6, 6, 5, 5, 5, 5, 5],
            id="bf16",
        ),
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config",
            8,
            None,
            4,
            [6, 6, 6, 5, 5, 5, 5, 5],
            id="ep4",
        ),
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
            4,
            4,
            16,
            [3] + [3] * 10 + [2] * 5,
            id="vpp",
        ),
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config",
            4,
            4,
            16,
            [3] + [3] * 10 + [2] * 5,
            id="library",
        ),
        pytest.param(
            "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config", 1, None, 8, [6], id="proxy"
        ),
    ],
)
def test_recipe_keeps_bridge_pipeline_layout(name, pp, vpp, ep, blocks_per_stage, launch_size):
    """Each stage holds whole attention/MoE blocks, with the hash-routed blocks on the first."""
    cfg = build(name, launch_size, finalize=False)
    model = cfg.model
    assert (model.tensor_model_parallel_size, model.context_parallel_size) == (1, 1)
    assert (model.pipeline_model_parallel_size, model.virtual_pipeline_model_parallel_size) == (
        pp,
        vpp,
    )
    assert (model.expert_model_parallel_size, model.expert_tensor_parallel_size) == (ep, 1)
    main_pattern = model.hybrid_layer_pattern.partition("/")[0]
    segments = main_pattern.split("|")
    assert [len(segment) // 2 for segment in segments] == blocks_per_stage
    if pp == 1:
        assert model.pipeline_model_parallel_layout is None
        assert main_pattern == "WEWECEHECEHE"
    else:
        layout = model.pipeline_model_parallel_layout
        assert layout[0][0] == "embedding" and layout[-1][-2:] == ["mtp", "loss"]


@pytest.mark.parametrize(
    "name", ["deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config"] + list(PROXY)
)
def test_recipe_keeps_flash_architecture(name, launch_size):
    """Architecture matches DeepSeek-V4-Flash's converted config; the proxy keeps six blocks."""
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    assert (model.hidden_size, model.num_attention_heads) == (4096, 64)
    assert (model.num_query_groups, model.kv_channels) == (1, 512)
    assert (model.num_moe_experts, model.moe_router_topk, model.moe_num_hash_layers) == (256, 6, 3)
    assert model.mtp_num_layers == 1
    assert model.experimental_attention_variant == "dsv4_hybrid"
    assert model.csa_compress_rotary_base == 160000.0
    assert (cfg.model.vocab_size, cfg.model.make_vocab_size_divisible_by) == (129280, 1280)
    num_layers, num_ratios = (12, 14) if name in PROXY else (86, 88)
    assert len(model.csa_compress_ratios) == num_ratios
    assert cfg.model.hybrid_layer_pattern.replace("|", "").partition("/")[0].count("E") * 2 == (
        num_layers
    )


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_keeps_bridge_training_settings(name, launch_size):
    cfg = build(name, launch_size)
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (256, 1)
    assert cfg.train.train_iters == 1_000_000
    assert (cfg.train.manual_gc, cfg.train.manual_gc_interval) == (True, 5)
    assert (cfg.validation.eval_interval, cfg.validation.eval_iters) == (2000, 32)
    assert cfg.data.dataset.sequence_length == 4096 and cfg.data.dataloader.num_workers == 8
    assert (cfg.logger.log_interval, cfg.checkpoint.save_interval) == (10, 2000)
    assert cfg.checkpoint.async_save is False
    assert cfg.optimizer.clip_grad == 1.0
    if name in BF16_64GPU:
        # Bridge's common Adam, with its effective constant scheduler weight decay.
        assert (cfg.optimizer.lr, cfg.optimizer.min_lr, cfg.optimizer.adam_eps) == (
            3e-4,
            3e-5,
            1e-8,
        )
        assert cfg.scheduler.lr_warmup_iters == 500
        weight_decay = 0.033
    else:
        assert (cfg.optimizer.lr, cfg.optimizer.min_lr, cfg.optimizer.adam_eps) == (
            2.7e-4,
            2.7e-5,
            1e-20,
        )
        assert (cfg.optimizer.adam_beta1, cfg.optimizer.adam_beta2) == (0.9, 0.95)
        assert cfg.scheduler.lr_warmup_iters == 2000
        assert cfg.scheduler.lr_decay_iters == 1_000_000
        assert cfg.optimizer.use_precision_aware_optimizer
        assert (cfg.optimizer.exp_avg_dtype, cfg.optimizer.exp_avg_sq_dtype) == (
            torch.bfloat16,
            torch.bfloat16,
        )
        weight_decay = 0.1
    assert cfg.optimizer.weight_decay == weight_decay
    assert cfg.scheduler.start_weight_decay == cfg.scheduler.end_weight_decay == weight_decay
    if name in PROXY:
        assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
        assert cfg.tokenizer.tokenizer_model == deepseek_v4.DEEPSEEK_V4_FLASH_HF_PATH
    else:
        assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 129280)


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_keeps_bridge_precision(name, launch_size):
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    assert model.bf16 and model.params_dtype == torch.bfloat16
    if name in MXFP8:
        assert (model.fp8, model.fp8_recipe) == ("e4m3", "mxfp8")
        assert model.quant_recipe is not None
        assert model.moe_router_padding_for_quantization
        assert (model.dsa_indexer_loss_coeff, model.dsa_indexer_use_sparse_loss) == (0.0, False)
        gathers_fp8_params = name in LIBRARY
        assert cfg.ddp.fp8_param_gather is gathers_fp8_params
        assert cfg.ddp.reuse_grad_buf_for_mxfp8_param_ag is gathers_fp8_params
    else:
        assert model.fp8 is None and model.quant_recipe is None
        assert (model.dsa_indexer_loss_coeff, model.dsa_indexer_use_sparse_loss) == (0.01, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TE's model-init context needs a GPU")
@pytest.mark.parametrize("outer_fp8_storage", [True, False])
@pytest.mark.parametrize("name", sorted(MXFP8))
def test_mxfp8_quant_recipe_keeps_model_parameter_storage(name, outer_fp8_storage, launch_size):
    """The per-module MXFP8 recipe stores parameters as the model-init context does.

    The library recipes gather FP8 parameters, so the model is built with FP8 storage; the
    other MXFP8 recipes are built with BF16 storage. Without inheritance, the per-module recipe
    would build BF16 parameters in both cases.
    """
    te_ext = pytest.importorskip("megatron.core.extensions.transformer_engine")
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, fp8_model_init

    cfg = build(name, launch_size)
    assert cfg.ddp.fp8_param_gather is (name in LIBRARY)
    recipe = cfg.model.transformer.quant_recipe
    qparams = te_ext.TEQuantizationParams.parse_from_config(
        SimpleNamespace(config=recipe.configs["mxfp8_evaluate_bf16"])
    )
    assert qparams.training_recipe.inherit_model_init_context
    with fp8_model_init(enabled=outer_fp8_storage):
        with te_ext._get_fp8_model_init_for_quant_params(qparams, training=True):
            assert FP8GlobalStateManager.with_fp8_parameters() is outer_fp8_storage


@pytest.mark.parametrize("name", RECIPES)
def test_communication_overlap_matches_bridge_setup(name, launch_size):
    cfg = build(name, launch_size)
    assert cfg.model.transformer.tp_comm_overlap is False
    assert cfg.ddp.overlap_grad_reduce is True
    keeps_param_gather_overlap = "deterministic" not in name or name in LIBRARY
    assert cfg.ddp.overlap_param_gather is keeps_param_gather_overlap
    assert cfg.optimizer.overlap_param_gather is keeps_param_gather_overlap
    # Bridge's derivation: interleaved pipelines align the parameter gather, overlapped or not.
    virtual_pipeline = cfg.model.transformer.virtual_pipeline_model_parallel_size
    assert cfg.ddp.align_param_gather is bool(virtual_pipeline)


@pytest.mark.parametrize("name,base", DETERMINISTIC.items())
def test_deterministic_recipe_changes_only_determinism_settings(name, base, launch_size):
    cfg = build(name, launch_size, finalize=False)
    expected = build(base, launch_size, finalize=False).to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True,
        cross_entropy_loss_fusion=False,
        moe_router_aux_loss_fusion=False,
        tp_comm_overlap=False,
        use_fused_mhc=True,
        mhc_norm_eps_inside_sqrt=False,
        mhc_fused_backend="cutile",
    )
    keeps_param_gather_overlap = name in LIBRARY
    expected["optimizer"]["overlap_param_gather"] = keeps_param_gather_overlap
    expected["comm_overlap"].update(
        tp_comm_overlap=False, overlap_param_gather=keeps_param_gather_overlap
    )
    assert comparable(cfg.to_dict()) == comparable(expected)


@pytest.mark.parametrize(
    "name,topology",
    [
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config",
            {"expert_model_parallel_size"},
            id="ep4",
        ),
        pytest.param(
            "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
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
def test_deterministic_topology_variant_changes_only_topology(name, topology, launch_size):
    cfg = build(name, launch_size, finalize=False).to_dict()
    reference = build(
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config",
        launch_size,
        finalize=False,
    ).to_dict()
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


@pytest.mark.parametrize("name", DETERMINISTIC_RECIPES)
@pytest.mark.parametrize("supported", [True, False])
def test_deterministic_recipe_pins_cutile_mhc_on_any_build_host(
    name, supported, build_host, launch_size
):
    build_host(supported)
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    assert (model.use_fused_mhc, model.mhc_norm_eps_inside_sqrt, model.mhc_fused_backend) == (
        True,
        False,
        "cutile",
    )


@pytest.mark.parametrize("name", DETERMINISTIC_RECIPES)
def test_deterministic_recipe_satisfies_runtime_checks(name, launch_size):
    """The runtime only verifies these settings, so the recipe must set them."""
    model = build(name, launch_size).model.transformer
    assert model.deterministic_mode is True
    for option, required in ARG_VALUES_REQUIRED_FOR_DETERMINISM.items():
        assert getattr(model, option) == required, option
    assert model.moe_router_aux_loss_fusion is False
    # Fused TopK routing and the permute fusion stay on.
    assert model.moe_router_fusion and model.moe_permute_fusion


def test_base_recipe_follows_build_host_for_mhc(build_host, launch_size):
    build_host(False)
    model = build(
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", launch_size
    ).model.transformer
    assert (model.use_fused_mhc, model.mhc_norm_eps_inside_sqrt) == (False, True)


def test_activation_offloading_requires_te_v1_offload(launch_size, monkeypatch):
    """Without NVTE_CPU_OFFLOAD_V1=1, TE >= 2.10 would also offload weights; validation refuses."""
    monkeypatch.setattr(container, "is_te_min_version", lambda version: True)
    cfg = build("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", launch_size, finalize=False)
    cfg.model.dsa_kernel_backend = "none"
    cfg.validate()
    monkeypatch.delenv("NVTE_CPU_OFFLOAD_V1")
    with pytest.raises(ValueError, match="NVTE_CPU_OFFLOAD_V1=1"):
        cfg.validate()


def test_virtual_pipeline_override_needs_a_new_layout(launch_size):
    """A pipeline-size override does not re-segment the pattern; validation names the fix."""
    cfg = build("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", launch_size, finalize=False)
    cfg.model.dsa_kernel_backend = "none"
    cfg.model.virtual_pipeline_model_parallel_size = 2
    with pytest.raises(ValueError, match="set_deepseek_v4_pipeline_model_parallel_layout"):
        cfg.validate()


@pytest.mark.parametrize("name", sorted(PROXY))
def test_runner_dry_run_with_text_step(name, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 8)
    run_recipe.main(
        ["--recipe", f"{MODULE}:{name}", "--dry-run", "model.transformer.dsa_kernel_backend=none"]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out
