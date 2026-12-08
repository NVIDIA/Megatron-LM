# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Recipe overrides edit native config leaves without replacing Python objects."""

import pytest
import torch

from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.training.config.utils import apply_config_overrides


@pytest.mark.parametrize("dtype", ["torch.bfloat16", "bfloat16"])
def test_overrides_preserve_dtype_and_enum(run_config, dtype):
    apply_config_overrides(
        run_config,
        [f"model.transformer.params_dtype={dtype}", "model.transformer.attention_backend=local"],
    )
    assert run_config.model.transformer.params_dtype is torch.bfloat16
    assert run_config.model.transformer.attention_backend is AttnBackend.local
    # Optional typed fields must work even when their initial value is None.
    run_config.model.transformer.pipeline_dtype = None
    apply_config_overrides(run_config, [f"model.transformer.pipeline_dtype={dtype}"])
    assert run_config.model.transformer.pipeline_dtype is torch.bfloat16
    apply_config_overrides(run_config, ["model.transformer.pipeline_dtype=null"])
    assert run_config.model.transformer.pipeline_dtype is None


@pytest.mark.parametrize(
    "override",
    ["model.transformer.params_dtype=invalid", "model.transformer.attention_backend=invalid"],
)
def test_invalid_typed_overrides_fail_before_assignment(run_config, override):
    transformer = run_config.model.transformer
    original = (transformer.params_dtype, transformer.attention_backend)
    with pytest.raises(ValueError, match="Invalid"):
        apply_config_overrides(run_config, [override])
    assert (transformer.params_dtype, transformer.attention_backend) == original


def test_llama_recipe_preserves_bridge_effective_weight_decay(monkeypatch):
    from transformers import LlamaConfig

    from megatron.bridge.models.llama.recipes.h100.llama import llama3_8b_pretrain_config

    # Keep the scheduler test offline while exercising real Bridge config conversion.
    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry",
        lambda *args, **kwargs: LlamaConfig(architectures=["LlamaForCausalLM"]),
    )
    cfg = llama3_8b_pretrain_config()
    cfg.scheduler.finalize_scheduler_config(cfg.optimizer.weight_decay)
    assert cfg.optimizer.weight_decay == 0.033
    assert cfg.scheduler.start_weight_decay == cfg.scheduler.end_weight_decay == 0.033
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"


def test_overrides_preserve_native_objects_and_leave_finalization_to_startup(run_config):
    transformer = run_config.model.transformer
    activation = transformer.activation_func
    layout = PipelineParallelLayerLayout.from_str("Et*2L", pipeline_model_parallel_size=1)
    transformer.pipeline_model_parallel_layout = layout
    apply_config_overrides(
        run_config,
        [
            "train.train_iters=4",
            "train.train_iters=8",
            "optimizer.lr=3e-4",
            "train.manual_gc=true",
            "train.exit_interval=null",
            "profiling.profile_ranks=[2,4]",
        ],
    )
    assert run_config.train.train_iters == 8
    assert run_config.optimizer.lr == 3e-4
    assert run_config.train.manual_gc is True
    assert run_config.train.exit_interval is None
    assert run_config.profiling.profile_ranks == [2, 4]
    assert run_config.model.transformer is transformer
    assert transformer.activation_func is activation
    assert transformer.pipeline_model_parallel_layout is layout
    assert not run_config._finalized


@pytest.mark.parametrize(
    "layout", ["Et*2|t*2L", "[[embedding,decoder,decoder],[decoder,decoder,loss]]", "null"]
)
def test_pipeline_layout_override_is_normalized_at_finalization(run_config, layout):
    from megatron.bridge.models.common.transformer_config import TransformerConfig

    transformer = TransformerConfig(num_layers=4, hidden_size=128, num_attention_heads=4)
    run_config.model.transformer = transformer
    apply_config_overrides(
        run_config,
        [
            "model.transformer.pipeline_model_parallel_size=2",
            f"model.transformer.pipeline_model_parallel_layout={layout}",
        ],
    )
    assert not isinstance(transformer.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
    assert not run_config._finalized
    transformer.finalize()
    if layout == "null":
        assert transformer.pipeline_model_parallel_layout is None
    else:
        assert isinstance(transformer.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
        assert transformer.pipeline_model_parallel_layout.layout == (
            PipelineParallelLayerLayout.from_str("Et*2|t*2L", pipeline_model_parallel_size=2).layout
        )


@pytest.mark.parametrize(
    "override",
    [
        "train.typo=2",
        "train.train_iters.value=2",
        "_finalized=true",
        "train={}",
        "train.train_iters",
        "model.transformer.activation_func=silu",
    ],
)
def test_invalid_override_cannot_create_phantom_fields(run_config, override):
    with pytest.raises(ValueError):
        apply_config_overrides(run_config, [override])
    assert not hasattr(run_config.train, "typo")
    assert not run_config._finalized


def test_rank_local_failure_reaches_launcher_without_collective_teardown(run_config, monkeypatch):
    from examples.bridge.recipes import run_recipe
    from megatron.core import parallel_state
    from megatron.training import api

    def fail_training(*args, **kwargs):
        raise RuntimeError("rank-local dataset failure")

    def fail_teardown():
        pytest.fail("Collective teardown can hide the rank-local exception")

    run_config.forward_step = LLM_STEP
    monkeypatch.setattr(run_recipe, "_load_callable", lambda path: lambda: run_config)
    monkeypatch.setattr(api, "pretrain", fail_training)
    monkeypatch.setattr(parallel_state, "destroy_model_parallel", fail_teardown)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.destroy_process_group", fail_teardown)
    with pytest.raises(RuntimeError, match="rank-local dataset failure"):
        run_recipe.main(["--recipe", "test:recipe"])


LLM_STEP = "megatron.training.forward_steps.llm_step:forward_step"
VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


@pytest.fixture
def launch_recipe(run_config, monkeypatch):
    """Run run_recipe.py on ``run_config`` through MLM's pretrain, up to the training loop.

    The returned function takes the arguments after ``--recipe`` and returns the forward steps
    that reached the training loop.
    """
    from examples.bridge.recipes import run_recipe
    from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
    from megatron.training import api, global_vars
    from megatron.training.config import DataConfig

    run_config.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=16,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
        dataset_type=MockGPTDataset,
    )
    # pretrain registers the run config itself.
    monkeypatch.setattr(global_vars, "_GLOBAL_ROOT_CONFIG_CONTAINER", None)
    steps = []
    monkeypatch.setattr(api, "pretrain_loop", lambda *args, **kwargs: steps.append(args[3]))
    monkeypatch.setattr(run_recipe, "_load_callable", lambda path: lambda: run_config)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)

    def launch(*args):
        run_recipe.main(["--recipe", "test:recipe", *args])
        return steps

    return launch


def test_run_recipe_trains_with_the_recipe_forward_step(run_config, launch_recipe):
    from megatron.training.forward_steps.vlm_step import forward_step

    # The recipe's step, not one chosen from the model config type (GPT here).
    run_config.forward_step = VLM_STEP
    assert launch_recipe() == [forward_step]
    assert run_config.forward_step == VLM_STEP


def test_forward_step_override_replaces_the_recipe_step(run_config, launch_recipe):
    from megatron.training.forward_steps.vlm_step import forward_step

    run_config.forward_step = LLM_STEP
    assert launch_recipe(f"forward_step={VLM_STEP}") == [forward_step]


def test_run_recipe_without_a_forward_step_says_how_to_set_one(launch_recipe):
    with pytest.raises(ValueError, match=r"cfg\.forward_step.*forward_step=module:function"):
        launch_recipe()


def test_forward_step_outside_the_config_target_allowlist_is_rejected(launch_recipe):
    from megatron.training.config.instantiate_utils import InstantiationException

    # Overrides and saved configs can set the field, so it loads only allowlisted targets.
    with pytest.raises(InstantiationException, match="not in the allowlist"):
        launch_recipe("forward_step=os:system")


def test_a_recipe_can_allow_its_own_forward_step(run_config, launch_recipe):
    import json

    from megatron.training.config.instantiate_utils import InstantiationException, target_allowlist

    # json.dumps stands in for a step in the user's own module.
    run_config.forward_step = "json:dumps"
    with pytest.raises(InstantiationException, match="not in the allowlist"):
        launch_recipe()
    target_allowlist.add_exact("json.dumps")
    try:
        assert launch_recipe() == [json.dumps]
    finally:
        target_allowlist.remove_exact("json.dumps")


def test_successful_run_releases_model_parallel_state_before_process_group(run_config, monkeypatch):
    from examples.bridge.recipes import run_recipe
    from megatron.core import parallel_state
    from megatron.training import api

    run_config.forward_step = LLM_STEP
    calls = []
    monkeypatch.setattr(run_recipe, "_load_callable", lambda path: lambda: run_config)
    monkeypatch.setattr(api, "pretrain", lambda *args, **kwargs: calls.append("pretrain"))
    # Model-parallel teardown finalizes NCCL EP, which borrows a communicator that
    # destroying the process group first would leave dangling, hanging the exit.
    monkeypatch.setattr(
        parallel_state, "destroy_model_parallel", lambda: calls.append("model parallel")
    )
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr(
        "torch.distributed.destroy_process_group", lambda: calls.append("process group")
    )
    run_recipe.main(["--recipe", "test:recipe"])
    assert calls == ["pretrain", "model parallel", "process group"]


@pytest.mark.parametrize(
    "reference",
    ["megatron.training.forward_steps.llm_step.forward_step", f"{LLM_STEP}:extra", ":forward_step"],
)
def test_malformed_forward_step_is_rejected(run_config, launch_recipe, reference):
    run_config.forward_step = reference
    with pytest.raises(ValueError, match="module:function reference"):
        launch_recipe()


def test_dry_run_resolves_the_forward_step(run_config, launch_recipe, monkeypatch, capsys):
    from megatron.training.config.instantiate_utils import InstantiationException

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_config.forward_step = "megatron.training.forward_steps.llm_step:missing_step"
    with pytest.raises(InstantiationException, match="missing_step"):
        launch_recipe("--dry-run")
    assert launch_recipe("--dry-run", f"forward_step={VLM_STEP}") == []
    assert repr(VLM_STEP) in capsys.readouterr().out
