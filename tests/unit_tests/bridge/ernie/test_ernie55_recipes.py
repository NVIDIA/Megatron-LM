# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native recipe overrides and architecture sources for ERNIE 5.5."""

import json
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.ernie import ernie55_step
from megatron.bridge.models.ernie.recipes import (
    ERNIE55_HF_PATH_ENV,
    ernie55_pretrain_256k_64gpu_gb300_bf16_config,
    ernie55_sft_64gpu_gb200_bf16_config,
    ernie55_sft_64gpu_gb300_bf16_config,
    ernie55_sft_128gpu_h100_bf16_config,
)
from megatron.bridge.models.ernie.training import (
    _Ernie55Training,
    _training_bindings,
    apply_overrides,
    pretrain,
)
from tests.unit_tests.bridge.ernie.ernie55_hf_configs import full_size_config

pytestmark = pytest.mark.unit


@pytest.fixture()
def recipe(monkeypatch):
    """Build an offline architecture, independent of any checkpoint on the machine."""
    monkeypatch.delenv(ERNIE55_HF_PATH_ENV, raising=False)
    return ernie55_pretrain_256k_64gpu_gb300_bf16_config()


def test_layout_overrides_keep_the_data_partition_in_sync(recipe):
    """Either CP option overrides the preset, with legacy contiguous taking precedence."""
    model = recipe.model.transformer
    assert model.attention_cp_layout == model.cp_partition_mode == "zigzag"
    apply_overrides(recipe, ["model.cp_partition_mode=contiguous"])
    assert model.attention_cp_layout == model.cp_partition_mode == "contiguous"
    apply_overrides(recipe, ["model.attention_cp_layout=zigzag"])
    assert model.attention_cp_layout == model.cp_partition_mode == "zigzag"
    apply_overrides(
        recipe, ["model.cp_partition_mode=contiguous", "model.attention_cp_layout=zigzag"]
    )
    assert model.attention_cp_layout == model.cp_partition_mode == "contiguous"


def test_overrides_reach_native_owners_and_serialization(recipe):
    apply_overrides(
        recipe,
        [
            "dataset.dataloader_type=cyclic",
            "dataset.seq_length=1048576",
            "dataset.mock_document_lengths=[524288,524288]",
            "model.context_parallel_size=64",
            "model.seq_length=1048576",
            "model.moe_megakernel_backend_config.macrobatch_size=8192",
            "+model.moe_megakernel_backend_config.reference_pre_fc2_gate=true",
            "++model.moe_megakernel_backend_config.max_local_tokens=16384",
            "model.pipeline_dtype=float32",
            "optimizer.lr=1e-5",
        ],
    )
    recipe.validate()
    assert recipe.data.dataloader.dataloader_type == "cyclic"
    assert recipe.model.transformer.context_parallel_size == 64
    assert recipe.model.transformer.pipeline_dtype == torch.float32
    assert recipe.optimizer.lr == pytest.approx(1e-5)
    assert recipe.model.max_seq_length_per_sample == recipe.data.ernie55.seq_length == 1048576
    settings = recipe.model.transformer.moe_megakernel_backend_config
    assert settings["reference_pre_fc2_gate"] is True
    assert settings["macrobatch_size"] == 8192
    assert settings["max_local_tokens"] == 16384
    data = recipe.to_dict()["data"]
    assert data["dataset"] is None
    assert data["ernie55"]["mock_document_lengths"] == [524288, 524288]


@pytest.mark.parametrize(
    "override",
    [
        "model.ernie_typo=true",
        "model.__class__=something",
        "model.post_wrap_hooks=[]",
        "train={}",
        "train.micro_batch_size",
        "+model.moe_megakernel_backend_config.macrobatch_size=100",
        "++dataset.new_field=1",
    ],
)
def test_reject_overrides_of_unknown_or_noneditable_fields(recipe, override):
    with pytest.raises(ValueError):
        apply_overrides(recipe, [override])


def test_finetune_requires_model_weights(monkeypatch):
    monkeypatch.delenv(ERNIE55_HF_PATH_ENV, raising=False)
    cfg = ernie55_sft_64gpu_gb300_bf16_config()
    with pytest.raises(ValueError, match="converted checkpoint"):
        pretrain(cfg)


@pytest.mark.parametrize("use_environment", [False, True])
def test_hf_path_selects_architecture_without_loading_raw_weights(
    tmp_path, monkeypatch, use_environment
):
    """The HF directory is distinct from the native distributed weight checkpoint."""
    hf = dict(full_size_config(), vocab_size=200032)
    (tmp_path / "config.json").write_text(json.dumps(hf))
    path = str(tmp_path)
    monkeypatch.setenv(ERNIE55_HF_PATH_ENV, path if use_environment else str(tmp_path / "other"))
    cfg = ernie55_sft_64gpu_gb300_bf16_config(hf_path=None if use_environment else path)
    assert (
        cfg.model.vocab_size
        == cfg.tokenizer.vocab_size
        == cfg.data.ernie55.vocab_size
        == hf["vocab_size"]
    )
    assert cfg.checkpoint.pretrained_checkpoint is None


@pytest.mark.parametrize(
    "factory",
    [
        ernie55_sft_64gpu_gb300_bf16_config,
        ernie55_sft_64gpu_gb200_bf16_config,
        ernie55_sft_128gpu_h100_bf16_config,
        ernie55_pretrain_256k_64gpu_gb300_bf16_config,
    ],
)
def test_model_owned_rows_survive_serialization(factory, monkeypatch):
    """Every native recipe can restore its dataset and reproduce the same token/label pairs."""
    from megatron.training.config.instantiate_utils import instantiate

    monkeypatch.delenv(ERNIE55_HF_PATH_ENV, raising=False)
    cfg = factory()
    if cfg.model.context_parallel_size > 1:
        layout = "contiguous" if cfg.checkpoint.finetune else "zigzag"
        assert cfg.model.attention_cp_layout == cfg.model.cp_partition_mode == layout
    apply_overrides(cfg, ["dataset.mock_document_lengths=[3,5]", "dataset.seed=888"])
    cfg.validate()
    restored = instantiate(cfg.to_dict()["data"])
    expected, *_ = cfg.data.build_datasets((2, 0, 0))
    actual, *_ = restored.build_datasets((2, 0, 0))
    assert actual[1] == expected[1]
    assert actual[1] != actual[0]


def test_native_sampler_to_model_step_and_loss(recipe, monkeypatch, tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"input_ids":[2,3,4],"labels":[-100,3,4]}\n' '{"input_ids":[8,9],"labels":[8,9]}\n'
    )
    apply_overrides(
        recipe,
        [
            f"dataset.path={path}",
            "dataset.pad_to_multiple_of=1",
            "dataset.seq_length=8",
            "model.context_parallel_size=1",
            "model.expert_model_parallel_size=1",
        ],
    )
    train, validation, test = recipe.data.build_datasets((1, 0, 0))
    assert validation is None and test is None
    monkeypatch.setattr(ernie55_step, "get_run_config", lambda: recipe)
    # The native variable-length sampler returns an unstacked list of rows.
    batch = ernie55_step.get_batch(
        iter([[train[0]]]), recipe.model.transformer, cp_group=None, device="cpu"
    )
    assert batch.position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert batch.labels.tolist() == [[3, 4, -100, 9, -100]]
    loss_fn = ernie55_step.ernie55_loss_function(
        batch.loss_mask,
        config=recipe.model.transformer,
        cp_group=None,
        check_for_nan_in_loss=False,
        check_for_spiky_loss=False,
    )
    output = torch.tensor([[1.0, 2.0, 9.0, 6.0, 10.0]], requires_grad=True)
    loss, count, report = loss_fn(output)
    assert count.item() == 1
    assert report["lm loss"].tolist() == [3.0, 1.0]
    loss.backward()
    torch.testing.assert_close(output.grad, torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]]) / 3)


@pytest.mark.parametrize("cp,enabled", [(1, True), (2, False), (2, True)])
def test_gradient_callback_preserves_existing_finalizer(cp, enabled):
    def finish(model, num_tokens):
        return num_tokens

    config = SimpleNamespace(
        moe_router_bias_bf16_counts=enabled,
        context_parallel_size=cp,
        finalize_model_grads_func=finish,
    )
    model = torch.nn.Linear(2, 2)
    model.config = config
    context = SimpleNamespace(model=[model])
    _Ernie55Training().on_train_start(context)
    assert (config.finalize_model_grads_func is not finish) == enabled
    assert config.finalize_model_grads_func(context.model, 17) == 17


def test_training_bindings_are_scoped_to_the_recipe(recipe, monkeypatch):
    """Apply the divisor after dense CSA accounting and restore the loop even on failure."""
    from megatron.bridge.models.ernie.modeling_ernie55 import Ernie55TECudaGraphHelper
    from megatron.training import training

    def bindings():
        return (
            training.num_floating_point_operations,
            training.DSAIndexerLossLoggingHelper,
            training.TECudaGraphHelper,
        )

    original = bindings()
    monkeypatch.setattr(training, "get_run_config", lambda: recipe)
    monkeypatch.setattr(original[1], "track_indexer_metrics", staticmethod(lambda **kw: kw))
    monkeypatch.setattr(Ernie55TECudaGraphHelper, "__init__", lambda self, *args, **kwargs: None)
    recipe.model.transformer.cuda_graph_impl = "transformer_engine"
    with pytest.raises(RuntimeError, match="already active"):
        with _training_bindings(recipe.model):
            _, logger, graph = bindings()
            assert logger.track_indexer_metrics(num_layers=88, num_indexer_layers=0) == {
                "num_layers": 88,
                "num_indexer_layers": 44,
            }
            assert (
                type(graph(model=[], config=recipe.model.transformer)) is Ernie55TECudaGraphHelper
            )
            with _training_bindings(recipe.model):
                pytest.fail("A nested run must not replace the active bindings")
    assert bindings() == original


@pytest.mark.parametrize("packed", [False, True])
def test_mixed_attention_flops_include_decoder_and_mtp_d_layers(recipe, packed):
    """Changing D's value width affects its V up-projection and output GEMMs only."""
    from megatron.training import training

    model = recipe.model
    cfg = model.transformer
    stats = (
        dict(total_real_tokens_in_batch=512, seqlen_squared_sum_in_batch=128**2 + 384**2)
        if packed
        else {}
    )
    count = model.hybrid_layer_pattern.count("D")
    assert "H" in model.hybrid_layer_pattern and model.hybrid_layer_pattern.endswith("/DE")
    h_width = cfg.v_head_dim
    original = training.num_floating_point_operations
    pattern = model.hybrid_layer_pattern
    with _training_bindings(model):
        before = training.num_floating_point_operations(model, 2, sequence_length=256, **stats)
        cfg.ernie_d_v_head_dim += 32
        after = training.num_floating_point_operations(model, 2, sequence_length=256, **stats)
    assert training.num_floating_point_operations is original
    assert model.hybrid_layer_pattern == pattern
    # One forward and two backward GEMMs, two FLOPs per multiply-add, 512 real tokens.
    assert after - before == 6 * 512 * count * cfg.ernie_d_num_attention_heads * 32 * (
        cfg.ernie_d_kv_lora_rank + cfg.hidden_size
    )
    assert cfg.v_head_dim == h_width


@pytest.fixture()
def cpu_recipe(monkeypatch, tmp_path):
    """Use the native configuration lifecycle with a CPU backend and local tokenized data."""
    from megatron.core._rank_utils import safe_get_world_size

    monkeypatch.delenv(ERNIE55_HF_PATH_ENV, raising=False)
    cfg = ernie55_sft_64gpu_gb300_bf16_config()
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"input_ids":[3,4,5,6],"labels":[-100,4,5,6]}\n')
    apply_overrides(
        cfg,
        [
            f"dataset.path={rows}",
            "dataset.seq_length=256",
            "dataset.pad_to_multiple_of=1",
            "model.context_parallel_size=1",
            "model.expert_model_parallel_size=1",
            "model.dsa_kernel_backend=none",
            "model.moe_grouped_gemm=false",
            "model.use_cpu_initialization=true",
            f"train.global_batch_size={2 * safe_get_world_size()}",
            f"checkpoint.pretrained_checkpoint={tmp_path / 'weights'}",
        ],
    )
    return cfg


def test_pretrain_registers_native_config_and_supplies_distributed_batches(cpu_recipe, monkeypatch):
    """Stop at the GPU loop boundary, binding the arguments to its actual signature."""
    import inspect
    import sys

    from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
    from megatron.core.enums import ModelType
    from megatron.training import global_vars, training
    from megatron.training.callbacks import Callback

    native_pretrain = inspect.signature(training.pretrain)
    received = {}

    def bind_loop(*args, **kwargs):
        received.update(native_pretrain.bind(*args, **kwargs).arguments)

    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    monkeypatch.setattr(training, "pretrain", bind_loop)
    # Runtime args must come from the finalized recipe, independent of the launcher.
    monkeypatch.setattr(
        sys, "argv", ["run_recipe.py", "--recipe", "custom", "dataset.seq_length=7"]
    )
    observer = Callback()
    pretrain(cpu_recipe, callbacks=[observer])
    assert global_vars.get_run_config() is received["cfg_container"] is cpu_recipe
    args = global_vars.get_args()
    assert (args.rank, args.world_size) == (safe_get_rank(), safe_get_world_size())
    assert args.data_parallel_size == args.world_size
    assert args.seq_length == 256
    assert args.max_position_embeddings == cpu_recipe.model.seq_length
    assert args.num_experts == cpu_recipe.model.num_moe_experts
    assert args.dsa_indexer_loss_coeff == cpu_recipe.model.dsa_indexer_loss_coeff
    assert args.pretrained_checkpoint == cpu_recipe.checkpoint.pretrained_checkpoint
    assert args.use_dist_ckpt and args.no_save_optim and args.no_save_rng
    assert args.use_distributed_optimizer == cpu_recipe.optimizer.use_distributed_optimizer
    assert received["forward_step_func"] is ernie55_step.forward_step
    assert received["model_type"] == ModelType.encoder_or_decoder
    assert isinstance(received["callbacks"][0], _Ernie55Training)
    assert received["callbacks"][-1] is observer
    # Native finalization derives the optimizer scale, precision and DDP routing.
    assert cpu_recipe.scheduler.lr_warmup_steps == (
        cpu_recipe.train.global_batch_size * cpu_recipe.scheduler.lr_warmup_iters
    )
    assert cpu_recipe.optimizer.bf16 and cpu_recipe.optimizer.use_layer_wise_distributed_optimizer
    assert cpu_recipe.ddp.use_distributed_optimizer
    provider = received["train_valid_test_dataset_provider"]
    assert provider.is_distributed
    train, valid, test = provider((4, 0, 0))
    assert len(train) == 4 and valid is test is None
    batch = ernie55_step.get_batch(
        iter([[train[0]]]), cpu_recipe.model.transformer, cp_group=None, device="cpu"
    )
    assert batch.labels.tolist() == [[4, 5, 6, -100]]
    assert batch.loss_mask.tolist() == [[1.0, 1.0, 1.0, 0.0]]
