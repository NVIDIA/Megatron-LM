# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise both modes of the DeepSeek factories selected by the Slurm launcher."""

import pytest
import torch

from examples.bridge.recipes import recipe_selector, run_recipe, run_script
from megatron.core.datasets.gpt_dataset import GPTDataset, MockGPTDataset
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets.base import DatasetBuildContext, get_dataset_provider
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

RECIPES = {
    ref.split(":")[1]: ref
    for ref in recipe_selector.recipe_catalog()
    if ref.startswith("megatron.bridge.models.deepseek.")
}


@pytest.fixture(autouse=True)
def target_system(monkeypatch, launch_size):
    """Validate a 256-GPU launch offline without instantiating DSA kernels."""
    launch_size(256)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )


@pytest.mark.parametrize(
    "model, variant, seq, batch, pp, vp, cp, ep, recompute",
    [
        ("deepseek_v3", "gb200_bf16", 4096, 4096, 4, 4, 1, 64, ["mla_up_proj"]),
        ("deepseek_v3", "gb200_fp8mx", 4096, 4096, 4, 4, 1, 64, ["mla_up_proj"]),
        ("deepseek_v3", "gb200_nvfp4", 4096, 4096, 4, 4, 1, 64, ["mla_up_proj", "mlp"]),
        ("deepseek_v3", "gb200_fp8mx_large_scale", 4096, 256, 4, 4, 1, 64, ["mla_up_proj"]),
        ("deepseek_v3", "gb300_bf16", 4096, 4096, 4, 4, 1, 64, ["moe_act"]),
        ("deepseek_v3", "gb300_fp8mx", 4096, 4096, 2, 8, 1, 32, []),
        ("deepseek_v3", "gb300_nvfp4", 4096, 4096, 2, 8, 1, 32, []),
        ("deepseek_v3", "gb300_fp8mx_large_scale", 4096, 256, 4, 4, 1, 64, []),
        ("deepseek_v3", "vrnvl72_bf16", 4096, 4096, 4, 4, 1, 64, ["moe_act"]),
        ("deepseek_v3", "vrnvl72_fp8mx", 4096, 4096, 2, 8, 1, 32, []),
        ("deepseek_v3", "vrnvl72_nvfp4", 4096, 4096, 2, 8, 1, 32, []),
        ("deepseek_v4_pro", "gb300_fp8mx", 65536, 256, 4, 4, 16, 64, ["mla_up_proj", "mhc"]),
        ("deepseek_v4_pro", "vrnvl72_fp8mx", 65536, 256, 4, 4, 16, 64, ["mla_up_proj", "mhc"]),
    ],
)
def test_benchmark_is_opt_in_and_preserves_the_workload(
    model, variant, seq, batch, pp, vp, cp, ep, recompute
):
    reference = RECIPES[f"{model}_pretrain_256gpu_{variant}_config"]
    factory = run_recipe._load_callable(reference)
    benchmark = factory(benchmark_mode=True)
    training = factory()
    training.data.dataset.blend = (["/dataset/prefix"], None)
    for cfg in (training, benchmark):
        cfg.validate()

    training = PretrainConfigContainer.from_dict(training.to_dict())
    benchmark = PretrainConfigContainer.from_dict(benchmark.to_dict())
    training.finalize()
    benchmark.finalize()
    assert training.data.dataset_type is GPTDataset
    assert not training.model.transformer.moe_router_force_load_balancing
    assert training.ddp.check_for_nan_in_grad and training.rerun_state_machine.check_for_nan_in_loss
    assert training.checkpoint.save and training.checkpoint.load
    assert training.validation.eval_iters > 0
    assert training.train.train_iters > benchmark.train.train_iters
    assert benchmark.model.transformer.moe_router_force_load_balancing
    assert benchmark.tokenizer.tokenizer_type == "NullTokenizer"
    assert benchmark.train.train_iters == benchmark.scheduler.lr_decay_iters == 50
    assert benchmark.checkpoint.save is benchmark.checkpoint.load is None
    assert benchmark.validation.eval_iters == 0
    assert not benchmark.ddp.check_for_nan_in_grad
    assert not benchmark.rerun_state_machine.check_for_nan_in_loss
    assert training.mixed_precision == benchmark.mixed_precision
    for cfg in (training, benchmark):
        assert cfg.train.global_batch_size == batch
        assert cfg.train.micro_batch_size == 1
        assert cfg.data.dataset.sequence_length == cfg.model.seq_length == seq
        tr = cfg.model.transformer
        assert tr.tensor_model_parallel_size == tr.expert_tensor_parallel_size == 1
        assert tr.pipeline_model_parallel_size == pp
        assert tr.virtual_pipeline_model_parallel_size == vp
        assert tr.context_parallel_size == cp
        assert tr.expert_model_parallel_size == ep
        assert tr.recompute_modules == recompute
        assert tr.moe_flex_dispatcher_backend == (
            "hybridep" if model == "deepseek_v4_pro" else "ncclep"
        )

    if model == "deepseek_v4_pro":
        assert benchmark.data.yields_unpacked_samples()
        assert training.data.has_cu_seqlens()
        assert training.model.transformer.sequence_packing_scheduler
        assert benchmark.model.transformer.cuda_graph_thd_max_packed_sequences
    else:
        assert benchmark.data.dataset_type is MockGPTDataset
        assert training.model.vocab_size is None
        assert benchmark.model.vocab_size > benchmark.tokenizer.vocab_size


def test_pro_mock_documents_are_repeatable_and_end_before_padding():
    reference = RECIPES["deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config"]
    cfg = run_recipe._load_callable(reference)(benchmark_mode=True)
    cfg.finalize()
    data = cfg.data.dataset
    tokenizer = build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by
    )
    context = DatasetBuildContext(
        train_samples=2, valid_samples=0, test_samples=0, tokenizer=tokenizer
    )
    train, valid, test = get_dataset_provider(data)(
        context.sample_counts, data, native_context=context
    )
    assert valid is test is None
    first = train[0]
    assert torch.equal(first["tokens"], train[0]["tokens"])
    assert not torch.equal(first["tokens"], train[1]["tokens"])
    assert torch.equal(first["labels"][:-2], first["tokens"][1:-1])
    assert first["labels"][-2] == tokenizer.eod
    assert first["loss_mask"][-1] == 0
    assert first["original_seq_len"].item() == first["loss_mask"].sum() == cfg.model.seq_length - 1
    assert first["padded_seq_len"].item() == first["tokens"].numel() == cfg.model.seq_length


def test_worker_applies_overrides_after_benchmark_defaults(monkeypatch):
    from megatron.training import api

    reference = RECIPES["deepseek_v3_pretrain_256gpu_gb300_bf16_config"]
    configs = []
    monkeypatch.setattr("megatron.core.config.ENABLE_EXPERIMENTAL", False)
    monkeypatch.setattr(api, "pretrain", lambda cfg, step: configs.append(cfg))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(run_script, "_prepare_environment", lambda *args: False)
    run_script.main(
        [
            "--recipe",
            reference,
            "--benchmark-mode",
            "train.train_iters=80",
            "model.transformer.moe_router_force_load_balancing=false",
        ]
    )
    (cfg,) = configs
    assert cfg.train.train_iters == 80
    assert not cfg.model.transformer.moe_router_force_load_balancing
    assert cfg.checkpoint.save is None
