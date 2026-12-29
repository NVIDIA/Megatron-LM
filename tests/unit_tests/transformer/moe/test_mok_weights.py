# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import sys
import warnings
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from megatron.core.activations import situ_glu, situlu
from megatron.core.transformer import transformer_config as transformer_config_module
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.moe.megakernel import (
    megakernel_fuses_shared_expert,
    prepare_megakernel_shared_expert_config,
)
from megatron.core.transformer.moe.megakernel.mok import backend as mok_backend
from megatron.core.transformer.moe.megakernel.mok import package, weights
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version


def _mok_transformer_config(**overrides):
    values = {
        "num_layers": 2,
        "bf16": True,
        "moe_grouped_gemm": True,
        "hidden_size": 128,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "num_attention_heads": 4,
        "num_moe_experts": 8,
        "moe_ffn_hidden_size": 256,
        "moe_shared_expert_intermediate_size": 256,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "gated_linear_unit": True,
        "activation_func": F.silu,
        "add_bias_linear": False,
        "gradient_accumulation_fusion": True,
        "moe_megakernel_backend": "mok",
    }
    values.update(overrides)
    return TransformerConfig(**values)


def test_mxfp8_shared_expert_config_expresses_bf16_module(monkeypatch, recwarn):
    original_recipe = object()
    config = SimpleNamespace(
        fp8="hybrid", fp8_param=True, quant_recipe=original_recipe, sentinel=object()
    )
    monkeypatch.setattr(weights, "_SHARED_EXPERT_BF16_WARNING_EMITTED", False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    shared_config = weights.prepare_shared_expert_config(config)

    assert shared_config is not config
    assert config.fp8 == "hybrid" and config.fp8_param
    assert shared_config.fp8 is None and not shared_config.fp8_param
    assert shared_config.quant_recipe is original_recipe
    assert shared_config.sentinel is config.sentinel
    assert len(recwarn) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"moe_token_dispatcher_type": "alltoall"},
        {"moe_token_dispatcher_type": "flex", "moe_flex_dispatcher_backend": "hybridep"},
        {
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "hybridep",
            "sequence_packing_scheduler": "dp_balanced",
            "max_seqlen_per_dp_cp_rank": 1024,
            "calculate_per_token_loss": True,
            "variable_seq_lengths": True,
        },
        {"moe_shared_expert_gate": True},
        {"moe_router_dtype": None},
        {"moe_router_dtype": "fp32"},
        {"moe_shared_expert_gate": True, "activation_func": situlu},
        {"fp8": "hybrid", "fp8_recipe": "mxfp8", "fp8_param": True, "moe_shared_expert_gate": True},
        {
            "fp8": "hybrid",
            "fp8_recipe": "mxfp8",
            "fp8_param": True,
            "cuda_graph_impl": "full_iteration",
            "cuda_graph_modules": [],
            "moe_layer_recompute": True,
        },
        # MXFP8 MoK under chunk-wise block capture: the scale re-swizzle is recorded
        # into the captured block, so no host-side refresh is needed between replays.
        {
            "fp8": "e4m3",
            "fp8_recipe": "mxfp8",
            "fp8_param": True,
            "cuda_graph_impl": "chunk_wise",
            "cuda_graph_modules": [],
        },
    ],
)
@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_mok_accepts_key_supported_configurations(overrides, backend):
    config = _mok_transformer_config(**{"moe_megakernel_backend": backend, **overrides})
    assert config.moe_megakernel_backend == backend


def test_megakernel_backend_name_is_validated():
    with pytest.raises(ValueError, match="must be None, 'mok', 'cutemok' or 'te'"):
        _mok_transformer_config(moe_megakernel_backend="cute_mok")


@pytest.mark.parametrize("available", [True, False])
def test_deprecated_mok_runs_as_cutemok_when_available(monkeypatch, available):
    monkeypatch.setattr(package, "cutemok_available", lambda: available)
    with pytest.warns(FutureWarning, match='"mok" is deprecated'):
        assert package.resolve_mok_backend("mok") == ("cutemok" if available else "mok")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert package.resolve_mok_backend("cutemok") == "cutemok"


def test_cutemok_cannot_run_without_its_cute_dsl(monkeypatch):
    gate = pytest.importorskip("cudnn.moe_ep._cutemok.cutedsl._version_gate")

    def missing():
        raise gate.CuteDslRequirementError("CuTe DSL is not installed")

    monkeypatch.setattr(gate, "require_cutedsl", missing)
    assert not package.cutemok_available.__wrapped__()


@pytest.mark.parametrize("capability", [(9, 0), (10, 7)])
def test_cutemok_cannot_run_on_other_gpus(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    assert not package.cutemok_available.__wrapped__()


@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_mok_rejects_megatron_fsdp_in_cli_arguments(monkeypatch, backend):
    from megatron.training.arguments import parse_args, validate_args

    argv = ["test_mok_weights.py", "--num-layers", "2", "--hidden-size", "128"]
    argv += ["--num-attention-heads", "4", "--seq-length", "128", "--max-position-embeddings"]
    argv += ["128", "--micro-batch-size", "1", "--num-experts", "8", "--moe-grouped-gemm"]
    argv += ["--moe-megakernel-backend", backend, "--use-megatron-fsdp"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 10)
    monkeypatch.setattr("megatron.training.arguments._print_args", lambda *_args: None)
    with pytest.raises(ValueError, match="MOK has not been validated with Megatron-FSDP"):
        validate_args(parse_args())


@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_mok_rejects_megatron_fsdp_in_typed_config(monkeypatch, backend):
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.training.config import PretrainConfigContainer
    from megatron.training.config.training_config import (
        CheckpointConfig,
        LoggerConfig,
        SchedulerConfig,
        TrainingConfig,
    )
    from megatron.training.models.gpt import GPTModelConfig

    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    container = PretrainConfigContainer(
        train=TrainingConfig(micro_batch_size=1, global_batch_size=4, train_iters=2),
        model=GPTModelConfig(
            transformer=_mok_transformer_config(moe_megakernel_backend=backend),
            vocab_size=1024,
            seq_length=512,
        ),
        optimizer=OptimizerConfig(optimizer="adam", lr=1e-4, min_lr=0.0),
        scheduler=SchedulerConfig(lr_decay_iters=2),
        logger=LoggerConfig(),
        checkpoint=CheckpointConfig(ckpt_format="fsdp_dtensor"),
        ddp=DistributedDataParallelConfig(
            use_megatron_fsdp=True, data_parallel_sharding_strategy="optim_grads_params"
        ),
    )
    with pytest.raises(ValueError, match="MOK has not been validated with FSDP"):
        container.validate()


def test_native_moe_still_accepts_fp64_router():
    config = _mok_transformer_config(moe_megakernel_backend=None, moe_router_dtype="fp64")
    assert config.moe_router_dtype == "fp64"


@pytest.mark.skipif(not is_te_min_version("2.14.0"), reason="single grouped weights need TE>=2.14")
def test_native_single_grouped_weights_do_not_require_op_fuser():
    config = _mok_transformer_config(
        moe_megakernel_backend=None,
        moe_single_grouped_weight=True,
        moe_use_grouped_tensor=True,
        use_transformer_engine_op_fuser=False,
    )
    assert config.moe_single_grouped_weight
    assert not config.use_transformer_engine_op_fuser


def test_shared_execution_is_independent_of_activation_and_preserves_native_precision():
    for activation in (F.silu, situlu):
        for options in (
            None,
            {},
            {"fwd_num_comm_sms": 32},
            {"shared_expert_mode": "auto"},
            {"shared_expert_mode": "fused"},
        ):
            config = _mok_transformer_config(
                activation_func=activation, moe_megakernel_backend_config=options
            )
            assert megakernel_fuses_shared_expert(config)
        for overrides in (
            {"moe_megakernel_backend_config": {"shared_expert_mode": "native"}},
            {"moe_latent_size": 64},
            {"moe_shared_expert_intermediate_size": 512},
            {"moe_shared_expert_intermediate_size": None},
            {"tensor_model_parallel_size": 4, "sequence_parallel": True},
        ):
            config = _mok_transformer_config(
                activation_func=activation,
                fp8="hybrid",
                fp8_recipe="mxfp8",
                fp8_param=True,
                **overrides,
            )
            assert not megakernel_fuses_shared_expert(config)
            assert prepare_megakernel_shared_expert_config(config) is config
            assert config.fp8_param and config.fp8 == "hybrid"
    for overrides in (
        {"moe_latent_size": 64},
        {"moe_shared_expert_intermediate_size": 512},
        {"moe_shared_expert_intermediate_size": None},
        {"tensor_model_parallel_size": 4, "sequence_parallel": True},
    ):
        with pytest.raises(ValueError, match="Fused MOK shared execution requires"):
            _mok_transformer_config(
                moe_megakernel_backend_config={"shared_expert_mode": "fused"}, **overrides
            )
    for mode in ("invalid", None):
        with pytest.raises(ValueError, match="must be auto, fused, or native"):
            _mok_transformer_config(moe_megakernel_backend_config={"shared_expert_mode": mode})
    assert not megakernel_fuses_shared_expert(_mok_transformer_config(moe_megakernel_backend=None))
    for options in ({"shared_expert_mode": "auto"}, {"fwd_num_comm_sms": 32}):
        with pytest.raises(ValueError, match="requires moe_megakernel_backend to be set"):
            _mok_transformer_config(
                moe_megakernel_backend=None, moe_megakernel_backend_config=options
            )
    with pytest.raises(ValueError, match="requires sequence_parallel=True"):
        _mok_transformer_config(tensor_model_parallel_size=4)
    with pytest.raises(ValueError, match="requires expert TP=1"):
        _mok_transformer_config(expert_tensor_parallel_size=2)


@pytest.mark.parametrize("betas", [(4.0, 25.0), (2.0, 8.0)])
def test_tanh_clamped_silu_glu_is_situlu(betas):
    """Compare both FP32 spellings and input gradients from small to saturated inputs."""
    generator = torch.Generator().manual_seed(1234)
    sample = torch.randn(257, 2 * 96, generator=generator)
    x = torch.cat([sample, sample * 8, sample * 64]).requires_grad_()
    y = x.detach().clone().requires_grad_()
    upstream = torch.randn(257, 96, generator=generator).repeat(3, 1)
    tanh_spelling = situ_glu(x, *betas, 0.0)
    situ_spelling = situlu(y, *betas)
    torch.testing.assert_close(tanh_spelling, situ_spelling, rtol=0, atol=0)
    tanh_spelling.backward(upstream)
    situ_spelling.backward(upstream)
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)


def _cpu_mok_backend(
    monkeypatch, backend, replicas, options, activation=F.silu, *, descriptors=True, available=True
):
    """Validate a real config and construct the adapter with only the optional libraries stubbed."""
    functional = ModuleType("mok.functional")
    functional.MoKConfig = SimpleNamespace
    if descriptors:
        functional.make_split_routed_weight = Mock()
        functional.split_grouped_routed_weight = Mock()
    mok = ModuleType("mok")
    mok.functional = functional
    mok.ops = SimpleNamespace(make_routed_d_weight_storage_table=Mock())
    monkeypatch.setitem(sys.modules, "mok", mok)
    monkeypatch.setitem(sys.modules, "mok.functional", functional)
    monkeypatch.setattr(package, "cutemok_available", lambda: available)
    api = SimpleNamespace(
        CuteMoKConfig=lambda: SimpleNamespace(),
        CuteMoKSplitWeight=SimpleNamespace(from_experts=Mock()),
    )
    monkeypatch.setattr(mok_backend, "cutemok_api", lambda: api)

    config = _mok_transformer_config(
        hidden_size=256,
        params_dtype=torch.bfloat16,
        moe_shared_expert_intermediate_size=None,
        moe_router_dtype="fp32",
        moe_latent_size=128,
        activation_func=activation,
        activation_func_tanh_clamp_scale=4.0 if activation is F.silu else None,
        activation_func_tanh_clamp_scale_linear=25.0 if activation is F.silu else None,
        situ_glu_beta1=2.0,
        situ_glu_beta2=8.0,
        moe_megakernel_backend=backend,
        moe_megakernel_backend_config={"shared_expert_mode": "native", **options},
        moe_virtual_expert_load_balance=replicas,
    )

    def linear(rows, cols):
        return torch.nn.ParameterDict(
            {f"weight{i}": torch.empty(rows, cols, dtype=torch.bfloat16) for i in range(2)}
        )

    experts = SimpleNamespace(linear_fc1=linear(512, 128), linear_fc2=linear(128, 256))
    return mok_backend.MoKMegakernel(config, object(), experts, None, 2)


@pytest.mark.parametrize(
    "backend, replicas, options, activation, expect_cutemok",
    [
        ("mok", False, {}, F.silu, True),
        ("mok", True, {}, situlu, False),
        ("mok", True, {"max_local_tokens": 1024}, F.silu, False),
        ("cutemok", True, {}, F.silu, True),
    ],
)
def test_mok_selects_backend_for_requested_options(
    monkeypatch, backend, replicas, options, activation, expect_cutemok
):
    module = _cpu_mok_backend(monkeypatch, backend, replicas, options, activation)
    assert module.cutemok is (mok_backend.cutemok_api() if expect_cutemok else None)
    assert (module.virtual_layout is not None) == replicas
    assert module.situ_beta == ((4.0, 25.0) if activation is F.silu else (2.0, 8.0))
    if options.get("max_local_tokens") is not None:
        assert module.mok_config.max_local_tokens == options["max_local_tokens"]


@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_replica_gradient_dtype_checked_before_planning_and_table_creation(monkeypatch, backend):
    """An FP32 FC1 does not guarantee matching FC2 storage, even after a valid forward."""
    from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKAutograd

    module = _cpu_mok_backend(monkeypatch, backend, True, {})
    layout = module.virtual_layout
    for param in module.autograd_routed_parameters:
        param.main_grad = torch.zeros_like(param, dtype=torch.float32)
    last = module.routed_fc2_parameters[-1]
    last.main_grad = torch.zeros_like(last, dtype=torch.bfloat16)
    layout.transport.plan = Mock()
    layout._make_grad_table = Mock()
    with pytest.raises(ValueError, match="FP32 main gradients"):
        _MoKAutograd.forward(
            SimpleNamespace(),
            module,
            None,
            None,
            None,
            None,
            *module.autograd_routed_parameters,
            None,
            None,
        )
    layout.transport.plan.assert_not_called()
    with pytest.raises(ValueError, match="FP32 main gradients"):
        layout.main_grad_arguments(module)
    layout._make_grad_table.assert_not_called()


@pytest.mark.parametrize("capacity", [None, 1024])
def test_owner_only_capacity_does_not_override_backend_resolution(monkeypatch, capacity):
    """Forward options unchanged to the resolved backend, including unsupported options."""
    options = {"max_local_tokens": capacity}
    # The CuTe config stub only accepts its defaults. A stripped option would pass here.
    with pytest.raises(ValueError, match="Invalid MOK option.*max_local_tokens"):
        _cpu_mok_backend(monkeypatch, "mok", False, options, situlu)
    fallback = _cpu_mok_backend(monkeypatch, "mok", False, options, situlu, available=False)
    assert fallback.cutemok is None and vars(fallback.mok_config) == options


def test_mok_virtual_experts_require_package_descriptors(monkeypatch):
    with pytest.raises(
        ImportError, match="MoK virtual experts require mok.functional.make_split_routed_weight"
    ):
        _cpu_mok_backend(monkeypatch, "mok", True, {}, descriptors=False)


def test_explicit_cutemok_rejects_standalone_capacity(monkeypatch):
    with pytest.raises(ValueError, match="max_local_tokens requires the standalone 'mok' backend"):
        _cpu_mok_backend(monkeypatch, "cutemok", True, {"max_local_tokens": 1024})


def test_mok_virtual_expert_config_supports_eager_native_routing():
    """MoK owns its replicas without requiring a HybridEP dispatcher."""
    kwargs = dict(
        moe_virtual_expert_load_balance=True, moe_router_dtype="fp32", params_dtype=torch.bfloat16
    )
    _mok_transformer_config(
        **kwargs, moe_token_dispatcher_type="alltoall", moe_use_grouped_tensor=False
    )
    with pytest.raises(ValueError, match="2<=expert_model_parallel_size<=64"):
        _mok_transformer_config(**kwargs, expert_model_parallel_size=1)
    for graph in (
        {"cuda_graph_impl": "local"},
        {"enable_cuda_graph": True},
        {"external_cuda_graph": True},
        {"cuda_graph_modules": "full_iteration"},
        {"cuda_graph_scope": "full_iteration"},
    ):
        with pytest.raises(ValueError, match="cuda_graph_impl='none'"):
            _mok_transformer_config(**kwargs, **graph)


def test_mok_rejects_incompatible_situ_clamps():
    clamps = dict(
        activation_func_tanh_clamp_scale=4.0, activation_func_tanh_clamp_scale_linear=25.0
    )
    for overrides in (
        {"gated_linear_unit": False, "activation_func_tanh_clamp_scale_linear": None},
        {"activation_func_clamp_value": 7.0},
        {"activation_func": situlu},
    ):
        with pytest.raises(ValueError, match="MOK supports activation_func_tanh_clamp_scale"):
            _mok_transformer_config(**(clamps | overrides))


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            {"moe_shared_expert_intermediate_size": None, "add_bias_linear": True},
            "MOK requires add_bias_linear=False",
        ),
        ({"bf16": False, "fp16": True}, "FP32, FP16, and FP4 are not supported"),
        ({"fp4": "e2m1"}, "FP32, FP16, and FP4 are not supported"),
        ({"moe_grouped_gemm": False}, "moe_grouped_gemm=True"),
        ({"moe_router_dtype": "fp64"}, "MOK does not support moe_router_dtype='fp64'"),
        ({"use_transformer_engine_op_fuser": True}, "use_transformer_engine_op_fuser=False"),
        (
            {"overlap_moe_expert_parallel_comm": True},
            "does not support overlap_moe_expert_parallel_comm",
        ),
        ({"gradient_accumulation_fusion": False}, "gradient_accumulation_fusion=True"),
        ({"fp8": "hybrid", "fp8_recipe": "mxfp8", "fp8_param": False}, "fp8_param=True"),
        ({"moe_shortcut_connection": True}, "does not support moe_shortcut_connection"),
        ({"add_bias_linear": True}, "add_bias_linear"),
        ({"moe_apply_probs_on_input": True}, "moe_apply_probs_on_input"),
        ({"glu_linear_offset": 1.0}, "glu_linear_offset"),
        ({"activation_func_tanh_clamp_scale": 1.0}, "activation_func_tanh_clamp_scale"),
        ({"gtp_weight_remat_size": 2}, "GTP"),
        ({"expert_gtp_weight_remat_size": 2}, "GTP"),
        (
            {
                "transformer_impl": "inference_optimized",
                "moe_router_dtype": "fp32",
                "inference_grouped_gemm_backend": "torch",
            },
            "does not support inference_optimized",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["mok", "cutemok"])
def test_mok_rejects_key_incompatible_configurations(overrides, error, backend):
    with pytest.raises(ValueError, match=error):
        _mok_transformer_config(**{"moe_megakernel_backend": backend, **overrides})


@pytest.mark.parametrize("backend", ["mok", "cutemok"])
@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
@pytest.mark.parametrize(
    "cuda_graph_modules, error",
    [
        ([CudaGraphModule.moe_preprocess], "moe_preprocess"),
        ([CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess], "moe_preprocess"),
        # The graph would end between the router and the megakernel.
        (
            [CudaGraphModule.attn, CudaGraphModule.moe_router],
            "does not support the moe_router CUDA Graph scope",
        ),
    ],
    ids=["moe_preprocess", "moe_router_moe_preprocess", "attn_moe_router"],
)
def test_mok_rejects_per_layer_cuda_graph_ending_inside_moe(
    cuda_graph_impl, cuda_graph_modules, error, backend
):
    with pytest.raises(ValueError, match=error):
        _mok_transformer_config(
            moe_megakernel_backend=backend,
            cuda_graph_impl=cuda_graph_impl,
            cuda_graph_modules=cuda_graph_modules,
        )


# Per-layer graphs that contain the megakernel: the moe scope, and whole-layer capture.
_MEGAKERNEL_GRAPH_MODULES = pytest.mark.parametrize(
    "cuda_graph_modules",
    [[CudaGraphModule.attn, CudaGraphModule.moe], []],
    ids=["moe_scope", "whole_layer"],
)


@pytest.mark.skipif(
    not is_te_min_version("2.19.0"),
    reason="The megakernel moe CUDA graph scope requires TE 2.19 and later.",
)
@pytest.mark.parametrize(
    "cuda_graph_modules",
    [[CudaGraphModule.moe], [CudaGraphModule.attn, CudaGraphModule.moe], []],
    ids=["moe", "attn_moe", "whole_layer"],
)
def test_mok_accepts_transformer_engine_moe_cuda_graph(cuda_graph_modules):
    config = _mok_transformer_config(
        cuda_graph_impl="transformer_engine", cuda_graph_modules=cuda_graph_modules
    )

    assert config.cuda_graph_modules == cuda_graph_modules


@pytest.mark.parametrize(
    "cuda_graph_modules", [[CudaGraphModule.moe], []], ids=["moe_scope", "whole_layer"]
)
def test_mok_rejects_local_moe_cuda_graph(cuda_graph_modules):
    # The local implementation has no eager refresh of MOK's weight views before a replay.
    with pytest.raises(ValueError, match="only with cuda_graph_impl='transformer_engine'"):
        _mok_transformer_config(cuda_graph_impl="local", cuda_graph_modules=cuda_graph_modules)


@_MEGAKERNEL_GRAPH_MODULES
def test_mok_rejects_moe_cuda_graph_with_moe_recompute(cuda_graph_modules):
    with pytest.raises(ValueError, match="'moe' in recompute_modules"):
        _mok_transformer_config(
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=cuda_graph_modules,
            recompute_granularity="selective",
            recompute_modules=["moe"],
        )


@_MEGAKERNEL_GRAPH_MODULES
def test_mok_rejects_moe_cuda_graph_with_pipeline_parallelism(cuda_graph_modules):
    with pytest.raises(ValueError, match="pipeline_model_parallel_size=1"):
        _mok_transformer_config(
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=cuda_graph_modules,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.bfloat16,
        )


@_MEGAKERNEL_GRAPH_MODULES
def test_mok_moe_cuda_graph_requires_te_that_does_not_clone_param_grads(
    monkeypatch, cuda_graph_modules
):
    original = transformer_config_module.is_te_min_version

    def is_te_min_version(version, *args, **kwargs):
        return version != "2.19.0" and original(version, *args, **kwargs)

    monkeypatch.setattr(transformer_config_module, "is_te_min_version", is_te_min_version)
    with pytest.raises(ValueError, match="requires Transformer Engine >= 2.19"):
        _mok_transformer_config(
            cuda_graph_impl="transformer_engine", cuda_graph_modules=cuda_graph_modules
        )


def test_native_moe_cuda_graph_still_requires_drop_padding():
    with pytest.raises(AssertionError, match="drop-padding MoE"):
        _mok_transformer_config(
            moe_megakernel_backend=None,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.moe],
        )


@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
def test_mok_accepts_per_layer_cuda_graph_outside_moe(cuda_graph_impl):
    cuda_graph_modules = [CudaGraphModule.attn]
    config = _mok_transformer_config(
        cuda_graph_impl=cuda_graph_impl, cuda_graph_modules=cuda_graph_modules
    )

    assert config.cuda_graph_modules == cuda_graph_modules
