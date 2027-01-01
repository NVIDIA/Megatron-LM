# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
from contextlib import nullcontext
from dataclasses import dataclass, field

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version

pytestmark = pytest.mark.single_rank


def _make_glu_interleave_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="alltoall",
        gated_linear_unit=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


@pytest.mark.parametrize("kind", ["routed", "shared", "dense"])
def test_glu_interleave_rejects_fp32_model_parameters(kind):
    interleave_kwargs = {
        "routed": {"moe_mlp_glu_interleave_size": 32},
        "shared": {
            "use_grouped_gemm_for_shared_expert": True,
            "moe_shared_expert_intermediate_size": 256,
            "moe_shared_expert_glu_interleave_size": 32,
        },
        "dense": {
            "use_grouped_gemm_for_dense_mlp": True,
            "use_transformer_engine_op_fuser": True,
            "mlp_glu_interleave_size": 32,
        },
    }[kind]
    with pytest.raises(
        ValueError, match="GLU interleave is not supported with FP32 model parameters"
    ):
        _make_glu_interleave_config(params_dtype=torch.float32, **interleave_kwargs)


@pytest.mark.parametrize("params_dtype", [torch.bfloat16, torch.float16])
def test_glu_interleave_accepts_low_precision_model_parameters(params_dtype):
    config = _make_glu_interleave_config(
        params_dtype=params_dtype,
        moe_mlp_glu_interleave_size=32,
        use_grouped_gemm_for_shared_expert=True,
        moe_shared_expert_intermediate_size=256,
        moe_shared_expert_glu_interleave_size=32,
        use_grouped_gemm_for_dense_mlp=True,
        use_transformer_engine_op_fuser=True,
        mlp_glu_interleave_size=32,
    )

    assert config.params_dtype == params_dtype


def test_gtp_canonical_grouped_gemm_requires_discrete_weights():
    kwargs = dict(
        moe_grouped_gemm=True,
        use_transformer_engine_op_fuser=True,
        expert_gtp_weight_remat_size=2,
        params_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="GTP weight sharding requires"):
        _make_glu_interleave_config(moe_single_grouped_weight=True, **kwargs)
    config = _make_glu_interleave_config(moe_single_grouped_weight=False, **kwargs)
    assert config.moe_mlp_glu_interleave_size is None


def test_dense_grouped_interleave_rejects_gtp_weight_sharding():
    with pytest.raises(AssertionError, match="Dense MLP GLU interleave.*GTP"):
        _make_glu_interleave_config(
            use_grouped_gemm_for_dense_mlp=True,
            use_transformer_engine_op_fuser=True,
            mlp_glu_interleave_size=32,
            gtp_weight_remat_size=2,
            params_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="interleave-disabled"),
        pytest.param({"mlp_glu_interleave_size": 32}, id="dense-without-grouped-gemm"),
        pytest.param(
            {"use_grouped_gemm_for_dense_mlp": True, "mlp_glu_interleave_size": 32},
            id="dense-without-op-fuser",
        ),
        pytest.param(
            {
                "use_grouped_gemm_for_dense_mlp": True,
                "use_transformer_engine_op_fuser": True,
                "transformer_impl": "local",
                "mlp_glu_interleave_size": 32,
            },
            id="dense-local-backend",
        ),
        pytest.param(
            {
                "use_grouped_gemm_for_dense_mlp": True,
                "use_transformer_engine_op_fuser": True,
                "mlp_glu_interleave_size": 32,
                "tensor_model_parallel_size": 2,
                "expert_tensor_parallel_size": 1,
            },
            id="dense-tp-fallback",
        ),
        pytest.param(
            {"gated_linear_unit": False, "moe_mlp_glu_interleave_size": 32}, id="non-glu-routed"
        ),
        pytest.param(
            {
                "gated_linear_unit": False,
                "use_grouped_gemm_for_shared_expert": True,
                "moe_shared_expert_intermediate_size": 256,
                "moe_shared_expert_glu_interleave_size": 32,
            },
            id="non-glu-shared",
        ),
        pytest.param(
            {
                "moe_shared_expert_intermediate_size": 256,
                "moe_shared_expert_glu_interleave_size": 32,
            },
            id="shared-without-grouped-gemm",
        ),
    ],
)
def test_inactive_glu_interleave_accepts_fp32_model_parameters(overrides):
    config = _make_glu_interleave_config(params_dtype=torch.float32, **overrides)

    assert config.params_dtype == torch.float32


@pytest.mark.parametrize(
    "size_gib, offload, error",
    [(size, True, None) for size in (0, 0.5, 8, 3, 152)]
    + [
        (size, True, "Pinned offload buffer")
        for size in (-1, float("nan"), float("inf"), 0.1, 1000 / 2**30, 2**-24)
    ]
    + [(0, False, None), (1.5, False, "requires fine_grained_activation_offloading")],
)
def test_pinned_offload_buffer_config(size_gib, offload, error):
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=8,
            fine_grained_activation_offloading=offload,
            offload_modules=["moe_act"],
            fine_grained_offloading_buffer_size_gib=size_gib,
        )
        assert config.fine_grained_offloading_buffer_size_gib == size_gib


def _make_overlap_config(mtp_num_layers: int | None, **overrides) -> TransformerConfig:
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="alltoall",
        overlap_moe_expert_parallel_comm=True,
        bf16=True,
        mtp_num_layers=mtp_num_layers,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


_FULL_RECOMPUTE_OVERRIDES = dict(
    recompute_granularity="full",
    recompute_method="uniform",
    recompute_num_layers=1,
    attention_dropout=0.0,
    hidden_dropout=0.0,
)


@pytest.mark.parametrize("mtp_num_layers", [None, 0, 1, 2, 3])
def test_ep_a2a_overlap_accepts_supported_mtp_layer_counts(mtp_num_layers: int | None):
    config = _make_overlap_config(mtp_num_layers)

    assert config.mtp_num_layers == mtp_num_layers


def test_ep_a2a_overlap_rejects_negative_mtp_layer_count():
    with pytest.raises(AssertionError, match="mtp_num_layers must be non-negative"):
        _make_overlap_config(-1)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"mtp_use_repeated_layer": True}, "mtp_use_repeated_layer with mtp_num_layers > 1"),
        ({"mtp_hsm": True}, "mtp_hsm is not yet supported"),
        ({"enable_mhc_connections": True}, "enable_mhc_connections with mtp_num_layers > 1"),
        (_FULL_RECOMPUTE_OVERRIDES, "full recompute with mtp_num_layers > 1"),
    ],
)
def test_ep_a2a_overlap_rejects_unsupported_multi_mtp_features(overrides: dict, match: str):
    with pytest.raises(AssertionError, match=match):
        _make_overlap_config(2, **overrides)


@pytest.mark.parametrize("overrides", [{"mtp_use_repeated_layer": True}, _FULL_RECOMPUTE_OVERRIDES])
def test_ep_a2a_overlap_keeps_single_mtp_layer_features(overrides: dict):
    config = _make_overlap_config(1, **overrides)

    assert config.mtp_num_layers == 1


def test_ep_overlap_unpaired_layer_post_process_requires_ep_overlap():
    with pytest.raises(AssertionError, match="overlap_moe_expert_parallel_comm must be enabled"):
        _make_overlap_config(
            None,
            overlap_moe_expert_parallel_comm=False,
            ep_overlap_unpaired_layer_post_process=True,
        )


def test_ep_overlap_unpaired_layer_post_process_accepts_eager_ep_overlap():
    config = _make_overlap_config(None, ep_overlap_unpaired_layer_post_process=True)

    assert config.ep_overlap_unpaired_layer_post_process


def test_ep_overlap_unpaired_layer_post_process_rejects_te_cuda_graphs():
    # TE partial CUDA graphs capture the layers in the paired 1F1B order; the flag reorders
    # the unpaired layers, so a graph replay could reuse an input buffer still in use.
    assert _make_overlap_config(None, cuda_graph_impl="transformer_engine")
    with pytest.raises(AssertionError, match="not supported with cuda_graph_impl"):
        _make_overlap_config(
            None, cuda_graph_impl="transformer_engine", ep_overlap_unpaired_layer_post_process=True
        )


def test_batch_invariant_backend_rejects_unknown_value_at_construction():
    # Programmatic construction bypasses argparse's Literal choices, so
    # __post_init__ must catch typos before model init.
    with pytest.raises(AssertionError, match="Unknown batch_invariant_backend"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            batch_invariant_mode=True,
            batch_invariant_backend="te-native",
        )


def test_mhc_fused_backend_defaults_to_auto():
    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)

    assert config.mhc_fused_backend == "auto"


@pytest.mark.parametrize("flag", ["mhc_norm_eps_inside_sqrt", "mhc_keep_mappings_in_fp32"])
def test_mhc_fused_rejects_unsupported_precision_at_construction(flag):
    with pytest.raises(ValueError, match="use_fused_mhc does not support"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            enable_mhc_connections=True,
            use_fused_mhc=True,
            **{flag: True},
        )


def _make_dsa_kpool_config(**overrides) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        **overrides,
    )


@pytest.mark.parametrize("kpool", [0, -1])
def test_dsa_kpool_requires_positive_pool_size(kpool):
    with pytest.raises(ValueError, match="dsa_indexer_kpool must be positive"):
        _make_dsa_kpool_config(dsa_indexer_kpool=kpool)


def test_dsa_kpool_requires_divisible_topk():
    with pytest.raises(ValueError, match="dsa_indexer_topk must be divisible"):
        _make_dsa_kpool_config(dsa_indexer_kpool=4, dsa_indexer_topk=6)


def test_dsa_kpool_requires_topk():
    with pytest.raises(ValueError, match="dsa_indexer_topk must be set"):
        _make_dsa_kpool_config(dsa_indexer_kpool=4)


@pytest.mark.parametrize("backend", ["native", "triton", "cutile"])
def test_mhc_fused_backend_accepts_explicit_policy(backend: str):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        enable_mhc_connections=True,
        use_fused_mhc=True,
        mhc_fused_backend=backend,
    )

    assert config.mhc_fused_backend == backend


def test_mhc_fused_backend_rejects_unknown_value_at_construction():
    with pytest.raises(ValueError, match="Unknown mhc_fused_backend"):
        TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, mhc_fused_backend="cuda"
        )


def test_explicit_mhc_fused_backend_requires_fused_mhc():
    with pytest.raises(ValueError, match="requires use_fused_mhc"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            enable_mhc_connections=True,
            mhc_fused_backend="native",
        )


def test_mhc_full_recompute_with_distributed_activations_is_configurable():
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        enable_mhc_connections=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        distribute_saved_activations=True,
    )
    assert config.recompute_granularity == "full"
    assert config.distribute_saved_activations


def test_gdp_num_householder_defaults_to_three():
    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)

    assert config.gdp_num_householder == 3


def test_gdp_num_householder_accepts_positive_values():
    config = TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=4, gdp_num_householder=5
    )

    assert config.gdp_num_householder == 5


def test_custom_recipe_config_accepts_factory_path():
    config = TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=4, custom_recipe="package.module.factory"
    )

    assert config.custom_recipe == "package.module.factory"
    assert config.fp8 is None
    assert config.fp4 is None
    assert config.fp8_quantizer_factory is None


def test_custom_recipe_config_stays_format_neutral_when_copied():
    config = TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=4, custom_recipe="package.module.factory"
    )

    assert dataclasses.replace(config) == config


@pytest.mark.parametrize("factory_path", [True, "", "  "])
def test_custom_recipe_config_rejects_invalid_factory_path(factory_path):
    with pytest.raises(ValueError, match="must be a non-empty Python import path"):
        TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, custom_recipe=factory_path
        )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"fp8_param": True}, "do not yet support quantized parameter storage"),
        ({"fp8": "hybrid"}, "cannot be combined with FP8/FP4"),
        ({"fp4": "e2m1"}, "cannot be combined with FP8/FP4"),
        ({"tp_comm_overlap": True}, "TP communication overlap/Userbuffers"),
        (
            {"fp8_dot_product_attention": True, "context_parallel_size": 2},
            "dot-product attention does not support context parallelism",
        ),
        (
            {
                "moe_grouped_gemm": True,
                "moe_use_grouped_tensor": True,
                "moe_single_grouped_weight": True,
            },
            "do not yet support MoE single grouped parameters",
        ),
        (
            {"use_grouped_gemm_for_shared_expert": True},
            "do not yet support the fused grouped shared-expert MLP",
        ),
        (
            {"moe_expert_rank_capacity_factor": 1.0},
            "do not yet support fixed-capacity HybridEP/NCCL-EP dispatch",
        ),
        (
            {"transformer_impl": "inference_optimized"},
            "do not yet support inference-optimized transformer layers",
        ),
        ({"cuda_graph_impl": "local"}, "do not yet support CUDA graphs"),
        (
            {"fp8_recipe": "custom", "fp8_quantizer_factory": "package.module.legacy_factory"},
            "cannot be combined with FP8/FP4",
        ),
    ],
)
def test_custom_recipe_config_rejects_invalid_flag_combinations(overrides, error):
    with pytest.raises(ValueError, match=error):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            custom_recipe="package.module.factory",
            **overrides,
        )


def test_custom_recipe_allows_quantization_router_padding():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        custom_recipe="package.module.factory",
        num_moe_experts=2,
        moe_ffn_hidden_size=128,
        moe_router_padding_for_quantization=True,
        moe_token_dispatcher_type="alltoall",
    )

    assert config.moe_router_padding_for_quantization


def test_from_config_creates_independent_target_config_without_reinitializing():
    class LayerConfig(TransformerConfig):

        def __post_init__(self):
            raise AssertionError("from_config must not reinitialize the target config")

    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    config.dynamic_value = {"items": []}
    config.dynamic_alias = config.dynamic_value
    config.self_reference = config
    config.state_reference = config.__dict__

    layer_config = LayerConfig.from_config(config)

    assert type(layer_config) is LayerConfig
    assert vars(layer_config).keys() == vars(config).keys()
    assert layer_config.dynamic_value == config.dynamic_value
    assert layer_config.dynamic_value is not config.dynamic_value
    assert layer_config.dynamic_alias is layer_config.dynamic_value
    assert layer_config.self_reference is layer_config
    assert layer_config.state_reference is layer_config.__dict__

    layer_config.dynamic_value["items"].append("changed")
    assert config.dynamic_value == {"items": []}


def test_from_config_initializes_subclass_defaults_and_preserves_existing_values():
    @dataclass
    class LayerConfig(TransformerConfig):
        scale: float = 1.5
        annotations: list = field(default_factory=list)
        values: list = field(default_factory=list)

        def __post_init__(self):
            raise AssertionError("from_config must not reinitialize the target config")

    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    config.values = [3]
    config.values_alias = config.values

    first = LayerConfig.from_config(config)
    second = LayerConfig.from_config(config)

    assert first.scale == 1.5
    assert first.annotations == []
    assert first.annotations is not second.annotations
    assert first.values == [3]
    assert first.values is first.values_alias
    assert first.values is not config.values
    assert first.ffn_hidden_size == config.ffn_hidden_size

    first.values = [4]
    copied = LayerConfig.from_config(first)
    assert copied.values == [4]
    assert copied.values is not first.values
    assert copied.values_alias == [3]


def test_from_config_rejects_missing_required_subclass_fields():
    @dataclass(kw_only=True)
    class LayerConfig(TransformerConfig):
        required_value: int

    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)

    with pytest.raises(TypeError, match="requires a value for 'required_value'"):
        LayerConfig.from_config(config)


def _make_softcap_config(attn_logit_softcapping) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        attn_logit_softcapping=attn_logit_softcapping,
    )


@pytest.mark.parametrize("softcap", [None, 50.0])
def test_attn_logit_softcapping_accepts_none_and_positive_values(softcap):
    """None disables softcapping; any positive finite cap is a real cap."""
    assert _make_softcap_config(softcap).attn_logit_softcapping == softcap


@pytest.mark.parametrize("softcap", [0.0, -50.0, float("inf")])
def test_attn_logit_softcapping_rejects_invalid_values(softcap):
    """Values the attention backends disagree about must not reach a kernel.

    0.0 disables softcapping in TransformerEngine but collapses every logit to zero
    in the local path, a negative cap is applied as its absolute value locally while
    FlashAttention ignores it, and a non-finite cap yields NaN logits.
    """
    with pytest.raises(ValueError, match="attn_logit_softcapping must be"):
        _make_softcap_config(softcap)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        pytest.param(
            {"moe_shortcut_connection": True},
            AssertionError,
            "requires MoE to be enabled",
            id="requires-moe",
        ),
        pytest.param(
            {"num_moe_experts": 2, "moe_shortcut_parallel": True},
            AssertionError,
            "requires moe_shortcut_connection",
            id="parallel-requires-shortcut",
        ),
        pytest.param(
            {
                "num_moe_experts": 2,
                "moe_shortcut_connection": True,
                "recompute_granularity": "full",
            },
            ValueError,
            "not supported with full activation recomputation",
            id="full-recompute",
        ),
        pytest.param(
            {
                "num_moe_experts": 2,
                "moe_shortcut_connection": True,
                "moe_shared_expert_overlap": True,
            },
            ValueError,
            "mutually exclusive",
            id="shared-expert-overlap",
        ),
        pytest.param(
            {"num_moe_experts": 2, "moe_shortcut_connection": True, "cuda_graph_impl": "local"},
            AssertionError,
            "supports CUDA graphs only",
            id="cuda-graphs-layer-scope",
        ),
    ],
)
def test_shortcut_rejects_incompatible_configurations(overrides, error, message):
    with pytest.raises(error, match=message):
        TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="alltoall",
            **overrides,
        )


def test_shortcut_accepts_full_iteration_cuda_graphs():
    """A whole-step graph holds the overlapped dispatch and combine of every MoE layer."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_shortcut_connection=True,
        moe_expert_capacity_factor=1.0,
        moe_pad_expert_input_to_capacity=True,
        cuda_graph_impl="full_iteration",
    )
    assert config.cuda_graph_impl == "full_iteration"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"moe_token_dispatcher_type": "allgather"}, "do not support the AllGather"),
        ({"moe_token_dispatcher_type": "alltoall"}, "require expert capacity and padding"),
        (
            {"moe_token_dispatcher_type": "alltoall", "moe_expert_capacity_factor": 1.0},
            "require expert capacity and padding",
        ),
        (
            {
                "moe_token_dispatcher_type": "flex",
                "moe_flex_dispatcher_backend": "hybridep",
                "moe_hybridep_pad_uneven_dispatch_inputs": True,
            },
            "do not support moe_hybridep_pad_uneven_dispatch_inputs",
        ),
    ],
)
def test_full_iteration_cuda_graphs_reject_host_synchronizing_dispatchers(overrides, message):
    """These dispatchers read routing metadata or token counts on the CPU, which a graph cannot."""
    with pytest.raises(ValueError, match=message):
        TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            cuda_graph_impl="full_iteration",
            **overrides,
        )


def test_full_iteration_cuda_graphs_accept_padded_alltoall_dispatcher():
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="alltoall",
        moe_expert_capacity_factor=1.0,
        moe_pad_expert_input_to_capacity=True,
        cuda_graph_impl="full_iteration",
    )
    assert config.moe_pad_expert_input_to_capacity


def test_full_iteration_cuda_graphs_accept_hybridep_without_uneven_padding():
    """Only the uneven-input padding reads the token count on the CPU; MoonEP keeps it off."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        cuda_graph_impl="full_iteration",
    )
    assert config.moe_flex_dispatcher_backend == "hybridep"


def test_shortcut_accepts_local_block_cuda_graphs():
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="alltoall",
        moe_shortcut_connection=True,
        cuda_graph_impl="local",
        inference_cuda_graph_scope="block",
    )
    assert config.cuda_graph_impl == "local"
    assert config.inference_cuda_graph_scope.name == "block"


def _make_shortcut_memory_config(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="alltoall",
        moe_shortcut_connection=True,
        moe_shortcut_post_norm=True,
        recompute_modules=[],
        offload_modules=[],
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


@pytest.mark.parametrize(
    ("recompute_pre_norm", "offload_post_norm"),
    [
        pytest.param(True, False, id="pre-recompute"),
        pytest.param(False, True, id="post-offload"),
        pytest.param(True, True, id="combined"),
    ],
)
def test_shortcut_memory_controls_accept_independent_and_combined_selection(
    recompute_pre_norm, offload_post_norm
):
    config = _make_shortcut_memory_config(
        recompute_granularity="selective" if recompute_pre_norm else None,
        recompute_modules=["shortcut_pre_mlp_layernorm"] if recompute_pre_norm else [],
        fine_grained_activation_offloading=offload_post_norm,
        offload_modules=["shortcut_post_norm"] if offload_post_norm else [],
    )

    assert ("shortcut_pre_mlp_layernorm" in config.recompute_modules) is recompute_pre_norm
    assert ("shortcut_post_norm" in config.offload_modules) is offload_post_norm


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {
                "recompute_granularity": "selective",
                "recompute_modules": ["shortcut_pre_mlp_layernorm"],
            },
            id="pre-recompute",
        ),
        pytest.param(
            {"fine_grained_activation_offloading": True, "offload_modules": ["shortcut_post_norm"]},
            id="post-offload",
        ),
    ],
)
def test_shortcut_memory_controls_require_shortcut_connection(overrides):
    with pytest.raises(ValueError, match="require moe_shortcut_connection"):
        _make_shortcut_memory_config(moe_shortcut_connection=False, **overrides)


@pytest.mark.parametrize("recompute_granularity", [None, "full"])
def test_shortcut_pre_norm_recompute_requires_selective_granularity(recompute_granularity):
    with pytest.raises(ValueError, match="requires recompute_granularity='selective'"):
        _make_shortcut_memory_config(
            recompute_granularity=recompute_granularity,
            recompute_modules=["shortcut_pre_mlp_layernorm"],
        )


def test_shortcut_pre_norm_recompute_rejects_fp8_delayed_scaling():
    with pytest.raises(ValueError, match="Delayed scaling does not support"):
        _make_shortcut_memory_config(
            recompute_granularity="selective",
            recompute_modules=["shortcut_pre_mlp_layernorm"],
            fp8="e4m3",
            fp8_recipe="delayed",
        )


def test_shortcut_pre_norm_recompute_applies_fp8_te_version_requirement(monkeypatch):
    from megatron.core.transformer import transformer_config as transformer_config_module

    monkeypatch.setattr(transformer_config_module, "is_te_min_version", lambda _version: False)
    monkeypatch.setattr(transformer_config_module, "get_te_version", lambda: "2.5.0")
    with pytest.raises(ValueError, match="transformer-engine>=2.6.0dev0"):
        _make_shortcut_memory_config(
            recompute_granularity="selective",
            recompute_modules=["shortcut_pre_mlp_layernorm"],
            fp8="e4m3",
            fp8_recipe="tensorwise",
        )


@pytest.mark.parametrize("num_householder", [0, -1])
def test_gdp_num_householder_rejects_non_positive_values(num_householder: int):
    with pytest.raises(ValueError, match="gdp_num_householder must be positive"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            gdp_num_householder=num_householder,
        )


def test_squared_relu_tanh_clamp_allows_te_op_fuser():
    """Whether the fused path can clamp depends on the installed TE; TEGroupedMLP decides."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        activation_func=squared_relu,
        use_fused_weighted_squared_relu=True,
        activation_func_tanh_clamp_scale=16.0,
        use_transformer_engine_op_fuser=True,
    )

    assert config.activation_func_tanh_clamp_scale == 16.0
    assert config.use_transformer_engine_op_fuser is True


def _make_mxfp8_wire_config(**overrides) -> TransformerConfig:
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_grouped_gemm=True,
        use_transformer_engine_op_fuser=True,
        moe_dispatch_fwd_dtype='mxfp8',
        moe_combine_bwd_dtype='mxfp8',
        bf16=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_mxfp8_wire_dtypes_accept_valid_ncclep_config():
    config = _make_mxfp8_wire_config()

    assert config.moe_dispatch_fwd_dtype == 'mxfp8'
    assert config.moe_combine_bwd_dtype == 'mxfp8'


def test_mxfp8_wire_dtypes_accept_a2a_overlap():
    # The 1F1B a2a overlap schedule only moves/stages the dispatch output as an opaque block,
    # which the plain-tensor MXFP8 carrier survives; the combination is deliberately allowed.
    config = _make_mxfp8_wire_config(overlap_moe_expert_parallel_comm=True)

    assert config.overlap_moe_expert_parallel_comm


@pytest.mark.parametrize(
    "overrides",
    [
        dict(moe_flex_dispatcher_backend="hybridep"),
        dict(moe_token_dispatcher_type="alltoall", moe_flex_dispatcher_backend=None),
    ],
)
def test_mxfp8_wire_dtypes_reject_non_ncclep_dispatcher(overrides):
    with pytest.raises(ValueError, match="require the 'ncclep' flex"):
        _make_mxfp8_wire_config(**overrides)


@pytest.mark.parametrize(
    "overrides", [dict(use_transformer_engine_op_fuser=False), dict(moe_grouped_gemm=False)]
)
def test_mxfp8_wire_dtypes_require_op_fuser_grouped_gemm(overrides):
    with pytest.raises(ValueError, match="require BOTH"):
        _make_mxfp8_wire_config(**overrides)


@pytest.mark.parametrize(
    "wire_dtypes",
    [
        dict(moe_dispatch_fwd_dtype='nvfp4', moe_combine_bwd_dtype='nvfp4'),
        dict(moe_dispatch_fwd_dtype='nvfp4', moe_combine_bwd_dtype='bf16'),
        dict(moe_dispatch_fwd_dtype='bf16', moe_combine_bwd_dtype='nvfp4'),
    ],
)
def test_nvfp4_wire_dtypes_accept_fp4_config(wire_dtypes):
    config = _make_mxfp8_wire_config(fp4="e2m1", **wire_dtypes)

    assert config.moe_dispatch_fwd_dtype == wire_dtypes['moe_dispatch_fwd_dtype']
    assert config.moe_combine_bwd_dtype == wire_dtypes['moe_combine_bwd_dtype']


@pytest.mark.parametrize("compute", [dict(), dict(fp8="e4m3", fp8_recipe="mxfp8")])
def test_nvfp4_wire_dtypes_require_fp4(compute):
    with pytest.raises(ValueError, match="'nvfp4' require fp4"):
        _make_mxfp8_wire_config(
            moe_dispatch_fwd_dtype='nvfp4', moe_combine_bwd_dtype='bf16', **compute
        )


def test_nvfp4_wire_dtypes_require_op_fuser():
    with pytest.raises(ValueError, match="require BOTH"):
        _make_mxfp8_wire_config(
            fp4="e2m1",
            moe_dispatch_fwd_dtype='nvfp4',
            moe_combine_bwd_dtype='nvfp4',
            use_transformer_engine_op_fuser=False,
        )


@pytest.mark.parametrize(
    "wire_dtypes",
    [
        dict(moe_dispatch_fwd_dtype='nvfp4', moe_combine_bwd_dtype='bf16'),
        dict(moe_dispatch_fwd_dtype='bf16', moe_combine_bwd_dtype='nvfp4'),
    ],
)
def test_nvfp4_wire_dtypes_reject_first_last_layers_bf16(wire_dtypes):
    # Layers kept in BF16 run their experts outside the FP4 context, but the dispatcher uses
    # one global wire recipe, so they would still get NVFP4 payloads; reject the combination.
    with pytest.raises(ValueError, match="cannot be combined with first_last_layers_bf16"):
        _make_mxfp8_wire_config(fp4="e2m1", first_last_layers_bf16=True, **wire_dtypes)

    config = _make_mxfp8_wire_config(fp4="e2m1", first_last_layers_bf16=False, **wire_dtypes)
    assert not config.first_last_layers_bf16


@pytest.mark.parametrize(
    "a2a_dtype, recipe_name",
    [('bf16', None), ('mxfp8', 'MXFP8BlockScaling'), ('nvfp4', 'NVFP4BlockScaling')],
)
def test_get_fp8_recipe_for_a2a(a2a_dtype, recipe_name):
    te_recipe = pytest.importorskip("transformer_engine.common.recipe")
    from megatron.core.fp8_utils import get_fp8_recipe_for_a2a

    recipe = get_fp8_recipe_for_a2a(a2a_dtype)
    if recipe_name is None:
        assert recipe is None
    else:
        assert isinstance(recipe, getattr(te_recipe, recipe_name))
    with pytest.raises(ValueError, match="Unsupported a2a wire dtype"):
        get_fp8_recipe_for_a2a('fp16')


requires_te_2_9 = pytest.mark.skipif(
    not is_te_min_version("2.9.0"), reason="sequence packing requires Transformer Engine >= 2.9.0"
)


def _make_packing_config(**kwargs) -> TransformerConfig:
    defaults = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        sequence_packing_scheduler="dp_balanced",
        max_seqlen_per_dp_cp_rank=4096,
    )
    defaults.update(kwargs)
    return TransformerConfig(**defaults)


@requires_te_2_9
def test_sequence_packing_dense_config_passes():
    # Dense models have no MoE dispatcher; the (unused) allgather default
    # must not fail sequence-packing validation.
    config = _make_packing_config()
    assert config.variable_seq_lengths is True


@requires_te_2_9
def test_dynamic_cp_accepts_contiguous_linear_layout():
    config = _make_packing_config(
        dynamic_context_parallel=True,
        calculate_per_token_loss=True,
        sequence_packing_scheduler="default_dynamic_cp",
        context_parallel_size=2,
        linear_cp_layout="contiguous",
        attention_cp_layout="zigzag",
    )

    assert config.linear_cp_layout == "contiguous"


@requires_te_2_9
def test_sequence_packing_moe_rejects_allgather_dispatcher():
    # The general allgather-vs-variable_seq_lengths check fires first, since
    # sequence packing derives variable_seq_lengths=True.
    with pytest.raises(ValueError, match="alltoall"):
        _make_packing_config(num_moe_experts=2, moe_token_dispatcher_type="allgather")


@requires_te_2_9
def test_sequence_packing_moe_alltoall_dispatcher_passes():
    config = _make_packing_config(num_moe_experts=2, moe_token_dispatcher_type="alltoall")
    assert config.variable_seq_lengths is True


@requires_te_2_9
def test_sequence_packing_moe_hybridep_requires_uneven_input_padding():
    with pytest.raises(ValueError, match="HybridEP requires"):
        _make_packing_config(
            num_moe_experts=2,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
        )


@requires_te_2_9
def test_sequence_packing_moe_hybridep_with_uneven_input_padding_passes():
    config = _make_packing_config(
        num_moe_experts=2,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_hybridep_pad_uneven_dispatch_inputs=True,
    )

    assert config.variable_seq_lengths is True


def test_sequence_packing_rejects_unknown_scheduler():
    # Raised by ModelParallelConfig.__post_init__ before any TE check runs.
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        _make_packing_config(sequence_packing_scheduler="bogus")


def test_sequence_packing_requires_max_seqlen_per_dp_cp_rank():
    with pytest.raises(ValueError, match="max_seqlen_per_dp_cp_rank"):
        _make_packing_config(max_seqlen_per_dp_cp_rank=None)


_PADDED_ROUTING_MOE_KWARGS = dict(
    num_layers=2,
    hidden_size=128,
    num_attention_heads=8,
    num_moe_experts=8,
    moe_router_dtype="fp32",
    fp4="e2m1",
    moe_token_dispatcher_type="alltoall",
)

# The canonical flag and its deprecated alias must be validated identically.
_PADDING_FLAGS = ["moe_router_padding_for_quantization", "moe_router_padding_for_fp8"]


def test_moe_router_padding_for_fp8_enables_padding_for_quantization():
    with pytest.warns(UserWarning, match="moe-router-padding-for-fp8"):
        config = TransformerConfig(**_PADDED_ROUTING_MOE_KWARGS, moe_router_padding_for_fp8=True)

    assert config.moe_router_padding_for_quantization


@pytest.mark.parametrize("padding_flag", _PADDING_FLAGS)
def test_padded_routing_rejects_moe_preprocess_cuda_graph(padding_flag: str):
    with pytest.raises(AssertionError, match="moe_preprocess cuda graph is not supported"):
        TransformerConfig(
            **_PADDED_ROUTING_MOE_KWARGS,
            cuda_graph_impl="local",
            cuda_graph_modules=["moe_router", "moe_preprocess"],
            **{padding_flag: True},
        )


@pytest.mark.parametrize("padding_flag", _PADDING_FLAGS)
def test_inference_optimized_moe_rejects_padded_routing(padding_flag: str):
    with pytest.raises(ValueError, match="do not support padded routing map"):
        TransformerConfig(
            **_PADDED_ROUTING_MOE_KWARGS,
            transformer_impl="inference_optimized",
            gated_linear_unit=False,
            normalization="RMSNorm",
            add_bias_linear=False,
            moe_router_score_function="sigmoid",
            **{padding_flag: True},
        )


@pytest.mark.parametrize(
    "precision, param_gather",
    [
        ({"fp8": "e4m3", "fp8_recipe": "mxfp8"}, {"fp8_param": True}),
        ({"fp4": "e2m1"}, {"fp4_param": True}),
    ],
    ids=["mxfp8", "nvfp4"],
)
def test_keep_mtp_in_bf16_rejects_quantized_param_gather(precision, param_gather):
    config = dict(
        num_layers=1, hidden_size=128, num_attention_heads=4, mtp_num_layers=1, **precision
    )
    TransformerConfig(**config, keep_mtp_in_bf16=True)
    TransformerConfig(**config, **param_gather)
    with pytest.raises(ValueError, match="--keep-mtp-in-bf16"):
        TransformerConfig(**config, keep_mtp_in_bf16=True, **param_gather)


class TestTransformerConfig:
    def test_num_query_groups_divides_num_attention_heads(self):
        config = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=32, num_query_groups=8
        )
        assert config.num_query_groups == 8

    def test_num_query_groups_defaults_to_num_attention_heads(self):
        config = TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=32)
        assert config.num_query_groups == 32

    def test_num_query_groups_not_dividing_num_attention_heads_raises(self):
        with pytest.raises(ValueError, match="must be a divisor of num_attention_heads"):
            TransformerConfig(
                num_layers=2, hidden_size=128, num_attention_heads=32, num_query_groups=5
            )

    def test_num_query_groups_larger_than_num_attention_heads_raises(self):
        with pytest.raises(ValueError, match="must be a divisor of num_attention_heads"):
            TransformerConfig(
                num_layers=2, hidden_size=128, num_attention_heads=4, num_query_groups=8
            )

    def test_minimal_config_without_attention_heads_is_allowed(self):
        # num_attention_heads defaults to 0 in minimal configs used by many non-attention tests;
        # num_query_groups then defaults to 0 and the check is skipped.
        config = TransformerConfig(num_layers=1, kv_channels=1)
        assert config.num_query_groups == 0


def test_offload_modules_fused_group_mlp_excludes_unfused_expert_knobs():
    """Native expert offloading rejects redundant selections and the TE-only MoE option."""
    common = dict(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=2,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        use_transformer_engine_op_fuser=True,
        fine_grained_activation_offloading=True,
    )
    TransformerConfig(offload_modules=["fused_group_mlp"], **common)
    TransformerConfig(offload_modules=["expert_fc1", "moe_act"], **common)
    with pytest.raises(ValueError, match="cannot be combined with expert_fc1 or moe_act"):
        TransformerConfig(offload_modules=["fused_group_mlp", "moe_act"], **common)
    with pytest.raises(ValueError, match="requires moe_megakernel_backend='te'"):
        TransformerConfig(offload_modules=["fused_moe_op"], **common)


@requires_te_2_9
@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"calculate_per_token_loss": True, "cuda_graph_impl": "local"},
            "Dynamic context parallelism not supported with CUDA Graph",
        ),
        (
            {"calculate_per_token_loss": True, "enable_cuda_graph": True},
            "Dynamic context parallelism not supported with CUDA Graph",
        ),
        ({}, "Dynamic context parallelism must be used with calculate_per_token_loss"),
        (
            {"calculate_per_token_loss": True, "moe_z_loss_coeff": 1e-3},
            "Dynamic context parallelism not supported with moe_z_loss_coeff",
        ),
    ],
)
def test_dynamic_cp_rejects_unsupported_config(overrides, message):
    with pytest.raises(AssertionError, match=message):
        _make_packing_config(
            dynamic_context_parallel=True,
            sequence_packing_scheduler="default_dynamic_cp",
            **overrides,
        )


def _make_whole_matrix_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        add_bias_linear=False,
        expert_tensor_parallel_num_weight_shards=2,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_param=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        gtp_storage_placement="whole_matrix",
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


@pytest.mark.parametrize(
    "num_experts, ep_size, weight_shards", [(4, 1, 2), (8, 2, 2), (4, 1, None)]
)
@pytest.mark.parametrize("storage", ["bf16", "mxfp8"])
def test_whole_matrix_accepts_supported_config(num_experts, ep_size, weight_shards, storage):
    _make_whole_matrix_config(
        num_moe_experts=num_experts,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_num_weight_shards=weight_shards,
        fp8=None if storage == "bf16" else "e4m3",
        fp8_param=storage == "mxfp8",
    )


@pytest.mark.parametrize("num_experts, ep_size", [(3, 1), (6, 2), (4, 4)])
def test_whole_matrix_rejects_uneven_expert_ownership(num_experts, ep_size):
    with pytest.raises(ValueError, match="whole_matrix' requires num_moe_experts .* divisible by"):
        _make_whole_matrix_config(num_moe_experts=num_experts, expert_model_parallel_size=ep_size)


def test_row_shard_allows_uneven_whole_expert_ownership():
    _make_whole_matrix_config(
        num_moe_experts=6, expert_model_parallel_size=2, gtp_storage_placement="row_shard"
    )


@pytest.mark.parametrize("gated_linear_unit", [False, True])
@pytest.mark.parametrize(
    "overrides, field",
    [
        (dict(hidden_size=144), "hidden_size"),
        (dict(moe_ffn_hidden_size=80), "moe_ffn_hidden_size"),
        (dict(ffn_hidden_size=80), "moe_ffn_hidden_size"),
    ],
)
def test_whole_matrix_rejects_unaligned_expert_dimensions(overrides, field, gated_linear_unit):
    with pytest.raises(ValueError, match=f"whole_matrix' requires {field} .* multiple of 32"):
        _make_whole_matrix_config(gated_linear_unit=gated_linear_unit, **overrides)
    _make_whole_matrix_config(
        gated_linear_unit=gated_linear_unit, fp8=None, fp8_param=False, **overrides
    )


@pytest.mark.parametrize(
    "overrides, requirement",
    [
        (dict(moe_grouped_gemm=False), "grouped experts"),
        (dict(add_bias_linear=True), "bias-free"),
        (dict(fp8=None), "BF16 parameters"),
        (dict(fp8_param=False), "native MXFP8"),
        (dict(fp8=None, fp8_param=False, params_dtype=torch.float32), "BF16 parameters"),
        (dict(first_last_layers_bf16=True), "native MXFP8"),
        (dict(use_kitchen=True), "native MXFP8"),
        (dict(cuda_graph_impl="transformer_engine"), "eager execution"),
        (dict(use_cpu_initialization=True), "CUDA initialization"),
        (dict(init_model_with_meta_device=True), "CUDA initialization"),
    ],
)
def test_whole_matrix_rejects_unsupported_config_at_construction(overrides, requirement):
    with pytest.raises(ValueError, match=f"whole_matrix' requires .*{requirement}"):
        _make_whole_matrix_config(**overrides)
