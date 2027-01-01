# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import transformer_engine as te

import megatron.core.models.hybrid.hybrid_block as hybrid_block_module
import megatron.core.transformer.utils as transformer_utils
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TENorm,
)
from megatron.core.inference.config import MambaInferenceStateConfig
from megatron.core.models.hybrid.fine_grained_callables import build_hybrid_stack_callables
from megatron.core.models.hybrid.hybrid_block import (
    HybridStack,
    HybridStackSubmodules,
    HyperConnectionHybridLayer,
)
from megatron.core.models.hybrid.hybrid_layer_allocation import (
    HybridLayerPattern,
    Symbols,
    validate_segment_layers,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    gated_delta_product_stack_spec,
    hybrid_inference_stack_spec,
    hybrid_stack_spec,
    wide_residual_hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import (
    HybridModel,
    _get_hash_moe_layer_threshold,
    _validate_hash_moe_pipeline_placement,
)
from megatron.core.models.hybrid.layers import utils as layer_utils
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import PipelineOffloadManager
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA as HAVE_GDN
from megatron.core.ssm.gated_delta_net import (
    HAVE_FLA_KDA,
    GatedDeltaNet,
    GatedDeltaNet2,
    KimiDeltaAttention,
)
from megatron.core.ssm.gated_delta_product import HAVE_FLA as HAVE_GDP
from megatron.core.ssm.gated_delta_product import HAVE_MAMBA_SSM as HAVE_GDP_MAMBA
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.ssm.mlp_layer_config import MLPLayerConfig
from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import ModuleSpec, TransformerConfig
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.attention_residual import _get_fla_fused_attnres
from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
    AbsorbedMLASelfAttention,
)
from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mla_layer_config import MLALayerConfig
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer
from tests.unit_tests.pipeline_parallel.test_fine_grained_activation_offloading import (
    _enable_te_cpu_offload_v1,
    _offload_summary_groups,
)
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("n_hash_layers", [-3, -1, 0])
def test_non_positive_hash_moe_count_has_disabled_threshold(n_hash_layers):
    """Non-positive hash-MoE counts normalize to the disabled threshold."""
    assert _get_hash_moe_layer_threshold(Symbols.MOE, n_hash_layers) == 0


def _make_pg_collection():
    return SimpleNamespace(pp=None, tp=None, cp=SimpleNamespace(size=lambda: 1), tp_cp=None)


def _num_physical_layers(layer_pattern: str) -> int:
    """Number of physical layers in a segment pattern."""
    return HybridLayerPattern.parse(layer_pattern).num_layers()


def _stack_layer_kwargs(layer_pattern: str, config) -> dict:
    """HybridStack layer arguments for a segment pattern, including its schedule groups."""
    pattern = HybridLayerPattern.parse(layer_pattern)
    kwargs = {"layer_config_list": pattern.layer_configs(config)}
    if pattern.has_groups:
        kwargs["schedule_group_sizes"] = pattern.schedule_group_sizes
    return kwargs


@pytest.mark.parametrize("pp_layer_offset", [0, 5])
def test_shortcut_checkpoint_keys_preserve_physical_layer_offsets(pp_layer_offset):
    """Collapsed shortcut pairs must not renumber following layers or truncate saving."""

    class CheckpointLayer(torch.nn.Module):
        def __init__(self, layer_number):
            super().__init__()
            self.layer_number = layer_number
            self.weight = torch.nn.Parameter(torch.ones(1))

        def sharded_state_dict(self, prefix, sharded_offsets, metadata):
            key = f'{prefix}weight'
            return {key: ShardedTensor.from_rank_offsets(key, self.weight)}

    # Two shortcut pairs followed by a normal layer: five physical layers become
    # three executable modules, whose storage positions remain 0, 2, and 4.
    block = HybridStack.__new__(HybridStack)
    torch.nn.Module.__init__(block)
    block.layers = torch.nn.ModuleList(
        [CheckpointLayer(pp_layer_offset + index + 1) for index in (0, 2, 4)]
    )
    block.layer_config_list = [object() for _ in range(5)]
    block._execution_layer_indices = [0, 2, 4]
    block._execution_layer_config_list = [block.layer_config_list[index] for index in (0, 2, 4)]
    block._has_custom_layers = False

    sharded_state_dict = block.sharded_state_dict(prefix='decoder.')
    assert set(sharded_state_dict) == {f'decoder.layers.{index}.weight' for index in range(3)}
    assert [value.key for value in sharded_state_dict.values()] == [
        f'decoder.layers.{pp_layer_offset + index}.weight' for index in (0, 2, 4)
    ]


def test_wide_residual_spec_preserves_unmodified_stack_submodules():
    """Wide specialization changes layer classes without dropping stack-level specs."""

    base = hybrid_stack_spec.submodules
    wide = wide_residual_hybrid_stack_spec.submodules

    assert wide.mamba_layer.module is WideResidualMambaLayer
    for layer_spec in (
        wide.gdn_layer,
        wide.gdn2_layer,
        wide.attention_layer,
        wide.dsa_layer,
        wide.csa_layer,
        wide.csa_qk_layernorm_layer,
        wide.mla_layer,
        wide.mla_fused_down_proj_layer,
        wide.mlp_layer,
        wide.moe_layer,
    ):
        assert layer_spec.module is WideResidualTransformerLayer
    assert wide.mtp_block_spec is base.mtp_block_spec


@pytest.mark.parametrize(
    ("layer_pattern", "expected_spec_names"),
    [
        (
            Symbols.MAMBA
            + Symbols.GDN
            + Symbols.KDA
            + Symbols.ATTENTION
            + Symbols.MLP
            + Symbols.MOE,
            ["mamba_layer", "gdn_layer", "kda_layer", "attention_layer", "mlp_layer", "moe_layer"],
        ),
        (Symbols.DS_ATTENTION + Symbols.MLA, ["dsa_layer", "mla_layer"]),
    ],
)
def test_all_layer_configs_route_to_matching_specs(monkeypatch, layer_pattern, expected_spec_names):
    """Each config marker selects its matching layer spec and config instance."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number

    build_calls = []

    def fake_build_module(module_spec, **kwargs):
        build_calls.append((module_spec, kwargs))
        return BuiltLayer(kwargs["config"], kwargs["layer_number"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)

    config = MLATransformerConfig(
        num_layers=len(layer_pattern), hidden_size=64, num_attention_heads=4
    )
    layer_config_list = validate_segment_layers(layer_pattern, config)
    submodules = hybrid_stack_spec.submodules
    expected_specs = [getattr(submodules, spec_name) for spec_name in expected_spec_names]

    block = HybridStack(
        config=config,
        submodules=submodules,
        layer_config_list=layer_config_list,
        pre_process=False,
        pp_layer_offset=5,
        post_layer_norm=False,
        post_process=False,
        pg_collection=_make_pg_collection(),
        name="decoder",
    )

    assert "layer_type_list" not in block.__dict__
    assert block.layer_type_list == list(layer_pattern)
    assert [module_spec for module_spec, _ in build_calls] == expected_specs
    assert all(
        kwargs["config"] is layer_config
        for (_, kwargs), layer_config in zip(build_calls, layer_config_list)
    )
    expected_layer_numbers = list(range(6, 6 + len(layer_pattern)))
    assert [kwargs["layer_number"] for _, kwargs in build_calls] == expected_layer_numbers
    assert [layer.layer_number for layer in block.layers] == expected_layer_numbers
    # Every layer gets its name, so quant_recipe matchers see its submodules.
    assert [kwargs.get("name") for _, kwargs in build_calls] == [
        f"decoder.layers.{i}" for i in range(len(layer_pattern))
    ]


def test_layers_keep_residual_layout_and_declare_compute_requirements(monkeypatch):
    """Each layer config type selects the corresponding context-parallel layout."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number
            self.cp_input_layout = (
                config.attention_cp_layout
                if type(config) in layer_utils.Symbols.ATTENTION_LAYER_CONFIGS
                else config.linear_attention_cp_layout
            )

    monkeypatch.setattr(
        hybrid_block_module,
        "build_module",
        lambda module_spec, **kwargs: BuiltLayer(kwargs["config"], kwargs["layer_number"]),
    )

    config = MLATransformerConfig(
        num_layers=8,
        hidden_size=64,
        num_attention_heads=4,
        linear_cp_layout="contiguous",
        attention_cp_layout="zigzag",
    )
    layer_config_list = validate_segment_layers("MGK*-E", config) + validate_segment_layers(
        "D+", config
    )

    stack = HybridStack(
        config=config,
        submodules=hybrid_stack_spec.submodules,
        layer_config_list=layer_config_list,
        pre_process=False,
        post_layer_norm=False,
        post_process=False,
        pg_collection=SimpleNamespace(
            pp=None, tp=None, cp=SimpleNamespace(size=lambda: 2), tp_cp=None
        ),
    )

    assert stack.required_cp_layouts == {"contiguous", "zigzag"}
    assert all(layer.config.global_cp_layout == "contiguous" for layer in stack.layers)


@pytest.mark.parametrize("pp_layer_offset", [0, 5])
@pytest.mark.parametrize("layer_pattern", ["[*-][*-]", "M[*]", "[M*E][M*E]", "[M+E][M+E]"])
def test_group_inference_offsets_match_flat_layers(monkeypatch, layer_pattern, pp_layer_offset):
    """Grouping keeps physical layer numbers and pipeline-local cache indices unchanged."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number

    build_calls = []

    def fake_build_module(module_spec, **kwargs):
        build_calls.append(kwargs)
        return BuiltLayer(kwargs["config"], kwargs["layer_number"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)
    flat_pattern = layer_pattern.replace('[', '').replace(']', '')
    config = MLATransformerConfig(
        num_layers=pp_layer_offset + len(flat_pattern), hidden_size=64, num_attention_heads=4
    )
    offsets = []
    for pattern in (flat_pattern, layer_pattern):
        build_calls.clear()
        HybridStack(
            config,
            hybrid_stack_spec.submodules,
            **_stack_layer_kwargs(pattern, config),
            pp_layer_offset=pp_layer_offset,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )
        assert [call["layer_number"] for call in build_calls] == list(
            range(pp_layer_offset + 1, pp_layer_offset + len(flat_pattern) + 1)
        )
        offsets.append(
            [
                call["layer_number"] - call["pp_layer_offset"]
                for call in build_calls
                if "pp_layer_offset" in call
            ]
        )

    assert offsets[1] == offsets[0]
    assert len(set(offsets[1])) == len(offsets[1])


@pytest.mark.parametrize("layer_pattern", ["[M*E][M*E]", "*[M-]M", "[*-][MM]"])
def test_group_inference_state_matches_flat_layers(monkeypatch, layer_pattern):
    """Dynamic inference reads a grouped stack per physical layer, like its ungrouped pattern."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number
            self.mixer = SimpleNamespace(chunk_size=64, ssm_inference_chunk_size=64)

        def mamba_state_shapes_per_request(self):
            return (self.layer_number,), (self.layer_number, 1)

    monkeypatch.setattr(
        hybrid_block_module,
        "build_module",
        lambda module_spec, **kwargs: BuiltLayer(kwargs["config"], kwargs["layer_number"]),
    )
    flat_pattern = layer_pattern.replace('[', '').replace(']', '')
    config = TransformerConfig(num_layers=len(flat_pattern), hidden_size=64, num_attention_heads=4)
    results = []
    for pattern in (flat_pattern, layer_pattern):
        stack = HybridStack(
            config,
            hybrid_stack_spec.submodules,
            **_stack_layer_kwargs(pattern, config),
            post_process=False,
            pg_collection=_make_pg_collection(),
        )
        model = SimpleNamespace(
            decoder=stack,
            config=SimpleNamespace(params_dtype=torch.bfloat16, batch_invariant_mode=False),
        )
        state_config = MambaInferenceStateConfig.from_model(model)
        assert state_config is not None
        results.append(
            (
                [layer.layer_number for layer in stack.physical_layers()],
                state_config.layer_type_list,
                state_config.conv_states_shape,
                state_config.ssm_states_shape,
                state_config.mamba_chunk_size,
            )
        )

    assert results[1] == results[0]
    assert results[1][1] == list(flat_pattern)
    assert results[1][4] == 64


def test_hybrid_stack_rejects_layer_config_subclasses(monkeypatch):
    """Layer config subclasses must be registered as distinct layer types."""

    class CustomMambaLayerConfig(MambaLayerConfig):
        pass

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number

    build_calls = []

    def fake_build_module(module_spec, **kwargs):
        build_calls.append(module_spec)
        return BuiltLayer(kwargs["config"], kwargs["layer_number"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)

    root_config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
    layer_config = CustomMambaLayerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
    with pytest.raises(
        ValueError, match="Unexpected hybrid layer config type: CustomMambaLayerConfig"
    ):
        HybridStack(
            config=root_config,
            submodules=hybrid_stack_spec.submodules,
            layer_config_list=[layer_config],
            pre_process=False,
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )

    assert build_calls == []


def test_layer_type_list_rejects_unsupported_tp_overlap():
    """The positional layer-type API rejects unsupported TP overlap."""
    config = MLATransformerConfig(
        num_layers=3, hidden_size=64, num_attention_heads=4, tp_comm_overlap=True
    )
    with pytest.raises(
        ValueError, match="TP communication overlap is not supported with hybrid MLA layers"
    ):
        HybridStack(
            config,
            hybrid_stack_spec.submodules,
            False,
            [Symbols.MAMBA, Symbols.MLA, Symbols.MLP],
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )

    assert config.tp_comm_overlap is True


def test_layer_config_list_rejects_unsupported_tp_overlap():
    """Explicit per-layer configs are validated using their own overlap setting."""
    root_config = MLATransformerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, tp_comm_overlap=False
    )
    layer_config = MLALayerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, tp_comm_overlap=True
    )

    with pytest.raises(
        ValueError, match="TP communication overlap is not supported with hybrid MLA layers"
    ):
        HybridStack(
            config=root_config,
            submodules=hybrid_stack_spec.submodules,
            layer_config_list=[layer_config],
            pre_process=False,
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )

    assert root_config.tp_comm_overlap is False
    assert layer_config.tp_comm_overlap is True


def test_layer_type_list_configs_follow_root_sequence_parallel_mutations(monkeypatch):
    """Legacy layer symbols still create configs tracked by sequence-parallel utilities."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number

    submodules = hybrid_stack_spec.submodules

    def fake_build_module(module_spec, **kwargs):
        return BuiltLayer(kwargs["config"], kwargs["layer_number"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)

    config = MLATransformerConfig(num_layers=3, hidden_size=64, num_attention_heads=4)
    with pytest.warns(
        DeprecationWarning,
        match=r"DEPRECATED\(layer_type_list\): please use `layer_config_list` instead",
    ):
        block = HybridStack(
            config,
            submodules,
            False,
            [Symbols.MAMBA, Symbols.MLA, Symbols.MLP],
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )
    layer_config_list = block.layer_config_list

    assert "layer_type_list" not in block.__dict__
    assert block.layer_type_list == [Symbols.MAMBA, Symbols.MLA, Symbols.MLP]
    assert type(layer_config_list) is list
    assert [type(layer_config) for layer_config in layer_config_list] == [
        MambaLayerConfig,
        MLALayerConfig,
        MLPLayerConfig,
    ]
    assert len({id(layer_config) for layer_config in layer_config_list}) == len(layer_config_list)
    assert all(layer_config is not config for layer_config in layer_config_list)
    assert all(
        layer.config is layer_config for layer, layer_config in zip(block.layers, layer_config_list)
    )

    block.position_embedding_type = "rope"
    config.sequence_parallel = True
    for layer_config in layer_config_list:
        layer_config.sequence_parallel = True

    monkeypatch.setattr(transformer_utils, "_sequence_parallel_attr_cache", None)
    transformer_utils.set_model_to_sequence_parallel(block, set_to=False)

    assert config.sequence_parallel is False
    assert all(layer_config.sequence_parallel is False for layer_config in layer_config_list)


def test_explicit_layer_config_mutations_are_isolated(monkeypatch):
    """Mutating one explicitly supplied layer config does not affect the others."""

    class BuiltLayer(torch.nn.Module):

        def __init__(self, config, layer_number):
            super().__init__()
            self.config = config
            self.layer_number = layer_number

    submodules = hybrid_stack_spec.submodules

    def fake_build_module(module_spec, **kwargs):
        if module_spec is submodules.mla_layer:
            kwargs["config"].add_bias_linear = False
        return BuiltLayer(kwargs["config"], kwargs["layer_number"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)

    root_config = MLATransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4)
    layer_configs = validate_segment_layers(Symbols.MLA + Symbols.MLP, root_config)
    HybridStack(
        config=root_config,
        submodules=submodules,
        layer_config_list=layer_configs,
        pre_process=False,
        post_layer_norm=False,
        post_process=False,
        pg_collection=_make_pg_collection(),
    )

    assert type(layer_configs) is list
    assert root_config.add_bias_linear is True
    assert [layer_config.add_bias_linear for layer_config in layer_configs] == [False, True]


@pytest.mark.parametrize(
    ("provide_layer_type_list", "provide_layer_config_list"),
    [(False, False), (True, True)],
    ids=["neither", "both"],
)
def test_hybrid_stack_requires_exactly_one_layer_list(
    provide_layer_type_list, provide_layer_config_list
):
    """HybridStack requires exactly one legacy symbol list or per-layer config list."""
    config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
    layer_type_list = [Symbols.MAMBA] if provide_layer_type_list else None
    layer_config_list = (
        validate_segment_layers(Symbols.MAMBA, config) if provide_layer_config_list else None
    )

    with pytest.raises(
        ValueError, match="Exactly one of layer_type_list or layer_config_list must be provided"
    ):
        HybridStack(
            config=config,
            submodules=hybrid_stack_spec.submodules,
            layer_type_list=layer_type_list,
            layer_config_list=layer_config_list,
            pre_process=False,
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )


def test_hybrid_stack_rejects_multi_character_layer_type():
    """The legacy list treats each entry as one layer symbol."""
    config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)

    with pytest.raises(ValueError, match="Each entry in layer_type_list must be a single"):
        HybridStack(
            config=config,
            submodules=hybrid_stack_spec.submodules,
            layer_type_list=[Symbols.MAMBA + Symbols.ATTENTION],
            pre_process=False,
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )


def test_mamba_state_shapes_are_selected_by_layer_config_type():
    """Mamba state shape lookup does not depend on layer symbols or module methods alone."""

    attention_config = object.__new__(AttentionLayerConfig)
    mamba_config = object.__new__(MambaLayerConfig)
    attention_shapes = ((1,), (2,))
    mamba_shapes = ((3,), (4,))
    block = SimpleNamespace(
        layer_config_list=[attention_config, mamba_config],
        layers=[
            SimpleNamespace(mamba_state_shapes_per_request=lambda: attention_shapes),
            SimpleNamespace(mamba_state_shapes_per_request=lambda: mamba_shapes),
        ],
    )
    # No shortcut pairs, so the physical layers are the registered layers.
    block.physical_layers = lambda: tuple(block.layers)

    assert HybridStack.mamba_state_shapes_per_request(block) == mamba_shapes

    block.layer_config_list = [attention_config]
    block.layers = block.layers[:1]
    assert HybridStack.mamba_state_shapes_per_request(block) is None


def test_hybrid_stack_rejects_same_named_config_type():
    root_config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
    same_named_config_class = type("MambaLayerConfig", (TransformerConfig,), {})
    layer_config = same_named_config_class(num_layers=1, hidden_size=64, num_attention_heads=4)

    with pytest.raises(ValueError, match="Unexpected hybrid layer config type: MambaLayerConfig"):
        HybridStack(
            config=root_config,
            submodules=hybrid_stack_spec.submodules,
            layer_config_list=[layer_config],
            pre_process=False,
            post_layer_norm=False,
            post_process=False,
            pg_collection=_make_pg_collection(),
        )


@pytest.mark.parametrize("qk_layernorm", [False, True])
def test_dsv4_layers_forward_build_context_and_wrap_once(monkeypatch, qk_layernorm):
    """C/H/W select a static spec and preserve per-layer ratios and mHC context."""

    class DummyLayer(torch.nn.Module):

        def __init__(self, layer_number):
            super().__init__()
            self.layer_number = layer_number

    csa_layer_spec = object()
    csa_qk_layernorm_spec = object()
    submodules = HybridStackSubmodules(
        csa_layer=csa_layer_spec, csa_qk_layernorm_layer=csa_qk_layernorm_spec
    )
    build_calls = []
    built_layers = []
    wrapped_layers = []

    def fake_build(spec, **kwargs):
        build_calls.append((spec, kwargs))
        layer = DummyLayer(kwargs["layer_number"])
        built_layers.append(layer)
        return layer

    def fake_wrap(*, config, layer):
        wrapped_layers.append((config, layer))
        return layer

    monkeypatch.setattr("megatron.core.models.hybrid.hybrid_block.build_module", fake_build)
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_block.HyperConnectionHybridLayer", fake_wrap
    )

    transformer_config = TransformerConfig(
        hidden_size=256,
        num_layers=3,
        num_attention_heads=4,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        qk_layernorm=qk_layernorm,
    )
    pg_collection = _make_pg_collection()
    block = HybridStack(
        transformer_config,
        submodules,
        layer_type_list=[Symbols.CSA, Symbols.HCA, Symbols.WINDOW],
        pp_layer_offset=7,
        post_layer_norm=False,
        post_process=False,
        pg_collection=pg_collection,
        is_mtp_layer=True,
        name="decoder",
    )

    expected_spec = csa_qk_layernorm_spec if qk_layernorm else csa_layer_spec
    assert [spec for spec, _ in build_calls] == [expected_spec] * 3
    built_configs = []
    for index, (_, kwargs) in enumerate(build_calls):
        layer_symbol = (Symbols.CSA, Symbols.HCA, Symbols.WINDOW)[index]
        layer_config = kwargs.pop("config")
        built_configs.append(layer_config)
        assert type(layer_config) is Symbols.LAYER_CONFIG_MAP[layer_symbol]
        assert layer_config.compress_ratio == Symbols.DSV4_COMPRESS_RATIO_MAP[layer_symbol]
        assert layer_config is not transformer_config
        assert layer_config.hidden_size == transformer_config.hidden_size
        assert kwargs == {
            "layer_number": 8 + index,
            "pg_collection": pg_collection,
            "is_mtp_layer": True,
            "add_layer_offset": False,
            "pp_layer_offset": 7,
            "name": f"decoder.layers.{index}",
        }
    assert all(
        wrapped_config is built_config
        for (wrapped_config, _), built_config in zip(wrapped_layers, built_configs, strict=True)
    )
    assert [layer for _, layer in wrapped_layers] == built_layers
    assert list(block.layers) == built_layers

    with pytest.raises(ValueError, match="Tried to build a `csa"):
        HybridStack(
            transformer_config,
            HybridStackSubmodules(),
            layer_type_list=[Symbols.CSA, Symbols.HCA, Symbols.WINDOW],
            post_layer_norm=False,
            post_process=False,
            pg_collection=pg_collection,
        )


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    Utils.world_size < 2 or Utils.world_size % 2 != 0,
    reason="Run this test with an even WORLD_SIZE >= 2.",
)
@pytest.mark.parametrize(
    ("fp32_residual_connection", "residual_replay", "batch_size"),
    [(False, False, 2), (True, True, 16)],
    ids=("native", "fp32-replay"),
)
def test_attention_shortcut_wide_residual_ep2_serial_overlap_parity(
    fp32_residual_connection, residual_replay, batch_size
):
    """Real EP=2 all-to-all preserves wide-shortcut serial/overlap numerics."""

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        def build(parallel):
            replay_config = {}
            if residual_replay:
                replay_config = {
                    "recompute_granularity": "selective",
                    "recompute_modules": ["residual_stream"],
                    "residual_stream_recompute_num_layers": 1,
                }
            config = TransformerConfig(
                hidden_size=256,
                num_layers=2,
                num_attention_heads=4,
                bf16=fp32_residual_connection,
                params_dtype=(torch.bfloat16 if fp32_residual_connection else torch.float32),
                fp32_residual_connection=fp32_residual_connection,
                num_moe_experts=2,
                expert_model_parallel_size=2,
                moe_ffn_hidden_size=512,
                moe_router_topk=1,
                moe_router_pre_softmax=True,
                moe_router_load_balancing_type="none",
                moe_token_dispatcher_type="alltoall",
                moe_shortcut_connection=True,
                moe_shortcut_parallel=parallel,
                moe_shared_expert_intermediate_size=256,
                add_bias_linear=False,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                use_cpu_initialization=True,
                wide_residual=WideResidualConfig(num_streams=3),
                **replay_config,
            )
            layer_config_list = validate_segment_layers(Symbols.ATTENTION + Symbols.MOE, config)
            return (
                HybridStack(
                    config=config,
                    submodules=wide_residual_hybrid_stack_spec.submodules,
                    layer_config_list=layer_config_list,
                    pp_layer_offset=0,
                    pg_collection=pg_collection,
                )
                .cuda()
                .to(dtype=config.params_dtype)
            )

        serial = build(parallel=False)
        overlap = build(parallel=True)
        overlap.load_state_dict(serial.state_dict(), strict=True)
        serial.train()
        overlap.train()

        torch.manual_seed(456)
        sequence_length = 16
        input_dtype = torch.bfloat16 if fp32_residual_connection else torch.float32
        base_hidden = torch.randn(
            sequence_length, batch_size, 256, device=torch.cuda.current_device(), dtype=input_dtype
        )
        torch.distributed.broadcast(base_hidden, src=0)
        attention_mask = torch.triu(
            torch.ones(
                1, 1, sequence_length, sequence_length, dtype=torch.bool, device=base_hidden.device
            ),
            diagonal=1,
        )

        residual_write_dtypes = {"serial": [], "overlap": []}

        def record_residual_writes(model, mode):
            def hook(_module, _args, kwargs, output):
                residual_write_dtypes[mode].append(output.dtype)

            model.layers[0].moe_layer.residual_write_mlp.register_forward_hook(
                hook, with_kwargs=True
            )

        record_residual_writes(serial, "serial")
        record_residual_writes(overlap, "overlap")

        def run(model):
            model.zero_grad(set_to_none=True)
            hidden_states = base_hidden.detach().clone().requires_grad_(True)
            output = model(hidden_states, attention_mask=attention_mask)
            output.float().square().mean().backward()
            gradients = {
                name: parameter.grad.detach().float().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            return output.detach().float(), hidden_states.grad.detach().float(), gradients

        serial_output, serial_input_grad, serial_gradients = run(serial)
        overlap_output, overlap_input_grad, overlap_gradients = run(overlap)

        expected_residual_dtype = torch.float32 if fp32_residual_connection else input_dtype
        assert residual_write_dtypes["serial"]
        assert residual_write_dtypes["overlap"]
        assert all(dtype == expected_residual_dtype for dtype in residual_write_dtypes["serial"])
        assert all(dtype == expected_residual_dtype for dtype in residual_write_dtypes["overlap"])
        if fp32_residual_connection:
            assert serial.layers[0].shortcut_residual_read.read_map.logit.dtype == torch.bfloat16
            assert overlap.layers[0].shortcut_residual_read.read_map.logit.dtype == torch.bfloat16
        torch.testing.assert_close(overlap_output, serial_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(overlap_input_grad, serial_input_grad, rtol=1e-5, atol=1e-6)
        assert overlap_gradients.keys() == serial_gradients.keys()
        for name in serial_gradients:
            torch.testing.assert_close(
                overlap_gradients[name], serial_gradients[name], rtol=1e-5, atol=1e-6
            )

        shortcut_grad = overlap.layers[0].shortcut_residual_read.read_map.logit.grad
        assert shortcut_grad is not None
        assert torch.isfinite(shortcut_grad).all()
    finally:
        Utils.destroy_model_parallel()


_BF16 = {"bf16": True, "params_dtype": torch.bfloat16}
# Current scaling, not delayed: delayed scaling opens one outer fp8 context for the whole stack
# and the per-layer factory degenerates to nullcontext, so the block's interleaving of the two
# physical layers' contexts would not actually run.
_FP8 = {**_BF16, "fp8": "e4m3", "fp8_recipe": "tensorwise"}

TWO_STAGE_ATTENTION_CASES = [
    pytest.param(Symbols.MAMBA, hybrid_stack_spec, _BF16, id="mamba"),
    pytest.param(
        Symbols.GDN,
        hybrid_stack_spec,
        {"bf16": True, "params_dtype": torch.bfloat16, "activation_func": torch.nn.functional.silu},
        marks=pytest.mark.skipif(not HAVE_GDN, reason="FLA is not installed"),
        id="gdn",
    ),
    pytest.param(Symbols.ATTENTION, hybrid_stack_spec, _BF16, id="attention"),
    pytest.param(Symbols.ATTENTION, hybrid_stack_spec, _FP8, id="attention-fp8"),
    pytest.param(
        Symbols.MAMBA,
        gated_delta_product_stack_spec,
        {
            "bf16": True,
            "params_dtype": torch.bfloat16,
            "mamba_num_heads": 4,
            "mamba_head_dim": 64,
            "mamba_num_groups": 4,
            "mamba_state_dim": 16,
            "gdp_backend": "fla",
        },
        marks=pytest.mark.skipif(
            not (HAVE_GDP and HAVE_GDP_MAMBA), reason="GDP dependencies are not installed"
        ),
        id="gdp",
    ),
]


@pytest.mark.internal
class TestHybridBlock:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def get_pg_collection(self, required_pgs=None):
        if required_pgs is None:
            required_pgs = [
                'tp',
                'pp',
                'embd',
                'cp',
                'dp_cp',
                'ep',
                'expt_tp',
                'expt_dp',
                'tp_ep',
                'tp_cp',
                'tp_dp_cp',
            ]
        return ProcessGroupCollection.use_mpu_process_groups(required_pgs=required_pgs)

    @staticmethod
    def _non_fused_norm_submodules():
        """Un-fuse the TE layernorm+linear pairs so the explicit norm modules exist.

        The default dense hybrid spec folds each norm into the following TE linear,
        leaving IdentityOp placeholders that cannot exercise the norm checkpoints.
        """
        submodules = deepcopy(hybrid_stack_spec.submodules)
        attention_submodules = submodules.attention_layer.submodules
        attention_submodules.input_layernorm = TENorm
        attention_submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear
        mlp_submodules = submodules.mlp_layer.submodules
        mlp_submodules.pre_mlp_layernorm = TENorm
        mlp_submodules.mlp.keywords["submodules"].linear_fc1 = TEColumnParallelLinear
        return submodules

    def get_mamba_block(self, layer_pattern, enable_hyper_connections=False):
        layer_type_list = validate_segment_layers(layer_pattern)
        mhc_kwargs = (
            {"enable_hyper_connections": True, "hidden_dropout": 0.0, "mhc_sinkhorn_iterations": 5}
            if enable_hyper_connections
            else {}
        )
        transformer_config = TransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=len(layer_type_list),
            num_attention_heads=4,
            use_cpu_initialization=True,
            **mhc_kwargs,
        )
        modules = hybrid_stack_spec.submodules
        return HybridStack(
            transformer_config,
            modules,
            layer_type_list=layer_type_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

    def test_hybrid_mtp_rejects_expert_parallel_overlap_before_build(self, monkeypatch):
        """Reject overlap before constructing any HybridModel submodule."""
        config = TransformerConfig(
            hidden_size=256, num_layers=1, num_attention_heads=4, use_cpu_initialization=True
        )
        # Mutate after generic config validation to exercise the pattern-specific guard.
        config.overlap_moe_expert_parallel_comm = True

        def fail_build(*args, **kwargs):
            pytest.fail("HybridModel submodule construction must not begin")

        monkeypatch.setattr("megatron.core.models.hybrid.hybrid_model.build_module", fail_build)

        with pytest.raises(ValueError, match="Hybrid MTP does not support"):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=128,
                max_sequence_length=8,
                hybrid_layer_pattern=f"{Symbols.MAMBA}/{Symbols.MAMBA}",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                    required_pgs=["tp", "pp", "cp", "dp_cp", "embd"]
                ),
            )

    def get_hybrid_block(self, layer_pattern, *, stack_spec=hybrid_stack_spec, **config_kwargs):
        transformer_config = TransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=_num_physical_layers(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
            **config_kwargs,
        )
        modules = stack_spec.submodules
        return HybridStack(
            transformer_config,
            modules,
            **_stack_layer_kwargs(layer_pattern, transformer_config),
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

    def get_dsa_hybrid_block(self, layer_pattern, enable_hyper_connections=False):
        layer_type_list = validate_segment_layers(layer_pattern)
        mhc_kwargs = (
            {"enable_hyper_connections": True, "hidden_dropout": 0.0, "mhc_sinkhorn_iterations": 5}
            if enable_hyper_connections
            else {}
        )
        transformer_config = MLATransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=len(layer_pattern),
            num_attention_heads=16,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=64,
            qk_pos_emb_head_dim=32,
            v_head_dim=64,
            rope_type='rope',
            rotary_base=10000,
            rotary_percent=1.0,
            dsa_indexer_n_heads=8,
            dsa_indexer_head_dim=64,
            dsa_indexer_topk=32,
            add_bias_linear=False,
            **mhc_kwargs,
        )
        layer_config_list = validate_segment_layers(layer_pattern, transformer_config)
        modules = hybrid_stack_spec.submodules
        return HybridStack(
            transformer_config,
            modules,
            layer_config_list=layer_config_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

    def get_mla_hybrid_block(self, layer_pattern):
        transformer_config = MLATransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=len(layer_pattern),
            num_attention_heads=16,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=64,
            qk_pos_emb_head_dim=32,
            v_head_dim=64,
            rope_type='rope',
            rotary_base=10000,
            rotary_percent=1.0,
        )
        layer_config_list = validate_segment_layers(layer_pattern, transformer_config)
        modules = hybrid_stack_spec.submodules
        return HybridStack(
            transformer_config,
            modules,
            layer_config_list=layer_config_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

    def get_gdn2_hybrid_block(
        self, layer_pattern, *, stack_spec=hybrid_stack_spec, **config_kwargs
    ):
        """Build a HybridStack with the "gdn2" experimental attention variant selected."""
        return self.get_hybrid_block(
            layer_pattern,
            stack_spec=stack_spec,
            experimental_attention_variant="gdn2",
            linear_attention_freq=1,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            **config_kwargs,
        )

    def get_attention_mlp_block(self, layer_pattern):
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=_num_physical_layers(layer_pattern),
            num_attention_heads=4,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            use_cpu_initialization=True,
        )
        return HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            **_stack_layer_kwargs(layer_pattern, transformer_config),
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

    def get_attention_moe_block(self, layer_pattern):
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=_num_physical_layers(layer_pattern),
            num_attention_heads=4,
            ffn_hidden_size=256,
            num_moe_experts=8,
            expert_model_parallel_size=1,
            moe_router_topk=2,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            hidden_dropout=0.0,
            attention_dropout=0.0,
            use_cpu_initialization=True,
        )
        return HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            **_stack_layer_kwargs(layer_pattern, transformer_config),
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(
                required_pgs=[
                    'tp',
                    'pp',
                    'cp',
                    'tp_cp',
                    'tp_dp_cp',
                    'ep',
                    'expt_tp',
                    'tp_ep',
                    'expt_dp',
                ]
            ),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_gpu_forward(self):
        """Test GPU forward pass."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        block = self.get_hybrid_block(layer_pattern)
        block.cuda()
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, block.config.hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        )
        attention_mask = attention_mask.cuda()
        output = block(hidden_states, attention_mask=attention_mask)
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == block.config.hidden_size
        assert output.dtype == torch.float32

    def _run_forward(self, block, sequence_length=32, micro_batch_size=2):
        block.cuda()
        block.train()
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, block.config.hidden_size)
        ).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()
        return block(hidden_states, attention_mask=attention_mask)

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        "recompute_kwargs",
        [
            dict(recompute_granularity="full", recompute_method="block", recompute_num_layers=2),
            dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=2),
            dict(recompute_granularity="selective", recompute_modules=["core_attn", "mlp"]),
        ],
        ids=["full_block", "full_uniform", "selective"],
    )
    @pytest.mark.parametrize(
        "layer_pattern",
        [
            Symbols.MAMBA * 5,
            Symbols.ATTENTION * 5,
            Symbols.MLP * 5,
            Symbols.ATTENTION + Symbols.MLP + Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP,
            Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP,
            "[*-]",
        ],
    )
    def test_recompute(self, recompute_kwargs: dict, layer_pattern: str):
        seed = 123
        sequence_length, micro_batch_size = 32, 2

        # When 'mlp' is in recompute_modules, the wrapped MLP's `(out, bias_param)`
        # output triggers a reentrant-backward deadlock in CheckpointFunction.
        # All three in-tree MoE recipes that use `recompute_modules=[..., 'mlp']`
        # set `--disable-bias-linear: true`, so we match that usage pattern here.
        arch_kwargs = {}
        if recompute_kwargs.get(
            "recompute_granularity"
        ) == "selective" and "mlp" in recompute_kwargs.get("recompute_modules", []):
            arch_kwargs["add_bias_linear"] = False

        def build_inputs():
            torch.manual_seed(seed)
            hs = torch.randn(
                (sequence_length, micro_batch_size, 256), device="cuda", requires_grad=True
            )
            am = torch.ones(
                (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
            )
            return hs, am

        hs, am = build_inputs()

        def run(block, hs, am):
            out = block(hs, attention_mask=am)
            out.float().sum().backward()
            grads = {
                n: p.grad.detach().float().cpu()
                for n, p in block.named_parameters()
                if p.grad is not None
            }
            return out.detach().float().cpu(), grads

        # --- Baseline (no recompute) ---
        model_parallel_cuda_manual_seed(seed)
        torch.manual_seed(seed)
        base = self.get_hybrid_block(layer_pattern, **arch_kwargs).cuda()
        base.train()
        base_logits, base_grads = run(base, hs, am)
        del base
        torch.cuda.empty_cache()

        # --- Recompute ---
        model_parallel_cuda_manual_seed(seed)
        torch.manual_seed(seed)
        rec = self.get_hybrid_block(layer_pattern, **arch_kwargs, **recompute_kwargs).cuda()
        rec.train()
        rec_logits, rec_grads = run(rec, hs, am)

        # --- Numerical equivalence ---
        assert torch.equal(rec_logits, base_logits), f"Logits should be bitwise matched"
        assert set(rec_grads.keys()) == set(base_grads.keys())
        for name in base_grads:
            gb, gr = base_grads[name], rec_grads[name]
            assert torch.equal(gr, gb), f"Grad should be bitwise matched for {name}"

    @pytest.mark.timeout(60)
    def test_hash_moe_hyper_connection_full_recompute(self):
        """Full recompute preserves input IDs through the hybrid mHC wrapper."""
        block = self.get_hybrid_block(
            Symbols.MOE,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=0.0,
            moe_router_dtype="fp32",
            moe_n_hash_layers=1,
            actual_vocab_size=128,
            add_bias_linear=False,
        ).cuda()
        block.train()

        sequence_length, micro_batch_size = 8, 2
        hidden_states = torch.randn(
            sequence_length,
            micro_batch_size,
            block.config.hidden_size,
            device="cuda",
            requires_grad=True,
        )
        input_ids = torch.randint(
            0, block.config.actual_vocab_size, (micro_batch_size, sequence_length), device="cuda"
        )

        assert isinstance(block.layers[0], HyperConnectionHybridLayer)
        assert block.layers[0].inner_layer.mlp.router.is_hash_layer

        output = block(hidden_states, attention_mask=None, input_ids=input_ids)
        assert output.shape == hidden_states.shape
        assert torch.isfinite(output).all()

        output.float().sum().backward()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()

    def test_hash_moe_counts_only_moe_layers(self):
        """Hash routing derives a global layer threshold from the MoE positions."""
        layer_pattern = (Symbols.MLP + Symbols.MOE) * 4
        mtp_pattern = Symbols.MOE
        config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_pattern),
            mtp_num_layers=1,
            num_attention_heads=4,
            use_cpu_initialization=True,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=0.0,
            moe_router_dtype="fp32",
            moe_n_hash_layers=3,
            actual_vocab_size=128,
            add_bias_linear=False,
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=128,
            max_sequence_length=8,
            hybrid_layer_pattern=f"{layer_pattern}/{mtp_pattern}",
            pg_collection=self.get_pg_collection(),
        )
        block = model.decoder

        moe_layers = [
            layer
            for layer_type, layer in zip(block.layer_type_list, block.layers)
            if layer_type == Symbols.MOE
        ]
        routers = [layer.mlp.router for layer in moe_layers]

        assert [layer.layer_number for layer in moe_layers] == [2, 4, 6, 8]
        assert [router.is_hash_layer for router in routers] == [True, True, True, False]
        assert [router.hash_moe_layer_threshold for router in routers] == [6, 6, 6, 6]
        mtp_router = model.mtp.layers[0].mtp_model_layer.layers[0].mlp.router
        assert mtp_router.hash_moe_layer_threshold == 6
        assert not mtp_router.is_hash_layer
        assert model.config.moe_n_hash_layers == 3

    def test_hash_moe_pipeline_placement_validation(self):
        """A stage without the embedding cannot own a hash-routed MoE layer."""
        layer_pattern = Symbols.MAMBA + Symbols.MOE
        config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
            is_hybrid_model=True,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=0.0,
            moe_router_dtype="fp32",
            moe_n_hash_layers=1,
            actual_vocab_size=128,
            add_bias_linear=False,
        )

        with pytest.raises(ValueError, match="same pipeline/virtual-pipeline stage"):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=128,
                max_sequence_length=8,
                hybrid_layer_pattern=layer_pattern,
                pre_process=False,
                pg_collection=self.get_pg_collection(),
            )

    def test_hash_moe_pipeline_placement_allows_non_hash_stage(self):
        """A later stage from a pipe-free split is valid when its MoE is not hash-routed."""
        _validate_hash_moe_pipeline_placement(
            [Symbols.MAMBA, Symbols.MOE],
            layer_offset=2,
            hash_moe_layer_threshold=2,
            pre_process=False,
        )

    def test_layer_types(self):
        """
        Make sure that the layer types specified with layer_pattern
        were honored.
        """
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        block = self.get_hybrid_block(layer_pattern)
        layers = block.layers
        # Note that this matches the order specified by layer_pattern above
        assert isinstance(layers[0], MambaLayer)
        assert isinstance(layers[1], TransformerLayer)
        assert isinstance(layers[1].self_attention, SelfAttention)
        assert isinstance(layers[2], TransformerLayer)
        assert isinstance(layers[2].mlp, MLP)
        assert block._residual_stream_atomic_layer_pairs == ()
        assert len({id(config) for config in block.layer_config_list}) == len(layer_pattern)
        assert all(
            layer.config is layer_config
            for layer, layer_config in zip(block.layers, block.layer_config_list)
        )

    @pytest.mark.parametrize(
        ("pp_layer_offset", "layer_pattern"), [(0, "-ME-*E"), (7, "-ME-*E"), (7, "-[ME]-[*E]")]
    )
    def test_shortcut_replay_pairs_use_stage_local_indices(self, pp_layer_offset, layer_pattern):
        config = TransformerConfig(
            hidden_size=256,
            num_layers=_num_physical_layers(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
            num_moe_experts=1,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_shortcut_connection=True,
            moe_shared_expert_intermediate_size=256,
            add_bias_linear=False,
            wide_residual=WideResidualConfig(num_streams=3),
        )
        block = HybridStack(
            config,
            wide_residual_hybrid_stack_spec.submodules,
            **_stack_layer_kwargs(layer_pattern, config),
            pp_layer_offset=pp_layer_offset,
            post_layer_norm=False,
            post_process=False,
            pg_collection=self.get_pg_collection(),
        )

        assert block.num_layers_per_pipeline_rank == 6
        assert len(block.layers) == 4
        assert block._execution_layer_indices == [0, 1, 3, 4]
        assert block._residual_stream_atomic_layer_pairs == ((1, 2), (4, 5))
        contexts = hybrid_block_module.build_residual_stream_recompute_plan(
            block.num_layers_per_pipeline_rank,
            2,
            atomic_layer_pairs=block._residual_stream_atomic_layer_pairs,
        )
        assert contexts[1].manager is contexts[2].manager
        assert contexts[4].manager is contexts[5].manager
        assert [context.is_block_end for context in contexts] == [
            True,
            False,
            True,
            True,
            False,
            True,
        ]

    def test_wide_residual_gpu_forward_and_backward(self):
        """Hybrid boundaries stay at D while every physical layer carries K * D."""

        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        block = self.get_hybrid_block(
            layer_pattern,
            stack_spec=wide_residual_hybrid_stack_spec,
            wide_residual=WideResidualConfig(num_streams=3, streamwise_sigmoid_init_scale=0.01),
            hidden_dropout=0.0,
            attention_dropout=0.0,
        ).cuda()
        block.train()

        hidden_states = torch.randn(
            16, 2, block.config.hidden_size, device="cuda", requires_grad=True
        )
        attention_mask = torch.ones((2, 1, 16, 16), dtype=torch.bool, device="cuda")
        output = block(hidden_states, attention_mask=attention_mask)

        assert output.shape == hidden_states.shape
        assert isinstance(block.layers[0], WideResidualMambaLayer)
        assert all(isinstance(layer, WideResidualTransformerLayer) for layer in block.layers[1:])
        assert all(
            layer.residual_stream_hidden_size == 3 * block.config.hidden_size
            for layer in block.layers
        )

        output.sum().backward()
        assert hidden_states.grad is not None
        assert block.residual_stream_readout.exit_map.logit.grad is not None

    @pytest.mark.parametrize(
        ("compute_symbol", "stack_spec", "compute_config"), TWO_STAGE_ATTENTION_CASES
    )
    def test_two_stage_attention_matches_atomic_forward_bitwise(
        self, compute_symbol, stack_spec, compute_config
    ):
        block = self.get_hybrid_block(
            compute_symbol,
            stack_spec=stack_spec,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            **compute_config,
        ).cuda()
        layer = block.layers[0]
        layer.train()
        assert layer.supports_two_stage_attention()

        hidden_states = torch.randn(16, 2, block.config.hidden_size, device="cuda")
        attention_mask = None
        if compute_symbol == Symbols.ATTENTION:
            attention_mask = torch.triu(
                torch.ones(1, 1, 16, 16, dtype=torch.bool, device="cuda"), diagonal=1
            )

        with torch.no_grad():
            model_parallel_cuda_manual_seed(123)
            atomic_output = layer(hidden_states, attention_mask=attention_mask)

            model_parallel_cuda_manual_seed(123)
            stage_one_state = layer.forward_pre_attn_and_core_attn(
                hidden_states, attention_mask=attention_mask, packed_sequence_cp_metadata=None
            )
            two_stage_output = layer.forward_post_core_attn(*stage_one_state)

        def assert_bitwise_equal(actual, expected):
            assert type(actual) is type(expected)
            if isinstance(actual, tuple):
                assert len(actual) == len(expected)
                for actual_item, expected_item in zip(actual, expected):
                    assert_bitwise_equal(actual_item, expected_item)
            elif actual is None:
                assert expected is None
            else:
                assert torch.equal(actual, expected)

        assert_bitwise_equal(two_stage_output, atomic_output)

    @pytest.mark.parametrize(
        ("compute_symbol", "stack_spec", "compute_config"), TWO_STAGE_ATTENTION_CASES
    )
    @pytest.mark.parametrize("parallel", [False, True], ids=["serial", "overlap"])
    def test_shortcut_pair_eager_forward_backward(
        self, monkeypatch, compute_symbol, stack_spec, compute_config, parallel
    ):
        block = self.get_hybrid_block(
            compute_symbol + Symbols.MOE,
            stack_spec=stack_spec,
            num_moe_experts=1,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="allgather",
            moe_shortcut_connection=True,
            moe_shortcut_post_norm=True,
            moe_shortcut_parallel=parallel,
            moe_shared_expert_intermediate_size=256,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            **compute_config,
        )

        assert len(block.layers) == 1
        assert block.num_layers_per_pipeline_rank == 2
        shortcut = block.layers[0]
        assert isinstance(shortcut, ShortcutMoEBlock)
        assert shortcut.overlap_mode is parallel
        assert isinstance(shortcut.moe_layer, TransformerLayer)
        state_keys = set(block.state_dict())
        assert any(key.startswith("layers.0.compute_layer.") for key in state_keys)
        assert any(key.startswith("layers.0.moe_layer.") for key in state_keys)
        assert any(key.startswith("layers.0.shortcut_pre_mlp_layernorm.") for key in state_keys)
        assert "layers.0.shortcut_post_norm.weight" in state_keys

        block = block.cuda()
        block.train()

        hidden_states = torch.randn(
            16, 2, block.config.hidden_size, device=torch.cuda.current_device(), requires_grad=True
        )
        attention_mask = None
        if compute_symbol == Symbols.ATTENTION:
            attention_mask = torch.triu(
                torch.ones(1, 1, 16, 16, dtype=torch.bool, device=hidden_states.device), diagonal=1
            )
            attn_layer = shortcut.compute_layer

            def fail_if_mlp_runs(*args, **kwargs):
                pytest.fail("attention shortcut output projection must not execute an MLP")

            monkeypatch.setattr(attn_layer, "_forward_mlp", fail_if_mlp_runs)

        output = block(hidden_states, attention_mask=attention_mask)
        output.float().square().mean().backward()

        assert output.shape == hidden_states.shape
        logical_norms = (
            shortcut.shortcut_pre_mlp_layernorm,
            shortcut.moe_layer.pre_mlp_layernorm,
            shortcut.shortcut_post_norm,
        )
        assert len({id(norm.weight) for norm in logical_norms}) == len(logical_norms)
        # This config leaves --normalization at its LayerNorm default.
        assert all(isinstance(norm, te.pytorch.LayerNorm) for norm in logical_norms)
        for norm in logical_norms:
            assert norm.weight.grad is not None
            assert torch.isfinite(norm.weight.grad).all()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()

    @pytest.mark.parametrize("compute_symbol", [Symbols.MAMBA, Symbols.ATTENTION])
    def test_wide_shortcut_replay_matches_eager_forward_backward(self, compute_symbol, monkeypatch):
        """A shortcut pair is one atomic physical unit for residual-stream replay."""

        common_config = dict(
            num_moe_experts=1,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="allgather",
            moe_shortcut_connection=True,
            moe_shortcut_parallel=False,
            moe_shortcut_post_norm=True,
            moe_shared_expert_intermediate_size=256,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp32_residual_connection=True,
            wide_residual=WideResidualConfig(num_streams=3),
        )
        torch.manual_seed(1234)
        reference = self.get_hybrid_block(
            compute_symbol + Symbols.MOE,
            stack_spec=wide_residual_hybrid_stack_spec,
            **common_config,
        ).cuda()
        torch.manual_seed(1234)
        recomputed = self.get_hybrid_block(
            compute_symbol + Symbols.MOE,
            stack_spec=wide_residual_hybrid_stack_spec,
            recompute_granularity="selective",
            recompute_modules=["residual_stream"],
            residual_stream_recompute_num_layers=1,
            **common_config,
        ).cuda()
        recomputed.load_state_dict(reference.state_dict())
        assert reference._residual_stream_atomic_layer_pairs == ((0, 1),)
        assert recomputed._residual_stream_atomic_layer_pairs == ((0, 1),)

        def fail_topology_scan():
            pytest.fail("Shortcut topology must not be rediscovered during forward or replay")

        monkeypatch.setattr(recomputed, "_shortcut_layer_pairs", fail_topology_scan)

        reference_input = torch.randn(
            128,
            2,
            reference.config.hidden_size,
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        recomputed_input = reference_input.detach().clone().requires_grad_(True)
        attention_mask = None
        if compute_symbol == Symbols.ATTENTION:
            attention_mask = torch.triu(
                torch.ones(1, 1, 128, 128, dtype=torch.bool, device="cuda"), diagonal=1
            )

        def run(block, hidden_states):
            block.train()
            model_parallel_cuda_manual_seed(4321)
            output = block(hidden_states, attention_mask=attention_mask)
            output.float().square().mean().backward()
            gradients = {
                name: parameter.grad.detach().clone()
                for name, parameter in block.named_parameters()
                if parameter.grad is not None
            }
            return output.detach(), gradients

        reference_output, reference_gradients = run(reference, reference_input)
        recomputed_output, recomputed_gradients = run(recomputed, recomputed_input)

        shortcut = recomputed.layers[0]
        compute_read = getattr(shortcut.compute_layer, "residual_read", None)
        if compute_read is None:
            compute_read = shortcut.compute_layer.residual_read_self_attn
        independent_reads = (
            shortcut.shortcut_residual_read,
            compute_read,
            shortcut.moe_layer.residual_read_mlp,
        )
        assert all(residual_read is not None for residual_read in independent_reads)
        assert len({id(read.read_map.logit) for read in independent_reads}) == 3
        for residual_read in independent_reads:
            gradient = residual_read.read_map.logit.grad
            assert gradient is not None
            assert torch.isfinite(gradient).all()

        torch.testing.assert_close(recomputed_output, reference_output)
        torch.testing.assert_close(recomputed_input.grad, reference_input.grad)
        assert recomputed_gradients.keys() == reference_gradients.keys()
        for name in reference_gradients:
            torch.testing.assert_close(recomputed_gradients[name], reference_gradients[name])

    def test_shortcut_pair_supports_a_residual_returning_pre_mlp_norm(self):
        """A fused residual pre-MLP norm spec is honoured, not rejected."""
        import copy

        from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider

        stack_spec = copy.deepcopy(hybrid_stack_spec)
        stack_spec.submodules.moe_layer.submodules.pre_mlp_layernorm = TESpecProvider().layer_norm(
            has_residual=True
        )
        block = self.get_hybrid_block(
            Symbols.MAMBA + Symbols.MOE,
            stack_spec=stack_spec,
            num_moe_experts=1,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="allgather",
            moe_shortcut_connection=True,
            moe_shortcut_post_norm=True,
            moe_shared_expert_intermediate_size=256,
            normalization="RMSNorm",
            fused_residual_rmsnorm=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            **_BF16,
        )
        shortcut = block.layers[0]
        assert isinstance(shortcut, ShortcutMoEBlock)

        # The MoE layer keeps the residual norm the spec asked for; the shortcut-owned norms,
        # which have no residual partner, drop that intent.
        assert shortcut.moe_layer.pre_mlp_layernorm.returns_residual
        assert not shortcut.shortcut_pre_mlp_layernorm.returns_residual
        assert not shortcut.shortcut_post_norm.returns_residual
        # Dropping residual intent must not drop --normalization RMSNorm.
        assert isinstance(shortcut.shortcut_pre_mlp_layernorm, te.pytorch.RMSNorm)
        assert isinstance(shortcut.shortcut_post_norm, te.pytorch.RMSNorm)

        block = block.cuda()
        block.train()
        hidden_states = torch.randn(
            16, 2, block.config.hidden_size, device=torch.cuda.current_device(), requires_grad=True
        )

        output = block(hidden_states, attention_mask=None)
        output.float().square().mean().backward()

        assert output.shape == hidden_states.shape
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()

    def test_hyper_connection_layer_wrappers(self):
        """mHC wraps each hybrid layer while preserving the layer type underneath."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        block = self.get_mamba_block(layer_pattern, enable_hyper_connections=True)
        layers = block.layers
        assert all(isinstance(layer, HyperConnectionHybridLayer) for layer in layers)
        assert isinstance(layers[0].inner_layer, MambaLayer)
        assert isinstance(layers[1].inner_layer, TransformerLayer)
        assert isinstance(layers[1].inner_layer.self_attention, SelfAttention)
        assert isinstance(layers[2].inner_layer, TransformerLayer)
        assert isinstance(layers[2].inner_layer.mlp, MLP)

    def test_hyper_connection_recompute_plan_for_hybrid_layers(self):
        """HybridStack creates per-layer mHC recompute managers when requested."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        layer_type_list = validate_segment_layers(layer_pattern)
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_type_list),
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
            recompute_granularity="selective",
            recompute_modules=["core_attn", "mhc"],
        )
        block = HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            layer_type_list=layer_type_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )

        managers, block_ends = block._build_mhc_recompute_layer_plan(use_mhc_recompute=True)
        assert len(managers) == len(block.layers)
        assert all(manager is not None for manager in managers)
        assert block_ends[-1] is True

    @pytest.mark.timeout(60)
    def test_hyper_connection_mhc_recompute_bitwise(self, monkeypatch):
        """mHC selective recompute is bitwise identical to the eager path."""
        # Checkpoint replay needs fresh Dynamo specializations for its grad modes.
        # A cache exhausted by earlier tests can change rounding on just one path.
        torch.compiler.reset()
        # mHC recompute keeps the Mamba mixer sequence-first (main #8696), while the eager path
        # may run it batch-first, which changes the in_proj reduction order. Pin both runs to
        # the sequence-first layout so the comparison isolates mHC recompute.
        monkeypatch.setattr(MambaMixer, "_use_batch_first_ssm", lambda self, inference_mode: False)
        seed = 123
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        layer_type_list = validate_segment_layers(layer_pattern)
        arch_kwargs = dict(
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
            add_bias_linear=False,
        )

        def build_block(**recompute_kwargs):
            model_parallel_cuda_manual_seed(seed)
            torch.manual_seed(seed)
            config = TransformerConfig(
                hidden_size=256,
                num_layers=len(layer_type_list),
                num_attention_heads=4,
                use_cpu_initialization=True,
                **arch_kwargs,
                **recompute_kwargs,
            )
            return HybridStack(
                config,
                self._non_fused_norm_submodules(),
                layer_type_list=layer_type_list,
                pp_layer_offset=0,
                pg_collection=self.get_pg_collection(),
            ).cuda()

        torch.manual_seed(seed)
        hidden_states = torch.randn(32, 2, 256, device="cuda")
        attention_mask = torch.ones((2, 1, 32, 32), dtype=bool, device="cuda")

        def run(block, inputs):
            block.train()
            output = block(inputs, attention_mask=attention_mask)
            output.float().sum().backward()
            grads = {
                name: param.grad.detach().float().cpu()
                for name, param in block.named_parameters()
                if param.grad is not None
            }
            return output.detach().float().cpu(), grads

        baseline = build_block()
        baseline_output, baseline_grads = run(
            baseline, hidden_states.detach().clone().requires_grad_()
        )
        del baseline
        torch.cuda.empty_cache()

        recomputed = build_block(recompute_granularity="selective", recompute_modules=["mhc"])
        attention_layer = recomputed.layers[1].inner_layer
        mlp_layer = recomputed.layers[2].inner_layer
        assert attention_layer.mhc_checkpoint_input_layernorm
        assert mlp_layer.mhc_checkpoint_pre_mlp_layernorm

        recomputed_output, recomputed_grads = run(
            recomputed, hidden_states.detach().clone().requires_grad_()
        )

        assert torch.equal(recomputed_output, baseline_output)
        assert set(recomputed_grads) == set(baseline_grads)
        for name, baseline_grad in baseline_grads.items():
            assert torch.equal(recomputed_grads[name], baseline_grad), name

        for checkpoint in (
            attention_layer.input_layernorm_checkpoint,
            mlp_layer.pre_mlp_norm_checkpoint,
        ):
            assert checkpoint in checkpoint.ckpt_manager.checkpoints
            region = checkpoint._current_region()
            assert region is None or not region.awaits_rebuild
            assert checkpoint.outputs is None

    @pytest.mark.timeout(60)
    def test_hyper_connection_mlp_fast_path_discards_layernorm_checkpoint(self):
        """The hybrid mHC MLP fast path releases selective layernorm activations."""
        layer_type_list = validate_segment_layers(Symbols.MLP)
        config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_type_list),
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
            recompute_granularity="selective",
            recompute_modules=["layernorm"],
        )
        block = HybridStack(
            config,
            self._non_fused_norm_submodules(),
            layer_type_list=layer_type_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        ).cuda()
        block.train()

        hidden_states = torch.randn(
            8, 2, block.config.hidden_size, device="cuda", requires_grad=True
        )
        output = block(hidden_states, attention_mask=None)

        layer = block.layers[0]
        assert isinstance(layer, HyperConnectionHybridLayer)
        inner_layer = layer.inner_layer
        assert inner_layer.recompute_pre_mlp_layernorm
        checkpoint = inner_layer.pre_mlp_norm_checkpoint
        assert checkpoint.ckpt_manager is None
        assert checkpoint.outputs is None
        region = checkpoint._current_region()
        assert region._output_aliases
        assert all(alias.untyped_storage().nbytes() == 0 for alias in region._output_aliases)

        output.sum().backward()
        assert not region.awaits_rebuild
        assert checkpoint.outputs is None

    def test_hyper_connection_gpu_forward(self):
        """mHC-enabled HybridStack expands internally and contracts back at the output."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP
        block = self.get_mamba_block(layer_pattern, enable_hyper_connections=True)
        block.cuda()
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, block.config.hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        )
        attention_mask = attention_mask.cuda()
        output = block(hidden_states, attention_mask=attention_mask)
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == block.config.hidden_size
        assert output.dtype == torch.float32

    def test_hyper_connection_gdn_gpu_forward(self):
        """mHC runs through GDN, attention, and Mamba hybrid layers."""
        layer_pattern = Symbols.GDN + Symbols.ATTENTION + Symbols.MAMBA
        layer_type_list = validate_segment_layers(layer_pattern)
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_type_list),
            num_attention_heads=4,
            use_cpu_initialization=True,
            activation_func=torch.nn.functional.silu,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
        )
        block = HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            layer_type_list=layer_type_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )
        block.cuda()
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, block.config.hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()
        output = block(hidden_states, attention_mask=attention_mask)
        assert output.shape == (sequence_length, micro_batch_size, block.config.hidden_size)

    def test_hyper_connection_dsa_layer_wrappers(self):
        """mHC wraps DeepSeek-style DSA and MLP split layers."""
        layer_pattern = Symbols.MAMBA + Symbols.DS_ATTENTION + Symbols.MLP
        block = self.get_dsa_hybrid_block(layer_pattern, enable_hyper_connections=True)
        layers = block.layers
        assert all(isinstance(layer, HyperConnectionHybridLayer) for layer in layers)
        assert isinstance(layers[0].inner_layer, MambaLayer)
        assert isinstance(layers[1].inner_layer, TransformerLayer)
        assert isinstance(layers[1].inner_layer.self_attention, AbsorbedMLASelfAttention)
        assert isinstance(layers[1].inner_layer.self_attention.core_attention, DSAttention)
        assert isinstance(layers[2].inner_layer, TransformerLayer)
        assert isinstance(layers[2].inner_layer.mlp, MLP)

    def test_hyper_connection_pipeline_boundary_shapes(self):
        """HybridStack keeps n-stream tensors between PP stages and contracts at the end."""
        layer_type_list = validate_segment_layers(Symbols.MAMBA)
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_type_list),
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=5,
        )
        modules = hybrid_stack_spec.submodules
        first_stage = HybridStack(
            transformer_config,
            modules,
            layer_type_list=layer_type_list,
            pp_layer_offset=0,
            post_process=False,
            pg_collection=self.get_pg_collection(),
        ).cuda()
        last_stage = HybridStack(
            transformer_config,
            modules,
            pre_process=False,
            layer_type_list=layer_type_list,
            pp_layer_offset=1,
            post_process=True,
            pg_collection=self.get_pg_collection(),
        ).cuda()

        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, transformer_config.hidden_size), device='cuda'
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device='cuda'
        )

        pp_hidden = first_stage(hidden_states, attention_mask=attention_mask)
        assert pp_hidden.shape == (
            sequence_length,
            micro_batch_size,
            transformer_config.hidden_size * transformer_config.num_residual_streams,
        )

        last_stage.set_input_tensor(pp_hidden.detach())
        output = last_stage(hidden_states, attention_mask=attention_mask)
        assert output.shape == (sequence_length, micro_batch_size, transformer_config.hidden_size)

    def test_group_layer_configs_build_flat_physical_layers(self):
        """Bracketed groups retain stage-local scheduling boundaries and global layer numbers."""
        layer_pattern = "M[M*]-"
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=_num_physical_layers(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
        )
        pattern = HybridLayerPattern.parse(layer_pattern)
        layer_config_list = pattern.layer_configs(transformer_config)
        block = HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            layer_config_list=layer_config_list,
            schedule_group_sizes=pattern.schedule_group_sizes,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )
        assert block.schedule_group_sizes == (1, 2, 1)
        assert block.layer_type_list == ['M', 'M', '*', '-']
        assert [type(layer) for layer in block.layers] == [
            MambaLayer,
            MambaLayer,
            TransformerLayer,
            MLPLayer,
        ]
        assert [layer.layer_number for layer in block.layers] == [1, 2, 3, 4]
        assert all(
            layer.config is layer_config
            for layer, layer_config in zip(block.layers, layer_config_list)
        )

    def test_group_layer_type_list_builds_flat_physical_layers(self):
        """The deprecated symbol constructor accepts the same schedule boundaries."""
        transformer_config = TransformerConfig(
            hidden_size=256, num_layers=3, num_attention_heads=4, use_cpu_initialization=True
        )
        with pytest.warns(DeprecationWarning, match=r"DEPRECATED\(layer_type_list\)"):
            block = HybridStack(
                transformer_config,
                hybrid_stack_spec.submodules,
                layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION, Symbols.MLP],
                schedule_group_sizes=(1, 2),
                pp_layer_offset=0,
                pg_collection=self.get_pg_collection(),
            )
        assert block.schedule_group_sizes == (1, 2)
        assert block.layer_type_list == ['M', '*', '-']
        assert [layer.layer_number for layer in block.layers] == [1, 2, 3]

    @pytest.mark.parametrize(
        ("layer_pattern", "schedule_group_sizes", "match"),
        [
            ("*-", (1,), "do not partition"),
            ("*-", (0, 2), "do not partition"),
            ("E*", (2,), "last"),
        ],
    )
    def test_invalid_schedule_groups_raise(self, layer_pattern, schedule_group_sizes, match):
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=2,
            num_attention_heads=4,
            num_moe_experts=2,
            use_cpu_initialization=True,
        )
        with pytest.raises(ValueError, match=match):
            HybridStack(
                transformer_config,
                hybrid_stack_spec.submodules,
                layer_config_list=validate_segment_layers(layer_pattern, transformer_config),
                schedule_group_sizes=schedule_group_sizes,
                pg_collection=self.get_pg_collection(),
            )

    @pytest.mark.parametrize("stack_spec", [hybrid_stack_spec, hybrid_inference_stack_spec])
    @pytest.mark.parametrize("grouped_pattern", ["[*-]", "M[*-]", "[M*-]", "[**-]"])
    @pytest.mark.parametrize("pp_layer_offset", [0, 3])
    def test_group_sharded_state_dict_keeps_ungrouped_keys(
        self, stack_spec, grouped_pattern, pp_layer_offset
    ):
        """Bracketed and unbracketed stacks publish the same physical checkpoint keys."""

        def sharded_keys(layer_pattern):
            transformer_config = TransformerConfig(
                hidden_size=256,
                num_layers=pp_layer_offset + _num_physical_layers(layer_pattern),
                num_attention_heads=4,
                use_cpu_initialization=True,
            )
            block = HybridStack(
                transformer_config,
                stack_spec.submodules,
                **_stack_layer_kwargs(layer_pattern, transformer_config),
                pp_layer_offset=pp_layer_offset,
                pg_collection=self.get_pg_collection(),
            )
            sharded_state_dict = block.sharded_state_dict(prefix="decoder.")
            return {value.key for value in sharded_state_dict.values() if hasattr(value, "key")}

        ungrouped_pattern = grouped_pattern.replace("[", "").replace("]", "")
        grouped_keys = sharded_keys(grouped_pattern)

        assert grouped_keys == sharded_keys(ungrouped_pattern)
        attention_idx = pp_layer_offset + ungrouped_pattern.index("*")
        mlp_idx = pp_layer_offset + ungrouped_pattern.index("-")
        assert f"decoder.layers.{attention_idx}.self_attention.linear_qkv.weight" in grouped_keys
        assert f"decoder.layers.{mlp_idx}.mlp.linear_fc1.weight" in grouped_keys
        assert "decoder.final_norm.weight" in grouped_keys

    @pytest.mark.parametrize("pp_layer_offset", [0, 5])
    def test_sharded_state_dict_keeps_historical_keys(self, pp_layer_offset):
        """Direct callers retain physical layer indices and the historical final norm key."""
        layer_pattern = "*-"
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=pp_layer_offset + _num_physical_layers(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
        )
        layer_config_list = validate_segment_layers(layer_pattern, transformer_config)
        block = HybridStack(
            transformer_config,
            hybrid_stack_spec.submodules,
            layer_config_list=layer_config_list,
            pp_layer_offset=pp_layer_offset,
            pg_collection=self.get_pg_collection(),
        )

        sharded_state_dict = block.sharded_state_dict(prefix="decoder.")
        sharded_keys = {value.key for value in sharded_state_dict.values() if hasattr(value, "key")}

        assert "decoder.final_norm.weight" in sharded_keys
        assert "decoder.final_layernorm.weight" not in sharded_keys
        assert f"decoder.layers.{pp_layer_offset}.self_attention.linear_qkv.weight" in sharded_keys
        assert f"decoder.layers.{pp_layer_offset + 1}.mlp.linear_fc1.weight" in sharded_keys

    def test_group_forward_matches_equivalent_flat_layers(self):
        """Brackets preserve state-dict keys and eager forward outputs."""
        flat_block = self.get_attention_mlp_block("*-")
        group_block = self.get_attention_mlp_block("[*-]")

        assert flat_block.schedule_group_sizes is None
        assert group_block.schedule_group_sizes == (2,)
        group_block.load_state_dict(flat_block.state_dict())

        flat_block.cuda().eval()
        group_block.cuda().eval()
        sequence_length = 16
        micro_batch_size = 2
        hidden_states = torch.randn(
            sequence_length, micro_batch_size, flat_block.config.hidden_size, device="cuda"
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
        )

        with torch.no_grad():
            flat_output = flat_block(hidden_states.clone(), attention_mask=attention_mask)
            group_output = group_block(hidden_states.clone(), attention_mask=attention_mask)

        torch.testing.assert_close(group_output, flat_output, rtol=0, atol=0)

    def test_group_overlap_callables_keep_ep_moe_split_visible(self):
        """EP-overlap scheduling still sees dispatch/experts/combine inside a group."""
        block = self.get_attention_moe_block("[*E]")
        # This builder-only test also inspects the work assigned to delayed-wgrad slots.
        for config in block.layer_config_list:
            config.delay_wgrad_compute = True

        forward_callables, bwd_dw_callable_map, is_moe, num_local_experts = (
            build_hybrid_stack_callables(block.layers, block.layer_config_list)
        )

        pre_dispatch, dispatch, experts, combine, mtp_post_process = forward_callables
        assert callable(pre_dispatch)
        assert callable(dispatch)
        assert callable(experts)
        assert callable(combine)
        assert mtp_post_process is None
        assert is_moe
        assert num_local_experts == 8
        assert "pre_dispatch_computation" in bwd_dw_callable_map
        assert "mlp" in bwd_dw_callable_map

    def test_invalid_layer_types_cause_failure(self):
        invalid_pattern_char = 'X'
        assert not layer_utils.is_valid_symbol(invalid_pattern_char)  # sanity check.
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP + invalid_pattern_char
        # validate_segment_layers() in hybrid_layer_allocation.py throws a ValueError.
        with pytest.raises(ValueError):
            block = self.get_hybrid_block(layer_pattern)

    def test_gdn_layer_types(self):
        """
        Make sure that G creates a TransformerLayer wrapping GatedDeltaNet,
        while * creates a TransformerLayer wrapping SelfAttention.
        """
        layer_pattern = Symbols.GDN + Symbols.ATTENTION + Symbols.MAMBA
        block = self.get_hybrid_block(layer_pattern)
        layers = block.layers
        assert isinstance(layers[0], TransformerLayer)
        assert isinstance(layers[0].self_attention, GatedDeltaNet)
        assert isinstance(layers[1], TransformerLayer)
        assert isinstance(layers[1].self_attention, SelfAttention)
        assert isinstance(layers[2], MambaLayer)

    @pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
    def test_kda_layer_type(self):
        """K builds a TransformerLayer wrapping KimiDeltaAttention."""
        block = self.get_hybrid_block(
            Symbols.KDA,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
        )
        assert isinstance(block.layers[0], TransformerLayer)
        assert isinstance(block.layers[0].self_attention, KimiDeltaAttention)

    def test_gdn_inference_spec(self):
        """The inference stack must materialize GDN rather than its IdentityOp default."""
        gdn_spec = hybrid_inference_stack_spec.submodules.gdn_layer
        assert gdn_spec.module is TransformerLayer
        assert gdn_spec.submodules.self_attention.module is GatedDeltaNet

    def test_gdn_gpu_forward(self):
        """Test GPU forward pass with GDN, attention, and Mamba layers."""
        layer_pattern = Symbols.GDN + Symbols.ATTENTION + Symbols.MAMBA
        transformer_config = TransformerConfig(
            hidden_size=256,
            num_layers=len(layer_pattern),
            num_attention_heads=4,
            use_cpu_initialization=True,
            activation_func=torch.nn.functional.silu,
        )
        layer_config_list = validate_segment_layers(layer_pattern, transformer_config)
        modules = hybrid_stack_spec.submodules
        block = HybridStack(
            transformer_config,
            modules,
            layer_config_list=layer_config_list,
            pp_layer_offset=0,
            pg_collection=self.get_pg_collection(),
        )
        block.cuda()
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, block.config.hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        )
        attention_mask = attention_mask.cuda()
        output = block(hidden_states, attention_mask=attention_mask)
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == block.config.hidden_size
        assert output.dtype == torch.float32

    def test_gdn2_layer_types(self, monkeypatch):
        """With the "gdn2" variant, 'G' builds GatedDeltaNet2 while '*' still wraps
        SelfAttention.

        `gdn_kernel_backend="torch"` selects GDN2's pure-torch kernel so this test also
        runs without flash-linear-attention; deterministic mode requires that backend,
        and the env var is Transformer Engine's requirement for deterministic mode.
        """
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        block = self.get_gdn2_hybrid_block(
            Symbols.GDN + Symbols.ATTENTION, deterministic_mode=True, gdn_kernel_backend="torch"
        )
        layers = block.layers
        assert isinstance(layers[0], TransformerLayer)
        assert isinstance(layers[0].self_attention, GatedDeltaNet2)
        assert isinstance(layers[1], TransformerLayer)
        assert isinstance(layers[1].self_attention, SelfAttention)

    def test_gdn2_without_spec_raises(self):
        """Requesting the gdn2 variant without the pre-built GDN2 layer spec errors out."""
        stack_spec = ModuleSpec(
            module=HybridStack,
            submodules=HybridStackSubmodules(gdn_layer=hybrid_stack_spec.submodules.gdn_layer),
        )
        with pytest.raises(ValueError, match="Tried to build a `gdn2_layer`"):
            self.get_gdn2_hybrid_block(Symbols.GDN, stack_spec=stack_spec)

    def test_dsa_layer_types(self):
        """D symbol creates a TransformerLayer with absorbed MLA and DSA core attention."""
        layer_pattern = Symbols.MAMBA + Symbols.DS_ATTENTION + Symbols.MAMBA
        block = self.get_dsa_hybrid_block(layer_pattern)
        layers = block.layers
        assert isinstance(layers[0], MambaLayer)
        assert isinstance(layers[1], TransformerLayer)
        assert isinstance(layers[1].self_attention, AbsorbedMLASelfAttention)
        assert isinstance(layers[1].self_attention.core_attention, DSAttention)
        assert isinstance(layers[2], MambaLayer)

    def test_mixed_attention_and_dsa_layer_types(self):
        """* and D in the same block fail."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.DS_ATTENTION + Symbols.MAMBA
        with pytest.raises(ValueError):
            block = self.get_dsa_hybrid_block(layer_pattern)

    def test_mla_layer_types(self):
        """+ builds standard MLA rather than DSA."""
        layer_pattern = Symbols.MAMBA + Symbols.MLA + Symbols.MAMBA
        block = self.get_mla_hybrid_block(layer_pattern)
        layers = block.layers
        assert isinstance(layers[0], MambaLayer)
        assert isinstance(layers[1], TransformerLayer)
        assert isinstance(layers[1].self_attention, MLASelfAttention)
        assert isinstance(layers[1].self_attention.core_attention, TEDotProductAttention)
        assert isinstance(layers[2], MambaLayer)

    def test_mixed_attention_and_mla_layer_types(self):
        """* and + in the same block fail."""
        layer_pattern = Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLA + Symbols.MAMBA
        with pytest.raises(ValueError):
            self.get_mla_hybrid_block(layer_pattern)


_HAVE_MAMBA_SSM = __import__("importlib").util.find_spec("mamba_ssm") is not None
requires_mamba_ssm = pytest.mark.skipif(
    not _HAVE_MAMBA_SSM, reason="mamba_ssm not installed in this environment"
)


@pytest.fixture
def disable_tf32():
    """Run a test with true fp32 GEMMs.

    NGC containers enable TF32 by default (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE), which quantizes
    GEMM inputs to 10 mantissa bits: two fp32 implementations that agree to one ulp then differ
    by ~1e-3 wherever a TF32 rounding flips, more than an fp32 parity tolerance can absorb.
    Restored by hand: the backend flags are properties, which monkeypatch cannot undo.
    """
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@pytest.mark.internal
class TestAttnResHybridBlock:
    """Attention residuals in hybrid stacks (AttnResHybridLayer + HybridStack).

    The wrapper is entry-type agnostic, so the always-on tests use pure
    transformer-entry patterns (runnable in containers without mamba_ssm);
    Mamba-entry variants are guarded by ``requires_mamba_ssm`` and run in the
    CI mamba bucket.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def get_pg_collection(self):
        return ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=[
                'tp',
                'pp',
                'embd',
                'cp',
                'dp_cp',
                'ep',
                'expt_tp',
                'expt_dp',
                'tp_ep',
                'tp_cp',
                'tp_dp_cp',
            ]
        )

    def _make_config(
        self, num_layers, block_layers=1, enable=True, eps=1e-6, attn_res_impl="eager", **kwargs
    ):
        attn_res_kwargs = (
            {
                "enable_attention_residuals": True,
                "attn_res_block_layers": block_layers,
                "attn_res_impl": attn_res_impl,
            }
            if enable
            else {}
        )
        return TransformerConfig(
            hidden_size=256,
            num_layers=num_layers,
            num_attention_heads=4,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            layernorm_epsilon=eps,
            **attn_res_kwargs,
            **kwargs,
        )

    def _make_stack(
        self, config, layer_type_list, pp_layer_offset=0, pre=True, post=True, submodules=None
    ):
        # ``layer_type_list`` is the legacy symbol list; HybridStack now takes per-layer
        # config copies, derived here from the same symbols and the stack-level config.
        return HybridStack(
            config,
            hybrid_stack_spec.submodules if submodules is None else submodules,
            layer_config_list=validate_segment_layers("".join(layer_type_list), config),
            pp_layer_offset=pp_layer_offset,
            pre_process=pre,
            post_process=post,
            pg_collection=self.get_pg_collection(),
        )

    def test_layer_wrappers_and_boundaries(self):
        from megatron.core.models.hybrid.hybrid_block import AttnResHybridLayer

        layer_type_list = validate_segment_layers(
            Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP
        )
        config = self._make_config(len(layer_type_list), block_layers=2)
        block = self._make_stack(config, layer_type_list)
        assert all(isinstance(layer, AttnResHybridLayer) for layer in block.layers)
        # k=2 entries per block: boundaries at entries 1 and 3.
        assert [layer.attn_res_is_block_start for layer in block.layers] == [
            True,
            False,
            True,
            False,
        ]
        assert [layer.attn_res_num_sources for layer in block.layers] == [1, 1, 2, 2]
        assert isinstance(block.final_attn_res, torch.nn.Module)

    @pytest.mark.parametrize("linear_cp_layout", ["contiguous", "zigzag", None])
    def test_dynamic_cp_rejects_runtime_layout_manager(self, linear_cp_layout):
        """AttnRes rejects the layout manager that dynamic CP builds per microbatch.

        The static CP group has size 1 here, so the static layout manager is never built and
        only the dynamic-CP guard can reject an explicit stack layout. Without an explicit
        linear_cp_layout the attention modules own the CP boundaries and the stack builds.
        """
        layer_type_list = validate_segment_layers(
            Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP
        )
        layout_kwargs = {} if linear_cp_layout is None else {"linear_cp_layout": linear_cp_layout}
        config = self._make_config(
            len(layer_type_list),
            block_layers=2,
            dynamic_context_parallel=True,
            calculate_per_token_loss=True,
            max_seqlen_per_dp_cp_rank=128,
            **layout_kwargs,
        )
        if linear_cp_layout is None:
            block = self._make_stack(config, layer_type_list)
            assert block._cp_layout_manager is None
        else:
            with pytest.raises(AssertionError, match="dynamic_context_parallel"):
                self._make_stack(config, layer_type_list)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_mtp_source_bridge_and_nested_partial_stack(self):
        """Outer source history is reused by every nested MTP hybrid entry."""
        from megatron.core.models.hybrid.hybrid_block import AttnResHybridLayer
        from megatron.core.transformer.attention_residual import (
            AttentionResidual,
            attn_res_final_num_sources,
        )

        main_types = validate_segment_layers(
            Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP
        )
        mtp_types = validate_segment_layers(Symbols.ATTENTION + Symbols.MLP)
        config = self._make_config(
            len(main_types), block_layers=2, is_hybrid_model=True, mtp_num_layers=2
        )
        outer = self._make_stack(config, main_types).cuda().train()
        nested = (
            HybridStack(
                config,
                hybrid_stack_spec.submodules,
                layer_config_list=validate_segment_layers("".join(mtp_types), config),
                pp_layer_offset=0,
                pre_process=True,
                post_layer_norm=False,
                post_process=True,
                pg_collection=self.get_pg_collection(),
                is_mtp_layer=True,
                mtp_layer_number=1,
            )
            .cuda()
            .train()
        )

        expected_sources = attn_res_final_num_sources(
            config.num_layers, config.attn_res_block_layers
        )
        assert expected_sources == 3
        assert not hasattr(nested, "final_attn_res")
        assert all(isinstance(layer, AttnResHybridLayer) for layer in nested.layers)
        assert all(not layer.attn_res_is_block_start for layer in nested.layers)
        assert all(layer.attn_res_num_sources == expected_sources for layer in nested.layers)

        sequence_length, micro_batch_size = 16, 2
        hidden_states = torch.randn(
            sequence_length, micro_batch_size, config.hidden_size, device="cuda", requires_grad=True
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
        )
        trunk_output, trunk_sources = outer(hidden_states, attention_mask=attention_mask)
        assert isinstance(trunk_sources, tuple)
        assert len(trunk_sources) == expected_sources

        mtp_partial = nested(
            trunk_output, attention_mask=attention_mask, attn_res_sources=trunk_sources
        )
        assert isinstance(mtp_partial, torch.Tensor)
        assert mtp_partial.shape == trunk_output.shape
        mtp_output = AttentionResidual(config).cuda()([*trunk_sources, mtp_partial])
        mtp_output.float().sum().backward()

        assert hidden_states.grad is not None
        for layer in nested.layers:
            assert layer.attn_res.pseudo_query.grad is not None

    @pytest.mark.parametrize(
        "layer_pattern",
        [
            Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION,
            pytest.param(Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP, marks=requires_mamba_ssm),
        ],
    )
    def test_gpu_forward(self, layer_pattern):
        layer_type_list = validate_segment_layers(layer_pattern)
        config = self._make_config(len(layer_type_list), block_layers=1)
        block = self._make_stack(config, layer_type_list).cuda()
        sequence_length, micro_batch_size = 32, 2
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, config.hidden_size), device='cuda'
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device='cuda'
        )
        output = block(hidden_states, attention_mask=attention_mask)
        assert output.shape == (sequence_length, micro_batch_size, config.hidden_size)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize(
        "attn_res_impl",
        [
            "eager",
            "compile",
            pytest.param(
                "fla",
                marks=pytest.mark.skipif(
                    _get_fla_fused_attnres() is None, reason="FLA fused AttnRes is not installed"
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "layer_pattern,offload_modules,model_kwargs",
        [
            pytest.param(
                Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP,
                ["attn_norm", "qkv_linear", "core_attn", "attn_proj", "mlp_norm"],
                {},
                id="dense-all",
            ),
            pytest.param(
                Symbols.ATTENTION + Symbols.MOE + Symbols.ATTENTION + Symbols.MOE,
                [
                    "attn_norm",
                    "qkv_linear",
                    "core_attn",
                    "attn_proj",
                    "mlp_norm",
                    "expert_fc1",
                    "moe_act",
                ],
                {
                    "bf16": True,
                    "params_dtype": torch.bfloat16,
                    "num_moe_experts": 4,
                    "moe_ffn_hidden_size": 512,
                    "moe_router_topk": 2,
                    "moe_router_load_balancing_type": "none",
                    "moe_grouped_gemm": True,
                    "gated_linear_unit": True,
                    "activation_func": torch.nn.functional.silu,
                    "add_bias_linear": False,
                },
                id="moe-all-non-fused",
            ),
        ],
    )
    @pytest.mark.parametrize("recompute_layernorm", [False, True])
    def test_activation_offloading_forward_backward(
        self,
        attn_res_impl,
        layer_pattern,
        offload_modules,
        model_kwargs,
        recompute_layernorm,
        monkeypatch,
    ):
        """Every applicable offload boundary preserves hybrid outputs and gradients."""
        # Megatron's offload hooks drive TE's V1 CPUOffloadEnabled flag; TE only
        # consults it under NVTE_CPU_OFFLOAD_V1 (enforced by the training
        # entrypoint, bypassed by direct TransformerConfig construction here).
        _enable_te_cpu_offload_v1(monkeypatch)
        layer_type_list = validate_segment_layers(layer_pattern)

        # core_attn offloading rejects Q/K/V that are still views of one fused QKV
        # buffer (the gathered copies would not match the packed layout fused attention
        # retains for backward). The hybrid attention entries apply no rotary embedding
        # here, so give them per-head Q/K norms, which hand core attention standalone
        # tensors, as the GPT offloading tests do.
        common_kwargs = dict(
            block_layers=2,
            attn_res_impl=attn_res_impl,
            recompute_granularity="selective" if recompute_layernorm else None,
            recompute_modules=["layernorm"] if recompute_layernorm else [],
            qk_layernorm=True,
            **model_kwargs,
        )
        baseline_config = self._make_config(len(layer_type_list), **common_kwargs)
        offload_config = self._make_config(
            len(layer_type_list),
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
            min_offloaded_tensor_size=1,
            **common_kwargs,
        )

        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        baseline = (
            self._make_stack(
                baseline_config,
                layer_type_list,
                submodules=TestHybridBlock._non_fused_norm_submodules(),
            )
            .cuda()
            .train()
        )
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        offloaded = (
            self._make_stack(
                offload_config,
                layer_type_list,
                submodules=TestHybridBlock._non_fused_norm_submodules(),
            )
            .cuda()
            .train()
        )
        offloaded.load_state_dict(baseline.state_dict())

        sequence_length, micro_batch_size = 32, 2
        torch.manual_seed(7)
        hidden_data = torch.randn(
            (sequence_length, micro_batch_size, baseline_config.hidden_size),
            device="cuda",
            dtype=baseline_config.params_dtype,
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
        )

        def init_offload_iteration():
            off_interface.reset()
            off_interface.init_chunk_handler(
                pp_rank=0,
                vp_size=None,
                vp_stage=None,
                min_offloaded_tensor_size=offload_config.min_offloaded_tensor_size,
                delta_offload_bytes_across_pp_ranks=(
                    offload_config.delta_offload_bytes_across_pp_ranks
                ),
                activation_offload_fraction=offload_config.activation_offload_fraction,
                max_inflight_offloads=offload_config.fine_grained_offloading_max_inflight_offloads,
            )

        def run_iteration(model, enable_offload):
            if enable_offload:
                init_offload_iteration()
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
            hidden_states = hidden_data.detach().clone().requires_grad_(True)
            output = model(hidden_states, attention_mask=attention_mask)
            output.float().sum().backward()
            torch.cuda.synchronize()
            grads = {
                name: param.grad.detach().float().cpu() if param.grad is not None else None
                for name, param in model.named_parameters()
            }
            return output.detach().float().cpu(), hidden_states.grad.detach().float().cpu(), grads

        # Shape-level record of what the qkv_linear group offloads during warm-up, taken
        # before bulk_offload_group replaces the group's tensors by CPU states.
        from megatron.core.pipeline_parallel import fine_grained_activation_offload as off_module

        qkv_linear_offloaded_shapes = set()
        real_bulk_offload_group = off_module.ChunkOffloadHandler.bulk_offload_group

        def spying_bulk_offload_group(handler, group_to_offload):
            if handler.is_warmup and group_to_offload._name == "qkv_linear":
                for tensor in group_to_offload._tensors.values():
                    if isinstance(tensor, torch.Tensor) and handler.tensor_need_offloading_checker(
                        tensor
                    ):
                        qkv_linear_offloaded_shapes.add(tuple(tensor.shape))
            return real_bulk_offload_group(handler, group_to_offload)

        monkeypatch.setattr(
            off_module.ChunkOffloadHandler, "bulk_offload_group", spying_bulk_offload_group
        )

        off_interface.reset_instance()
        try:
            # Warm up both paths, then finalize the offload manager's warmup bookkeeping.
            run_iteration(baseline, enable_offload=False)
            run_iteration(offloaded, enable_offload=True)
            off_interface.reset()

            manager = PipelineOffloadManager.get_instance()
            # The summary records GroupedMLP's expert_fc1 + moe_act pair under the
            # single "fused_group_mlp" group, so check the recorded group names.
            for module in _offload_summary_groups(offload_modules):
                if module == "qkv_linear" and recompute_layernorm:
                    # The QKV input is a CheckpointWithoutOutput tensor: the norm checkpoint
                    # owns its storage and regenerates it in backward, so its [s, b, h]
                    # shape must not be among the group's offloads. The group still
                    # offloads the Q/K norm inputs, so its byte count stays positive.
                    assert (
                        sequence_length,
                        micro_batch_size,
                        baseline_config.hidden_size,
                    ) not in qkv_linear_offloaded_shapes, (
                        f"qkv_linear offloaded the recompute-owned QKV input: "
                        f"{sorted(qkv_linear_offloaded_shapes)}"
                    )
                assert manager.offload_summary_bytes.get(module, 0) > 0, (
                    f"Expected {module} to offload at least one activation, got "
                    f"{manager.offload_summary_bytes.get(module, 0)} bytes"
                )

            baseline_output, baseline_input_grad, baseline_grads = run_iteration(
                baseline, enable_offload=False
            )
            offload_output, offload_input_grad, offload_grads = run_iteration(
                offloaded, enable_offload=True
            )

            torch.testing.assert_close(offload_output, baseline_output, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(
                offload_input_grad, baseline_input_grad, rtol=1e-4, atol=1e-4
            )
            assert set(offload_grads) == set(baseline_grads)
            for name, baseline_grad in baseline_grads.items():
                offload_grad = offload_grads[name]
                if baseline_grad is None or offload_grad is None:
                    assert baseline_grad is None and offload_grad is None, name
                    continue
                torch.testing.assert_close(
                    offload_grad,
                    baseline_grad,
                    rtol=1e-4,
                    atol=1e-4,
                    msg=lambda msg: f"{name}: {msg}",
                )
        finally:
            off_interface.reset_instance()

    @pytest.mark.skipif(
        not torch.cuda.is_available() or _get_fla_fused_attnres() is None,
        reason="AttnRes norm fusion runs on FLA's fused kernel",
    )
    @pytest.mark.parametrize(
        "layer_pattern,model_kwargs,fused_tolerance,standalone_mlp_norm",
        [
            pytest.param(
                Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP,
                {},
                1e-4,
                True,
                id="dense-fp32",
            ),
            # The dense MLP entries keep the TE LayerNormLinear fc1 (no standalone pre-MLP
            # norm, as in Kimi-K3's '-' entry): they must fall back to the unfused aggregation
            # while the attention entries fuse.
            pytest.param(
                Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP,
                {},
                1e-4,
                False,
                id="dense-fp32-fused-fc1",
            ),
            pytest.param(
                Symbols.ATTENTION + Symbols.MOE + Symbols.ATTENTION + Symbols.MOE,
                {
                    "bf16": True,
                    "params_dtype": torch.bfloat16,
                    "num_moe_experts": 4,
                    "moe_ffn_hidden_size": 512,
                    "moe_router_topk": 2,
                    "moe_router_load_balancing_type": "none",
                    "moe_grouped_gemm": True,
                    "gated_linear_unit": True,
                    "activation_func": torch.nn.functional.silu,
                    "add_bias_linear": False,
                },
                3e-2,
                True,
                id="moe-bf16",
            ),
        ],
    )
    def test_norm_fusion_and_recompute_match_unfused(
        self, layer_pattern, model_kwargs, fused_tolerance, standalone_mlp_norm, disable_tf32
    ):
        """attn_res_norm_fusion and 'attn_res' recompute against the unfused stack.

        The norm modules keep owning their weights, so all variants share the checkpoint
        layout and load each other's state dicts strictly. Recompute variants replay the same
        kernels and match tightly; the fused kernel skips the bf16 rounding of the mixed
        residual before the norm, so the fused/unfused comparison carries a dtype tolerance.
        Entries without a standalone pre-norm keep the unfused aggregation.
        """
        layer_type_list = validate_segment_layers(layer_pattern)
        submodules = TestHybridBlock._non_fused_norm_submodules()
        if not standalone_mlp_norm:
            submodules = deepcopy(hybrid_stack_spec.submodules)
            attention_submodules = submodules.attention_layer.submodules
            attention_submodules.input_layernorm = TENorm
            attention_submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear

        def make(**config_kwargs):
            config = self._make_config(
                len(layer_type_list),
                block_layers=2,
                attn_res_impl="fla",
                normalization="RMSNorm",
                **model_kwargs,
                **config_kwargs,
            )
            model_parallel_cuda_manual_seed(123)
            torch.manual_seed(123)
            stack = self._make_stack(config, layer_type_list, submodules=submodules)
            return config, stack.cuda().train()

        recompute_kwargs = dict(
            recompute_granularity="selective", recompute_modules=["layernorm", "attn_res"]
        )
        baseline_config, baseline = make()
        _, unfused_recompute = make(**recompute_kwargs)
        _, fused = make(attn_res_norm_fusion=True)
        _, fused_recompute = make(attn_res_norm_fusion=True, **recompute_kwargs)

        state = baseline.state_dict()
        for variant in (unfused_recompute, fused, fused_recompute):
            assert set(variant.state_dict().keys()) == set(state.keys())
            variant.load_state_dict(state)
        fused_entries = 0
        for layer in fused.layers:
            assert layer.attn_res_norm_fusion
            inner = layer.inner_layer
            norm = (
                inner.pre_mlp_layernorm
                if isinstance(inner.self_attention, IdentityOp)
                else inner.input_layernorm
            )
            # Fused exactly where the entry owns a standalone pre-norm; folded norms fall back.
            assert (layer.fused_norm is not None) == (not isinstance(norm, IdentityOp))
            fused_entries += layer.fused_norm is not None
            # The fused norm is the inner entry's own module, not a second registered child.
            assert "_fused_norm" not in dict(layer.named_modules())
        assert fused_entries == (len(fused.layers) if standalone_mlp_norm else 2)
        for layer in fused_recompute.layers:
            assert layer.attn_res.recompute

        sequence_length, micro_batch_size = 32, 2
        torch.manual_seed(7)
        hidden_data = torch.randn(
            (sequence_length, micro_batch_size, baseline_config.hidden_size),
            device="cuda",
            dtype=baseline_config.params_dtype,
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device="cuda"
        )

        def run_iteration(model):
            for param in model.parameters():
                param.grad = None
            hidden_states = hidden_data.detach().clone().requires_grad_(True)
            output = model(hidden_states, attention_mask=attention_mask)
            output.float().sum().backward()
            torch.cuda.synchronize()
            grads = {
                name: param.grad.detach().float().cpu() if param.grad is not None else None
                for name, param in model.named_parameters()
            }
            return output.detach().float().cpu(), hidden_states.grad.detach().float().cpu(), grads

        def assert_within(got, want, tolerance, name):
            # Absolute tolerance relative to the tensor's own scale: an elementwise rtol
            # alone fails on near-zero entries (a bf16 parameter gradient summed over
            # tokens has such entries), and a fixed atol does not transfer between
            # tensors whose magnitudes differ by orders of magnitude.
            scale = max(1.0, want.abs().max().item())
            torch.testing.assert_close(
                got, want, rtol=tolerance, atol=tolerance * scale, msg=lambda msg: f"{name}: {msg}"
            )

        def compare(got, want, tolerance):
            assert_within(got[0], want[0], tolerance, "output")
            assert_within(got[1], want[1], tolerance, "input gradient")
            assert set(got[2]) == set(want[2])
            for name, want_grad in want[2].items():
                got_grad = got[2][name]
                if want_grad is None or got_grad is None:
                    assert want_grad is None and got_grad is None, name
                    continue
                assert_within(got_grad, want_grad, tolerance, name)

        baseline_result = run_iteration(baseline)
        compare(run_iteration(unfused_recompute), baseline_result, 1e-4)
        fused_result = run_iteration(fused)
        compare(fused_result, baseline_result, fused_tolerance)
        compare(run_iteration(fused_recompute), fused_result, 1e-4)

    @pytest.mark.parametrize(
        "layer_pattern",
        [
            Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION + Symbols.MLP,
            pytest.param(
                Symbols.MAMBA + Symbols.ATTENTION + Symbols.MLP + Symbols.ATTENTION,
                marks=requires_mamba_ssm,
            ),
        ],
    )
    def test_init_equivalence_forward(self, layer_pattern):
        """Zero-init AttnRes hybrid stack matches the baseline at the first forward.

        Zero pseudo-queries make every aggregation the exact mean of the depth
        sources, which partition the baseline residual sum; all consumers are
        (scale-invariant up to eps) norms, and the wrapper's delta
        reconstruction is exact — so with a tiny eps the outputs must agree.
        """
        layer_type_list = validate_segment_layers(layer_pattern)

        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        baseline = self._make_stack(
            self._make_config(len(layer_type_list), enable=False, eps=1e-12), layer_type_list
        ).cuda()

        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        attnres = self._make_stack(
            self._make_config(len(layer_type_list), block_layers=1, eps=1e-12), layer_type_list
        ).cuda()

        # The wrapper nests inner-layer keys under `inner_layer.`; remap the
        # baseline state dict accordingly and copy the shared weights.
        remapped = {}
        for key, value in baseline.state_dict().items():
            if key.startswith("layers."):
                prefix, rest = key.split(".", 2)[0:2], key.split(".", 2)[2]
                remapped[f"{prefix[0]}.{prefix[1]}.inner_layer.{rest}"] = value
            else:
                remapped[key] = value
        missing, unexpected = attnres.load_state_dict(remapped, strict=False)
        assert not unexpected, unexpected
        assert missing and all("attn_res" in key for key in missing), missing

        sequence_length, micro_batch_size = 32, 2
        torch.manual_seed(7)
        hidden_states = torch.randn((sequence_length, micro_batch_size, 256), device='cuda')
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device='cuda'
        )

        with torch.no_grad():
            out_base = baseline(hidden_states.clone(), attention_mask=attention_mask)
            out_attn = attnres(hidden_states.clone(), attention_mask=attention_mask)

        torch.testing.assert_close(out_attn, out_base, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("block_layers", [1, 2])
    def test_pipeline_boundary_payload_shapes(self, block_layers):
        """Depth sources + partial cross PP boundaries as one seq-dim-concat payload."""
        from megatron.core.transformer.attention_residual import attn_res_num_payload_slices

        stage0_types = validate_segment_layers(Symbols.ATTENTION + Symbols.MLP)
        stage1_types = validate_segment_layers(Symbols.MLP + Symbols.ATTENTION)
        config = self._make_config(4, block_layers=block_layers)

        first_stage = self._make_stack(
            config, stage0_types, pp_layer_offset=0, pre=True, post=False
        ).cuda()
        last_stage = self._make_stack(
            config, stage1_types, pp_layer_offset=2, pre=False, post=True
        ).cuda()

        sequence_length, micro_batch_size = 32, 2
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, config.hidden_size), device='cuda'
        )
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool, device='cuda'
        )

        payload = first_stage(hidden_states, attention_mask=attention_mask)
        num_slices = attn_res_num_payload_slices(2, block_layers)
        assert payload.shape == (num_slices * sequence_length, micro_batch_size, config.hidden_size)

        last_stage.set_input_tensor(payload.detach())
        output = last_stage(hidden_states, attention_mask=attention_mask)
        assert output.shape == (sequence_length, micro_batch_size, config.hidden_size)
