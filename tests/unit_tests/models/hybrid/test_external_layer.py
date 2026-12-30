# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Config-only extension acceptance, using a layer that is not registered in Core."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from examples.custom_layer.example import GainLayer
from megatron.core import dist_checkpointing
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_allocation import (
    MTPSplit,
    PipelineSplit,
    clone_hybrid_layer_config_list,
    parse_hybrid_layer_config_list,
    validate_segment_layers,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.shortcut_block import plan_shortcut_blocks, shortcut_layer_paths
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig
from megatron.core.quantization.utils import get_quant_config_or_none
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.models.hybrid.external_layer import ExternalGainConfig, ExternalGainLayer
from tests.unit_tests.test_utilities import Utils, make_flops_test_layer


def _root_config(**overrides):
    fields = dict(
        num_layers=3,
        hidden_size=32,
        num_attention_heads=4,
        use_cpu_initialization=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        params_dtype=torch.float32,
    )
    fields.update(overrides)
    return TransformerConfig(**fields)


def _single_rank_groups():
    """Only group size is consulted by the CPU, unsharded construction path."""
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    return SimpleNamespace(tp=group, pp=group, cp=group, tp_cp=group, dp_cp=group)


@pytest.mark.parametrize(("tokens", "training_flops"), [(0, 0), (1, 48), (7, 432)])
def test_example_gain_counts_parameter_gradient_reduction(tokens, training_flops):
    layer = make_flops_test_layer(GainLayer, _root_config(hidden_size=16))
    stats = dict(total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=tokens**2)
    assert layer.estimate_flops(**stats) == tokens * 16
    assert layer.estimate_flops(**stats, include_backward=True) == training_flops


def test_builtin_estimate_flops_uses_built_projection_widths():
    config = _root_config(ffn_hidden_size=128)
    mlp = make_flops_test_layer(MLP, config, _fc1_dims=(32, 64), _fc2_dims=(64, 32))
    stats = dict(total_real_tokens_in_batch=7, seqlen_squared_sum_in_batch=49)
    assert mlp.estimate_flops(**stats) == 4 * 7 * 32 * 64
    with pytest.raises(TypeError):
        mlp.estimate_flops(config=config, **stats)


@pytest.mark.parametrize("wrap", [False, True])
def test_legacy_external_layer_reports_forward_flops(wrap):
    class LegacyGainLayer(MegatronModule):
        @classmethod
        def estimate_flops(cls, config, *, total_real_tokens_in_batch, seqlen_squared_sum_in_batch):
            return config.hidden_size * total_real_tokens_in_batch

    config = _root_config()
    layer = make_flops_test_layer(LegacyGainLayer, config)
    if wrap:
        layer = make_flops_test_layer(HyperConnectionHybridLayer, config, inner_layer=layer)
    stack = make_flops_test_layer(HybridStack, config, layers=torch.nn.ModuleList([layer]))
    stats = dict(total_real_tokens_in_batch=7, seqlen_squared_sum_in_batch=49)
    assert stack.estimate_flops(**stats, forward_grad_enabled=False) == 7 * config.hidden_size
    with pytest.raises(NotImplementedError, match="LegacyGainLayer.*include_backward"):
        stack.estimate_flops(**stats, include_backward=True, forward_grad_enabled=True)


def test_external_config_initializes_new_defaults_and_clones_mutable_fields():
    root = _root_config()
    root.normalized_extra = {"values": [7]}
    first = ExternalGainConfig.from_config(root)
    second = ExternalGainConfig.from_config(root)
    assert first.gain_init == 1.25
    assert first.notes == ["external"]
    assert first.notes is not second.notes
    assert first.normalized_extra == root.normalized_extra
    assert first.normalized_extra is not root.normalized_extra

    first.gain_init = 0.75
    clones = clone_hybrid_layer_config_list([first, first])
    assert all(type(config) is ExternalGainConfig for config in clones)
    assert clones[0] is not clones[1] and clones[0] is not first
    assert all(config.gain_init == 0.75 for config in clones)
    clones[0].notes.append("changed")
    clones[0].normalized_extra["values"].append(8)
    assert first.notes == clones[1].notes == ["external"]
    assert root.normalized_extra == first.normalized_extra == {"values": [7]}


@pytest.mark.parametrize("bad_type", [object(), torch.nn.Linear, "ExternalGainLayer"])
def test_external_config_rejects_invalid_layer_binding(bad_type):
    class InvalidGainConfig(ExternalGainConfig):
        layer_type: ClassVar[object] = bad_type

    with pytest.raises((TypeError, ValueError), match="layer_type"):
        parse_hybrid_layer_config_list([InvalidGainConfig.from_config(_root_config())])


def test_custom_layer_requires_forward_interface_at_dispatch():
    class LegacyLayer(MegatronModule):
        def __init__(self, config, *, pg_collection, layer_number, **kwargs):
            super().__init__(config)
            self.tp_group = pg_collection.tp
            self.layer_number = layer_number

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    class LegacyConfig(ExternalGainConfig):
        layer_type = LegacyLayer

    config = _root_config(num_layers=1)
    stack = HybridStack(
        config=config,
        submodules=HybridStackSubmodules(),
        layer_config_list=[LegacyConfig.from_config(config)],
        pg_collection=_single_rank_groups(),
        post_layer_norm=False,
    )
    with pytest.raises(TypeError, match="LegacyLayer must implement forward_interface"):
        stack(torch.randn(4, 1, config.hidden_size), attention_mask=None)


def test_external_config_parser_preserves_pipeline_and_mtp_identity():
    root = _root_config()
    custom = ExternalGainConfig.from_config(root)
    attention = AttentionLayerConfig.from_config(root)
    entries = [custom, PipelineSplit, attention, custom, MTPSplit, custom, MTPSplit, custom]
    parsed = parse_hybrid_layer_config_list(
        entries, expected_num_layers=3, expected_mtp_num_layers=2
    )
    assert parsed.main_layer_config_list == (custom, PipelineSplit, attention, custom)
    assert parsed.main_layer_config_list[0] is parsed.main_layer_config_list[-1]
    assert parsed.mtp_layer_config_list == (custom,)
    assert parsed.mtp_layer_config_list[0] is custom
    assert parsed.mtp_num_depths == 2


@pytest.mark.parametrize("shortcut", [False, True])
@pytest.mark.parametrize("with_layout_masks", [False, True])
def test_external_layer_cpu_stack_forward_backward_and_context(shortcut, with_layout_masks):
    root = _root_config(
        num_layers=2,
        moe_shortcut_connection=shortcut,
        num_moe_experts=2 if shortcut else None,
        moe_token_dispatcher_type="alltoall",
    )
    source = ExternalGainConfig.from_config(root)
    physical_configs = clone_hybrid_layer_config_list([source, source])
    groups = _single_rank_groups()
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=physical_configs,
        pg_collection=groups,
        pre_process=True,
        post_process=False,
        post_layer_norm=False,
        pp_layer_offset=4,
    )
    assert all(type(layer) is source.layer_type for layer in stack.layers)
    assert [layer.layer_number for layer in stack.layers] == [5, 6]
    assert stack.layers[0].config is physical_configs[0]
    assert stack.layers[1].config is physical_configs[1]
    assert stack.layers[0].gain is not stack.layers[1].gain

    hidden = torch.randn(4, 2, root.hidden_size, requires_grad=True)
    attention_mask = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    rotary = torch.randn(4, 1, 1, root.kv_channels)
    padding_mask = torch.zeros(2, 4, dtype=torch.bool)
    input_ids = torch.arange(4).expand(2, -1)
    output = stack(
        hidden,
        attention_mask=attention_mask,
        rotary_pos_emb=rotary,
        padding_mask=padding_mask,
        padding_mask_by_layout={"zigzag": padding_mask} if with_layout_masks else None,
        input_ids=input_ids,
    )
    torch.testing.assert_close(output, hidden * source.gain_init**2)
    if not with_layout_masks:
        assert stack.layers[0].last_forward_inputs is stack.layers[1].last_forward_inputs
    for layer in stack.layers:
        observed = layer.last_forward_inputs
        assert observed.cp_layout.padding_mask_by_layout is None
        assert observed.attention_mask is attention_mask
        assert observed.rotary.pos_emb is rotary
        assert observed.padding_mask is padding_mask
        assert observed.input_ids is input_ids
    output.square().mean().backward()
    assert hidden.grad is not None
    before = stack.layers[0].gain.detach().clone()
    optimizer = torch.optim.SGD(stack.parameters(), lr=0.1)
    optimizer.step()
    assert not torch.equal(stack.layers[0].gain, before)
    assert source.notes == ["external"]
    assert source.gain_init == 1.25


@pytest.mark.parametrize("layer_recipe", ["copied", "unset"])
@pytest.mark.parametrize("with_mhc", [False, True])
@pytest.mark.parametrize("target", ["registered", "unwrapped"])
def test_layer_construction_name_matches_registered_path(with_mhc, target, layer_recipe):
    """Per-module recipes resolve once at construction (storage) and again in finish_init().

    HybridModel.finish_init() looks modules up by their registered path in the model's recipe. mHC
    registers each layer under ``inner_layer``, so the stack must build the layer under that same
    path, and with the model's recipe even when the layer config carries none; otherwise a rule
    matches only one of the two lookups.
    """

    class RecipeProbe(torch.nn.Module):
        """Resolves its rule at construction and in finish_init(), as TE linears do."""

        def __init__(self, name, recipe) -> None:
            super().__init__()
            self.at_construction = get_quant_config_or_none(name, recipe)
            self.at_finish_init = None

        def finish_init(self, quant_config):
            self.at_finish_init = quant_config

    class ProbeLayer(ExternalGainLayer):
        def __init__(self, config, *, name=None, **kwargs) -> None:
            super().__init__(config, name=name, **kwargs)
            self.probe = RecipeProbe(name + ".probe", config.quant_recipe)

    class ProbeConfig(ExternalGainConfig):
        layer_type = ProbeLayer

    registered = "decoder.layers.1" + (".inner_layer" if with_mhc else "")
    pattern = registered if target == "registered" else "decoder.layers.1"
    recipe = RecipeConfig(
        matchers=[GlobMatcher(pattern=pattern + ".probe", config_key="target")],
        config_dict={"target": {}},
    )
    root = _root_config(
        num_layers=2,
        enable_mhc_connections=with_mhc,
        mhc_num_residual_streams=2,
        quant_recipe=recipe,
    )
    source = ProbeConfig.from_config(root)
    if layer_recipe == "unset":
        source.quant_recipe = None
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=clone_hybrid_layer_config_list([source, source]),
        pg_collection=_single_rank_groups(),
        post_layer_norm=False,
        name="decoder",
    )
    # The same lookup HybridModel.__init__ runs once the stack is attached as ``decoder``.
    for module_name, module in stack.named_modules(prefix="decoder"):
        if hasattr(module, "finish_init"):
            module.finish_init(get_quant_config_or_none(module_name, root.quant_recipe))

    probes = dict(stack.named_modules(prefix="decoder"))
    assert isinstance(probes[registered + ".probe"], RecipeProbe)
    for index, layer in enumerate(stack.layers):
        probe = (layer.inner_layer if with_mhc else layer).probe
        matched = index == 1 and (target == "registered" or not with_mhc)
        assert (probe.at_construction is not None) == matched
        assert (probe.at_finish_init is not None) == matched


@pytest.mark.parametrize(
    "pattern,expected",
    [
        # A layer after a shortcut pair moves down one index: physical 2 registers as layers.1.
        ("ME*", ["0.compute_layer", "0.moe_layer", "1"]),
        ("ME*E-", ["0.compute_layer", "0.moe_layer", "1.compute_layer", "1.moe_layer", "2"]),
        ("*-M", ["0", "1", "2"]),
    ],
)
def test_shortcut_layer_paths_follow_grouping(pattern, expected):
    """The stack builds each layer under the path shortcut grouping registers it at."""
    root = _root_config(num_layers=len(pattern), num_moe_experts=2)
    layer_configs = validate_segment_layers(pattern, root)
    assert shortcut_layer_paths(layer_configs) == expected
    blocks = plan_shortcut_blocks(layer_configs)
    assert [index for block in blocks for index in block] == list(range(len(pattern)))


def test_custom_layer_converts_token_inputs_and_restores_boundary(monkeypatch):
    """A custom layer sees its declared layout while HybridStack preserves token order."""
    root = _root_config(num_layers=1, global_cp_layout="contiguous")
    groups = _single_rank_groups()
    groups.cp = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(ExternalGainLayer, "cp_input_layout", "zigzag", raising=False)
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=[ExternalGainConfig.from_config(root)],
        pg_collection=groups,
        post_layer_norm=False,
    )
    layer = stack.layers[0]
    monkeypatch.setattr(
        "megatron.core.context_parallel.module.convert_cp_partition_mode",
        lambda x, seq_dim=0, **kwargs: x.flip(seq_dim),
    )
    observed = []
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_block.observe_layer_residuals",
        lambda module, residual, output: observed.append((residual, output)),
    )
    hidden = torch.randn(4, 1, root.hidden_size, requires_grad=True)
    ids = torch.arange(4).unsqueeze(0)
    mask = ids == 0
    output = stack(hidden, attention_mask=None, input_ids=ids, padding_mask=mask)
    inputs = layer.last_forward_inputs
    assert inputs.packed_seq_params.cp_partition_mode == "zigzag"
    torch.testing.assert_close(inputs.input_ids, ids.flip(1))
    torch.testing.assert_close(inputs.padding_mask, mask.flip(1))
    # Residual statistics compare the same tokens before and after the layer.
    torch.testing.assert_close(observed, [(hidden, output)])
    torch.testing.assert_close(output, hidden * layer.gain)
    output.sum().backward()
    torch.testing.assert_close(hidden.grad, layer.gain.expand_as(hidden))


def test_custom_layer_preserves_packing_and_forward_hooks():
    config = ExternalGainConfig.from_config(_root_config())
    layer = config.layer_type(config=config, pg_collection=_single_rank_groups(), layer_number=1)
    layer.register_forward_hook(lambda module, args, output: (output[0] * 2, output[1]))
    hidden = torch.randn(4, 1, config.hidden_size)
    inputs = AuxInputs(packed_seq_params=PackedSeqParams(qkv_format="thd"))
    output, _ = layer.forward_interface(hidden, inputs)
    assert layer.last_forward_inputs is inputs
    torch.testing.assert_close(output, hidden * config.gain_init * 2)


@pytest.mark.parametrize("full_recompute", [False, True])
def test_custom_forward_interface_eager_and_recompute(gpu_model_parallel, full_recompute):
    class TokenScaleLayer(ExternalGainLayer):
        def forward_interface(self, hidden_states, aux_inputs):
            return self(hidden_states, aux_inputs.input_ids), LayerAuxOutputs()

        def forward(self, hidden_states, token_ids):
            return hidden_states * token_ids.T.unsqueeze(-1) * self.gain

    class TokenScaleConfig(ExternalGainConfig):
        layer_type = TokenScaleLayer

    root = _root_config(num_layers=1)
    if full_recompute:
        root.recompute_granularity = "full"
        root.recompute_method = "uniform"
        root.recompute_num_layers = 1
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=[TokenScaleConfig.from_config(root)],
        pg_collection=gpu_model_parallel,
        post_layer_norm=False,
    ).cuda()
    hidden = torch.randn(4, 2, root.hidden_size, device="cuda", requires_grad=True)
    ids = torch.arange(8, device="cuda").reshape(2, 4)
    scale = ids.T.unsqueeze(-1) * stack.layers[0].config.gain_init
    output = stack(hidden, attention_mask=None, input_ids=ids)
    torch.testing.assert_close(output, hidden * scale)
    output.sum().backward()
    torch.testing.assert_close(hidden.grad, scale.expand_as(hidden))


@pytest.mark.parametrize("recompute", [False, True])
def test_external_stack_rejects_inference_before_execution(recompute):
    root = _root_config(num_layers=1)
    if recompute:
        root.recompute_granularity = "full"
        root.recompute_method = "uniform"
        root.recompute_num_layers = 1
    custom = ExternalGainConfig.from_config(root)
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=[custom],
        pg_collection=_single_rank_groups(),
        post_process=False,
        post_layer_norm=False,
    )
    with pytest.raises(ValueError, match="do not support inference contexts"):
        stack(torch.randn(4, 1, root.hidden_size), None, inference_context=object())
    assert stack.layers[0].last_forward_inputs is None


@pytest.mark.parametrize("tp_size,cp_size", [(2, 1), (1, 2), (2, 2)])
def test_external_layer_receives_parallel_process_groups(tp_size, cp_size):
    root = _root_config(
        num_layers=1, tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
    )
    config = ExternalGainConfig.from_config(root)
    # Constructor-only coverage: the custom layer receives the caller's parallel grid.
    groups = _single_rank_groups()
    groups.tp = SimpleNamespace(size=lambda: tp_size, rank=lambda: 0)
    groups.cp = SimpleNamespace(size=lambda: cp_size, rank=lambda: 0)
    groups.tp_cp = SimpleNamespace(size=lambda: tp_size * cp_size, rank=lambda: 0)
    stack = HybridStack(
        config=root,
        submodules=HybridStackSubmodules(),
        layer_config_list=[config],
        pg_collection=groups,
        post_process=False,
        post_layer_norm=False,
    )
    assert stack.layers[0].pg_collection is groups
    assert stack.layers[0].config is config
    assert stack.layers[0].tp_group is groups.tp


@pytest.fixture
def isolated_mhc_compilation():
    # Inherited Dynamo cache pressure can mix compiled and eager mHC arithmetic.
    # Match the existing mHC tests by isolating compilation before and after each case.
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def gpu_model_parallel():
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for a real HybridModel and distributed checkpoint")
    Utils.initialize_model_parallel(1, 1)
    # CPU-initialized weights must match across the checkpoint's data-parallel replicas.
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    yield ProcessGroupCollection.use_mpu_process_groups()
    Utils.destroy_model_parallel()


@pytest.fixture
def gpu_context_parallel():
    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("Requires CUDA and an even distributed world size for CP=2")
    Utils.initialize_model_parallel(context_parallel_size=2)
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    yield ProcessGroupCollection.use_mpu_process_groups()
    Utils.destroy_model_parallel()


@pytest.mark.usefixtures("isolated_mhc_compilation")
@pytest.mark.parametrize("boundary_layout", ["contiguous", "zigzag"])
@pytest.mark.parametrize("recompute_method", [None, "uniform", "block"])
@pytest.mark.parametrize("with_mhc", [False, True])
def test_external_layer_cp_token_ids_match_unsharded_reference(
    gpu_context_parallel, boundary_layout, recompute_method, with_mhc
):
    class TokenGainLayer(ExternalGainLayer):
        def forward(self, hidden_states, aux_inputs):
            input_ids = aux_inputs.input_ids
            assert input_ids is not None
            output, aux_outputs = super().forward(hidden_states, aux_inputs)
            token_scale = 1 + input_ids.transpose(0, 1).unsqueeze(-1).to(output.dtype) / 16
            return output * token_scale, aux_outputs

    class TokenGainConfig(ExternalGainConfig):
        layer_type = TokenGainLayer

    other_layout = "zigzag" if boundary_layout == "contiguous" else "contiguous"
    # Two layers consume converted IDs, then the last layer needs the original IDs.
    layouts = [other_layout, other_layout, boundary_layout]

    def make_stack(groups, method):
        options = {}
        if method is not None:
            options = dict(
                recompute_granularity="full", recompute_method=method, recompute_num_layers=2
            )
        root = _root_config(
            context_parallel_size=groups.cp.size(),
            linear_cp_layout=boundary_layout,
            enable_mhc_connections=with_mhc,
            mhc_num_residual_streams=2,
            mhc_sinkhorn_iterations=3,
            **options,
        )
        configs = [TokenGainConfig.from_config(root) for _ in layouts]
        for config, layout in zip(configs, layouts, strict=True):
            config.linear_attention_cp_layout = layout
        return HybridStack(
            config=root,
            submodules=HybridStackSubmodules(),
            layer_config_list=configs,
            pg_collection=groups,
            post_layer_norm=False,
        ).cuda()

    groups = gpu_context_parallel
    # TP=1 provides real singleton groups for an independent, unsharded reference.
    reference_groups = ProcessGroupCollection(
        tp=groups.tp, pp=groups.pp, cp=groups.tp, tp_cp=groups.tp
    )
    actual = make_stack(groups, recompute_method)
    reference = make_stack(reference_groups, None)
    reference.load_state_dict(actual.state_dict())

    def positions_for(layout):
        positions = torch.arange(8, device="cuda")
        if layout == "contiguous":
            return positions.chunk(2)[groups.cp.rank()]
        chunks = positions.chunk(4)
        return torch.cat((chunks[groups.cp.rank()], chunks[3 - groups.cp.rank()]))

    positions = positions_for(boundary_layout)
    token_ids = torch.arange(16, device="cuda").reshape(2, 8)
    hidden = torch.linspace(0.1, 1.0, 8 * 2 * actual.config.hidden_size, device="cuda")
    reference_input = hidden.reshape(8, 2, -1).requires_grad_()
    actual_input = reference_input.detach().index_select(0, positions).requires_grad_()
    expected = reference(reference_input, attention_mask=None, input_ids=token_ids)
    output = actual(
        actual_input, attention_mask=None, input_ids=token_ids.index_select(1, positions)
    )
    # Both ranks contribute to the same global mean loss as the unsharded reference.
    expected.square().mean().backward()
    (output.square().sum() / expected.numel()).backward()
    # Finish collectives before assertions so a failure cannot strand another rank.
    for parameter in actual.parameters():
        torch.distributed.all_reduce(parameter.grad, group=groups.cp)
    # mHC comparisons show sub-1e-3 numerical drift between CP and unsharded runs,
    # including near-zero parameter gradients. Keep non-mHC and token-ID checks strict.
    close_kwargs = {"rtol": 1e-3, "atol": 1e-3} if with_mhc else {}
    torch.testing.assert_close(output, expected.index_select(0, positions), **close_kwargs)
    torch.testing.assert_close(
        actual_input.grad, reference_input.grad.index_select(0, positions), **close_kwargs
    )
    for layer, layout in zip(actual.layers, layouts, strict=True):
        inner = layer.inner_layer if with_mhc else layer
        torch.testing.assert_close(
            inner.last_forward_inputs.input_ids, token_ids.index_select(1, positions_for(layout))
        )
    for name, parameter in actual.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(
            parameter.grad,
            reference.get_parameter(name).grad,
            msg=lambda message: f"{name}: {message}",
            **close_kwargs,
        )


@pytest.mark.usefixtures("isolated_mhc_compilation")
@pytest.mark.parametrize("recompute_mode", [None, "uniform", "block", "mhc"])
def test_external_layer_mhc_matches_eager(gpu_model_parallel, recompute_mode):
    def make_stack(mode):
        options = {}
        if mode == "mhc":
            options = dict(
                recompute_granularity="selective",
                recompute_modules=["mhc"],
                mhc_recompute_layer_num=2,
            )
        elif mode is not None:
            options = dict(
                recompute_granularity="full", recompute_method=mode, recompute_num_layers=1
            )
        root = _root_config(
            num_layers=2,
            enable_mhc_connections=True,
            mhc_num_residual_streams=2,
            mhc_sinkhorn_iterations=3,
            **options,
        )
        custom = ExternalGainConfig.from_config(root)
        return HybridStack(
            config=root,
            submodules=HybridStackSubmodules(),
            layer_config_list=clone_hybrid_layer_config_list([custom, custom]),
            pg_collection=gpu_model_parallel,
            post_layer_norm=False,
        ).cuda()

    eager = make_stack(None)
    actual = make_stack(recompute_mode)
    actual.load_state_dict(eager.state_dict())
    hidden = torch.randn(4, 2, eager.config.hidden_size, device="cuda")
    inputs = dict(
        attention_mask=torch.zeros(2, 1, 4, 4, device="cuda", dtype=torch.bool),
        rotary_pos_emb=torch.randn(4, 1, 1, eager.config.kv_channels, device="cuda"),
        packed_seq_params=PackedSeqParams(qkv_format="sbhd"),
        padding_mask=torch.zeros(2, 4, device="cuda", dtype=torch.bool),
        input_ids=torch.arange(8, device="cuda").reshape(2, 4),
    )
    seen_shapes = []
    for layer in actual.layers:
        assert isinstance(layer, HyperConnectionHybridLayer)
        layer.inner_layer.register_forward_pre_hook(
            lambda _layer, args: seen_shapes.append(args[0].shape)
        )

    eager_input = hidden.clone().requires_grad_()
    actual_input = hidden.clone().requires_grad_()
    expected = eager(eager_input, **inputs)
    output = actual(actual_input, **inputs)
    torch.testing.assert_close(output, expected)
    assert output.shape == hidden.shape
    expected.square().mean().backward()
    output.square().mean().backward()
    torch.testing.assert_close(actual_input.grad, eager_input.grad)
    assert seen_shapes and all(shape == hidden.shape for shape in seen_shapes)
    for layer in actual.layers:
        observed = layer.inner_layer.last_forward_inputs
        torch.testing.assert_close(observed.attention_mask, inputs["attention_mask"])
        torch.testing.assert_close(observed.rotary.pos_emb, inputs["rotary_pos_emb"])
        assert observed.packed_seq_params is inputs["packed_seq_params"]
        torch.testing.assert_close(observed.padding_mask, inputs["padding_mask"])
        torch.testing.assert_close(observed.input_ids, inputs["input_ids"])
        for parameter in (layer.inner_layer.gain, layer.hyper_connection.mapping_proj.weight):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
    for name, parameter in actual.named_parameters():
        torch.testing.assert_close(parameter.grad, eager.get_parameter(name).grad, msg=name)


@pytest.mark.usefixtures("isolated_mhc_compilation")
def test_external_transformer_subclass_mhc_calls_custom_forward(gpu_model_parallel):
    class CustomTransformerLayer(TransformerLayer):
        def __init__(self, config):
            MegatronModule.__init__(self, config)
            self.layer_number = 1
            self.self_attention = torch.nn.Identity()
            self.cross_attention = IdentityOp()
            self.mlp = IdentityOp()
            self.forward_calls = 0

        def forward(self, hidden_states, **_kwargs):
            self.forward_calls += 1
            return hidden_states * 1.25

        def _forward_self_attention_output_with_bias(self, **_kwargs):
            raise AssertionError("Custom TransformerLayer.forward must not be bypassed")

    class CustomTransformerConfig(ExternalGainConfig):
        layer_type = CustomTransformerLayer

    config = CustomTransformerConfig.from_config(
        _root_config(num_layers=1, enable_mhc_connections=True, mhc_num_residual_streams=2)
    )
    inner = CustomTransformerLayer(config)
    wrapper = HyperConnectionHybridLayer(config, inner).cuda()
    hidden = torch.randn(4, 2, config.hidden_size * 2, device="cuda", requires_grad=True)
    output, context = wrapper(hidden, attention_mask=None)
    assert inner.forward_calls == 1
    assert context is None
    assert output.shape == hidden.shape
    output.square().mean().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


def _gpu_model(groups, recompute_method=None, with_mtp=False):
    root = _root_config(attention_backend=AttnBackend.unfused)
    if with_mtp:
        root.mtp_num_layers = 2
    if recompute_method is not None:
        root.recompute_granularity = "full"
        root.recompute_method = recompute_method
        root.recompute_num_layers = 2
    custom = ExternalGainConfig.from_config(root)
    layers = [AttentionLayerConfig.from_config(root), custom, custom]
    if with_mtp:
        layers.extend([MTPSplit, custom, MTPSplit, custom])
    model = HybridModel(
        config=root,
        vocab_size=64,
        max_sequence_length=8,
        hybrid_layer_config_list=layers,
        position_embedding_type="rope",
        pg_collection=groups,
    ).cuda()
    return model, custom


def _gpu_loss(model):
    tokens = torch.arange(16, device="cuda", dtype=torch.long).reshape(2, 8)
    positions = torch.arange(8, device="cuda", dtype=torch.long).expand(2, -1)
    labels = (tokens + 1) % 64
    attention_mask = torch.triu(torch.ones(1, 1, 8, 8, device="cuda", dtype=torch.bool), 1)
    return model(tokens, positions, attention_mask, labels=labels).float().mean()


@pytest.mark.parametrize("recompute_method", ["uniform", "block"])
def test_external_layer_real_model_recompute_matches_eager(gpu_model_parallel, recompute_method):
    eager, source = _gpu_model(gpu_model_parallel)
    recomputed, _ = _gpu_model(gpu_model_parallel, recompute_method)
    recomputed.load_state_dict(eager.state_dict())
    eager_loss = _gpu_loss(eager)
    eager_loss.backward()
    recomputed_loss = _gpu_loss(recomputed)
    recomputed_loss.backward()
    torch.testing.assert_close(recomputed_loss, eager_loss)
    eager_params = dict(eager.named_parameters())
    recomputed_params = dict(recomputed.named_parameters())
    assert eager_params.keys() == recomputed_params.keys()
    for name, parameter in eager_params.items():
        assert parameter.grad is not None, name
        torch.testing.assert_close(recomputed_params[name].grad, parameter.grad)
    for layer in eager.decoder.layers[1:]:
        assert isinstance(layer, ExternalGainLayer)
        assert layer.config is not source
        assert layer.gain.grad.count_nonzero() > 0


def test_external_layer_real_model_mtp_clones_and_backward(gpu_model_parallel):
    model, source = _gpu_model(gpu_model_parallel, with_mtp=True)
    mtp_layers = [layer for layer in model.mtp.modules() if isinstance(layer, ExternalGainLayer)]
    assert len(mtp_layers) == 2
    all_custom_layers = [*model.decoder.layers[1:], *mtp_layers]
    assert len({id(layer.config) for layer in all_custom_layers}) == 4
    assert len({id(layer.gain) for layer in all_custom_layers}) == 4
    assert all(layer.config is not source for layer in all_custom_layers)
    assert all(layer.is_mtp_layer for layer in mtp_layers)
    _gpu_loss(model).backward()
    for layer in all_custom_layers:
        assert layer.gain.grad is not None
        assert layer.gain.grad.count_nonzero() > 0
        assert torch.isfinite(layer.gain.grad).all()
    mtp_layers[0].config.notes.append("physical MTP layer")
    assert source.notes == ["external"]
    assert mtp_layers[1].config.notes == ["external"]


def test_external_layer_real_model_checkpoint_resume(gpu_model_parallel, tmp_path_dist_ckpt):
    model, source = _gpu_model(gpu_model_parallel)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def step(current, current_optimizer):
        current_optimizer.zero_grad()
        loss = _gpu_loss(current)
        loss.backward()
        current_optimizer.step()
        return loss.detach()

    step(model, optimizer)
    metadata = {"dp_cp_group": gpu_model_parallel.dp_cp}
    with TempNamedDir(tmp_path_dist_ckpt / "external_hybrid_layer") as checkpoint_dir:
        dist_checkpointing.save(
            {
                "model": model.sharded_state_dict(metadata=metadata),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_dir,
        )
        resumed, _ = _gpu_model(gpu_model_parallel)
        resumed_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.01, momentum=0.9)
        restored = dist_checkpointing.load(
            {"model": resumed.sharded_state_dict(metadata=metadata)}, checkpoint_dir
        )
        resumed.load_state_dict(restored["model"])
        resumed_optimizer.load_state_dict(restored["optimizer"])
        torch.testing.assert_close(step(resumed, resumed_optimizer), step(model, optimizer))
        for original, recovered in zip(model.parameters(), resumed.parameters(), strict=True):
            torch.testing.assert_close(recovered, original)
    assert source.notes == ["external"]
