# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
import functools
import os
from datetime import timedelta
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformer_engine.pytorch.fp8 import check_fp8_support

from megatron.core import parallel_state
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
from megatron.core.inference.contexts import BaseInferenceContext, StaticInferenceContext
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.hybrid.hybrid_block import (
    HybridStack,
    HybridStackSubmodules,
    HyperConnectionHybridLayer,
)
from megatron.core.models.hybrid.hybrid_layer_allocation import MTPSplit, Symbols
from megatron.core.models.hybrid.hybrid_layer_specs import (
    gated_delta_product_stack_spec,
    hybrid_inference_stack_spec,
    hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel, _hybrid_logging_pg_kwargs
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.ssm.mlp_layer_config import MLPLayerConfig
from megatron.core.tensor_observation import capture_tensor_observations
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant.dsa_layer_config import DSALayerConfig
from megatron.core.transformer.experimental_attention_variant.dsv4_layer_config import (
    CSALayerConfig,
)
from megatron.core.transformer.mla_layer_config import MLALayerConfig
from megatron.core.transformer.module import Float16Module, MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import divide, is_fa_min_version, is_torch_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_utilities import Utils

try:
    from fast_hadamard_transform import hadamard_transform as _hadamard_transform

    _HAVE_HADAMARD = True
except ImportError:
    _HAVE_HADAMARD = False
    _hadamard_transform = None


def _mock_hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Identity-with-scale stand-in for `fast_hadamard_transform.hadamard_transform`.

    Mirrors the helper in `tests/unit_tests/transformer/experimental_attention_variant/
    test_attention_variant_dsa.py` so that DSA forward tests run in containers that
    don't ship the upstream library.
    """
    return x * scale


def _is_dataclass_instance(value):
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def _assert_equal_with_partial_contents(left, right, path="root"):
    """Assert recursive equality while comparing `partial` objects structurally."""
    if isinstance(left, functools.partial) or isinstance(right, functools.partial):
        assert isinstance(left, functools.partial), f"{path}: left is not `partial`"
        assert isinstance(right, functools.partial), f"{path}: right is not `partial`"
        _assert_equal_with_partial_contents(left.func, right.func, f"{path}.func")
        _assert_equal_with_partial_contents(left.args, right.args, f"{path}.args")
        _assert_equal_with_partial_contents(
            left.keywords or {}, right.keywords or {}, f"{path}.keywords"
        )
        return

    if _is_dataclass_instance(left) or _is_dataclass_instance(right):
        assert _is_dataclass_instance(left), f"{path}: left is not a dataclass"
        assert _is_dataclass_instance(right), f"{path}: right is not a dataclass"
        assert type(left) is type(right), f"{path}: dataclass types differ"
        for field in dataclasses.fields(left):
            if field.compare:
                _assert_equal_with_partial_contents(
                    getattr(left, field.name), getattr(right, field.name), f"{path}.{field.name}"
                )
        return

    if isinstance(left, dict) or isinstance(right, dict):
        assert isinstance(left, dict), f"{path}: left is not a dict"
        assert isinstance(right, dict), f"{path}: right is not a dict"
        assert left.keys() == right.keys(), f"{path}: dict keys differ"
        for key in left:
            _assert_equal_with_partial_contents(left[key], right[key], f"{path}[{key!r}]")
        return

    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        assert type(left) is type(right), f"{path}: sequence types differ"
        assert len(left) == len(right), f"{path}: sequence lengths differ"
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _assert_equal_with_partial_contents(left_item, right_item, f"{path}[{index}]")
        return

    assert left == right, f"{path}: values differ"


class _DummyHybridLayer(MegatronModule):
    """Minimal same-shape layer used to test HybridModel/mHC plumbing."""

    supports_strict_runtime_validation = True

    def __init__(self, config: TransformerConfig, layer_number: int, **_kwargs):
        super().__init__(config=config)
        self.layer_number = layer_number
        self.proj = torch.nn.Linear(
            config.hidden_size, config.hidden_size, bias=False, dtype=config.params_dtype
        )
        self.seen_hidden_shapes = []
        self.seen_strict_runtime_validation = []

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        inference_context=None,
        packed_seq_params=None,
        **_kwargs,
    ):
        self.seen_hidden_shapes.append(tuple(hidden_states.shape))
        if "strict_runtime_validation" in _kwargs:
            self.seen_strict_runtime_validation.append(_kwargs["strict_runtime_validation"])

        return hidden_states + 0.125 * self.proj(hidden_states)


def _get_dummy_hybrid_stack_spec() -> ModuleSpec:
    """Build a HybridStack spec whose layer symbols all resolve to dummy layers."""
    dummy_layer_spec = ModuleSpec(module=_DummyHybridLayer)
    return ModuleSpec(
        module=HybridStack,
        params={"post_layer_norm": False},
        submodules=HybridStackSubmodules(
            mamba_layer=dummy_layer_spec,
            gdn_layer=dummy_layer_spec,
            kda_layer=dummy_layer_spec,
            attention_layer=dummy_layer_spec,
            dsa_layer=dummy_layer_spec,
            mlp_layer=dummy_layer_spec,
            moe_layer=dummy_layer_spec,
        ),
    )


def test_hybrid_logging_process_groups_are_paired():
    tp_group = object()
    dp_cp_group = object()

    assert _hybrid_logging_pg_kwargs(SimpleNamespace()) == {}
    assert _hybrid_logging_pg_kwargs(SimpleNamespace(tp=tp_group, dp_cp=dp_cp_group)) == {
        'tp_group': tp_group,
        'dp_cp_group': dp_cp_group,
    }

    with pytest.raises(ValueError, match="tp.*dp_cp"):
        _hybrid_logging_pg_kwargs(SimpleNamespace(tp=tp_group))
    with pytest.raises(ValueError, match="tp.*dp_cp"):
        _hybrid_logging_pg_kwargs(SimpleNamespace(dp_cp=dp_cp_group))
    with pytest.raises(ValueError, match="tp.*dp_cp"):
        _hybrid_logging_pg_kwargs(SimpleNamespace(tp=tp_group, dp_cp=None))
    with pytest.raises(ValueError, match="tp.*dp_cp"):
        _hybrid_logging_pg_kwargs(SimpleNamespace(tp=None, dp_cp=dp_cp_group))


def test_hybrid_model_constructor_with_mrope():
    Utils.initialize_model_parallel(1, 1)
    try:
        # use_cpu_initialization keeps the embedding off the CUDA RNG tracker; it
        # does not make this a GPU-free test, because MultimodalRotaryEmbedding
        # builds inv_freq on the current CUDA device regardless of the flag.
        model_config = TransformerConfig(
            num_layers=2,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mrope_section=[2, 3, 3],
            mrope_interleaved=True,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="*-",
            position_embedding_type="mrope",
            rotary_percent=0.25,
        )

        assert isinstance(model.rotary_pos_emb, MultimodalRotaryEmbedding)
        assert model.mrope_section == [2, 3, 3]
    finally:
        Utils.destroy_model_parallel()


def test_hybrid_model_mrope_uses_injected_cp_group():
    """The injected CP group must reach MRoPE, not the parallel_state global."""
    from megatron.core.process_groups_config import ProcessGroupCollection

    Utils.initialize_model_parallel(1, 1)
    try:
        # A distinct group object over the same ranks: if the mrope branch falls
        # back to parallel_state, the identity assertion below fails.
        custom_cp_group = torch.distributed.new_group(
            ranks=list(range(torch.distributed.get_world_size()))
        )
        assert custom_cp_group is not parallel_state.get_context_parallel_group()

        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pg_collection.cp = custom_cp_group

        model_config = TransformerConfig(
            num_layers=2,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mrope_section=[2, 3, 3],
            mrope_interleaved=True,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="*-",
            position_embedding_type="mrope",
            rotary_percent=0.25,
            pg_collection=pg_collection,
        )

        assert model.rotary_pos_emb.cp_group is custom_cp_group
    finally:
        Utils.destroy_model_parallel()


def test_mrope_stored_cp_group_drives_unpacked_slicing():
    """HybridModel.forward passes cp_group=None on the unpacked path, so the
    group stored at construction time is the one that slices the frequencies."""

    class _StubCPGroup:
        def size(self):
            return 2

    stub_cp_group = _StubCPGroup()
    rotary = MultimodalRotaryEmbedding(
        kv_channels=32, rotary_percent=0.25, interleaved_mrope=True, cp_group=stub_cp_group
    )
    position_ids = torch.arange(4, device=torch.cuda.current_device()).repeat(3, 1, 1)
    seen = {}

    def fake_slice(tensor, seq_dim, cp_group):
        seen['cp_group'] = cp_group
        return tensor

    with patch(
        'megatron.core.models.common.embeddings.rotary_pos_embedding.'
        'get_pos_emb_on_this_cp_rank',
        fake_slice,
    ):
        rotary(position_ids, mrope_section=[1, 1, 2])

    assert seen['cp_group'] is stub_cp_group


@pytest.fixture
def config_list_model_boundary(monkeypatch):
    """Exercise model-owned config setup without allocating modules or process groups."""

    class AllocationReached(Exception):
        pass

    def init_language_module(model, config, pg_collection=None):
        torch.nn.Module.__init__(model)
        model.config = config
        model.pg_collection = SimpleNamespace(pp=None)

    def allocation_reached(*args, **kwargs):
        raise AllocationReached()

    monkeypatch.setattr(LanguageModule, "__init__", init_language_module)
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_layer_allocation.select_pipeline_segment_from_config_list",
        allocation_reached,
    )

    def build(config, layer_configs, position_embedding_type="rope"):
        with pytest.raises(AllocationReached):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=16,
                max_sequence_length=4,
                hybrid_layer_config_list=layer_configs,
                position_embedding_type=position_embedding_type,
            )

    return build


@pytest.fixture
def config_list_root():
    return TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=4, use_cpu_initialization=True
    )


@pytest.mark.parametrize("position_embedding_type", ["rope", "yarn"])
@pytest.mark.parametrize("in_mtp", [False, True])
def test_config_list_rejects_shared_rotary_width_mismatch(
    config_list_model_boundary, config_list_root, position_embedding_type, in_mtp
):
    attention = AttentionLayerConfig.from_config(config_list_root)
    attention.kv_channels = 128
    layers = (
        [MLPLayerConfig.from_config(config_list_root), MTPSplit, attention]
        if in_mtp
        else [attention]
    )
    with pytest.raises(ValueError, match="kv_channels"):
        config_list_model_boundary(config_list_root, layers, position_embedding_type)
    assert config_list_root.kv_channels == 32
    assert attention.kv_channels == 128


@pytest.mark.parametrize(
    "layer_type,kv_channels,position_embedding_type",
    [
        (AttentionLayerConfig, 32, "rope"),
        (AttentionLayerConfig, 128, "none"),
        (MLALayerConfig, 128, "rope"),
    ],
)
def test_config_list_accepts_supported_rotary_layouts(
    config_list_model_boundary, config_list_root, layer_type, kv_channels, position_embedding_type
):
    layer_config = layer_type.from_config(config_list_root)
    layer_config.kv_channels = kv_channels
    config_list_model_boundary(config_list_root, [layer_config], position_embedding_type)


@pytest.mark.parametrize("layer_type", [DSALayerConfig, CSALayerConfig])
@pytest.mark.parametrize("in_mtp", [False, True])
def test_config_list_registers_indexer_loss_scaling(
    monkeypatch, config_list_model_boundary, config_list_root, layer_type, in_mtp
):
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )
    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    layer_config = layer_type.from_config(config_list_root)
    layer_config.dsa_indexer_loss_coeff = 1.0
    if layer_type is CSALayerConfig:
        layer_config.compress_ratio = 4
    layers = (
        [MLPLayerConfig.from_config(config_list_root), MTPSplit, layer_config]
        if in_mtp
        else [layer_config]
    )
    config_list_model_boundary(config_list_root, layers)
    assert config_list_root.experimental_attention_variant is None
    assert layer_config.experimental_attention_variant_loss_scale_func is None
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
    monkeypatch.setattr(MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))
    indexer_parameter = torch.tensor(2.0, requires_grad=True)
    output = DSAIndexerLossAutoScaler.apply(
        torch.tensor(1.0, requires_grad=True), indexer_parameter.square()
    )
    loss, _ = forward_step_calc_loss(
        model=None,
        output_tensor=output,
        loss_func=lambda value: (value.clone(), {}),
        config=config_list_root,
        vp_stage=None,
        collect_non_loss_data=False,
        num_microbatches=8,
        forward_data_store=[],
        cp_group_size=1,
        is_last_stage=True,
    )
    loss.backward()
    torch.testing.assert_close(indexer_parameter.grad, torch.tensor(0.5))


def test_config_list_preserves_explicit_indexer_scale_hook(
    config_list_model_boundary, config_list_root
):
    def hook(scale):
        pass

    layer_config = DSALayerConfig.from_config(config_list_root)
    config_list_root.experimental_attention_variant_loss_scale_func = hook
    config_list_model_boundary(config_list_root, [layer_config])
    assert config_list_root.experimental_attention_variant_loss_scale_func is hook
    assert layer_config.experimental_attention_variant_loss_scale_func is None


@pytest.mark.skipif(
    not is_torch_min_version("2.4.0"),
    reason="torch.distributed.init_device_mesh requires torch >= 2.4.0",
)
@pytest.mark.parametrize("tp_size,cp_size,pp_size", [(2, 1, 4), (1, 1, 8), (8, 1, 1)])
def test_hybrid_model_with_custom_process_groups(tmp_path, tp_size, cp_size, pp_size):
    """Test HybridModel with custom process groups."""
    if Utils.world_size != 8:
        pytest.skip(f"requires 8 ranks, got {Utils.world_size}")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        pipeline_model_parallel_size=pp_size,
    )

    try:
        # Create device mesh for custom process groups
        assert torch.distributed.get_world_size() == 8, "Test requires 8 GPUs"

        # Initialize torch.distributed if not already initialized
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')

        dp_size = 1

        # Create HyperCommGrid with dimensions tp, cp, pp, dp.
        grid = HyperCommGrid([tp_size, cp_size, pp_size, dp_size], ["tp", "cp", "pp", "dp"])

        pp_group = grid.create_pg("pp")
        cp_group = grid.create_pg("cp")
        tp_group = grid.create_pg("tp")
        dp_cp_group = grid.create_pg(["cp", "dp"])
        # Every world rank must create all embedding groups in the same order.
        embd_rank_groups = [
            parallel_state.default_embedding_ranks(pp_ranks)
            for pp_ranks in grid.get_rank_enum("pp")
        ]
        embd_group, _ = torch.distributed.new_subgroups_by_enumeration(
            embd_rank_groups, timeout=timedelta(minutes=30)
        )
        if embd_group == torch.distributed.GroupMember.NON_GROUP_MEMBER:
            embd_group = None

        # Create model with custom process groups
        from megatron.core.process_groups_config import ProcessGroupCollection

        pg_collection = ProcessGroupCollection(
            tp=tp_group, cp=cp_group, pp=pp_group, embd=embd_group, dp_cp=dp_cp_group
        )

        # Build pattern with '|' pipeline stage separators: 2 layers per PP stage
        hybrid_layer_pattern = "|".join(["*-"] * pp_size)

        # Configure model with appropriate sizes for parallelism
        model_config = TransformerConfig(
            num_layers=2 * pp_size,  # Scale layers with PP size
            hidden_size=256 * tp_size,
            num_attention_heads=4 * tp_size,  # Scale heads with TP size
            use_cpu_initialization=True,
            tensor_model_parallel_size=tp_size,
            context_parallel_size=cp_size,
            pipeline_model_parallel_size=pp_size,
            pipeline_dtype=torch.bfloat16,
        )

        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=128,
            max_sequence_length=4,
            hybrid_layer_pattern=hybrid_layer_pattern,
            pg_collection=pg_collection,
        )

        # Basic forward test
        micro_batch_size = 2
        sequence_length = model.max_sequence_length

        model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == divide(model.vocab_size, tp_size)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    get_device_arch_version() != 10,
    reason="fused linear cross-entropy requires GPU architecture 10",
)
def test_hybrid_fused_linear_cross_entropy_matches_plain_loss_under_mup():
    """``--cross-entropy-fusion-impl linear`` never materialises the logits, so muP's output scaling
    has to reach the fused kernel through the output layer's input; the loss must match the plain
    (logits, then ``_scale_logits``) path."""
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,  # the fused kernel needs a 128-byte aligned hidden dimension
            num_attention_heads=4,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_mup=True,
            mup_base_hidden_size=64,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="linear",
        )
        assert config.mup_output_mult == 0.5
        model = HybridModel(
            config=config,
            hybrid_stack_spec=_get_dummy_hybrid_stack_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="M-",
        ).cuda()
        tokens = torch.arange(model.max_sequence_length, device="cuda").repeat(2, 1)
        labels = torch.roll(tokens, -1, dims=-1)

        fused_loss = model(
            input_ids=tokens, position_ids=tokens, attention_mask=None, labels=labels
        )
        config.cross_entropy_loss_fusion = False
        config.cross_entropy_fusion_impl = "native"
        plain_loss = model(
            input_ids=tokens, position_ids=tokens, attention_mask=None, labels=labels
        )

        torch.testing.assert_close(fused_loss.float(), plain_loss.float(), rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HybridModel forward needs a GPU")
def test_hybrid_fused_linear_cross_entropy_branch_scales_output_layer_input():
    """With ``--cross-entropy-fusion-impl linear`` HybridModel.forward hands the loss to the output
    layer (``output_cross_entropy_loss=True``) and applies muP's output scaling to the layer input,
    because the fused kernel never materialises the logits. A recording output layer stands in
    for the kernel so this runs on any GPU."""

    class RecordingOutputLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(
            self,
            input_,
            weight=None,
            runtime_gather_output=None,
            output_cross_entropy_loss=False,
            labels=None,
        ):
            self.calls.append(
                dict(
                    input_=input_,
                    output_cross_entropy_loss=output_cross_entropy_loss,
                    labels=labels,
                )
            )
            return input_.float().sum(dim=-1)

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_mup=True,
            mup_base_hidden_size=64,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="linear",
        )
        assert config.mup_output_mult == 0.5
        model = HybridModel(
            config=config,
            hybrid_stack_spec=_get_dummy_hybrid_stack_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="M-",
        ).cuda()
        recorder = RecordingOutputLayer().cuda()
        model.output_layer = recorder
        tokens = torch.arange(model.max_sequence_length, device="cuda").repeat(2, 1)
        labels = torch.roll(tokens, -1, dims=-1)

        loss = model(input_ids=tokens, position_ids=tokens, attention_mask=None, labels=labels)
        (call,) = recorder.calls
        assert call["output_cross_entropy_loss"] is True and call["labels"] is labels
        assert loss.shape == call["input_"].shape[:-1]  # the output layer's loss is returned as is
        scaled_input = call["input_"]

        # Same forward without output scaling: the fused path's input is 1/mup_output_mult larger.
        config.mup_output_mult = 1.0
        recorder.calls.clear()
        model(input_ids=tokens, position_ids=tokens, attention_mask=None, labels=labels)
        (plain,) = recorder.calls
        torch.testing.assert_close(scaled_input, plain["input_"] * 0.5)
    finally:
        Utils.destroy_model_parallel()


class TestHybridModel:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        model_config = TransformerConfig(
            num_layers=3,  # 1 Mamba layer, 1 attention layer, 1 MLP layer
            hidden_size=256,  # The Mamba layer places several constraints on this
            num_attention_heads=4,
            use_cpu_initialization=True,
        )
        self.model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",  # 1 Mamba, 1 attention, 1 MLP
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        assert isinstance(self.model, HybridModel)

        assert self.model.max_sequence_length == 4

        decoder = self.model.decoder
        assert "layer_type_list" not in decoder.__dict__
        assert decoder.layer_type_list == [Symbols.MAMBA, Symbols.ATTENTION, Symbols.MLP]
        assert [type(config) for config in decoder.layer_config_list] == [
            MambaLayerConfig,
            AttentionLayerConfig,
            MLPLayerConfig,
        ]
        assert len({id(config) for config in decoder.layer_config_list}) == 3
        assert all(config is not self.model.config for config in decoder.layer_config_list)
        assert all(
            layer.config is layer_config
            for layer, layer_config in zip(decoder.layers, decoder.layer_config_list, strict=True)
        )

        num_weights = sum([p.numel() for p in self.model.parameters()])
        assert num_weights == 1774872

    def test_constructor_with_hyper_connections(self):
        model_config = TransformerConfig(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",
        )

        assert all(isinstance(layer, HyperConnectionHybridLayer) for layer in model.decoder.layers)
        assert model.decoder.hc_head_fn.shape == (
            model_config.num_residual_streams,
            model_config.hidden_size * model_config.num_residual_streams,
        )
        assert model.decoder.hc_head_base.shape == (model_config.num_residual_streams,)
        assert model.decoder.hc_head_scale.shape == (1,)
        assert "decoder.hc_head_fn" in model.state_dict()
        decoder_sharded_state = model.decoder.sharded_state_dict(prefix="decoder.", metadata={})
        assert "decoder.hc_head_fn" in decoder_sharded_state
        assert "decoder.hc_head_base" in decoder_sharded_state
        assert "decoder.hc_head_scale" in decoder_sharded_state
        num_weights = sum([p.numel() for p in model.parameters()])
        assert num_weights > sum([p.numel() for p in self.model.parameters()])

    def test_hyper_connection_recompute_skips_boundary_bda_checkpoint(self, monkeypatch):
        model_config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=1,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=3,
        )
        layer = HyperConnectionHybridLayer(
            config=model_config, layer=_DummyHybridLayer(model_config, layer_number=1)
        )
        hidden_states = torch.randn(
            4, 2, model_config.hidden_size * model_config.num_residual_streams, requires_grad=True
        )
        manager = type("_FakeManager", (), {})()
        manager.is_last_layer_in_recompute_block = True
        seen_bda_managers = []
        seen_inner_managers = []

        def fake_hyper_connection_forward(
            hidden_states, mhc_recompute_manager=None, return_residual=False
        ):
            assert mhc_recompute_manager is manager
            assert return_residual is True
            s, b, _ = hidden_states.shape
            n = model_config.num_residual_streams
            c = model_config.hidden_size
            aggregated = hidden_states.view(s, b, n, c).mean(dim=2)
            h_res = torch.empty(s, b, n, n, dtype=hidden_states.dtype)
            h_post = torch.empty(s, b, n, dtype=hidden_states.dtype)
            return aggregated, h_res, h_post, hidden_states

        def fake_fused_h_res_h_post_bda(
            h_res,
            original_residual,
            h_post,
            layer_output_with_bias,
            dropout_prob,
            training,
            fused,
            manager=None,
        ):
            seen_bda_managers.append(manager)
            return original_residual

        def fake_inner_fast_path(*_args, mhc_recompute_manager=None, **_kwargs):
            seen_inner_managers.append(mhc_recompute_manager)
            return None

        monkeypatch.setattr(layer.hyper_connection, "forward", fake_hyper_connection_forward)
        monkeypatch.setattr(
            layer.hyper_connection, "fused_h_res_h_post_bda", fake_fused_h_res_h_post_bda
        )
        monkeypatch.setattr(
            layer, "_call_inner_transformer_layer_without_local_bda", fake_inner_fast_path
        )

        output, _ = layer(hidden_states, attention_mask=None, mhc_recompute_manager=manager)
        assert output is hidden_states
        assert seen_bda_managers == [None]
        assert seen_inner_managers == [manager]

        manager.is_last_layer_in_recompute_block = False
        layer(hidden_states, attention_mask=None, mhc_recompute_manager=manager)
        assert seen_bda_managers[-1] is manager
        assert seen_inner_managers[-1] is manager

    def test_forward_with_hyper_connections(self):
        model_config = TransformerConfig(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",
        )
        model.cuda()

        sequence_length = model.max_sequence_length
        micro_batch_size = 2
        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == model.vocab_size

    def test_dummy_hybrid_model_with_hyper_connections_forward_backward(self):
        model_config = TransformerConfig(
            num_layers=3,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_hyper_connections=True,
            hidden_dropout=0.0,
            mhc_sinkhorn_iterations=3,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=_get_dummy_hybrid_stack_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="M*-",
            parallel_output=False,
        )

        assert all(isinstance(layer, HyperConnectionHybridLayer) for layer in model.decoder.layers)
        assert all(
            isinstance(layer.inner_layer, _DummyHybridLayer) for layer in model.decoder.layers
        )

        model.cuda()
        sequence_length = model.max_sequence_length
        micro_batch_size = 2
        data = torch.arange(sequence_length, dtype=torch.int64, device='cuda')
        input_ids = data.repeat((micro_batch_size, 1))
        position_ids = data.repeat((micro_batch_size, 1))

        logits = model.forward(input_ids=input_ids, position_ids=position_ids, attention_mask=None)

        assert logits.shape == (micro_batch_size, sequence_length, model.vocab_size)
        assert torch.isfinite(logits).all()

        logits.float().mean().backward()

        for layer in model.decoder.layers:
            assert layer.inner_layer.seen_hidden_shapes == [
                (sequence_length, micro_batch_size, model_config.hidden_size)
            ]
            assert layer.inner_layer.proj.weight.grad is not None
            assert layer.hyper_connection.mapping_proj.weight.grad is not None
            assert torch.isfinite(layer.inner_layer.proj.weight.grad).all()
            assert torch.isfinite(layer.hyper_connection.mapping_proj.weight.grad).all()

    @pytest.mark.parametrize(
        ("freeze_base", "training", "expected_grad_enabled"),
        [(False, True, True), (True, True, False), (True, False, True)],
    )
    def test_frozen_base_decoder_grad_context(
        self, monkeypatch, freeze_base, training, expected_grad_enabled
    ):
        decoder_input = torch.ones(4, 2, self.model.config.hidden_size, requires_grad=True)
        grad_enabled = []

        def capture_decoder(**kwargs):
            grad_enabled.append(torch.is_grad_enabled())
            return kwargs['hidden_states'] * 2

        monkeypatch.setattr(self.model.decoder, 'forward', capture_decoder)
        self.model.config.freeze_base_model_for_mtp = freeze_base
        self.model.post_process = False
        self.model.train(training)

        output = self.model(
            input_ids=None, position_ids=None, attention_mask=None, decoder_input=decoder_input
        )

        assert grad_enabled == [expected_grad_enabled]
        assert output.requires_grad is expected_grad_enabled

    def test_mtp_rejects_tp_overlap(self):
        model_config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=1,
            tp_comm_overlap=True,
        )
        with pytest.raises(
            ValueError, match="TP communication overlap is not supported with hybrid MTP layers"
        ):
            HybridModel(
                config=model_config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=100,
                max_sequence_length=4,
                hybrid_layer_pattern="-/M",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

        assert model_config.tp_comm_overlap is True

    def test_mtp_requires_template(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=1,
        )
        with pytest.raises(
            ValueError, match="HybridModel has mtp_num_layers set but no MTP template"
        ):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=100,
                max_sequence_length=4,
                hybrid_layer_pattern="-",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

    @pytest.mark.parametrize("mtp_num_layers", [0, 1, 3])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    def test_mtp_rejects_pattern_depth_mismatch(
        self, mocker, mtp_num_layers, mtp_use_repeated_layer
    ):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
        )
        build = mocker.patch("megatron.core.models.hybrid.hybrid_model.build_module")
        with pytest.raises(
            ValueError,
            match=f"hybrid_layer_pattern defines 2 MTP depths, but mtp_num_layers is {mtp_num_layers}",
        ):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=100,
                max_sequence_length=4,
                hybrid_layer_pattern="-/-/-",
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

        assert config.mtp_num_layers == mtp_num_layers
        build.assert_not_called()

    @pytest.mark.parametrize(
        ("pattern", "mtp_num_layers"), [("-", None), ("-/-", None), ("-/-", 1)]
    )
    def test_hsm_requires_two_architecture_heads(self, pattern, mtp_num_layers):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=mtp_num_layers,
            mtp_hsm=True,
        )
        with pytest.raises(ValueError, match="mtp_hsm=True requires at least two MTP heads"):
            HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=100,
                max_sequence_length=4,
                hybrid_layer_pattern=pattern,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

        assert config.mtp_hsm is True

    @pytest.mark.parametrize("mtp_num_layers", [None, 2])
    def test_hsm_accepts_inferred_or_matching_mtp_depth(self, mtp_num_layers):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=mtp_num_layers,
            mtp_hsm=True,
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="-/-/-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        assert config.mtp_num_layers == 2
        assert config.mtp_hsm is True
        assert model.mtp_process is True
        assert len(model.mtp.layers) == 2

    def test_mtp_placement_uses_model_pipeline_group(self, mocker):
        placement = mocker.patch(
            "megatron.core.models.hybrid.hybrid_model.mtp_on_this_rank", return_value=False
        )
        model_config = TransformerConfig(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            mtp_num_layers=1,
            mtp_loss_scaling_factor=0.1,
            use_cpu_initialization=True,
        )

        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-/*",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        placement.assert_called_once()
        placement_args = placement.call_args.kwargs
        assert placement_args["pp_group"] is model.pg_collection.pp
        assert placement_args["vp_size"] == model_config.virtual_pipeline_model_parallel_size

    def test_forward_propagates_mtp_input_mask(self, mocker):
        class CaptureMTP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mtp_input_mask = None
                self.inference_context = None

            def prepare_cp_layout(self, **kwargs):
                return SimpleNamespace(**kwargs)

            def forward(self, **kwargs):
                self.mtp_input_mask = kwargs["mtp_input_mask"]
                self.inference_context = kwargs["inference_params"]
                hidden_states = kwargs["hidden_states"]
                return torch.cat((hidden_states, hidden_states), dim=0)

        self.model.config.mtp_num_layers = 1
        self.model.mtp_process = True
        self.model.mtp = CaptureMTP()
        captured_loss_args = {}

        def capture_mtp_loss(**kwargs):
            captured_loss_args.update(kwargs)
            return torch.chunk(kwargs["hidden_states"], 2, dim=0)[0]

        mocker.patch(
            "megatron.core.models.hybrid.hybrid_model.process_mtp_loss",
            side_effect=capture_mtp_loss,
        )

        sequence_length = self.model.max_sequence_length
        micro_batch_size = 2
        self.model.cuda()
        input_ids = torch.arange(sequence_length, device="cuda").repeat(micro_batch_size, 1)
        position_ids = input_ids.clone()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=torch.bool, device="cuda"
        )
        labels = input_ids.clone()
        loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
        mtp_input_mask = input_ids != 2
        inference_context = StaticInferenceContext(micro_batch_size, sequence_length)

        output = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            inference_context=inference_context,
        )

        assert output.shape == labels.shape
        assert self.model.mtp.mtp_input_mask is mtp_input_mask
        assert self.model.mtp.inference_context is inference_context
        assert captured_loss_args["mtp_input_mask"] is mtp_input_mask
        assert captured_loss_args["metric_avg_group"] is self.model.pg_collection.dp_cp

    @pytest.mark.parametrize(
        "frequency, expected",
        [
            ("always", [True, True, True, True]),
            ("once_per_microbatch", [True, False, True, False]),
            ("never", [False, False, False, False]),
        ],
    )
    def test_hybrid_runtime_validation_frequency(self, frequency, expected):
        config_kwargs = dict(
            num_layers=4,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            strict_runtime_validation_frequency=frequency,
        )
        if frequency == "never":
            with pytest.warns(UserWarning, match="Strict runtime validation is disabled"):
                model_config = TransformerConfig(**config_kwargs)
        else:
            model_config = TransformerConfig(**config_kwargs)

        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=_get_dummy_hybrid_stack_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="GGKK",
            parallel_output=False,
        )
        decoder = model.decoder.cuda()
        hidden_states = torch.randn(8, 2, model_config.hidden_size, device="cuda")

        decoder(hidden_states, attention_mask=None)
        decoder(hidden_states, attention_mask=None)

        assert [layer.seen_strict_runtime_validation[0] for layer in decoder.layers] == expected
        assert [layer.seen_strict_runtime_validation[1] for layer in decoder.layers] == expected

    def test_hybrid_runtime_validation_is_not_repeated_during_recompute(self):
        model_config = TransformerConfig(
            num_layers=4,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            strict_runtime_validation_frequency="once_per_microbatch",
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=4,
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=_get_dummy_hybrid_stack_spec(),
            vocab_size=64,
            max_sequence_length=8,
            hybrid_layer_pattern="GGKK",
            parallel_output=False,
        )
        decoder = model.decoder.cuda()
        hidden_states = torch.randn(
            8, 2, model_config.hidden_size, device="cuda", requires_grad=True
        )

        decoder(hidden_states, attention_mask=None).sum().backward()

        assert [layer.seen_strict_runtime_validation for layer in decoder.layers] == [
            [True, False],
            [False, False],
            [True, False],
            [False, False],
        ]

    def test_set_input_tensor(self):
        config: TransformerConfig = self.model.config
        sequence_length = self.model.max_sequence_length
        micro_batch_size = 2

        # [sequence length, batch size, hidden size]
        input_tensor = torch.ones((sequence_length, micro_batch_size, config.hidden_size))

        self.model.set_input_tensor(input_tensor)

        assert self.model.decoder.input_tensor.shape[0] == sequence_length
        assert self.model.decoder.input_tensor.shape[1] == micro_batch_size
        assert self.model.decoder.input_tensor.shape[2] == config.hidden_size

    @pytest.mark.parametrize("recompute_method", [None, "uniform", "block"])
    @pytest.mark.parametrize("convert_cp_layout", [False, True])
    def test_forward(self, monkeypatch, recompute_method, convert_cp_layout):
        sequence_length = self.model.max_sequence_length
        micro_batch_size = 2

        self.model.cuda()
        decoder = self.model.decoder
        if recompute_method is not None:
            decoder.config.recompute_granularity = "full"
            decoder.config.recompute_method = recompute_method
            decoder.config.recompute_num_layers = 2
        if convert_cp_layout:
            # Exercise both layout boundaries without requiring a multi-rank CP group.
            layout_manager = SimpleNamespace(
                layer_layouts=(decoder.config.attention_cp_layout,) * len(decoder.layers)
            )
            layout_state = SimpleNamespace(
                manager=layout_manager,
                prepare_layer=lambda index, tensor: (tensor.roll(1, dims=0), None),
                get_layer_padding_mask=lambda index, default, masks: default,
                finalize_layer=lambda index, tensor: tensor.roll(-1, dims=0),
            )
            layout_manager.build_forward_state = lambda *args, **kwargs: layout_state
            monkeypatch.setattr(decoder, "_cp_layout_manager", layout_manager)

        backward_layers = []

        def check_activation_gradient(layer, grad_input, _grad_output):
            assert grad_input and grad_input[0] is not None
            backward_layers.append(layer)

        boundary_layers = [
            layer for layer in decoder.layers if isinstance(layer, (TransformerLayer, MambaLayer))
        ]
        backward_hooks = [
            layer.register_full_backward_hook(check_activation_gradient)
            for layer in boundary_layers
        ]
        expected_residuals = {}

        def record_layer_residuals(layer, args, kwargs, output):
            accumulator = args[0].detach().clone()
            output = output[0] if isinstance(output, tuple) else output
            # Keep the original forward values; backward recomputation must not be observed.
            expected_residuals.setdefault((layer, "residual_accumulator"), accumulator)
            expected_residuals.setdefault(
                (layer, "residual_contribution"), output.detach() - accumulator
            )

        hooks = [
            layer.register_forward_hook(record_layer_residuals, with_kwargs=True)
            for layer in decoder.layers
        ]

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        observed = []
        with capture_tensor_observations(
            lambda *args: observed.append(args),
            frozenset({"residual_accumulator", "residual_contribution", "output_logits"}),
        ):
            logits = self.model.forward(
                input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
            )
            logits.sum().backward()

        for hook in hooks + backward_hooks:
            hook.remove()
        assert set(backward_layers) == set(boundary_layers)

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.model.vocab_size
        kinds = [observation[2] for observation in observed]
        assert kinds.count("residual_accumulator") == 3
        assert kinds.count("residual_contribution") == 3
        assert kinds.count("output_logits") == 1
        assert observed[-1][0] is self.model.output_layer
        assert observed[-1][4:] == (-1, 0, 1)
        torch.testing.assert_close(observed[-1][3].transpose(0, 1), logits)
        for owner, _, kind, tensor, *_ in observed[:-1]:
            torch.testing.assert_close(tensor, expected_residuals[(owner, kind)])

    def test_forward_packed_sequence(self):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        model_config = TransformerConfig(
            num_layers=3,  # 1 Mamba layer, 1 attention layer, 1 MLP layer
            hidden_size=256,  # The Mamba layer places several constraints on this
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,  # Needed for backend=flash
            params_dtype=torch.bfloat16,  # Needed for backend=flash
            attention_backend=AttnBackend.flash,  # Needed for packed sequence
        )
        vocab_size = 100
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=vocab_size,
            max_sequence_length=12,
            hybrid_layer_pattern="M*-",  # 1 Mamba, 1 attention, 1 MLP
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        sequence_length = model.max_sequence_length
        micro_batch_size = 1  # must be 1 for packed sequence

        model.cuda()

        data = [i % vocab_size for i in range(sequence_length)]
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        lengths = [4, 3, 5]
        assert sum(lengths) == sequence_length
        positions = [i for n in lengths for i in range(n)]
        position_ids = (
            torch.tensor(positions, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        )
        attention_mask = None

        cumsum = [0] + list(accumulate(lengths))
        cu_seqlens = torch.tensor(cumsum, dtype=torch.int32).cuda()
        max_seqlen = max(lengths)

        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=None,
            cu_seqlens_kv_padded=None,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            total_tokens=sequence_length,
        )

        logits = model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            packed_seq_params=packed_seq_params,
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == model.vocab_size

    def test_inference(self):
        micro_batch_size = 2
        inference_context: BaseInferenceContext = StaticInferenceContext(
            max_batch_size=micro_batch_size, max_sequence_length=self.model.max_sequence_length
        )
        prompt_length = self.model.max_sequence_length - 1

        self.model.cuda()

        with InferenceMode.active():
            # load-context/first-output-token, step/generate
            for offset in (0, prompt_length):
                if offset == 0:
                    sequence_length = prompt_length
                else:
                    sequence_length = 1
                inference_context.sequence_len_offset = offset

                data = list(range(sequence_length))
                input_ids = (
                    torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
                )
                position_ids = (
                    torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
                )
                attention_mask = torch.ones(
                    (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
                ).cuda()

                logits = self.model.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    inference_context=inference_context,
                    runtime_gather_output=True,
                )

                assert logits.shape[0] == micro_batch_size
                # StaticInferenceContext always sets materialize_only_last_token_logits=True.
                assert logits.shape[1] == 1
            assert logits.shape[2] == self.model.vocab_size

    def test_save_load(self, tmp_path):
        path = tmp_path / "model.pt"
        torch.save(self.model.state_dict(), path)

        self.model.load_state_dict(torch.load(path))

    def test_grouped_sharded_state_dict_keeps_ungrouped_checkpoint_keys(self):
        """A bracketed pattern saves the same checkpoint keys as its ungrouped pattern."""

        def sharded_state_dict(hybrid_layer_pattern):
            model_config = TransformerConfig(
                num_layers=2, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
            )
            model = HybridModel(
                config=model_config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=100,
                max_sequence_length=4,
                hybrid_layer_pattern=hybrid_layer_pattern,
            )
            return model.sharded_state_dict()

        grouped_state_dict = sharded_state_dict("[*-]")
        grouped_keys = {value.key for value in grouped_state_dict.values() if hasattr(value, "key")}
        ungrouped_keys = {
            value.key for value in sharded_state_dict("*-").values() if hasattr(value, "key")
        }

        assert grouped_keys == ungrouped_keys
        assert "decoder.layers.0.self_attention.linear_qkv.weight" in grouped_keys
        assert "decoder.layers.1.mlp.linear_fc1.weight" in grouped_keys
        assert "decoder.final_norm.weight" in grouped_keys

    def test_ungrouped_sharded_state_dict_keeps_hybrid_final_norm_key(self):
        """Non-grouped patterns keep ``final_norm`` so older hybrid checkpoints load."""
        model_config = TransformerConfig(
            num_layers=2, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
        )
        model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="*-",
        )

        sharded_state_dict = model.sharded_state_dict()
        sharded_keys = {value.key for value in sharded_state_dict.values() if hasattr(value, "key")}

        assert "decoder.final_norm.weight" in sharded_keys
        assert "decoder.final_layernorm.weight" not in sharded_keys

    def test_layer_numbers(self):
        """
        The layer numbers should start at one (for the embedding # layer) and go up
        incrementally from there. This is required for PEFT to work.
        """
        model = self.model
        for expected, layer in enumerate(model.decoder.layers, start=1):
            assert expected == layer.layer_number, "layer numbers are incorrect"


class TestHybridQKLayernorm:

    # Subclasses override these to retarget the same tests at MLA's
    # `mla_layer.kv_layernorm` or DSA's `dsa_layer.kv_layernorm`. The base class
    # exercises the SelfAttention path with `attention_layer.k_layernorm`.
    _attention_layer_attr = 'attention_layer'
    _k_norm_attr = 'k_layernorm'

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _build_model(self, spec=None, **config_overrides):
        if spec is None:
            spec = hybrid_stack_spec
        config = TransformerConfig(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            **config_overrides,
        )
        return HybridModel(
            config=config,
            hybrid_stack_spec=spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def _get_attention_layer(self, model):
        """Return the self-attention submodule that owns a `q_layernorm`."""
        for layer in model.decoder.layers:
            if hasattr(layer, 'self_attention') and hasattr(layer.self_attention, 'q_layernorm'):
                return layer.self_attention
        return None

    def _get_k_norm(self, attn):
        return getattr(attn, self._k_norm_attr)

    def test_trivial_qk_norm_by_default(self):
        """Without qk_layernorm, attention has trivial q/k layernorm."""
        from megatron.core.transformer.identity_op import IdentityOp

        model = self._build_model()
        attn = self._get_attention_layer(model)
        assert attn is not None
        assert attn.q_layernorm is None or isinstance(attn.q_layernorm, IdentityOp)
        k_norm = self._get_k_norm(attn)
        assert k_norm is None or isinstance(k_norm, IdentityOp)

    def test_qk_layernorm_from_config(self):
        """config.qk_layernorm=True creates q/k layernorm even with static spec."""
        model = self._build_model(qk_layernorm=True)
        attn = self._get_attention_layer(model)
        assert attn is not None
        # TENorm is a factory (__new__ returns a TE LayerNorm/RMSNorm), so we
        # verify the norm was created rather than checking for a specific type.
        assert attn.q_layernorm is not None
        assert self._get_k_norm(attn) is not None

    def test_qk_l2_norm_from_config(self):
        """config.qk_l2_norm=True creates L2Norm q/k layernorm."""
        from megatron.core.ops.norm.torch_norm import L2Norm

        model = self._build_model(qk_l2_norm=True)
        attn = self._get_attention_layer(model)
        assert attn is not None
        assert isinstance(attn.q_layernorm, L2Norm)
        assert isinstance(self._get_k_norm(attn), L2Norm)

    def test_spec_provided_norm_not_overwritten(self):
        """When the spec already provides q/k layernorm, config doesn't override it."""
        import copy

        from megatron.core.transformer.identity_op import IdentityOp

        # Build a spec that explicitly sets q/k layernorm to IdentityOp on the
        # attention layer that this subclass exercises.
        spec = copy.deepcopy(hybrid_stack_spec)
        attn_submodules = getattr(
            spec.submodules, self._attention_layer_attr
        ).submodules.self_attention.submodules
        attn_submodules.q_layernorm = IdentityOp
        setattr(attn_submodules, self._k_norm_attr, IdentityOp)

        model = self._build_model(spec=spec, qk_layernorm=True)
        attn = self._get_attention_layer(model)
        assert attn is not None
        assert isinstance(attn.q_layernorm, IdentityOp)
        assert isinstance(self._get_k_norm(attn), IdentityOp)

    def test_forward_with_qk_layernorm(self):
        """HybridModel forward pass works with qk_layernorm enabled."""
        model = self._build_model(qk_layernorm=True)
        model.cuda()

        sequence_length = 4
        micro_batch_size = 2
        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == 100


class TestHybridMLAQKLayernorm(TestHybridQKLayernorm):
    """Tests QK norm configuration of HybridModel with MLA."""

    _attention_layer_attr = 'mla_layer'
    _k_norm_attr = 'kv_layernorm'

    def _build_model(self, spec=None, **config_overrides):
        if spec is None:
            spec = hybrid_stack_spec
        config = MLATransformerConfig(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            **config_overrides,
        )
        return HybridModel(
            config=config,
            hybrid_stack_spec=spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M+-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def test_qk_l2_norm_from_config(self):
        with pytest.raises(ValueError, match="qk_l2_norm is not supported"):
            super().test_qk_l2_norm_from_config()


class TestHybridDSAQKLayernorm(TestHybridQKLayernorm):
    """Tests QK norm configuration of HybridModel with DSA."""

    _attention_layer_attr = 'dsa_layer'
    _k_norm_attr = 'kv_layernorm'

    @pytest.fixture(autouse=True)
    def _patch_hadamard_if_needed(self):
        if not _HAVE_HADAMARD:
            with patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.hadamard_transform',
                _mock_hadamard_transform,
            ):
                yield
        else:
            yield

    def test_spec_provided_norm_not_overwritten(self):
        # DSA cannot fuse the QK norm into the up-projection, so a trivial
        # `IdentityOp` spec is auto-promoted to `TENorm` when `qk_layernorm=True`.
        # Finer-grained spec-respect behavior is covered by TestDSAQKNormResolution.
        pytest.skip("DSA auto-promotes IdentityOp to TENorm; covered by TestDSAQKNormResolution.")

    def _build_model(self, spec=None, **config_overrides):
        if spec is None:
            spec = hybrid_stack_spec
        config_kwargs = dict(
            num_layers=3,
            hidden_size=256,
            num_attention_heads=4,
            use_cpu_initialization=True,
            add_bias_linear=False,
            # AbsorbedMLASelfAttention forwards `x` and `qr` to the DSA core attention; without
            # this, the DSA core attention's forward fails on missing positional arguments.
            experimental_attention_variant="dsa",
            # DSA-specific settings; defaults are None and DSAIndexer requires them.
            dsa_indexer_n_heads=8,
            dsa_indexer_head_dim=64,
            dsa_indexer_topk=32,
            # The indexer-loss path runs in training mode and multiplies by this coefficient;
            # leaving it at the default `None` raises `TypeError: ... 'Tensor' and 'NoneType'`.
            dsa_indexer_loss_coeff=1.0,
            # DSA's `rotate_activation` (Hadamard rotation) only supports bf16 input.
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        config_kwargs.update(config_overrides)
        config = MLATransformerConfig(**config_kwargs)
        return HybridModel(
            config=config,
            hybrid_stack_spec=spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="MD-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def test_qk_l2_norm_from_config(self):
        with pytest.raises(ValueError, match="qk_l2_norm is not supported"):
            super().test_qk_l2_norm_from_config()


class _MLAQKNormTestBase:
    """Common machinery for MLA/DSA QK-norm spec tests.

    Subclasses override `experimental_attention_variant` and
    `hybrid_layer_pattern` to target the MLA vs. DSA code path.
    """

    experimental_attention_variant = None
    hybrid_layer_pattern = "M+-"
    mla_layer_attr = "mla_layer"

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _make_spec(self, **submodule_overrides):
        """Return a copy of `hybrid_stack_spec` with MLA/DSA submodule overrides."""
        import copy

        spec = copy.deepcopy(hybrid_stack_spec)
        mla_submodules = getattr(
            spec.submodules, self.mla_layer_attr
        ).submodules.self_attention.submodules
        for key, value in submodule_overrides.items():
            setattr(mla_submodules, key, value)
        return spec

    def _build_model(self, spec=None, **config_overrides):
        if spec is None:
            spec = hybrid_stack_spec
        config_kwargs = dict(
            num_layers=3, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
        )
        if self.experimental_attention_variant is not None:
            config_kwargs["experimental_attention_variant"] = self.experimental_attention_variant
            if self.experimental_attention_variant == "dsa":
                # Must not be True for DSA.
                config_kwargs.setdefault("add_bias_linear", False)
                # DSAIndexer requires these; their config defaults are None.
                config_kwargs.setdefault("dsa_indexer_n_heads", 8)
                config_kwargs.setdefault("dsa_indexer_head_dim", 64)
                config_kwargs.setdefault("dsa_indexer_topk", 32)

        config_kwargs.update(config_overrides)
        config = MLATransformerConfig(**config_kwargs)
        return HybridModel(
            config=config,
            hybrid_stack_spec=spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern=self.hybrid_layer_pattern,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def _get_mla_attention(self, model):
        """Return the attention submodule for the selected MLA variant, or None."""
        if self.experimental_attention_variant == "dsa":
            from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
                AbsorbedMLASelfAttention,
            )

            attention_cls = AbsorbedMLASelfAttention
        else:
            from megatron.core.transformer.multi_latent_attention import MLASelfAttention

            attention_cls = MLASelfAttention

        for layer in model.decoder.layers:
            if hasattr(layer, 'self_attention') and isinstance(layer.self_attention, attention_cls):
                return layer.self_attention
        return None


class TestMLAQKNormSpecValidation(_MLAQKNormTestBase):
    """Tests QK norm spec validation in `MLASelfAttention`.

    These errors guard against silently ignoring a configured norm or
    double-applying one through a fused norm+linear.
    """

    experimental_attention_variant = None
    hybrid_layer_pattern = "M+-"
    mla_layer_attr = "mla_layer"

    def test_q_norm_without_q_lora_rank_raises(self):
        """When `q_lora_rank is None`, a non-trivial `q_layernorm` would
        never be reached and must error out.
        """
        from megatron.core.extensions.transformer_engine import TENorm

        spec = self._make_spec(q_layernorm=TENorm)
        with pytest.raises(ValueError, match=r"q_lora_rank is None"):
            self._build_model(spec=spec, q_lora_rank=None)

    def test_q_norm_without_q_lora_rank_hint_for_non_fused_linear(self):
        """Error message hints at fused linear when `linear_q_proj` is non-fused."""
        from megatron.core.extensions.transformer_engine import TENorm

        spec = self._make_spec(q_layernorm=TENorm)
        with pytest.raises(ValueError, match=r"fused norm\+linear for"):
            self._build_model(spec=spec, q_lora_rank=None)

    def test_fused_linear_q_up_with_q_norm_raises(self):
        """Non-trivial `q_layernorm` combined with a fused `linear_q_up_proj`
        would apply the norm twice.
        """
        from megatron.core.extensions.transformer_engine import (
            TELayerNormColumnParallelLinear,
            TENorm,
        )

        spec = self._make_spec(q_layernorm=TENorm, linear_q_up_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"fused norm\+linear"):
            self._build_model(spec=spec)

    def test_fused_linear_kv_up_with_kv_norm_raises(self):
        """Non-trivial `kv_layernorm` combined with a fused `linear_kv_up_proj`
        would apply the norm twice.
        """
        from megatron.core.extensions.transformer_engine import (
            TELayerNormColumnParallelLinear,
            TENorm,
        )

        spec = self._make_spec(
            kv_layernorm=TENorm, linear_kv_up_proj=TELayerNormColumnParallelLinear
        )
        with pytest.raises(ValueError, match=r"fused norm\+linear"):
            self._build_model(spec=spec)


class TestMLAQKNormResolution(_MLAQKNormTestBase):
    """Tests `_resolve_qk_norm_config` for MLA.

    Covers fusion auto-selection, spec overrides, and the "disabled"-path
    guards that reject fused/explicit norms when `qk_layernorm` is off.
    """

    experimental_attention_variant = None
    hybrid_layer_pattern = "M+-"
    mla_layer_attr = "mla_layer"

    def test_qk_layernorm_fuses_kv_up_by_default(self):
        """With default (trivial) `kv_layernorm`, enabling `qk_layernorm`
        auto-selects the fused `TELayerNormColumnParallelLinear` for KV up.
        """
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
        from megatron.core.transformer.identity_op import IdentityOp

        model = self._build_model(qk_layernorm=True)
        attn = self._get_mla_attention(model)
        assert attn is not None
        assert isinstance(attn.linear_kv_up_proj, TELayerNormColumnParallelLinear)
        assert isinstance(attn.kv_layernorm, IdentityOp)

    def test_spec_q_norm_disables_q_up_fusion(self):
        """A non-trivial `q_layernorm` from the spec must force a non-fused
        `linear_q_up_proj` so the norm isn't applied on top of a fused one.
        """
        from megatron.core.extensions.transformer_engine import (
            TEColumnParallelLinear,
            TELayerNormColumnParallelLinear,
            TENorm,
        )

        spec = self._make_spec(q_layernorm=TENorm)
        model = self._build_model(spec=spec, qk_layernorm=True)
        attn = self._get_mla_attention(model)
        assert attn is not None
        assert isinstance(attn.linear_q_up_proj, TEColumnParallelLinear)
        assert not isinstance(attn.linear_q_up_proj, TELayerNormColumnParallelLinear)
        # The spec's norm is actually used; it's not reset to IdentityOp.
        assert attn.q_layernorm is not None
        from megatron.core.transformer.identity_op import IdentityOp

        assert not isinstance(attn.q_layernorm, IdentityOp)

    def test_spec_kv_norm_disables_kv_up_fusion(self):
        """Mirror of `test_spec_q_norm_disables_q_up_fusion` for KV."""
        from megatron.core.extensions.transformer_engine import (
            TEColumnParallelLinear,
            TELayerNormColumnParallelLinear,
            TENorm,
        )

        spec = self._make_spec(kv_layernorm=TENorm)
        model = self._build_model(spec=spec, qk_layernorm=True)
        attn = self._get_mla_attention(model)
        assert attn is not None
        assert isinstance(attn.linear_kv_up_proj, TEColumnParallelLinear)
        assert not isinstance(attn.linear_kv_up_proj, TELayerNormColumnParallelLinear)
        from megatron.core.transformer.identity_op import IdentityOp

        assert not isinstance(attn.kv_layernorm, IdentityOp)

    def test_disabled_qk_layernorm_rejects_fused_linear_q_up(self):
        """When `qk_layernorm` is off, spec must not force fused linear_q_up_proj."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

        spec = self._make_spec(linear_q_up_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"supposed to be disabled"):
            self._build_model(spec=spec)

    def test_disabled_qk_layernorm_rejects_fused_linear_kv_up(self):
        """When `qk_layernorm` is off, spec must not force fused linear_kv_up_proj."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

        spec = self._make_spec(linear_kv_up_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"supposed to be disabled"):
            self._build_model(spec=spec)

    def test_disabled_qk_layernorm_rejects_spec_norms(self):
        """When `qk_layernorm` is off, spec must not carry explicit q/kv layernorms."""
        from megatron.core.extensions.transformer_engine import TENorm

        for overrides in (
            {"q_layernorm": TENorm},
            {"kv_layernorm": TENorm},
            {"q_layernorm": TENorm, "kv_layernorm": TENorm},
        ):
            spec = self._make_spec(**overrides)
            with pytest.raises(ValueError, match=r"supposed to be disabled"):
                self._build_model(spec=spec)


class TestDSAQKNormResolution(_MLAQKNormTestBase):
    """Tests `_resolve_qk_norm_config` for DSA.

    DSA requires non-fused Q/KV up projections and explicit norms;
    the fused optimization valid for MLA must be rejected here.
    """

    experimental_attention_variant = "dsa"
    hybrid_layer_pattern = "MD-"
    mla_layer_attr = "dsa_layer"

    def test_qk_layernorm_uses_unfused_linear_and_te_norm(self):
        """With default spec, DSA + `qk_layernorm=True` uses non-fused
        `TEColumnParallelLinear` and `TENorm` for Q/KV.
        """
        from megatron.core.extensions.transformer_engine import (
            TEColumnParallelLinear,
            TELayerNormColumnParallelLinear,
        )
        from megatron.core.transformer.identity_op import IdentityOp

        model = self._build_model(qk_layernorm=True)
        attn = self._get_mla_attention(model)
        assert attn is not None
        assert isinstance(attn.linear_q_up_proj, TEColumnParallelLinear)
        assert not isinstance(attn.linear_q_up_proj, TELayerNormColumnParallelLinear)
        assert isinstance(attn.linear_kv_up_proj, TEColumnParallelLinear)
        assert not isinstance(attn.linear_kv_up_proj, TELayerNormColumnParallelLinear)
        assert not isinstance(attn.q_layernorm, IdentityOp)
        assert not isinstance(attn.kv_layernorm, IdentityOp)

    def test_qk_layernorm_without_q_lora_rank_raises(self):
        """DSA cannot apply Q norm when `q_lora_rank is None`."""
        with pytest.raises(ValueError, match=r"q_lora_rank is None.*not supported for DSA"):
            self._build_model(qk_layernorm=True, q_lora_rank=None)

    def test_qk_layernorm_rejects_fused_linear_q_up(self):
        """DSA does not support the fused norm+linear optimization."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

        spec = self._make_spec(linear_q_up_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"not supported for DSA"):
            self._build_model(spec=spec, qk_layernorm=True)

    def test_qk_layernorm_without_q_lora_rejects_fused_linear_q(self):
        """DSA does not support fused `linear_q_proj` when `q_lora_rank=None`."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

        spec = self._make_spec(linear_q_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"not supported for DSA"):
            self._build_model(spec=spec, qk_layernorm=True, q_lora_rank=None)

    def test_disabled_qk_layernorm_rejects_fused_linear_kv_up(self):
        """When `qk_layernorm` is off, spec must not force fused linear_kv_up_proj."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

        spec = self._make_spec(linear_kv_up_proj=TELayerNormColumnParallelLinear)
        with pytest.raises(ValueError, match=r"supposed to be disabled"):
            self._build_model(spec=spec)

    def test_disabled_qk_layernorm_rejects_spec_norms(self):
        """When `qk_layernorm` is off, spec must not carry explicit q/kv layernorms."""
        from megatron.core.extensions.transformer_engine import TENorm

        for overrides in (
            {"q_layernorm": TENorm},
            {"kv_layernorm": TENorm},
            {"q_layernorm": TENorm, "kv_layernorm": TENorm},
        ):
            spec = self._make_spec(**overrides)
            with pytest.raises(ValueError, match=r"supposed to be disabled"):
                self._build_model(spec=spec)


class TestMLADownProjFusion:
    """Tests the `config.mla_down_proj_fusion` spec selection.

    The MLA layer spec with fused q/kv down-projection is pre-built at import
    time next to the unfused one (`HybridStackSubmodules.mla_fused_down_proj_layer`
    in `hybrid_layer_specs`); `HybridStack` selects it at construction time when
    `config.mla_down_proj_fusion` is set.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _build_model(self, pattern="M+-", spec=None, **config_overrides):
        config_kwargs = dict(
            num_layers=3, hidden_size=256, num_attention_heads=4, use_cpu_initialization=True
        )
        config_kwargs.update(config_overrides)
        config = MLATransformerConfig(**config_kwargs)
        return HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec if spec is None else spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern=pattern,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def _get_layer_with_mla(self, model):
        """Return the layer whose self-attention is an `MLASelfAttention`
        (which includes its `FusedMLASelfAttention` subclass).
        """
        from megatron.core.transformer.multi_latent_attention import MLASelfAttention

        for layer in model.decoder.layers:
            if hasattr(layer, 'self_attention') and isinstance(
                layer.self_attention, MLASelfAttention
            ):
                return layer
        return None

    def test_enabled_sets_sharded_state_dict_keys_map(self):
        """The keys map is written on the MLA layer submodules for checkpoint
        compatibility with pre-fusion checkpoints.
        """
        mla_spec = hybrid_stack_spec.submodules.mla_fused_down_proj_layer
        assert mla_spec is not None

        keys_map = mla_spec.submodules.sharded_state_dict_keys_map
        assert keys_map == {
            "self_attention.linear_q_down_proj.layer_norm_": "input_layernorm.",
            "self_attention.linear_kv_down_proj.layer_norm_": "input_layernorm.",
            "self_attention.linear_qkv_down_proj.layer_norm_": "input_layernorm.",
        }

    def test_missing_fused_spec_raises_for_mla_layers(self):
        """Specs without a fused variant (e.g. the gated-delta-product stack) must reject building
        an MLA layer with the fusion enabled rather than silently degrade.
        """
        with pytest.raises(ValueError, match="mla_fused_down_proj_layer"):
            self._build_model(
                pattern="+--", spec=gated_delta_product_stack_spec, mla_down_proj_fusion=True
            )

    def test_enabled_without_mla_layers_builds_unfused_model(self):
        """A segment without MLA layers builds fine with the fusion flag set, even if the spec
        doesn't have the required submodule spec defined.
        """
        model = self._build_model(
            pattern="---", spec=gated_delta_product_stack_spec, mla_down_proj_fusion=True
        )
        assert self._get_layer_with_mla(model) is None

    def test_model_uses_fused_mla_when_enabled(self):
        """Integration: a full HybridModel built with the flag uses
        `FusedMLASelfAttention`.
        """
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
        from megatron.core.transformer.multi_latent_attention import FusedMLASelfAttention

        model = self._build_model(mla_down_proj_fusion=True)
        layer = self._get_layer_with_mla(model)
        assert layer is not None
        assert isinstance(layer.self_attention, FusedMLASelfAttention)
        # The separate q/kv down projections are collapsed into a single fused
        # down projection that also absorbs the input layernorm.
        assert isinstance(
            layer.self_attention.linear_qkv_down_proj, TELayerNormColumnParallelLinear
        )
        assert not hasattr(layer.self_attention, "linear_q_down_proj")
        assert not hasattr(layer.self_attention, "linear_kv_down_proj")

    def test_model_uses_unfused_mla_when_disabled(self):
        """Integration: with the flag off, MLA layers use the standard
        `MLASelfAttention` (never the fused subclass).
        """
        from megatron.core.transformer.multi_latent_attention import (
            FusedMLASelfAttention,
            MLASelfAttention,
        )

        model = self._build_model(mla_down_proj_fusion=False)
        layer = self._get_layer_with_mla(model)
        assert layer is not None
        assert isinstance(layer.self_attention, MLASelfAttention)
        assert not isinstance(layer.self_attention, FusedMLASelfAttention)

    def test_enabled_replaces_input_layernorm_with_identity(self):
        """Integration: because the fused down-proj absorbs the input
        layernorm, the transformer layer's own `input_layernorm` must be
        `IdentityOp`.
        """
        from megatron.core.transformer.identity_op import IdentityOp

        model = self._build_model(mla_down_proj_fusion=True)
        layer = self._get_layer_with_mla(model)
        assert layer is not None
        assert isinstance(layer.input_layernorm, IdentityOp)

    def test_forward_with_fused_mla(self):
        """Integration: forward pass works with `mla_down_proj_fusion=True`."""
        model = self._build_model(mla_down_proj_fusion=True)
        model.cuda()

        sequence_length = 4
        micro_batch_size = 2
        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == 100

    def _fresh_submodules(self):
        """Return a deep copy of `hybrid_stack_spec.submodules` so tests don't
        share state through `hybrid_stack_spec`.
        """
        import copy

        return copy.deepcopy(hybrid_stack_spec.submodules)

    def _build_with_specs(
        self, submodules, *, mla_down_proj_fusion, pattern="M+-", **config_overrides
    ):
        """Record the specs selected by the real stack while constructing its layers."""
        with patch(
            "megatron.core.models.hybrid.hybrid_block.build_module", wraps=build_module
        ) as build:
            model = self._build_model(
                pattern=pattern,
                spec=ModuleSpec(module=HybridStack, submodules=submodules),
                mla_down_proj_fusion=mla_down_proj_fusion,
                **config_overrides,
            )
        selected_specs = [
            call.args[0] for call in build.call_args_list if "layer_number" in call.kwargs
        ]
        assert len(selected_specs) == len(model.decoder.layers)
        return model, selected_specs

    def test_disabled_selects_unfused_spec_without_mutation(self):
        """Flag off: construction selects the original unfused spec without rewriting it."""
        submodules = self._fresh_submodules()
        baseline = self._fresh_submodules()
        _, selected_specs = self._build_with_specs(submodules, mla_down_proj_fusion=False)
        assert selected_specs[1] is submodules.mla_layer
        _assert_equal_with_partial_contents(submodules, baseline)

    def test_enabled_selects_prebuilt_fused_spec(self):
        """Flag on: construction selects the pre-built fused module and fused linear."""
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
        from megatron.core.transformer.identity_op import IdentityOp
        from megatron.core.transformer.multi_latent_attention import FusedMLASelfAttention

        submodules = self._fresh_submodules()
        _, selected_specs = self._build_with_specs(submodules, mla_down_proj_fusion=True)

        mla_spec = selected_specs[1]
        assert mla_spec is submodules.mla_fused_down_proj_layer
        assert mla_spec.submodules.input_layernorm is IdentityOp
        assert mla_spec.submodules.self_attention.module is FusedMLASelfAttention

        attn_submodules = mla_spec.submodules.self_attention.submodules
        assert attn_submodules.linear_qkv_down_proj is TELayerNormColumnParallelLinear
        assert attn_submodules.linear_q_down_proj is None
        assert attn_submodules.linear_kv_down_proj is None

    def test_enabled_does_not_mutate_input_submodules(self):
        """Selecting the fused variant must leave both input specs reusable."""
        from megatron.core.transformer.multi_latent_attention import (
            FusedMLASelfAttention,
            MLASelfAttention,
        )

        submodules = self._fresh_submodules()
        baseline = self._fresh_submodules()
        original_mla_module = submodules.mla_layer.submodules.self_attention.module
        original_q_down_proj = (
            submodules.mla_layer.submodules.self_attention.submodules.linear_q_down_proj
        )
        assert original_mla_module is MLASelfAttention  # sanity check of baseline

        model, selected_specs = self._build_with_specs(submodules, mla_down_proj_fusion=True)

        # Original is unchanged.
        assert submodules.mla_layer.submodules.self_attention.module is original_mla_module
        assert (
            submodules.mla_layer.submodules.self_attention.submodules.linear_q_down_proj
            is original_q_down_proj
        )
        _assert_equal_with_partial_contents(submodules, baseline)
        assert selected_specs[1] is not submodules.mla_layer
        assert selected_specs[1] is submodules.mla_fused_down_proj_layer
        assert isinstance(self._get_layer_with_mla(model).self_attention, FusedMLASelfAttention)

    def test_enabled_leaves_dsa_layer_alone(self):
        """MLA fusion must not rewrite the absorbed DSA attention specification."""
        from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
            AbsorbedMLASelfAttention,
        )
        from megatron.core.transformer.multi_latent_attention import FusedMLASelfAttention

        submodules = self._fresh_submodules()
        baseline = self._fresh_submodules()
        model, selected_specs = self._build_with_specs(
            submodules,
            mla_down_proj_fusion=True,
            pattern=f"M{Symbols.DS_ATTENTION}-",
            experimental_attention_variant="dsa",
            add_bias_linear=False,
            dsa_indexer_n_heads=8,
            dsa_indexer_head_dim=64,
            dsa_indexer_topk=32,
        )

        assert selected_specs[1] is submodules.dsa_layer
        assert isinstance(model.decoder.layers[1].self_attention, AbsorbedMLASelfAttention)
        assert not isinstance(model.decoder.layers[1].self_attention, FusedMLASelfAttention)
        # DSA's down projections must remain non-`None` (they're still used
        # via the unfused path).
        assert (
            submodules.dsa_layer.submodules.self_attention.submodules.linear_q_down_proj is not None
        )
        assert (
            submodules.dsa_layer.submodules.self_attention.submodules.linear_kv_down_proj
            is not None
        )
        _assert_equal_with_partial_contents(submodules, baseline)

    def test_enabled_leaves_non_mla_layers_alone(self):
        """Unrelated layer specs (mamba, attention, mlp) must survive unchanged."""
        submodules = self._fresh_submodules()
        baseline = self._fresh_submodules()
        _, selected_specs = self._build_with_specs(
            submodules, mla_down_proj_fusion=True, pattern="M*-"
        )

        assert selected_specs[0] is submodules.mamba_layer
        assert selected_specs[1] is submodules.attention_layer
        assert selected_specs[2] is submodules.mlp_layer
        _assert_equal_with_partial_contents(submodules, baseline)


class TestHybridWithDynamicInference:
    """Tests HybridModel with dynamic inference."""

    @torch.inference_mode()
    def setup_method(self, method):
        fp8_available, reason_for_no_fp8 = check_fp8_support()
        if not fp8_available:
            pytest.skip(reason_for_no_fp8)

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        model_config = TransformerConfig(
            num_layers=2,
            hidden_size=512,
            num_attention_heads=4,
            use_cpu_initialization=True,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp8="hybrid",
            fp8_recipe="tensorwise",
        )

        self.model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=128,
            max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
            hybrid_layer_pattern="M*",  # 1 Mamba, 1 attention
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        self.model = Float16Module(self.model.config, self.model)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_dynamic_inference_padding_with_fp8(self):
        """
        Tests that logits for padded tokens are zeroed out for fp8 inference.
        """
        self.model.cuda()
        self.model.eval()
        config = self.model.config

        mamba_inference_state_config = MambaInferenceStateConfig.from_model(self.model.module)

        inference_context = DynamicInferenceContext(
            model_config=self.model.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.model.module.max_sequence_length,
                buffer_size_gb=1.0,
                block_size_tokens=256,
                materialize_only_last_token_logits=False,
                mamba_inference_state_config=mamba_inference_state_config,
            ),
        )

        # Add a request with 10 tokens. Since 10 is not a multiple of 64 (TOKEN_ROUNDER),
        # this will create padding up to the padded length of 64.
        active_token_count = 10
        request = DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=torch.arange(0, active_token_count, dtype=torch.long, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        inference_context.add_request(request)

        # Prepares the context, including calculating the padded token count.
        inference_context.initialize_attention_state()

        assert inference_context.active_token_count == active_token_count
        assert inference_context.padded_active_token_count == DynamicInferenceContext.TOKEN_ROUNDER

        # Prepare inputs for the forward pass.
        padded_token_count = inference_context.padded_active_token_count
        input_ids, position_ids = inference_context.current_input_and_position_ids()

        # Run the forward pass with inference parameters.
        with InferenceMode.active():
            logits = self.model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                inference_context=inference_context,
                runtime_gather_output=True,
            )

        # Verify the output shape.
        assert logits.shape[0] == 1
        assert logits.shape[1] == padded_token_count
        assert logits.shape[2] == self.model.module.vocab_size

        # Extract the logits corresponding to the padding tokens (from index 10 to 63).
        padding_start_idx = inference_context.active_token_count
        padding_end_idx = inference_context.padded_active_token_count
        padding_logits = logits[0, padding_start_idx:padding_end_idx, :]

        # Assert that all padding logits are zero.
        assert torch.all(padding_logits == 0.0), "Logits for padding tokens are not all zero."


def _make_yarn_config(**kwargs):
    """Build a TransformerConfig with yarn positional embedding attributes."""
    cfg = TransformerConfig(
        num_layers=3,  # 1 Mamba layer, 1 attention layer, 1 MLP layer
        hidden_size=256,
        num_attention_heads=4,
        use_cpu_initialization=True,
        **kwargs,
    )
    # Yarn-specific attributes are set dynamically on the config (not TransformerConfig fields).
    cfg.yarn_rotary_scaling_factor = 2.0
    cfg.yarn_original_max_position_embeddings = 4
    cfg.yarn_beta_fast = 32.0
    cfg.yarn_beta_slow = 1.0
    cfg.yarn_mscale = 1.0
    cfg.yarn_mscale_all_dim = 0.0
    cfg.yarn_correction_range_round_to_int = True
    return cfg


class TestHybridModelWithYarn:
    """Tests for HybridModel with YaRN positional embeddings."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        model_config = _make_yarn_config()
        self.model = HybridModel(
            config=model_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=100,
            max_sequence_length=4,
            hybrid_layer_pattern="M*-",  # 1 Mamba, 1 attention, 1 MLP
            position_embedding_type='yarn',
            rotary_base=10000,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        assert isinstance(self.model, HybridModel)
        assert self.model.max_sequence_length == 4
        assert self.model.position_embedding_type == 'yarn'
        # YaRN creates a YarnRotaryEmbedding rather than a plain RotaryEmbedding.
        assert isinstance(self.model.rotary_pos_emb, YarnRotaryEmbedding)

    def test_forward(self):
        sequence_length = self.model.max_sequence_length
        micro_batch_size = 2

        self.model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = self.model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.model.vocab_size

    def test_inference(self):
        micro_batch_size = 2
        inference_context: BaseInferenceContext = StaticInferenceContext(
            max_batch_size=micro_batch_size, max_sequence_length=self.model.max_sequence_length
        )
        prompt_length = self.model.max_sequence_length - 1

        self.model.cuda()

        with InferenceMode.active():
            # load-context/first-output-token, step/generate
            for offset in (0, prompt_length):
                sequence_length = prompt_length if offset == 0 else 1
                inference_context.sequence_len_offset = offset

                data = list(range(sequence_length))
                input_ids = (
                    torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
                )
                position_ids = (
                    torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
                )
                attention_mask = torch.ones(
                    (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
                ).cuda()

                logits = self.model.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    inference_context=inference_context,
                    runtime_gather_output=True,
                )

                assert logits.shape[0] == micro_batch_size
                # StaticInferenceContext always sets materialize_only_last_token_logits=True.
                assert logits.shape[1] == 1
                assert logits.shape[2] == self.model.vocab_size
