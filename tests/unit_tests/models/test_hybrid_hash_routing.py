# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import tensor_parallel
from megatron.core.context_parallel.utils import ContextParallelBatch
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_allocation import HybridLayerPattern, PipelineSplit
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols as LayerSymbols
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_model import (
    HybridModel,
    _get_hash_moe_layer_threshold,
    _validate_hash_moe_pipeline_placement,
)
from megatron.core.models.hybrid.layers.hybrid_layer import HybridLayer
from megatron.core.ssm.mlp_layer_config import MLPLayerConfig
from megatron.core.transformer.hyper_connection import HyperConnectionResidual
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, RecomputeInputs
from megatron.core.transformer.moe import router as router_module
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.typed_torch import copy_signature
from megatron.core.utils import WrappedTensor


class RecordingTransformerLayer(TransformerLayer):
    """Minimal TransformerLayer stand-in that records its call signature."""

    def __init__(self, layer_number=1, cuda_graph_impl="none", is_hash_layer=True):
        torch.nn.Module.__init__(self)
        self.layer_number = layer_number
        self.config = SimpleNamespace(cuda_graph_impl=cuda_graph_impl)
        self.mlp = SimpleNamespace(router=SimpleNamespace(is_hash_layer=is_hash_layer))
        self.calls = []
        self.used_cuda_graph = False
        if cuda_graph_impl == "local":
            self.cudagraph_manager = self._run_local_cuda_graph
        if cuda_graph_impl == "transformer_engine":
            self.te_cuda_graphs = [object()]

    @copy_signature(TransformerLayer.forward)
    def forward(self, hidden_states, **kwargs):
        self.calls.append(kwargs)
        return hidden_states, None

    def _te_cuda_graph_replay(self, *args, **kwargs):
        self.used_cuda_graph = True
        return self.forward(*args, **kwargs)

    def _run_local_cuda_graph(self, module, args, kwargs):
        assert module is self
        self.used_cuda_graph = True
        return self.forward(*args, **kwargs)


class RecordingHashMlpTransformerLayer(TransformerLayer):
    """Hybrid MOE-slot stand-in that exercises the wrapper's raw MLP fast path."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.layer_number = 1
        self.config = SimpleNamespace(
            bias_dropout_fusion=False,
            cuda_graph_impl="none",
            inference_fuse_tp_communication=False,
            enable_mhc_connections=True,
        )
        self.self_attention = IdentityOp()
        self.cross_attention = IdentityOp()
        self.mlp = torch.nn.Identity()
        self.mlp.router = SimpleNamespace(is_hash_layer=True)
        self.mlp_norm_manager = None
        self.hidden_dropout = 0.0
        self.recompute_pre_mlp_layernorm = False
        self.mhc_checkpoint_pre_mlp_layernorm = False
        self.calls = []

    def _forward_mlp_output_with_bias(
        self,
        hidden_states,
        inference_context=None,
        padding_mask=None,
        packed_seq_params=None,
        input_ids=None,
        mhc_recompute_manager=None,
    ):
        self.calls.append(
            {
                'inference_context': inference_context,
                'padding_mask': padding_mask,
                'packed_seq_params': packed_seq_params,
                'input_ids': input_ids,
                'mhc_recompute_manager': mhc_recompute_manager,
            }
        )
        return (torch.zeros_like(hidden_states), None), hidden_states


class RecordingNonTransformerLayer(torch.nn.Module):
    """Mamba-like layer whose signature deliberately excludes input_ids."""

    def __init__(self, layer_number=2):
        super().__init__()
        self.layer_number = layer_number
        self.num_calls = 0

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        *,
        packed_seq_params=None,
    ):
        self.num_calls += 1
        return hidden_states

    def forward_interface(self, hidden_states, aux_inputs):
        return self(hidden_states), LayerAuxOutputs()


class RecordingDecoder:
    forward_interface = HybridStack.forward_interface

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        hidden_states = kwargs['hidden_states']
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()
        return self.input_tensor if hidden_states is None else hidden_states


class RecordingMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward_interface(self, hidden_states, aux_inputs):
        self.calls.append((aux_inputs.padding_mask, aux_inputs.input_ids))
        return hidden_states, LayerAuxOutputs()


class SizeOneGroup:
    @staticmethod
    def size():
        return 1

    @staticmethod
    def rank():
        return 0


class PassthroughHyperConnection(torch.nn.Module):
    """Minimal mHC transform that lets the canonical wrapper execute on CPU."""

    def forward(self, hidden_states, **_kwargs):
        return hidden_states, hidden_states, hidden_states, hidden_states

    def fused_h_res_h_post_bda(self, _h_res, residual, _h_post, layer_output_with_bias, **_kwargs):
        return residual + layer_output_with_bias[0]


def wrap_with_passthrough_mhc(inner_layer):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_num_residual_streams=1,
        bias_dropout_fusion=False,
    )
    with mock.patch(
        "megatron.core.transformer.hyper_connection.HyperConnectionModule",
        return_value=PassthroughHyperConnection(),
    ):
        return HybridLayer(config, inner_layer, residual=HyperConnectionResidual)


def make_stack(layers, **config_overrides):
    """Use production stack/config initialization; replace only the expensive layers."""
    config = TransformerConfig(
        num_layers=len(layers),
        hidden_size=8,
        num_attention_heads=2,
        use_cpu_initialization=True,
        **config_overrides,
    )
    submodules = HybridStackSubmodules(attention_layer=IdentityOp, mamba_layer=IdentityOp)
    pattern = ''.join(
        LayerSymbols.ATTENTION if isinstance(layer, TransformerLayer) else LayerSymbols.MAMBA
        for layer in layers
    )
    group = SizeOneGroup()
    with mock.patch("megatron.core.models.hybrid.hybrid_block.build_module", side_effect=layers):
        return HybridStack(
            config=config,
            submodules=submodules,
            layer_config_list=validate_segment_layers(pattern, config),
            post_process=False,
            post_layer_norm=False,
            pg_collection=SimpleNamespace(pp=group, tp=group, cp=group, tp_cp=group),
        )


def run_stack(stack, input_ids):
    hidden_states = torch.randn(4, 2, 8, requires_grad=True)
    output = HybridStack.forward(
        stack, hidden_states=hidden_states, attention_mask=None, input_ids=input_ids
    )
    assert output.shape == hidden_states.shape
    return output


@pytest.mark.parametrize("recompute_method", [None, "uniform", "block"])
def test_hybrid_stack_shares_ids_across_eager_and_replay(monkeypatch, recompute_method):
    def checkpoint(function, _distribute_saved_activations, *args, tp_group=None):
        function(*args)
        return function(*args)

    monkeypatch.setattr(tensor_parallel, "checkpoint", checkpoint)
    hash_layer = RecordingTransformerLayer()
    learned_layer = RecordingTransformerLayer(layer_number=2, is_hash_layer=False)
    non_transformer_layer = RecordingNonTransformerLayer(layer_number=3)
    layers = [hash_layer, learned_layer, non_transformer_layer]
    options = {}
    if recompute_method:
        options = dict(
            recompute_granularity="full", recompute_method=recompute_method, recompute_num_layers=2
        )
    stack = make_stack(layers, **options)
    input_ids = torch.arange(8).reshape(2, 4)
    run_stack(stack, input_ids)

    for layer in (hash_layer, learned_layer):
        assert len(layer.calls) == (2 if recompute_method else 1)
        for call in layer.calls:
            assert call["input_ids"] is input_ids
    # Block recompute skips the third layer, uniform includes the final partial chunk.
    assert non_transformer_layer.num_calls == (2 if recompute_method == "uniform" else 1)


def test_hybrid_stack_preserves_absent_ids_as_none():
    transformer_layer = RecordingTransformerLayer()
    stack = make_stack([transformer_layer])

    run_stack(stack, input_ids=None)

    assert transformer_layer.calls[0]['input_ids'] is None


def test_hybrid_mhc_wrapper_passes_ids_and_recompute_manager_to_mlp_branch():
    inner_layer = RecordingHashMlpTransformerLayer()
    wrapped_layer = wrap_with_passthrough_mhc(inner_layer)
    manager = SimpleNamespace(is_last_layer_in_recompute_block=False)
    hidden_states = torch.randn(4, 2, 8, requires_grad=True)
    input_ids = torch.arange(8).reshape(2, 4)

    output, _ = wrapped_layer.forward_interface(
        hidden_states,
        AuxInputs(
            input_ids=input_ids,
            recompute=RecomputeInputs(
                residual_stream_context=ResidualStreamRecomputeContext(manager, False)
            ),
        ),
    )

    assert output.shape == hidden_states.shape
    assert inner_layer.calls[0]['input_ids'] is input_ids
    assert inner_layer.calls[0]['mhc_recompute_manager'] is manager


def test_hybrid_mhc_wrapper_discards_managed_pre_mlp_norm_checkpoint():
    inner_layer = RecordingHashMlpTransformerLayer()
    inner_layer.mhc_checkpoint_pre_mlp_layernorm = True
    inner_layer.pre_mlp_norm_checkpoint = mock.MagicMock()
    wrapped_layer = wrap_with_passthrough_mhc(inner_layer)
    manager = SimpleNamespace(is_last_layer_in_recompute_block=False)
    hidden_states = torch.randn(4, 2, 8, requires_grad=True)

    wrapped_layer.forward_interface(
        hidden_states,
        AuxInputs(
            recompute=RecomputeInputs(
                residual_stream_context=ResidualStreamRecomputeContext(manager, False)
            ),
            input_ids=torch.arange(8).reshape(2, 4),
        ),
    )

    inner_layer.pre_mlp_norm_checkpoint.discard_output_and_register_recompute.assert_called_once()


@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
def test_hybrid_stack_preserves_hash_ids_in_cuda_graph_signature(cuda_graph_impl):
    transformer_layer = RecordingTransformerLayer(cuda_graph_impl=cuda_graph_impl)
    stack = make_stack([transformer_layer])
    input_ids = torch.arange(8).reshape(2, 4)

    run_stack(stack, input_ids)

    assert transformer_layer.used_cuda_graph
    assert transformer_layer.calls[0]['input_ids'] is input_ids


@pytest.mark.parametrize("moe_num_hash_layers,expects_input_ids", [(0, False), (1, True)])
def test_hybrid_model_passes_ids_to_decoder_only_for_hash_routing(
    moe_num_hash_layers, expects_input_ids
):
    decoder = RecordingDecoder()
    config = SimpleNamespace(
        fine_grained_activation_offloading=False,
        moe_paged_stash=False,
        moe_num_hash_layers=moe_num_hash_layers,
        hash_moe_vocab_size=128,
        sequence_parallel=False,
        freeze_base_model_for_mtp=False,
    )
    model = SimpleNamespace(
        config=config,
        hybrid_layer_config_list=None,
        _has_custom_layers=False,
        decoder=decoder,
        position_embedding_type='none',
        pre_process=True,
        post_process=False,
        share_embeddings_and_output_weights=False,
        mtp_process=False,
        vocab_size=128,
    )
    input_ids = torch.arange(8).reshape(2, 4)
    hidden_states = torch.randn(4, 2, 8)

    output = HybridModel.forward(
        model,
        input_ids=input_ids,
        position_ids=torch.arange(4).repeat(2, 1),
        attention_mask=None,
        decoder_input=hidden_states,
    )

    assert output is hidden_states
    assert config.hash_moe_vocab_size == 128
    expected_input_ids = input_ids if expects_input_ids else None
    assert decoder.kwargs['input_ids'] is expected_input_ids


@pytest.mark.parametrize("pre_process", [True, False])
@pytest.mark.parametrize("inference", [False, True])
def test_hybrid_model_sequence_shards_hash_ids_with_decoder_input(
    monkeypatch, pre_process, inference
):
    decoder = RecordingDecoder()
    tp_group = object()
    scattered = []

    def fake_scatter(tensor, group):
        assert group is tp_group
        scattered.append(tensor)
        return tensor[: tensor.shape[0] // 2].contiguous()

    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.tensor_parallel."
        "scatter_to_sequence_parallel_region",
        fake_scatter,
    )
    model = SimpleNamespace(
        hybrid_layer_config_list=None,
        _has_custom_layers=False,
        config=SimpleNamespace(
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            moe_num_hash_layers=1,
            hash_moe_vocab_size=128,
            sequence_parallel=True,
            freeze_base_model_for_mtp=False,
        ),
        decoder=decoder,
        position_embedding_type="none",
        pre_process=pre_process,
        post_process=False,
        share_embeddings_and_output_weights=False,
        mtp_process=False,
        vocab_size=128,
        pg_collection=SimpleNamespace(tp=tp_group),
    )
    monkeypatch.setattr(InferenceMode, 'is_active', lambda: inference)
    input_ids = torch.arange(8).reshape(2, 4)
    padding_mask = torch.tensor([[False, True, False, True], [True, False, True, False]])
    hidden_states = torch.randn(2, 2, 8)
    decoder.input_tensor = hidden_states

    HybridModel.forward(
        model,
        input_ids=input_ids if pre_process else None,
        position_ids=torch.arange(4).repeat(2, 1),
        attention_mask=None,
        decoder_input=hidden_states if pre_process else None,
        padding_mask=padding_mask,
        runtime_gather_output=inference,
    )

    assert len(scattered) == (2 if pre_process else 1)
    if pre_process:
        assert torch.equal(decoder.kwargs["input_ids"], input_ids[:, :2])
    else:
        assert decoder.kwargs["input_ids"] is None
    assert torch.equal(decoder.kwargs["padding_mask"], padding_mask[:, :2])


def test_hybrid_model_scatters_embedding_for_sequence_parallel(monkeypatch):
    decoder = RecordingDecoder()
    tp_group = object()
    embeddings = torch.randn(4, 2, 8)
    local_embeddings = embeddings[:2].contiguous()
    embedding = mock.Mock(return_value=embeddings)
    embedding.scatter_to_sequence_parallel = False
    inference_context = SimpleNamespace(
        is_dynamic_batching=mock.Mock(return_value=True),
        num_speculative_tokens=0,
        zero_padding_tokens=mock.Mock(),
    )

    def fake_scatter(tensor, group):
        assert tensor is embeddings
        assert group is tp_group
        return local_embeddings

    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.tensor_parallel."
        "scatter_to_sequence_parallel_region",
        fake_scatter,
    )
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.InferenceMode.is_active", lambda: True
    )
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.is_using_quantization_scales",
        lambda _config: True,
    )
    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.get_pg_rank",
        lambda group: 3 if group is tp_group else None,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            moe_num_hash_layers=0,
            sequence_parallel=True,
            freeze_base_model_for_mtp=False,
            cuda_graph_impl="none",
            flash_decode=False,
        ),
        decoder=decoder,
        embedding=embedding,
        hybrid_layer_config_list=None,
        _has_custom_layers=False,
        position_embedding_type="none",
        pre_process=True,
        post_process=False,
        share_embeddings_and_output_weights=False,
        mtp_process=False,
        vocab_size=128,
        pg_collection=SimpleNamespace(tp=tp_group),
    )
    input_ids = torch.arange(8).reshape(2, 4)
    position_ids = torch.arange(4).repeat(2, 1)

    output = HybridModel.forward(
        model,
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=None,
        inference_context=inference_context,
        runtime_gather_output=True,
    )

    embedding.assert_called_once_with(input_ids=input_ids, position_ids=position_ids)
    inference_context.zero_padding_tokens.assert_called_once_with(
        local_embeddings, sequence_parallel_rank=3
    )
    assert isinstance(decoder.kwargs["hidden_states"], WrappedTensor)
    assert output is local_embeddings


@pytest.mark.parametrize("pre_process", [True, False])
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_hybrid_model_shards_each_layout_padding_mask(
    monkeypatch, pre_process, tp_rank, sequence_parallel
):
    decoder = RecordingDecoder()
    tp_group = object()

    def scatter(tensor, group):
        assert group is tp_group
        return tensor.chunk(2, dim=0)[tp_rank].contiguous()

    monkeypatch.setattr(
        "megatron.core.models.hybrid.hybrid_model.tensor_parallel."
        "scatter_to_sequence_parallel_region",
        scatter,
    )
    masks = {
        "contiguous": torch.tensor([[False, True, False, False, True, True, False, True]]),
        # A padded zigzag view may be longer than the contiguous view.
        "zigzag": torch.tensor(
            [[True, False, True, True, False, False, True, False, True, True, True, True]]
        ),
    }
    cp_batch = ContextParallelBatch(
        boundary_layout="contiguous",
        batches_by_layout={layout: {"padding_mask": mask} for layout, mask in masks.items()},
        packed_seq_params_by_layout={layout: None for layout in masks},
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            moe_num_hash_layers=0,
            sequence_parallel=sequence_parallel,
            global_cp_layout="contiguous",
            freeze_base_model_for_mtp=False,
        ),
        decoder=decoder,
        hybrid_layer_config_list=None,
        _has_custom_layers=False,
        position_embedding_type="none",
        pre_process=pre_process,
        post_process=False,
        share_embeddings_and_output_weights=False,
        mtp_process=False,
        pg_collection=SimpleNamespace(tp=tp_group),
    )
    hidden_states = torch.randn(4 if sequence_parallel else 8, 1, 8)
    decoder.input_tensor = hidden_states
    HybridModel.forward(
        model,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        decoder_input=hidden_states if pre_process else None,
        padding_mask=masks["contiguous"],
        cp_batch=cp_batch,
    )
    for layout, mask in masks.items():
        expected = mask.chunk(2, dim=1)[tp_rank] if sequence_parallel else mask
        torch.testing.assert_close(decoder.kwargs["padding_mask_by_layout"][layout], expected)
        # MTP and other consumers still need the original CP-only views.
        assert cp_batch.get_batch(layout)["padding_mask"] is mask


@pytest.mark.parametrize("pre_process", [True, False])
@pytest.mark.parametrize("cuda_graph_impl,flash_decode", [("local", False), ("none", True)])
def test_hybrid_static_inference_without_token_ids(pre_process, cuda_graph_impl, flash_decode):
    hidden_states = torch.randn(4, 2, 8)
    decoder = RecordingDecoder()
    decoder.input_tensor = None if pre_process else hidden_states
    model = SimpleNamespace(
        config=SimpleNamespace(
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            moe_num_hash_layers=0,
            sequence_parallel=False,
            freeze_base_model_for_mtp=False,
            cuda_graph_impl=cuda_graph_impl,
            flash_decode=flash_decode,
        ),
        decoder=decoder,
        hybrid_layer_config_list=None,
        _has_custom_layers=False,
        position_embedding_type="none",
        pre_process=pre_process,
        post_process=False,
        share_embeddings_and_output_weights=False,
        mtp_process=False,
    )
    inference_context = SimpleNamespace(
        is_static_batching=lambda: True, is_dynamic_batching=lambda: False, sequence_len_offset=7
    )
    with InferenceMode.active():
        output = HybridModel.forward(
            model,
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            decoder_input=hidden_states if pre_process else None,
            inference_context=inference_context,
            runtime_gather_output=True,
        )

    assert isinstance(decoder.kwargs['hidden_states'], WrappedTensor)
    assert decoder.kwargs['inference_context'] is inference_context
    assert output is hidden_states


def test_chunked_hash_moe_keeps_ids_and_padding_aligned():
    moe = RecordingMoE()
    layer = TransformerLayer.__new__(TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(
        mlp_chunks_for_prefill=1,
        mlp_chunks_for_training=2,
        transformer_impl="local",
        inference_fuse_tp_communication=False,
    )
    layer.mlp = moe
    layer.is_moe_layer = True
    layer.recompute_mlp = False
    hidden_states = torch.randn(4, 2, 8)
    input_ids = torch.arange(8).reshape(2, 4)
    padding_mask = torch.tensor(
        [[False, False, True, True], [False, True, False, True]], dtype=torch.bool
    )

    output, bias = layer._run_mlp(
        hidden_states, hidden_states, padding_mask, inference_context=None, input_ids=input_ids
    )

    assert bias is None
    assert torch.equal(output, hidden_states)
    assert len(moe.calls) == 2
    for idx, (seen_padding, seen_ids) in enumerate(moe.calls):
        assert torch.equal(seen_padding, padding_mask[:, idx * 2 : (idx + 1) * 2])
        assert torch.equal(seen_ids, input_ids[:, idx * 2 : (idx + 1) * 2])


def test_packed_hash_moe_unflattens_ids_in_hidden_state_order():
    layer = SimpleNamespace(is_moe_layer=True)
    hidden_states = torch.arange(8).reshape(8, 1, 1)
    input_ids = torch.arange(8).reshape(1, 8)

    hidden_states, _, input_ids, mbs = TransformerLayer._maybe_unflatten_for_moe(
        layer,
        hidden_states,
        padding_mask=None,
        input_ids=input_ids,
        packed_seq_params=SimpleNamespace(tokens_per_sample=4),
    )

    assert mbs == 2
    assert input_ids.shape == (2, 4)
    assert torch.equal(hidden_states.reshape(-1), input_ids.T.reshape(-1))


def test_hybrid_hash_moe_pp_does_not_require_explicit_pipeline_layout():
    config = TransformerConfig(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        num_moe_experts=4,
        moe_num_hash_layers=3,
        hash_moe_vocab_size=128,
        moe_token_dispatcher_type="alltoall",
        is_hybrid_model=True,
    )

    assert config.pipeline_model_parallel_layout is None

    with pytest.raises(AssertionError, match="pipeline_model_parallel_layout must be set"):
        TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            num_moe_experts=4,
            moe_num_hash_layers=3,
            hash_moe_vocab_size=128,
            moe_token_dispatcher_type="alltoall",
            is_hybrid_model=False,
        )


def test_hash_moe_threshold_counts_only_moe_positions():
    assert _get_hash_moe_layer_threshold("-E-E-E-E", 3) == 6


def test_hash_moe_threshold_counts_group_members_as_physical_layers():
    assert _get_hash_moe_layer_threshold("[M*E]|[M*E]", 1) == 3
    assert _get_hash_moe_layer_threshold("[M*E]|[M*E]", 2) == 6


def test_hash_moe_pipeline_placement_checks_grouped_moe_members():
    """A bracketed segment reaches the placement check as its physical layers."""
    grouped_layers = HybridLayerPattern.parse("[M*E]").layers
    with pytest.raises(ValueError, match=r"hash MoE layer\(s\) \[6\]"):
        _validate_hash_moe_pipeline_placement(
            grouped_layers, layer_offset=3, hash_moe_layer_threshold=6, pre_process=False
        )
    _validate_hash_moe_pipeline_placement(
        grouped_layers, layer_offset=3, hash_moe_layer_threshold=3, pre_process=False
    )


def test_hash_moe_threshold_rejects_count_larger_than_pattern():
    with pytest.raises(ValueError, match="exceeds the 2 MoE layers"):
        _get_hash_moe_layer_threshold("-E-E", 3)


def test_hash_moe_config_list_threshold_and_placement():
    config = TransformerConfig(
        num_layers=8,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
    )
    mlp = MLPLayerConfig.from_config(config)
    moe = MoELayerConfig.from_config(config)
    layers = [mlp, moe, PipelineSplit] * 4
    assert _get_hash_moe_layer_threshold(layers, 3) == 6
    with pytest.raises(ValueError, match="exceeds the 4 MoE layers"):
        _get_hash_moe_layer_threshold(layers, 5)
    _validate_hash_moe_pipeline_placement(
        [mlp, moe], layer_offset=6, hash_moe_layer_threshold=6, pre_process=False
    )
    with pytest.raises(ValueError, match="non-embedding stage contains hash MoE"):
        _validate_hash_moe_pipeline_placement(
            [mlp, moe], layer_offset=4, hash_moe_layer_threshold=6, pre_process=False
        )


def test_hash_moe_pipeline_placement_allows_later_learned_moe_stage():
    _validate_hash_moe_pipeline_placement(
        [LayerSymbols.MOE], layer_offset=6, hash_moe_layer_threshold=4, pre_process=False
    )

    with pytest.raises(ValueError, match="non-embedding stage contains hash MoE"):
        _validate_hash_moe_pipeline_placement(
            [LayerSymbols.MOE], layer_offset=4, hash_moe_layer_threshold=6, pre_process=False
        )


def test_hybrid_stack_marks_mtp_moe_and_propagates_mtp_depth(monkeypatch):
    import megatron.core.models.hybrid.hybrid_block as hybrid_block_module

    captured_build_kwargs = {}

    class _MtpMoEStub(torch.nn.Module):
        def __init__(self, layer_number, is_mtp_layer):
            super().__init__()
            self.layer_number = layer_number
            self.router = SimpleNamespace(is_mtp_layer=is_mtp_layer)

    def fake_build_module(_spec, **kwargs):
        captured_build_kwargs.update(kwargs)
        return _MtpMoEStub(layer_number=kwargs["layer_number"], is_mtp_layer=kwargs["is_mtp_layer"])

    monkeypatch.setattr(hybrid_block_module, "build_module", fake_build_module)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        use_cpu_initialization=True,
    )

    stack = HybridStack(
        config=config,
        submodules=HybridStackSubmodules(moe_layer=object()),
        layer_type_list=[LayerSymbols.MOE],
        post_process=False,
        pg_collection=SimpleNamespace(pp=object(), tp=object(), cp=SizeOneGroup(), tp_cp=object()),
        is_mtp_layer=True,
        mtp_layer_number=2,
    )

    assert captured_build_kwargs["is_mtp_layer"] is True
    assert stack.is_mtp_layer is True
    assert stack.mtp_layer_number == 2
    assert stack.layers[0].router.is_mtp_layer is True
    assert stack.layers[0].router.mtp_layer_number == 2


def test_mtp_layer_passes_its_depth_to_nested_hybrid_stack(monkeypatch):
    import megatron.core.models.hybrid.hybrid_block as hybrid_block_module
    import megatron.core.transformer.multi_token_prediction as mtp_module

    captured_stack_kwargs = {}

    class _IdentityNorm(torch.nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states

    class _RecordingHybridStack(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            captured_stack_kwargs.update(kwargs)
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

    monkeypatch.setattr(hybrid_block_module, "HybridStack", _RecordingHybridStack)
    monkeypatch.setattr(mtp_module, "build_module", lambda *_args, **_kwargs: torch.nn.Identity())

    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        use_cpu_initialization=True,
        mtp_num_layers=2,
    )
    submodules = MultiTokenPredictionLayerSubmodules(
        enorm=_IdentityNorm,
        hnorm=_IdentityNorm,
        layer_norm=_IdentityNorm,
        eh_proj=object(),
        mtp_model_layer=None,
    )

    layer = MultiTokenPredictionLayer(
        config=config,
        submodules=submodules,
        layer_number=2,
        pg_collection=SimpleNamespace(cp=None, tp=None, pp=SizeOneGroup()),
        mtp_layer_pattern="E",
        hybrid_submodules=HybridStackSubmodules(),
        hash_moe_layer_threshold=6,
    )

    assert layer.layer_number == 2
    assert captured_stack_kwargs["is_mtp_layer"] is True
    assert captured_stack_kwargs["mtp_layer_number"] == 2

    assert captured_stack_kwargs["hash_moe_layer_threshold"] == 6


def test_hybrid_mtp_aux_metric_uses_enclosing_depth_slot():
    """An internal `/WE` MoE logs to its MTP depth, not its Hybrid sublayer number."""
    router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(router)
    router.config = SimpleNamespace(mtp_num_layers=1, mtp_use_repeated_layer=False, num_layers=86)
    router.is_mtp_layer = True
    router.layer_number = 2
    router.mtp_layer_number = 1
    router.calculate_per_token_loss = False

    activation = torch.ones(2)
    tracker = mock.MagicMock()
    with mock.patch.object(router_module, "get_moe_metrics_tracker", return_value=tracker):
        router.attach_and_log_load_balancing_loss(
            activation,
            aux_loss_coeff=0.1,
            aux_loss=torch.tensor(0.5),
            aux_loss_name="seq_load_balancing_loss",
            reduce_group=mock.sentinel.reduce_group,
        )

    record_args = tracker.record.call_args.args
    assert record_args[2] == 87
    assert record_args[3] == 87


def test_hybrid_mtp_z_loss_metric_uses_enclosing_depth_slot():
    """Z-loss uses the MTP depth instead of an internal `/WE` sublayer number."""
    router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(router)
    router.config = SimpleNamespace(
        moe_z_loss_coeff=0.1, mtp_num_layers=1, mtp_use_repeated_layer=False, num_layers=86
    )
    router.is_mtp_layer = True
    router.layer_number = 2
    router.mtp_layer_number = 1
    router.calculate_per_token_loss = False
    router.tp_cp_group = SizeOneGroup()
    router.tp_dp_cp_group = mock.sentinel.tp_dp_cp_group

    tracker = mock.MagicMock()
    with mock.patch.object(router_module, "get_moe_metrics_tracker", return_value=tracker):
        router.apply_z_loss(torch.zeros(2, 2, requires_grad=True))

    record_args = tracker.record.call_args.args
    assert record_args[2] == 87
    assert record_args[3] == 87


@pytest.mark.parametrize("score_function", ["sigmoid", "sqrtsoftplus"])
def test_hash_top1_preserves_gate_weight_and_gradient(score_function):
    """Non-softmax top-1 hash routing must not normalize its only weight to one."""
    router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(router)
    router.score_function = score_function
    router.topk = 1
    router.num_experts = 2
    router.router_replay = None
    router.config = SimpleNamespace(
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
        moe_router_topk_scaling_factor=None,
    )
    router.tid2eid = torch.tensor([[0], [1]], dtype=torch.int32)

    logits = torch.tensor([[0.25, -0.5], [0.75, 0.5]], requires_grad=True)
    input_ids = torch.tensor([[0, 1]])
    routing_probs, _ = router._hash_routing(logits, input_ids)

    if score_function == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        scores = torch.nn.functional.softplus(logits).sqrt()
    expected = torch.zeros_like(logits).scatter(1, router.tid2eid.long(), scores.diag()[:, None])
    torch.testing.assert_close(routing_probs, expected)

    routing_probs.sum().backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad) == 2
