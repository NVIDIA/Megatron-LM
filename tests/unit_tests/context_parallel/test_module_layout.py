# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Producer-to-compute-boundary contracts; real layer methods with mock collectives."""

from types import SimpleNamespace

import pytest
import torch

import megatron.core.context_parallel.module as cp_module
import megatron.core.models.hybrid.hybrid_block as hybrid_block_module
from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.core.context_parallel.module import (
    finalize_packed_seq_params,
    prepare_module_cp_input,
)
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.gpt.gpt_model import _has_prebuilt_thd_cp_route
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net.common import _GDNBase
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.transformer.module import TwoStageAttentionLayer
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer


def _group(size=2):
    return SimpleNamespace(size=lambda: size, rank=lambda: 0)


@pytest.mark.parametrize(
    "layout,pp,mbs,graph,dynamic,error",
    [
        ("zigzag", 2, 1, "none", False, "global_cp_layout"),
        ("contiguous", 2, 2, "none", False, "micro_batch_size"),
        ("contiguous", 2, 1, "none", False, None),
        ("zigzag", 1, 1, "transformer_engine", False, "CUDA graphs"),
        ("zigzag", 2, 1, "none", True, None),
    ],
)
def test_unscheduled_idm_boundary_contract(layout, pp, mbs, graph, dynamic, error):
    config = SimpleNamespace(
        global_cp_layout=layout,
        context_parallel_size=2,
        pipeline_model_parallel_size=pp,
        sequence_packing_scheduler=None,
        dynamic_context_parallel=dynamic,
        cuda_graph_impl=graph,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            cp_module.validate_idm_cp_boundary(config, ordinary_idm=True, micro_batch_size=mbs)
    else:
        cp_module.validate_idm_cp_boundary(config, ordinary_idm=True, micro_batch_size=mbs)


def _batch(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: group.rank())
    return get_batches_on_this_cp_rank(
        {
            "tokens": torch.arange(8).reshape(1, 8),
            "cu_seqlens": torch.tensor([[0, 0, 3, 8]], dtype=torch.int32),
            "max_seqlen": torch.tensor([5], dtype=torch.int32),
        },
        boundary_layout="contiguous",
        dynamic_cp=False,
        cp_group=_group(),
        additional_layouts=("zigzag",),
    )


def test_producer_prepares_acyclic_views_once(monkeypatch):
    batch = _batch(monkeypatch)
    source = batch.get_packed_seq_params()
    assert source.cp_layout_views is None  # Legacy graph metadata is unchanged.
    batch.prepare_module_layouts()
    params = batch.get_packed_seq_params()
    views = params.cp_layout_views
    assert views.plan is batch.thd_plan
    assert views.contiguous.cp_layout_views is None
    assert views.zigzag.cp_layout_views is None
    assert source.cp_layout_views is None
    assert params.seq_idx is source.seq_idx
    batch.prepare_module_layouts()
    assert batch.get_packed_seq_params() is params
    assert views.zigzag.cu_seqlens_q.tolist() == [0, 0, 3, 8]
    assert views.zigzag.cu_seqlens_q_padded.tolist() == [0, 0, 4, 12]
    # The producer's boundary max (5) is too short for the padded attention view (8).
    assert RotaryEmbedding.get_rotary_seq_len(None, None, None, None, None, params) == 8


def test_bridge_adapter_uses_the_same_route_builder(monkeypatch):
    batch = _batch(monkeypatch)
    params = batch.get_packed_seq_params()
    adapted = finalize_packed_seq_params(params, _group())
    assert params.cp_layout_views is None
    assert adapted.cp_layout_views.plan.contiguous_local_token_count == 4
    assert adapted.cp_layout_views.plan.zigzag_local_token_count == 6
    assert adapted.cu_seqlens_q.tolist() == [0, 0, 3, 8]
    assert finalize_packed_seq_params(adapted, _group()) is adapted


class _Attention(torch.nn.Module, TwoStageAttentionLayer):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x, **kwargs):
        self.seen.append((x.detach().clone(), kwargs["packed_seq_params"]))
        return x * 2, None

    def forward_pre_attn_and_core_attn(self, x, **kwargs):
        self.seen.append((x.detach().clone(), kwargs["packed_seq_params"]))
        return x * 2

    def forward_post_core_attn(self, x):
        return x, None


def _layer():
    layer = TransformerLayer.__new__(TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(
        global_cp_layout="contiguous",
        attention_cp_layout="zigzag",
        sequence_parallel=False,
        cuda_graph_impl="none",
        inference_fuse_tp_communication=False,
    )
    layer.pg_collection = SimpleNamespace(cp=_group(), tp=_group(1), tp_cp=None)
    layer.self_attention = _Attention()
    layer._run_input_layernorm = lambda x, **kwargs: (x, x, ())
    layer.supports_two_stage_attention = lambda: True
    layer.attention_bda_and_cross_attention = lambda out, residual, **kwargs: (
        out[0] + residual,
        None,
    )
    return layer


def test_mixed_gpt_uses_each_attention_consumers_layout():
    layer = _layer()
    layer.config.experimental_attention_variant = "gated_delta_net"
    layer.config.linear_attention_cp_layout = "contiguous"
    assert cp_module.attention_cp_layout(layer) == "zigzag"
    layer.self_attention.cp_input_layout = "contiguous"
    assert cp_module.attention_cp_layout(layer) == "contiguous"


@pytest.mark.parametrize("wide", [False, True])
def test_mamba_split_projection_restores_before_residual_write(wide):
    from megatron.core.ssm.mamba_layer import MambaLayer
    from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer

    cls = WideResidualMambaLayer if wide else MambaLayer
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    projection = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.copy_(torch.eye(2) * 3)
    bias = torch.tensor([1.0, 2.0])
    layer.mixer = SimpleNamespace(forward_post_core_attn=lambda x: (projection(x), bias))
    layer._apply_mixer_update = lambda out, state, **kwargs: out[0] + out[1] + state
    converter = SimpleNamespace(restore_output=lambda out: (out[0].flip(0), out[1]))
    x = torch.arange(8.0).reshape(4, 1, 2).requires_grad_()
    intermediate = cp_module.CPLayoutIntermediate(x.flip(0), converter)
    residual = torch.ones_like(x)
    output = (
        layer.forward_post_core_attn(intermediate, residual, residual)
        if wide
        else layer.forward_post_core_attn(intermediate, residual)
    )
    torch.testing.assert_close(output, x * 3 + residual + bias)
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 3))


@pytest.mark.parametrize("split", [False, True])
def test_real_layer_restores_before_bda_and_interleaved_calls(monkeypatch, split):
    calls = []

    def convert(x, **kwargs):
        calls.append((kwargs["source_partition_mode"], kwargs["target_partition_mode"]))
        return x.flip(0)

    monkeypatch.setattr(cp_module, "convert_cp_partition_mode", convert)
    layer = _layer()
    x = torch.arange(8.0).reshape(4, 1, 2).requires_grad_()
    if split:
        state1 = layer.forward_pre_attn_and_core_attn(x)
        state2 = layer.forward_pre_attn_and_core_attn(x + 10)
        y2, _ = layer.forward_post_core_attn(*state2)
        y, _ = layer.forward_post_core_attn(*state1)
        torch.testing.assert_close(y2, 3 * (x + 10))
    else:
        y, _ = layer._forward_attention(x)
    torch.testing.assert_close(layer.self_attention.seen[0][0], x.flip(0))
    torch.testing.assert_close(y, 3 * x)  # BDA saw the original residual ordering.
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 3))
    assert calls.count(("contiguous", "zigzag")) == (2 if split else 1)
    assert calls.count(("zigzag", "contiguous")) == (2 if split else 1)


def test_thd_boundary_selects_prebuilt_target_metadata(monkeypatch):
    batch = _batch(monkeypatch).prepare_module_layouts()
    params = batch.get_packed_seq_params()
    monkeypatch.setattr(cp_module, "convert_cp_partition_mode", lambda x, **kw: x)
    layer = _layer()
    _, target, reverse = prepare_module_cp_input(
        layer, torch.zeros(4, 1, 2), params, target_layout="zigzag"
    )
    assert target is params.cp_layout_views.zigzag
    assert reverse.thd_plan is batch.thd_plan
    assert params.cp_partition_mode == "contiguous"
    with pytest.raises(ValueError, match="producer-prebuilt"):
        prepare_module_cp_input(
            layer,
            torch.zeros(4, 1, 2),
            PackedSeqParams(qkv_format="thd", cp_partition_mode="contiguous"),
            target_layout="zigzag",
        )


def test_runtime_singleton_needs_no_route_or_communication():
    layer = _layer()
    params = PackedSeqParams(
        qkv_format="thd", cp_partition_mode="contiguous", cp_group=_group(1), local_cp_size=1
    )
    x = torch.ones(4, 1, 2)
    result, metadata, reverse = prepare_module_cp_input(layer, x, params, target_layout="zigzag")
    assert result is x and metadata is params and reverse is None


@pytest.mark.parametrize("rank", [0, 1])
def test_metadata_only_chunkwise_stack_uses_consumer_physical_lengths(monkeypatch, rank):
    """Exercise the stack's preparation and GDP's consumer check without GPU kernels."""
    batch = _batch(monkeypatch).prepare_module_layouts()
    params = finalize_packed_seq_params(batch.get_packed_seq_params("zigzag"), _group())
    group = SimpleNamespace(size=lambda: 2, rank=lambda: rank)
    stack = HybridStack.__new__(HybridStack)
    torch.nn.Module.__init__(stack)
    stack._has_custom_layers = False
    stack._has_linear_layer_with_chunkwise_cp = True
    stack.cp_group = group
    # Dev's HybridStack.__init__ sets the per-layer CP layout manager to None when
    # the stack has no explicit per-layer CP layouts, as in this metadata-only stack.
    stack._cp_layout_manager = None
    build_metadata = hybrid_block_module.build_packed_sequence_cp_metadata

    class ConsumerChecked(Exception):
        pass

    def check_consumer(*args, **kwargs):
        metadata = build_metadata(*args, **kwargs)
        # The converted contiguous activation has four tokens per CP rank,
        # even though the incoming zigzag view has six physical slots.
        GatedDeltaProductMixer._chunkwise_packed_metadata(
            None, params.cp_layout_views.contiguous, 4, metadata
        )
        assert metadata.local_seq_idx.tolist() == ([[1, 1, 1, 2]] if rank == 0 else [[2, 2, 2, 2]])
        assert metadata.local_cu_seqlens.tolist() == ([0, 3, 4] if rank == 0 else [0, 4])
        # Stop before downstream model execution; both real metadata methods ran.
        raise ConsumerChecked

    monkeypatch.setattr(hybrid_block_module, "build_packed_sequence_cp_metadata", check_consumer)
    with pytest.raises(ConsumerChecked):
        stack.forward(torch.zeros(6, 1, 2), None, packed_seq_params=params)


@pytest.mark.parametrize(
    "mode,linear_layout,tag,cp_size,needs_batch",
    [
        ("contiguous", "zigzag", None, 2, True),
        ("contiguous", "zigzag", "contiguous", 2, True),
        ("zigzag", "contiguous", None, 2, False),
        (None, "zigzag", "contiguous", 2, True),
        (None, "zigzag", None, 2, False),
        ("contiguous", "zigzag", "contiguous", 1, False),
    ],
)
def test_metadata_only_mtp_checks_the_actual_source_layout(
    mode, linear_layout, tag, cp_size, needs_batch
):
    """Missing batch views must not silently skip required MTP redistribution."""
    # The merged TransformerConfig always carries dev's linear_cp_layout. An explicit one is
    # the HybridStack boundary MTP receives, so it names the same layout as global_cp_layout.
    boundary = mode or linear_layout
    block = SimpleNamespace(
        config=SimpleNamespace(
            global_cp_layout=boundary,
            linear_cp_layout=boundary,
            _linear_cp_layout_explicit=True,
            attention_cp_layout="zigzag",
        ),
        cp_group=_group(cp_size),
        tp_group=_group(1),
        tp_cp_group=None,
        sequence_parallel=False,
    )
    hidden_states = torch.arange(8.0).reshape(4, 1, 2)
    params = None if tag is None else PackedSeqParams(qkv_format="thd", cp_partition_mode=tag)
    kwargs = dict(
        input_ids=torch.arange(4).reshape(1, 4),
        position_ids=torch.arange(4).reshape(1, 4),
        hidden_states=hidden_states,
        decoder_input=None,
        mhc_multistream=None,
        labels=None,
        loss_mask=None,
        mtp_input_mask=None,
        packed_seq_params=params,
        cp_batch=None,
    )
    if needs_batch:
        with pytest.raises(ValueError, match="cp_batch is required"):
            MultiTokenPredictionBlock.prepare_cp_layout(block, **kwargs)
    else:
        result = MultiTokenPredictionBlock.prepare_cp_layout(block, **kwargs)
        assert result.hidden_states is hidden_states
        assert result.packed_seq_params is params


@pytest.mark.parametrize("graph", ["local", "transformer_engine", "full_iteration"])
def test_new_thd_graph_boundary_is_rejected(monkeypatch, graph):
    params = _batch(monkeypatch).prepare_module_layouts().get_packed_seq_params()
    layer = _layer()
    layer.config.cuda_graph_impl = graph
    with pytest.raises(ValueError, match="CUDA graphs"):
        prepare_module_cp_input(layer, torch.zeros(4, 1, 2), params, target_layout="zigzag")


@pytest.mark.parametrize("script_name", ["pretrain_gpt", "pretrain_hybrid"])
@pytest.mark.parametrize("mode", ["contiguous", "zigzag"])
def test_pretrain_entry_prebuilds_module_views(monkeypatch, script_name, mode):
    import importlib

    script = importlib.import_module(script_name)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        global_cp_layout=mode,
        linear_attention_cp_layout=("zigzag" if script_name == "pretrain_hybrid" else "contiguous"),
        attention_cp_layout="zigzag",
        sequence_packing_scheduler=None,
        sequence_parallel=False,
        context_parallel_size=2,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=None,
        dynamic_context_parallel=False,
    )
    args = SimpleNamespace(
        sft=True,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
        micro_batch_size=1,
    )
    monkeypatch.setattr(script, "get_args", lambda: args)
    monkeypatch.setattr(
        script,
        "get_run_config",
        lambda: SimpleNamespace(
            model=SimpleNamespace(transformer=config),
            train=SimpleNamespace(micro_batch_size=1),
            data=SimpleNamespace(
                dataset=SimpleNamespace(sequence_length=8),
                has_cu_seqlens=lambda: True,
                creates_attention_mask=lambda: False,
                use_per_sequence_balancing=lambda: False,
            ),
        ),
    )
    monkeypatch.setattr(script, "is_first_or_last_pipeline_stage", lambda stage: True)
    monkeypatch.setattr(script, "mtp_on_this_rank_func", lambda **kwargs: False)
    monkeypatch.setattr(script.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(script.mpu, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(script.mpu, "get_tensor_model_parallel_group", lambda: _group(1))
    monkeypatch.setattr(script.mpu, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(script.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(script, "get_context_parallel_group", lambda: _group())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: group.rank())
    batch = {key: None for key in script.BATCH_KEYS}
    batch.update(
        tokens=torch.arange(8).view(1, 8),
        cu_seqlens=torch.tensor([[0, 3, 8]], dtype=torch.int32),
        max_seqlen=torch.tensor([5], dtype=torch.int32),
    )
    monkeypatch.setattr(script, "get_batch_on_this_tp_rank", lambda *args, **kw: batch)
    if script_name == "pretrain_hybrid":
        # A heterogeneous model can require a layout absent from the root config.
        result = script.get_batch(
            None,
            pg_collection=SimpleNamespace(pp=_group(1)),
            required_cp_layouts=("contiguous", "zigzag"),
        )
    else:
        result = script.get_batch(None, pg_collection=SimpleNamespace(pp=_group(1)))
    assert result.boundary_layout == mode
    params = result.get_packed_seq_params()
    assert params.cp_partition_mode == mode
    assert params.cp_layout_views.plan is result.thd_plan
    assert result.get_batch()["tokens"].tolist() == (
        [[0, 1, 2, 3]] if mode == "contiguous" else [[0, 0, 3, 4, 0, 0]]
    )


@pytest.mark.parametrize(
    "options,expected_layout",
    [
        ({}, "zigzag"),
        ({"linear_cp_mode": "chunkwise"}, "contiguous"),
        ({"linear_cp_mode": "chunkwise", "global_cp_layout": "zigzag"}, "zigzag"),
        ({"linear_attention_cp_layout": "contiguous"}, "contiguous"),
        ({"linear_cp_layout": "contiguous"}, "contiguous"),
        ({"linear_cp_mode": "chunkwise", "linear_attention_cp_layout": "zigzag"}, "zigzag"),
    ],
)
def test_config_resolution_drives_real_batch_partition(monkeypatch, options, expected_layout):
    config = TransformerConfig(num_layers=1, hidden_size=32, num_attention_heads=2, **options)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: group.rank())
    batch = get_batches_on_this_cp_rank(
        {"tokens": torch.arange(8).reshape(1, 8)},
        boundary_layout=cp_module.get_cp_boundary_layout(config),
        dynamic_cp=False,
        cp_group=_group(),
    )
    assert batch.get_batch()["tokens"].tolist() == (
        [[0, 1, 2, 3]] if expected_layout == "contiguous" else [[0, 1, 6, 7]]
    )
    assert config.linear_cp_layout == config.linear_attention_cp_layout
    assert config.cp_partition_mode == config.global_cp_layout


def test_conflicting_aliases_and_legacy_run_policy_fail_at_configuration():
    with pytest.raises(ValueError, match="Conflicting"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=2,
            linear_cp_layout="zigzag",
            linear_attention_cp_layout="contiguous",
        )
    with pytest.raises(ValueError, match="concrete layout"):
        TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=2, cp_partition_mode="auto"
        )


def _review_packed_params(packed, tag):
    if packed == "sbhd":
        return None
    return SimpleNamespace(
        qkv_format="thd",
        cp_partition_mode=tag,
        cp_layout_views=object() if packed == "thd_views" else None,
        cp_partition_route=object() if packed == "thd_route" else None,
    )


@pytest.mark.parametrize(
    "packed,admitted", [("sbhd", False), ("thd_views", False), ("thd_route", True)]
)
def test_gpt_mtp_layout_mismatch_admits_only_prebuilt_thd_routes(packed, admitted):
    """A mismatched unpacked CP2 batch must fail before MTP rolls contiguous tokens as zigzag."""
    # Global contiguous with zigzag attention and no linear layout: only a producer-prebuilt
    # THD route reaches GPTModel's MTP in its own layout; every other batch raises.
    assert _has_prebuilt_thd_cp_route(_review_packed_params(packed, "contiguous")) is admitted


@pytest.mark.parametrize(
    "packed,expected",
    [("sbhd", "contiguous"), ("thd_views", "contiguous"), ("thd_route", "zigzag")],
)
def test_chunkwise_linear_attention_converts_from_its_arrival_layout(packed, expected):
    """Chunkwise GDN/KDA convert once, from the layout their CP2 input arrives in."""
    # With a zigzag global layout the layer boundary has already converted SBHD and
    # view-backed THD input to contiguous. Converting again from the global layout would
    # reorder rank 0's tokens from [0, 1, 2, 3] to [0, 1, 4, 5].
    module = SimpleNamespace(
        cp_input_layout="contiguous", config=SimpleNamespace(cp_partition_mode="zigzag")
    )
    params = _review_packed_params(packed, "zigzag")
    assert _GDNBase._cp_module_input_layout(module, params) == expected


@pytest.mark.parametrize("tag", [None, "zigzag"])
def test_mtp_source_layout_follows_the_global_boundary_not_the_linear_alias(tag):
    """An explicit linear_cp_layout alias must not change the CP2 layout MTP reads."""
    # The producer builds the batch at global_cp_layout and the stack restores it there, so a
    # contiguous linear alias under zigzag global and attention layouts needs no MTP
    # redistribution and therefore no cp_batch.
    block = SimpleNamespace(
        config=SimpleNamespace(
            global_cp_layout="zigzag",
            linear_cp_layout="contiguous",
            _linear_cp_layout_explicit=True,
            attention_cp_layout="zigzag",
        ),
        cp_group=_group(2),
        tp_group=_group(1),
        tp_cp_group=None,
        sequence_parallel=False,
    )
    hidden_states = torch.arange(8.0).reshape(4, 1, 2)
    params = None if tag is None else PackedSeqParams(qkv_format="thd", cp_partition_mode=tag)
    result = MultiTokenPredictionBlock.prepare_cp_layout(
        block,
        input_ids=torch.arange(4).reshape(1, 4),
        position_ids=torch.arange(4).reshape(1, 4),
        hidden_states=hidden_states,
        decoder_input=None,
        mhc_multistream=None,
        labels=None,
        loss_mask=None,
        mtp_input_mask=None,
        packed_seq_params=params,
        cp_batch=None,
    )
    assert result.hidden_states is hidden_states
    assert result.packed_seq_params is params
