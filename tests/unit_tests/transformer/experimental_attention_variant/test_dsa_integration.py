# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Integration coverage for ordinary DSA and architecture-neutral enhancements."""

from argparse import ArgumentParser
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    _validate_dsa_index_share_pipeline_split,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import MultiModuleProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import (
    absorbed_mla as absorbed_mla_module,
)
from megatron.core.transformer.experimental_attention_variant import dsa as dsa_module
from megatron.core.transformer.experimental_attention_variant import dsa_kernels
from megatron.core.transformer.experimental_attention_variant import (
    dsa_logging as dsa_logging_module,
)
from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
    AbsorbedMLASelfAttention,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAttention,
    DSAttentionSubmodules,
    is_dsa_skip_topk_layer,
    source_dsa_compute_layer,
)
from megatron.training.argument_utils import _resolve_dsa_kernel_backend_cli_default
from megatron.training.arguments import _add_experimental_attention_variant_args


def _index_share_config():
    return SimpleNamespace(
        dsa_indexer_topk=8,
        dsa_indexer_topk_freq=4,
        dsa_indexer_skip_topk_offset=1,
        kv_channels=16,
        dynamic_context_parallel=False,
        attention_cp_layout="zigzag",
    )


def test_dsa_reexports_metric_logging_helper():
    """Keep the established DSA import path bound to the shared tracker class."""
    assert dsa_module.DSAIndexerLossLoggingHelper is dsa_logging_module.DSAIndexerLossLoggingHelper


def test_resolve_dsa_metric_pg_collection_single_module_and_legacy():
    """Single-module callers keep their collection and legacy callers keep fallback mode."""
    model_pg_collection = object()
    schedule_pg_collection = object()

    assert dsa_logging_module.resolve_dsa_metric_pg_collection(model_pg_collection) == (
        True,
        model_pg_collection,
    )
    assert dsa_logging_module.resolve_dsa_metric_pg_collection(
        model_pg_collection, schedule_pg_collection=schedule_pg_collection
    ) == (True, model_pg_collection)
    assert dsa_logging_module.resolve_dsa_metric_pg_collection(None) == (True, None)


def test_resolve_dsa_metric_pg_collection_multi_module():
    """Multi-module collections select the language model or exclude encoder-only ranks."""
    model_pg_collection = object()
    language_pg_collection = object()
    language_schedule = MultiModuleProcessGroupCollection(
        module_pgs={"language": language_pg_collection}, language_model_module_name="language"
    )
    encoder_only_schedule = MultiModuleProcessGroupCollection(
        module_pgs={"encoder": object()}, language_model_module_name=None
    )

    assert dsa_logging_module.resolve_dsa_metric_pg_collection(
        model_pg_collection, schedule_pg_collection=language_schedule
    ) == (True, language_pg_collection)
    assert dsa_logging_module.resolve_dsa_metric_pg_collection(language_schedule) == (
        True,
        language_pg_collection,
    )
    assert dsa_logging_module.resolve_dsa_metric_pg_collection(
        model_pg_collection, schedule_pg_collection=encoder_only_schedule
    ) == (False, None)
    assert dsa_logging_module.resolve_dsa_metric_pg_collection(encoder_only_schedule) == (
        False,
        None,
    )


def test_index_share_schedule_and_pipeline_split_validation():
    assert not is_dsa_skip_topk_layer(1, 1, 4)
    assert is_dsa_skip_topk_layer(2, 1, 4)
    assert is_dsa_skip_topk_layer(4, 1, 4)
    assert source_dsa_compute_layer(4, 1, 4) == 1
    assert source_dsa_compute_layer(6, 1, 4) == 5

    with pytest.raises(ValueError, match="layer_number"):
        is_dsa_skip_topk_layer(0, 0, 1)
    with pytest.raises(ValueError, match="skip_topk_offset"):
        is_dsa_skip_topk_layer(1, -1, 1)
    with pytest.raises(ValueError, match="topk_freq"):
        is_dsa_skip_topk_layer(1, 0, 0)

    config = SimpleNamespace(
        experimental_attention_variant="dsa",
        dsa_indexer_topk_freq=4,
        dsa_indexer_skip_topk_offset=1,
    )
    _validate_dsa_index_share_pipeline_split(config, [0, 1, 2, 3])
    with pytest.raises(RuntimeError, match="pipeline split is invalid"):
        _validate_dsa_index_share_pipeline_split(config, [1, 2, 3, 4])


def test_mtp_layer_number_offsets_index_share_schedule():
    """An MTP DSA layer must share top-k against its global expanded layer number."""
    config = SimpleNamespace(
        num_layers=8,
        dsa_indexer_topk=4,
        dsa_indexer_topk_freq=4,
        dsa_indexer_skip_topk_offset=1,
        kv_channels=16,
        dynamic_context_parallel=False,
        attention_cp_layout="zigzag",
    )
    pg_collection = SimpleNamespace(tp=None, cp=None)

    attention = DSAttention(
        config=config,
        submodules=DSAttentionSubmodules(indexer=object()),
        layer_number=2,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type="all_gather",
        pg_collection=pg_collection,
        is_mtp_layer=True,
    )

    assert attention.layer_number == 10
    assert attention.skip_topk
    assert attention.source_layer == 9
    assert attention.indexer is None


def test_index_share_skip_layer_uses_request_scoped_holders(monkeypatch):
    def fail_build_module(*_args, **_kwargs):
        raise AssertionError("skip layers must not build indexer modules")

    monkeypatch.setattr(
        "megatron.core.transformer.experimental_attention_variant.dsa.build_module",
        fail_build_module,
    )
    config = _index_share_config()
    attention = DSAttention(
        config=config,
        submodules=DSAttentionSubmodules(indexer=object()),
        layer_number=2,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        softmax_scale=1.0,
        pg_collection=SimpleNamespace(tp=None, cp=None),
    )

    assert attention.skip_topk
    assert attention.indexer is None
    assert attention.source_layer == 1

    packed_seq_params = PackedSeqParams(qkv_format="thd")
    attention_mask = torch.empty(1)
    topk_holder = attention._get_index_share_topk_holder(packed_seq_params, attention_mask)
    length_holder = attention._get_index_share_topk_length_holder(packed_seq_params, attention_mask)

    assert topk_holder is getattr(packed_seq_params, DSAttention._HOLDER_ATTR)
    assert length_holder is getattr(packed_seq_params, DSAttention._LENGTH_HOLDER_ATTR)
    assert not hasattr(attention_mask, DSAttention._HOLDER_ATTR)
    assert not hasattr(config, DSAttention._HOLDER_ATTR)


def test_backward_dw_flushes_only_an_owned_indexer():
    flushes = []
    attention = SimpleNamespace(
        indexer=SimpleNamespace(backward_dw=lambda: flushes.append("indexer"))
    )

    DSAttention.backward_dw(attention)
    assert flushes == ["indexer"]

    attention.indexer = None
    DSAttention.backward_dw(attention)
    assert flushes == ["indexer"]


def test_indexer_loss_autograd_surface_is_owned_by_dsa():
    assert issubclass(dsa_module.FusedDSAIndexerLoss, torch.autograd.Function)
    assert not hasattr(dsa_module, "OrdinaryFusedDSAIndexerLoss")
    assert not hasattr(dsa_module, "DSv4FusedDSAIndexerLoss")


def test_ordinary_dsa_kernels_selection_cache_and_import_errors(monkeypatch):
    config = SimpleNamespace(attention_backend="auto", dsa_kernel_backend="none")
    assert dsa_kernels._get_backend_module_name(config) is None
    assert not dsa_kernels.use_fused_dsa_kernels(config)

    config.dsa_kernel_backend = "tilelang"
    assert (
        dsa_kernels._get_backend_module_name(config)
        == "megatron.core.transformer.experimental_attention_variant.dsa_tilelang_kernels"
    )
    assert dsa_kernels.use_fused_dsa_kernels(config)

    config.dsa_kernel_backend = "cudnn"
    assert (
        dsa_kernels._get_backend_module_name(config)
        == "megatron.core.transformer.experimental_attention_variant.dsa_cudnn_kernels"
    )
    config.attention_backend = "unfused"
    assert not dsa_kernels.use_fused_dsa_kernels(config)

    config.attention_backend = "auto"
    config.dsa_kernel_backend = "invalid"
    with pytest.raises(ValueError, match="dsa_kernel_backend"):
        dsa_kernels._get_backend_module_name(config)

    config.dsa_kernel_backend = "tilelang"
    fake_backend = SimpleNamespace()
    imported = []

    def fake_import_module(module_name):
        imported.append(module_name)
        return fake_backend

    monkeypatch.setattr(dsa_kernels, "import_module", fake_import_module)
    monkeypatch.setattr(dsa_kernels, "_BACKEND", None)
    monkeypatch.setattr(dsa_kernels, "_BACKEND_SELECTION", None)
    assert dsa_kernels._load_backend(config) is fake_backend
    assert dsa_kernels._load_backend(config) is fake_backend
    assert imported == [
        "megatron.core.transformer.experimental_attention_variant.dsa_tilelang_kernels"
    ]

    config.dsa_kernel_backend = "cudnn"
    monkeypatch.setattr(
        dsa_kernels,
        "import_module",
        lambda _module_name: (_ for _ in ()).throw(OSError("missing backend")),
    )
    with pytest.raises(RuntimeError, match="Failed to import DSA kernel backend"):
        dsa_kernels._load_backend(config)


def test_deprecated_dsa_kernel_fusion_cli_has_no_implicit_true_default():
    parser = ArgumentParser()
    _add_experimental_attention_variant_args(parser)

    args = parser.parse_args([])
    assert args.apply_dsa_kernel_fusion is None

    args = parser.parse_args(["--no-dsa-kernel-fusion"])
    assert args.apply_dsa_kernel_fusion is False


def test_dsa_kernel_backend_cli_flag_and_effective_default():
    parser = ArgumentParser()
    _add_experimental_attention_variant_args(parser)

    assert parser.parse_args([]).dsa_kernel_backend is None
    assert parser.parse_args(["--dsa-kernel-backend", "cudnn"]).dsa_kernel_backend == "cudnn"
    with pytest.raises(SystemExit):
        parser.parse_args(["--dsa-kernel-backend", "bogus"])

    def resolve(variant=None, backend=None, legacy=None, linear_attention_type=None):
        args = SimpleNamespace(apply_dsa_kernel_fusion=legacy)
        kw_args = {
            "dsa_kernel_backend": backend,
            "experimental_attention_variant": variant,
            "linear_attention_type": linear_attention_type,
        }
        _resolve_dsa_kernel_backend_cli_default(args, kw_args)
        return kw_args["dsa_kernel_backend"]

    # dsv4_hybrid keeps the historical fused-by-default CLI behavior.
    assert resolve(variant="dsv4_hybrid") == "cudnn"
    assert resolve(linear_attention_type="dsv4_hybrid") == "cudnn"
    # Explicit values and the deprecated switch always win over the default.
    assert resolve(variant="dsv4_hybrid", backend="none") == "none"
    assert resolve(variant="dsv4_hybrid", backend="cudnn") == "cudnn"
    assert resolve(variant="dsv4_hybrid", legacy=False) == "none"
    # Every other configuration defaults to "none".
    assert resolve(variant="dsa") == "none"
    assert resolve() == "none"

    # kw_args without the field (non-CLI callers) are left untouched.
    untouched = {"experimental_attention_variant": "dsv4_hybrid"}
    _resolve_dsa_kernel_backend_cli_default(SimpleNamespace(), untouched)
    assert "dsa_kernel_backend" not in untouched


def test_ordinary_dsa_kernels_dependency_validation(monkeypatch):
    from megatron.core import utils as core_utils

    core_utils._validate_dsa_kernel_backend_dependencies("none")
    with pytest.raises(ValueError, match="dsa_kernel_backend"):
        core_utils._validate_dsa_kernel_backend_dependencies("invalid")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        core_utils._validate_dsa_kernel_backend_dependencies("tilelang")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        core_utils, "_missing_tilelang_dsa_kernel_dependencies", lambda: ["TileLang SparseMLA"]
    )
    with pytest.raises(ValueError, match="TileLang SparseMLA"):
        core_utils._validate_dsa_kernel_backend_dependencies("tilelang")

    monkeypatch.setattr(core_utils, "_missing_tilelang_dsa_kernel_dependencies", lambda: [])
    core_utils._validate_dsa_kernel_backend_dependencies("tilelang")

    monkeypatch.setattr(core_utils, "_missing_cudnn_dsa_kernel_dependencies", lambda: ["flash_mla"])
    with pytest.raises(ValueError, match="flash_mla"):
        core_utils._validate_dsa_kernel_backend_dependencies("cudnn")


def test_checkpointed_absorbed_attention_keeps_metadata_out_of_tensor_args(monkeypatch):
    packed_seq_params = PackedSeqParams(qkv_format="thd")
    checkpoint_args = None

    def fake_checkpoint(run_function, distribute_saved_activations, *args):
        nonlocal checkpoint_args
        del distribute_saved_activations
        checkpoint_args = args
        assert all(torch.is_tensor(arg) for arg in args)
        return run_function(*args)

    class CoreAttention(torch.nn.Module):
        def forward(self, query, key, *, value, attention_mask, **kwargs):
            del query, key, value, attention_mask
            assert kwargs["packed_seq_params"] is packed_seq_params
            assert kwargs["position_ids"] is None
            return kwargs["x"]

    dummy_attention = SimpleNamespace(
        attn_mask_type=AttnMaskType.causal,
        core_attention=CoreAttention(),
        pg_collection=SimpleNamespace(cp=None, tp=None),
        # core_attention_checkpoint(): tensor_parallel.checkpoint outside chunk-wise graphs.
        config=SimpleNamespace(cuda_graph_impl="none"),
    )
    monkeypatch.setattr(absorbed_mla_module.tensor_parallel, "checkpoint", fake_checkpoint)

    hidden_states = torch.randn(4, 1, 8)
    output = AbsorbedMLASelfAttention._checkpointed_attention_forward(
        dummy_attention,
        q_absorbed=torch.randn(4, 1, 2, 8),
        k_compressed=torch.randn(4, 1, 1, 8),
        hidden_states=hidden_states,
        q_compressed=torch.randn(4, 1, 8),
        attention_mask=torch.empty(1),
        up_v_weight=torch.randn(2, 4, 4),
        position_ids=None,
        packed_seq_params=packed_seq_params,
    )

    assert checkpoint_args is not None
    assert all(arg is not packed_seq_params for arg in checkpoint_args)
    assert all(arg is not None for arg in checkpoint_args)
    assert output is hidden_states


def test_absorbed_mla_forward_uses_and_restores_dynamic_cp_group(monkeypatch):
    original_cp_group = SimpleNamespace(size=lambda: 1)
    dynamic_cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    pg_collection = SimpleNamespace(cp=original_cp_group, tp=None)
    observed_groups = []
    checkpoint_call = {}

    hidden_states = torch.randn(4, 1, 6)
    q_absorbed = torch.randn(4, 1, 2, 2)
    kv_compressed = torch.randn(4, 1, 1, 2)
    q_compressed = torch.randn(4, 1, 2)
    v_up_weight = torch.randn(2, 3, 2)

    def get_query_key_value_tensors(
        hidden_states_arg, key_value_states, packed_seq_params, inference_context=None
    ):
        del hidden_states_arg, key_value_states, packed_seq_params, inference_context
        observed_groups.append(pg_collection.cp)
        return q_absorbed, kv_compressed, q_compressed

    class CoreAttention:
        consumes_absorbed_v_up_projection = True

        def __call__(self, query, key, **kwargs):
            del query, key
            observed_groups.append(pg_collection.cp)
            return kwargs["x"]

    def linear_proj(core_attn_out):
        observed_groups.append(pg_collection.cp)
        return core_attn_out, None

    def fake_checkpoint(run_function, distribute_saved_activations, *args):
        del distribute_saved_activations
        checkpoint_call["run_function"] = run_function
        checkpoint_call["args"] = args
        return run_function(*args)

    monkeypatch.setattr(absorbed_mla_module.tensor_parallel, "checkpoint", fake_checkpoint)

    dummy_attention = SimpleNamespace(
        training=True,
        cache_mla_latents=False,
        pg_collection=pg_collection,
        get_query_key_value_tensors=get_query_key_value_tensors,
        _get_v_up_weight=lambda: v_up_weight,
        checkpoint_core_attention=True,
        core_attention=CoreAttention(),
        attn_mask_type=AttnMaskType.causal,
        num_attention_heads_per_partition=2,
        config=SimpleNamespace(
            kv_lora_rank=2,
            v_head_dim=3,
            tensor_model_parallel_size=1,
            context_parallel_size=1,
            dynamic_context_parallel=True,
        ),
        recompute_up_proj=False,
        linear_gate=None,
        linear_proj=linear_proj,
        _mla_projection_context=lambda **_: nullcontext(),
    )
    dummy_attention._checkpointed_attention_forward = lambda *args, **kwargs: (
        AbsorbedMLASelfAttention._checkpointed_attention_forward(dummy_attention, *args, **kwargs)
    )
    packed_seq_params = PackedSeqParams(
        qkv_format="thd", local_cp_size=2, cp_group=dynamic_cp_group
    )

    output, bias = AbsorbedMLASelfAttention.forward(
        dummy_attention, hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
    )

    assert bias is None
    assert output is hidden_states
    assert observed_groups == [dynamic_cp_group, dynamic_cp_group, dynamic_cp_group]
    assert pg_collection.cp is original_cp_group

    replayed = checkpoint_call["run_function"](*checkpoint_call["args"])
    assert replayed is hidden_states
    assert observed_groups[-1] is dynamic_cp_group
    assert pg_collection.cp is original_cp_group


@pytest.mark.parametrize("target_layout", ["combined", "split"])
def test_absorbed_mla_loads_combined_and_split_kv_up_checkpoints(monkeypatch, target_layout):
    dummy_attention = object.__new__(AbsorbedMLASelfAttention)
    dummy_attention.num_attention_heads_per_partition = 2
    dummy_attention.config = SimpleNamespace(qk_head_dim=2, v_head_dim=3, kv_lora_rank=4)
    dummy_attention._uses_combined_kv_up_projection = target_layout == "combined"

    prefix = "self_attention."
    k_weight = torch.arange(2 * 2 * 4, dtype=torch.float32).view(2 * 2, 4)
    v_weight = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2 * 3, 4)
    combined_weight = (
        torch.cat((k_weight.view(2, 2, 4), v_weight.view(2, 3, 4)), dim=1)
        .contiguous()
        .view(2 * (2 + 3), 4)
    )
    extra_state = torch.empty(0)
    if target_layout == "combined":
        state_dict = {
            f"{prefix}linear_k_up_proj.weight": k_weight.clone(),
            f"{prefix}linear_v_up_proj.weight": v_weight.clone(),
            f"{prefix}linear_k_up_proj._extra_state": extra_state,
            f"{prefix}linear_v_up_proj._extra_state": extra_state.clone(),
        }
    else:
        state_dict = {
            f"{prefix}linear_kv_up_proj.weight": combined_weight.clone(),
            f"{prefix}linear_kv_up_proj._extra_state": extra_state,
        }

    captured_state_dict = {}

    def fake_super_load(self, state_dict, *args, **kwargs):
        del self, args, kwargs
        captured_state_dict.update(state_dict)

    monkeypatch.setattr(absorbed_mla_module.Attention, "_load_from_state_dict", fake_super_load)
    AbsorbedMLASelfAttention._load_from_state_dict(
        dummy_attention, state_dict, prefix, {}, True, [], [], []
    )

    if target_layout == "combined":
        torch.testing.assert_close(
            captured_state_dict[f"{prefix}linear_kv_up_proj.weight"], combined_weight
        )
        assert f"{prefix}linear_k_up_proj.weight" not in captured_state_dict
        assert f"{prefix}linear_v_up_proj.weight" not in captured_state_dict
        assert f"{prefix}linear_kv_up_proj._extra_state" in captured_state_dict
    else:
        torch.testing.assert_close(
            captured_state_dict[f"{prefix}linear_k_up_proj.weight"], k_weight
        )
        torch.testing.assert_close(
            captured_state_dict[f"{prefix}linear_v_up_proj.weight"], v_weight
        )
        assert f"{prefix}linear_kv_up_proj.weight" not in captured_state_dict
        assert f"{prefix}linear_k_up_proj._extra_state" in captured_state_dict
        assert f"{prefix}linear_v_up_proj._extra_state" in captured_state_dict


def test_indexer_loss_tracker_grows_for_mtp_layer_numbers():
    """MTP-expanded hybrid layer numbers must not overrun the base-model tracker."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    reduce_group = object()
    avg_group = object()
    helper.tracker.clear()
    helper.tracker["values"] = torch.tensor([1.0, 2.0])

    try:
        helper.save_loss_to_tracker(
            loss=torch.tensor(3.0),
            layer_number=5,
            num_layers=2,
            reduce_group=reduce_group,
            avg_group=avg_group,
        )

        torch.testing.assert_close(
            helper.tracker["values"], torch.tensor([1.0, 2.0, 0.0, 0.0, 3.0])
        )
        assert helper.tracker["reduce_group"] is reduce_group
        assert helper.tracker["avg_group"] is avg_group
    finally:
        helper.tracker.clear()


def test_dynamic_cp_tracker_preserves_nominal_global_batch_weighting(monkeypatch):
    """The production tracker gives mixed effective-CP samples equal weight."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    configured_cp_size = 4
    parent_size = 8
    configured_dp_size = parent_size // configured_cp_size
    # The scheduler repacks fourteen nominal samples into four physical microbatches:
    # eight CP1 samples, four CP2 samples, then two CP8 samples. CP8 intentionally exceeds
    # the configured/static CP width and proves the multiplier is not effective logical CP.
    cp1_local_sums = torch.arange(1, 9, dtype=torch.float32)
    cp2_local_sums = torch.arange(1, 9, dtype=torch.float32)
    cp8_first_local_sums = torch.arange(1, 9, dtype=torch.float32)
    cp8_second_local_sums = torch.arange(2, 10, dtype=torch.float32)
    scheduled_local_sums = (
        cp1_local_sums,
        cp2_local_sums,
        cp8_first_local_sums,
        cp8_second_local_sums,
    )
    expected_sample_sums = torch.cat(
        (
            cp1_local_sums,
            cp2_local_sums.reshape(-1, 2).sum(dim=1),
            cp8_first_local_sums.sum().reshape(1),
            cp8_second_local_sums.sum().reshape(1),
        )
    )

    rank_totals = torch.stack(scheduled_local_sums).sum(dim=0)
    nominal_num_microbatches = expected_sample_sums.numel() // configured_dp_size
    pp_group = object()
    parent_dp_cp_group = object()
    calls = []
    logged = []
    helper.tracker.clear()
    helper.tracker.update(
        {"values": rank_totals[:1].clone(), "agreed_size": 1, "agreed_size_pp_group": pp_group}
    )

    def all_reduce(tensor, op=None, group=None):
        calls.append((group, op))
        if group is parent_dp_cp_group:
            torch.testing.assert_close(tensor, rank_totals[:1] * configured_cp_size)
            tensor.fill_(rank_totals.sum() * configured_cp_size / parent_size)

    class Writer:
        @staticmethod
        def add_scalar(name, value, iteration):
            logged.append((name, value.clone(), iteration))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    try:
        helper.track_indexer_metrics(
            loss_scale=1 / nominal_num_microbatches,
            iteration=3,
            writer=Writer(),
            num_layers=1,
            num_indexer_layers=1,
            dynamic_cp_parent_group=parent_dp_cp_group,
            configured_cp_size=configured_cp_size,
            pp_group=pp_group,
        )

        assert calls == [(pp_group, None), (parent_dp_cp_group, torch.distributed.ReduceOp.AVG)]
        assert logged[0][0] == "indexer loss"
        torch.testing.assert_close(logged[0][1], expected_sample_sums.mean())
        assert logged[0][2] == 3
        torch.testing.assert_close(helper.tracker["values"], torch.zeros(1))
    finally:
        helper.tracker.clear()


def test_static_indexer_logging_preserves_group_updates():
    """Static logging retains its historical last-writer group behavior."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    first_group = object()
    second_group = object()
    helper.tracker.clear()

    try:
        helper.save_loss_to_tracker(
            loss=torch.tensor(1.0, device="cuda"),
            layer_number=1,
            num_layers=1,
            avg_group=first_group,
        )
        helper.save_loss_to_tracker(
            loss=torch.tensor(1.0, device="cuda"),
            layer_number=1,
            num_layers=1,
            avg_group=second_group,
        )

        torch.testing.assert_close(
            helper.tracker["values"], helper.tracker["values"].new_tensor([2.0])
        )
        assert helper.tracker["avg_group"] is second_group
    finally:
        helper.tracker.clear()


def test_dynamic_cp_indexer_reduction_ignores_stale_logical_groups(monkeypatch):
    """Dynamic reduction always uses the stable parent rather than last-writer metadata."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    pp_group = object()
    parent_dp_cp_group = object()
    stale_logical_cp_group = object()
    dp_group = object()
    calls = []
    helper.tracker.clear()
    helper.tracker.update(
        {
            "values": torch.tensor([3.0]),
            "agreed_size": 1,
            "agreed_size_pp_group": pp_group,
            # Dynamic reduction must ignore last-writer metadata from either DSA or CSA.
            "reduce_group": stale_logical_cp_group,
            "avg_group": stale_logical_cp_group,
        }
    )

    monkeypatch.setattr(
        dsa_logging_module.parallel_state,
        "get_pipeline_model_parallel_group",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected global PP lookup")),
    )
    monkeypatch.setattr(
        dsa_logging_module.parallel_state,
        "get_data_parallel_group",
        lambda with_context_parallel: (_ for _ in ()).throw(
            AssertionError("unexpected global DP lookup")
        ),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: calls.append((group, op)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    try:
        helper.reduce_loss_in_tracker(
            num_layers=1,
            dynamic_cp_parent_group=parent_dp_cp_group,
            configured_cp_size=4,
            pp_group=pp_group,
            dp_group=dp_group,
        )

        torch.testing.assert_close(helper.tracker["values"], torch.tensor([12.0]))
        assert [group for group, _ in calls] == [pp_group, parent_dp_cp_group]
        assert calls[1][1] == torch.distributed.ReduceOp.AVG
        assert all(group is not dp_group for group, _ in calls)
        assert all(group is not stale_logical_cp_group for group, _ in calls)
    finally:
        helper.tracker.clear()


def test_static_indexer_reduction_uses_explicit_language_groups(monkeypatch):
    """Static logging must not fall back to globals when language groups are supplied."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    pp_group = object()
    dp_group = object()
    calls = []
    helper.tracker.clear()
    helper.tracker.update(
        {"values": torch.tensor([2.0]), "agreed_size": 1, "agreed_size_pp_group": pp_group}
    )
    monkeypatch.setattr(
        dsa_logging_module.parallel_state,
        "get_pipeline_model_parallel_group",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected global PP lookup")),
    )
    monkeypatch.setattr(
        dsa_logging_module.parallel_state,
        "get_data_parallel_group",
        lambda with_context_parallel: (_ for _ in ()).throw(
            AssertionError("unexpected global DP lookup")
        ),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: calls.append((group, op)),
    )

    try:
        helper.reduce_loss_in_tracker(num_layers=1, pp_group=pp_group, dp_group=dp_group)
        assert calls == [(pp_group, None), (dp_group, torch.distributed.ReduceOp.AVG)]
    finally:
        helper.tracker.clear()


@pytest.mark.parametrize(
    ("cp_group_key", "cp_op"),
    (("reduce_group", None), ("avg_group", torch.distributed.ReduceOp.AVG)),
)
def test_static_indexer_reduction_normalizes_writer_before_pp(monkeypatch, cp_group_key, cp_op):
    """A writer stage applies its static-CP reduction before sharing values over PP."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    cp_group = object()
    pp_group = object()
    dp_group = object()
    calls = []
    helper.tracker.clear()
    helper.tracker.update(
        {
            "values": torch.tensor([2.0]),
            "agreed_size": 1,
            "agreed_size_pp_group": pp_group,
            cp_group_key: cp_group,
        }
    )

    def all_reduce(tensor, op=None, group=None):
        calls.append((group, op))
        if group is cp_group:
            tensor.fill_(5.0)
        elif group is pp_group:
            torch.testing.assert_close(tensor, torch.tensor([5.0]))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    try:
        helper.reduce_loss_in_tracker(num_layers=1, pp_group=pp_group, dp_group=dp_group)
        assert calls == [
            (cp_group, cp_op),
            (pp_group, None),
            (dp_group, torch.distributed.ReduceOp.AVG),
        ]
    finally:
        helper.tracker.clear()


def test_static_indexer_reduction_empty_pp_stage_receives_normalized_peer_values(monkeypatch):
    """An empty PP stage needs no CP metadata after writer stages normalize first."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    pp_group = object()
    dp_group = object()
    calls = []
    peer_values = torch.tensor([3.0, 7.0])
    helper.tracker.clear()
    helper.tracker.update(
        {
            "values": torch.zeros_like(peer_values),
            "agreed_size": 2,
            "agreed_size_pp_group": pp_group,
        }
    )

    def all_reduce(tensor, op=None, group=None):
        calls.append((group, op))
        if group is pp_group:
            tensor.copy_(peer_values)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    try:
        helper.reduce_loss_in_tracker(num_layers=2, pp_group=pp_group, dp_group=dp_group)
        assert calls == [(pp_group, None), (dp_group, torch.distributed.ReduceOp.AVG)]
        torch.testing.assert_close(helper.tracker["values"], peer_values)
    finally:
        helper.tracker.clear()


def test_dynamic_cp_indexer_reduction_initializes_empty_pp_stage(monkeypatch):
    """A PP stage without indexer layers contributes a correctly shaped zero tensor."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    pp_group = object()
    parent_dp_cp_group = object()
    calls = []
    helper.tracker.clear()

    def all_reduce(tensor, op=None, group=None):
        calls.append((group, op, tuple(tensor.shape)))
        if op == torch.distributed.ReduceOp.MAX:
            tensor.fill_(3)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    try:
        helper.reduce_loss_in_tracker(
            num_layers=2,
            dynamic_cp_parent_group=parent_dp_cp_group,
            configured_cp_size=4,
            pp_group=pp_group,
        )

        assert calls == [
            (pp_group, torch.distributed.ReduceOp.MAX, (1,)),
            (pp_group, None, (3,)),
            (parent_dp_cp_group, torch.distributed.ReduceOp.AVG, (3,)),
        ]
        torch.testing.assert_close(
            helper.tracker["values"], torch.zeros_like(helper.tracker["values"])
        )
        assert helper.tracker["agreed_size"] == 3
        assert helper.tracker["agreed_size_pp_group"] is pp_group
    finally:
        helper.tracker.clear()


def test_initialized_zero_capacity_does_not_renegotiate_and_write_fails_fast(monkeypatch):
    """A finalized empty model stays empty and rejects an unexpected metric writer."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    pp_group = object()
    dp_group = object()
    calls = []
    helper.tracker.clear()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: calls.append((group, op, tuple(tensor.shape))),
    )

    try:
        size = dsa_logging_module.initialize_dsa_metric_tracker(
            torch.nn.Module(), SimpleNamespace(pp=pp_group)
        )

        assert size == 0
        assert "values" not in helper.tracker
        assert helper.tracker["agreed_size"] == 0
        assert helper.tracker["agreed_size_pp_group"] is pp_group

        helper.reduce_loss_in_tracker(num_layers=3, pp_group=pp_group, dp_group=dp_group)
        assert calls == []
        assert "values" not in helper.tracker

        with pytest.raises(RuntimeError, match="fixed capacity is too small"):
            helper.save_loss_to_tracker(loss=torch.tensor(1.0), layer_number=1, num_layers=1)
    finally:
        helper.tracker.clear()


def test_reduction_rejects_initialized_tracker_from_different_pp_group():
    """A fixed-capacity tracker cannot be reduced through another PP domain."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    initialized_group = object()
    reduction_group = object()
    helper.tracker.clear()
    helper.tracker.update(
        {"values": torch.zeros(1), "agreed_size": 1, "agreed_size_pp_group": initialized_group}
    )

    try:
        with pytest.raises(RuntimeError, match="cached size belongs to a different PP group"):
            helper.reduce_loss_in_tracker(num_layers=1, pp_group=reduction_group)
    finally:
        helper.tracker.clear()


def test_reduction_accepts_recreated_pp_group_with_same_ranks(monkeypatch):
    """Equivalent process groups remain valid after model-parallel reinitialization."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    old_pp_group = object()
    new_pp_group = object()
    dp_group = object()
    calls = []
    helper.tracker.clear()
    helper.tracker.update(
        {
            "values": torch.ones(1),
            "agreed_size": 1,
            "agreed_size_pp_group": old_pp_group,
            "agreed_size_pp_ranks": (0, 1),
        }
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: calls.append((group, op)),
    )

    try:
        helper.reduce_loss_in_tracker(num_layers=1, pp_group=new_pp_group, dp_group=dp_group)
        assert calls == [(new_pp_group, None), (dp_group, torch.distributed.ReduceOp.AVG)]
    finally:
        helper.tracker.clear()


@pytest.mark.parametrize("configured_cp_size", (None, 0))
def test_dynamic_cp_indexer_reduction_rejects_invalid_configured_cp_size(
    monkeypatch, configured_cp_size
):
    """The Dynamic-CP normalization factor must be a positive configured CP width."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    helper.tracker.clear()
    with pytest.raises(ValueError, match="configured_cp_size must be positive"):
        helper.reduce_loss_in_tracker(
            num_layers=1,
            dynamic_cp_parent_group=object(),
            configured_cp_size=configured_cp_size,
            pp_group=object(),
        )


def test_dynamic_cp_indexer_reduction_rejects_wrong_parent_domain(monkeypatch):
    """The stable parent must cover the full language-model DP x configured-CP domain."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    parent_dp_cp_group = object()
    dp_group = object()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dsa_logging_module, "get_pg_size", lambda group: 6 if group is parent_dp_cp_group else 2
    )

    with pytest.raises(ValueError, match="must span the language-model DP x CP domain"):
        helper.reduce_loss_in_tracker(
            num_layers=1,
            dynamic_cp_parent_group=parent_dp_cp_group,
            configured_cp_size=2,
            pp_group=object(),
            dp_group=dp_group,
        )


@pytest.mark.parametrize("preserve_groups", (None, True))
def test_dsv4_metric_logging_clears_values_and_handles_groups(monkeypatch, preserve_groups):
    """Metric logging clears values and only graph paths retain reduction groups."""
    helper = dsa_module.DSAIndexerLossLoggingHelper
    reduce_group = object()
    avg_group = object()
    helper.tracker.clear()
    helper.tracker.update(
        {
            "values": torch.tensor([2.0, 0.0, 6.0, 0.0]),
            "reduce_group": reduce_group,
            "avg_group": avg_group,
        }
    )
    recorded = []

    class Writer:
        @staticmethod
        def add_scalar(name, value, iteration):
            recorded.append((name, value.clone(), iteration))

    reduced_with = []
    monkeypatch.setattr(
        helper,
        "reduce_loss_in_tracker",
        lambda num_layers=None, dynamic_cp_parent_group=None, configured_cp_size=None, pp_group=None, dp_group=None: reduced_with.append(
            (dynamic_cp_parent_group, configured_cp_size, pp_group, dp_group)
        ),
    )

    try:
        preserve_groups_kwarg = (
            {} if preserve_groups is None else {"preserve_groups": preserve_groups}
        )
        helper.track_indexer_metrics(
            loss_scale=0.5,
            iteration=7,
            writer=Writer(),
            num_indexer_layers=2,
            dynamic_cp_parent_group=avg_group,
            configured_cp_size=4,
            pp_group=reduce_group,
            dp_group=avg_group,
            **preserve_groups_kwarg,
        )

        assert reduced_with == [(avg_group, 4, reduce_group, avg_group)]
        assert len(recorded) == 1
        name, value, iteration = recorded[0]
        assert name == "indexer loss"
        torch.testing.assert_close(value, torch.tensor(2.0))
        assert iteration == 7
        torch.testing.assert_close(helper.tracker["values"], torch.zeros(4))
        assert helper.tracker["reduce_group"] is (reduce_group if preserve_groups else None)
        assert helper.tracker["avg_group"] is (avg_group if preserve_groups else None)
    finally:
        helper.tracker.clear()
