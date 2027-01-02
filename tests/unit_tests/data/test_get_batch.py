# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import itertools
import math
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import pretrain_gpt
import pretrain_hybrid
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.context_parallel.utils import (
    ContextParallelBatch,
    _build_packed_seq_params,
    _get_batch_on_this_cp_rank_contiguous,
)
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant import cp_balanced_indexer
from megatron.core.utils import (
    _get_batch_on_this_cp_rank_per_sequence_balancing,
    _resolve_dynamic_cp_group_for_batch,
    flatten_batch_for_packed_sequences,
    get_batch_on_this_cp_rank,
)
from megatron.training import global_vars
from megatron.training.argument_utils import (
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_args, validate_args
from megatron.training.config import DataConfig
from megatron.training.config.training_config import TokenizerConfig
from megatron.training.global_vars import destroy_global_vars, set_global_variables
from megatron.training.utils import packed_seq_utils
from pretrain_hybrid import get_batch
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(autouse=True)
def destroy_test_environment():
    yield
    destroy_global_vars()
    destroy_num_microbatches_calculator()


def initialize_test_environment(
    tp_size: int,
    pp_size: int,
    cp_size: int,
    seq_length: int,
    micro_batch_size: int,
    global_batch_size: int = 1,
    sft: bool = False,
    dynamic_context_parallel: bool = False,
    max_seqlen_per_cp_rank: int = 1024,
    create_attention_mask: bool = False,
    inter_document_masking: bool = False,
    global_cp_layout: str | None = None,
):
    destroy_global_vars()
    destroy_num_microbatches_calculator()

    sys.argv = ['test_get_batch.py']
    args = parse_args()
    args.seq_length = seq_length
    args.tensor_model_parallel_size = tp_size
    args.sequence_parallel = True if tp_size > 1 else False
    args.pipeline_model_parallel_size = pp_size
    args.context_parallel_size = cp_size
    args.dynamic_context_parallel = dynamic_context_parallel
    args.max_seqlen_per_dp_cp_rank = max_seqlen_per_cp_rank
    args.sft = sft
    args.micro_batch_size = micro_batch_size
    args.create_attention_mask_in_dataloader = create_attention_mask
    args.dataloader_inter_document_masking = inter_document_masking
    args.global_batch_size = global_batch_size
    args.calculate_per_token_loss = True
    args.num_layers = 4
    args.hidden_size = 512
    args.num_attention_heads = 8
    args.max_position_embeddings = seq_length
    if global_cp_layout is not None:
        args.global_cp_layout = global_cp_layout

    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    os.environ['NCCL_NVLS_ENABLE'] = '0'  # NOTE(asolergi-nv): Without this, NCCL crashes

    validate_args(args)
    # The data section as the scripts build it (the batch flags come from it); the model section
    # as the container builder derives it from the arguments.
    cfg = pretrain_cfg_container_from_args(args, data_cfg=gpt_data_config_from_args(args))
    cfg.tokenizer = TokenizerConfig(vocab_size=1024, tokenizer_type="NullTokenizer")
    set_global_variables(args, cfg, build_tokenizer=True)

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        context_parallel_size=cp_size,
        dynamic_context_parallel=dynamic_context_parallel,
    )
    return args


def test_hybrid_sbhd_validation_broadcasts_padding_mask_on_all_pp_stages():
    """The real Hybrid entry moves CPU masks to CUDA and broadcasts them over TP."""
    if Utils.world_size < 8:
        pytest.skip("TP2 x PP4 validation needs eight ranks")
    args = initialize_test_environment(
        tp_size=2, pp_size=4, cp_size=1, seq_length=32, micro_batch_size=2, global_batch_size=2
    )
    args.use_varlen_dataset = True
    args.varlen_sbhd_validation = True
    assert pretrain_hybrid.is_dataset_built_on_rank() == (mpu.get_tensor_model_parallel_rank() == 0)
    mask = torch.arange(32).expand(2, 32) >= torch.tensor([[21], [27]])
    tokens = torch.arange(64).reshape(2, 32)
    data = {
        "tokens": tokens,
        "labels": tokens.clone(),
        "loss_mask": (~mask).float(),
        "position_ids": torch.arange(32).expand(2, 32),
        "attention_mask": None,
        "padding_mask": mask,
    }
    try:
        result = pretrain_hybrid.get_batch(iter([data])).get_batch()
        assert result["padding_mask"].is_cuda
        torch.testing.assert_close(result["padding_mask"], mask.cuda())
    finally:
        Utils.destroy_model_parallel()


def test_gpt_dataset_config_preserves_inter_document_masking():
    args = initialize_test_environment(
        tp_size=1,
        pp_size=1,
        cp_size=1,
        seq_length=32,
        micro_batch_size=1,
        global_batch_size=Utils.world_size,
    )
    args.dataloader_inter_document_masking = True
    try:
        # main #8978 removed the legacy wrapper; the entry point builds cfg.data with
        # gpt_data_config_from_args, whose dataset section carries the flag.
        config = pretrain_gpt.gpt_data_config_from_args(args).dataset
        assert config.inter_document_masking is True
    finally:
        Utils.destroy_model_parallel()


def create_sft_data_iterator(max_seq_length: int = 1024, padding_alignment: int = 1):
    """Create a mock SFT data iterator matching the old SFTDataset output after DataLoader collation.

    The old SFTDataset (megatron/training/datasets/sft_dataset.py) returns per-sample dicts with
    keys: tokens, labels, loss_mask, position_ids, cu_seqlens, max_seqlen — all padded to
    seq_length.  After PyTorch DataLoader default_collate, tensors get a leading batch dim of 1.
    """
    min_len = max(1, int(0.1 * max_seq_length))
    max_len = max(2, int(0.4 * max_seq_length))
    candidate_lengths = [torch.randint(min_len, max_len + 1, (1,)).item() for _ in range(10)]

    lengths = []
    total = 0
    for l in candidate_lengths:
        # SFTDataset aligns every document before concatenation. IDM callers keep
        # alignment=1 so the batch producer must handle their unaligned boundaries.
        l = math.ceil(l / padding_alignment) * padding_alignment
        if total + l >= max_seq_length:
            break
        lengths.append(l)
        total += l

    num_real_tokens = sum(lengths)
    assert (
        num_real_tokens < max_seq_length
    ), f"Sum of lengths {num_real_tokens} is greater than max_seq_length {max_seq_length}"

    # Generate packed token sequence (num_real_tokens + 1 for labels shift)
    text = torch.randint(0, 10000, (num_real_tokens + 1,), dtype=torch.int64)

    # Pad to max_seq_length (mimics old SFTDataset padding)
    pad_len = max_seq_length - num_real_tokens
    pad_token = 0

    tokens = torch.cat([text[:-1], torch.full((pad_len,), pad_token, dtype=torch.int64)])
    labels = torch.cat([text[1:], torch.full((pad_len,), pad_token, dtype=torch.int64)])

    # Position IDs: per-segment positions, then padding positions
    position_ids = torch.cat([torch.arange(l, dtype=torch.int64) for l in lengths])
    position_ids = torch.cat(
        [
            position_ids,
            torch.arange(
                position_ids[-1].item() + 1,
                position_ids[-1].item() + 1 + pad_len,
                dtype=torch.int64,
            ),
        ]
    )

    # Loss mask: 1 for real tokens, 0 for padding
    loss_mask = torch.cat(
        [
            torch.ones(num_real_tokens, dtype=torch.float32),
            torch.zeros(pad_len, dtype=torch.float32),
        ]
    )

    # cu_seqlens: cumulative lengths ending at max_seq_length (last entry = seq_length after padding)
    cu_seqlens = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32),
            torch.cumsum(torch.tensor(lengths, dtype=torch.int64), dim=0).to(torch.int32),
        )
    )
    cu_seqlens[-1] = max_seq_length  # last entry is padded to seq_length

    # max_seqlen: max segment length
    seg_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    max_seqlen = torch.tensor([seg_lengths.max().item()], dtype=torch.int32)

    # Add batch dimension to all per-sample tensors to mimic DataLoader default_collate.
    # The dataset emits cu_seqlens as 1-D (S+1,) and max_seqlen as 0-D; default_collate
    # stacks them with a leading batch dim of 1. get_batch_on_this_tp_rank's sender is
    # responsible for squeezing the batch dim of cu_seqlens before broadcast.
    batch = {
        "tokens": tokens.unsqueeze(0),
        "labels": labels.unsqueeze(0),
        "loss_mask": loss_mask.unsqueeze(0),
        "position_ids": position_ids.unsqueeze(0),
        "cu_seqlens": cu_seqlens.unsqueeze(0),
        "max_seqlen": max_seqlen,
    }
    return iter([batch]), num_real_tokens


@pytest.mark.parametrize("enabled", [False, True])
def test_hybrid_scheduler_prebuilds_balanced_indexer_from_normalized_config(monkeypatch, enabled):
    """The Hybrid scheduler hook follows normalized TransformerConfig values."""
    args = SimpleNamespace(
        context_parallel_size=4,
        sft=False,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
        dynamic_context_parallel=False,
        sequence_packing_scheduler="dp_balanced",
        # Deliberately disagree with config: the hook must not read raw args.
        dsa_cp_balance_indexer=not enabled,
        pad_packed_seq_alignment=8,
        cuda_graph_impl="none",
    )
    config = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=0,
        virtual_pipeline_model_parallel_size=None,
        linear_cp_layout="contiguous",
        dsa_cp_balance_indexer=enabled,
        dsa_cp_balance_indexer_graph_dynamic_packs=enabled,
        pad_packed_seq_alignment="max",
        cuda_graph_impl="transformer_engine",
        max_seqlen_per_dp_cp_rank=1024,
        context_parallel_size=4,
    )
    # NOTE(nightly-sync 2026-12-29): main's #9599 copies packed metadata whose
    # cp_partition_mode is unset instead of mutating it, and the real scheduler callee
    # builds it with a concrete layout, so the stub does too (as #9599 did for main's tests).
    packed_seq_params = PackedSeqParams(
        cp_group=object(), cp_partition_mode=config.linear_cp_layout
    )
    scheduler_batch = (
        object(),  # tokens
        object(),  # labels
        object(),  # loss_mask
        object(),  # attention_mask
        object(),  # position_ids
        packed_seq_params,
        object(),  # padding_mask
    )

    monkeypatch.setattr(pretrain_hybrid, "get_args", lambda: args)
    # NOTE(nightly-sync 2026-11-12): main's d8ef5cca9 made get_batch read the normalized
    # TransformerConfig from get_run_config() instead of core_transformer_config_from_args, so
    # stub the run config. The scheduler gate now reads the config, not raw args.
    monkeypatch.setattr(
        pretrain_hybrid,
        "get_run_config",
        lambda: SimpleNamespace(model=SimpleNamespace(transformer=config)),
    )
    monkeypatch.setattr(pretrain_hybrid.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pretrain_hybrid, "mtp_on_this_rank_func", lambda **_kwargs: False)
    # NOTE(nightly-sync 26_10_2026): the hybrid entrypoint now passes main's
    # return_context_parallel_batch=True, so the scheduler -- not get_batch -- owns wrapping
    # the batch. Main-only API that four of its own test files depend on, so it is kept and
    # the stub returns what the real callee returns. The assertions below are unchanged: they
    # still pin the hook to the normalized TransformerConfig rather than the raw args.
    scheduler = MagicMock(
        return_value=ContextParallelBatch.from_single_layout(
            config.linear_cp_layout,
            {
                "tokens": scheduler_batch[0],
                "labels": scheduler_batch[1],
                "loss_mask": scheduler_batch[2],
                "attention_mask": scheduler_batch[3],
                "position_ids": scheduler_batch[4],
                "padding_mask": scheduler_batch[6],
            },
            packed_seq_params,
        )
    )
    finalize = MagicMock(return_value=packed_seq_params)
    prebuild = MagicMock()
    monkeypatch.setattr(pretrain_hybrid, "get_batch_on_this_rank_for_sequence_packing", scheduler)
    monkeypatch.setattr(packed_seq_utils, "finalize_packed_seq_params", finalize)
    monkeypatch.setattr(cp_balanced_indexer, "prebuild_balanced_layouts", prebuild)

    result = pretrain_hybrid.get_batch(None)

    assert result.get_packed_seq_params() is packed_seq_params
    assert result.get_batch()["tokens"] is scheduler_batch[0]
    scheduler.assert_called_once()
    assert scheduler.call_args.kwargs["config"] is config
    finalize.assert_called_once_with(packed_seq_params)
    if enabled:
        prebuild.assert_called_once_with(
            packed_seq_params,
            cp_group=packed_seq_params.cp_group,
            pad_alignment="max",
            capacity=4096,
            graphs_enabled=True,
            graph_dynamic_packs=True,
        )
    else:
        prebuild.assert_not_called()


def test_gpt_dsv4_zigzag_cp_requires_packing_scheduler(monkeypatch):
    """Reject the unsupported partition before consuming data or entering TP collectives."""
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        context_parallel_size=2,
        experimental_attention_variant="dsv4_hybrid",
        attention_cp_layout="zigzag",
    )
    run_config = SimpleNamespace(model=SimpleNamespace(transformer=config))
    monkeypatch.setattr(pretrain_gpt, "get_run_config", lambda: run_config)
    with pytest.raises(ValueError, match="DSv4 zigzag CP .* requires sequence_packing_scheduler"):
        pretrain_gpt.get_batch(None)


@pytest.mark.parametrize("enabled", [False, True])
def test_gpt_scheduler_prebuilds_balanced_indexer_from_normalized_config(monkeypatch, enabled):
    """The GPT scheduler hook follows normalized TransformerConfig values."""
    args = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        # Deliberately disagree with config: the hook must not read raw args.
        dsa_cp_balance_indexer=not enabled,
        pad_packed_seq_alignment=8,
        cuda_graph_impl="none",
    )
    config = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=0,
        virtual_pipeline_model_parallel_size=None,
        linear_cp_layout="contiguous",
        dsa_cp_balance_indexer=enabled,
        dsa_cp_balance_indexer_graph_dynamic_packs=enabled,
        pad_packed_seq_alignment="max",
        cuda_graph_impl="transformer_engine",
        max_seqlen_per_dp_cp_rank=1024,
        context_parallel_size=4,
    )
    packed_seq_params = PackedSeqParams(
        cp_group=object(), cp_partition_mode=config.linear_cp_layout
    )
    scheduler_batch = (
        object(),  # tokens
        object(),  # labels
        object(),  # loss_mask
        object(),  # attention_mask
        object(),  # position_ids
        packed_seq_params,
        object(),  # padding_mask
    )

    monkeypatch.setattr(pretrain_gpt, "get_args", lambda: args)
    # NOTE(nightly-sync 2026-11-12): main's d8ef5cca9 made get_batch read the normalized
    # TransformerConfig from get_run_config() instead of core_transformer_config_from_args, so
    # stub the run config. The scheduler gate now reads the config, not raw args.
    monkeypatch.setattr(
        pretrain_gpt,
        "get_run_config",
        lambda: SimpleNamespace(model=SimpleNamespace(transformer=config)),
    )
    # NOTE(nightly-sync 26_10_2026): main imports this helper under an alias
    # (`mtp_on_this_rank as mtp_on_this_rank_func`), and pretrain_gpt.get_batch binds a local
    # variable of the un-aliased name, so patching "mtp_on_this_rank" on the module would
    # raise AttributeError rather than stub the call.
    monkeypatch.setattr(pretrain_gpt, "mtp_on_this_rank_func", lambda *_args, **_kwargs: False)
    # NOTE(nightly-sync 2026-12-29): the GPT entrypoint now passes main's
    # return_context_parallel_batch=True as well, so the stub returns the
    # ContextParallelBatch the real callee builds, as the hybrid twin above does.
    scheduler = MagicMock(
        return_value=ContextParallelBatch.from_single_layout(
            config.linear_cp_layout,
            {
                "tokens": scheduler_batch[0],
                "labels": scheduler_batch[1],
                "loss_mask": scheduler_batch[2],
                "attention_mask": scheduler_batch[3],
                "position_ids": scheduler_batch[4],
                "padding_mask": scheduler_batch[6],
            },
            packed_seq_params,
        )
    )
    finalize = MagicMock(return_value=packed_seq_params)
    prebuild = MagicMock()
    monkeypatch.setattr(pretrain_gpt, "get_batch_on_this_rank_for_sequence_packing", scheduler)
    monkeypatch.setattr(packed_seq_utils, "finalize_packed_seq_params", finalize)
    monkeypatch.setattr(cp_balanced_indexer, "prebuild_balanced_layouts", prebuild)

    result = pretrain_gpt.get_batch(None)

    assert result.get_packed_seq_params() is packed_seq_params
    assert result.get_batch()["tokens"] is scheduler_batch[0]
    scheduler.assert_called_once()
    finalize.assert_called_once_with(packed_seq_params)
    if enabled:
        prebuild.assert_called_once_with(
            packed_seq_params,
            cp_group=packed_seq_params.cp_group,
            pad_alignment="max",
            capacity=4096,
            graphs_enabled=True,
            graph_dynamic_packs=True,
        )
    else:
        prebuild.assert_not_called()


@pytest.mark.parametrize("frontend", ["gpt", "hybrid"])
def test_scheduler_prebuild_marks_attention_eager_graph_scope(monkeypatch, frontend):
    """An MLP-only graph must not pin the eager indexer's pack composition."""
    module = pretrain_gpt if frontend == "gpt" else pretrain_hybrid
    args = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        context_parallel_size=4,
        sft=False,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
    )
    config = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=0,
        virtual_pipeline_model_parallel_size=None,
        linear_cp_layout="contiguous",
        dsa_cp_balance_indexer=True,
        dsa_cp_balance_indexer_graph_dynamic_packs=False,
        pad_packed_seq_alignment="max",
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["mlp"],
        max_seqlen_per_dp_cp_rank=1024,
        context_parallel_size=4,
    )
    packed_seq_params = PackedSeqParams(
        cp_group=object(), cp_partition_mode=config.linear_cp_layout
    )
    scheduler_batch = (
        object(),
        object(),
        object(),
        object(),
        object(),
        packed_seq_params,
        object(),
    )

    monkeypatch.setattr(module, "get_args", lambda: args)
    # NOTE(nightly-sync 2026-11-12): main's d8ef5cca9 made get_batch read the normalized
    # TransformerConfig from get_run_config() instead of core_transformer_config_from_args, so
    # stub the run config. The scheduler gate now reads the config, not raw args.
    monkeypatch.setattr(
        module, "get_run_config", lambda: SimpleNamespace(model=SimpleNamespace(transformer=config))
    )
    # NOTE(nightly-sync 2026-12-29): both frontends now pass main's
    # return_context_parallel_batch=True, so the scheduler owns CP wrapping on each path
    # and the stub returns the ContextParallelBatch the real callee builds.
    scheduler_return = ContextParallelBatch.from_single_layout(
        config.linear_cp_layout,
        {
            "tokens": scheduler_batch[0],
            "labels": scheduler_batch[1],
            "loss_mask": scheduler_batch[2],
            "attention_mask": scheduler_batch[3],
            "position_ids": scheduler_batch[4],
            "padding_mask": scheduler_batch[6],
        },
        packed_seq_params,
    )
    monkeypatch.setattr(
        module,
        "get_batch_on_this_rank_for_sequence_packing",
        MagicMock(return_value=scheduler_return),
    )
    finalize = MagicMock(return_value=packed_seq_params)
    monkeypatch.setattr(packed_seq_utils, "finalize_packed_seq_params", finalize)
    prebuild = MagicMock()
    monkeypatch.setattr(cp_balanced_indexer, "prebuild_balanced_layouts", prebuild)
    if frontend == "gpt":
        # NOTE(nightly-sync 26_10_2026): merged pretrain_gpt.py carries main's aliased import
        # (`mtp_on_this_rank as mtp_on_this_rank_func`) because main's get_batch binds a local
        # variable of the un-aliased name; dev imported it bare. Patching "mtp_on_this_rank"
        # therefore raises AttributeError instead of stubbing the call. Dev's hybrid frontend
        # already used the alias, which is why only this branch needed updating.
        monkeypatch.setattr(module, "mtp_on_this_rank_func", lambda *_args, **_kwargs: False)
        result = module.get_batch(None)
        assert result.get_packed_seq_params() is packed_seq_params
    else:
        monkeypatch.setattr(module.mpu, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "mtp_on_this_rank_func", lambda **_kwargs: False)
        result = module.get_batch(None)
        assert result.get_packed_seq_params() is packed_seq_params

    finalize.assert_called_once_with(packed_seq_params)
    prebuild.assert_called_once_with(
        packed_seq_params,
        cp_group=packed_seq_params.cp_group,
        pad_alignment="max",
        capacity=None,
        graphs_enabled=False,
        graph_dynamic_packs=False,
    )


def test_hybrid_thd_forward_prebuilds_batch_metadata_once(monkeypatch):
    """Prepare the real metadata from the Hybrid batch interface before model execution."""
    config = SimpleNamespace(
        dsa_cp_balance_indexer=True,
        dsa_cp_balance_indexer_graph_dynamic_packs=False,
        pad_packed_seq_alignment=12,
        cuda_graph_impl="local",
    )
    args = SimpleNamespace(seq_length=4096)
    cu_seqlens = torch.tensor([[0, 1024, 4096]], dtype=torch.int32)
    loss_mask = torch.ones(4096)
    tokens = torch.zeros(4096, dtype=torch.long)
    batch = {
        "attention_mask": None,
        "cu_seqlens": cu_seqlens,
        "dynamic_cp_group": SimpleNamespace(size=lambda: 4),
        "labels": torch.zeros_like(tokens),
        "local_cp_size": torch.tensor(4),
        "loss_mask": loss_mask,
        "max_seqlen": torch.tensor(3072),
        "position_ids": torch.arange(4096),
        "tokens": tokens,
        "padding_mask": None,
    }
    expected_params = _build_packed_seq_params(batch, "contiguous", 4, tokens_per_sample=None)
    cp_batch = ContextParallelBatch.from_single_layout("contiguous", batch, expected_params)

    monkeypatch.setattr(pretrain_hybrid, "get_args", lambda: args)
    # forward_step reads the packing scheduler from the run config; this batch has none.
    monkeypatch.setattr(
        pretrain_hybrid,
        "get_run_config",
        lambda: SimpleNamespace(
            model=SimpleNamespace(transformer=SimpleNamespace(sequence_packing_scheduler=None))
        ),
    )
    monkeypatch.setattr(pretrain_hybrid, "get_timers", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(pretrain_hybrid, "get_batch", MagicMock(return_value=cp_batch))
    finalize = MagicMock(side_effect=lambda params: params)
    monkeypatch.setattr(packed_seq_utils, "finalize_packed_seq_params", finalize)
    # NOTE(nightly-sync 29_12_2026): main's #9901 moved hybrid seqlen stats from
    # forward_step's update_seqlen_stats_from_cu_seqlens into get_batch's
    # accumulate_seqlen_stats. get_batch is mocked here, so the stub follows that entry
    # point to keep the stats side effect out of this test; every assertion is unchanged.
    monkeypatch.setattr(pretrain_hybrid, "accumulate_seqlen_stats", MagicMock())
    monkeypatch.setattr(pretrain_hybrid, "stimer", MagicMock())

    def get_model_attr(_model, attr):
        # NOTE(nightly-sync 26_10_2026): "pg_collection" is new. Main's DCP V2 rewrite
        # (ea99fdfce) made forward_step pass the model's collection down to get_batch
        # (`pg_collection=get_attr_wrapped_model(model, "pg_collection")`); dev's version
        # requested only "vp_stage" and "config", so this dev-only test's dict stub raised
        # KeyError on the third attribute. None is the value the real explicit-group path
        # treats as "bootstrap from MPU globals", and get_batch is mocked below, so it is
        # never dereferenced -- every assertion in this test is unchanged.
        # NOTE(nightly-sync 29_12_2026): main's forward_step also reads
        # "cp_required_layouts" (passed to get_batch as required_cp_layouts) and "training"
        # (collect_seqlen_stats). get_batch is mocked, so an empty layout set and the
        # training-mode default only satisfy the stub; every assertion is unchanged.
        return {
            "vp_stage": None,
            "pg_collection": None,
            "config": config,
            "cp_required_layouts": frozenset(),
            "training": True,
        }[attr]

    monkeypatch.setattr(pretrain_hybrid, "get_attr_wrapped_model", get_model_attr)
    prebuild = MagicMock()
    monkeypatch.setattr(cp_balanced_indexer, "prebuild_balanced_layouts", prebuild)
    model = MagicMock(return_value=torch.zeros(4096))

    pretrain_hybrid.forward_step(None, model)

    (packed_seq_params,), kwargs = prebuild.call_args
    finalize.assert_called_once_with(packed_seq_params)
    prebuild.assert_called_once()
    assert packed_seq_params is expected_params
    assert packed_seq_params.cu_seqlens_q.tolist() == [0, 1024, 4096]
    assert kwargs == {
        "cp_group": batch["dynamic_cp_group"],
        "pad_alignment": 12,
        "capacity": None,
        "graphs_enabled": True,
        "graph_dynamic_packs": False,
    }


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("needs_padding_mask", [False, True])
def test_get_batch_on_this_tp_rank_full_iteration_cudagraph_safe(
    monkeypatch, tp_rank, needs_padding_mask
):
    """Optional batch inputs must not require host/device transfers during capture."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA Graph capture requires CUDA")

    from megatron.training.utils import common_utils

    torch.cuda.set_device(Utils.rank % torch.cuda.device_count())
    device = torch.cuda.current_device()
    shape = (1, 4)
    data = {
        "tokens": torch.ones(shape, dtype=torch.int64, device=device),
        "labels": torch.ones(shape, dtype=torch.int64, device=device),
        "loss_mask": torch.ones(shape, dtype=torch.float32, device=device),
        "position_ids": torch.arange(shape[1], dtype=torch.int64, device=device).view(shape),
    }
    if needs_padding_mask:
        data["padding_mask"] = torch.zeros(shape, dtype=torch.bool, device=device)

    args = SimpleNamespace(
        create_attention_mask_in_dataloader=False,
        cuda_graph_impl="full_iteration",
        dynamic_context_parallel=False,
        micro_batch_size=shape[0],
        pipeline_model_parallel_size=1,
        seq_length=shape[1],
        sft=False,
    )
    monkeypatch.setattr(common_utils, "get_args", lambda: args)
    monkeypatch.setattr(common_utils.mpu, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(common_utils.mpu, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(common_utils.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)

    data_iterator = iter([data]) if tp_rank == 0 else None
    marker = torch.zeros((), device=device)
    marker.add_(1)
    marker.zero_()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        marker.add_(1)
        batch = common_utils.get_batch_on_this_tp_rank(
            data_iterator, needs_padding_mask=needs_padding_mask
        )
    graph.replay()
    torch.cuda.synchronize()

    # Capture records CUDA work without executing it; one replay increments once.
    assert marker.item() == 1
    assert (batch["padding_mask"] is not None) == needs_padding_mask


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("pp_size", [1, 2, 4])
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [1024, 4096])
def test_sft_batch(tp_size, pp_size, cp_size, seq_length):
    if tp_size * pp_size * cp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size * pp_size * cp_size > torch.cuda.device_count() ({tp_size * pp_size * cp_size} > {torch.cuda.device_count()})"
        )

    global_batch_size = int(os.environ.get("WORLD_SIZE", 1)) // (tp_size * pp_size * cp_size)
    args = initialize_test_environment(
        tp_size,
        pp_size,
        cp_size,
        seq_length,
        micro_batch_size=1,
        global_batch_size=global_batch_size,
        sft=True,
    )

    data_iterator = None
    num_real_tokens = 0
    if mpu.get_tensor_model_parallel_rank() == 0:
        data_iterator, num_real_tokens = create_sft_data_iterator(
            seq_length, padding_alignment=(2 * cp_size if cp_size > 1 else 1) * tp_size
        )

    cp_batch = get_batch(data_iterator)
    assert set(cp_batch.batches_by_layout) == {
        pretrain_hybrid.get_run_config().model.transformer.global_cp_layout
    }
    batch = cp_batch.get_batch()
    (
        # NOTE(nightly-sync 26_10_2026): these names are positional -- they must stay in
        # pretrain_hybrid.BATCH_KEYS order. BATCH_KEYS is a main-only convention (ea99fdfce)
        # and is sorted, so the restored dev-only "padding_mask" key belongs between
        # max_seqlen and position_ids. The merge spliced dev's name in second instead, which
        # silently shifted eight of the eleven bindings by one (padding_mask received
        # cu_seqlens, cu_seqlens received cu_seqlens_padded, and so on) -- surfaced by
        # test_sft_batch's `assert padding_mask is None` failing on a cu_seqlens tensor.
        attention_mask,
        cu_seqlens,
        cu_seqlens_padded,
        dynamic_cp_group,
        labels,
        local_cp_size,
        loss_mask,
        max_seqlen,
        padding_mask,
        position_ids,
        tokens,
    ) = [batch[key] for key in pretrain_hybrid.BATCH_KEYS]
    packed_seq_params = cp_batch.get_packed_seq_params()

    seq_len_per_rank = seq_length // cp_size
    if cp_size > 1:
        # Main's CP sharding (#9599) always attaches the physical padding mask so that
        # intermediate PP stages see it. The source was already aligned, so no position
        # of this rank's shard is padding.
        assert padding_mask is not None
        assert padding_mask.dtype == torch.bool
        assert padding_mask.shape == (1, seq_len_per_rank)
        assert not padding_mask.any()
    else:
        assert padding_mask is None
    # Packed metadata moved from the forward-step constructor into CPBatch.
    assert (packed_seq_params is None) == (cu_seqlens is None)
    if packed_seq_params is not None:
        assert packed_seq_params.qkv_format == "thd"
        physical = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        (
            torch.testing.assert_close(packed_seq_params.cu_seqlens_q_padded, physical.squeeze(0))
            if packed_seq_params.cu_seqlens_q_padded is not None
            else None
        )

    is_first = mpu.is_pipeline_first_stage()
    is_last = mpu.is_pipeline_last_stage()
    if cp_size > 1:
        # The source was already aligned, so per-sequence partitioning must not
        # enlarge the fixed PP tensor. Explicit physical metadata is now retained.
        torch.testing.assert_close(cu_seqlens_padded, cu_seqlens)
    else:
        assert cu_seqlens_padded is None

    if pp_size == 1:
        # Single pipeline stage: all tensors present
        assert tokens is not None
        assert labels is not None
        assert loss_mask is not None
        assert position_ids is not None
        assert cu_seqlens is not None
        assert max_seqlen is not None
        assert attention_mask is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert tokens.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected tokens shape (1, {seq_len_per_rank}), got {tokens.shape}"
        assert labels.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected labels shape (1, {seq_len_per_rank}), got {labels.shape}"
        assert loss_mask.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected loss_mask shape (1, {seq_len_per_rank}), got {loss_mask.shape}"
        assert position_ids.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected position_ids shape (1, {seq_len_per_rank}), got {position_ids.shape}"

        assert tokens.dtype == torch.int64
        assert labels.dtype == torch.int64
        assert loss_mask.dtype == torch.float32
        assert position_ids.dtype == torch.int64

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.shape[0] == 1
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length
        assert cu_seqlens.shape[1] >= 2

        assert max_seqlen.shape == (1,)
        assert max_seqlen.dtype == torch.int32
        assert 0 < max_seqlen.item() <= seq_length

        assert ((loss_mask == 0.0) | (loss_mask == 1.0)).all(), "loss_mask must be binary"

    elif is_first:
        # First pipeline stage: tokens, position_ids, and SFT metadata
        assert tokens is not None
        assert position_ids is not None
        assert labels is None
        assert loss_mask is None
        assert cu_seqlens is not None
        assert max_seqlen is not None
        assert attention_mask is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert tokens.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected tokens shape (1, {seq_len_per_rank}), got {tokens.shape}"
        assert position_ids.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected position_ids shape (1, {seq_len_per_rank}), got {position_ids.shape}"

        assert tokens.dtype == torch.int64
        assert position_ids.dtype == torch.int64

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.shape[0] == 1
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length
        assert cu_seqlens.shape[1] >= 2

        assert max_seqlen.shape == (1,)
        assert max_seqlen.dtype == torch.int32
        assert 0 < max_seqlen.item() <= seq_length

    elif is_last:
        # Last pipeline stage: labels, loss_mask, and SFT metadata
        assert labels is not None
        assert loss_mask is not None
        assert tokens is None
        assert position_ids is None
        assert cu_seqlens is not None
        assert max_seqlen is not None
        assert attention_mask is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert labels.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected labels shape (1, {seq_len_per_rank}), got {labels.shape}"
        assert loss_mask.shape == (
            1,
            seq_len_per_rank,
        ), f"Expected loss_mask shape (1, {seq_len_per_rank}), got {loss_mask.shape}"

        assert labels.dtype == torch.int64
        assert loss_mask.dtype == torch.float32

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.shape[0] == 1
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length
        assert cu_seqlens.shape[1] >= 2

        assert max_seqlen.shape == (1,)
        assert max_seqlen.dtype == torch.int32
        assert 0 < max_seqlen.item() <= seq_length

        assert ((loss_mask == 0.0) | (loss_mask == 1.0)).all(), "loss_mask must be binary"

    else:
        # Intermediate SFT pipeline stages: only THD metadata for PackedSeqParams
        assert tokens is None
        assert labels is None
        assert loss_mask is None
        assert position_ids is None
        assert attention_mask is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert cu_seqlens is not None
        assert max_seqlen is not None

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.shape[0] == 1
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length
        assert cu_seqlens.shape[1] >= 2

        assert max_seqlen.shape == (1,)
        assert max_seqlen.dtype == torch.int32
        assert 0 < max_seqlen.item() <= seq_length

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [16, 1024])
def test_flatten_batch_for_packed_sequences(micro_batch_size, seq_length):
    """Verify that flatten_batch_for_packed_sequences correctly merges
    cu_seqlens across samples and flattens sequence-dimension tensors.
    """
    # Each sample: tokens = range(seq_length), two documents per sample.
    tokens = (
        torch.arange(seq_length, dtype=torch.int64)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .clone()
    )
    labels = tokens.clone()
    loss_mask = torch.ones(micro_batch_size, seq_length, dtype=torch.float32)
    position_ids = (
        torch.arange(seq_length, dtype=torch.int64)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .clone()
    )
    half = seq_length // 2
    cu_seqlens = torch.tensor([[0, half, seq_length]] * micro_batch_size, dtype=torch.int32)
    max_seqlen = torch.tensor([half] * micro_batch_size, dtype=torch.int32)

    batch = {
        'tokens': tokens,
        'labels': labels,
        'loss_mask': loss_mask,
        'position_ids': position_ids,
        'cu_seqlens': cu_seqlens,
        'max_seqlen': max_seqlen,
    }
    result = flatten_batch_for_packed_sequences(batch)

    total_tokens = micro_batch_size * seq_length

    # Sequence-dimension tensors are flattened to (1, mbs * seq_length).
    assert result['tokens'].shape == (1, total_tokens)
    assert result['labels'].shape == (1, total_tokens)
    assert result['loss_mask'].shape == (1, total_tokens)
    assert result['position_ids'].shape == (1, total_tokens)

    # cu_seqlens is 2-D (1, N), starts at 0, ends at total_tokens.
    assert result['cu_seqlens'].dim() == 2
    assert result['cu_seqlens'].shape[0] == 1
    assert result['cu_seqlens'][0, 0].item() == 0
    assert result['cu_seqlens'][0, -1].item() == total_tokens

    # Each sample contributes 3 cu_seqlens entries; the first sample's
    # leading zero is kept while subsequent samples' leading zeros are
    # dropped, so total entries = 3 + (mbs - 1) * 2.
    expected_entries = 3 + (micro_batch_size - 1) * 2
    assert result['cu_seqlens'].shape[1] == expected_entries

    # Verify offsets: sample i's boundaries are offset by i * seq_length.
    for i in range(micro_batch_size):
        offset = i * seq_length
        if i == 0:
            assert result['cu_seqlens'][0, 0].item() == 0
            assert result['cu_seqlens'][0, 1].item() == half
            assert result['cu_seqlens'][0, 2].item() == seq_length
        else:
            base = 3 + (i - 1) * 2
            assert result['cu_seqlens'][0, base].item() == offset + half
            assert result['cu_seqlens'][0, base + 1].item() == offset + seq_length

    # max_seqlen is reduced to a single value.
    assert result['max_seqlen'].numel() == 1
    assert result['max_seqlen'].item() == half


@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [16, 1024])
def test_flatten_batch_for_packed_sequences_intermediate_pp_stage(micro_batch_size, seq_length):
    """On intermediate PP stages, tokens/labels/loss_mask/position_ids are None.
    seq_length should be inferred from cu_seqlens[0, -1].
    """
    half = seq_length // 2
    cu_seqlens = torch.tensor([[0, half, seq_length]] * micro_batch_size, dtype=torch.int32)
    max_seqlen = torch.tensor([half] * micro_batch_size, dtype=torch.int32)

    batch = {
        'tokens': None,
        'labels': None,
        'loss_mask': None,
        'position_ids': None,
        'cu_seqlens': cu_seqlens,
        'max_seqlen': max_seqlen,
    }
    result = flatten_batch_for_packed_sequences(batch)

    total_tokens = micro_batch_size * seq_length

    # cu_seqlens is 2-D (1, N), starts at 0, ends at total_tokens.
    assert result['cu_seqlens'].dim() == 2
    assert result['cu_seqlens'].shape[0] == 1
    assert result['cu_seqlens'][0, 0].item() == 0
    assert result['cu_seqlens'][0, -1].item() == total_tokens

    expected_entries = 3 + (micro_batch_size - 1) * 2
    assert result['cu_seqlens'].shape[1] == expected_entries

    # max_seqlen is reduced to a single value.
    assert result['max_seqlen'].numel() == 1
    assert result['max_seqlen'].item() == half

    # Sequence-dimension tensors remain None.
    assert result['tokens'] is None
    assert result['labels'] is None
    assert result['loss_mask'] is None
    assert result['position_ids'] is None


@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [16, 1024])
def test_flatten_batch_for_packed_sequences_padded_cu_seqlens(micro_batch_size, seq_length):
    """Verify that _strip_padding correctly removes trailing padding from
    cu_seqlens before merging. This matches the collation padding added by
    GPTDataset and SFTDataset.
    """
    half = seq_length // 2
    # Padded cu_seqlens: valid entries [0, half, seq_length] followed by
    # trailing copies of seq_length (matching dataset collation).
    padded_len = seq_length + 1
    cu_seqlens = torch.full((micro_batch_size, padded_len), seq_length, dtype=torch.int32)
    for i in range(micro_batch_size):
        cu_seqlens[i, 0] = 0
        cu_seqlens[i, 1] = half
        cu_seqlens[i, 2] = seq_length

    tokens = (
        torch.arange(seq_length, dtype=torch.int64)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .clone()
    )
    labels = tokens.clone()
    loss_mask = torch.ones(micro_batch_size, seq_length, dtype=torch.float32)
    position_ids = (
        torch.arange(seq_length, dtype=torch.int64)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .clone()
    )
    max_seqlen = torch.tensor([half] * micro_batch_size, dtype=torch.int32)

    batch = {
        'tokens': tokens,
        'labels': labels,
        'loss_mask': loss_mask,
        'position_ids': position_ids,
        'cu_seqlens': cu_seqlens,
        'max_seqlen': max_seqlen,
    }
    result = flatten_batch_for_packed_sequences(batch)

    total_tokens = micro_batch_size * seq_length

    # After stripping padding and merging, result should be identical to the
    # unpadded case: 2-D (1, N) with correct offsets.
    assert result['cu_seqlens'].dim() == 2
    assert result['cu_seqlens'].shape[0] == 1
    assert result['cu_seqlens'][0, 0].item() == 0
    assert result['cu_seqlens'][0, -1].item() == total_tokens

    expected_entries = 3 + (micro_batch_size - 1) * 2
    assert result['cu_seqlens'].shape[1] == expected_entries


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("pp_size", [1, 2, 4])
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [1024])
def test_inter_document_masking_batch(tp_size, pp_size, cp_size, seq_length):
    if tp_size * pp_size * cp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size * pp_size * cp_size > torch.cuda.device_count() "
            f"({tp_size * pp_size * cp_size} > {torch.cuda.device_count()})"
        )

    global_batch_size = int(os.environ.get("WORLD_SIZE", 1)) // (tp_size * pp_size * cp_size)
    if global_batch_size < 1:
        pytest.skip("Not enough ranks for the requested parallelism configuration")
    args = initialize_test_environment(
        tp_size,
        pp_size,
        cp_size,
        seq_length,
        micro_batch_size=1,
        global_batch_size=global_batch_size,
        sft=False,
        inter_document_masking=True,
        global_cp_layout="contiguous" if pp_size > 1 else "zigzag",
    )

    # Training feeds every CP rank of a data-parallel replica the same micro-batch, and the
    # padding check below sums the CP shards against one reference. Share one random seed so
    # all ranks draw the same documents; each rank otherwise draws its own lengths.
    seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64, device="cuda")
    torch.distributed.broadcast(seed, src=0)
    torch.manual_seed(seed.item())

    data_iterator = None
    if mpu.get_tensor_model_parallel_rank() == 0:
        data_iterator, _ = create_sft_data_iterator(seq_length)

    cp_batch = get_batch(data_iterator)
    batch = cp_batch.get_batch()
    (
        # NOTE(nightly-sync 26_10_2026): these names are positional -- they must stay in
        # pretrain_hybrid.BATCH_KEYS order. BATCH_KEYS is a main-only convention (ea99fdfce)
        # and is sorted, so the restored dev-only "padding_mask" key belongs between
        # max_seqlen and position_ids. The merge spliced dev's name in second instead, which
        # silently shifted eight of the eleven bindings by one (padding_mask received
        # cu_seqlens, cu_seqlens received cu_seqlens_padded, and so on) -- surfaced by
        # test_sft_batch's `assert padding_mask is None` failing on a cu_seqlens tensor.
        attention_mask,
        cu_seqlens,
        cu_seqlens_padded,
        dynamic_cp_group,
        labels,
        local_cp_size,
        loss_mask,
        max_seqlen,
        padding_mask,
        position_ids,
        tokens,
    ) = [batch[key] for key in pretrain_hybrid.BATCH_KEYS]
    packed_seq_params = cp_batch.get_packed_seq_params()

    # Main's canonical CP backend (#9599) adds a physical padding mask when its padded zigzag
    # route inserts padding; the CP branch below checks it. No other route carries one.
    if padding_mask is not None:
        assert cp_size > 1 and pp_size == 1 and packed_seq_params is not None
    # Packed metadata moved from the forward-step constructor into CPBatch.
    assert (packed_seq_params is None) == (cu_seqlens is None)
    if packed_seq_params is not None:
        assert packed_seq_params.qkv_format == "thd"
        physical = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        (
            torch.testing.assert_close(packed_seq_params.cu_seqlens_q_padded, physical.squeeze(0))
            if packed_seq_params.cu_seqlens_q_padded is not None
            else None
        )

    is_first = mpu.is_pipeline_first_stage()
    is_last = mpu.is_pipeline_last_stage()

    if cp_size > 1 and pp_size == 1:
        # Independent scalar reference: each document owns two chunks per CP
        # rank, then the complete local shard must also divide over SP ranks.
        boundaries = cu_seqlens.flatten().tolist()
        lengths = [
            math.ceil((end - start) / (2 * cp_size)) * (2 * cp_size)
            for start, end in zip(boundaries, boundaries[1:])
        ]
        local_length = sum(lengths) // cp_size
        lengths[-1] += (-local_length % math.lcm(2, tp_size)) * cp_size
        expected_cu = torch.tensor(
            [list(itertools.accumulate([0, *lengths]))],
            device=cu_seqlens.device,
            dtype=cu_seqlens.dtype,
        )
        torch.testing.assert_close(cu_seqlens_padded, expected_cu)
        partitioned_seq_length = sum(lengths) // cp_size
        # The CP ranks together hold exactly the padding the reference layout adds, and every
        # padded slot is masked and zero-filled.
        inserted_padding = sum(lengths) - (boundaries[-1] - boundaries[0])
        padded_slots = torch.zeros(1, dtype=torch.int64, device=cu_seqlens.device)
        if padding_mask is not None:
            padded_slots += padding_mask.sum()
        torch.distributed.all_reduce(padded_slots, group=mpu.get_context_parallel_group())
        assert padded_slots.item() == inserted_padding
        if padding_mask is None:
            assert inserted_padding == 0
        else:
            assert padding_mask.dtype == torch.bool
            assert padding_mask.shape == (1, partitioned_seq_length)
            for tensor in (tokens, labels, loss_mask, position_ids):
                assert not tensor[padding_mask].any()
    else:
        # PP uses the supported contiguous boundary and retains its fixed width.
        # Do not derive this receive shape from the producer's padded output.
        assert cu_seqlens_padded is None
        partitioned_seq_length = seq_length // cp_size

    if pp_size == 1:
        assert tokens is not None
        assert labels is not None
        assert loss_mask is not None
        assert position_ids is not None
        assert cu_seqlens is not None
        assert max_seqlen is not None
        assert attention_mask is None

        assert tokens.shape[1] == partitioned_seq_length
        assert labels.shape[1] == partitioned_seq_length
        assert loss_mask.shape[1] == partitioned_seq_length
        assert position_ids.shape[1] == partitioned_seq_length

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.shape[0] == 1
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length
        assert cu_seqlens.shape[1] >= 2

        assert max_seqlen.shape == (1,)
        assert max_seqlen.dtype == torch.int32
        assert 0 < max_seqlen.item() <= seq_length

    elif is_first:
        assert tokens is not None
        assert position_ids is not None
        assert labels is None
        assert loss_mask is None
        assert cu_seqlens is not None
        assert max_seqlen is not None

        assert tokens.shape[1] == partitioned_seq_length
        assert position_ids.shape[1] == partitioned_seq_length

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length

    elif is_last:
        assert labels is not None
        assert loss_mask is not None
        assert tokens is None
        assert position_ids is None
        assert cu_seqlens is not None
        assert max_seqlen is not None

        assert labels.shape[1] == partitioned_seq_length
        assert loss_mask.shape[1] == partitioned_seq_length

        assert cu_seqlens.dim() == 2
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens[0, 0].item() == 0
        assert cu_seqlens[0, -1].item() == seq_length

    else:
        assert tokens is None
        assert labels is None
        assert loss_mask is None
        assert position_ids is None
        assert cu_seqlens is not None
        assert max_seqlen is not None

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [16, 1024])
def test_get_batch_on_this_cp_rank_per_sequence_balancing(cp_size, seq_length):
    """Verify that per-sequence zigzag balancing selects the correct chunks.

    Constructs a batch with tokens = range(seq_length) and checks that each
    simulated CP rank receives the expected zigzag-interleaved chunks. The
    batch also carries the per-sample dataset_id that BlendedDataset adds,
    which has no sequence dimension and must survive untouched.
    """
    tokens = torch.arange(seq_length, dtype=torch.int64).unsqueeze(0)
    cu_seqlens = torch.tensor([[0, seq_length // 2, seq_length]], dtype=torch.int32)
    max_seqlen = torch.tensor([seq_length // 2], dtype=torch.int32)
    dataset_id = torch.tensor([7], dtype=torch.int64)

    for cp_rank in range(cp_size):
        batch = {
            'tokens': tokens.clone(),
            'cu_seqlens': cu_seqlens.clone(),
            'max_seqlen': max_seqlen.clone(),
            'dataset_id': dataset_id.clone(),
        }

        mock_group = MagicMock()
        with (
            patch('torch.distributed.get_world_size', return_value=cp_size),
            patch('torch.distributed.get_rank', return_value=cp_rank),
        ):
            result = _get_batch_on_this_cp_rank_per_sequence_balancing(batch, cp_group=mock_group)

        if cp_size == 1:
            assert torch.equal(result['tokens'], tokens)
        else:
            # The sequence is split into 2*cp_size equal chunks. This rank
            # gets chunk cp_rank and chunk 2*cp_size - cp_rank - 1.
            chunk_size = seq_length // (2 * cp_size)
            chunk_0_start = cp_rank * chunk_size
            chunk_1_start = (2 * cp_size - cp_rank - 1) * chunk_size
            expected = torch.cat(
                [
                    tokens[0, chunk_0_start : chunk_0_start + chunk_size],
                    tokens[0, chunk_1_start : chunk_1_start + chunk_size],
                ]
            ).unsqueeze(0)
            assert torch.equal(
                result['tokens'], expected
            ), f"cp_rank={cp_rank}: expected {expected}, got {result['tokens']}"

        # cu_seqlens, max_seqlen and dataset_id must be unchanged.
        assert torch.equal(result['cu_seqlens'], cu_seqlens)
        assert torch.equal(result['max_seqlen'], max_seqlen)
        assert torch.equal(result['dataset_id'], dataset_id)


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [16, 1024])
def test_get_batch_on_this_cp_rank_contiguous_keeps_attention_mask_zigzag(cp_size, seq_length):
    micro_batch_size = 2
    tokens = torch.arange(micro_batch_size * seq_length, dtype=torch.int64).view(
        micro_batch_size, seq_length
    )
    sequence_tensors = {
        'tokens': tokens,
        'labels': tokens + 1,
        'loss_mask': torch.ones(micro_batch_size, seq_length),
        'position_ids': torch.arange(seq_length, dtype=torch.int64).repeat(micro_batch_size, 1),
        "decoder_input": torch.stack((tokens, tokens + 100), dim=-1),
        "mtp_input_mask": tokens.remainder(2).to(dtype=torch.bool),
        "padding_mask": tokens.remainder(3) == 0,
    }
    attention_mask = torch.arange(micro_batch_size * seq_length, dtype=torch.int64).view(
        micro_batch_size, 1, seq_length, 1
    )
    cu_seqlens = torch.tensor([[0, seq_length // 2, seq_length]], dtype=torch.int32)
    dataset_id = torch.tensor(7, dtype=torch.int64)

    for cp_rank in range(cp_size):
        batch = {
            **{key: value.clone() for key, value in sequence_tensors.items()},
            'attention_mask': attention_mask.clone(),
            'cu_seqlens': cu_seqlens,
            'dataset_id': dataset_id,
        }
        mock_group = MagicMock()
        with (
            patch('torch.distributed.get_world_size', return_value=cp_size),
            patch('torch.distributed.get_rank', return_value=cp_rank),
        ):
            result = _get_batch_on_this_cp_rank_contiguous(batch, cp_group=mock_group)

        local_sequence_length = seq_length // cp_size
        local_slice = slice(cp_rank * local_sequence_length, (cp_rank + 1) * local_sequence_length)
        for key, value in sequence_tensors.items():
            assert torch.equal(result[key], value[:, local_slice])
            assert result[key].is_contiguous()

        if cp_size == 1:
            expected_mask = attention_mask
        else:
            segment_length = seq_length // (2 * cp_size)
            expected_mask = torch.cat(
                [
                    attention_mask[:, :, cp_rank * segment_length : (cp_rank + 1) * segment_length],
                    attention_mask[
                        :,
                        :,
                        (2 * cp_size - cp_rank - 1)
                        * segment_length : (2 * cp_size - cp_rank)
                        * segment_length,
                    ],
                ],
                dim=2,
            )
        assert torch.equal(result['attention_mask'], expected_mask)
        assert result['cu_seqlens'] is cu_seqlens
        assert result['dataset_id'] is dataset_id


@pytest.mark.parametrize(
    ("cp_rank", "expected_indices"),
    [
        (0, [0, -1, 4, 5, 6, -1, -1, -1]),
        (1, [1, -1, 7, 8, 9, -1, -1, -1]),
        (2, [2, -1, 10, 11, 12, -1, -1, -1]),
        (3, [3, -1, 13, 14, 15, -1, -1, -1]),
    ],
)
@pytest.mark.parametrize("with_contiguous_layout", [False, True])
def test_get_batch_on_this_cp_rank_zigzag_packed(cp_rank, expected_indices, with_contiguous_layout):
    tokens = torch.arange(1, 17).view(1, 16)
    loss_mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    decoder_input = torch.stack((tokens, tokens + 20), dim=-1)
    mtp_input_mask = tokens.remainder(2).to(dtype=torch.bool)
    padding_mask = loss_mask == 0
    cu_seqlens = torch.tensor([[0, 3, 13]], dtype=torch.int32)
    cu_seqlens_padded = torch.tensor([[0, 4, 16]], dtype=torch.int32)
    batch = {
        "tokens": tokens,
        "labels": tokens + 100,
        "loss_mask": loss_mask,
        "position_ids": tokens - 1,
        "decoder_input": decoder_input,
        "mtp_input_mask": mtp_input_mask,
        "padding_mask": padding_mask,
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_padded": cu_seqlens_padded,
        "max_seqlen": torch.tensor([12], dtype=torch.int32),
    }
    parallel_context = SimpleNamespace(
        cp_size=4,
        cp_rank=cp_rank,
        tp_size=4,
        tp_rank=0,
        group_size=16,
        communication_group=MagicMock(),
        group_rank_by_logical_rank=tuple(range(16)),
    )
    cp_group = MagicMock()
    cp_group.size.return_value = 4
    cp_group.rank.return_value = cp_rank
    tp_group = MagicMock()
    tp_group.size.return_value = 4
    with (
        patch("torch.distributed.get_world_size", return_value=4),
        patch("torch.distributed.get_rank", return_value=cp_rank),
        patch(
            "megatron.core.context_parallel.layout._get_layout_parallel_context",
            return_value=parallel_context,
        ),
    ):
        cp_batch = get_batches_on_this_cp_rank(
            batch,
            boundary_layout="contiguous" if with_contiguous_layout else "zigzag",
            dynamic_cp=False,
            cp_group=cp_group,
            additional_layouts=("zigzag",) if with_contiguous_layout else (),
            sequence_parallel=True,
            tp_group=tp_group,
            tp_cp_group=MagicMock(),
            tokens_per_sample=16,
        )
        result = cp_batch.get_batch("zigzag")

    indices = torch.tensor(expected_indices)
    padding = indices < 0
    gathered_indices = indices.clamp_min(0)
    padding = padding | (gathered_indices == 3) | (gathered_indices >= 14)
    expected_tokens = tokens.index_select(1, gathered_indices).masked_fill(padding.view(1, -1), 0)
    expected_loss_mask = loss_mask.index_select(1, gathered_indices).masked_fill(
        padding.view(1, -1), 0
    )
    expected_decoder_input = decoder_input.index_select(1, gathered_indices).masked_fill(
        padding.view(1, -1, 1), 0
    )
    expected_mtp_input_mask = mtp_input_mask.index_select(1, gathered_indices).masked_fill(
        padding.view(1, -1), 0
    )
    expected_padding_mask = padding_mask.index_select(1, gathered_indices).masked_fill(
        padding.view(1, -1), True
    )
    torch.testing.assert_close(result["tokens"], expected_tokens)
    torch.testing.assert_close(result["loss_mask"], expected_loss_mask)
    torch.testing.assert_close(result["decoder_input"], expected_decoder_input)
    torch.testing.assert_close(result["mtp_input_mask"], expected_mtp_input_mask)
    torch.testing.assert_close(result["padding_mask"], expected_padding_mask)
    expected_cu = torch.tensor([[0, 8, 32]], dtype=torch.int32)
    expected_max = 24
    torch.testing.assert_close(result["cu_seqlens_padded"], expected_cu)
    assert result["max_seqlen"].item() == expected_max
    assert (cp_batch.thd_plan is not None) == with_contiguous_layout
    assert set(cp_batch.batches_by_layout) == (
        {"contiguous", "zigzag"} if with_contiguous_layout else {"zigzag"}
    )
    zigzag_packed_seq_params = cp_batch.get_packed_seq_params("zigzag")
    assert zigzag_packed_seq_params is not None
    torch.testing.assert_close(
        zigzag_packed_seq_params.cu_seqlens_q_padded, result["cu_seqlens_padded"].squeeze(0)
    )
    torch.testing.assert_close(zigzag_packed_seq_params.cu_seqlens_q, cu_seqlens.squeeze(0))
    assert zigzag_packed_seq_params.max_seqlen_q == expected_max
    assert zigzag_packed_seq_params.pad_between_seqs
    assert zigzag_packed_seq_params.total_tokens == 32
    torch.testing.assert_close(
        zigzag_packed_seq_params.seq_idx,
        torch.tensor([[0] * 8 + [1] * expected_max], dtype=torch.int32),
    )
    if with_contiguous_layout:
        views = cp_batch.prepare_module_layouts().get_packed_seq_params().cp_layout_views
        assert views.plan is cp_batch.thd_plan
        assert views.plan.contiguous_local_token_count == 1
        assert views.plan.zigzag_local_token_count == 2


def test_metadata_only_cp_batch_skips_sharding():
    batch = dict.fromkeys(pretrain_hybrid.BATCH_KEYS)
    batch["cu_seqlens"] = torch.tensor([[0, 3, 13]], dtype=torch.int32)
    batch["cu_seqlens_padded"] = torch.tensor([[0, 4, 16]], dtype=torch.int32)
    batch["max_seqlen"] = torch.tensor([12], dtype=torch.int32)

    with (
        patch("torch.distributed.get_world_size", return_value=4),
        patch("torch.distributed.get_rank", return_value=0),
        patch("megatron.core.utils.get_batch_on_this_cp_rank") as shard_batch,
    ):
        cp_batch = get_batches_on_this_cp_rank(
            batch,
            boundary_layout="zigzag",
            dynamic_cp=False,
            cp_group=MagicMock(),
            tokens_per_sample=16,
        )

    shard_batch.assert_not_called()
    assert cp_batch.get_batch()["tokens"] is None
    assert cp_batch.get_packed_seq_params("zigzag") is not None


def test_size_one_cp_batch_without_group_skips_sharding():
    tokens = torch.arange(8).view(1, 8)
    batch = {
        "tokens": tokens,
        "cu_seqlens": torch.tensor([[0, 3, 8]], dtype=torch.int32),
        "cu_seqlens_padded": None,
        "max_seqlen": torch.tensor([5], dtype=torch.int32),
    }

    with patch("megatron.core.utils.get_batch_on_this_cp_rank") as shard_batch:
        cp_batch = get_batches_on_this_cp_rank(
            batch, boundary_layout="zigzag", dynamic_cp=False, cp_group=None, tokens_per_sample=8
        )

    shard_batch.assert_not_called()
    assert cp_batch.get_batch()["tokens"] is tokens
    packed_seq_params = cp_batch.get_packed_seq_params()
    assert packed_seq_params is not None
    torch.testing.assert_close(packed_seq_params.cu_seqlens_q, batch["cu_seqlens"].squeeze(0))


def test_intermediate_stage_dynamic_cp_shards_padding_mask_without_token_tensors():
    runtime_cp_group = MagicMock()
    runtime_cp_group.size.return_value = 2
    runtime_cp_group.rank.return_value = 0
    padding_mask = torch.tensor([[False, True, False, True, False, True, False, True]])
    batch = dict.fromkeys(pretrain_hybrid.BATCH_KEYS)
    batch.update(
        {
            "padding_mask": padding_mask,
            "cu_seqlens": torch.tensor([[0, 8]], dtype=torch.int32),
            "cu_seqlens_padded": torch.tensor([[0, 8]], dtype=torch.int32),
            "max_seqlen": torch.tensor([8], dtype=torch.int32),
            "local_cp_size": torch.tensor([2], dtype=torch.int32),
            "dynamic_cp_group": runtime_cp_group,
        }
    )

    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        cp_batch = get_batches_on_this_cp_rank(
            batch, boundary_layout="zigzag", dynamic_cp=True, cp_group=runtime_cp_group
        )

    torch.testing.assert_close(cp_batch.get_batch()["padding_mask"], padding_mask[:, [0, 1, 6, 7]])
    assert cp_batch.get_batch()["tokens"] is None
    assert cp_batch.get_packed_seq_params().cp_group is runtime_cp_group


def test_get_batch_builds_required_cp_layouts():
    cp_size = 4
    seq_length = 16
    if int(os.environ.get("WORLD_SIZE", "1")) < cp_size:
        pytest.skip(f"CP={cp_size} requires at least {cp_size} ranks")
    global_batch_size = int(os.environ.get("WORLD_SIZE", "1")) // cp_size
    args = initialize_test_environment(
        tp_size=1,
        pp_size=1,
        cp_size=cp_size,
        seq_length=seq_length,
        micro_batch_size=1,
        global_batch_size=global_batch_size,
    )
    cfg = pretrain_hybrid.get_run_config()
    cfg.model.transformer.linear_cp_layout = "contiguous"
    cfg.model.transformer.linear_attention_cp_layout = "contiguous"
    cfg.model.transformer.global_cp_layout = "contiguous"
    cfg.model.transformer.attention_cp_layout = "zigzag"

    tokens = torch.arange(seq_length, dtype=torch.int64).view(1, -1)
    batch = {
        "tokens": tokens,
        "labels": tokens + 100,
        "loss_mask": torch.ones_like(tokens, dtype=torch.float32),
        "position_ids": tokens.clone(),
    }
    data_iterator = iter([batch]) if mpu.get_tensor_model_parallel_rank() == 0 else None

    cp_batch = get_batch(data_iterator)
    local_tokens = cp_batch.get_batch()["tokens"]

    cp_rank = mpu.get_context_parallel_rank()
    contiguous_indices = torch.arange(
        cp_rank * (seq_length // cp_size), (cp_rank + 1) * (seq_length // cp_size), device="cuda"
    )
    segment_length = seq_length // (2 * cp_size)
    zigzag_indices = torch.tensor(
        [
            *range(cp_rank * segment_length, (cp_rank + 1) * segment_length),
            *range(
                (2 * cp_size - cp_rank - 1) * segment_length,
                (2 * cp_size - cp_rank) * segment_length,
            ),
        ],
        device="cuda",
    )
    global_tokens = tokens.cuda()
    torch.testing.assert_close(local_tokens, global_tokens.index_select(1, contiguous_indices))
    assert set(cp_batch.batches_by_layout) == {"contiguous", "zigzag"}
    torch.testing.assert_close(
        cp_batch.get_batch("zigzag")["tokens"], global_tokens.index_select(1, zigzag_indices)
    )


@pytest.mark.parametrize(
    ("linear_cp_layout", "cp_size", "use_actual_lengths"),
    [("zigzag", 2, False), ("contiguous", 1, False), ("contiguous", 2, True)],
)
def test_packed_seq_params_expose_actual_thd_lengths_for_contiguous_cp(
    linear_cp_layout, cp_size, use_actual_lengths
):
    actual_cu_seqlens = torch.tensor([[0, 3, 5]], dtype=torch.int32)
    padded_cu_seqlens = torch.tensor([[0, 4, 8]], dtype=torch.int32)
    max_seqlen = torch.tensor([4], dtype=torch.int32)
    batch = {
        "cu_seqlens": actual_cu_seqlens,
        "cu_seqlens_padded": padded_cu_seqlens,
        "dynamic_cp_group": None,
        "local_cp_size": None,
        "max_seqlen": max_seqlen,
    }
    packed_seq_params = _build_packed_seq_params(
        batch, linear_cp_layout, cp_size, tokens_per_sample=8
    )
    assert packed_seq_params is not None
    expected_cu_seqlens = actual_cu_seqlens[0] if use_actual_lengths else padded_cu_seqlens[0]
    assert torch.equal(packed_seq_params.cu_seqlens_q, expected_cu_seqlens)
    assert torch.equal(packed_seq_params.cu_seqlens_kv, expected_cu_seqlens)
    assert torch.equal(packed_seq_params.cu_seqlens_q_padded, padded_cu_seqlens[0])
    assert packed_seq_params.total_tokens == 8


@pytest.mark.parametrize("padding", ["absent", "equal", "actual"])
def test_contiguous_packed_metadata_marks_actual_padding(padding):
    cu = torch.tensor([[0, 3, 8]], dtype=torch.int32)
    padded = None if padding == "absent" else cu.clone()
    if padding == "actual":
        padded = torch.tensor([[0, 4, 12]], dtype=torch.int32)
    params = _build_packed_seq_params(
        {"cu_seqlens": cu, "cu_seqlens_padded": padded, "max_seqlen": torch.tensor([8])},
        "contiguous",
        2,
        tokens_per_sample=8,
    )
    assert params.pad_between_seqs is (padding == "actual")
    assert params.cu_seqlens_q is params.cu_seqlens_kv
    assert params.cu_seqlens_q_padded is params.cu_seqlens_kv_padded


def create_pretrain_data_iterator(
    seq_length: int = 1024, micro_batch_size: int = 1, create_attention_mask: bool = False
):
    text = torch.randint(0, 10000, (micro_batch_size, seq_length + 1), dtype=torch.int64)
    tokens = text[:, :-1].contiguous()
    labels = text[:, 1:].contiguous()
    position_ids = (
        torch.arange(seq_length, dtype=torch.long)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .contiguous()
    )
    loss_mask = torch.ones((micro_batch_size, seq_length), dtype=torch.float)

    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
    }

    if create_attention_mask:
        batch["attention_mask"] = torch.tril(
            torch.ones((micro_batch_size, 1, seq_length, seq_length))
        ).bool()

    return iter([batch])


def test_intermediate_pipeline_batch_uses_config_layout(monkeypatch):
    args = SimpleNamespace(
        sft=False,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
        linear_cp_layout="zigzag",
        global_cp_layout="zigzag",
        linear_attention_cp_layout="zigzag",
    )
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        context_parallel_size=2,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=None,
        dynamic_context_parallel=False,
        linear_cp_layout="contiguous",
        global_cp_layout="contiguous",
        linear_attention_cp_layout="contiguous",
    )
    monkeypatch.setattr(pretrain_hybrid, "get_args", lambda: args)
    # The batch flags come from the data section (a loader-only one here: plain GPT flags).
    monkeypatch.setattr(
        pretrain_hybrid,
        "get_run_config",
        lambda: SimpleNamespace(model=SimpleNamespace(transformer=config), data=DataConfig()),
    )
    monkeypatch.setattr(pretrain_hybrid.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    # Without a collection, get_batch reads the global pipeline group for MTP placement.
    monkeypatch.setattr(pretrain_hybrid.mpu, "get_pipeline_model_parallel_group", lambda: None)
    monkeypatch.setattr(pretrain_hybrid, "is_first_or_last_pipeline_stage", lambda stage: False)
    monkeypatch.setattr(pretrain_hybrid, "mtp_on_this_rank_func", lambda **kwargs: False)

    batch = get_batch(None)

    assert set(batch.batches_by_layout) == {"contiguous"}
    assert all(value is None for value in batch.get_batch().values())
    assert batch.get_packed_seq_params() is None


def test_sequence_packing_batch_uses_context_parallel_batch_interface():
    tokens = torch.tensor([[1, 2]])
    labels = torch.tensor([[2, 3]])
    loss_mask = torch.ones(1, 2)
    position_ids = torch.tensor([[0, 1]])
    padding_mask = torch.zeros(1, 2, dtype=torch.bool)
    packed_seq_params = PackedSeqParams(qkv_format="thd", cp_partition_mode="zigzag")
    scheduler_batch = ContextParallelBatch(
        boundary_layout="zigzag",
        batches_by_layout={
            "zigzag": {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
                "padding_mask": padding_mask,
            }
        },
        packed_seq_params_by_layout={"zigzag": packed_seq_params},
    )
    args = SimpleNamespace(sequence_packing_scheduler=None, dynamic_context_parallel=True)
    config = SimpleNamespace(
        sequence_packing_scheduler="dp_balanced",
        dynamic_context_parallel=False,
        virtual_pipeline_model_parallel_size=None,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=1,
        linear_cp_layout="zigzag",
        global_cp_layout="zigzag",
        linear_attention_cp_layout="zigzag",
    )
    run_config = SimpleNamespace(
        model=SimpleNamespace(transformer=config),
        data=DataConfig(),
        train=SimpleNamespace(micro_batch_size=1),
    )

    with (
        patch.object(pretrain_hybrid, "get_args", return_value=args),
        patch.object(pretrain_hybrid, "get_run_config", return_value=run_config),
        patch.object(
            pretrain_hybrid, "mtp_on_this_rank_func", return_value=True
        ) as mtp_on_this_rank,
        patch.object(
            pretrain_hybrid,
            "get_batch_on_this_rank_for_sequence_packing",
            return_value=scheduler_batch,
        ) as fetch_batch,
    ):
        pg_collection = ProcessGroupCollection(pp=object())
        cp_batch = get_batch(None, pg_collection=pg_collection)

    # main's ea99fdfce returns the scheduler's ContextParallelBatch straight through;
    # finalize_packed_seq_params() now runs inside the model path, not in get_batch.
    assert cp_batch is scheduler_batch
    assert fetch_batch.call_args.kwargs["return_context_parallel_batch"]
    assert fetch_batch.call_args.kwargs["pg_collection"] is pg_collection
    # get_batch passes the collection's pipeline group, so mtp_on_this_rank does not fall back
    # to the global grid.
    assert mtp_on_this_rank.call_args.kwargs["pp_group"] is pg_collection.pp
    assert set(cp_batch.batches_by_layout) == {"zigzag"}
    assert cp_batch.get_packed_seq_params() is packed_seq_params
    batch = cp_batch.get_batch()
    assert batch["tokens"] is tokens
    assert batch["labels"] is labels
    assert batch["loss_mask"] is loss_mask
    assert batch["position_ids"] is position_ids
    assert batch["padding_mask"] is padding_mask


@pytest.mark.parametrize("script", [pretrain_gpt, pretrain_hybrid], ids=["gpt", "hybrid"])
def test_get_batch_reuses_run_config_without_rebuilding(script, monkeypatch):
    args = SimpleNamespace()
    configs = [
        SimpleNamespace(
            sequence_packing_scheduler="dp_balanced",
            dynamic_context_parallel=False,
            virtual_pipeline_model_parallel_size=None,
            pipeline_model_parallel_layout=None,
            mtp_num_layers=None,
        )
        for _ in range(2)
    ]
    cfg = SimpleNamespace(model=SimpleNamespace(transformer=configs[0]))
    # NOTE(nightly-sync 30_10_2026): main's #8525 (51039e527) wrote this test against main's
    # get_batch, which returns the scheduler result untouched. Dev keeps its frontend
    # prepare_packed_seq_params hook (see the 26_10_2026 notes in pretrain_gpt.py and
    # pretrain_hybrid.py), which reads the result's packed-seq metadata, so a bare object()
    # is not a valid scheduler result on dev. Stub the hook and return a MagicMock: every
    # main assertion is kept, and the hook must also receive the same run-config transformer.
    result = MagicMock()
    fetch_batch = MagicMock(return_value=result)
    prepare = MagicMock()
    monkeypatch.setattr(script, "get_args", lambda: args)
    monkeypatch.setattr(script, "get_run_config", lambda: cfg)
    monkeypatch.setattr(script, "mtp_on_this_rank_func", lambda **kwargs: False)
    monkeypatch.setattr(script, "get_batch_on_this_rank_for_sequence_packing", fetch_batch)
    monkeypatch.setattr(script, "prepare_packed_seq_params", prepare)
    pg_collection = ProcessGroupCollection(pp=object())

    # Repeated microbatches use the already-built config, regardless of CLI object identity.
    for _ in range(2):
        assert script.get_batch(None, pg_collection=pg_collection) is result
        assert fetch_batch.call_args.kwargs["config"] is configs[0]
        assert prepare.call_args.args[1] is configs[0]
    previous_args = args
    args = SimpleNamespace(**vars(previous_args))
    assert args == previous_args and args is not previous_args
    assert script.get_batch(None, pg_collection=pg_collection) is result
    assert fetch_batch.call_args.kwargs["config"] is configs[0]

    # A new run supplies its own model config; no cached CLI config leaks across runs.
    cfg = SimpleNamespace(model=SimpleNamespace(transformer=configs[1]))
    for _ in range(2):
        assert script.get_batch(None, pg_collection=pg_collection) is result
        assert fetch_batch.call_args.kwargs["config"] is configs[1]
        assert prepare.call_args.args[1] is configs[1]


@pytest.mark.parametrize("script", [pretrain_gpt, pretrain_hybrid], ids=["gpt", "hybrid"])
@pytest.mark.parametrize("explicit_pg_collection", [True, False])
def test_unpacked_get_batch_places_mtp_by_the_callers_pipeline_group(
    script, explicit_pg_collection, monkeypatch
):
    """Without sequence packing, MTP placement uses the caller's pipeline group, else the global."""
    args = SimpleNamespace(
        sft=False,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
    )
    config = SimpleNamespace(
        sequence_packing_scheduler=None,
        context_parallel_size=1,
        dynamic_context_parallel=False,
        virtual_pipeline_model_parallel_size=None,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=1,
        linear_cp_layout="zigzag",
        global_cp_layout="zigzag",
        linear_attention_cp_layout="zigzag",
    )
    global_pp_group = object()
    global_grid = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_group=lambda: global_pp_group,
    )
    mtp_on_this_rank = MagicMock(return_value=False)
    monkeypatch.setattr(script, "get_args", lambda: args)
    monkeypatch.setattr(
        script,
        "get_run_config",
        lambda: SimpleNamespace(model=SimpleNamespace(transformer=config), data=DataConfig()),
    )
    monkeypatch.setattr(script, "mpu", global_grid)
    monkeypatch.setattr(script, "mtp_on_this_rank_func", mtp_on_this_rank)
    # An intermediate stage without MTP or cu_seqlens returns before reading any data.
    monkeypatch.setattr(script, "is_first_or_last_pipeline_stage", lambda vp_stage: False)

    caller_pp_group = object()
    pg_collection = ProcessGroupCollection(pp=caller_pp_group) if explicit_pg_collection else None
    batch = script.get_batch(None, pg_collection=pg_collection)
    # pretrain_hybrid wraps the empty batch in a ContextParallelBatch.
    values = list(batch.get_batch().values()) if script is pretrain_hybrid else batch
    assert values == [None] * len(script.BATCH_KEYS)

    expected = caller_pp_group if explicit_pg_collection else global_pp_group
    assert mtp_on_this_rank.call_args.kwargs["pp_group"] is expected


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("pp_size", [1, 2, 4])
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [1024, 4096])
@pytest.mark.parametrize("create_attention_mask", [True, False])
@pytest.mark.parametrize("micro_batch_size", [1, 4])
def test_pretrain_batch(
    tp_size, pp_size, cp_size, seq_length, create_attention_mask, micro_batch_size
):
    if tp_size * pp_size * cp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size * pp_size * cp_size > torch.cuda.device_count() ({tp_size * pp_size * cp_size} > {torch.cuda.device_count()})"
        )
    dp_size = int(os.environ.get("WORLD_SIZE", 1)) // (tp_size * pp_size * cp_size)
    global_batch_size = micro_batch_size * dp_size
    args = initialize_test_environment(
        tp_size,
        pp_size,
        cp_size,
        seq_length,
        micro_batch_size,
        global_batch_size=global_batch_size,
        sft=False,
        create_attention_mask=create_attention_mask,
    )

    data_iterator = None
    if mpu.get_tensor_model_parallel_rank() == 0:
        data_iterator = create_pretrain_data_iterator(
            seq_length,
            micro_batch_size=micro_batch_size,
            create_attention_mask=create_attention_mask,
        )

    cp_batch = get_batch(data_iterator)
    batch = cp_batch.get_batch()
    (
        # NOTE(nightly-sync 26_10_2026): these names are positional -- they must stay in
        # pretrain_hybrid.BATCH_KEYS order. BATCH_KEYS is a main-only convention (ea99fdfce)
        # and is sorted, so the restored dev-only "padding_mask" key belongs between
        # max_seqlen and position_ids. The merge spliced dev's name in second instead, which
        # silently shifted eight of the eleven bindings by one (padding_mask received
        # cu_seqlens, cu_seqlens received cu_seqlens_padded, and so on) -- surfaced by
        # test_sft_batch's `assert padding_mask is None` failing on a cu_seqlens tensor.
        attention_mask,
        cu_seqlens,
        cu_seqlens_padded,
        dynamic_cp_group,
        labels,
        local_cp_size,
        loss_mask,
        max_seqlen,
        padding_mask,
        position_ids,
        tokens,
    ) = [batch[key] for key in pretrain_hybrid.BATCH_KEYS]
    packed_seq_params = cp_batch.get_packed_seq_params()

    assert padding_mask is None
    # Packed metadata moved from the forward-step constructor into CPBatch.
    assert (packed_seq_params is None) == (cu_seqlens is None)
    if packed_seq_params is not None:
        assert packed_seq_params.qkv_format == "thd"
        physical = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        (
            torch.testing.assert_close(packed_seq_params.cu_seqlens_q_padded, physical.squeeze(0))
            if packed_seq_params.cu_seqlens_q_padded is not None
            else None
        )

    is_first = mpu.is_pipeline_first_stage()
    is_last = mpu.is_pipeline_last_stage()
    seq_len_per_rank = seq_length // cp_size

    if pp_size == 1:
        # Single pipeline stage: all tensors present
        assert tokens is not None
        assert labels is not None
        assert loss_mask is not None
        assert position_ids is not None
        assert cu_seqlens is None
        assert cu_seqlens_padded is None
        assert max_seqlen is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert tokens.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected tokens shape ({micro_batch_size}, {seq_len_per_rank}), got {tokens.shape}"
        assert labels.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected labels shape ({micro_batch_size}, {seq_len_per_rank}), got {labels.shape}"
        assert loss_mask.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected loss_mask shape ({micro_batch_size}, {seq_len_per_rank}), got {loss_mask.shape}"
        assert position_ids.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected position_ids shape ({micro_batch_size}, {seq_len_per_rank}), got {position_ids.shape}"

        assert tokens.dtype == torch.int64
        assert labels.dtype == torch.int64
        assert loss_mask.dtype == torch.float32
        assert position_ids.dtype == torch.int64

        assert loss_mask.sum().item() == micro_batch_size * seq_len_per_rank

        if create_attention_mask:
            assert attention_mask is not None
            assert attention_mask.shape == (
                micro_batch_size,
                1,
                seq_len_per_rank,
                seq_length,
            ), f"Expected attention_mask shape ({micro_batch_size}, 1, {seq_len_per_rank}, {seq_length}), got {attention_mask.shape}"
            assert attention_mask.dtype == torch.bool
        else:
            assert attention_mask is None

    elif is_first:
        # First pipeline stage: tokens, position_ids, and optionally attention_mask
        assert tokens is not None
        assert position_ids is not None
        assert labels is None
        assert loss_mask is None
        assert cu_seqlens is None
        assert cu_seqlens_padded is None
        assert max_seqlen is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert tokens.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected tokens shape ({micro_batch_size}, {seq_len_per_rank}), got {tokens.shape}"
        assert position_ids.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected position_ids shape ({micro_batch_size}, {seq_len_per_rank}), got {position_ids.shape}"

        assert tokens.dtype == torch.int64
        assert position_ids.dtype == torch.int64

        if create_attention_mask:
            assert attention_mask is not None
            assert attention_mask.shape == (
                micro_batch_size,
                1,
                seq_len_per_rank,
                seq_length,
            ), f"Expected attention_mask shape ({micro_batch_size}, 1, {seq_len_per_rank}, {seq_length}), got {attention_mask.shape}"
            assert attention_mask.dtype == torch.bool
        else:
            assert attention_mask is None

    elif is_last:
        # Last pipeline stage: labels, loss_mask, and optionally attention_mask
        assert labels is not None
        assert loss_mask is not None
        assert tokens is None
        assert position_ids is None
        assert cu_seqlens is None
        assert cu_seqlens_padded is None
        assert max_seqlen is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

        assert labels.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected labels shape ({micro_batch_size}, {seq_len_per_rank}), got {labels.shape}"
        assert loss_mask.shape == (
            micro_batch_size,
            seq_len_per_rank,
        ), f"Expected loss_mask shape ({micro_batch_size}, {seq_len_per_rank}), got {loss_mask.shape}"

        assert labels.dtype == torch.int64
        assert loss_mask.dtype == torch.float32

        assert loss_mask.sum().item() == micro_batch_size * seq_len_per_rank

        if create_attention_mask:
            assert attention_mask is not None
            assert attention_mask.shape == (
                micro_batch_size,
                1,
                seq_len_per_rank,
                seq_length,
            ), f"Expected attention_mask shape ({micro_batch_size}, 1, {seq_len_per_rank}, {seq_length}), got {attention_mask.shape}"
            assert attention_mask.dtype == torch.bool
        else:
            assert attention_mask is None

    else:
        # Intermediate pipeline stages: all None
        assert tokens is None
        assert labels is None
        assert loss_mask is None
        assert position_ids is None
        assert attention_mask is None
        assert cu_seqlens is None
        assert cu_seqlens_padded is None
        assert max_seqlen is None
        assert dynamic_cp_group is None
        assert local_cp_size is None

    Utils.destroy_model_parallel()


def create_dynamic_cp_data_iterator(seq_length: int = 1024, cp_size: int = 1):
    """Create a scheduled packed batch for the standard dynamic-CP fetch path."""
    # Pack n_seqs equal-length sequences; total length must be divisible by 2 * cp_size for CP splitting
    device = torch.cuda.current_device()
    n_seqs = max(2, 2 * cp_size)
    align = max(1, 2 * cp_size)
    seq_len_each = (seq_length // n_seqs // align) * align
    if seq_len_each == 0:
        seq_len_each = align
    total_seq_len = n_seqs * seq_len_each

    text = torch.randint(0, 10000, (total_seq_len + 1,), dtype=torch.int64, device=device)
    tokens = text[:-1].contiguous()  # (total_seq_len,)
    labels = text[1:].contiguous()  # (total_seq_len,)
    loss_mask = torch.ones((total_seq_len,), dtype=torch.float32, device=device)
    position_ids = torch.cat(
        [torch.arange(seq_len_each, dtype=torch.int64, device=device) for _ in range(n_seqs)]
    )  # (total_seq_len,)

    cu_seqlens = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(
                torch.tensor([seq_len_each] * n_seqs, dtype=torch.int64, device=device), dim=0
            ).to(torch.int32),
        ]
    )  # (n_seqs + 1,)
    max_seqlen = torch.tensor([seq_len_each], dtype=torch.int32, device=device)
    local_cp_size_tensor = torch.tensor([cp_size], dtype=torch.int32, device=device)

    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "max_seqlen": max_seqlen,
        "local_cp_size": local_cp_size_tensor,
    }

    if cp_size > 1:
        batch["cu_seqlens_padded"] = cu_seqlens.clone()

    # The standard scheduler emits flat CUDA tensors before TP broadcast and CP slicing.
    return iter([{key: value.reshape(-1).cuda() for key, value in batch.items()}])


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("seq_length", [1024])
@pytest.mark.parametrize("create_attention_mask", [False])
def test_dynamic_cp_batch(tp_size, cp_size, seq_length, create_attention_mask):
    if tp_size * cp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size * cp_size > torch.cuda.device_count() ({tp_size * cp_size} > {torch.cuda.device_count()})"
        )

    args = initialize_test_environment(
        tp_size,
        1,
        cp_size,
        seq_length,
        1,
        16,
        sft=False,
        dynamic_context_parallel=True,
        create_attention_mask=create_attention_mask,
    )

    data_iterator = None
    if mpu.get_tensor_model_parallel_rank() == 0:
        data_iterator = create_dynamic_cp_data_iterator(seq_length, cp_size=cp_size)

    cp_batch = get_batch(data_iterator)
    batch = cp_batch.get_batch()
    # NOTE(nightly-sync 2026-10-27): main's DCP V2 rewrite (ea99fdfce) builds this batch in
    # get_batch_on_this_rank_for_sequence_packing(return_context_parallel_batch=True), which
    # keeps the packing/CP metadata in the batch view and omits keys that the scheduler does
    # not produce (attention_mask). The merge kept that code path, so read BATCH_KEYS
    # tolerantly as main's version of this test does, and keep dev's padding_mask and
    # PackedSeqParams checks. The names are positional in pretrain_hybrid.BATCH_KEYS order.
    (
        attention_mask,
        cu_seqlens,
        cu_seqlens_padded,
        dynamic_cp_group,
        labels,
        local_cp_size,
        loss_mask,
        max_seqlen,
        padding_mask,
        position_ids,
        tokens,
    ) = [batch.get(key) for key in pretrain_hybrid.BATCH_KEYS]
    packed_seq_params = cp_batch.get_packed_seq_params()

    assert padding_mask is not None
    assert packed_seq_params is not None

    # Presence checks
    assert tokens is not None
    assert labels is not None
    assert loss_mask is not None
    assert position_ids is not None
    assert attention_mask is None
    assert cu_seqlens is not None
    assert max_seqlen is not None
    assert local_cp_size is not None

    # Data iterator parameters (must match create_dynamic_cp_data_iterator)
    n_seqs = max(2, 2 * cp_size)
    align = max(1, 2 * cp_size)
    seq_len_each = (seq_length // n_seqs // align) * align
    if seq_len_each == 0:
        seq_len_each = align
    total_seq_len = n_seqs * seq_len_each

    # Shape: DynamicCP CP splitting gives total_seq_len // cp_size tokens per rank
    seq_len_per_rank = total_seq_len // cp_size
    assert tokens.shape == (
        1,
        seq_len_per_rank,
    ), f"Expected tokens shape (1, {seq_len_per_rank}), got {tokens.shape}"
    assert labels.shape == (
        1,
        seq_len_per_rank,
    ), f"Expected labels shape (1, {seq_len_per_rank}), got {labels.shape}"
    assert loss_mask.shape == (
        1,
        seq_len_per_rank,
    ), f"Expected loss_mask shape (1, {seq_len_per_rank}), got {loss_mask.shape}"
    assert position_ids.shape == (
        1,
        seq_len_per_rank,
    ), f"Expected position_ids shape (1, {seq_len_per_rank}), got {position_ids.shape}"
    assert padding_mask.shape == (
        1,
        seq_len_per_rank,
    ), f"Expected padding_mask shape (1, {seq_len_per_rank}), got {padding_mask.shape}"

    # Dtype checks
    assert tokens.dtype == torch.int64
    assert labels.dtype == torch.int64
    assert loss_mask.dtype == torch.float32
    assert position_ids.dtype == torch.int64
    assert padding_mask.dtype == torch.bool
    assert not padding_mask.any()

    # Loss mask is all-ones (no masking in the DynamicCP pretrain dataloader)
    assert loss_mask.sum().item() == seq_len_per_rank

    # cu_seqlens: 2-D int32 (1, n_seqs + 1) after flatten_batch_for_packed_sequences.
    assert cu_seqlens.shape == (
        1,
        n_seqs + 1,
    ), f"Expected cu_seqlens shape (1, {n_seqs + 1}), got {cu_seqlens.shape}"
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens[0, 0].item() == 0
    assert cu_seqlens[0, -1].item() == total_seq_len

    # max_seqlen: scalar int32 equal to the per-sequence length in the iterator
    assert max_seqlen.shape == (1,)
    assert max_seqlen.dtype == torch.int32
    assert max_seqlen.item() == seq_len_each

    # local_cp_size: scalar int32 equal to cp_size
    assert local_cp_size.shape == (1,)
    assert local_cp_size.dtype == torch.int32
    assert local_cp_size.item() == cp_size

    # cp_size is parametrized over values greater than one.
    assert cu_seqlens_padded is not None
    assert cu_seqlens_padded.shape == (1, n_seqs + 1)
    assert cu_seqlens_padded.dtype == torch.int32
    assert cu_seqlens_padded[0, 0].item() == 0
    assert cu_seqlens_padded[0, -1].item() == total_seq_len
    assert dynamic_cp_group is not None

    # The same sequence-packing metadata is also returned through PackedSeqParams.
    expected_cu_seqlens = torch.arange(
        0, total_seq_len + 1, seq_len_each, dtype=torch.int32, device=tokens.device
    )
    assert torch.equal(packed_seq_params.cu_seqlens_q, expected_cu_seqlens)
    assert torch.equal(packed_seq_params.cu_seqlens_kv, expected_cu_seqlens)
    assert torch.equal(packed_seq_params.cu_seqlens_q_padded, expected_cu_seqlens)
    assert torch.equal(packed_seq_params.cu_seqlens_kv_padded, expected_cu_seqlens)
    assert packed_seq_params.max_seqlen_q == seq_len_each
    assert packed_seq_params.max_seqlen_kv == seq_len_each
    assert packed_seq_params.local_cp_size == cp_size
    assert packed_seq_params.cp_group is not None

    Utils.destroy_model_parallel()


def create_inter_document_masking_data_iterator(seq_length: int = 1024, micro_batch_size: int = 2):
    """Create a mock data iterator for inter-document masking with mbs > 1.

    Mimics what default_collate produces from GPTDataset with
    inter_document_masking=True: each sample has its own padded cu_seqlens
    row, collated into (micro_batch_size, padded_len).
    """
    padded_len = seq_length + 1
    cu_seqlens = torch.full((micro_batch_size, padded_len), seq_length, dtype=torch.int32)
    max_seqlens = []

    for i in range(micro_batch_size):
        n_docs = torch.randint(2, 6, (1,)).item()
        boundaries = sorted(torch.randint(1, seq_length, (n_docs - 1,)).tolist())
        boundaries = [0] + boundaries + [seq_length]
        for j, val in enumerate(boundaries):
            cu_seqlens[i, j] = val
        seg_lengths = [boundaries[k + 1] - boundaries[k] for k in range(len(boundaries) - 1)]
        max_seqlens.append(max(seg_lengths))

    max_seqlen = torch.tensor(max_seqlens, dtype=torch.int32)

    tokens = torch.randint(0, 10000, (micro_batch_size, seq_length), dtype=torch.int64)
    labels = torch.randint(0, 10000, (micro_batch_size, seq_length), dtype=torch.int64)
    loss_mask = torch.ones(micro_batch_size, seq_length, dtype=torch.float32)
    position_ids = (
        torch.arange(seq_length, dtype=torch.int64)
        .unsqueeze(0)
        .expand(micro_batch_size, -1)
        .clone()
    )

    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "max_seqlen": max_seqlen,
    }
    return iter([batch])


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
@pytest.mark.parametrize("seq_length", [1024])
def test_inter_document_masking_multi_mbs_batch(tp_size, micro_batch_size, seq_length):
    """Verify cu_seqlens is correctly broadcast and merged when mbs > 1 with TP > 1.

    Regression test: the receiver in get_batch_on_this_tp_rank used to allocate
    cu_seqlens as (1, numel) instead of (mbs, padded_len), which caused
    flatten_batch_for_packed_sequences to silently drop all samples after the
    first on non-zero TP ranks.
    """
    if tp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size > torch.cuda.device_count() "
            f"({tp_size} > {torch.cuda.device_count()})"
        )

    dp_size = int(os.environ.get("WORLD_SIZE", 1)) // tp_size
    global_batch_size = micro_batch_size * dp_size
    args = initialize_test_environment(
        tp_size,
        pp_size=1,
        cp_size=1,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        sft=False,
        inter_document_masking=True,
    )

    data_iterator = None
    if mpu.get_tensor_model_parallel_rank() == 0:
        data_iterator = create_inter_document_masking_data_iterator(
            seq_length, micro_batch_size=micro_batch_size
        )

    cp_batch = get_batch(data_iterator)
    batch = cp_batch.get_batch()
    (
        # NOTE(nightly-sync 26_10_2026): these names are positional -- they must stay in
        # pretrain_hybrid.BATCH_KEYS order. BATCH_KEYS is a main-only convention (ea99fdfce)
        # and is sorted, so the restored dev-only "padding_mask" key belongs between
        # max_seqlen and position_ids. The merge spliced dev's name in second instead, which
        # silently shifted eight of the eleven bindings by one (padding_mask received
        # cu_seqlens, cu_seqlens received cu_seqlens_padded, and so on) -- surfaced by
        # test_sft_batch's `assert padding_mask is None` failing on a cu_seqlens tensor.
        attention_mask,
        cu_seqlens,
        cu_seqlens_padded,
        dynamic_cp_group,
        labels,
        local_cp_size,
        loss_mask,
        max_seqlen,
        padding_mask,
        position_ids,
        tokens,
    ) = [batch[key] for key in pretrain_hybrid.BATCH_KEYS]
    packed_seq_params = cp_batch.get_packed_seq_params()

    assert padding_mask is None
    # Packed metadata moved from the forward-step constructor into CPBatch.
    assert (packed_seq_params is None) == (cu_seqlens is None)
    if packed_seq_params is not None:
        assert packed_seq_params.qkv_format == "thd"
        physical = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        (
            torch.testing.assert_close(packed_seq_params.cu_seqlens_q_padded, physical.squeeze(0))
            if packed_seq_params.cu_seqlens_q_padded is not None
            else None
        )

    total_tokens = micro_batch_size * seq_length

    assert tokens is not None
    assert tokens.shape == (1, total_tokens)
    assert labels is not None
    assert labels.shape == (1, total_tokens)
    assert loss_mask is not None
    assert loss_mask.shape == (1, total_tokens)
    assert position_ids is not None
    assert position_ids.shape == (1, total_tokens)

    assert cu_seqlens is not None
    assert cu_seqlens.dim() == 2
    assert cu_seqlens.shape[0] == 1
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens[0, 0].item() == 0
    assert cu_seqlens[0, -1].item() == total_tokens
    assert cu_seqlens.shape[1] >= micro_batch_size + 1

    assert max_seqlen is not None
    assert max_seqlen.numel() == 1

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("script", [pretrain_gpt, pretrain_hybrid], ids=["gpt", "hybrid"])
@pytest.mark.parametrize(
    "sequence_packing_scheduler,is_packed_sequence",
    [(None, True), ("dp_balanced", True), ("dp_balanced", False)],
)
@pytest.mark.parametrize("vp_size", [None, 2])
def test_packed_sequence_dataset_built_on_rank(
    script, sequence_packing_scheduler, is_packed_sequence, vp_size
):
    """Check that TP rank 0 of every PP stage builds the dataset for packed sequences.

    Without the sequence-packing scheduler, middle PP stages read the packing metadata from their
    own data iterator. The scheduler runs on every PP stage and reads its input there, also when
    the dataset itself is not a packed-sequence dataset.
    """
    tp_size, pp_size = 2, 4
    if tp_size * pp_size > torch.cuda.device_count():
        pytest.skip(
            f"Skipping test because tp_size * pp_size > torch.cuda.device_count() "
            f"({tp_size * pp_size} > {torch.cuda.device_count()})"
        )
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vp_size,
    )
    tp_rank = mpu.get_tensor_model_parallel_rank()
    pp_rank = mpu.get_pipeline_model_parallel_rank()

    # Deliberately stale CLI settings must not control config-owned dataset placement.
    args = SimpleNamespace(
        sequence_packing_scheduler=None if sequence_packing_scheduler else "dp_balanced"
    )
    config = SimpleNamespace(
        sequence_packing_scheduler=sequence_packing_scheduler,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=None,
    )
    vp_stages = [None] if vp_size is None else range(vp_size)
    # Both scripts use the shared predicate, which reads the run's model config.
    with (
        patch.object(global_vars, "get_args", return_value=args),
        patch.object(
            global_vars,
            "get_run_config",
            return_value=SimpleNamespace(model=SimpleNamespace(transformer=config)),
        ),
    ):
        for vp_stage in vp_stages:
            built = script.is_dataset_built_on_rank(
                vp_stage=vp_stage, is_packed_sequence=is_packed_sequence
            )
            assert built == (tp_rank == 0), f"{tp_rank=} {pp_rank=} {vp_stage=}"

    Utils.destroy_model_parallel()
