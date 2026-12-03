# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import sys

import pytest

from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.training.arguments import parse_args, validate_args


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (False, None),
        (True, ["ag", "rs"]),
        ([], ["ag", "rs"]),
        (["rs", "ag", "rs"], ["ag", "rs"]),
    ],
)
def test_gtp_nccl_ub_is_normalized(value, expected):
    config = ModelParallelConfig(gtp_remat_nccl_ub=value, gtp_expert_remat_nccl_ub=value)

    assert config.gtp_remat_nccl_ub == expected
    assert config.gtp_expert_remat_nccl_ub == expected


def test_dynamic_cp_selects_default_scheduler_and_variable_lengths():
    config = ModelParallelConfig(dynamic_context_parallel=True, max_seqlen_per_dp_cp_rank=4096)

    assert config.sequence_packing_scheduler == "default_dynamic_cp"
    assert config.variable_seq_lengths is True


def test_dynamic_cp_rejects_non_dynamic_scheduler():
    with pytest.raises(ValueError, match="requires.*default_dynamic_cp"):
        ModelParallelConfig(
            dynamic_context_parallel=True,
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=4096,
        )


def test_default_dynamic_cp_scheduler_requires_dynamic_cp():
    with pytest.raises(ValueError, match="requires.*dynamic_context_parallel=True"):
        ModelParallelConfig(
            sequence_packing_scheduler="default_dynamic_cp", max_seqlen_per_dp_cp_rank=4096
        )


def test_dynamic_cp_rejects_deterministic_mode():
    with pytest.raises(ValueError, match="does not support deterministic_mode"):
        ModelParallelConfig(
            dynamic_context_parallel=True, deterministic_mode=True, max_seqlen_per_dp_cp_rank=4096
        )


def test_static_packing_preserves_deterministic_mode():
    config = ModelParallelConfig(
        sequence_packing_scheduler="dp_balanced",
        deterministic_mode=True,
        max_seqlen_per_dp_cp_rank=4096,
    )

    assert config.deterministic_mode
    assert not config.dynamic_context_parallel


@pytest.mark.parametrize("alignment", [None, "32", "max"])
def test_packed_padding_cli_normalizes_alignment(monkeypatch, alignment):
    argv = ["test_model_parallel_config.py"]
    if alignment is not None:
        argv += ["--pad-packed-seq-alignment", alignment]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_args()
    config = ModelParallelConfig(
        pad_packed_seq_alignment=args.pad_packed_seq_alignment, max_seqlen_per_dp_cp_rank=128
    )
    assert config.pad_packed_seq_alignment == (32 if alignment == "32" else alignment)


def _te_cross_entropy_training_args(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['test_model_parallel_config.py'])
    args = parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.max_position_embeddings = 1024
    args.seq_length = 1024
    args.micro_batch_size = 1
    # Let validate_args derive a global batch size that is valid for the
    # active data-parallel size in distributed unit-test jobs.
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = 'NullTokenizer'
    args.vocab_size = 1024
    args.cross_entropy_loss_fusion = True
    args.cross_entropy_fusion_impl = 'te'
    return args


def test_te_cross_entropy_loss_fusion_is_allowed_in_model_parallel_config():
    config = ModelParallelConfig(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te')

    assert config.cross_entropy_loss_fusion
    assert config.cross_entropy_fusion_impl == 'te'


def test_native_cross_entropy_loss_fusion_is_allowed():
    config = ModelParallelConfig(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='native')

    assert config.cross_entropy_loss_fusion
    assert config.cross_entropy_fusion_impl == 'native'


def test_te_cross_entropy_loss_fusion_is_allowed_by_training_args(monkeypatch):
    args = _te_cross_entropy_training_args(monkeypatch)
    monkeypatch.setattr('megatron.training.arguments.is_te_min_version', lambda version: True)

    validated_args = validate_args(args)

    assert validated_args.cross_entropy_loss_fusion
    assert validated_args.cross_entropy_fusion_impl == 'te'


def test_te_cross_entropy_loss_fusion_requires_te_2_19(monkeypatch):
    args = _te_cross_entropy_training_args(monkeypatch)
    monkeypatch.setattr('megatron.training.arguments.is_te_min_version', lambda version: False)

    with pytest.raises(AssertionError, match="disabled due to stability issues"):
        validate_args(args)


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize(
    "alignment,capacity,valid",
    [("max", 18, False), ("max", 24, True), (6, 24, True), (8, 24, True)],
)
def test_packed_padding_preserves_sequence_parallel_divisibility(
    cp_size, alignment, capacity, valid
):
    kwargs = dict(
        tensor_model_parallel_size=4,
        context_parallel_size=cp_size,
        sequence_packing_scheduler="dp_balanced",
        pad_packed_seq_alignment=alignment,
        max_seqlen_per_dp_cp_rank=capacity,
    )
    # Without sequence parallelism, TP does not constrain the padded token length.
    ModelParallelConfig(**kwargs)
    if valid:
        config = ModelParallelConfig(sequence_parallel=True, **kwargs)
        from megatron.core.datasets.data_schedule_utils import get_packed_sequence_alignment

        effective_alignment, _ = get_packed_sequence_alignment(config, 4)
        assert effective_alignment % 4 == 0
        assert capacity % effective_alignment == 0
    else:
        with pytest.raises(AssertionError, match="sequence-parallel TP divisibility"):
            ModelParallelConfig(sequence_parallel=True, **kwargs)


@pytest.mark.parametrize(
    "flag",
    [
        "gtp_remat_block_weight_gather",
        "gtp_remat_forward_lookahead_gather",
        "gtp_remat_hold_mtp_layer_gather",
    ],
)
def test_gtp_remat_gather_flags_require_gtp_remat(flag):
    with pytest.raises(ValueError, match=f"{flag} requires GTP_remat"):
        ModelParallelConfig(**{flag: True})
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, **{flag: True})
    ModelParallelConfig(expert_tensor_parallel_num_weight_shards=2, **{flag: True})


@pytest.mark.parametrize(
    "flag", ["gtp_remat_hold_output_layer_gather", "gtp_remat_block_entry_weight_gather"]
)
def test_gtp_remat_gather_flags_require_dense_gtp_remat(flag):
    # The block-entry gather also needs the block gather; set it for every flag.
    kwargs = {flag: True, "gtp_remat_block_weight_gather": True}
    with pytest.raises(ValueError, match=f"{flag} requires dense GTP_remat"):
        ModelParallelConfig(expert_tensor_parallel_num_weight_shards=2, **kwargs)
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, **kwargs)


def test_block_entry_weight_gather_requires_block_weight_gather():
    with pytest.raises(ValueError, match="requires gtp_remat_block_weight_gather"):
        ModelParallelConfig(
            tensor_parallel_num_weight_shards=2, gtp_remat_block_entry_weight_gather=True
        )


@pytest.mark.parametrize(
    "flag",
    [
        "gtp_remat_copy_first_wgrad_fold",
        "gtp_remat_fused_wgrad_finite_check",
        "gtp_remat_fused_wgrad_fold",
    ],
)
def test_gtp_remat_wgrad_flags_require_gtp_remat(flag):
    with pytest.raises(ValueError, match=f"{flag} requires GTP_remat"):
        ModelParallelConfig(**{flag: True})
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, **{flag: True})
    ModelParallelConfig(expert_tensor_parallel_num_weight_shards=4, **{flag: True})


def test_device_grad_finite_check_requires_fused_wgrad_finite_check():
    kwargs = dict(tensor_parallel_num_weight_shards=2, gtp_remat_device_grad_finite_check=True)
    with pytest.raises(ValueError, match="requires gtp_remat_fused_wgrad_finite_check"):
        ModelParallelConfig(**kwargs)
    ModelParallelConfig(gtp_remat_fused_wgrad_finite_check=True, **kwargs)


def test_late_chain_head_fold_requires_an_fp32_accumulation_group():
    """The fp32-accumulation reduce-scatter runs only on a group of more than two ranks
    without a symmetric-memory reduce-scatter."""
    flag = dict(gtp_remat_late_chain_head_fold=True)
    for kwargs in (
        dict(tensor_parallel_num_weight_shards=2, expert_tensor_parallel_num_weight_shards=2),
        dict(tensor_parallel_num_weight_shards=4, gtp_remat_nccl_ub=["rs"]),
        {},
    ):
        with pytest.raises(ValueError, match="gtp_remat_late_chain_head_fold requires a GTP"):
            ModelParallelConfig(**kwargs, **flag)
    ModelParallelConfig(tensor_parallel_num_weight_shards=4, gtp_remat_nccl_ub=["ag"], **flag)
    ModelParallelConfig(
        tensor_parallel_num_weight_shards=4,
        gtp_remat_nccl_ub=["rs"],
        expert_tensor_parallel_num_weight_shards=4,
        **flag,
    )


def test_separate_rs_communicator_requires_dense_symmetric_memory_reduce_scatter():
    flag = dict(gtp_remat_separate_rs_communicator=True)
    with pytest.raises(ValueError, match="requires gtp_remat_nccl_ub with rs"):
        ModelParallelConfig(tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["ag"], **flag)
    with pytest.raises(ValueError, match="requires dense GTP_remat"):
        ModelParallelConfig(
            expert_tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["rs"], **flag
        )
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["rs"], **flag)


def test_wgrad_side_stream_requires_dense_gtp_remat():
    with pytest.raises(ValueError, match="gtp_remat_wgrad_side_stream requires dense GTP_remat"):
        ModelParallelConfig(
            expert_tensor_parallel_num_weight_shards=2, gtp_remat_wgrad_side_stream=True
        )
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, gtp_remat_wgrad_side_stream=True)


def test_hold_gdp_in_proj_wgrad_requires_wgrad_side_stream():
    kwargs = dict(tensor_parallel_num_weight_shards=2, gtp_remat_hold_gdp_in_proj_wgrad=True)
    with pytest.raises(ValueError, match="requires gtp_remat_wgrad_side_stream"):
        ModelParallelConfig(**kwargs)
    ModelParallelConfig(gtp_remat_wgrad_side_stream=True, **kwargs)


def test_direct_embedding_wgrad_requires_dense_symmetric_reduce_scatter():
    flag = dict(gtp_remat_direct_embedding_wgrad=True)
    with pytest.raises(ValueError, match="gtp_remat_direct_embedding_wgrad requires dense"):
        ModelParallelConfig(
            expert_tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["rs"], **flag
        )
    with pytest.raises(
        ValueError, match="gtp_remat_direct_embedding_wgrad requires gtp_remat_nccl_ub"
    ):
        ModelParallelConfig(tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["ag"], **flag)
    with pytest.raises(ValueError, match="gtp_remat_direct_embedding_wgrad requires deterministic"):
        ModelParallelConfig(
            tensor_parallel_num_weight_shards=2,
            gtp_remat_nccl_ub=["rs"],
            deterministic_mode=True,
            **flag,
        )
    ModelParallelConfig(tensor_parallel_num_weight_shards=2, gtp_remat_nccl_ub=["rs"], **flag)
