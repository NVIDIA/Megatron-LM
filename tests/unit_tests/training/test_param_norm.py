# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models import GPTModelConfig
from megatron.training.utils import common_utils
from tests.unit_tests.process_group_test_utils import cleanup_process_groups
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(autouse=True)
def release_test_process_groups():
    """Release test-owned subgroups without rebuilding the default communicator."""
    existing_groups = set(torch.distributed.distributed_c10d._world.pg_map)
    yield
    # MPU cleanup drops references, but c10d retains NCCL groups and their threads.
    # Iterate the registry in creation order, skipping groups already destroyed by
    # MPU cleanup. Preserve the session's default group and any inherited groups.
    for group in list(torch.distributed.distributed_c10d._world.pg_map):
        if group not in existing_groups and group is not torch.distributed.group.WORLD:
            torch.distributed.destroy_process_group(group)


def _build_tiny_moe_gpt(
    tensor_parallel_size: int,
    expert_parallel_size: int,
    expert_tensor_parallel_size: int,
    tensor_parallel_num_weight_shards: int | None = None,
    expert_tensor_parallel_num_weight_shards: int | None = None,
    bf16: bool = False,
    add_bias_linear: bool = False,
) -> GPTModel:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=4,
        ffn_hidden_size=16,
        num_moe_experts=2,
        moe_ffn_hidden_size=16,
        # Shared experts do not support linear biases.
        moe_shared_expert_intermediate_size=None if add_bias_linear else 16,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_token_dispatcher_type="alltoall",
        tensor_model_parallel_size=tensor_parallel_size,
        expert_model_parallel_size=expert_parallel_size,
        expert_tensor_parallel_size=expert_tensor_parallel_size,
        tensor_parallel_num_weight_shards=tensor_parallel_num_weight_shards,
        expert_tensor_parallel_num_weight_shards=expert_tensor_parallel_num_weight_shards,
        sequence_parallel=tensor_parallel_size > 1,
        use_cpu_initialization=True,
        add_bias_linear=add_bias_linear,
        normalization="RMSNorm",
        moe_grouped_gemm=True,
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts, moe_grouped_gemm=True
        ),
        vocab_size=16,
        max_sequence_length=8,
        position_embedding_type="rope",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    if not add_bias_linear:
        assert any(".shared_experts." in name for name, _ in model.named_parameters())
    return model.cuda()


def _fill_parameters_with_ones(model: GPTModel) -> None:
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1.0)


@pytest.mark.parametrize("group_size", (2, 4))
def test_param_norm_excludes_nonzero_gtp_padding_across_ranks(group_size):
    """Changing padding/shard count must not change the logical parameter norm."""
    logical = torch.arange(1, 11, dtype=torch.float32).reshape(5, 2)
    padded = torch.full((4 * group_size, 2), 100.0, dtype=torch.bfloat16)
    padded[:5] = logical
    squared_norm = 0.0
    for rank in range(group_size):
        param = padded[4 * rank : 4 * (rank + 1)].clone()
        param.pad_length = 4 * group_size - 5
        param.group = SimpleNamespace(size=lambda: group_size, rank=lambda: rank)
        # A whole FP32 master or converted compute copy need not retain metadata.
        data = param.float()
        original_data = data.clone()
        unpadded = common_utils._get_unpadded_param_data(param, data)
        if rank >= 2:
            assert unpadded is None  # Padding can occupy entire trailing ranks.
        else:
            assert unpadded.numel() == (8 if rank == 0 else 2)
            assert unpadded.data_ptr() == data.data_ptr()
            squared_norm += unpadded.square().sum().item()
        torch.testing.assert_close(data, original_data)
        torch.testing.assert_close(param.float(), original_data)

    assert squared_norm == logical.square().sum().item()


@pytest.mark.parametrize(
    ("start", "end", "padding", "expected"),
    ((0, 2, 0, [3.0, 4.0]), (1, 4, 2, [4.0]), (2, 8, 6, []), (8, 8, 0, [])),
    ids=("no-padding-in-fragment", "crosses-padding", "all-padding", "empty"),
)
def test_param_norm_uses_optimizer_fragment_padding(start, end, padding, expected):
    param = torch.tensor([[3.0, 4.0], [100.0, 100.0], [100.0, 100.0], [100.0, 100.0]])
    param.pad_length = 3
    param.group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    data = param.flatten()[start:end].clone()
    # DistributedOptimizer stamps each fragment, including explicit zero padding.
    data.gtp_pad_zeros = padding
    original_data = data.clone()

    unpadded = common_utils._get_unpadded_param_data(param, data)

    if expected:
        torch.testing.assert_close(unpadded.flatten(), torch.tensor(expected))
        assert unpadded.data_ptr() == data.data_ptr()
    else:
        assert unpadded is None
    torch.testing.assert_close(data, original_data)


def test_param_norm_preserves_unpadded_data_and_skips_absent_owner():
    param = torch.tensor([[3.0, 4.0]])
    assert common_utils._get_unpadded_param_data(param, param) is param
    assert common_utils._get_unpadded_param_data(param, None) is None


def test_mimo_param_norm_skips_frozen_pp1_module(monkeypatch):
    class _ProcessGroup:
        def size(self):
            return 1

    class _TinyMimoModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Linear(1, 1, bias=False)
            self.modality_submodules = torch.nn.ModuleDict(
                {"images": torch.nn.Linear(1, 1, bias=False)}
            )
            self.mimo_config = SimpleNamespace(
                module_to_grid_map={"images": object(), "language": object()}
            )

    model = _TinyMimoModel()
    model.modality_submodules["images"].requires_grad_(False)
    module_pg = SimpleNamespace(pp=_ProcessGroup())
    pg_collection = {"images": module_pg, "language": module_pg}
    calls = []
    all_reduce_calls = 0

    original_zeros = torch.zeros

    def _cpu_zeros(*args, **kwargs):
        kwargs.pop("device", None)
        return original_zeros(*args, **kwargs)

    def _record_all_reduce(*args, **kwargs):
        nonlocal all_reduce_calls
        all_reduce_calls += 1

    def _module_norm(module_models, force_create_fp32_copy=False, **kwargs):
        calls.append((module_models, force_create_fp32_copy, kwargs))
        return torch.tensor(9.0)

    monkeypatch.setattr(common_utils.torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(common_utils.torch.distributed, "all_reduce", _record_all_reduce)
    monkeypatch.setattr(common_utils, "calc_params_l2_norm", _module_norm)

    norm = common_utils._calc_mimo_params_l2_norm([model], pg_collection)

    assert norm == 3.0
    assert all(call[0] == [model.language_model] for call in calls)
    assert all(call[2]["trainable_only"] for call in calls)
    assert all_reduce_calls == 1


@pytest.mark.parametrize(
    ("tensor_parallel_size", "expert_parallel_size", "expert_tensor_parallel_size"),
    ((2, 2, 1), (2, 1, 2), (4, 1, 2), (2, 1, 4)),
    ids=("expert-parallel", "expert-tensor-parallel", "tp-larger-than-etp", "etp-larger-than-tp"),
)
def test_moe_param_norm_counts_each_logical_parameter_once(
    run_config,
    tensor_parallel_size: int,
    expert_parallel_size: int,
    expert_tensor_parallel_size: int,
):
    """Parameter norm should be invariant to expert and expert-tensor parallelism."""
    if Utils.world_size < 4 or Utils.world_size % 4 != 0:
        pytest.skip("test requires a world size divisible by four")

    try:
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )
        reference_model = _build_tiny_moe_gpt(
            tensor_parallel_size=1, expert_parallel_size=1, expert_tensor_parallel_size=1
        )
        run_config.model = GPTModelConfig(transformer=reference_model.config, vocab_size=16)
        _fill_parameters_with_ones(reference_model)
        expected_numel = sum(param.numel() for param in reference_model.parameters())
        expected_norm = math.sqrt(expected_numel)
        reference_norm = common_utils.calc_params_l2_norm(reference_model)

        assert reference_norm == pytest.approx(expected_norm)
        del reference_model

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tensor_parallel_size,
            expert_model_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
        )
        distributed_model = _build_tiny_moe_gpt(
            tensor_parallel_size=tensor_parallel_size,
            expert_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
        )
        _fill_parameters_with_ones(distributed_model)

        actual_norm = common_utils.calc_params_l2_norm(distributed_model)

        assert actual_norm == pytest.approx(expected_norm)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.flaky_in_dev
def test_moe_param_norm_uses_expert_gtp_topology_when_it_differs_from_dense_gtp(run_config):
    """Expert parameters must use EGTP even when EP, TP, and ETP alone do not distinguish them."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        GTPShardedParam,
        reset_gtp_state,
        update_gtp_config,
    )
    from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

    if not HAVE_GTP:
        pytest.skip("GTP requires TransformerEngine >= 2.19")
    if Utils.world_size < 2 or Utils.world_size % 2 != 0:
        pytest.skip("test requires an even world size")

    # Keep the all-ones assertion focused on topology rather than physical GTP padding.
    original_pad_for_alignment = GTP_CONFIG.pad_for_alignment
    update_gtp_config(pad_for_alignment=0)

    try:
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )
        reference_model = _build_tiny_moe_gpt(
            tensor_parallel_size=1, expert_parallel_size=1, expert_tensor_parallel_size=1
        )
        run_config.model = GPTModelConfig(transformer=reference_model.config, vocab_size=16)
        _fill_parameters_with_ones(reference_model)
        expected_numel = sum(param.numel() for param in reference_model.parameters())
        expected_norm = math.sqrt(expected_numel)
        del reference_model

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            gtp_remat_size=1,
            expert_gtp_remat_size=2,
        )
        model = _build_tiny_moe_gpt(
            tensor_parallel_size=1,
            expert_parallel_size=1,
            expert_tensor_parallel_size=1,
            tensor_parallel_num_weight_shards=1,
            expert_tensor_parallel_num_weight_shards=2,
        )
        _fill_parameters_with_ones(model)

        expert_params = [param for name, param in model.named_parameters() if ".experts." in name]
        assert any(isinstance(param, GTPShardedParam) for param in expert_params)

        actual_norm = common_utils.calc_params_l2_norm(model)

        assert actual_norm == pytest.approx(expected_norm)
    finally:
        update_gtp_config(pad_for_alignment=original_pad_for_alignment)
        reset_gtp_state()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("use_distributed_optimizer", (False, True), ids=("optimizer", "distopt"))
@pytest.mark.parametrize(
    (
        "tensor_parallel_size",
        "expert_parallel_size",
        "expert_tensor_parallel_size",
        "gtp_weight_remat_size",
        "expert_gtp_weight_remat_size",
    ),
    (
        (2, 2, 1, 1, 1),
        (2, 1, 2, 1, 1),
        (4, 1, 2, 1, 1),
        (2, 1, 4, 1, 1),
        pytest.param(1, 1, 1, 1, 2, marks=pytest.mark.flaky_in_dev),
    ),
    ids=(
        "expert-parallel",
        "expert-tensor-parallel",
        "tp-larger-than-etp",
        "etp-larger-than-tp",
        "expert-gtp-differs-from-dense-gtp",
    ),
)
def test_moe_gradient_stats_and_clipping_count_each_logical_gradient_once(
    tensor_parallel_size: int,
    expert_parallel_size: int,
    expert_tensor_parallel_size: int,
    gtp_weight_remat_size: int,
    expert_gtp_weight_remat_size: int,
    use_distributed_optimizer: bool,
):
    """Gradient norm, clipping, and zero count should include each logical gradient once."""
    if expert_gtp_weight_remat_size > 1:
        from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

        if not HAVE_GTP:
            pytest.skip("GTP requires TransformerEngine >= 2.19")
    if Utils.world_size < 4 or Utils.world_size % 4 != 0:
        pytest.skip("test requires a world size divisible by four")

    original_pad_for_alignment = None
    if expert_gtp_weight_remat_size > 1:
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            GTP_CONFIG,
            update_gtp_config,
        )

        # Keep the all-ones assertion focused on topology rather than physical GTP padding.
        original_pad_for_alignment = GTP_CONFIG.pad_for_alignment
        update_gtp_config(pad_for_alignment=0)

    try:
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )
        reference_model = _build_tiny_moe_gpt(
            tensor_parallel_size=1, expert_parallel_size=1, expert_tensor_parallel_size=1, bf16=True
        )
        expected_numel = sum(param.numel() for param in reference_model.parameters())
        expected_norm = math.sqrt(expected_numel)
        del reference_model

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tensor_parallel_size,
            expert_model_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
            gtp_remat_size=gtp_weight_remat_size,
            expert_gtp_remat_size=expert_gtp_weight_remat_size,
        )
        model = _build_tiny_moe_gpt(
            tensor_parallel_size=tensor_parallel_size,
            expert_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
            tensor_parallel_num_weight_shards=(tensor_parallel_size * gtp_weight_remat_size),
            expert_tensor_parallel_num_weight_shards=(
                expert_tensor_parallel_size * expert_gtp_weight_remat_size
            ),
            bf16=True,
        )
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True, use_distributed_optimizer=use_distributed_optimizer
        )
        model = DistributedDataParallel(model.config, ddp_config, model)

        max_norm = expected_norm / 2.0
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=0.0,
                bf16=True,
                clip_grad=max_norm,
                log_num_zeros_in_grad=True,
                use_distributed_optimizer=use_distributed_optimizer,
            ),
            [model],
        )

        for param in model.parameters():
            assert hasattr(param, "main_grad")
            param.main_grad.zero_()

        found_inf = optimizer.prepare_grads()
        assert not found_inf
        assert optimizer.count_zeros() == expected_numel

        for param in model.parameters():
            param.main_grad.fill_(1.0)

        update_successful, actual_norm, actual_num_zeros = optimizer.step()

        assert update_successful
        assert actual_num_zeros == 0
        actual_norm_value = (
            actual_norm.item() if isinstance(actual_norm, torch.Tensor) else actual_norm
        )
        assert actual_norm_value == pytest.approx(expected_norm)

        expected_clip_coefficient = max_norm / (expected_norm + 1.0e-6)
        grads_checked = 0
        for param in optimizer.get_parameters():
            if param.grad is None:
                continue
            torch.testing.assert_close(
                param.grad,
                torch.full_like(param.grad, expected_clip_coefficient),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            grads_checked += 1
        assert grads_checked > 0
    finally:
        if expert_gtp_weight_remat_size > 1:
            from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
                reset_gtp_state,
                update_gtp_config,
            )

            update_gtp_config(pad_for_alignment=original_pad_for_alignment)
            reset_gtp_state()
        Utils.destroy_model_parallel()


def test_layer_wise_muon_grad_norm_uses_expert_tp_group_for_row_parallel_bias():
    """LayerWise Muon must deduplicate replicated expert FC2 bias grads over ETP.

    With TP=2, EP=2, and ETP=1, every rank is ETP rank zero.  The two EP ranks own
    distinct row-parallel expert biases, so both gradients must contribute to the global
    norm. Falling back to the regular TP rank drops the expert on TP rank one and
    undercounts the squared norm by a factor of two.
    """
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
    from megatron.core.process_groups_config import ProcessGroupCollection

    if Utils.world_size < 4 or Utils.world_size % 4 != 0:
        pytest.skip("test requires a world size divisible by four")

    tensor_parallel_size = 2
    expert_parallel_size = 2
    expert_tensor_parallel_size = 1

    try:
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tensor_parallel_size,
            expert_model_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
        )
        model = _build_tiny_moe_gpt(
            tensor_parallel_size=tensor_parallel_size,
            expert_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
            bf16=True,
            add_bias_linear=True,
        )

        expert_fc2_biases = [
            param
            for name, param in model.named_parameters()
            if ".experts." in name and ".linear_fc2.bias" in name
        ]
        assert len(expert_fc2_biases) == model.config.num_moe_experts // expert_parallel_size
        for parameter in expert_fc2_biases:
            assert parameter.ndim == 1
            assert parameter.allreduce is False
            assert parameter.tensor_model_parallel is False

        from megatron.training.training import wrap_model_chunks_with_ddp

        model = wrap_model_chunks_with_ddp(
            [model],
            model.config,
            DistributedDataParallelConfig(),
            use_layer_wise_distributed_optimizer=True,
        )[0]
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="muon",
                lr=0.0,
                weight_decay=0.0,
                bf16=True,
                use_distributed_optimizer=False,
                use_layer_wise_distributed_optimizer=True,
                muon_tp_mode="duplicated",
            ),
            [model],
            use_gloo_process_groups=False,
            pg_collection=pg_collection,
        )

        # The expert biases are Adam params of the expert-DP sibling DistOpt; the chain's norm
        # must still count each of them once.
        assert any(
            isinstance(sub_optimizer, LayerWiseDistributedOptimizer)
            for sub_optimizer in optimizer.chained_optimizers
        )
        assert pg_collection.tp.size() == tensor_parallel_size
        assert pg_collection.expt_tp.size() == expert_tensor_parallel_size

        for parameter in model.parameters():
            parameter.main_grad.zero_()
        for parameter in expert_fc2_biases:
            parameter.main_grad.fill_(1.0)
        assert optimizer.prepare_grads() is False

        actual_norm = optimizer.get_grad_norm()
        actual_norm_value = (
            actual_norm.item() if isinstance(actual_norm, torch.Tensor) else actual_norm
        )
        expected_norm = math.sqrt(model.config.num_moe_experts * model.config.hidden_size)

        assert actual_norm_value == pytest.approx(expected_norm)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("expert_parallel_size", (1, 2))
def test_layer_wise_param_norm_counts_owners_before_param_sync(run_config, expert_parallel_size):
    """Norms use updated owner weights while non-owner model copies remain stale."""
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
    from megatron.core.process_groups_config import ProcessGroupCollection

    if Utils.world_size < 4 or Utils.world_size % 2 != 0:
        pytest.skip("test requires an even world size of at least four")

    try:
        Utils.initialize_model_parallel(expert_model_parallel_size=expert_parallel_size)
        model = _build_tiny_moe_gpt(
            tensor_parallel_size=1,
            expert_parallel_size=expert_parallel_size,
            expert_tensor_parallel_size=1,
            bf16=True,
        ).bfloat16()
        run_config.model = GPTModelConfig(transformer=model.config, vocab_size=16)
        _fill_parameters_with_ones(model)
        expected_numel = sum(
            p.numel() * (1 if getattr(p, "allreduce", True) else expert_parallel_size)
            for p in model.parameters()
        )
        from megatron.training.training import wrap_model_chunks_with_ddp

        model = wrap_model_chunks_with_ddp(
            [model],
            model.config,
            DistributedDataParallelConfig(overlap_param_gather=True),
            use_layer_wise_distributed_optimizer=True,
        )[0]
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="muon",
                lr=0.0,
                bf16=True,
                use_layer_wise_distributed_optimizer=True,
                muon_tp_mode="duplicated",
            ),
            [model],
            use_gloo_process_groups=False,
            pg_collection=pg_collection,
        )
        # The Adam params belong to sibling DistOpts, which mark their params DP-sharded too.
        layer_wise_optimizers = [
            sub_optimizer
            for sub_optimizer in optimizer.chained_optimizers
            if isinstance(sub_optimizer, LayerWiseDistributedOptimizer)
        ]
        assert len(layer_wise_optimizers) == 1
        assert layer_wise_optimizers[0].overlap_param_gather
        params = list(model.parameters())
        assert all(getattr(p, "main_param_sharded", False) for p in params)
        assert common_utils.calc_params_l2_norm(model) == pytest.approx(math.sqrt(expected_numel))
        assert common_utils.calc_params_l2_norm(
            model, force_create_fp32_copy=True
        ) == pytest.approx(math.sqrt(expected_numel))

        # Simulate an optimizer update before DDP's next parameter gather. Use an
        # exactly representable value, so rounding cannot explain a norm mismatch.
        with torch.no_grad():
            for param in params:
                main_param = getattr(param, "main_param", None)
                if main_param is not None:
                    main_param.fill_(2.0)
                else:
                    torch.testing.assert_close(param, torch.ones_like(param))
                    assert common_utils._get_param_data(param, False, True) == (None, True)
        assert common_utils.calc_params_l2_norm(model) == pytest.approx(
            2.0 * math.sqrt(expected_numel)
        )
        # Explicit model-copy mode must continue to read the unsynchronized copies.
        assert common_utils.calc_params_l2_norm(model, force_create_fp32_copy=True) < (
            2.0 * math.sqrt(expected_numel)
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("sharding_strategy", ["no_shard", "optim_grads_params"])
def test_mfsdp_v2_param_norm_counts_each_logical_parameter_once(run_config, sharding_strategy):
    """Megatron-FSDP v2 adds every rank's shards and counts replicated parameters once."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        config = TransformerConfig(
            num_layers=1, hidden_size=16, num_attention_heads=4, ffn_hidden_size=32
        )
        block = TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).cuda()
        with torch.no_grad():
            for param in block.parameters():
                param.fill_(1.0)
        expected_norm = math.sqrt(sum(param.numel() for param in block.parameters()))
        run_config.ddp = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy=sharding_strategy,
        )
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=run_config.ddp,
            module=block,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        assert common_utils.calc_params_l2_norm([model]) == pytest.approx(expected_norm)
    finally:
        Utils.destroy_model_parallel()
