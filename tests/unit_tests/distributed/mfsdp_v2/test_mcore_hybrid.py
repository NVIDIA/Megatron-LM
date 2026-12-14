# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hybrid data-parallel placement and training tests for the MFSDP v2 adapter."""

import os
from dataclasses import replace

import pytest
import torch
from torch.distributed.tensor import Replicate, Shard

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import RowAtomic
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def model_parallel_cleanup(distributed_setup):
    """Initialize distributed state and clean up the topology created by each test."""
    yield
    destroy_model_parallel()


def _config() -> TransformerConfig:
    return TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )


def _build_model_and_optimizer(
    config, outer_size, outer_strategy, inner_strategy="optim_grads_params", optimizer_name="sgd"
):
    """Build a model and optimizer over the already-initialized DP topology.

    ``outer_size`` must match what initialize_model_parallel was given: it selects the
    adapter's mesh, while the process groups it maps onto come from the caller.
    """
    process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_parallel_cuda_manual_seed(1234)
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy=inner_strategy,
            num_distributed_optimizer_instances=outer_size,
            outer_dp_sharding_strategy=outer_strategy,
        ),
        module=TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
            device="cuda", dtype=config.params_dtype
        ),
        pg_collection=process_group_collection,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer=optimizer_name,
            lr=1.0e-2,
            weight_decay=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=False,
            clip_grad=0.0,
            muon_split_qkv=False,
        ),
        [model],
    )
    return model, optimizer


def _train(model, optimizer, steps=3, microbatches=1):
    """Train an existing model and return per-step losses.

    With ``microbatches`` > 1 each step accumulates gradients, and every microbatch
    but the last runs inside ``no_sync`` -- which is how MCore's schedules tell a
    data-parallel wrapper which backward finalizes gradients.
    """
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        batches = []
        for index in range(microbatches):
            # Rank-dependent but step-deterministic input, so every configuration
            # sees the same global batch however the domain is split. Microbatches
            # differ so that dropping any of them changes the result.
            hidden = torch.arange(
                1, model.config.hidden_size + 1, device="cuda", dtype=torch.bfloat16
            ).view(1, 1, -1).expand(8, 2, -1) * (torch.distributed.get_rank() + 1 + step + index)
            batches.append(hidden)
        batch_iterator = iter(batches)

        def forward():
            output = model(hidden_states=next(batch_iterator), attention_mask=None)
            return torch.nn.functional.mse_loss(
                output.float(), torch.zeros_like(output, dtype=torch.float32)
            )

        step_losses = run_forward_backward_on_microbatches(
            model, forward, num_microbatches=microbatches
        )
        success, _, _ = optimizer.step()
        assert success
        # No update happens until optimizer.step(), so every microbatch in a step sees
        # the same parameters; averaging them matches what train_step reports.
        losses.append(torch.stack(step_losses).float().mean())
    return torch.stack(losses)


@pytest.mark.parametrize("inner_strategy", ["optim_grads", "optim_grads_params"])
@pytest.mark.parametrize("outer_strategy", ["no_shard", "optim"], ids=["hsdp", "hfsdp"])
def test_hybrid_placements(model_parallel_cleanup, outer_strategy, inner_strategy):
    """Parameters and gradients expose the configured hybrid optimizer placements."""
    Utils.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=2)
    process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_parallel_cuda_manual_seed(1234)
    config = _config()
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy=inner_strategy,
            num_distributed_optimizer_instances=2,
            outer_dp_sharding_strategy=outer_strategy,
        ),
        module=TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
            device="cuda", dtype=config.params_dtype
        ),
        pg_collection=process_group_collection,
    )
    expected_outer = Replicate() if outer_strategy == "no_shard" else Shard(0)
    for parameter in model.parameters():
        assert parameter.data.placements == (expected_outer, Shard(0))

    hidden = torch.randn(8, 2, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    def forward():
        output = model(hidden_states=hidden, attention_mask=None)
        return torch.nn.functional.mse_loss(
            output.float(), torch.zeros_like(output, dtype=torch.float32), reduction="sum"
        )

    run_forward_backward_on_microbatches(model, forward)

    graded = [p for p in model.parameters() if p.grad is not None]
    assert graded, "no gradients to inspect"
    for parameter in graded:
        assert parameter.grad.device_mesh.mesh_dim_names == ("dp_outer", "dp_shard")
        assert parameter.grad.placements == (expected_outer, Shard(0))


@pytest.mark.parametrize("optimizer_name", ["sgd", "muon"])
@pytest.mark.parametrize("microbatches", [1, 2])
@pytest.mark.parametrize("outer_strategy", ["no_shard", "optim"])
@pytest.mark.parametrize("inner_strategy", ["optim_grads", "optim_grads_params"])
def test_hybrid_matches_zero3_reference(
    model_parallel_cleanup, outer_strategy, inner_strategy, microbatches, optimizer_name
):
    """Compare losses against ZeRO-3 sharded across all DP ranks.

    With eight ranks, the reference uses a 1D mesh of size 8 and the hybrid
    run uses a 2D mesh of shape (2 outer, 4 inner).
    Both runs use the same global batches, including no_sync accumulation.
    """
    config = _config()
    Utils.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=1)
    model, optimizer = _build_model_and_optimizer(
        config, 1, "no_shard", optimizer_name=optimizer_name
    )
    reference = _train(model, optimizer, microbatches=microbatches)
    del model, optimizer
    destroy_model_parallel()

    outer_size = 2
    Utils.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=outer_size)
    model, optimizer = _build_model_and_optimizer(
        config, outer_size, outer_strategy, inner_strategy, optimizer_name
    )
    actual = _train(model, optimizer, microbatches=microbatches)
    assert torch.isfinite(reference).all()
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=0)


@pytest.mark.parametrize("microbatches", [1, 2])
@pytest.mark.parametrize("outer_strategy", ["no_shard", "optim"], ids=["hsdp", "hfsdp"])
def test_hybrid_per_token_loss_matches_zero3_reference(
    model_parallel_cleanup, outer_strategy, microbatches
):
    """Per-token loss scales gradients by the whole hybrid mesh, as ZeRO-3 over all ranks does.

    SGD keeps a wrong gradient scale visible in the losses; Muon would normalize it away.
    """
    config = replace(_config(), calculate_per_token_loss=True)
    Utils.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=1)
    model, optimizer = _build_model_and_optimizer(config, 1, "no_shard")
    reference = _train(model, optimizer, microbatches=microbatches)
    del model, optimizer
    destroy_model_parallel()

    outer_size = 2
    Utils.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=outer_size)
    model, optimizer = _build_model_and_optimizer(config, outer_size, outer_strategy)
    actual = _train(model, optimizer, microbatches=microbatches)
    assert torch.isfinite(reference).all()
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=0)


@pytest.mark.parametrize("outer_strategy", ["no_shard", "optim"], ids=["hsdp", "hfsdp"])
def test_moe_hybrid_per_token_loss_matches_zero3_reference(model_parallel_cleanup, outer_strategy):
    """Per-token loss scales expert gradients by the whole hybrid expert mesh."""
    ep_size = 2
    outer_size = 2
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size % (outer_size * ep_size):
        pytest.skip("MoE + hybrid needs a world size divisible by EP * outer DP size.")

    def _run(current_outer_size, current_outer_strategy):
        Utils.initialize_model_parallel(
            1,
            1,
            expert_model_parallel_size=ep_size,
            num_distributed_optimizer_instances=current_outer_size,
            expert_num_distributed_optimizer_instances=current_outer_size,
        )
        process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(1234)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=4,
            expert_model_parallel_size=ep_size,
            moe_layer_freq=[0, 1],
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_grouped_gemm=True,
            moe_ffn_hidden_size=128,
            add_bias_linear=False,
            use_cpu_initialization=True,
            params_dtype=torch.float32,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            gradient_accumulation_fusion=False,
            attention_backend=AttnBackend.unfused,
            calculate_per_token_loss=True,
        )
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads",
                expert_data_parallel_sharding_strategy="optim_grads_params",
                num_distributed_optimizer_instances=current_outer_size,
                expert_num_distributed_optimizer_instances=current_outer_size,
                outer_dp_sharding_strategy=current_outer_strategy,
                expert_outer_dp_sharding_strategy=current_outer_strategy,
            ),
            module=HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=128,
                max_sequence_length=8,
                hybrid_layer_pattern="*E",
                pg_collection=process_group_collection,
            ).cuda(),
            pg_collection=process_group_collection,
        )
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="sgd",
                lr=1.0e-3,
                weight_decay=0.0,
                use_distributed_optimizer=False,
                clip_grad=0.0,
                muon_split_qkv=False,
            ),
            [model],
        )

        rank = torch.distributed.get_rank()
        base = torch.arange(16, device="cuda").view(2, 8)
        position_ids = torch.arange(8, device="cuda").repeat(2, 1)
        expert_grad_norm = None
        losses = []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            batch_iterator = iter(
                (base + rank * 7 + step * 13 + index * 19) % 128 for index in range(2)
            )

            def forward(it=batch_iterator):
                output = model(input_ids=next(it), position_ids=position_ids, attention_mask=None)
                return torch.nn.functional.mse_loss(
                    output.float(), torch.zeros_like(output, dtype=torch.float32)
                )

            step_losses = run_forward_backward_on_microbatches(model, forward, num_microbatches=2)
            if step == 0:
                sq_norm = torch.zeros((), device="cuda", dtype=torch.float32)
                seen_expert = False
                for name, parameter in model.named_parameters():
                    if "experts" in name and parameter.grad is not None:
                        seen_expert = True
                        sq_norm += parameter.grad.to_local().float().pow(2).sum()
                assert seen_expert
                reduce_group = (
                    process_group_collection.intra_expt_dp
                    if current_outer_size > 1 and current_outer_strategy == "no_shard"
                    else process_group_collection.expt_dp
                )
                torch.distributed.all_reduce(sq_norm, group=reduce_group)
                expert_grad_norm = sq_norm.sqrt()
            success, _, _ = optimizer.step()
            assert success
            losses.append(torch.stack(step_losses).float().mean())
        del model, optimizer
        destroy_model_parallel()
        return torch.stack(losses), expert_grad_norm

    ref_losses, ref_expert_grad_norm = _run(1, "no_shard")
    actual_losses, actual_expert_grad_norm = _run(outer_size, outer_strategy)
    assert torch.isfinite(ref_losses).all()
    assert ref_expert_grad_norm > 0
    torch.testing.assert_close(actual_expert_grad_norm, ref_expert_grad_norm, rtol=1e-3, atol=0)
    torch.testing.assert_close(actual_losses, ref_losses, rtol=1e-3, atol=0)


@pytest.mark.parametrize("optimizer_name", ["sgd", "muon"])
@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize("dense_outer_strategy", ["optim", "no_shard"])
@pytest.mark.parametrize("expert_outer_strategy", ["optim", "no_shard"])
@pytest.mark.parametrize("dense_outer_size,expert_outer_size", [(2, 2), (2, 1), (1, 2), (4, 2)])
def test_moe_with_independent_hybrid_placements(
    model_parallel_cleanup,
    dense_outer_strategy,
    expert_outer_strategy,
    ep_size,
    dense_outer_size,
    expert_outer_size,
    optimizer_name,
):
    """Check dense/expert placements and finite losses across accumulated optimizer steps."""
    outer_size = max(dense_outer_size, expert_outer_size)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size % (outer_size * ep_size):
        pytest.skip("MoE + hybrid needs a world size divisible by EP * the larger outer DP size.")
    if (dense_outer_size == 1 and dense_outer_strategy != "no_shard") or (
        expert_outer_size == 1 and expert_outer_strategy != "no_shard"
    ):
        pytest.skip("An outer sharding strategy other than no_shard needs an outer DP axis.")

    Utils.initialize_model_parallel(
        1,
        1,
        expert_model_parallel_size=ep_size,
        num_distributed_optimizer_instances=dense_outer_size,
        expert_num_distributed_optimizer_instances=expert_outer_size,
    )
    process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(1234)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=ep_size,
        moe_layer_freq=[0, 1],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_ffn_hidden_size=128,
        add_bias_linear=False,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        attention_backend=AttnBackend.unfused,
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads",
            expert_data_parallel_sharding_strategy="optim_grads_params",
            num_distributed_optimizer_instances=dense_outer_size,
            expert_num_distributed_optimizer_instances=expert_outer_size,
            outer_dp_sharding_strategy=dense_outer_strategy,
            expert_outer_dp_sharding_strategy=expert_outer_strategy,
        ),
        module=HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=128,
            max_sequence_length=8,
            hybrid_layer_pattern="*E",
            pg_collection=process_group_collection,
        ).cuda(),
        pg_collection=process_group_collection,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer=optimizer_name,
            lr=1.0e-3,
            weight_decay=0.0,
            use_distributed_optimizer=False,
            clip_grad=0.0,
            muon_split_qkv=False,
        ),
        [model],
    )

    outer_sizes = {False: dense_outer_size, True: expert_outer_size}  # keyed by is_expert
    for name, submodule in model.named_modules():
        if isinstance(submodule, FsdpModule):
            is_expert = "experts" in name
            inner = RowAtomic() if is_expert else Replicate()
            expected = (Replicate(), inner) if outer_sizes[is_expert] > 1 else (inner,)
            for group in submodule.parameter_groups:
                assert group.model_weight.placements == expected, name

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)

        def forward():
            input_ids = torch.randint(0, 128, (2, 8), device="cuda")
            position_ids = torch.arange(8, device="cuda").repeat(2, 1)
            output = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            return torch.nn.functional.mse_loss(
                output.float(), torch.zeros_like(output, dtype=torch.float32)
            )

        losses = run_forward_backward_on_microbatches(
            model, forward, num_microbatches=2, loss_scale=0.5
        )
        assert torch.isfinite(torch.stack(losses)).all()
        success, _, _ = optimizer.step()
        assert success

    dense_outer = Replicate() if dense_outer_strategy == "no_shard" else Shard(0)
    expert_outer = Replicate() if expert_outer_strategy == "no_shard" else Shard(0)
    seen_expert = set()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            # Router weights are dense; expert weights live under mlp.experts.
            is_expert = "experts" in name
            seen_expert.add(is_expert)
            outer = expert_outer if is_expert else dense_outer
            if outer_sizes[is_expert] > 1:
                assert parameter.grad.device_mesh.mesh_dim_names == ("dp_outer", "dp_shard")
                assert parameter.grad.placements == (outer, Shard(0)), name
            else:
                assert parameter.grad.placements == (Shard(0),), name
    assert seen_expert == {False, True}
