# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MoE training and gradient clipping tests for the MFSDP v2 adapter."""

import logging
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    GradientFinalizationMode,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec,
    wide_residual_hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.experts import SequentialMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_config import TransformerConfig, WideResidualConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils

logger = logging.getLogger(__name__)


@pytest.fixture
def process_group_collections(distributed_setup):
    """Yield EP=2 process groups and singleton reference groups, then clean them up."""
    world_size = distributed_setup.world_size
    if world_size < 2 or world_size % 2:
        pytest.skip("MFSDP v2 EP adapter test requires an even world size of at least two.")
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=2)
    process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
    assert process_group_collection.ep.size() == 2
    assert process_group_collection.expt_dp.size() == world_size // 2
    reference_group = torch.distributed.new_group(
        [torch.distributed.get_rank()], use_local_synchronization=True
    )
    reference_process_group_collection = ProcessGroupCollection(
        tp=reference_group,
        expt_tp=reference_group,
        cp=reference_group,
        pp=reference_group,
        tp_cp=reference_group,
        tp_dp_cp=reference_group,
        ep=reference_group,
        tp_ep=reference_group,
        expt_dp=reference_group,
        dp=reference_group,
        dp_cp=reference_group,
        embd=None,
        pos_embd=None,
        mp=reference_group,
        tp_ep_pp=reference_group,
    )
    model_parallel_cuda_manual_seed(1234)
    yield process_group_collection, reference_process_group_collection
    destroy_model_parallel()


@pytest.mark.parametrize(
    ("optimizer_name", "layer_pattern", "grouped_gemm"),
    [("adam", "*E", True), ("adam", "*E", False), ("muon", "*E", True), ("muon", "*-*E", True)],
    ids=["adam-grouped", "adam-sequential", "muon", "muon-dense-mlp"],
)
def test_standard_moe_training_and_clipping(
    process_group_collections, distributed_setup, optimizer_name, layer_pattern, grouped_gemm
):
    """Compare ordinary MoE training and clipping against an EP=1 reference."""
    process_group_collection, reference_process_group_collection = process_group_collections
    config = TransformerConfig(
        num_layers=len(layer_pattern),
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_layer_freq=[int(layer == "E") for layer in layer_pattern],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_grouped_gemm=grouped_gemm,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        add_bias_linear=False,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        attention_backend=AttnBackend.unfused,
    )
    stack_spec = deepcopy(hybrid_stack_spec)
    stack_spec.submodules.moe_layer.submodules.mlp = get_moe_module_spec(
        use_te=True, num_experts=config.num_moe_experts, moe_grouped_gemm=grouped_gemm
    )
    torch.manual_seed(123)
    reference_model = HybridModel(
        config=replace(config, expert_model_parallel_size=1),
        hybrid_stack_spec=stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern=layer_pattern,
        pg_collection=reference_process_group_collection,
    ).cuda()
    model = HybridModel(
        config=config,
        hybrid_stack_spec=stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern=layer_pattern,
        pg_collection=process_group_collection,
    ).cuda()
    _sync_model_parameters(reference_model, model)
    reference_model.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
    model = FullyShardedDataParallel(
        config=model.config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            fsdp_all_gather_in_start_param_sync=False,
        ),
        module=model,
        pg_collection=process_group_collection,
    )
    assert isinstance(model.module, FsdpModule)

    layer = model.module.decoder.layers[-1]
    assert isinstance(layer, FsdpModule)
    assert not isinstance(layer.mlp, FsdpModule)
    assert not isinstance(layer.mlp.router, FsdpModule)
    assert not isinstance(layer.mlp.shared_experts, FsdpModule)
    assert isinstance(layer.mlp.experts, FsdpModule)

    optimizer_config = OptimizerConfig(
        optimizer=optimizer_name,
        lr=1.0e-3,
        weight_decay=0.0,
        use_distributed_optimizer=False,
        clip_grad=1.0e-4,
        muon_split_qkv=False,
        # FP32 Newton-Schulz avoids BF16 rounding differences between EP and the reference.
        muon_fp32_matmul_prec="highest",
    )
    reference_optimizer = get_megatron_optimizer(
        optimizer_config,
        [reference_model],
        pg_collection=reference_process_group_collection,
        use_gloo_process_groups=False,
    )
    optimizer = get_megatron_optimizer(
        optimizer_config,
        [model],
        pg_collection=process_group_collection,
        use_gloo_process_groups=False,
    )
    if optimizer_name == "muon":
        assert isinstance(optimizer, ChainedOptimizer)
    else:
        assert isinstance(optimizer, FullyShardedOptimizer)
    optimizer.reload_model_params()

    world_size = distributed_setup.world_size
    local_batch_size = 2
    torch.manual_seed(4321)
    input_ids = torch.randint(0, 128, (world_size * local_batch_size, 8), device="cuda")
    position_ids = torch.arange(8, device="cuda").repeat(world_size * local_batch_size, 1)
    targets = torch.randn(world_size * local_batch_size, 8, 128, device="cuda")
    input_slice = slice(
        torch.distributed.get_rank() * local_batch_size,
        (torch.distributed.get_rank() + 1) * local_batch_size,
    )

    reference_losses, reference_norms = _train(
        reference_model, reference_optimizer, input_ids, position_ids, targets
    )
    losses, norms = _train(
        model, optimizer, input_ids[input_slice], position_ids[input_slice], targets[input_slice]
    )
    torch.distributed.all_reduce(losses, op=torch.distributed.ReduceOp.AVG)
    if torch.distributed.get_rank() == 0:
        logger.info("MFSDP v2 EP loss curve: %s", losses.tolist())
        logger.info("MFSDP v2 EP reference loss curve: %s", reference_losses.tolist())
    assert torch.isfinite(losses).all()
    assert torch.isfinite(reference_losses).all()
    assert losses[-1] < losses[0]
    torch.testing.assert_close(losses, reference_losses)
    torch.testing.assert_close(norms, reference_norms)


@pytest.mark.parametrize("overlap", [False, True], ids=["no-overlap", "overlap"])
def test_shortcut_moe_training_and_clipping(process_group_collections, distributed_setup, overlap):
    """Keep shortcut parameters together while matching reference training with wide residuals."""
    process_group_collection, reference_process_group_collection = process_group_collections
    config = TransformerConfig(
        num_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_layer_freq=[0, 1, 0],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_ffn_hidden_size=128,
        moe_shortcut_connection=True,
        moe_shortcut_parallel=overlap,
        moe_shortcut_post_norm=True,
        moe_shared_expert_intermediate_size=128,
        add_bias_linear=False,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        attention_backend=AttnBackend.unfused,
        wide_residual=WideResidualConfig(num_streams=3, learned_retention=True),
        recompute_granularity="selective",
        recompute_modules=["moe_act"],
    )
    torch.manual_seed(123)
    reference_model = HybridModel(
        config=replace(config, expert_model_parallel_size=1),
        hybrid_stack_spec=wide_residual_hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern="*E*",
        pg_collection=reference_process_group_collection,
    ).cuda()
    model = HybridModel(
        config=config,
        hybrid_stack_spec=wide_residual_hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern="*E*",
        pg_collection=process_group_collection,
    ).cuda()
    _sync_model_parameters(reference_model, model)
    reference_model.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
    model = FullyShardedDataParallel(
        config=model.config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            fsdp_all_gather_in_start_param_sync=False,
        ),
        module=model,
        pg_collection=process_group_collection,
    )
    assert isinstance(model.module, FsdpModule)

    block = model.module.decoder.layers[0]
    assert isinstance(block, FsdpModule)
    assert not isinstance(block.compute_layer, FsdpModule)
    assert not isinstance(block.moe_layer, FsdpModule)
    assert not isinstance(block.moe_layer.mlp, FsdpModule)
    assert isinstance(block.moe_layer.mlp.experts, FsdpModule)
    assert isinstance(model.module.decoder.layers[-1], FsdpModule)

    optimizer_config = OptimizerConfig(
        lr=1.0e-3, weight_decay=0.0, use_distributed_optimizer=False, clip_grad=1.0e-4
    )
    reference_optimizer = get_megatron_optimizer(optimizer_config, [reference_model])
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    assert isinstance(optimizer, FullyShardedOptimizer)
    optimizer.reload_model_params()

    world_size = distributed_setup.world_size
    local_batch_size = 2
    torch.manual_seed(4321)
    input_ids = torch.randint(0, 128, (world_size * local_batch_size, 8), device="cuda")
    position_ids = torch.arange(8, device="cuda").repeat(world_size * local_batch_size, 1)
    targets = torch.randn(world_size * local_batch_size, 8, 128, device="cuda")
    input_slice = slice(
        torch.distributed.get_rank() * local_batch_size,
        (torch.distributed.get_rank() + 1) * local_batch_size,
    )

    reference_losses, _ = _train(
        reference_model, reference_optimizer, input_ids, position_ids, targets
    )
    losses, _ = _train(
        model, optimizer, input_ids[input_slice], position_ids[input_slice], targets[input_slice]
    )
    torch.distributed.all_reduce(losses, op=torch.distributed.ReduceOp.AVG)
    if torch.distributed.get_rank() == 0:
        logger.info("MFSDP v2 EP loss curve: %s", losses.tolist())
        logger.info("MFSDP v2 EP reference loss curve: %s", reference_losses.tolist())
    assert torch.isfinite(losses).all()
    assert torch.isfinite(reference_losses).all()
    assert losses[-1] < losses[0]
    torch.testing.assert_close(losses, reference_losses)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10
    or not is_te_min_version("2.14.0"),
    reason="Fused MXFP8 experts require Blackwell and Transformer Engine >= 2.14.",
)
@pytest.mark.parametrize("delay_wgrad", [False, True])
def test_fused_expert_ep_overlap_training(process_group_collections, delay_wgrad):
    """Match ordinary training after releasing expert weights between forward and backward."""
    pg_collection, _ = process_group_collections
    torch.manual_seed(4321 + torch.distributed.get_rank())
    batches = [
        [
            {
                "input_ids": torch.randint(0, 128, (1, 32), device="cuda"),
                "labels": torch.randint(0, 128, (1, 32), device="cuda"),
                "position_ids": torch.arange(32, device="cuda").unsqueeze(0),
                "attention_mask": None,
            }
            for _ in range(2)
        ]
        for _ in range(3)
    ]

    def train(overlap):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=256,
            num_attention_heads=4,
            attention_backend=AttnBackend.unfused,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            moe_router_topk=2,
            moe_ffn_hidden_size=256,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            use_transformer_engine_op_fuser=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            # Gather BF16 weights so TE can prepare both MXFP8 layouts.
            fp8_param=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            gradient_accumulation_fusion=False,
            overlap_moe_expert_parallel_comm=overlap,
            delay_wgrad_compute=overlap and delay_wgrad,
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_decoder_block_spec(config, use_transformer_engine=True),
            vocab_size=128,
            max_sequence_length=32,
            pg_collection=pg_collection,
        ).cuda()
        wrapped = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                data_parallel_sharding_strategy="optim_grads_params",
                fp8_param_gather=False,
            ),
            module=model,
            pg_collection=pg_collection,
        )
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.01)
        fully_shard_optimizer(optimizer)
        config.no_sync_func = wrapped.no_sync
        config.finalize_model_grads_func = finalize_model_grads

        def loss_func(output):
            loss = output.float().sum()
            return loss, {"loss": loss.detach().clone()}

        def forward_step(iterator, inner_model, return_schedule_plan=False):
            batch = next(iterator)
            if return_schedule_plan:
                return inner_model.build_schedule_plan(**batch), loss_func
            return inner_model(**batch), loss_func

        losses = []
        for microbatches in batches:
            optimizer.zero_grad()
            with wrapped.module.context.finalize_gradients(
                mode=GradientFinalizationMode.REDUCE_OUTER
            ):
                data = forward_backward_no_pipelining(
                    forward_step_func=forward_step,
                    data_iterator=iter(microbatches),
                    model=wrapped,
                    num_microbatches=len(microbatches),
                    seq_length=32,
                    micro_batch_size=1,
                    pg_collection=pg_collection,
                )
            optimizer.step()
            losses.extend(item["loss"] for item in data)
        return dict(wrapped.named_parameters()), torch.stack(losses)

    reference, reference_losses = train(False)
    actual, actual_losses = train(True)
    torch.testing.assert_close(actual_losses, reference_losses)
    assert actual.keys() == reference.keys()
    for name, parameter in actual.items():
        torch.testing.assert_close(
            parameter.to_local(), reference[name].to_local(), msg=lambda error: f"{name}: {error}"
        )


def _sync_model_parameters(reference_model, model):
    """Copy reference parameters, mapping global expert indices to local experts."""
    # CPU initialization gives each rank the same reference weights. Remap the
    # EP=1 reference's global expert indices to the EP=2 model's local indices.
    model.load_state_dict(reference_model.state_dict(), strict=False)
    for name, moe in model.named_modules():
        if not isinstance(moe, MoELayer):
            continue
        reference_moe = reference_model.get_submodule(name)
        if isinstance(moe.experts, SequentialMLP):
            for local, global_ in enumerate(moe.local_expert_indices):
                moe.experts.local_experts[local].load_state_dict(
                    reference_moe.experts.local_experts[global_].state_dict()
                )
            continue
        for fc in ("linear_fc1", "linear_fc2"):
            model_fc = getattr(moe.experts, fc)
            reference_fc = getattr(reference_moe.experts, fc)
            for local, global_ in enumerate(moe.local_expert_indices):
                for parameter_name in ("weight", "bias"):
                    model_parameter = getattr(model_fc, f"{parameter_name}{local}", None)
                    reference_parameter = getattr(reference_fc, f"{parameter_name}{global_}", None)
                    if model_parameter is not None:
                        model_parameter.data.copy_(reference_parameter.data)


def _train(model, optimizer, input_ids, position_ids, targets):
    """Train one model for five steps and return its stacked losses and pre-clip gradient norms."""

    def forward():
        output = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        return torch.nn.functional.mse_loss(output, targets)

    losses = []
    norms = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        (loss,) = run_forward_backward_on_microbatches(model, forward)
        success, pre_clip_norm, _ = optimizer.step()
        assert success
        assert (
            pre_clip_norm > optimizer.config.clip_grad
        ), "Gradients must exceed the clipping threshold to exercise clipping."
        losses.append(loss)
        norms.append(float(pre_clip_norm))
    return torch.stack(losses), torch.tensor(norms)


def test_expert_grad_comm_dtype(process_group_collections, distributed_setup):
    """Experts reduce gradients in their own dtype; dense groups keep the main-gradient dtype."""
    process_group_collection, _ = process_group_collections
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_layer_freq=[0, 1],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        add_bias_linear=False,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        attention_backend=AttnBackend.unfused,
    )
    stack_spec = deepcopy(hybrid_stack_spec)
    stack_spec.submodules.moe_layer.submodules.mlp = get_moe_module_spec(
        use_te=True, num_experts=config.num_moe_experts, moe_grouped_gemm=True
    )
    world_size = distributed_setup.world_size
    torch.manual_seed(4321)
    input_ids = torch.randint(0, 128, (world_size * 2, 8), device="cuda")
    position_ids = torch.arange(8, device="cuda").repeat(world_size * 2, 1)
    targets = torch.randn(world_size * 2, 8, 128, device="cuda")
    rank_slice = slice(torch.distributed.get_rank() * 2, (torch.distributed.get_rank() + 1) * 2)

    losses = {}
    for expert_grad_comm_dtype in (None, torch.bfloat16):
        torch.manual_seed(123)
        model = HybridModel(
            config=config,
            hybrid_stack_spec=stack_spec,
            vocab_size=128,
            max_sequence_length=8,
            hybrid_layer_pattern="*E",
            pg_collection=process_group_collection,
        ).cuda()
        model = FullyShardedDataParallel(
            config=model.config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
                megatron_fsdp_main_grads_dtype=torch.float32,
                megatron_fsdp_expert_grad_comm_dtype=expert_grad_comm_dtype,
            ),
            module=model,
            pg_collection=process_group_collection,
        )
        layer = model.module.decoder.layers[-1]
        for unit, expected in (
            (layer.mlp.experts, expert_grad_comm_dtype or torch.float32),
            (layer, torch.float32),
        ):
            assert all(
                group.grad_comm_dtype == expected for group in unit.parameter_groups
            ), expected
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                lr=1.0e-3, weight_decay=0.0, use_distributed_optimizer=False, clip_grad=0.0
            ),
            [model],
            pg_collection=process_group_collection,
            use_gloo_process_groups=False,
        )
        optimizer.reload_model_params()
        step_losses = []
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)

            def forward():
                output = model(
                    input_ids=input_ids[rank_slice],
                    position_ids=position_ids[rank_slice],
                    attention_mask=None,
                )
                return torch.nn.functional.mse_loss(output, targets[rank_slice])

            (loss,) = run_forward_backward_on_microbatches(model, forward)
            success, _, _ = optimizer.step()
            assert success
            step_losses.append(loss)
        losses[expert_grad_comm_dtype] = torch.stack(step_losses)
    assert torch.isfinite(losses[torch.bfloat16]).all()
    # BF16 expert-gradient communication rounds each reduced expert gradient.
    torch.testing.assert_close(losses[torch.bfloat16], losses[None], rtol=1e-2, atol=1e-3)
