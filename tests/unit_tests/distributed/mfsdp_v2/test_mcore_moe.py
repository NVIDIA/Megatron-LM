# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MoE training, gradient clipping and MoK numerics tests for the MFSDP v2 adapter."""

import logging
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor import Replicate

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    GradientFinalizationMode,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.uneven_dtensor import (
    chunk_metadata_by_fqn,
)
from megatron.core.fp8_utils import HAVE_TE, get_fp8_context, is_mxfp8tensor
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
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
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig, WideResidualConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.grouped_mlp_test_utils import (  # noqa: F401
    assert_canonical_fused,
    canonical_config,
    canonical_experts,
    canonical_recipe,
    requires_canonical_glu_hardware,
    traced_canonical_glu,
)
from tests.unit_tests.test_utilities import Utils, require_canonical_grouped_glu
from tests.unit_tests.transformer.moe.test_mok_numerics import (
    _assert_numerics,
    _reference,
    _reference_backward,
)

if HAVE_TE:
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.optimizers import FusedAdam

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


@pytest.mark.launch_on_gb200
def test_canonical_moe_training_and_clipping(
    process_group_collections, distributed_setup, monkeypatch
):
    """Compare canonical BF16 EP=2/EDP>=2 MoE training with an EP=1 reference."""
    require_canonical_grouped_glu("bf16")
    if distributed_setup.world_size < 4:
        pytest.skip("Canonical EP=2 experts require EDP>=2 to exercise parameter sharding.")
    monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
    process_group_collection, reference_process_group_collection = process_group_collections
    config = TransformerConfig(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_layer_freq=[0, 1],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_ffn_hidden_size=256,
        moe_shared_expert_intermediate_size=128,
        moe_use_grouped_tensor=True,
        use_transformer_engine_op_fuser=True,
        moe_mlp_glu_interleave_size=None,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        attention_backend=AttnBackend.unfused,
    )
    stack_spec = deepcopy(hybrid_stack_spec)
    stack_spec.submodules.moe_layer.submodules.mlp = get_moe_module_spec(
        use_te=True, num_experts=config.num_moe_experts, moe_grouped_gemm=True
    )
    torch.manual_seed(123)
    reference_model = HybridModel(
        config=replace(config, expert_model_parallel_size=1),
        hybrid_stack_spec=stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern="*E",
        pg_collection=reference_process_group_collection,
    ).cuda()
    model = HybridModel(
        config=config,
        hybrid_stack_spec=stack_spec,
        vocab_size=128,
        max_sequence_length=8,
        hybrid_layer_pattern="*E",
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
    assert all(
        group.mesh.size() == distributed_setup.world_size // 2
        for group in layer.mlp.experts.parameter_groups
    )

    optimizer_config = OptimizerConfig(
        optimizer="adam",
        lr=1.0e-3,
        weight_decay=0.0,
        use_distributed_optimizer=False,
        clip_grad=1.0e-4,
        bf16=True,
        params_dtype=config.params_dtype,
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
        logger.info("MFSDP v2 canonical EP loss curve: %s", losses.tolist())
        logger.info("MFSDP v2 canonical EP reference loss curve: %s", reference_losses.tolist())
    assert torch.isfinite(losses).all()
    assert torch.isfinite(reference_losses).all()
    assert losses[-1] < losses[0]
    for experts in (layer.mlp.experts, reference_model.decoder.layers[-1].mlp.experts):
        fused = experts._fused_ops[0]._module_groups[0]._forward_ops[0][0]
        assert isinstance(fused, te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16)
        assert fused._gate_then_up
    # BF16 gradient reductions use different accumulation orders in the EP=1
    # full-batch reference and the EP=2/EDP>=2 training path.
    torch.testing.assert_close(losses, reference_losses, rtol=2e-3, atol=2e-4)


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


class _MoELayerWithGivenRoutes(torch.nn.Module):
    """Run a MoE layer on given router probabilities, so a dense oracle can reproduce it."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        # The router is bypassed, so its weight gets no gradient.
        layer.router.requires_grad_(False)

    def forward(self, x, probs):
        routing_map = torch.ones_like(probs, dtype=torch.bool)
        with patch.object(self.layer, "route", return_value=(probs, routing_map)):
            output, _ = self.layer(x.unsqueeze(1))
        return output.squeeze(1)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("gated", [False, True], ids=["shared", "gated-shared"])
def test_mok_matches_reference_with_sharded_experts(distributed_setup, gated):
    """MoK with routed experts sharded over expert DP matches a dense oracle.

    Each rank runs its own inputs, so the reduced gradients are the rank average of the
    oracle's. Two microbatches cover local accumulation and reduction, and a forward after
    an optimizer step checks that MoK reads the updated weights FSDP gathers.
    """
    world_size, rank = distributed_setup.world_size, distributed_setup.rank
    if world_size < 2:
        pytest.skip("Sharding the experts requires at least two ranks.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("MoK is not supported on this GPU.")
    functional = pytest.importorskip("mok.functional")
    pytest.importorskip("transformer_engine.pytorch")

    Utils.initialize_model_parallel(1, 1)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_ffn_hidden_size=256,
            moe_shared_expert_intermediate_size=256,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_grouped_gemm=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            gradient_accumulation_fusion=False,
            moe_megakernel_backend="mok",
            moe_shared_expert_gate=gated,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            moe_megakernel_backend_config=dict(
                fwd_num_comm_sms=2,
                bwd_num_comm_sms=2,
                minibatch_size=256,
                macrobatch_size=256,
                schedule_capacity_multiplier=2.0,
                mfsdp_v2_eager=True,
            ),
        )
        groups = ProcessGroupCollection.use_mpu_process_groups()
        assert groups.ep.size() == 1 and groups.expt_dp.size() == world_size
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                num_experts=2, moe_grouped_gemm=True
            ).mlp
        )
        layer = MoELayer(config, submodules, layer_number=1, pg_collection=groups).cuda()
        assert layer.megakernel_experts.runs_in_routed_experts
        model = _MoELayerWithGivenRoutes(layer)
        # Weights are identical on every rank; inputs differ per rank.
        generator = torch.Generator(device="cuda").manual_seed(9123)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator, device="cuda") / 16
                )
        original = {
            name.removeprefix("layer."): parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        assert len(original) == 6 + int(gated)

        model = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
                megatron_fsdp_main_grads_dtype=torch.float32,
                # Gather on demand so prefetch cannot hide a missing unshard.
                suggested_communication_unit_size=0,
            ),
            module=model,
            fsdp_unit_modules=[TEGroupedMLP],
            pg_collection=groups,
        )
        assert isinstance(model.module.layer.experts, FsdpModule)

        # Every rank draws all ranks' microbatches and keeps its own.
        batches = [
            [
                (
                    torch.randn(512, 256, generator=generator, device="cuda", dtype=torch.bfloat16),
                    torch.randn(512, 2, generator=generator, device="cuda").softmax(-1),
                    torch.randn(512, 256, generator=generator, device="cuda", dtype=torch.bfloat16)
                    / 16,
                )
                for _ in range(world_size)
            ]
            for _ in range(2)
        ]
        local_batches = [microbatch[rank] for microbatch in batches]
        references = []
        expected = {
            name: torch.zeros_like(value, dtype=torch.float32) for name, value in original.items()
        }
        for microbatch in batches:
            for source_rank, (x, probs, upstream) in enumerate(microbatch):
                output, dx, dprobs, dw = _reference_backward(x, probs, original, upstream)
                for name, gradient in dw.items():
                    expected[name].add_(gradient, alpha=1 / world_size)
                if source_rank == rank:
                    references.append((output, dx, dprobs))

        inputs, outputs = [], []

        def forward():
            x, probs, upstream = local_batches[len(outputs)]
            x, probs = x.clone().requires_grad_(), probs.clone().requires_grad_()
            output = model(x, probs)
            inputs.append((x, probs))
            outputs.append(output.detach())
            # The output's gradient is exactly the BF16 upstream gradient.
            return (output.float() * upstream.float()).sum()

        run_forward_backward_on_microbatches(model, forward, num_microbatches=2)
        for (x, probs), output, (reference, dx, dprobs) in zip(inputs, outputs, references):
            _assert_numerics(output, reference, "output")
            _assert_numerics(x.grad, dx, "input gradient")
            _assert_numerics(probs.grad, dprobs, "router probability gradient")

        # MFSDP shards packed buffers, so compare each rank's chunk with the oracle's slice.
        chunks = chunk_metadata_by_fqn(model.module)
        parameters = dict(model.module.named_parameters())
        for name, gradient in expected.items():
            chunk = chunks[f"layer.{name}"]
            local_expected = gradient[
                tuple(
                    slice(offset, offset + size) for offset, size in zip(chunk.offsets, chunk.sizes)
                )
            ]
            local_gradient = parameters[f"layer.{name}"].grad
            assert local_gradient is not None, name
            if local_expected.numel() > 0:
                _assert_numerics(local_gradient.to_local(), local_expected, name)

        lr = 0.03
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="sgd",
                lr=lr,
                sgd_momentum=0.0,
                weight_decay=0.0,
                use_distributed_optimizer=False,
                clip_grad=0.0,
            ),
            [model],
        )
        success, _, _ = optimizer.step()
        assert success
        updated_weights = {
            name: (value.float() - lr * expected[name]).to(value.dtype)
            for name, value in original.items()
        }
        x, probs, _ = local_batches[0]
        with torch.no_grad():
            updated = model(x, probs)
        _assert_numerics(updated, _reference(x, probs, updated_weights), "post-update output")
        assert not torch.equal(updated, outputs[0])
    finally:
        functional.clear_workspace_cache()
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        destroy_model_parallel()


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
        return torch.nn.functional.mse_loss(output.float(), targets)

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


@pytest.fixture
def canonical_expert_process_groups(distributed_setup):
    """Use DP-only expert sharding so both two- and four-rank runs exercise ZeRO-3."""
    if distributed_setup.world_size < 2:
        pytest.skip("Canonical grouped experts require at least two FSDP ranks.")
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(1234)
    yield ProcessGroupCollection.use_mpu_process_groups()
    destroy_model_parallel()


@requires_canonical_glu_hardware
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    ("precision", "native_parameters"),
    [("bf16", False), ("mxfp8", False), ("mxfp8", True)],
    ids=["bf16", "mxfp8", "mxfp8_native_gather"],
)
def test_canonical_grouped_experts_reshard_and_update(
    canonical_expert_process_groups,
    distributed_setup,
    monkeypatch,
    precision,
    native_parameters,
    traced_canonical_glu,
):
    """Canonical cuDNN experts survive real gather/backward/Adam/reshard cycles.

    BF16 resident weights and native MXFP8 gathers both keep the logical checkpoint and
    optimizer layout independent of compute precision. The unsharded reference uses the
    same fused arithmetic, isolating
    the distributed parameter/gradient lifecycle from quantization error. Rank-local batches
    differ, and an empty expert becomes active on the next step.
    """
    monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
    calls = traced_canonical_glu
    recipe = canonical_recipe(precision)
    config = canonical_config(
        precision,
        num_attention_heads=4,
        moe_use_grouped_tensor=True,
        # These manually supplied expert counts need local quantization padding.
        moe_router_padding_for_quantization=False,
        gradient_accumulation_fusion=False,
        fp8_param=native_parameters,
    )
    pg = canonical_expert_process_groups
    torch.manual_seed(125)
    with get_fp8_context(config, is_init=True):
        reference = canonical_experts(config, pg).cuda()
        module = canonical_experts(config, pg).cuda()
    reference_weights = dict(reference.named_parameters())
    if native_parameters:
        assert all(is_mxfp8tensor(parameter) for parameter in module.parameters())
        # FSDP initializes its FP32 masters from preserved values, not the quantized bytes.
        with torch.no_grad():
            for name, parameter in module.named_parameters():
                parameter.get_high_precision_init_val().copy_(
                    reference_weights[name].get_high_precision_init_val()
                )
    else:
        module.load_state_dict(reference.state_dict())
    masters = {
        name: torch.nn.Parameter(
            (parameter.get_high_precision_init_val() if native_parameters else parameter)
            .detach()
            .to(device=parameter.device, dtype=torch.float32)
            .clone()
        )
        for name, parameter in reference_weights.items()
    }
    reference_optimizer = FusedAdam(list(masters.values()), lr=1.0e-3, weight_decay=0.0)
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            fp8_param_gather=native_parameters,
            data_parallel_sharding_strategy="optim_grads_params",
            use_distributed_optimizer=False,
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.float32,
            megatron_fsdp_grad_comm_dtype=torch.float32,
            fsdp_all_gather_in_start_param_sync=False,
        ),
        module=module,
        pg_collection=pg,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            lr=1.0e-3,
            weight_decay=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=False,
            clip_grad=0.0,
        ),
        [model],
        use_gloo_process_groups=False,
    )
    assert isinstance(optimizer, FullyShardedOptimizer)
    assert isinstance(model.module, FsdpModule)
    assert all(
        group.mesh.size() == distributed_setup.world_size for group in module.parameter_groups
    )
    gathered_phases = []
    if native_parameters:

        def check_forward_planes(current, _inputs):
            for group in current.parameter_groups:
                buffer = group._unsharded_model_weight
                assert buffer.is_rowwise_allocated
                # Replay may prefetch this single unit's own backward during its
                # forward, so columnwise planes may also be allocated.
            gathered_phases.append("forward")

        def check_backward_planes(current, _grad_outputs):
            for group in current.parameter_groups:
                buffer = group._unsharded_model_weight
                assert buffer.is_columnwise_allocated
            gathered_phases.append("backward")

        module.register_forward_pre_hook(check_forward_planes)
        module.register_full_backward_pre_hook(check_backward_planes)
    for step, sizes in enumerate(((256, 0, 512), (128, 256, 384))):
        optimizer.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        model.zero_grad_buffer()
        torch.manual_seed(780 + step + 10 * distributed_setup.rank)
        source = torch.randn(sum(sizes), 256, device="cuda", dtype=torch.bfloat16)
        probabilities = torch.rand(sum(sizes), device="cuda", dtype=torch.float32)
        upstream = torch.randn_like(source) / 128
        counts = torch.tensor(sizes, device="cuda", dtype=torch.int64)
        results = []
        for current in (reference, model):
            x = source.clone().requires_grad_()
            probs = probabilities.clone().requires_grad_()
            with te.autocast(enabled=recipe is not None, recipe=recipe):
                output, bias = current(x, counts, probs)
            assert bias is None
            output.backward(upstream)
            results.append((output.detach(), x.grad, probs.grad))
            assert_canonical_fused(reference if current is reference else module, precision)
        model.finish_grad_sync()
        for index, (expected, actual) in enumerate(zip(*results)):
            # dprob uses a floating-point reduction; GEMM outputs and dgrad are exact.
            tolerance = dict(rtol=2e-5, atol=2e-7) if index == 2 else dict(rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, **tolerance)
        for group in module.parameter_groups:
            assert not group.is_rowwise_unsharded
            if native_parameters:
                assert not group._unsharded_model_weight.is_columnwise_allocated
            assert group.main_grad is not None
            full_grad = group.main_grad.redistribute((Replicate(),))
            for index, parameter in enumerate(group.fsdp_parameters):
                name = parameter.fqns[0]
                expected_grad = reference_weights[name].grad.float()
                torch.distributed.all_reduce(expected_grad, op=torch.distributed.ReduceOp.AVG)
                masters[name].grad = expected_grad
                actual_grad = parameter.sharded.grad
                assert (
                    actual_grad.to_local().data_ptr()
                    == group.main_grad.get_tensor_view(index).data_ptr()
                )
                torch.testing.assert_close(
                    full_grad.get_tensor_view(index), expected_grad, rtol=2e-5, atol=2e-7
                )
        success, _, _ = optimizer.step()
        assert success
        reference_optimizer.step()
        for group in module.parameter_groups:
            full_master = group.main_weight.redistribute((Replicate(),))
            for index, parameter in enumerate(group.fsdp_parameters):
                name = parameter.fqns[0]
                torch.testing.assert_close(
                    full_master.get_tensor_view(index), masters[name], rtol=1e-5, atol=2e-7
                )
                with torch.no_grad():
                    if native_parameters:
                        reference_weights[name]._get_quantizer().set_usage(
                            rowwise=True, columnwise=True
                        )
                        reference_weights[name].quantize_(masters[name])
                    else:
                        reference_weights[name].copy_(masters[name])
    if native_parameters:
        assert gathered_phases == ["forward", "backward"] * 2
    assert {direction for direction, _, _ in calls} == {"fwd", "bwd"}
    assert all(layout == "gate_then_up" and discrete for _, layout, discrete in calls)


@pytest.mark.parametrize(
    "unsupported", ["single_weight", "single_bias", "fp4_compute", "fp4_gather"]
)
def test_canonical_grouped_experts_reject_unsupported_storage(
    canonical_expert_process_groups, unsupported
):
    """Storage modes without an MFSDP v2 contract fail before allocating shards."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=3,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_single_grouped_weight=unsupported == "single_weight",
        moe_single_grouped_bias=unsupported == "single_bias",
        add_bias_linear=unsupported == "single_bias",
        fp4="e2m1" if unsupported == "fp4_compute" else None,
        gradient_accumulation_fusion=False,
    )
    ddp_config = DistributedDataParallelConfig(
        use_megatron_fsdp=True,
        megatron_fsdp_version=2,
        fp4_param_gather=unsupported == "fp4_gather",
    )
    module = torch.nn.Linear(256, 256, device="cuda")
    match = (
        "per-expert weights and biases"
        if unsupported.startswith("single")
        else "MFSDP v2 does not currently support FP4"
    )
    with pytest.raises(ValueError, match=match):
        FullyShardedDataParallel(
            config=config,
            ddp_config=ddp_config,
            module=module,
            pg_collection=canonical_expert_process_groups,
        )
