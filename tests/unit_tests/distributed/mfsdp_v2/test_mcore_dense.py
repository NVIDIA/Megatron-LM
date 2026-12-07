# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dense MCore adapter and optimizer integration tests for MFSDP v2."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from torch.distributed.tensor import DTensor
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

import megatron.core.distributed.fsdp.mcore_adapter_v2 as mcore_adapter_v2
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import ShardLayout
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_decoder_layer_specs,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig, WideResidualConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


def _build_layer(config: TransformerConfig) -> TransformerLayer:
    return TransformerLayer(
        config=config,
        submodules=get_gpt_layer_local_spec().submodules,
        layer_number=1,
        add_layer_offset=False,
    )


@pytest.fixture
def process_group_collection(distributed_setup):
    """Set up dense model parallelism and clean up its process groups afterward."""
    Utils.initialize_model_parallel(1, 1)
    process_group_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_parallel_cuda_manual_seed(1234)
    yield process_group_collection
    destroy_model_parallel()


@pytest.mark.parametrize("block_size", [None, 2])
def test_rejects_cross_layer_residual_recompute(process_group_collection, block_size):
    """Only layer-owned residual replay is supported by MFSDP v2."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        wide_residual=WideResidualConfig(num_streams=3),
        recompute_granularity="selective",
        recompute_modules=["residual_stream"],
        residual_stream_recompute_num_layers=block_size,
    )
    with pytest.raises(ValueError, match="residual_stream_recompute_num_layers=1"):
        FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
            ),
            module=torch.nn.Linear(16, 16, device="cuda"),
            pg_collection=process_group_collection,
        )


def test_residual_recompute_matches_eager_training(process_group_collection, distributed_setup):
    """Per-layer residual replay must use weights gathered by the owning FSDP unit."""
    if distributed_setup.world_size < 2:
        pytest.skip("This test requires at least 2 ranks.")

    config = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        use_cpu_initialization=True,
        wide_residual=WideResidualConfig(num_streams=3, streamwise_sigmoid_init_scale=0.01),
    )
    replay_config = replace(
        config,
        recompute_granularity="selective",
        recompute_modules=["residual_stream"],
        residual_stream_recompute_num_layers=1,
    )
    submodules = HybridStackSubmodules(
        attention_layer=replace(get_gpt_layer_local_spec(), module=WideResidualTransformerLayer)
    )
    torch.manual_seed(1234)
    reference, replay = [
        HybridStack(
            model_config,
            submodules,
            layer_type_list=[Symbols.ATTENTION] * config.num_layers,
            post_layer_norm=False,
            pg_collection=process_group_collection,
        ).cuda()
        for model_config in (config, replay_config)
    ]
    replay.load_state_dict(reference.state_dict())
    replay = FullyShardedDataParallel(
        config=replay_config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            # Gather on demand so prefetch cannot hide replay before its owner.
            suggested_communication_unit_size=0,
        ),
        module=replay,
        pg_collection=process_group_collection,
    )
    assert all(isinstance(layer, FsdpModule) for layer in replay.module.layers)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    replay_optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="sgd", lr=0.01, sgd_momentum=0.0, weight_decay=0.0, clip_grad=0.0
        ),
        [replay],
    )
    # Identical inputs on every rank make averaged FSDP gradients match eager gradients.
    inputs = torch.randn(4, 2, config.hidden_size, device="cuda")

    def train(model, optimizer):
        outputs, input_gradients = [], []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            hidden = inputs.detach().clone().requires_grad_(True)

            def forward():
                output = model(hidden_states=hidden, attention_mask=None)
                outputs.append(output.detach())
                return output.square().mean()

            run_forward_backward_on_microbatches(model, forward)
            input_gradients.append(hidden.grad.detach().clone())
            optimizer.step()
        return torch.stack(outputs), torch.stack(input_gradients)

    expected_outputs, expected_gradients = train(reference, reference_optimizer)
    outputs, gradients = train(replay, replay_optimizer)
    torch.testing.assert_close(outputs, expected_outputs)
    torch.testing.assert_close(gradients, expected_gradients)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 requires Blackwell-or-newer CUDA hardware.",
)
def test_mxfp8_parameters(process_group_collection):
    """The MCore adapter preserves MXFP8 parameters when FP8 gather is enabled."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        fp8="hybrid",
        fp8_recipe="mxfp8",
        fp8_param=True,
    )

    block = TransformerBlock(config=config, spec=get_gpt_layer_with_transformer_engine_spec()).to(
        device="cuda", dtype=config.params_dtype
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            fp8_param_gather=True,
        ),
        module=block,
        pg_collection=process_group_collection,
    )
    # FSDP installs DTensor shards; check the parameters used for compute.
    parameters = []
    for module in model.module.modules():
        if not isinstance(module, FsdpModule):
            continue
        for group in module.parameter_groups:
            for parameter in group.fsdp_parameters:
                parameters.append(parameter.unsharded)
    assert any(isinstance(p, MXFP8Tensor) for p in parameters)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 requires Blackwell-or-newer CUDA hardware.",
)
@pytest.mark.parametrize(
    "model_kwargs, recompute_kwargs, fsdp_unit_modules",
    [
        pytest.param(
            {},
            dict(recompute_granularity="selective", recompute_modules=["mlp"]),
            None,
            id="selective_mlp",
        ),
        pytest.param(
            {},
            dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1),
            None,
            id="full",
        ),
        pytest.param(
            {},
            dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1),
            [TransformerBlock],
            id="full_block_unit",
        ),
        pytest.param(
            dict(
                num_moe_experts=4,
                moe_router_topk=2,
                moe_grouped_gemm=True,
                moe_ffn_hidden_size=128,
                moe_shared_expert_intermediate_size=128,
                moe_token_dispatcher_type="alltoall",
                # MXFP8 grouped GEMMs need token counts padded per expert.
                moe_router_padding_for_quantization=True,
            ),
            dict(recompute_granularity="selective", recompute_modules=["moe"]),
            None,
            id="selective_moe",
        ),
    ],
)
def test_mxfp8_recompute_matches_no_recompute(
    process_group_collection, model_kwargs, recompute_kwargs, fsdp_unit_modules
):
    """MXFP8 recomputation using weights of a unit it does not re-enter matches no recompute."""
    batch_size, sequence_length = 2, 32
    torch.manual_seed(1234)
    input_ids = torch.randint(0, 128, (batch_size, sequence_length), device="cuda")
    position_ids = torch.arange(sequence_length, device="cuda").expand(batch_size, -1)
    labels = torch.roll(input_ids, shifts=-1, dims=1)

    def train(recompute_kwargs):
        """Return the loss and the local gradient shards of one training step."""
        # Reseed so both builds initialize identical weights.
        torch.manual_seed(1234)
        model_parallel_cuda_manual_seed(1234)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            ffn_hidden_size=256,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            mtp_num_layers=1,
            fp8="hybrid",
            fp8_recipe="mxfp8",
            fp8_param=True,
            # Selective MLP recompute with linear biases fails in TE checkpoint even without FSDP.
            add_bias_linear=False,
            **model_kwargs,
            **recompute_kwargs,
        )
        # Build the GPT model as gpt_builder does.
        mtp_layer_spec = get_gpt_decoder_layer_specs(config, use_transformer_engine=True)[-1]
        gpt_model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_decoder_block_spec(config, use_transformer_engine=True),
            mtp_block_spec=get_gpt_mtp_block_spec(
                config, mtp_layer_spec, use_transformer_engine=True
            ),
            vocab_size=128,
            max_sequence_length=32,
        ).to(device="cuda", dtype=config.params_dtype)
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
                fp8_param_gather=True,
            ),
            module=gpt_model,
            fsdp_unit_modules=fsdp_unit_modules,
            pg_collection=process_group_collection,
        )

        def forward():
            loss = model(
                input_ids=input_ids, position_ids=position_ids, attention_mask=None, labels=labels
            )
            return loss.float().mean()

        (loss,) = run_forward_backward_on_microbatches(model, forward)
        grads = {
            name: parameter.grad.to_local().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return loss, grads

    expected_loss, expected_grads = train({})
    loss, grads = train(recompute_kwargs)
    assert expected_grads
    torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(grads, expected_grads, rtol=0, atol=0)


def test_init_model_with_meta_device_initializes_fsdp_v2_parameters(process_group_collection):
    """init_model_with_meta_device should materialize FSDP v2 parameters with configured values."""

    def initialize_to_constant(weight):
        return torch.nn.init.constant_(weight, 0.25)

    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        init_method=initialize_to_constant,
        output_layer_init_method=initialize_to_constant,
        # The FSDP adapter uses this flag to materialize and initialize meta parameters.
        init_model_with_meta_device=True,
    )
    with torch.device("meta"):
        meta_layer = TransformerLayer(
            config=config,
            submodules=get_gpt_layer_with_transformer_engine_spec().submodules,
            layer_number=1,
            add_layer_offset=False,
        )
    meta_parameters = list(meta_layer.parameters())
    assert meta_parameters
    assert all(parameter.is_meta for parameter in meta_parameters)

    wrapped = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=meta_layer,
        fsdp_unit_modules=[TransformerLayer],
        pg_collection=process_group_collection,
    )

    assert (
        wrapped.module.context.gradient_finalization_mode is GradientFinalizationMode.REDUCE_OUTER
    )
    assert isinstance(wrapped.module, FsdpModule)

    parameters = dict(wrapped.module.named_parameters())
    assert parameters
    for name, parameter in parameters.items():
        local_parameter = parameter.to_local()

        # Some parameters use module-specific initializers, so only check those
        # initialized by the configured init method.
        if name.endswith("bias") or "layernorm" in name or "layer_norm" in name:
            continue
        torch.testing.assert_close(
            local_parameter,
            torch.full_like(local_parameter, 0.25),
            rtol=0,
            atol=0,
            msg=f"{name} was not initialized to 0.25",
        )


def test_wraps_fsdp_unit_modules_before_root(process_group_collection):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    layer = _build_layer(config)
    model = torch.nn.Sequential(layer, torch.nn.Linear(config.hidden_size, config.hidden_size))
    model = model.to(device="cuda", dtype=config.params_dtype)

    wrapped = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=model,
        fsdp_unit_modules=[TransformerLayer],
        pg_collection=process_group_collection,
    )

    assert isinstance(wrapped.module, FsdpModule)
    assert isinstance(wrapped.module[0], FsdpModule)

    # Post-order wrapping gives the selected TransformerLayer its own parameter group;
    # the root FSDP unit should own only the parameters of the remaining Linear module.
    child_parameter_names = {
        name
        for group in wrapped.module[0].parameter_groups
        for parameter in group.fsdp_parameters
        for name in parameter.fqns
    }
    root_parameter_names = {
        name
        for group in wrapped.module.parameter_groups
        for parameter in group.fsdp_parameters
        for name in parameter.fqns
    }
    assert child_parameter_names
    assert root_parameter_names == {"1.weight", "1.bias"}


def test_nccl_ub_enables_symmetric_memory(process_group_collection, monkeypatch):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    model = torch.nn.Linear(config.hidden_size, config.hidden_size).to(
        device="cuda", dtype=config.params_dtype
    )
    fully_shard_context_calls = []
    original_fully_shard_context = mcore_adapter_v2.fully_shard_context

    def record_fully_shard_context(context):
        fully_shard_context_calls.append(context.use_symmetric_memory)
        return original_fully_shard_context(context)

    monkeypatch.setattr(mcore_adapter_v2, "fully_shard_context", record_fully_shard_context)
    FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            nccl_ub=True,
        ),
        module=model,
        pg_collection=process_group_collection,
    )

    assert fully_shard_context_calls == [True]


def test_unpadded_shards_pack_parameter_groups_without_padding(process_group_collection):
    """megatron_fsdp_padded_shards=False reaches every parameter group and rejects nccl_ub."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    ddp_config = DistributedDataParallelConfig(
        use_megatron_fsdp=True,
        megatron_fsdp_version=2,
        data_parallel_sharding_strategy="optim_grads_params",
        megatron_fsdp_padded_shards=False,
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=ddp_config,
        module=torch.nn.Linear(config.hidden_size, config.hidden_size).to(
            device="cuda", dtype=config.params_dtype
        ),
        pg_collection=process_group_collection,
    )
    [group] = model.module.parameter_groups
    assert group.shard_layout is ShardLayout.UNPADDED
    # Weight and bias share one bf16 group and pack back to back without padding.
    assert group.main_weight.layout.size == sum(
        parameter.sharded.numel() for parameter in group.fsdp_parameters
    )

    with pytest.raises(ValueError, match="incompatible with nccl_ub"):
        FullyShardedDataParallel(
            config=config,
            ddp_config=replace(ddp_config, nccl_ub=True),
            module=torch.nn.Linear(config.hidden_size, config.hidden_size).to(
                device="cuda", dtype=config.params_dtype
            ),
            pg_collection=process_group_collection,
        )


def test_joins_shared_context(process_group_collection, distributed_setup):
    """The adapter joins a context without construction-time gradient-sync settings."""
    config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4)
    layer = torch.nn.Linear(16, 16, device=distributed_setup.device)
    with fully_shard_context(FsdpContext(device=distributed_setup.device)) as context:
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
            ),
            module=layer,
            pg_collection=process_group_collection,
        )
    assert model.module.context is context


def test_finish_grad_sync_waits_for_delayed_wgrad(process_group_collection, distributed_setup):
    """Delayed-wgrad reductions must rejoin the compute stream before capture ends."""
    config = TransformerConfig(
        num_layers=1, hidden_size=16, num_attention_heads=4, bf16=True, params_dtype=torch.bfloat16
    )
    layer = te.Linear(
        16,
        16,
        bias=False,
        params_dtype=config.params_dtype,
        device=distributed_setup.device,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=layer,
        pg_collection=process_group_collection,
    )

    x = torch.randn(
        4, 16, device=distributed_setup.device, dtype=config.params_dtype, requires_grad=True
    )

    def forward():
        output = model(x)
        return torch.nn.functional.mse_loss(
            output.float(), torch.zeros_like(output, dtype=torch.float32)
        )

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    # Warm up on the capture stream so autograd's gradient accumulators do not
    # create cross-stream memory growth. See test_cuda_graph.py.
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            # Retain the grad views so reduction includes the accumulation kernel.
            model.zero_grad(set_to_none=False)
            run_forward_backward_on_microbatches(
                model, forward, delayed_wgrad_compute=model.module.backward_dw
            )

    # Ending capture rejects an unjoined reduction stream if finish_grad_sync
    # fails to wait for the reductions launched by backward_dw.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        model.zero_grad(set_to_none=False)
        run_forward_backward_on_microbatches(
            model, forward, delayed_wgrad_compute=model.module.backward_dw
        )
    torch.cuda.current_stream().wait_stream(capture_stream)

    for _ in range(5):
        graph.replay()


@pytest.mark.parametrize("init_model_with_meta_device", [False, True], ids=["cuda", "meta"])
def test_delayed_wgrad_matches_immediate(
    process_group_collection, distributed_setup, init_model_with_meta_device
):
    """Delaying weight gradients preserves training losses with microbatch accumulation."""
    num_microbatches = 3
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        init_model_with_meta_device=init_model_with_meta_device,
    )
    # Every rank initializes both layers with the same weights, also when the adapter
    # materializes the delayed layer from the meta device.
    initial_weight = torch.randn(16, 16, generator=torch.Generator().manual_seed(0))

    @torch.no_grad()
    def init_method(weight):
        weight.copy_(initial_weight)

    def build_layer(delay_wgrad_compute, device):
        return te.Linear(
            16,
            16,
            bias=False,
            init_method=init_method,
            params_dtype=config.params_dtype,
            device=device,
            delay_wgrad_compute=delay_wgrad_compute,
            fuse_wgrad_accumulation=False,
        )

    immediate_layer = build_layer(delay_wgrad_compute=False, device=distributed_setup.device)
    delayed_layer = build_layer(
        delay_wgrad_compute=True,
        device="meta" if init_model_with_meta_device else distributed_setup.device,
    )
    # Both runs see the same inputs, with distinct data on each rank and microbatch.
    batches = [
        [
            torch.randn(4, 16, device=distributed_setup.device, dtype=config.params_dtype)
            + distributed_setup.rank
            for _ in range(num_microbatches)
        ]
        for _ in range(5)
    ]

    def train(layer, delayed_wgrad_compute=None):
        model = FullyShardedDataParallel(
            config=config,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                use_distributed_optimizer=False,
                data_parallel_sharding_strategy="optim_grads_params",
            ),
            module=layer,
            pg_collection=process_group_collection,
        )
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=1.0e-3,
                weight_decay=0.0,
                bf16=True,
                params_dtype=config.params_dtype,
                use_distributed_optimizer=False,
                use_precision_aware_optimizer=True,
                clip_grad=0.0,
            ),
            [model],
        )
        optimizer.reload_model_params()
        losses = []
        for microbatches in batches:
            microbatch_iterator = iter(microbatches)

            def forward():
                output = model(next(microbatch_iterator).detach().requires_grad_())
                return torch.nn.functional.mse_loss(
                    output.float(), torch.zeros_like(output, dtype=torch.float32)
                )

            optimizer.zero_grad()
            microbatch_losses = run_forward_backward_on_microbatches(
                model,
                forward,
                num_microbatches=num_microbatches,
                loss_scale=1 / num_microbatches,
                delayed_wgrad_compute=delayed_wgrad_compute,
            )
            success, _, _ = optimizer.step()
            assert success
            losses.append(torch.stack(microbatch_losses).mean())
        return torch.stack(losses)

    def backward_dw():
        # Delayed wgrad needs the full parameter binding, but not its weight storage.
        assert delayed_layer.weight.untyped_storage().nbytes() == 0
        delayed_layer.backward_dw()

    immediate_losses = train(immediate_layer)
    delayed_losses = train(delayed_layer, backward_dw)
    torch.testing.assert_close(delayed_losses, immediate_losses, rtol=0, atol=0)


@pytest.mark.parametrize("nccl_ub", [False, True], ids=["ordinary", "symmetric"])
def test_build_train_and_step(process_group_collection, nccl_ub):
    """Match eager training with MFSDP v2, including a cold symmetric-memory communicator."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    reference_model = TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
        device="cuda", dtype=config.params_dtype
    )
    model = TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
        device="cuda", dtype=config.params_dtype
    )
    model.load_state_dict(reference_model.state_dict())
    # The reference TransformerBlock cannot use the DistributedOptimizer path, which
    # requires DDP/FSDP buffer metadata, but the optimizer factory still expects
    # every model chunk to expose ddp_config.
    reference_model.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
    if nccl_ub:
        # Leave the fresh DP communicator's initialization to the adapter.
        process_group_collection.dp_cp = dist.new_group(backend="nccl")
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            nccl_ub=nccl_ub,
        ),
        module=model,
        pg_collection=process_group_collection,
    )

    reference_optimizer_config = OptimizerConfig(
        optimizer="adam",
        lr=1.0e-3,
        weight_decay=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=False,
        # TODO(#7074): Exercise nonzero clipping after MFSDP v2 precision-aware
        # clipping is fixed.
        clip_grad=0.0,
    )
    reference_optimizer = get_megatron_optimizer(reference_optimizer_config, [reference_model])
    optimizer = get_megatron_optimizer(
        replace(
            reference_optimizer_config,
            use_precision_aware_optimizer=True,
            # Exercise MFSDP v2's precision-aware optimizer with BF16 moment state.
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.bfloat16,
        ),
        [model],
    )
    assert isinstance(optimizer, FullyShardedOptimizer)
    optimizer.reload_model_params()

    steps = [
        [
            torch.randn(8, 2, config.hidden_size, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        for _ in range(10)
    ]

    def run(model, optimizer) -> torch.Tensor:
        losses = []
        for microbatches in steps:
            batches = iter(microbatches)

            def forward():
                output = model(hidden_states=next(batches), attention_mask=None)
                return torch.nn.functional.mse_loss(
                    output.float(), torch.zeros_like(output, dtype=torch.float32)
                )

            optimizer.zero_grad(set_to_none=True)
            microbatch_losses = run_forward_backward_on_microbatches(
                model, forward, num_microbatches=len(microbatches), loss_scale=1 / len(microbatches)
            )
            success, _, _ = optimizer.step()
            assert success
            losses.append(torch.stack(microbatch_losses).mean())
        return torch.stack(losses)

    reference_losses = run(reference_model, reference_optimizer)
    losses = run(model, optimizer)

    for state in optimizer.optimizer.state.values():
        assert state["exp_avg"].dtype == torch.bfloat16
        assert state["exp_avg_sq"].dtype == torch.bfloat16
    torch.testing.assert_close(losses, reference_losses, rtol=1e-3, atol=0)


def test_fused_sgd_casts_mismatched_grads(process_group_collection):
    """FusedSGD steps after MCore casts V2's BF16 gradients to FP32."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.bfloat16,
        ),
        module=TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
            device="cuda", dtype=config.params_dtype
        ),
        pg_collection=process_group_collection,
    )
    optimizer_config = OptimizerConfig(
        optimizer="sgd",
        lr=1.0e-3,
        weight_decay=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=False,
        clip_grad=0.0,
    )
    optimizer = get_megatron_optimizer(optimizer_config, [model])

    hidden = torch.randn(8, 2, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    def forward():
        output = model(hidden_states=hidden, attention_mask=None)
        return torch.nn.functional.mse_loss(
            output.float(), torch.zeros_like(output, dtype=torch.float32)
        )

    optimizer.zero_grad(set_to_none=True)
    run_forward_backward_on_microbatches(model, forward)

    success, _, _ = optimizer.step()
    assert success


@pytest.mark.parametrize("use_precision_aware_optimizer", [False, True])
def test_gradient_clipping_reaches_global_norm(
    process_group_collection, use_precision_aware_optimizer
):
    """MFSDP v2 reports the true global gradient norm and clips the gradients to it.

    Main gradients are kept in the main-weight dtype so that clipping is measurable on
    parameter.grad: _copy_model_grads_to_main_grads otherwise installs a dtype-cast copy
    for non-precision-aware optimizers, clip_grad_norm scales that copy, and
    step_with_ready_grads restores the original afterwards.
    """
    clip_grad = 1.0
    config = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_grads_dtype=torch.float32,
        ),
        module=TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
            device="cuda", dtype=config.params_dtype
        ),
        pg_collection=process_group_collection,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1.0e-3,
            weight_decay=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=False,
            clip_grad=clip_grad,
            use_precision_aware_optimizer=use_precision_aware_optimizer,
        ),
        [model],
    )

    def global_norm(local_tensors) -> float:
        squared_norm = torch.zeros(1, dtype=torch.float32, device="cuda")
        for local_tensor in local_tensors:
            squared_norm += local_tensor.float().square().sum()
        torch.distributed.all_reduce(squared_norm)
        return squared_norm.sqrt().item()

    optimizer.zero_grad(set_to_none=True)
    hidden = torch.arange(1, config.hidden_size + 1, device="cuda", dtype=torch.bfloat16).view(
        1, 1, -1
    ).expand(8, 2, -1) * (torch.distributed.get_rank() + 1)

    def forward():
        output = model(hidden_states=hidden, attention_mask=None)
        return torch.nn.functional.mse_loss(
            output.float(), torch.zeros_like(output, dtype=torch.float32), reduction="sum"
        )

    run_forward_backward_on_microbatches(model, forward)

    parameters = [
        parameter for parameter in optimizer.get_parameters() if parameter.grad is not None
    ]
    assert all(isinstance(parameter.grad, DTensor) for parameter in parameters)
    expected_pre_clip_norm = global_norm([p.grad.to_local() for p in parameters])
    assert (
        expected_pre_clip_norm > clip_grad
    ), "Test gradients must exceed the clipping threshold to exercise clipping."

    success, pre_clip_norm, _ = optimizer.step()

    assert success
    torch.testing.assert_close(pre_clip_norm.item(), expected_pre_clip_norm)
    torch.testing.assert_close(
        global_norm([p.grad.to_local() for p in parameters]), clip_grad, rtol=1e-3, atol=0
    )


def test_transformer_layer_weights_released_before_final_callback(process_group_collection):
    """Layer input gradients release full weights before final autograd cleanup."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        ffn_hidden_size=32,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    block = TransformerBlock(config=config, spec=get_gpt_layer_local_spec()).to(
        device="cuda", dtype=config.params_dtype
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=block,
        pg_collection=process_group_collection,
    )
    released = []

    def check_weights_released(_grad):
        # Input backward precedes final autograd cleanup; checking after backward
        # returns would miss weights retained until that cleanup.
        for layer in block.layers:
            for group in layer.parameter_groups:
                assert not group._unsharded_model_weight.is_allocated
        released.append(True)

    x = torch.randn(
        8, 2, config.hidden_size, device="cuda", dtype=config.params_dtype, requires_grad=True
    )
    x.register_hook(check_weights_released)
    run_forward_backward_on_microbatches(
        model, lambda: model(x, attention_mask=None).float().square().mean()
    )
    assert released == [True]


def _tiny_h3_config():
    """Keep hidden and attention widths different, as in the released H3."""
    from megatron.core.models.dit.minimax_h3_spec import get_minimax_h3_config

    return get_minimax_h3_config(
        num_refiner_layers=1,
        text_dim=16,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_dims=(4, 4, 4),
    )


def _h3_transformer_config(**overrides):
    values = dict(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=2,
        kv_channels=64,
        ffn_hidden_size=64,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        normalization="RMSNorm",
        gradient_accumulation_fusion=False,
        transformer_impl="transformer_engine",
    )
    values.update(overrides)
    return TransformerConfig(**values)


def test_h3_meta_initialization_preserves_units_and_precision(
    process_group_collection, monkeypatch
):
    """Materialize H3 through real MFSDP, preserving block ownership and FP32 boundaries."""
    from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model

    # Select fused packed THD attention after process-group fixtures clear TE flags.
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    h3_config = _tiny_h3_config()
    config = _h3_transformer_config(init_model_with_meta_device=True)
    with torch.device("meta"):
        model = build_minimax_h3_model(config, h3_config, process_group_collection)
    assert all(parameter.is_meta for parameter in model.parameters())
    frequencies = model.rope.inv_freq
    assert frequencies.device.type == "cpu"
    assert frequencies.dtype == torch.float32
    assert "rope.inv_freq" not in dict(model.named_buffers())
    # Conversion consults markers before FSDP replaces parameters. Afterwards,
    # actual compute dtype, not marker persistence, defines the precision contract.
    for name, parameter in model.named_parameters():
        if name.split(".")[0] in model._keep_in_fp32_modules:
            assert parameter.keep_in_fp32, name

    wrapped = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.float32,
            megatron_fsdp_grad_comm_dtype=torch.float32,
        ),
        module=model,
        pg_collection=process_group_collection,
        device=torch.device("cuda"),
    )
    assert isinstance(wrapped.module, FsdpModule)
    for block in [*model.token_refiner.refiner_blocks, *model.transformer_blocks]:
        assert isinstance(block, FsdpModule)
    assert all(not parameter.is_meta for parameter in model.parameters())
    # FSDP does not own derived RoPE frequencies. The first forward transfers
    # their real CPU values to the input device without meta materialization.
    assert model.rope.inv_freq is frequencies
    positions = torch.tensor([[1.0, 2.0, 3.0]], device="cuda")
    cosine, sine = model.rope(positions)
    assert model.rope.inv_freq.device == positions.device
    assert model.rope.inv_freq.dtype == torch.float32
    torch.testing.assert_close(model.rope.inv_freq, frequencies.cuda(), rtol=0, atol=0)
    expected_inv_freq = torch.cat(
        [
            h3_config.rope_theta
            ** (-torch.arange(0, width, 2, device="cuda", dtype=torch.float32) / width)
            for width in h3_config.rope_dims
        ]
    )
    torch.testing.assert_close(model.rope.inv_freq, expected_inv_freq)
    assert cosine.dtype == sine.dtype == torch.float32
    assert torch.isfinite(cosine).all() and torch.isfinite(sine).all()
    # Inspect compute weights; optimizer-visible DTensors are FP32 for every group.
    compute_dtypes = {
        name: parameter.unsharded.dtype
        for module in model.modules()
        if isinstance(module, FsdpModule)
        for group in module.parameter_groups
        for parameter in group.fsdp_parameters
        for name in parameter.fqns
    }
    assert set(compute_dtypes.values()) == {torch.float32, torch.bfloat16}
    for name, dtype in compute_dtypes.items():
        root_name = name.split(".")[0]
        expected = torch.float32 if root_name in model._keep_in_fp32_modules else torch.bfloat16
        assert dtype == expected, name
    root_names = {
        name
        for group in model.parameter_groups
        for parameter in group.fsdp_parameters
        for name in parameter.fqns
    }
    assert root_names
    assert not any(
        name.startswith(("transformer_blocks.", "token_refiner.refiner_blocks."))
        for name in root_names
    )


def _assert_h3_rankwise_close(comparisons, group, phase, *, rtol, atol):
    """Report numerical errors and fail every DP rank together, retaining the full oracle."""
    errors, metrics = [], []
    for name, actual, expected in comparisons:
        try:
            torch.testing.assert_close(
                actual, expected, rtol=rtol, atol=atol, msg=lambda detail: f"{name}: {detail}"
            )
        except AssertionError as error:
            errors.append(str(error))
        if actual.shape == expected.shape and actual.numel():
            delta = actual.detach().float() - expected.detach().float()
            max_abs = delta.abs().max().item()
            relative_l2 = (delta.norm() / expected.detach().float().norm().clamp_min(1e-12)).item()
            metrics.append((max_abs, relative_l2, name))
    print(
        f"H3 rank={dist.get_rank(group)} {phase} largest errors "
        f"(max_abs, relative_l2, parameter): {sorted(metrics, reverse=True)[:5]}",
        flush=True,
    )
    gathered_errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered_errors, errors, group=group)
    failures = [
        f"rank={rank}: {error}" for rank, values in enumerate(gathered_errors) for error in values
    ]
    assert not failures, phase + "\n" + "\n".join(failures)


def test_h3_recompute_clipped_adam_matches_unsharded(process_group_collection, monkeypatch):
    """Adam updates surrounding evaluation match unsharded H3 gradients and weights."""
    from types import SimpleNamespace

    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.uneven_dtensor import (
        chunk_metadata_by_fqn,
    )
    from megatron.core.models.dit.batch import prepare_dit_batch
    from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model
    from megatron.core.models.dit.noise import DiTNoiseConfig
    from tests.unit_tests.models.dit.data_utils import make_dit_sample

    # Select fused packed THD attention after process-group fixtures clear TE flags.
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    # Production initializes the CPU RNG before the CUDA model-parallel tracker.
    # The FP32 boundary nn.Linear modules are created on CPU before .cuda().
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    h3_config = _tiny_h3_config()
    config = _h3_transformer_config(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1
    )
    reference_config = replace(
        config, recompute_granularity=None, recompute_method=None, recompute_num_layers=None
    )
    reference = build_minimax_h3_model(reference_config, h3_config, process_group_collection).cuda()
    # Verify the DP oracle starts from identical full weights without overwriting
    # any model parameters. MFSDP will assemble shards from all of these replicas.
    initial_comparisons = []
    for name, parameter in reference.named_parameters():
        rank_zero_weight = parameter.detach().clone()
        dist.broadcast(
            rank_zero_weight,
            src=dist.get_global_rank(process_group_collection.dp_cp, 0),
            group=process_group_collection.dp_cp,
        )
        initial_comparisons.append((name, parameter.detach(), rank_zero_weight))
    _assert_h3_rankwise_close(
        initial_comparisons,
        process_group_collection.dp_cp,
        "initial replicated parameters",
        rtol=0,
        atol=0,
    )
    del initial_comparisons
    candidate = build_minimax_h3_model(config, h3_config, process_group_collection).cuda()
    candidate.load_state_dict(reference.state_dict())
    reference.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.float32,
            megatron_fsdp_grad_comm_dtype=torch.float32,
        ),
        module=candidate,
        pg_collection=process_group_collection,
    )
    optimizer_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.01,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=False,
        clip_grad=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
    )
    reference_optimizer = get_megatron_optimizer(optimizer_config, [reference])
    optimizer = get_megatron_optimizer(
        replace(optimizer_config, use_precision_aware_optimizer=True), [model]
    )
    assert isinstance(optimizer, FullyShardedOptimizer)
    optimizer.reload_model_params()
    data_config = SimpleNamespace(frames=22, height=64, width=64, text_tokens=8)
    noise_config = DiTNoiseConfig(video_shift=12.0, audio_shift=3.0)
    data = [make_dit_sample(i, h3_config, data_config, seed=42, keyframes=True) for i in range(4)]
    # Identical data on every DP rank gives an independent unsharded gradient oracle.
    batches = [
        prepare_dit_batch([data[i]], h3_config, noise_config=noise_config).to("cuda")
        for i in range(4)
    ]

    expected_parameters = dict(reference.named_parameters())
    actual_parameters = dict(model.module.named_parameters())
    assert expected_parameters.keys() == actual_parameters.keys()
    # MFSDP shards flat packed buffers, so a rank may own zero or all rows of
    # one parameter. Ordinary DTensor.full_tensor() assumes evenly partitioned
    # parameter rows and cannot reconstruct those shards. Compare every rank's
    # real chunk to its independent reference slice, as in the native mHC test.
    chunks = chunk_metadata_by_fqn(model.module)
    assert chunks.keys() == actual_parameters.keys()
    reference_slices = {
        name: tuple(
            slice(offset, offset + size) for offset, size in zip(chunk.offsets, chunk.sizes)
        )
        for name, chunk in chunks.items()
    }
    owned_numels = torch.tensor(
        [parameter.to_local().numel() for parameter in actual_parameters.values()],
        device="cuda",
        dtype=torch.int64,
    )
    dist.all_reduce(owned_numels, group=process_group_collection.dp_cp)
    for name, numel in zip(actual_parameters, owned_numels.tolist()):
        assert (
            numel == expected_parameters[name].numel()
        ), f"{name}: shards do not cover the complete parameter"

    def loss(module, batch):
        video, audio = module(batch)
        mask = batch.video_loss_mask
        return torch.nn.functional.mse_loss(
            video[mask].float(), batch.video_target[mask]
        ) + torch.nn.functional.mse_loss(audio.float(), batch.audio_target)

    for step in range(2):
        reference_optimizer.zero_grad()
        optimizer.zero_grad()
        microbatches = batches[2 * step : 2 * step + 2]
        expected_losses = []
        for batch in microbatches:
            value = loss(reference, batch)
            (value / len(microbatches)).backward()
            expected_losses.append(value.detach())
        iterator = iter(microbatches)
        actual_losses = run_forward_backward_on_microbatches(
            model,
            lambda: loss(model, next(iterator)),
            num_microbatches=len(microbatches),
            loss_scale=1 / len(microbatches),
        )
        print(
            f"H3 rank={dist.get_rank(process_group_collection.dp_cp)} step={step + 1} "
            f"microbatch losses actual={[value.item() for value in actual_losses]} "
            f"expected={[value.item() for value in expected_losses]}",
            flush=True,
        )
        _assert_h3_rankwise_close(
            [("microbatch losses", torch.stack(actual_losses), torch.stack(expected_losses))],
            process_group_collection.dp_cp,
            f"step={step + 1} losses",
            rtol=3e-2,
            atol=2e-3,
        )
        norm_squared = torch.zeros((), device="cuda")
        gradient_comparisons = []
        for name, parameter in actual_parameters.items():
            assert parameter.grad is not None, name
            gradient = parameter.grad.to_local()
            expected = expected_parameters[name].grad
            assert expected is not None, name
            assert torch.isfinite(gradient).all(), name
            gradient_comparisons.append(
                (name, gradient.float(), expected[reference_slices[name]].float())
            )
            norm_squared += gradient.float().square().sum()
        _assert_h3_rankwise_close(
            gradient_comparisons,
            process_group_collection.dp_cp,
            f"step={step + 1} gradients",
            rtol=4e-2,
            atol=3e-3,
        )
        # Sum each real shard once across DP; padded buffer rows are excluded.
        # This independently checks the optimizer's global gradient-norm accounting.
        dist.all_reduce(norm_squared, group=process_group_collection.dp_cp)
        torch.testing.assert_close(
            optimizer.get_grad_norm(),
            norm_squared.sqrt(),
            rtol=1e-5,
            atol=1e-6,
            msg="MFSDP global gradient norm differs from the explicit shard sum",
        )
        # The native non-FSDP mixed-precision optimizer reads FP32 .main_grad,
        # normally populated by DDP. This unsharded oracle has ordinary autograd
        # .grad instead: expose that same independent gradient without reducing
        # or modifying it. BF16 parameters use the optimizer's normal FP32 masters.
        for parameter in reference.parameters():
            if parameter.dtype == torch.float32:
                parameter.main_grad = parameter.grad
        expected_success, expected_norm, _ = reference_optimizer.step()
        success, norm, _ = optimizer.step()
        print(
            f"H3 rank={dist.get_rank(process_group_collection.dp_cp)} step={step + 1} "
            f"grad norm actual={norm} expected={expected_norm}",
            flush=True,
        )
        assert expected_success and success
        assert torch.isfinite(torch.as_tensor(norm))
        _assert_h3_rankwise_close(
            [
                (
                    name,
                    parameter.to_local().to(expected_parameters[name].dtype),
                    expected_parameters[name][reference_slices[name]],
                )
                for name, parameter in actual_parameters.items()
            ],
            process_group_collection.dp_cp,
            f"step={step + 1} updated weights",
            rtol=3e-2,
            atol=3e-3,
        )
        if step == 0:
            # Independent Adam trajectories already differ at BF16 rounding
            # boundaries. Reconstruct a separate eval oracle from the actual
            # shards; do not overwrite either training model or relax its checks.
            evaluation_reference = (
                build_minimax_h3_model(reference_config, h3_config, process_group_collection)
                .cuda()
                .eval()
            )
            model.eval()
            with torch.no_grad():
                for name, parameter in evaluation_reference.named_parameters():
                    full_weight = torch.zeros_like(parameter, dtype=torch.float32)
                    full_weight[reference_slices[name]].copy_(actual_parameters[name].to_local())
                    dist.all_reduce(full_weight, group=process_group_collection.dp_cp)
                    parameter.copy_(full_weight)
            # Native eval mode leaves the training prefetch trace untouched. The
            # next update still independently checks every gradient and weight.
            with torch.no_grad():
                for index, batch in enumerate(batches[:2]):
                    actual_outputs = model(batch)
                    expected_outputs = evaluation_reference(batch)
                    _assert_h3_rankwise_close(
                        [
                            ("video", actual_outputs[0], expected_outputs[0]),
                            ("audio", actual_outputs[1], expected_outputs[1]),
                        ],
                        process_group_collection.dp_cp,
                        f"evaluation microbatch={index}",
                        rtol=1e-5,
                        atol=1e-6,
                    )
            model.train()
            del evaluation_reference
