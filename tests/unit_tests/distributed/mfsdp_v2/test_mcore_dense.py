# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dense MCore adapter and optimizer integration tests for MFSDP v2."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from torch.distributed.tensor import DTensor
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

import megatron.core.distributed.fsdp.mcore_adapter_v2 as mcore_adapter_v2
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.checkpoint import (
    named_checkpoint_parameters,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.dbuffer import DBuffer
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
from megatron.training.utils import common_utils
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
    # FSDP installs local shards; check the parameters used for compute.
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
        local_parameter = parameter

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
    assert all(not isinstance(parameter.grad, DTensor) for parameter in parameters)
    expected_pre_clip_norm = global_norm([p.grad for p in parameters])
    assert (
        expected_pre_clip_norm > clip_grad
    ), "Test gradients must exceed the clipping threshold to exercise clipping."

    success, pre_clip_norm, _ = optimizer.step()

    assert success
    torch.testing.assert_close(pre_clip_norm.item(), expected_pre_clip_norm)
    torch.testing.assert_close(
        global_norm([p.grad for p in parameters]), clip_grad, rtol=1e-3, atol=0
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


@pytest.mark.parametrize("strategy", ["no_shard", "optim", "optim_grads", "optim_grads_params"])
@pytest.mark.parametrize("trainable_only", [False, True])
def test_log_params_norm_uses_local_shards(
    process_group_collection, monkeypatch, strategy, trainable_only
):
    """Parameter logging matches full weights, including aliases and frozen parameters."""
    config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4)
    torch.manual_seed(1234)
    module = torch.nn.Module()
    module.first = torch.nn.Linear(5, 7, device="cuda")
    module.second = torch.nn.Linear(7, 3, device="cuda")
    module.alias = module.first
    module.second.bias.requires_grad_(False)
    expected_squared = sum(
        parameter.detach().float().square().sum()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy=strategy,
        ),
        module=module,
        pg_collection=process_group_collection,
    )
    monkeypatch.setattr(common_utils, "get_args", lambda: SimpleNamespace(use_megatron_fsdp=True))

    # Exercise the DTensor parameter representation used by MFSDP v1.
    checkpoint_parameters = dict(named_checkpoint_parameters(model.module))
    dtensor_parameters = [
        (
            name,
            torch.nn.Parameter(checkpoint_parameters[name], requires_grad=parameter.requires_grad),
        )
        for name, parameter in model.module.named_parameters()
    ]
    with monkeypatch.context() as patch:
        patch.setattr(model, "named_parameters", lambda: iter(dtensor_parameters))
        assert common_utils.calc_params_l2_norm(
            model, trainable_only=trainable_only
        ) == pytest.approx(expected_squared.sqrt().item())

    def reject_dtensor(*args, **kwargs):
        pytest.fail("Parameter logging must not create checkpoint DTensors")

    monkeypatch.setattr(DBuffer, "get_dtensor", reject_dtensor)
    actual_squared = common_utils.calc_params_l2_norm(
        model, return_squared_tensor=True, trainable_only=trainable_only
    )
    torch.testing.assert_close(actual_squared.reshape(()), expected_squared)
    actual = common_utils.calc_params_l2_norm(model, trainable_only=trainable_only)
    assert actual == pytest.approx(expected_squared.sqrt().item())


@pytest.mark.parametrize("strategy", ["no_shard", "optim", "optim_grads", "optim_grads_params"])
def test_per_token_gradients_match_reference(process_group_collection, strategy):
    """Finalize accumulated local gradients by the global token count, then update weights."""
    config = TransformerConfig(
        num_layers=1, hidden_size=16, num_attention_heads=4, calculate_per_token_loss=True
    )
    torch.manual_seed(1234)
    reference = torch.nn.Linear(5, 7, device="cuda")
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy=strategy,
        ),
        module=copy.deepcopy(reference),
        pg_collection=process_group_collection,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="sgd", lr=0.01, weight_decay=0.0, sgd_momentum=0.0, clip_grad=0.0
        ),
        [model],
    )
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    batches = [torch.randn(Utils.rank + 1 + i, 5, device="cuda") for i in range(2)]

    def full_tensor(local):
        if strategy == "no_shard":
            return local
        shards = [None] * Utils.world_size
        torch.distributed.all_gather_object(shards, local.detach().cpu())
        return torch.cat(shards).to(local.device)

    token_count = sum(batch.shape[0] for batch in batches)
    global_tokens = torch.tensor(token_count, device="cuda")
    torch.distributed.all_reduce(global_tokens)
    for _ in range(3):
        model.zero_grad_buffer()
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        batch_iter = iter(batches)
        run_forward_backward_on_microbatches(
            model, lambda: model(next(batch_iter)).square().sum(), num_microbatches=2
        )
        finalize_model_grads(
            [model],
            torch.tensor(token_count, device="cuda"),
            pg_collection=process_group_collection,
        )
        for batch in batches:
            reference(batch).square().sum().backward()
        for parameter in reference.parameters():
            torch.distributed.all_reduce(parameter.grad)
            parameter.grad.div_(global_tokens)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(full_tensor(actual.grad), expected.grad)
        success, _, _ = optimizer.step()
        assert success
        reference_optimizer.step()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(full_tensor(actual), expected)
