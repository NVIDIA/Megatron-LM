# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Partial CUDA graphs composed with real GPT/Hybrid MoE training and MFSDP v2."""

from contextlib import nullcontext
from dataclasses import replace
from weakref import ref

import pytest
import torch
from torch.distributed.tensor import DTensor
from transformer_engine.pytorch import graph as te_graph

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    RuntimePolicy,
    fully_shard_context,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import cuda_graphs
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def process_groups(distributed_setup):
    """Use EP2 on multiple ranks and EP1 for single-rank alias-buffer coverage."""
    if distributed_setup.world_size > 1 and distributed_setup.world_size % 2:
        pytest.skip("Requires one rank or an even world size.")
    destroy_moe_metrics_tracker()
    Utils.initialize_model_parallel(
        1, 1, expert_model_parallel_size=min(2, distributed_setup.world_size)
    )
    groups = ProcessGroupCollection.use_mpu_process_groups()
    init_num_microbatches_calculator(
        rank=distributed_setup.rank,
        global_batch_size=2 * distributed_setup.world_size,
        micro_batch_size=1,
        data_parallel_size=distributed_setup.world_size,
    )
    yield groups
    destroy_moe_metrics_tracker()
    destroy_num_microbatches_calculator()
    destroy_model_parallel()


PARTIAL_SCOPES = ("attn", "mlp", "moe_router", "moe_preprocess")


def _moe_config(mla=False, hybrid=False):
    config_type = MLATransformerConfig if mla else TransformerConfig
    mla_options = (
        dict(q_lora_rank=32, kv_lora_rank=32, qk_head_dim=16, qk_pos_emb_head_dim=16, v_head_dim=16)
        if mla
        else {}
    )
    return config_type(
        num_layers=4 if hybrid else 2,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=128,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_layer_freq=[0, 0, 0, 1] if hybrid else [0, 1],
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_aux_loss_coeff=0.01,
        moe_grouped_gemm=True,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        gradient_accumulation_fusion=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_backend=AttnBackend.unfused,
        multi_latent_attention=mla,
        **mla_options,
    )


def _build_moe_model(
    config, process_groups, hybrid, capture_modules, strategy, graphs, *, prefetch_size=None
):
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234, te_rng_tracker=True, force_reset_rng=True)
    model_config = replace(
        config,
        expert_model_parallel_size=process_groups.ep.size(),
        cuda_graph_impl="transformer_engine" if graphs else "none",
        cuda_graph_modules=capture_modules,
    )
    model_type = HybridModel if hybrid else GPTModel
    model_options = (
        dict(hybrid_stack_spec=hybrid_stack_spec, hybrid_layer_pattern="*-*E")
        if hybrid
        else dict(
            transformer_layer_spec=get_gpt_decoder_block_spec(
                model_config, use_transformer_engine=True
            )
        )
    )
    model = (
        model_type(
            config=model_config,
            vocab_size=128,
            max_sequence_length=16,
            position_embedding_type="rope",
            share_embeddings_and_output_weights=False,
            pg_collection=process_groups,
            **model_options,
        )
        .cuda()
        .to(torch.bfloat16)
    )
    model = FullyShardedDataParallel(
        config=model_config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            use_distributed_optimizer=False,
            data_parallel_sharding_strategy=strategy,
            megatron_fsdp_main_grads_dtype=torch.float32,
            suggested_communication_unit_size=prefetch_size,
        ),
        module=model,
        pg_collection=process_groups,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            lr=1e-3,
            weight_decay=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=False,
            clip_grad=0.0,
        ),
        [model],
    )
    optimizer.reload_model_params()
    return model, optimizer


def _forward_loss(model, tokens):
    positions = torch.arange(16, device="cuda").unsqueeze(0)
    mask = ~torch.ones((1, 1, 16, 16), device="cuda", dtype=torch.bool).tril()
    return model(tokens[:, :-1], positions, mask, labels=tokens[:, 1:]).float().mean()


def _train_moe_step(model, optimizer, batch):
    """Run two microbatches and snapshot the resulting training state."""
    model.train()
    model.zero_grad_buffer()
    optimizer.zero_grad()
    tokens = iter(batch)
    losses = run_forward_backward_on_microbatches(
        model, lambda: _forward_loss(model, next(tokens)), num_microbatches=2, loss_scale=0.5
    )
    gradients = [p.grad.to_local().detach().cpu() for p in model.parameters()]
    success, _, _ = optimizer.step()
    assert success
    return (
        torch.stack(losses).cpu(),
        gradients,
        [p.to_local().detach().cpu() for p in model.parameters()],
        [
            (state[key].to_local() if isinstance(state[key], DTensor) else state[key])
            .detach()
            .cpu()
            for state in optimizer.optimizer.state.values()
            for key in ("exp_avg", "exp_avg_sq")
        ],
        [
            torch.as_tensor(group.get("step", 0)).detach().cpu().clone()
            for group in optimizer.optimizer.param_groups
        ],
    )


@pytest.mark.parametrize(
    "strategy,scopes",
    [
        pytest.param("optim_grads_params", PARTIAL_SCOPES, id="gpt-zero3"),
        pytest.param("optim_grads", ("attn", "moe_router"), id="mla-zero2"),
        pytest.param("optim", PARTIAL_SCOPES, id="hybrid-zero1"),
    ],
)
def test_partial_cuda_graph_moe_matches_eager(process_groups, strategy, scopes, monkeypatch):
    """Check MoE training parity, replay and weight-buffer lifetime."""
    hybrid, mla = strategy == "optim", strategy == "optim_grads"
    zero3 = strategy == "optim_grads_params"
    separate_streams = not mla
    config = replace(_moe_config(mla, hybrid), attention_dropout=0.1, hidden_dropout=0.1)
    if zero3:
        config = replace(config, num_layers=3, moe_layer_freq=[0, 0, 1])
    torch.manual_seed(4321 + torch.distributed.get_rank())
    batches = [torch.randint(0, 128, (2, 1, 17), device="cuda") for _ in range(4 if zero3 else 3)]

    def run(graphs):
        context = FsdpContext(
            runtime_policy=RuntimePolicy(overlap_allgather_reduction=separate_streams)
        )
        assert (context.allgather_stream != context.inner_reduction_stream) == separate_streams
        assert all(
            s != torch.cuda.current_stream()
            for s in (
                context.allgather_stream,
                context.inner_reduction_stream,
                context.outer_reduction_stream,
            )
        )
        with fully_shard_context(context):
            model, optimizer = _build_moe_model(
                config,
                process_groups,
                hybrid,
                list(scopes),
                strategy,
                graphs,
                prefetch_size=2**30 if zero3 else None,
            )

        def helper_for_model():
            return TECudaGraphHelper([model], model.config, 16, 1, [optimizer], process_groups)

        history = [_train_moe_step(model, optimizer, batches[0])]
        if graphs and hybrid:
            with monkeypatch.context() as patch:
                patch.setattr(model.config, "cuda_graph_pair_hybrid_layers", True)
                with pytest.raises(ValueError, match="do not support Hybrid layer pairing"):
                    helper_for_model().create_cudagraphs()
        helper = helper_for_model() if graphs else None
        try:
            if helper is not None:
                if zero3:
                    with monkeypatch.context() as patch:
                        patch.setattr(model.config, "context_parallel_size", 2)
                        with pytest.raises(ValueError, match="TP=PP=CP=1"):
                            helper.create_cudagraphs()
                layers = helper.flattened_callables
                private = {
                    g: g._unsharded_model_weight for layer in layers for g in layer.parameter_groups
                }
                helper.create_cudagraphs()
                assert helper.graphs_created()
                if not zero3:
                    assert all(layer._cuda_graph_weight_slot is None for layer in layers)
                if zero3:
                    with pytest.raises(RuntimeError, match="Delete existing CUDA graphs"):
                        helper_for_model().create_cudagraphs()
                pointers = {g: g._unsharded_model_weight.local_buffer.data_ptr() for g in private}

            with torch.profiler.profile() if graphs else nullcontext() as profiler:
                history.append(_train_moe_step(model, optimizer, batches[1]))
            if profiler is not None:
                assert sum(e.name == "cudaGraphLaunch" for e in profiler.events()) == 4 * len(
                    layers
                )
                assert all(not g._unshard_events for g in private)
                assert all(
                    g._unsharded_model_weight.local_buffer.data_ptr() == ptr
                    for g, ptr in pointers.items()
                )

            if zero3:
                model.eval()
                with torch.no_grad():
                    history.extend(_forward_loss(model, batches[2][0]).cpu() for _ in range(2))
                if graphs:
                    assert (
                        len(layers) == 3 and not layers[0].is_moe_layer and layers[2].is_moe_layer
                    )
                    slot_refs = []
                    if process_groups.dp.size() >= 2:
                        first, second, third = (layer._cuda_graph_weight_slot for layer in layers)
                        assert first is third and first is not None and second is not None
                        assert first is not second
                        del first, second, third
                        slot_refs = [
                            ref(plane.local_buffer.untyped_storage())
                            for layer in layers
                            for group in layer.parameter_groups
                            for plane in group.gathered_weight_planes()
                        ]
                        assert len({storage() for storage in slot_refs}) == 2
                    helper.delete_cuda_graphs()
                    helper = None
                    assert all(
                        not layer.te_cuda_graphs and layer._cuda_graph_weight_slot is None
                        for layer in layers
                    )
                    assert all(g._unsharded_model_weight is buf for g, buf in private.items())
                    assert all(
                        buf.is_alias_of(g.model_weight) or not buf.is_allocated
                        for g, buf in private.items()
                    )
                    assert all(storage() is None for storage in slot_refs)

            history.append(_train_moe_step(model, optimizer, batches[2]))
            if zero3:
                if graphs:
                    helper = helper_for_model()
                    helper.create_cudagraphs()
                    assert helper.graphs_created()
                history.append(_train_moe_step(model, optimizer, batches[3]))
            return history
        finally:
            if helper is not None and helper.graphs_created():
                helper.delete_cuda_graphs()

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_partial_capture_rollback(process_groups):
    """A caller hook rejected by TE must leave the FSDP module and buffers intact."""
    model, optimizer = _build_moe_model(
        _moe_config(), process_groups, False, list(PARTIAL_SCOPES), "optim_grads_params", True
    )
    helper = TECudaGraphHelper([model], model.config, 16, 1, [optimizer], process_groups)
    layers = helper.flattened_callables
    private = {g: g._unsharded_model_weight for layer in layers for g in layer.parameter_groups}
    hook_names = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
    with layers[0].register_forward_pre_hook(lambda *_: None) as handle:
        hooks = [{name: dict(getattr(layer, name)) for name in hook_names} for layer in layers]
        with pytest.raises((AssertionError, RuntimeError), match="Modules must not have hooks"):
            helper.create_cudagraphs()
        assert not (cuda_graphs.is_graph_capturing() or te_graph.is_graph_capturing())
        assert not helper.graphs_created()
        assert handle.id in layers[0]._forward_pre_hooks
        for layer, original in zip(layers, hooks, strict=True):
            assert all(getattr(layer, name) == original[name] for name in hook_names)
            assert layer._cuda_graph_weight_slot is None and not layer.te_cuda_graphs
            for group in layer.parameter_groups:
                assert not group._retain_unsharded_storage
                assert group._unsharded_model_weight is private[group]
