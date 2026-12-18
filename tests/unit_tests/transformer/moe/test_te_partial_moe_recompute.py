# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Whole-MoE checkpointing across TE partial CUDA graph boundaries."""

from dataclasses import replace

import pytest
import torch

from tests.unit_tests.transformer.moe.test_te_fused_moe_op import _assert_relative_error, te_config


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("preprocess", [False, True], ids=["router", "router-preprocess"])
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_te_partial_moe_recompute(preprocess, precision, monkeypatch):
    """Compare replay to eager training without checkpointing, including two in-flight slots."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.extensions.te_cuda_graphs import set_te_cuda_graph_current_microbatch
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.pipeline_parallel.schedules import (
        get_pp_rank_microbatches,
        get_schedule_table,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import (
        initialize_rng_tracker,
        model_parallel_cuda_manual_seed,
    )
    from megatron.core.transformer.cuda_graphs import (
        TECudaGraphHelper,
        convert_te_cuda_graph_schedule_table_to_order,
    )
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("requires a multiple of four CUDA ranks for PP2/EP2")
    if precision == "mxfp8" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 requires Blackwell or newer")
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    Utils.initialize_model_parallel(pipeline_model_parallel_size=2, expert_model_parallel_size=2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    helper = None
    try:
        with torch.cuda.stream(stream):
            model_parallel_cuda_manual_seed(1234)
            groups = ProcessGroupCollection.use_mpu_process_groups()
            init_num_microbatches_calculator(
                rank=Utils.rank,
                global_batch_size=2 * groups.dp.size(),
                micro_batch_size=1,
                data_parallel_size=groups.dp.size(),
                decrease_batch_size_if_needed=False,
            )
            scopes = ["attn", "moe_router"]
            if preprocess:
                scopes.append("moe_preprocess")
            config = te_config(
                num_layers=2,
                pipeline_model_parallel_size=2,
                pipeline_dtype=torch.bfloat16,
                cuda_graph_impl="transformer_engine",
                cuda_graph_modules=scopes,
                cuda_graph_warmup_steps=1,
                use_te_rng_tracker=True,
                recompute_granularity="selective",
                recompute_modules=["moe"],
                fp8="e4m3" if precision == "mxfp8" else None,
                fp8_recipe="mxfp8",
                fp8_param=precision == "mxfp8",
                gradient_accumulation_fusion=True,
                moe_dispatch_fwd_dtype=precision,
                moe_combine_bwd_dtype=precision,
                moe_mlp_glu_interleave_size=32,
                moe_use_grouped_tensor=True,
                moe_router_fusion=preprocess,
                moe_router_score_function="sigmoid",
                moe_router_enable_expert_bias=True,
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=1e-2,
                moe_shared_expert_intermediate_size=512 if preprocess else None,
            )

            def build(cfg):
                with get_fp8_context(cfg, is_init=True):
                    return GPTModel(
                        config=cfg,
                        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
                            num_experts=4, moe_grouped_gemm=True
                        ),
                        vocab_size=128,
                        max_sequence_length=32,
                        pre_process=False,
                        post_process=False,
                        pg_collection=groups,
                    ).cuda()

            module = build(config)
            eager = build(
                replace(
                    config,
                    cuda_graph_impl="none",
                    cuda_graph_modules=[],
                    recompute_granularity=None,
                    recompute_modules=[],
                )
            )
            eager.load_state_dict(module.state_dict())
            candidate, reference = [
                DistributedDataParallel(
                    m.config,
                    DistributedDataParallelConfig(),
                    m,
                    disable_bucketing=True,
                    pg_collection=groups,
                )
                for m in (module, eager)
            ]
            helper = TECudaGraphHelper([candidate], config, 32, 1, pg_collection=groups)
            _, _, warmup, _ = get_pp_rank_microbatches(
                2,
                1,
                config.microbatch_group_size_per_vp_stage,
                forward_only=False,
                p2p_communicator=helper.p2p_communicator,
            )
            order = convert_te_cuda_graph_schedule_table_to_order(
                warmup, 1, get_schedule_table(2, 1, config.microbatch_group_size_per_vp_stage)
            )

            def inputs():
                batches = []
                for mb in range(2):
                    hidden = torch.randn(32, 1, 512, device="cuda", dtype=torch.bfloat16)
                    mask = torch.zeros(1, 32, device="cuda", dtype=torch.bool)
                    mask[:, -(1 + 4 * mb) :] = True
                    batches.append((hidden, mask, torch.randn_like(hidden)))
                return batches

            def run(model, batches):
                model.zero_grad_buffer()
                model.module.set_is_first_microbatch()
                layer = model.module.decoder.layers[0]
                counts = layer.mlp.router.local_tokens_per_expert
                counts.zero_()
                pending, results = {}, {}
                fwd = bwd = 0
                for entry in order:
                    if entry > 0:
                        hidden, mask, _ = batches[fwd]
                        hidden = hidden.clone().requires_grad_()
                        set_te_cuda_graph_current_microbatch(model, fwd)
                        with get_fp8_context(model.config):
                            output, _ = layer(hidden, attention_mask=None, padding_mask=mask)
                        results[f"output_{fwd}"] = output.detach().clone()
                        pending[fwd] = hidden, output
                        fwd += 1
                    else:
                        hidden, output = pending.pop(bwd)
                        output.backward(batches[bwd][2])
                        results[f"dinput_{bwd}"] = hidden.grad.detach().clone()
                        bwd += 1
                assert fwd == bwd == 2
                # Only one grad-enabled route per microbatch may update expert bias.
                assert counts.sum().item() == (31 + 27) * config.moe_router_topk
                results.update(
                    (name, p.main_grad.detach().clone())
                    for name, p in layer.named_parameters()
                    if p.requires_grad
                )
                return counts.clone(), results

            torch.manual_seed(177 + Utils.rank)
            batches = inputs()
            run(reference, batches)
            run(candidate, batches)
            helper.create_cudagraphs()
            assert helper.graphs_created() and helper.num_microbatches == 2
            layer = module.decoder.layers[0]
            router_calls, graph_calls, dispatches = [], [], []
            replay = layer._te_cuda_graph_replay_graph

            def observe_replay(*args, **kwargs):
                graph_calls.append(True)
                return replay(*args, **kwargs)

            def observe_dispatch(op, args):
                _, indices, weights, _ = args
                dispatches.append(
                    (torch.is_grad_enabled(), indices.detach().clone(), weights.detach().clone())
                )

            monkeypatch.setattr(layer, "_te_cuda_graph_replay_graph", observe_replay)
            layer.mlp.router.register_forward_pre_hook(
                lambda *_: router_calls.append(torch.is_grad_enabled())
            )
            layer.mlp.megakernel_experts._mega_op[0].register_forward_pre_hook(observe_dispatch)
            for _ in range(2):
                batches = inputs()
                expected_counts, expected = run(reference, batches)
                router_calls.clear()
                graph_calls.clear()
                dispatches.clear()
                counts, actual = run(candidate, batches)
                # The graph includes attention. Only the eager replay runs Python router hooks.
                assert len(graph_calls) == 2
                assert router_calls == [True, True]
                forward = [item[1:] for item in dispatches if not item[0]]
                backward = [item[1:] for item in dispatches if item[0]]
                assert len(forward) == len(backward) == 2
                for (ids, weights), (replay_ids, replay_weights) in zip(forward, backward):
                    torch.testing.assert_close(replay_ids, ids, atol=0, rtol=0)
                    torch.testing.assert_close(replay_weights, weights, atol=0, rtol=0)
                torch.testing.assert_close(counts, expected_counts)
                assert actual.keys() == expected.keys()
                for name in actual:
                    _assert_relative_error(actual[name], expected[name], 0.02, name)
    finally:
        if helper is not None and helper.graphs_created():
            helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)
        ep.ep_finalize()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
