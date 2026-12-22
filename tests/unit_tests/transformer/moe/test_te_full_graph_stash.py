# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Full-iteration replay of TE MoE checkpoints using GPU and pinned activation pages."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core import config
from megatron.core.activation_policy.recompute.recompute import checkpointed_forward
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, StaticBufferLoader
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import initialize_rng_tracker
from megatron.core.transformer.moe.paged_stash import (
    PagedStashManager,
    check_paged_stash_host_spill,
    check_paged_stash_overflow,
    paged_stash_init_chunk_handler,
    paged_stash_reset,
)
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.moe.test_paged_stashing import MoEModelTestContainer
from tests.unit_tests.transformer.moe.test_te_fused_moe_op import _assert_relative_error


def _page_state(manager):
    """Every borrowed GPU and pinned page must be returned by backward."""
    assert not check_paged_stash_overflow().item()
    assert manager.current_schedule_index == len(manager._pp_schedule)
    assert not any(manager.paged_tensors_to_reload.values())
    pools = [pool for sizes in manager.stash_buffers.values() for pool in sizes.values()]
    assert pools
    for pool in pools:
        torch.testing.assert_close(
            pool.free_list_tail - pool.free_list_head, pool.free_list_capacity
        )
    heads = torch.stack([pool.free_list_head for pool in pools]).cpu()
    assert bool(heads[:, 1].sum()) == check_paged_stash_host_spill().item()
    return heads


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "policy,spill,forwards",
    [
        ("none", False, 4),
        ("none", True, 4),
        ("selective", False, 8),
        ("uniform1", False, 8),
        ("uniform2", True, 8),
        ("block2", True, 6),
    ],
    ids=["gpu", "spill", "selective", "uniform1", "uniform2-spill", "block2-spill"],
)
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_te_full_graph_stash(policy, spill, forwards, precision, monkeypatch):
    """Compare two changing inputs against eager execution with the same checkpoint policy."""
    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    FusedMoE = pytest.importorskip("transformer_engine.pytorch.ops.fused.moe_overlap").FusedMoE
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    if not FusedMoE.is_supported():
        pytest.skip("requires TE EP overlap kernels")
    monkeypatch.setattr(config, "ENABLE_EXPERIMENTAL", True)
    monkeypatch.setattr(PagedStashManager, "STASH_MGR", None)
    monkeypatch.setattr(StaticBufferLoader, "static_buffers", {"training": [], "validation": []})
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    settings = {}
    if policy == "selective":
        settings = dict(recompute_granularity="selective", recompute_modules=["moe"])
    elif policy != "none":
        settings = dict(
            recompute_granularity="full",
            recompute_method=policy[:-1],
            recompute_num_layers=int(policy[-1]),
        )

    try:
        model = MoEModelTestContainer(
            cuda_graph_impl="full_iteration",
            cuda_graph_warmup_steps=3,
            hidden_dropout=0.0,
            use_te_rng_tracker=True,
            **settings,
            tp_size=1,
            ep_size=2,
            pp_size=1,
            num_layers=4,
            num_moe_experts=4,
            hidden_size=512,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            test_dtype=torch.bfloat16,
            bf16=True,
            fp8="e4m3" if precision == "mxfp8" else None,
            fp8_param=precision == "mxfp8",
            moe_megakernel_backend="te",
            moe_single_grouped_weight=True,
            moe_grouped_gemm=True,
            moe_mlp_glu_interleave_size=32,
            moe_router_padding_for_fp8=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            moe_dispatch_fwd_dtype=precision,
            moe_combine_bwd_dtype=precision,
            moe_paged_stash=True,
            moe_expert_rank_capacity_factor=4.0,
            moe_paged_stash_buffer_size_factor_cuda=0.125 if spill else 4.0,
            moe_paged_stash_buffer_size_factor_cpu=4.0 if spill else 0.0,
        )
        # The production block chunker passes attention kwargs. These layers are MoE only.
        block = SimpleNamespace(
            config=model.config,
            num_layers_per_pipeline_rank=len(model.moe_layers),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            layers=[lambda x, layer=layer, **_: layer(x)[0] for layer in model.moe_layers],
        )
        calls = []
        for layer in model.moe_layers:
            layer.megakernel_experts.register_forward_hook(
                lambda *_: calls.append(torch.cuda.is_current_stream_capturing())
            )

        def step(*, data_iterator, **_):
            model.zero_grad()
            paged_stash_reset(config=model.config)
            paged_stash_init_chunk_handler(1, 0)
            x = next(data_iterator[0])["x"].detach().requires_grad_()
            with get_fp8_context(model.config):
                if model.config.recompute_granularity == "full":
                    y = checkpointed_forward(block, x, None, None, None, None, None, None, False)
                else:
                    y = x
                    for layer in model.moe_layers:
                        y, _ = layer(y)
            result = {"output": y.detach().clone()}
            y.backward(torch.ones_like(y))
            result["dinput"] = x.grad.detach().clone()
            for idx, layer in enumerate(model.moe_layers):
                for name, param in layer.named_parameters():
                    if param.requires_grad:
                        assert param.grad is not None, (idx, name)
                        result[f"{idx}.{name}"] = param.grad.detach().clone()
            return result

        wrapper = FullCudaGraphWrapper(step, model.config.cuda_graph_warmup_steps)
        manager = PagedStashManager.get_instance()
        inputs = [torch.randn(512, 1, 512, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        expected, heads = {}, {}
        # Three warmup steps, one capture, then two graph replays without Python hooks.
        for index, batch in enumerate((0, 1, 0, 1, 0, 1)):
            calls.clear()
            result = wrapper(
                model=model,
                data_iterator=iter([{"x": inputs[batch]}]),
                num_microbatches=1,
                seq_length=512,
                forward_only=False,
            )
            assert calls == (
                [False] * forwards if index < 3 else [True] * forwards if index == 3 else []
            )
            if index == 0:
                assert manager.status == "capture" and manager.max_tokens_across_vp_stages
                for layer in model.moe_layers:
                    assert any(
                        isinstance(op, FusedMoE)
                        for group in layer.megakernel_experts._mega_op[0]._module_groups
                        for op, _ in group._forward_ops
                    )
            else:
                assert manager.status == "captured"
                pages = _page_state(manager)
                assert bool(pages[:, 1].sum()) == spill
                # A one-layer checkpoint goes straight into backward, so it has no stash window.
                assert bool(pages.sum()) == (policy not in ("selective", "uniform1"))
                if batch not in heads:
                    heads[batch] = pages
                else:
                    torch.testing.assert_close(pages, heads[batch])
            if index >= 3:
                assert FullCudaGraphWrapper.cuda_graph["training"] is not None
            if batch not in expected:
                expected[batch] = result
            else:
                assert result.keys() == expected[batch].keys()
                for name, value in result.items():
                    _assert_relative_error(value, expected[batch][name], 0.02, name)
    finally:
        FullCudaGraphWrapper.reset_cuda_graph()
        ep.ep_finalize()
        Utils.destroy_model_parallel()
