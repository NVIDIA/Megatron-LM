# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared harness for GTP whole_matrix tests: real hybrid MoE, DDP and Muon training."""

import gc
import sys
import traceback
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    _GTP_PARAMS,
    reset_gtp_state,
)
from megatron.core.tensor_parallel.gtp_api import gtp_param_is_local_owner, is_gtp_row_sharded
from megatron.core.tensor_parallel.gtp_placements import WholeMatrixPlacement
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8Harness

_FORBIDDEN_COLLECTIVES = (
    "all_gather",
    "all_gather_into_tensor",
    "all_to_all_single",
    "broadcast",
    "reduce",
    "reduce_scatter_tensor",
    "all_reduce",
)


class _OwnerHarness(_FP8Harness):
    def _on_model_built(self, model_chunks, optimizer, args):
        self.model, self.optimizer, self.args, self.step_norms = (
            model_chunks[0],
            optimizer,
            args,
            [],
        )
        orig_step = optimizer.step
        optimizer.step = lambda *a, **kw: (
            (res := orig_step(*a, **kw)),
            self.step_norms.append(res[1]),
        )[0]
        if args.expert_gtp_storage_placement != "whole_matrix":
            return
        experts = [
            p
            for p in self.model.parameters()
            if isinstance(getattr(p, "gtp_placement", None), WholeMatrixPlacement)
        ]
        assert experts
        buffered = {
            id(p) for b in self.model.buffers + self.model.expert_parallel_buffers for p in b.params
        }
        optimized = {
            id(p)
            for w in optimizer.chained_optimizers
            for g in w.optimizer.param_groups
            for p in g["params"]
        }
        for p in experts:
            assert not p.needs_nccl_mem
            assert not getattr(p, "is_in_symm_pool", False)
            assert id(p) in buffered and tuple(p.main_grad.shape) == tuple(p.shape)
            if gtp_param_is_local_owner(p):
                assert tuple(p.shape) == tuple(p._unsharded_shape_padded)
            else:
                assert p.numel() == 0 and id(p) not in optimized
        for w in optimizer.chained_optimizers:
            inner = w.optimizer
            params = [p for g in inner.param_groups for p in g["params"]]
            if params and all(
                isinstance(getattr(p, "gtp_placement", None), WholeMatrixPlacement)
                and gtp_param_is_local_owner(p)
                for p in params
            ):
                orig_inner = inner.step

                def local_step(*a, _step=orig_inner, **kw):
                    with ExitStack() as stack:
                        for name in _FORBIDDEN_COLLECTIVES:
                            stack.enter_context(
                                patch.object(
                                    torch.distributed,
                                    name,
                                    side_effect=AssertionError("Owner Muon launched communication"),
                                )
                            )
                        return _step(*a, **kw)

                inner.step = local_step


def _case_kwargs(placement, expert_model_parallel_size=2, *, storage="mxfp8"):
    kwargs = dict(
        num_layers=4,
        hybrid_layer_pattern="*E*E",
        spec=["megatron.core.models.hybrid.hybrid_layer_specs", "hybrid_stack_spec"],
        hidden_size=256,
        num_attention_heads=8,
        ffn_hidden_size=256,
        padded_vocab_size=512,
        num_experts=4,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_single_grouped_weight=False,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_router_padding_for_quantization=True,
        expert_model_parallel_size=expert_model_parallel_size,
        expert_tensor_parallel_size=1,
        expert_tensor_parallel_num_weight_shards=2,
        tensor_parallel_num_weight_shards=4,
        expert_gtp_storage_placement=placement,
        optimizer="muon",
        muon_tp_mode="layer_sharded",
        muon_split_qkv=False,
        muon_num_ns_steps=5,
        lr=1e-3,
        clip_grad=0.0,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        overlap_grad_reduce=True,
        overlap_param_gather=False,
        global_batch_size=4,
        untie_embeddings_and_output_weights=True,
    )
    if storage == "bf16":
        kwargs.update(fp8=None, fp8_param_gather=False, moe_router_padding_for_quantization=False)
    return kwargs


def _optimizer_value(param, field, momentum):
    main = getattr(param, "main_param", None)
    value = None if main is None else main if field == "master" else momentum[id(main)]
    group = getattr(param, "gtp_replica_group", None)
    if group is None or group.size() == 1:
        return value
    holders = torch.tensor([float(value is not None)], device=param.device)
    full = torch.zeros(tuple(param.shape), dtype=torch.float32, device=param.device)
    if value is not None:
        full.copy_(value)
    torch.distributed.all_reduce(holders, group=group)
    torch.distributed.all_reduce(full, group=group)
    assert holders.item() == 1
    return full


@torch.no_grad()
def _expert_state(harness, fields=("master", "momentum")):
    """Gather logical masters/momentum/grads across layouts for comparison."""
    momentum = {
        id(p): s["momentum_buffer"]
        for w in harness.optimizer.chained_optimizers
        for p, s in w.optimizer.state.items()
        if "momentum_buffer" in s
    }
    result = {}
    for name, p in harness.model.named_parameters():
        if not getattr(p, "is_routed_expert", False):
            continue
        for field in fields:
            local = None
            if gtp_param_is_local_owner(p):
                local = p.main_grad if field == "gradient" else _optimizer_value(p, field, momentum)
            if not is_gtp_row_sharded(p):
                full = torch.empty(p._unsharded_shape_padded, dtype=torch.float32, device=p.device)
                if local is not None:
                    full.copy_(local)
                ranks = torch.distributed.get_process_group_ranks(p.group)
                owner = torch.tensor(
                    [ranks[p.group.rank()] if gtp_param_is_local_owner(p) else 0],
                    dtype=torch.int64,
                    device=p.device,
                )
                torch.distributed.all_reduce(owner, group=p.group)
                torch.distributed.broadcast(full, src=int(owner.item()), group=p.group)
            else:
                full = torch.empty(p._unsharded_shape_padded, dtype=torch.float32, device=p.device)
                torch.distributed.all_gather_into_tensor(
                    full, local.float().contiguous(), group=p.group
                )
                full = full[: p._unsharded_shape[0]]
            result[f"{name}.{field}"] = full.cpu()
    return result


@contextmanager
def _owner_harness():
    harness = _OwnerHarness()
    harness.setup_method(None)
    harness.seq_length, harness.micro_batch_size = 128, 1
    try:
        yield harness
    finally:
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
        harness.teardown_method(None)
        harness.model = harness.optimizer = None
        reset_gtp_state()
        _GTP_PARAMS.clear()
        gtp._GTP_CACHE = None
        gc.collect()
        torch.cuda.empty_cache()
