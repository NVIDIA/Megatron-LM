# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Connected MXFP8 GTP owner path: real GPT/MoE, DDP and Muon training."""

import gc
import sys
import traceback
from contextlib import ExitStack
from unittest.mock import patch

import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    _GTP_PARAMS,
    reset_gtp_state,
)
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8Harness


class _OwnerHarness(_FP8Harness):
    def _on_model_built(self, model_chunks, optimizer, args):
        self.model = model_chunks[0]
        self.optimizer = optimizer
        self.args = args
        self.step_norms = []
        original_optimizer_step = optimizer.step

        def record_norm(*args, **kwargs):
            result = original_optimizer_step(*args, **kwargs)
            self.step_norms.append(result[1])
            return result

        optimizer.step = record_norm
        if args.expert_gtp_storage_placement == 'whole_matrix':
            owners = [p for p in self.model.parameters() if hasattr(p, 'gtp_is_owner')]
            assert owners
            buffered = {
                id(p)
                for b in self.model.buffers + self.model.expert_parallel_buffers
                for p in b.params
            }
            for p in owners:
                assert id(p) not in buffered
                assert tuple(p.main_grad.shape) == tuple(p.shape)
                if not p.gtp_is_owner:
                    assert p.numel() == 0
                    assert not hasattr(p, 'main_param')
            for wrapper in optimizer.chained_optimizers:
                inner = wrapper.optimizer
                params = [p for group in inner.param_groups for p in group['params']]
                if params and all(getattr(p, 'gtp_is_owner', False) for p in params):
                    original_step = inner.step

                    def local_step(*args, _step=original_step, **kwargs):
                        with ExitStack() as stack:
                            for collective in (
                                'all_gather',
                                'all_gather_into_tensor',
                                'all_to_all_single',
                                'broadcast',
                                'reduce',
                                'reduce_scatter_tensor',
                                'all_reduce',
                            ):
                                stack.enter_context(
                                    patch.object(
                                        torch.distributed,
                                        collective,
                                        side_effect=AssertionError(
                                            'Owner Muon launched matrix communication'
                                        ),
                                    )
                                )
                            return _step(*args, **kwargs)

                    inner.step = local_step


def _case_kwargs(placement):
    return dict(
        num_layers=4,
        hybrid_layer_pattern='*E*E',
        spec=['megatron.core.models.hybrid.hybrid_layer_specs', 'hybrid_stack_spec'],
        hidden_size=256,
        num_attention_heads=8,
        ffn_hidden_size=256,
        padded_vocab_size=512,
        num_experts=4,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_single_grouped_weight=False,
        moe_router_topk=2,
        moe_router_load_balancing_type='none',
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type='alltoall',
        moe_router_padding_for_quantization=True,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        expert_tensor_parallel_num_weight_shards=2,
        tensor_parallel_num_weight_shards=4,
        expert_gtp_storage_placement=placement,
        use_distributed_optimizer=False,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        optimizer='muon',
        muon_tp_mode='layer_sharded',
        muon_split_qkv=False,
        muon_num_ns_steps=5,
        lr=1e-3,
        clip_grad=1.0,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        overlap_grad_reduce=True,
        overlap_param_gather=False,
        global_batch_size=4,
        untie_embeddings_and_output_weights=True,
    )


@torch.no_grad()
def _expert_state(harness, fields=('master', 'momentum')):
    """Gather logical masters and momentum for comparison, outside the training path."""
    momentum = {
        id(param): state['momentum_buffer']
        for wrapper in harness.optimizer.chained_optimizers
        for param, state in wrapper.optimizer.state.items()
        if 'momentum_buffer' in state
    }
    result = {}
    for name, param in harness.model.named_parameters():
        if not getattr(param, 'is_routed_expert', False):
            continue
        for field in fields:
            local = None
            if getattr(param, 'gtp_is_owner', True):
                local = (
                    param.main_grad
                    if field == 'gradient'
                    else param.main_param if field == 'master' else momentum[id(param.main_param)]
                )
            if getattr(param, 'gtp_storage_placement', None) == 'whole_matrix':
                full = torch.empty(param.gtp_matrix_shape, dtype=torch.float32, device=param.device)
                if local is not None:
                    full.copy_(local)
                torch.distributed.broadcast(full, src=param.gtp_owner_rank, group=param.group)
            else:
                full = torch.empty(
                    param._unsharded_shape_padded, dtype=torch.float32, device=param.device
                )
                torch.distributed.all_gather_into_tensor(
                    full, local.contiguous(), group=param.group
                )
                full = full[: param._unsharded_shape[0]]
            result[f'{name}.{field}'] = full.cpu()
    return result


def _cleanup(harness):
    if sys.exc_info()[0] is not None:
        traceback.print_exc()
    harness.teardown_method(None)
    harness.model = harness.optimizer = None
    reset_gtp_state()
    _GTP_PARAMS.clear()
    # Tickets retain parameters even after clear() drops their buffers. This helper
    # destroys the entire model; discard its cache as well before rebuilding it.
    gtp._GTP_CACHE = None
    gc.collect()
    torch.cuda.empty_cache()
