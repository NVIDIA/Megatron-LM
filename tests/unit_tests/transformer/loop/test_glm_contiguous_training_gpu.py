# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Two updates of native PP4, compared with a differentiable two-visit serial model."""

import os
from contextlib import contextmanager
from copy import deepcopy
from functools import partial

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.loop.glm_dsa import loop_hybrid_glm_dsa_stack_spec
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper, get_mtp_ranks
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.loop.hybrid_loop_utils import VOCAB
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_model_gpu import SEQUENCE, _config
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_ring_pp_gpu import (
    _gather_objects,
    _global_name,
)
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_shifted_heads_gpu import forward_step
from tests.unit_tests.transformer.loop.test_loop_attn_res_dsv4_gpu import full_precision_gemms


@contextmanager
def model_at(pp, recompute):
    # Six prelude blocks give the first core selector the same phase as block 27 at scale.
    pattern = "D-" * 3 + "DE" * 19 + "/DE" * 7
    opts = dict(
        num_layers=44,
        prelude=12,
        coda=16,
        mtp_num_layers=7,
        num_moe_experts=2,
        moe_router_topk=2,
        moe_ffn_hidden_size=128,
        moe_aux_loss_coeff=0.0,
        mtp_loss_scaling_factor=0.1,
        mtp_use_repeated_layer=True,
        mtp_repeated_layer_shared_components=["latent_kv", "sparse_attention_index"],
        mtp_loss_type="e2e_tv",
        mtp_detach_heads=True,
        mtp_recompute_tv_heads=True,
        mtp_tv_head_chunk_size=16,
        is_hybrid_model=True,
        deallocate_pipeline_outputs=True,
    )
    if pp == 4:
        opts.update(
            loop_schedule="contiguous",
            pipeline_model_parallel_size=4,
            pipeline_dtype=torch.float32,
            loop_contiguous_coda_prefix_blocks=4,
            loop_contiguous_recompute_blocks=recompute,
            batch_p2p_comm=True,
            overlap_p2p_comm=False,
        )
    cfg = _config(True, False, **opts)
    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=pp,
        get_embedding_ranks=lambda ranks: sorted({ranks[0], *get_mtp_ranks(ranks, cfg)}),
    )
    try:
        torch.manual_seed(346)
        model_parallel_cuda_manual_seed(346)
        stage = ps.get_pipeline_model_parallel_rank()
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=loop_hybrid_glm_dsa_stack_spec(cfg),
            hybrid_layer_pattern=pattern,
            vocab_size=VOCAB,
            max_sequence_length=SEQUENCE,
            position_embedding_type="rope",
            pre_process=(stage == 0),
            post_process=(stage == pp - 1),
        ).cuda()
        yield cfg, stage, model
    finally:
        Utils.destroy_model_parallel()


def train_updates(config, model, rows, stage, pp, reference=None):
    from megatron.core.transformer.loop.core_replica import CorePipelineReplica

    offset = (0, 12, 12, 36)[stage] if pp == 4 else 0
    if pp == 4:
        initial = reference["initial"]
        model.load_state_dict({n: initial[_global_name(n, offset)] for n in model.state_dict()})
        model.decoder.loop_core_replica = None
        if stage in (1, 2):
            model.decoder.loop_core_replica = CorePipelineReplica(
                model.decoder.loop_shared_core_layers,
                ps.get_pipeline_model_parallel_group(),
                grad_reduce_in_fp32=True,
            )
        if stage == 2:
            # A correct owner transfer must repair the mirror on update zero, too.
            with torch.no_grad():
                for sublayer in model.decoder.loop_shared_core_layers:
                    for param in sublayer.parameters():
                        param.add_(0.0125)
    snapshot = {"initial": {}, "updates": []}
    if pp == 1:
        snapshot["initial"] = {
            key: (
                value.detach().cpu().clone() if isinstance(value, torch.Tensor) else deepcopy(value)
            )
            for key, value in model.state_dict().items()
        }
    config.finalize_model_grads_func = finalize_model_grads
    ddp = DistributedDataParallel(
        config, DistributedDataParallelConfig(grad_reduce_in_fp32=True), model
    )
    params = {
        n: p for n, p in model.named_parameters() if not getattr(p, "loop_core_replica", False)
    }
    if pp == 4 and stage == 2:
        assert any(getattr(p, "loop_core_replica", False) for p in model.parameters())
    for batch in rows:
        ddp.zero_grad_buffer()
        MTPLossLoggingHelper.tracker = {}
        batches = [(i, row.view(1, -1).cuda()) for i, row in enumerate(batch)]
        results = get_forward_backward_func()(
            forward_step_func=partial(forward_step, packets=None),
            data_iterator=iter(batches) if model.pre_process or model.post_process else None,
            model=[ddp],
            num_microbatches=len(batch),
            seq_length=SEQUENCE,
            micro_batch_size=1,
            forward_only=False,
        )
        grads = {
            _global_name(n, offset): p.main_grad.detach().cpu().clone() for n, p in params.items()
        }
        with torch.no_grad():
            for p in params.values():
                p.add_(p.main_grad, alpha=-0.005)
        snapshot["updates"].append((dict(results or []), grads))
    return snapshot


@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "4" or not torch.cuda.is_available(),
    reason="needs four CUDA ranks",
)
@pytest.mark.parametrize("recompute", [(0, 0, 0, 0), (2, 4, 4, 2)])
def test_two_updates(full_precision_gemms, recompute):
    rows = torch.randint(VOCAB, (2, 5, SEQUENCE + 1), generator=torch.Generator().manual_seed(283))
    with model_at(1, recompute) as (cfg, rank, model):
        serial = train_updates(cfg, model, rows, rank, 1)
    with model_at(4, recompute) as (cfg, rank, model):
        actual = train_updates(cfg, model, rows, rank, 4, reference=serial)
        for (losses, grads), (expected_losses, expected_grads) in zip(
            actual["updates"], serial["updates"]
        ):
            found = {n for names in _gather_objects(list(grads)) for n in names}
            assert found == set(expected_grads), sorted(set(expected_grads) ^ found)
            if rank == 3:
                assert losses.keys() == expected_losses.keys()
                for i, loss in losses.items():
                    torch.testing.assert_close(loss, expected_losses[i], atol=8e-5, rtol=2e-5)
            for name, grad in grads.items():
                torch.testing.assert_close(
                    grad,
                    expected_grads[name],
                    atol=8e-6,
                    rtol=2e-4,
                    msg=lambda err, n=name: f"{n}: {err}",
                )
