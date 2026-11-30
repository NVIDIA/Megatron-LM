# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Numerical parity between shifted PP7 with remote TV heads and the serial two-pass model."""

import os
from collections import Counter
from contextlib import contextmanager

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
from megatron.core.transformer.loop.ring_pp import LoopRingSchedule
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper, get_mtp_ranks
from megatron.core.utils import get_attr_wrapped_model
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.loop.hybrid_loop_utils import CUDA, VOCAB
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_model_gpu import SEQUENCE, _config
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_ring_pp_gpu import (
    _gather_objects,
    _global_name,
)
from tests.unit_tests.transformer.loop.test_loop_attn_res_dsv4_gpu import full_precision_gemms

pytestmark = pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "7", reason="requires seven CUDA ranks"
)
DEPTHS = 7
BATCH = 8
CHUNKS = [6] + [4] * 18 + [0, 0]


def config_for(stages):
    options = dict(
        mtp_num_layers=DEPTHS,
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
    if stages > 1:
        options.update(
            loop_schedule="ring",
            loop_ring_separate_edges=True,
            loop_ring_shifted_heads=True,
            pipeline_model_parallel_size=stages,
            virtual_pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float32,
            overlap_p2p_comm=True,
            batch_p2p_comm=False,
            microbatch_group_size_per_vp_stage=BATCH,
            loop_ring_recompute_plan="/".join(["CCCC"] * stages),
        )
    return _config(True, True, num_layers=156, prelude=52, coda=48, **options)


@contextmanager
def parallel(stages):
    config = config_for(stages)

    def embeddings(ranks):
        return sorted({ranks[0], *get_mtp_ranks(ranks, config)})

    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=stages,
        virtual_pipeline_model_parallel_size=3 if stages > 1 else None,
        get_embedding_ranks=embeddings,
    )
    torch.manual_seed(54)
    model_parallel_cuda_manual_seed(54)
    try:
        yield config
    finally:
        Utils.destroy_model_parallel()


def build(config, stages):
    chunks = ["D-" * n for n in CHUNKS]
    pattern = ("|" if stages > 1 else "").join(chunks) + "/DE" * DEPTHS
    models, offsets = [], []
    for view in range(3 if stages > 1 else 1):
        vp = view if stages > 1 else None
        model = HybridModel(
            config=config,
            hybrid_stack_spec=loop_hybrid_glm_dsa_stack_spec(config),
            hybrid_layer_pattern=pattern,
            vocab_size=VOCAB,
            max_sequence_length=SEQUENCE,
            position_embedding_type="rope",
            pre_process=ps.is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp),
            post_process=ps.is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp),
            vp_stage=vp,
        ).cuda()
        idx = view * stages + ps.get_pipeline_model_parallel_rank()
        if stages > 1:
            assert len(model.decoder.layers) == len(chunks[idx])
        offsets.append(sum(map(len, chunks[:idx])))
        models.append(model)
    return models, offsets


def forward_step(data, wrapped):
    model = get_attr_wrapped_model(wrapped, "decoder", return_model_obj=True)
    batch = next(data) if model.pre_process or model.mtp_process or model.post_process else None
    idx, rows = batch if batch is not None else (None, None)
    tokens = rows[:, :-1].contiguous() if rows is not None else None
    pos = torch.arange(SEQUENCE, device="cuda")[None] if rows is not None else None
    labels = rows[:, 1:].contiguous() if rows is not None else None
    mask = torch.ones_like(labels, dtype=torch.float32) if labels is not None else None
    output = wrapped(tokens, pos, None, labels=labels, loss_mask=mask)

    def loss(out):
        return out.sum(), mask.sum().int(), (idx, out.detach().cpu())

    return output, loss


def step(models, rows, is_ring):
    cfg = models[0].config
    cfg.finalize_model_grads_func = finalize_model_grads
    ddp = DistributedDataParallelConfig(grad_reduce_in_fp32=True, overlap_grad_reduce=False)
    wrapped = [
        DistributedDataParallel(cfg, ddp, model, disable_bucketing=i > 0)
        for i, model in enumerate(models)
    ]
    for model in wrapped:
        model.zero_grad_buffer()
    data = [
        iter(rows) if m.pre_process or m.mtp_process or m.post_process else None for m in models
    ]
    schedule = LoopRingSchedule() if is_ring else get_forward_backward_func()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MTPLossLoggingHelper, "tracker", {})
        reports = schedule(
            forward_step_func=forward_step,
            data_iterator=data if is_ring else data[0],
            model=wrapped,
            num_microbatches=len(rows),
            seq_length=SEQUENCE,
            micro_batch_size=1,
            forward_only=False,
        )
        mtp = torch.zeros(2 * DEPTHS, device="cuda")
        tracker = MTPLossLoggingHelper.tracker
        if "loss_sums" in tracker:
            mtp.copy_(torch.cat([tracker["loss_sums"], tracker["num_tokens"]]))
        if is_ring:
            dist.all_reduce(mtp)
            seen = schedule.last_step
            assert seen.rounds == (2, 2) and seen.prelude == seen.coda == seen.mtp == (1, 1)
    return reports or [], mtp


def test_shifted_pp7_matches_serial_two_pass(full_precision_gemms):
    rows = torch.randint(VOCAB, (BATCH, SEQUENCE + 1), generator=torch.Generator().manual_seed(734))
    # Each of the seven serial DP replicas sees the same eight examples, so its
    # averaged gradient equals the single DP replica's gradient in the PP7 run.
    with parallel(1) as cfg:
        rows = rows.cuda()
        batches = [(i, rows[i : i + 1]) for i in range(BATCH)]
        reference = build(cfg, 1)[0][0]
        state = reference.state_dict()
        target_lm, target_mtp = step([reference], batches, False)
        gradients = {n: p.main_grad.clone() for n, p in reference.named_parameters()}
    target_lm = dict(target_lm)
    assert set(target_lm) == set(range(BATCH)) and target_mtp.min() > 0

    with parallel(7) as cfg:
        rank = ps.get_pipeline_model_parallel_rank()
        models, offsets = build(cfg, 7)
        for model, offset in zip(models, offsets):
            model.load_state_dict(
                {n: state[_global_name(n, offset)] for n in model.state_dict()}, strict=True
            )
        assert [i for i, model in enumerate(models) if model.mtp_process] == (
            [2] if rank == 5 else []
        )
        assert [i for i, model in enumerate(models) if model.post_process] == (
            [2] if rank == 6 else []
        )
        reports, mtp = step(models, batches, True)
        lm = [pair for group in _gather_objects(reports) for pair in group]
        names = [
            (_global_name(n, o), p.main_grad)
            for m, o in zip(models, offsets)
            for n, p in m.named_parameters()
        ]
        holders = Counter(n for group in _gather_objects([n for n, _ in names]) for n in group)
        failures = []
        try:
            assert holders == Counter(
                {n: 2 if n == "embedding.word_embeddings.weight" else 1 for n in gradients}
            )
            assert sorted(i for i, _ in lm) == list(range(BATCH))
            for idx, loss in lm:
                torch.testing.assert_close(loss, target_lm[idx], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(mtp, target_mtp, rtol=1e-5, atol=1e-5)
            for n, g in names:
                torch.testing.assert_close(
                    g, gradients[n], rtol=1e-4, atol=2e-6, msg=lambda m, n=n: f"{n}: {m}"
                )
        except AssertionError as exc:
            failures.append(f"rank {rank}: {exc}")
        assert not any(_gather_objects(failures)), _gather_objects(failures)
