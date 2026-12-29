# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Numerical parity between split-head GLM rings and the serial two-pass model."""

import os
import sys
import traceback
from collections import Counter
from contextlib import ExitStack, contextmanager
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
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.loop.glm_dsa import loop_hybrid_glm_dsa_stack_spec
from megatron.core.transformer.loop.ring_mtp import pack_mtp_prefix, unpack_mtp_prefix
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

DEPTHS = 7
BATCH = 8
# Physical chunks are in VPP-major order. Each D- block has two sublayers.
CHUNKS = {4: [6, 8, 8, 4, 8, 8, 8, 4, 8, 12, 4, 0], 7: [6] + [4] * 18 + [0, 0]}


def config_for(stages, split_depth=0):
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
            loop_ring_shifted_heads=stages == 7,
            loop_ring_split_heads=stages == 4,
            pipeline_model_parallel_size=stages,
            virtual_pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float32,
            loop_ring_mtp_split_depth=split_depth,
            overlap_p2p_comm=not split_depth,
            batch_p2p_comm=bool(split_depth),
            microbatch_group_size_per_vp_stage=BATCH,
            loop_ring_recompute_plan="/".join(["CCCC"] * stages),
        )
    return _config(True, True, num_layers=156, prelude=52, coda=48, **options)


@contextmanager
def parallel(stages, split_depth=0):
    config = config_for(stages, split_depth)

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
    except BaseException:
        # NCCL peers can still be blocked in P2P. Print on the failing rank
        # before group teardown tries to synchronize all the peers.
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        Utils.destroy_model_parallel()


def build(config, stages, core_counts=None):
    counts = CHUNKS[stages] if stages > 1 else [78]
    if getattr(config, "loop_ring_mtp_split_depth", 0):
        counts = [*counts[:8], 9, 9, 6, 0]
    if core_counts:
        counts = [*counts[:4], *core_counts, *counts[8:]]
    chunks = ["D-" * n for n in counts]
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


def forward_step(data, wrapped, *, packets=None):
    model = get_attr_wrapped_model(wrapped, "decoder", return_model_obj=True)
    batch = next(data) if model.pre_process or model.mtp_process or model.post_process else None
    idx, rows = batch if batch is not None else (None, None)
    tokens = rows[:, :-1].contiguous() if rows is not None else None
    pos = torch.arange(SEQUENCE, device="cuda")[None] if rows is not None else None
    labels = rows[:, 1:].contiguous() if rows is not None else None
    mask = torch.ones_like(labels, dtype=torch.float32) if labels is not None else None

    # Observe the forwarded tensors before the pipeline frees their storage. Recording
    # the actual receipt catches wrong shapes, draft order and microbatch attribution.
    def capture_adjoint(grad):
        packets["adjoint"].append((idx, grad.detach().cpu()))

    with ExitStack() as hooks:
        if packets is not None and model.mtp_process:

            def capture_norm(_module, _args, value):
                packets["norm"].append((idx, value.detach().cpu()))

            def capture_drafts(_module, _args, value):
                packets["drafts"].append((idx, value.detach().cpu()))
                if not model.post_process:
                    value.register_hook(capture_adjoint)

            if model.decoder.post_process:
                hooks.enter_context(model.decoder.final_norm.register_forward_hook(capture_norm))
            hooks.enter_context(model.mtp.register_forward_hook(capture_drafts))
        if (
            packets is not None
            and model.post_process
            and (not model.mtp_process or getattr(model.config, "loop_ring_mtp_split_depth", 0))
        ):
            received = model.decoder.input_tensor
            packets["received"].append((idx, received.detach().cpu()))
            received.register_hook(capture_adjoint)
        output = wrapped(tokens, pos, None, labels=labels, loss_mask=mask)

    def loss(out):
        return out.sum(), mask.sum().int(), (idx, out.detach().cpu())

    return output, loss


def step(models, rows, is_ring, *, packets=None):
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
            forward_step_func=partial(forward_step, packets=packets),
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


def check_cp_prefix_adjoint(group):
    """Shard CP-global KV across PP lanes and verify its two real NCCL adjoints."""
    rows, hidden, width = 8, 16, 4
    local_key = (
        (torch.arange(rows * width, dtype=torch.float32, device="cuda") + group.rank() * 48)
        .view(rows, 1, 1, width)
        .requires_grad_()
    )
    canonical = gather_from_sequence_parallel_region(local_key, group=group)
    states = [torch.randn(rows, 1, hidden, device="cuda") for _ in range(4)]
    output = pack_mtp_prefix(states, canonical, group)
    incoming = output.detach().requires_grad_()
    received_states, received_key = unpack_mtp_prefix(incoming, 3, hidden, width, group)
    for before, after in zip(states, received_states, strict=True):
        torch.testing.assert_close(after, before, atol=0, rtol=0)
    torch.testing.assert_close(received_key, canonical, atol=0, rtol=0)
    multiplier = group.rank() + 1
    (received_key.square().sum() * multiplier).backward()
    output.backward(incoming.grad)
    expected = 2 * local_key.detach() * sum(range(1, group.size() + 1))
    torch.testing.assert_close(local_key.grad, expected, atol=0, rtol=0)


def match_serial(stages, *, check_packets=False, split_depth=0, core_counts=None):
    rows = torch.randint(VOCAB, (BATCH, SEQUENCE + 1), generator=torch.Generator().manual_seed(734))
    # Identical inputs on the serial DP replicas make their averaged gradients
    # the reference for a single DP replica running the same global batch in PP.
    serial_packets = {"norm": [], "drafts": []} if check_packets else None
    ring_packets = (
        {"norm": [], "drafts": [], "received": [], "adjoint": []} if check_packets else None
    )
    with parallel(1) as cfg:
        if split_depth:
            check_cp_prefix_adjoint(dist.group.WORLD)
        rows = rows.cuda()
        batches = [(i, rows[i : i + 1]) for i in range(BATCH)]
        reference = build(cfg, 1)[0][0]
        state = reference.state_dict()
        target_lm, target_mtp = step([reference], batches, False, packets=serial_packets)
        gradients = {n: p.main_grad.clone() for n, p in reference.named_parameters()}
    target_lm = dict(target_lm)
    assert set(target_lm) == set(range(BATCH)) and target_mtp.min() > 0

    with parallel(stages, split_depth) as cfg:
        rank = ps.get_pipeline_model_parallel_rank()
        if core_counts:
            # Two microbatch groups exercise native interleaving of core and coda packets.
            cfg.microbatch_group_size_per_vp_stage = stages
        models, offsets = build(cfg, stages, core_counts)
        for model, offset in zip(models, offsets):
            model.load_state_dict(
                {n: state[_global_name(n, offset)] for n in model.state_dict()}, strict=True
            )
        assert [i for i, model in enumerate(models) if model.mtp_process] == (
            [2] if rank == stages - 2 or (split_depth and rank == stages - 1) else []
        )
        assert [i for i, model in enumerate(models) if model.post_process] == (
            [2] if rank == stages - 1 else []
        )
        reports, mtp = step(models, batches, True, packets=ring_packets)
        lm = [pair for group in _gather_objects(reports) for pair in group]
        names = [
            (_global_name(n, o), p.main_grad)
            for m, o in zip(models, offsets)
            for n, p in m.named_parameters()
        ]
        holders = Counter(n for group in _gather_objects([n for n, _ in names]) for n in group)
        adjoints = _gather_objects(ring_packets["adjoint"]) if check_packets else None
        failures = []
        try:
            if check_packets and split_depth:
                producer, consumer = rank == stages - 2, rank == stages - 1
                assert bool(reports) == consumer
                assert [i for i, _ in ring_packets["norm"]] == (
                    list(range(BATCH)) if producer else []
                )
                assert [i for i, _ in ring_packets["drafts"]] == (
                    list(range(BATCH)) if producer or consumer else []
                )
                assert [i for i, _ in ring_packets["received"]] == (
                    list(range(BATCH)) if consumer else []
                )
                targets = dict(serial_packets["drafts"])
                for idx, value in ring_packets["drafts"] + ring_packets["received"]:
                    if value.size(0) == SEQUENCE:
                        states = value[..., : (1 + split_depth) * cfg.hidden_size]
                        value = torch.cat(states.split(cfg.hidden_size, dim=-1), dim=0)
                        target = targets[idx][: (1 + split_depth) * SEQUENCE]
                    else:
                        assert value.size(0) == SEQUENCE * (1 + DEPTHS)
                        target = targets[idx]
                    torch.testing.assert_close(value, target, rtol=1e-5, atol=1e-5)
                sent, received = map(dict, adjoints[-2:])
                assert sorted(sent) == sorted(received) == list(range(BATCH))
                for idx, grad in sent.items():
                    width = cfg.kv_lora_rank + cfg.qk_pos_emb_head_dim
                    parts = grad.split([cfg.hidden_size] * (split_depth + 1) + [width], dim=-1)
                    assert all(part.abs().max() > 0 for part in parts)
                    torch.testing.assert_close(grad, received[idx], rtol=0, atol=0)
            elif check_packets:
                assert bool(reports) == (rank == stages - 1)
                producer = rank == stages - 2
                for name in ("norm", "drafts", "received"):
                    active = producer if name != "received" else rank == stages - 1
                    assert [i for i, _ in ring_packets[name]] == (
                        list(range(BATCH)) if active else []
                    )
                # The MTP packet consists of the normalized trunk and seven drafts.
                assert [i for i, _ in serial_packets["norm"]] == list(range(BATCH))
                assert [i for i, _ in serial_packets["drafts"]] == list(range(BATCH))
                for (_, norm), (_, packet) in zip(serial_packets["norm"], serial_packets["drafts"]):
                    assert norm.shape == (SEQUENCE, 1, cfg.hidden_size)
                    assert packet.shape == (SEQUENCE * (DEPTHS + 1), 1, cfg.hidden_size)
                    torch.testing.assert_close(packet[:SEQUENCE], norm, rtol=0, atol=0)
                sent, received = adjoints[-2:]
                assert all(not records for records in adjoints[:-2])
                for records in (sent, received):
                    assert sorted(i for i, _ in records) == list(range(BATCH))
                received_by_idx = dict(received)
                for idx, grad in sent:
                    assert grad.shape == (SEQUENCE * (DEPTHS + 1), 1, cfg.hidden_size)
                    assert grad.view(DEPTHS + 1, -1).abs().amax(dim=1).min() > 0
                    torch.testing.assert_close(grad, received_by_idx[idx], rtol=0, atol=0)
                for name in ("norm", "drafts", "received"):
                    records = ring_packets[name]
                    targets = dict(serial_packets["drafts" if name == "received" else name])
                    for idx, value in records:
                        torch.testing.assert_close(value, targets[idx], rtol=1e-5, atol=1e-5)
            expected_holders = Counter({n: 1 for n in gradients})
            expected_holders["embedding.word_embeddings.weight"] = 3 if split_depth else 2
            if split_depth:
                expected_holders.update(n for n in gradients if n.startswith("mtp."))
            assert holders == expected_holders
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


@pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "7", reason="requires seven CUDA ranks"
)
def test_shifted_pp7_matches_serial_two_pass(full_precision_gemms):
    match_serial(7)


@pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "4", reason="requires four CUDA ranks"
)
def test_pp4_split_heads_matches_serial_two_pass(full_precision_gemms):
    match_serial(4, check_packets=True)


@pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "4", reason="requires four CUDA ranks"
)
def test_pp4_async_mtp_matches_serial_two_pass(full_precision_gemms):
    match_serial(4, check_packets=True, split_depth=3)


def check_split_core(monkeypatch, widths, core_sources):
    from megatron.core.transformer.forward_replay import in_forward_replay
    from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
    from megatron.core.transformer.loop.ring_selector_p2p import SelectorLink

    sends, receives, bank_reads = Counter(), Counter(), Counter()
    publish, consume, read = SelectorLink.publish, SelectorLink.consume, CrossLoopPass.read

    def record_send(link, *args, **kwargs):
        assert not in_forward_replay()
        sends[link.ends.role, link.ends.outgoing] += 1
        return publish(link, *args, **kwargs)

    def record_receive(link):
        assert not in_forward_replay()
        receives[link.ends.role, link.ends.incoming] += 1
        return consume(link)

    def record_read(scope, module, name):
        result = read(scope, module, name)
        if (
            name == "dsa_topk"
            and ps.get_pipeline_model_parallel_world_size() == 4
            and not in_forward_replay()
        ):
            assert not scope.is_source
            bank_reads[module.layer_number] += 1
        return result

    monkeypatch.setattr(SelectorLink, "publish", record_send)
    monkeypatch.setattr(SelectorLink, "consume", record_receive)
    monkeypatch.setattr(CrossLoopPass, "read", record_read)
    match_serial(4, check_packets=True, split_depth=3, core_counts=widths)
    rank = int(os.environ["RANK"])
    # Each entry is an adjacent rank pair. On the last edge the coda message
    # carries the MTP selector, which has no ordinary coda producer ordinal.
    edges = [{("coda", 63): BATCH}, {("coda", 71): BATCH}, {("coda", None): BATCH}]
    for edge, source in zip(edges, core_sources, strict=True):
        if source is not None:
            edge["core", source] = BATCH
    assert sends == (edges[rank] if rank < 3 else {})
    assert receives == (edges[rank - 1] if rank else {})
    first = 27 + sum(widths[:rank])
    assert bank_reads == {layer: BATCH for layer in range(first, first + widths[rank])}


@pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "4", reason="requires four CUDA ranks"
)
def test_pp4_core_6868_matches_serial_two_pass(full_precision_gemms, monkeypatch):
    check_split_core(monkeypatch, (6, 8, 6, 8), (31, 39, None))


@pytest.mark.skipif(
    not CUDA or os.environ.get("WORLD_SIZE") != "4", reason="requires four CUDA ranks"
)
def test_pp4_core_7777_matches_serial_two_pass(full_precision_gemms, monkeypatch):
    check_split_core(monkeypatch, (7, 7, 7, 7), (31, 39, 47))
