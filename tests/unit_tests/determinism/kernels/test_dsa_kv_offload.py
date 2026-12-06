# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bit-exact replay of the DSA K/V offload's Triton kernels (plan, gather, prefill union staging)
and of the token-sparse attention over their remapped slot table. Each replay starts from the same
hot-buffer state; the outputs, the miss list (as a set: requests append in atomic order), the hot
rows and the metadata must be byte-identical."""

import pytest
import torch

from megatron.core.inference.kv_offload import dsa_kv_offload_kernels  # noqa: F401
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer as fi
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded
from tests.unit_tests.inference.kv_offload.test_dsa_kv_offload_kernels import (
    TOPK,
    KernelRig,
    lengths_of,
)

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="needs SM100/SM103",
    ),
    pytest.mark.skipif(not fi.HAVE_FLASHINFER_DSA, reason="FlashInfer DSA kernels missing"),
]


def test_plan_gather_attention_replay():
    seeded()
    rig = KernelRig(hot_rows=[3 * TOPK, 3 * TOPK], max_misses=256)
    plan = rig.plan(lengths_of(rig, [4000, 3500, 3000, 2600]))
    warm = rig.select(plan)
    rig.offloaded(0, rig.queries(plan.decode_rows), warm, plan)  # some rows resident
    topk = rig.select(plan, warm, keep=0.5)
    q = rig.queries(plan.decode_rows)
    state = [t.clone() for t in (rig.tags[0], rig.last_use[0], rig.map[0], rig.steps)]
    key_rows, value_rows = rig.key_value_rows(0)

    def step(q, topk):
        for dst, src in zip((rig.tags[0], rig.last_use[0], rig.map[0], rig.steps), state):
            dst.copy_(src)
        out = rig.offloaded(0, q, topk, plan)
        hot = slice(rig.hot_base[0], rig.hot_base[0] + rig.hot_slots * rig.hot_rows[0])
        n = int(rig.miss_count[0])
        order = rig.miss_dst[:n].sort()
        return dict(
            out=out[plan.decode_lengths > 0],
            slots=rig.slot_tables[: plan.decode_rows].clone(),
            lengths=rig.lengths[: plan.decode_rows].clone(),
            # Requests append their misses in atomic order: compare the list as a set (by target).
            miss_dst=order.values,
            miss_src=rig.miss_src[:n][order.indices],
            tags=rig.tags[0].clone(),
            map=rig.map[0].clone(),
            hot_k=key_rows[hot].clone(),
            hot_v=value_rows[hot].clone(),
        )

    assert_replays_bit_exact(
        step, dict(q=q, topk=topk), backward=False, contention=True, what="DSA K/V offload decode"
    )


def test_prefill_union_staging_replay():
    seeded()
    rig = KernelRig()
    kv = [3000, 10, 4096, 700]
    _, pages_of = rig.plan_stage(kv, [0, 2, 3])
    pages = pages_of(1)
    unions = torch.zeros(3, 4096, dtype=torch.int32, device="cuda")
    sizes = []
    for i, b in enumerate((0, 2, 3)):
        pos = torch.arange(0, kv[b], 3, device="cuda")
        unions[i, : pos.numel()] = (pages[b, pos // 64].long() * 64 + pos % 64).to(torch.int32)
        sizes.append(pos.numel())
    sizes = torch.tensor(sizes, dtype=torch.int32, device="cuda")

    def stage(unions, sizes):
        rig.stage_key_rows.zero_()
        rig.stage_value_rows.zero_()
        rig.stage(1, unions, sizes)
        return dict(k=rig.stage_key_rows.clone(), v=rig.stage_value_rows.clone())

    assert_replays_bit_exact(
        stage,
        dict(unions=unions, sizes=sizes),
        backward=False,
        contention=True,
        what="DSA K/V offload staging",
    )
