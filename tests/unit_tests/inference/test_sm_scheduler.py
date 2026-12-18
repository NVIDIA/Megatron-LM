# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for the co-resident SM scheduler, which picks the SMs each prefill round uses."""

import pytest

from megatron.core.inference.coresident.sm_scheduler import RoundTimeModel, SmScheduler, SmState

TOTAL = 152


def state(now=0.0, decode=64, round_tokens=500):
    return SmState(
        now=now,
        decode_requests=decode,
        round_tokens=round_tokens,
        queued_tokens=0,
        round_requests=1,
    )


def test_round_time_model_fits_a_fixed_cost_per_round():
    model = RoundTimeModel()
    # 20 ms per round plus 1 ms per token per SM.
    model.observe(80, tokens=800, seconds=0.03)
    model.observe(80, tokens=8000, seconds=0.12)
    cost, per_token = model.model()
    assert (cost, per_token) == (pytest.approx(0.02), pytest.approx(0.001))
    assert model.seconds(112, 2000) < model.seconds(80, 2000)


def test_whole_gpu_without_decode_requests():
    scheduler = SmScheduler(TOTAL, [40, 72, TOTAL])
    assert scheduler.decide(state(decode=0)) == TOTAL
    assert scheduler.decide(state(round_tokens=0)) == TOTAL


def test_surveys_every_share_then_picks_the_cheapest_rate():
    levels = [16, 40, 72, 144, TOTAL]
    # Per share: fixed round seconds, round seconds per 2000 tokens, and the decode step
    # time while a round runs.
    measured = {
        144: (0.010, 0.005, 0.0076),
        72: (0.012, 0.010, 0.0072),
        40: (0.015, 0.018, 0.0069),
        16: (0.040, 0.045, 0.00695),
    }

    def run(scheduler, rounds, tokens):
        chosen, now = [], 0.0
        for _ in range(rounds):
            now += 0.05
            level = scheduler.decide(state(now=now, round_tokens=tokens))
            chosen.append(level)
            fixed, per_token, step = measured[level]
            for _ in range(6):
                scheduler.observe_decode_step(64, step, level)
            scheduler.observe_round(level, tokens, fixed + per_token * tokens / 2000)
        return chosen

    # Light prompt load (500 tokens per 50 ms): after trying each share for a block, largest
    # first, 40 SMs is cheapest. Slower decode steps dominate the cost, and 16 SMs does not
    # speed up decode but makes rounds slow.
    chosen = run(SmScheduler(TOTAL, levels, block=2, period=8), 11, 500)
    assert chosen[:8] == [144, 144, 72, 72, 40, 40, 16, 16]
    assert chosen[8] == 40
    # Heavy prompt load (2000 tokens per 50 ms): small shares cannot keep up, so queueing
    # makes a larger share cheaper.
    assert run(SmScheduler(TOTAL, levels, block=2, period=8), 11, 2000)[8] > 40
