# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_step.py
# Source license: Apache-2.0.

"""CPU contracts for the DiffusionGemma Megatron forward step."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.gemma.diffusion_gemma import diffusion_gemma_step as step

pytestmark = pytest.mark.unit


class _Timer:
    def start(self):
        return None

    def stop(self):
        return None


class _Model:
    training = True

    def __init__(self, vocab_size=7):
        self.vocab_size = vocab_size
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append({"kwargs": kwargs, "grad_enabled": torch.is_grad_enabled()})
        batch, length = kwargs["decoder_input_ids"].shape
        logits = torch.full(
            (batch, length, self.vocab_size + 2), float(len(self.calls)), requires_grad=True
        )
        return SimpleNamespace(logits=logits, encoder_loss=torch.tensor(0.25))


def _batch():
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "position_ids": None,
        "pixel_values": torch.ones(2, 3, dtype=torch.float32),
        "image_position_ids": torch.zeros(2, 3, 2, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long),
        "canvas_ids": torch.tensor([[1, 2], [3, 4]]),
        "canvas_mask": torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
    }


def _run_config(**overrides):
    transformer = SimpleNamespace(
        sequence_parallel=overrides.pop("sequence_parallel", False),
        tensor_model_parallel_size=overrides.pop("tensor_model_parallel_size", 1),
        text_config=SimpleNamespace(vocab_size=7),
        params_dtype=torch.bfloat16,
    )
    model = {
        "transformer": transformer,
        "diffusion_loss_variant": "loo-reweighted-ce",
        "diffusion_weight_clip": 3.0,
        "diffusion_noise_min": 1e-3,
        "diffusion_noise_max": 1.0 - 1e-3,
        "diffusion_decoder_loss_weight": 0.5,
        "diffusion_encoder_loss_weight": 0.25,
        "diffusion_self_conditioning_prob": 0.0,
        "diffusion_self_conditioning_shared_draw": False,
    }
    model.update(overrides)
    return SimpleNamespace(
        model=SimpleNamespace(**model),
        rng=SimpleNamespace(seed=17),
        rerun_state_machine=SimpleNamespace(
            check_for_nan_in_loss=False, check_for_spiky_loss=True, spiky_loss_factor=10.0
        ),
    )


_PG = SimpleNamespace(pp="pp", dp="dp", tp_ep_pp="forward")


def _patch_forward_dependencies(monkeypatch, batch, run_config):
    monkeypatch.setattr(step, "get_run_config", lambda: run_config)
    monkeypatch.setattr(step, "get_train_state", lambda: SimpleNamespace(iteration=4))
    monkeypatch.setattr(step, "get_timers", lambda: lambda name, log_level=None: _Timer())
    monkeypatch.setattr(step, "get_attr_wrapped_model", lambda model, name, allow_none=False: _PG)
    monkeypatch.setattr(step, "is_pp_first_stage", lambda group: True)
    monkeypatch.setattr(step, "is_pp_last_stage", lambda group: True)
    monkeypatch.setattr(step, "get_batch_from_iterator", lambda iterator, **kwargs: batch)


def test_corruption_rejects_invalid_noise_bounds_and_respects_endpoints():
    x0 = torch.tensor([[3, 4, 5]])
    mask = torch.tensor([[1, 0, 1]])
    with pytest.raises(ValueError, match="diffusion_noise_min"):
        step.corrupt_canvas(x0, mask, vocab_size=10, noise_min=0.8, noise_max=0.2)

    unchanged, t = step.corrupt_canvas(x0, mask, vocab_size=10, noise_min=0.0, noise_max=0.0)
    assert torch.equal(unchanged, x0)
    assert t.tolist() == [0.0]

    generator = torch.Generator().manual_seed(9)
    corrupted, t = step.corrupt_canvas(
        x0, mask, vocab_size=10_000, noise_min=1.0, noise_max=1.0, generator=generator
    )
    assert t.tolist() == [1.0]
    assert corrupted[0, 1] == x0[0, 1]
    assert corrupted[0, 0] != x0[0, 0] and corrupted[0, 2] != x0[0, 2]


def test_loss_function_validates_nan_inf_and_spikes_without_encoder_loss(monkeypatch):
    calls = []

    class _RerunStateMachine:
        def validate_result(self, **kwargs):
            calls.append(kwargs)

        def is_unexpectedly_large(self, value, *, threshold, context):
            return threshold == 10.0 and context == "loss"

    monkeypatch.setattr(step, "get_rerun_state_machine", lambda: _RerunStateMachine())
    logits = torch.zeros(2, 2, 5)
    x0 = torch.zeros(2, 2, dtype=torch.long)
    loss, count, metrics = step.diffusion_loss_function(
        (logits, x0, x0, torch.tensor([0.1, 0.2]), torch.ones(2, 2)),
        variant="base-sft",
        vocab_size=5,
        check_for_nan_in_loss=True,
        check_for_spiky_loss=True,
    )

    assert int(count) == 2
    assert set(metrics) == {"lm loss"}
    assert torch.allclose(loss / count, torch.log(torch.tensor(5.0)))
    assert [call["message"] for call in calls] == [
        "found NaN in local DiffusionGemma loss calculation",
        "found Inf in local DiffusionGemma loss calculation",
        "Spiky DiffusionGemma loss",
    ]
    assert calls[0]["fatal"] and calls[1]["fatal"] and not calls[2]["fatal"]
    assert calls[2]["rejection_func"](loss)


def test_batch_loader_requires_single_pipeline_stage_and_required_keys(monkeypatch):
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size=1"):
        step.get_batch_from_iterator(iter([]), is_first_pp_stage=False)
    with pytest.raises(KeyError, match="canvas_mask"):
        step.get_batch_from_iterator(
            iter(
                [
                    {
                        "input_ids": torch.ones(1),
                        "attention_mask": torch.ones(1),
                        "canvas_ids": torch.ones(1),
                    }
                ]
            )
        )

    moved = []
    monkeypatch.setattr(
        torch.Tensor,
        "cuda",
        lambda self, non_blocking=False: moved.append(non_blocking) or self + 1,
    )
    batch = step.get_batch_from_iterator(
        iter(
            [
                {
                    "input_ids": torch.tensor([1]),
                    "attention_mask": torch.tensor([1]),
                    "canvas_ids": torch.tensor([2]),
                    "canvas_mask": torch.tensor([1.0]),
                    "position_ids": None,
                    "unused": torch.tensor([99]),
                }
            ]
        )
    )
    assert moved == [True, True, True, True]
    assert batch["input_ids"].tolist() == [2]
    assert batch["position_ids"] is None
    assert "unused" not in batch


def test_microbatch_counter_rejects_unknown_phase():
    with pytest.raises(ValueError, match="mode must be"):
        step.next_microbatch_index("predict", 1)


def test_batch_loader_flattens_stacked_image_tensors(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, non_blocking=False: self)
    batch = step.get_batch_from_iterator(
        iter(
            [
                {
                    "input_ids": torch.ones(1, 3),
                    "attention_mask": torch.ones(1, 3),
                    "canvas_ids": torch.ones(1, 2),
                    "canvas_mask": torch.ones(1, 2),
                    "pixel_values": torch.zeros(1, 2, 4, 3),
                    "image_position_ids": torch.zeros(1, 2, 4, 2),
                }
            ]
        )
    )
    assert batch["pixel_values"].shape == (2, 4, 3)
    assert batch["image_position_ids"].shape == (2, 4, 2)


def _seeded_generators(monkeypatch, ranks, dp_rank):
    created = []

    class _Generator:
        def __init__(self, *, device):
            self.device = device
            self.seed = None
            created.append(self)

        def manual_seed(self, seed):
            self.seed = seed
            return self

    for mode in ("train", "eval"):
        step._MICROBATCH_COUNTERS[mode].update(step=None, run=None, index=0)
    monkeypatch.setattr(step, "get_rerun_state_machine", lambda: SimpleNamespace(state=None))
    monkeypatch.setattr(
        step, "get_run_config", lambda: SimpleNamespace(rng=SimpleNamespace(seed=17))
    )
    monkeypatch.setattr(step, "get_train_state", lambda: SimpleNamespace(iteration=4))
    monkeypatch.setattr(step.torch, "Generator", _Generator)
    monkeypatch.setattr(step.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(step.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        step.torch.distributed, "get_rank", lambda group: dp_rank if group == "dp" else -1
    )
    monkeypatch.setattr(
        step.torch.distributed, "get_process_group_ranks", lambda group: list(ranks)
    )
    return created


def test_noise_is_keyed_by_dp_rank_and_the_decision_by_the_forward_group(monkeypatch):
    model = SimpleNamespace(training=False)
    _seeded_generators(monkeypatch, ranks=[5, 2, 9], dp_rank=2)
    noise, decision = step._noise_generators(model, _PG)
    assert noise.device == "cuda:3" and decision.device == "cpu"
    assert noise.seed == step.noise_seed(seed=17, mode="eval", step=4, microbatch=0, rank_key=2)
    assert decision.seed == step.noise_seed(seed=18, mode="eval", step=4, microbatch=0, rank_key=2)
    noise, _ = step._noise_generators(model, _PG)
    assert noise.seed == step.noise_seed(seed=17, mode="eval", step=4, microbatch=1, rank_key=2)


def test_ranks_of_one_forward_group_share_the_decision_and_replicas_do_not(monkeypatch):
    model = SimpleNamespace(training=True)
    seeds = {}
    for name, ranks, dp_rank in (
        ("rank0", [0, 1, 2, 3], 0),
        ("rank3", [0, 1, 2, 3], 3),
        ("other_group", [4, 5, 6, 7], 0),
    ):
        _seeded_generators(monkeypatch, ranks=ranks, dp_rank=dp_rank)
        noise, decision = step._noise_generators(model, _PG)
        seeds[name] = (noise.seed, decision.seed)
    assert seeds["rank0"][1] == seeds["rank3"][1]  # same forward group: same decision
    assert seeds["rank0"][0] != seeds["rank3"][0]  # different replicas: different noise
    assert seeds["rank0"][1] != seeds["other_group"][1]


def test_an_in_place_rerun_replays_the_corruption_and_self_conditioning(monkeypatch):
    from megatron.core.rerun_state_machine import RerunMode, RerunState, RerunStateMachine

    _seeded_generators(monkeypatch, ranks=[0, 1], dp_rank=0)
    # The state machine also asks for the global rank.
    monkeypatch.setattr(step.torch.distributed, "get_rank", lambda group=None: 0)
    rerun = RerunStateMachine(mode=RerunMode.VALIDATE_RESULTS)
    # No CUDA RNG to capture, and one process to reduce the rerun request over.
    monkeypatch.setattr(rerun, "_save_state", lambda: None)
    monkeypatch.setattr(rerun, "_restore_state", lambda: None)
    monkeypatch.setattr(rerun, "_reduce_any", lambda value: value)
    monkeypatch.setattr(step, "get_rerun_state_machine", lambda: rerun)
    model = SimpleNamespace(training=True)

    def seeds():
        # Two microbatches: (noise seed, self-conditioning decision seed) for each.
        return [
            tuple(generator.seed for generator in step._noise_generators(model, _PG))
            for _ in range(2)
        ]

    assert rerun.should_run_forward_backward(None)
    initial = seeds()
    rerun.rerun_requested = True  # a result validation asks to replay the step
    assert rerun.should_run_forward_backward(None)
    assert rerun.state == RerunState.RERUNNING_IN_PLACE
    assert seeds() == initial
    assert initial[0] != initial[1]


def test_forward_step_uses_explicit_noise_detached_self_conditioning_and_encoder_targets(
    monkeypatch,
):
    batch = {
        **_batch(),
        "noisy_canvas_ids": torch.tensor([[6, 2], [3, 5]]),
        "diffusion_t": torch.tensor([0.25, 0.75], dtype=torch.float64),
        "self_conditioning_mask": torch.tensor([True, False]),
    }
    _patch_forward_dependencies(monkeypatch, batch, _run_config())
    monkeypatch.setattr(
        step,
        "_noise_generators",
        lambda model, pg: (torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)),
    )
    model = _Model()

    output, loss_function = step.forward_step(iter([]), model)

    assert len(model.calls) == 2
    first, second = model.calls
    assert not first["grad_enabled"]
    assert "self_conditioning_mask" not in first["kwargs"]
    assert "position_ids" not in first["kwargs"]
    assert first["kwargs"]["pixel_values"].dtype == torch.bfloat16
    assert second["grad_enabled"]
    assert torch.equal(second["kwargs"]["self_conditioning_mask"], batch["self_conditioning_mask"])
    assert not second["kwargs"]["self_conditioning_logits"].requires_grad
    assert torch.equal(second["kwargs"]["encoder_target_ids"], batch["canvas_ids"])
    assert torch.equal(second["kwargs"]["encoder_target_mask"], batch["canvas_mask"])
    assert torch.equal(output[2], batch["noisy_canvas_ids"])
    assert output[3].dtype == torch.float32
    assert loss_function.keywords == {
        "variant": "reweighted-loo-ce",
        "vocab_size": 7,
        "diffusion_weight_clip": 3.0,
        "check_for_nan_in_loss": False,
        "check_for_spiky_loss": True,
        "spiky_loss_factor": 10.0,
        "decoder_loss_weight": 0.5,
        "encoder_loss_weight": 0.25,
    }


class _Decision:
    """A stand-in decision generator whose draws come from a fixed list."""


@pytest.mark.parametrize("draw, passes", [(0.2, 2), (0.8, 1)], ids=["yes", "no"])
def test_one_shared_draw_runs_or_skips_the_first_pass_for_the_whole_microbatch(
    monkeypatch, draw, passes
):
    run_config = _run_config(
        diffusion_self_conditioning_prob=0.5,
        diffusion_self_conditioning_shared_draw=True,
        diffusion_encoder_loss_weight=0.0,
    )
    _patch_forward_dependencies(monkeypatch, _batch(), run_config)
    monkeypatch.setattr(
        step, "_noise_generators", lambda model, pg: (torch.Generator().manual_seed(0), _Decision())
    )
    original_rand = torch.rand

    def rand(*args, generator=None, **kwargs):
        if isinstance(generator, _Decision):
            return torch.tensor(draw)
        return original_rand(*args, generator=generator, **kwargs)

    monkeypatch.setattr(step.torch, "rand", rand)
    model = _Model()
    output, _ = step.forward_step(iter([]), model)

    assert len(model.calls) == passes
    last = model.calls[-1]["kwargs"]
    if passes == 2:
        assert last["self_conditioning_mask"].tolist() == [True, True]
        assert not last["self_conditioning_logits"].requires_grad
    else:
        assert "self_conditioning_mask" not in last and "self_conditioning_logits" not in last
    assert "encoder_target_ids" not in last
    assert output[3].shape == (2,)


@pytest.mark.parametrize("probability, selected", [(1e-9, False), (1.0, True)])
def test_per_example_draws_always_run_the_first_pass(monkeypatch, probability, selected):
    # The reference draws a coin per example; the first pass runs even when no coin says yes,
    # so every rank runs the same forwards.
    run_config = _run_config(diffusion_self_conditioning_prob=probability)
    _patch_forward_dependencies(monkeypatch, _batch(), run_config)
    monkeypatch.setattr(
        step,
        "_noise_generators",
        lambda model, pg: (torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)),
    )
    model = _Model()
    step.forward_step(iter([]), model)

    assert len(model.calls) == 2
    first, second = model.calls
    assert not first["grad_enabled"] and second["grad_enabled"]
    assert second["kwargs"]["self_conditioning_mask"].tolist() == [selected, selected]
    assert not second["kwargs"]["self_conditioning_logits"].requires_grad


def test_per_example_draws_are_independent_within_a_microbatch(monkeypatch):
    batch = {**_batch(), "input_ids": torch.ones(8, 4, dtype=torch.long)}
    batch.update(
        attention_mask=torch.ones(8, 4, dtype=torch.long),
        pixel_values=None,
        image_position_ids=None,
        mm_token_type_ids=None,
        canvas_ids=torch.ones(8, 2, dtype=torch.long),
        canvas_mask=torch.ones(8, 2),
    )
    _patch_forward_dependencies(
        monkeypatch, batch, _run_config(diffusion_self_conditioning_prob=0.5)
    )
    seeds = iter(range(200))
    monkeypatch.setattr(
        step,
        "_noise_generators",
        lambda model, pg: (torch.Generator().manual_seed(next(seeds)), torch.Generator()),
    )
    masks = []
    for _ in range(200):
        model = _Model()
        step.forward_step(iter([]), model)
        masks.append(model.calls[-1]["kwargs"]["self_conditioning_mask"])
    masks = torch.stack(masks).float()  # [microbatches, examples]
    assert 0.45 < masks.mean() < 0.55  # each example keeps the configured probability
    mixed = ((masks.sum(dim=1) > 0) & (masks.sum(dim=1) < 8)).float().mean()
    assert mixed > 0.9  # examples of one microbatch disagree, unlike the shared draw


def test_forward_step_rejects_schedule_plans_and_unpadded_sequence_parallel_inputs(monkeypatch):
    with pytest.raises(NotImplementedError, match="schedule plans"):
        step.forward_step(iter([]), _Model(), return_schedule_plan=True)

    batch = _batch()
    batch["input_ids"] = torch.ones(2, 3, dtype=torch.long)
    run_config = _run_config(sequence_parallel=True, tensor_model_parallel_size=2)
    _patch_forward_dependencies(monkeypatch, batch, run_config)
    with pytest.raises(ValueError, match="input_ids length divisible by TP=2"):
        step.forward_step(iter([]), _Model())
