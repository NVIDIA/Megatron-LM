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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/models/diffusion_gemma/diffusion_gemma_step.py
# Source license: Apache-2.0.

"""MLM forward step for DiffusionGemma uniform-state block-diffusion SFT.

Batch contract (prompt left-padded, canvas right-padded)::

    input_ids          [B, P]  encoder prompt, including image placeholder tokens
    attention_mask     [B, P]  1 for real prompt tokens, 0 for padding
    canvas_ids         [B, L]  clean target tokens x0, EOS-terminated
    canvas_mask        [B, L]  1 for scored target tokens, 0 for padding
    position_ids       [B, P]  optional
    pixel_values, image_position_ids, mm_token_type_ids  optional image inputs

Optional deterministic overrides, mainly for parity tests:
``diffusion_t`` [B], ``noisy_canvas_ids`` [B, L], ``self_conditioning_mask`` [B].
"""

from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import torch

from megatron.bridge.models.gemma.diffusion_gemma.loss import diffusion_sft_loss, normalize_variant
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import StragglerDetector, get_attr_wrapped_model
from megatron.training import get_timers
from megatron.training.global_vars import get_run_config, get_train_state

stimer = StragglerDetector()

_BATCH_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "pixel_values",
    "image_position_ids",
    "mm_token_type_ids",
    "canvas_ids",
    "canvas_mask",
    "diffusion_t",
    "noisy_canvas_ids",
    "self_conditioning_mask",
)


def corrupt_canvas(
    x0: torch.Tensor,
    canvas_mask: torch.Tensor,
    *,
    vocab_size: int,
    noise_min: float = 1e-3,
    noise_max: float = 1.0 - 1e-3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one time per example and replace valid tokens uniformly with probability ``t``."""
    if not 0.0 <= noise_min <= noise_max <= 1.0:
        raise ValueError("Expected 0 <= diffusion_noise_min <= diffusion_noise_max <= 1")
    t = torch.empty((x0.shape[0],), device=x0.device, dtype=torch.float32)
    t.uniform_(noise_min, noise_max, generator=generator)
    valid = canvas_mask.to(device=x0.device, dtype=torch.bool)
    corrupt = (torch.rand(x0.shape, device=x0.device, generator=generator) < t[:, None]) & valid
    random_tokens = torch.randint(0, vocab_size, x0.shape, device=x0.device, generator=generator)
    return torch.where(corrupt, random_tokens, x0), t


def diffusion_loss_function(
    output_tensor: tuple[torch.Tensor, ...],
    *,
    variant: str,
    vocab_size: int,
    diffusion_weight_clip: float | None = None,
    check_for_nan_in_loss: bool = True,
    check_for_spiky_loss: bool = False,
    spiky_loss_factor: float = 10.0,
    decoder_loss_weight: float = 1.0,
    encoder_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return MLM's ``(loss sum, denominator, metrics)`` loss contract.

    DiffusionGemma averages the loss per example, so the denominator is the number of examples.
    """
    logits, x0, xt, t, loss_mask = output_tensor[:5]
    per_example = diffusion_sft_loss(
        logits[..., :vocab_size],
        x0,
        xt,
        t,
        loss_mask,
        variant=variant,
        vocab_size=vocab_size,
        diffusion_weight_clip=diffusion_weight_clip,
    )
    decoder_sum = per_example.sum()
    loss = decoder_loss_weight * decoder_sum
    encoder_loss = output_tensor[5] if len(output_tensor) > 5 else None
    if encoder_loss is not None:
        loss = loss + encoder_loss_weight * encoder_loss * per_example.numel()
    rerun_state_machine = get_rerun_state_machine()
    if check_for_nan_in_loss:
        for rejection_func, label in ((torch.isnan, "NaN"), (torch.isinf, "Inf")):
            rerun_state_machine.validate_result(
                result=loss,
                rejection_func=rejection_func,
                message=f"found {label} in local DiffusionGemma loss calculation",
                tolerance=0.0,
                fatal=True,
            )
    if check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=spiky_loss_factor,
                context="loss",
            ),
            message="Spiky DiffusionGemma loss",
            tolerance=0.0,
            fatal=False,
        )
    num_examples = torch.tensor(per_example.numel(), device=loss.device, dtype=torch.int)
    reporting = torch.cat((loss.detach().reshape(1), num_examples.reshape(1).to(loss.dtype)))
    metrics = {"lm loss": reporting}
    if encoder_loss is not None:
        metrics["diffusion loss"] = torch.stack((decoder_sum.detach(), num_examples.to(loss.dtype)))
        metrics["encoder loss"] = torch.stack(
            (encoder_loss.detach() * num_examples, num_examples.to(loss.dtype))
        )
    return loss, num_examples, metrics


def get_batch_from_iterator(
    data_iterator: Iterator, *, is_first_pp_stage: bool = True, is_last_pp_stage: bool = True
) -> dict[str, Any]:
    """Load a DiffusionGemma batch and move its tensors to the current CUDA device."""
    if not (is_first_pp_stage and is_last_pp_stage):
        raise NotImplementedError("DiffusionGemma training requires pipeline_model_parallel_size=1")
    batch = next(data_iterator)
    missing = [
        key
        for key in ("input_ids", "attention_mask", "canvas_ids", "canvas_mask")
        if key not in batch
    ]
    if missing:
        raise KeyError(f"DiffusionGemma batch is missing required keys: {missing}")
    batch = {
        key: (
            batch[key].cuda(non_blocking=True)
            if isinstance(batch.get(key), torch.Tensor)
            else batch.get(key)
        )
        for key in _BATCH_KEYS
        if key in batch
    }
    # The default collate stacks each example's [images, patches, dim]; the vision tower takes
    # [images, patches, dim] for the whole microbatch.
    for key in ("pixel_values", "image_position_ids"):
        if batch.get(key) is not None:
            batch[key] = batch[key].reshape(-1, *batch[key].shape[-2:])
    return batch


_MICROBATCH_COUNTERS: dict[str, dict[str, Any]] = {
    "train": {"step": None, "run": None, "index": 0},
    "eval": {"step": None, "run": None, "index": 0},
}


def next_microbatch_index(mode: str, step: int, run: Any = None) -> int:
    """Return this phase's microbatch index, restarting whenever the step or the run changes.

    Train and eval keep separate counters, so a validation pass inside step ``N`` does not shift
    the noise that training step ``N`` draws, and a resumed run draws the same noise. ``run``
    tells apart runs of one step: the rerun state machine replays a step in place, and the replay
    must draw the corruption and self-conditioning of the initial run.
    """
    if mode not in _MICROBATCH_COUNTERS:
        raise ValueError(f"mode must be 'train' or 'eval', got {mode!r}")
    counter = _MICROBATCH_COUNTERS[mode]
    if (counter["step"], counter["run"]) != (step, run):
        counter["step"] = step
        counter["run"] = run
        counter["index"] = 0
    index = int(counter["index"])
    counter["index"] = index + 1
    return index


def noise_seed(*, seed: int, mode: str, step: int, microbatch: int, rank_key: int) -> int:
    """Derive a deterministic 63-bit RNG seed for one microbatch."""
    phase = 0 if mode == "train" else 1
    value = seed * 1_000_003 + step * 10_007 + microbatch * 101 + rank_key * 7_919 + phase * 104_729
    return value % (2**63 - 1)


def _generator(seed: int, device: str | None = None) -> torch.Generator:
    if device is None:
        device = f"cuda:{torch.cuda.current_device()}"
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _forward_group(pg_collection: Any) -> torch.distributed.ProcessGroup | None:
    """The ranks that run one forward's collectives together (tensor, expert, pipeline parallel)."""
    group = getattr(pg_collection, "tp_ep_pp_with_egtp_remat", None)
    return group if group is not None else getattr(pg_collection, "tp_ep_pp", None)


def _noise_generators(model: Any, pg_collection: Any) -> tuple[torch.Generator, torch.Generator]:
    """Return the per-replica noise generator and the forward-group self-conditioning generator.

    The noise generator is keyed by (seed, phase, step, microbatch, data-parallel rank): tensor and
    expert parallel peers in one replica draw identical noise (and per-example self-conditioning
    coins), replicas draw distinct noise, and keying by the step lets a resumed run reproduce the
    corruption without saving generator state. The shared-draw self-conditioning generator is keyed
    by the lowest global rank of the forward group instead, so every rank that must run the same
    forwards (MoE all-to-all, tensor-parallel collectives) draws the same decision.
    """
    cfg = get_run_config()
    mode = "train" if getattr(model, "training", True) else "eval"
    train_state = get_train_state()
    step = int(getattr(train_state, "iteration", 0) or 0)
    # The initial run of a step and its in-place re-run are distinct states of the rerun state
    # machine, so the re-run counts its microbatches from 0 again.
    microbatch = next_microbatch_index(mode, step, get_rerun_state_machine().state)
    seed = int(cfg.rng.seed)
    initialized = torch.distributed.is_initialized()
    dp_rank = torch.distributed.get_rank(pg_collection.dp) if initialized else 0
    group = _forward_group(pg_collection) if initialized else None
    group_key = min(torch.distributed.get_process_group_ranks(group)) if group is not None else 0
    noise = _generator(
        noise_seed(seed=seed, mode=mode, step=step, microbatch=microbatch, rank_key=dp_rank)
    )
    # A distinct stream (seed + 1) so the decision does not consume the noise generator's draws,
    # on the CPU so reading it does not wait for the GPU.
    decision = _generator(
        noise_seed(seed=seed + 1, mode=mode, step=step, microbatch=microbatch, rank_key=group_key),
        device="cpu",
    )
    return noise, decision


def forward_step(
    data_iterator: Iterator, model: torch.nn.Module, return_schedule_plan: bool = False
) -> tuple[tuple[torch.Tensor, ...], Callable]:
    """Corrupt the target canvas, run one DiffusionGemma forward, and return its loss callback."""
    if return_schedule_plan:
        raise NotImplementedError("DiffusionGemma training does not build schedule plans")
    cfg = get_run_config()
    model_config = cfg.model
    pg_collection = get_attr_wrapped_model(model, "pg_collection", allow_none=False)
    timers = get_timers()
    timers("batch-generator", log_level=2).start()
    with stimer(bdata=True):
        batch = get_batch_from_iterator(
            data_iterator,
            is_first_pp_stage=is_pp_first_stage(pg_collection.pp),
            is_last_pp_stage=is_pp_last_stage(pg_collection.pp),
        )
    timers("batch-generator").stop()

    transformer = model_config.transformer
    if transformer.sequence_parallel:
        tp_size = int(transformer.tensor_model_parallel_size)
        for key in ("input_ids", "canvas_ids"):
            if batch[key].shape[1] % tp_size:
                raise ValueError(
                    f"DiffusionGemma sequence parallelism requires {key} length divisible by "
                    f"TP={tp_size}; left-pad prompts and right-pad canvases."
                )

    x0 = batch["canvas_ids"]
    canvas_mask = batch["canvas_mask"]
    vocab_size = int(transformer.text_config.vocab_size)
    noise, decision = _noise_generators(model, pg_collection)
    if batch.get("noisy_canvas_ids") is not None:
        xt = batch["noisy_canvas_ids"]
        t = batch["diffusion_t"].float()
    else:
        xt, t = corrupt_canvas(
            x0,
            canvas_mask,
            vocab_size=vocab_size,
            noise_min=float(model_config.diffusion_noise_min),
            noise_max=float(model_config.diffusion_noise_max),
            generator=noise,
        )

    self_conditioning_mask = batch.get("self_conditioning_mask")
    probability = float(model_config.diffusion_self_conditioning_prob)
    if self_conditioning_mask is None and probability > 0.0:
        if model_config.diffusion_self_conditioning_shared_draw:
            # One draw per microbatch for the whole forward group: when it says no, every rank skips
            # the detached first pass together, which MoE all-to-all requires.
            if bool(torch.rand((), generator=decision) < probability):
                self_conditioning_mask = torch.ones(
                    (x0.shape[0],), dtype=torch.bool, device=x0.device
                )
        else:
            # One coin per example, from the replica's noise stream after the corruption draws, so
            # tensor-parallel peers agree. The first pass then always runs, even when no example
            # on this rank is selected, so every rank runs the same forwards.
            draws = torch.rand((x0.shape[0],), generator=noise, device=noise.device)
            self_conditioning_mask = (draws < probability).to(x0.device)
    pixel_values = batch.get("pixel_values")
    if pixel_values is not None and torch.is_floating_point(pixel_values):
        pixel_values = pixel_values.to(transformer.params_dtype)

    forward_args = {
        "input_ids": batch["input_ids"],
        "decoder_input_ids": xt,
        "position_ids": batch.get("position_ids"),
        "pixel_values": pixel_values,
        "image_position_ids": batch.get("image_position_ids"),
        "mm_token_type_ids": batch.get("mm_token_type_ids"),
        "encoder_attention_mask": batch["attention_mask"],
        "self_conditioning_mask": self_conditioning_mask,
    }
    encoder_weight = float(model_config.diffusion_encoder_loss_weight)
    with stimer:
        if self_conditioning_mask is not None:
            # The first pass is detached. An explicit mask on the second pass keeps a zero signal for
            # unselected examples; zeroed logits would give a uniform, non-zero mean embedding.
            with torch.no_grad():
                first = model(
                    **{
                        key: value
                        for key, value in forward_args.items()
                        if key != "self_conditioning_mask" and value is not None
                    }
                )
            forward_args["self_conditioning_logits"] = first.logits.detach()
        if encoder_weight > 0.0:
            forward_args["encoder_target_ids"] = x0
            forward_args["encoder_target_mask"] = canvas_mask
        output = model(**{key: value for key, value in forward_args.items() if value is not None})

    rerun = cfg.rerun_state_machine
    loss_function = partial(
        diffusion_loss_function,
        variant=normalize_variant(str(model_config.diffusion_loss_variant)),
        vocab_size=vocab_size,
        diffusion_weight_clip=model_config.diffusion_weight_clip,
        check_for_nan_in_loss=rerun.check_for_nan_in_loss,
        check_for_spiky_loss=rerun.check_for_spiky_loss,
        spiky_loss_factor=float(getattr(rerun, "spiky_loss_factor", 10.0)),
        decoder_loss_weight=float(model_config.diffusion_decoder_loss_weight),
        encoder_loss_weight=encoder_weight,
    )
    return (output.logits, x0, xt, t, canvas_mask, output.encoder_loss), loss_function


__all__ = ["corrupt_canvas", "diffusion_loss_function", "forward_step", "get_batch_from_iterator"]
