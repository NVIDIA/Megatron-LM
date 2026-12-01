# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Whole-model parity of the RL packer: the bin that shares prefixes against the bin that stores
every sequence whole, both through megatron.rl's get_logprobs on the same weights."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.rl import rl_utils
from megatron.rl.sequence_packing_utils import SequencePacker, create_packed_seq_params_for_bin
from megatron.training.config import RLConfig
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    GRADS_TOLERANCE,
    LOGITS_TOLERANCE,
    MODEL_SPECS,
    Problem,
    RunResult,
    build_model,
    collect_grads,
    collect_side_outputs,
    compare_runs,
    device,
    model_parallel,
    parallel_info,
    requires_gathered_call,
    reset_run_state,
    unit_loss_scales,
)

pytest.importorskip("mamba_ssm")
pytest.importorskip("causal_conv1d")

# An MoE, an attention, an MoE and a Mamba layer, then two MTP depths. No router follows the
# Mamba layer: behind it the two bins agree to rounding only, and a router there can send a token
# with two nearly tied scores to another expert.
MODEL = dict(unit="E*EM", gqa=True, moe=True, mtp=2, gpt=False)
# (prompt length, completion lengths) per prompt. Sequences cross the Mamba scan chunk of 128
# tokens, and one completion is shorter than the causal convolution of 4 tokens.
PROMPTS = [(150, (40, 77, 21)), (97, (64, 1, 30))]
# Pad tokens behind the last sequence of a bin. The RL packer makes them one more segment, which
# the router counts, so both bins get the same number.
TAIL = 8
# Relative tolerance of the loss, the MTP loss per depth and the router losses per layer.
SCALAR_TOLERANCE = 1e-4


class _Fp32Model(torch.nn.Module):
    """An fp32 model behind the call get_logprobs makes, which is the one of Float16Module.
    Keeps a copy of the logits of the last forward."""

    def __init__(self, model):
        super().__init__()
        self.module, self.config = model, model.config

    def forward(self, *args, fp32_output=True, **kwargs):
        logits = self.module(*args, **kwargs)
        # The backward of get_logprobs writes the gradient of the logits into their storage.
        self.logits = logits.detach().clone()
        return logits


def _run(handle, halo: int) -> RunResult:
    """Pack PROMPTS into one bin with the RL packer and run the training forward on it. The
    loss is the mean logprob of the generated tokens."""
    on, par = device(), parallel_info()
    problem = Problem(PROMPTS, handle.vocab_size, seed=1)
    sequences = [problem.sequence_ids(r, g) for r, g in problem.sequences]
    trajs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    columns = torch.arange(trajs.shape[1])
    prompt_lengths = torch.tensor([problem.prompts[r][0] for r, _ in problem.sequences])
    lengths = torch.tensor([len(ids) for ids in sequences])
    masks = (columns >= prompt_lengths[:, None]) & (columns < lengths[:, None])

    # Every dependent leaves its prompt but the halo to its holder.
    reused = sum((len(completions) - 1) * (prompt - halo) for prompt, completions in PROMPTS)
    bin_size = int(lengths.sum()) + TAIL - (reused if halo else 0)
    packer = SequencePacker(bin_size, 0, max_sequences_per_bin=len(trajs), shared_prefix_halo=halo)
    tokens, position_ids, loss_mask, info = packer.pack_sequences(trajs, masks)
    assert len(tokens) == 1
    assert len(info.seq_prefix) == (len(trajs) - len(PROMPTS) if halo else 0)
    params = create_packed_seq_params_for_bin(info, 0, bin_size, len(trajs), on)
    assert (params.seq_prefix is not None) == bool(halo)

    model, mask = _Fp32Model(handle.model), loss_mask[:, 1:].to(on)
    reset_run_state(handle)
    logprobs = rl_utils.get_logprobs(
        model,
        tokens.to(on),
        position_ids.to(on),
        sequence_packing=True,
        packed_seq_params=params,
        loss_mask=mask,
    )
    loss = -(logprobs.double() * mask).sum() / mask.sum()
    loss.backward()

    # Row t of a sequence is row t of its holder up to the tokens the holder keeps for it.
    start = dict(zip(info.bin_seq_indices[0], info.seq_starts[0]))
    rows = []
    for index in range(len(trajs)):
        holder, held = info.seq_prefix.get(index, (index, 0))
        rows.append(start[holder] + torch.arange(held))
        rows.append(start[index] + torch.arange(info.seq_lengths[index]))
    mtp_loss, moe_metrics, expert_counts = collect_side_outputs(handle, par)
    return RunResult(
        logits=model.logits[0].detach().double()[torch.cat(rows).to(on)],
        loss=loss.item(),
        grads=collect_grads(handle, par),
        mtp_loss=mtp_loss,
        moe_metrics=moe_metrics,
        expert_counts=expert_counts,
    )


@pytest.mark.launch_on_gb200
@requires_gathered_call
def test_rl_packer_shared_bin_matches_flat_bin(monkeypatch):
    """A hybrid model with Mamba, attention, MoE and two MTP depths, in fp32.

    Compared: the logits of every token of every sequence, the loss, the gradient of every
    parameter, the MTP loss of every depth, the load-balancing loss and z-loss of every layer,
    and the expert-bias token counts of every router.
    """
    monkeypatch.setitem(MODEL_SPECS, "hybrid_moe_mtp2", MODEL)
    monkeypatch.setattr(rl_utils, "get_args", lambda: SimpleNamespace(fp16=False, bf16=False))
    monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=RLConfig()))
    monkeypatch.setattr(rl_utils, "get_nvtx_range", lambda: lambda *args, **kwargs: nullcontext())
    with model_parallel(), unit_loss_scales():
        # Another test may have sized the metric entries for another layer count, and this
        # one sizes them for its own.
        destroy_moe_metrics_tracker()
        try:
            handle = build_model("hybrid_moe_mtp2")
            flat = _run(handle, halo=0)
            shared = _run(handle, halo=handle.halo)
            diff = compare_runs(shared, flat)
            del handle, flat, shared
        finally:
            destroy_moe_metrics_tracker()

    assert diff["logits_max_rel"] < LOGITS_TOLERANCE
    assert diff["grad_max_rel"] < GRADS_TOLERANCE, diff["grad_worst"]
    assert diff["loss_rel_diff"] < SCALAR_TOLERANCE
    assert len(diff["mtp_loss_reference"]) == MODEL["mtp"]
    assert diff["mtp_loss_max_rel_diff"] < SCALAR_TOLERANCE
    assert set(diff["moe_metrics"]) == {"load_balancing_loss", "z_loss"}
    for name, metric in diff["moe_metrics"].items():
        assert metric["max_rel_diff"] < SCALAR_TOLERANCE, (name, metric)
    assert diff["expert_count_max_abs_diff"] == 0
