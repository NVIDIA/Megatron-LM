# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared-prefix mode of the RL sequence packer: layout of the bins, the logprobs, loss and
gradients they give through get_logprobs against the bins of the packer without the mode, and
what the RL loop passes and refuses with the mode."""

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from megatron.core.shared_prefix import get_shared_prefix_plan
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.multi_token_prediction import (
    MTPLossAutoScaler,
    process_mtp_loss,
    roll_tensor,
)
from megatron.rl import rl_utils, training_setup
from megatron.rl.sequence_packing_utils import (
    SequencePacker,
    create_packed_seq_params_for_bin,
    pack_inference_logprobs,
)
from megatron.training.callbacks import CallbackContext
from megatron.training.config import RLConfig

VOCAB, HIDDEN, WIDTH, PAD = 32, 16, 24, 0
MAX_SEQUENCES_PER_BIN = 8
# (prompt length, completion lengths) of every prompt. The last prompt is no longer than the
# halo of an MTP model, so its sequences stay whole there.
ROLLOUTS = [(12, (5, 9, 3)), (7, (4, 6)), (3, (2, 2))]


def _rollouts(rollouts=ROLLOUTS):
    """Token rows padded to WIDTH and their generation masks, one row per completion."""
    generator = torch.Generator().manual_seed(0)
    rows, masks = [], []
    for prompt_length, completions in rollouts:
        prompt = torch.randint(1, VOCAB, (prompt_length,), generator=generator)
        for length in completions:
            completion = torch.randint(1, VOCAB, (length,), generator=generator)
            rows.append(F.pad(torch.cat([prompt, completion]), (0, WIDTH - prompt_length - length)))
            masks.append(torch.arange(WIDTH) >= prompt_length)
    trajs = torch.stack(rows)
    return trajs, torch.stack(masks) & (trajs != PAD)


def _pack(trajs, masks, halo, bin_size=128, multiple=1):
    """Pack with the RL packer and build the PackedSeqParams of every bin."""
    packer = SequencePacker(bin_size, PAD, MAX_SEQUENCES_PER_BIN, multiple, shared_prefix_halo=halo)
    tokens, position_ids, loss_mask, info = packer.pack_sequences(trajs, masks)
    params = [
        create_packed_seq_params_for_bin(
            info, bin_idx, bin_size, MAX_SEQUENCES_PER_BIN, tokens.device, multiple
        )
        for bin_idx in range(len(tokens))
    ]
    return tokens, position_ids, loss_mask, info, params


@pytest.mark.parametrize(
    "halo, multiple, bin_size, num_bins, num_dependents",
    [
        pytest.param(1, 1, 128, 1, 4, id="one_bin"),
        pytest.param(3, 1, 128, 1, 3, id="mtp_halo"),
        pytest.param(3, 4, 128, 1, 3, id="aligned_slots"),
        # A dependent that does not fit starts the next bin whole.
        pytest.param(2, 1, 32, 3, 2, id="small_bins"),
    ],
)
def test_bins_store_a_prompt_once(halo, multiple, bin_size, num_bins, num_dependents):
    """Every sequence is its own tokens behind the prompt tokens its holder stores, and only a
    bin with a dependent carries the fields, in a layout the plan accepts."""
    trajs, masks = _rollouts()
    lengths = (trajs != PAD).sum(dim=1).tolist()
    prompt_lengths = masks.int().argmax(dim=1).tolist()
    tokens, position_ids, loss_mask, info, params = _pack(trajs, masks, halo, bin_size, multiple)

    assert (len(params), len(info.seq_prefix)) == (num_bins, num_dependents)
    for bin_idx, bin_params in enumerate(params):
        indices, starts = info.bin_seq_indices[bin_idx], info.seq_starts[bin_idx]
        shares = any(index in info.seq_prefix for index in indices)
        assert (bin_params.seq_prefix is not None) == shares
        if shares:
            get_shared_prefix_plan(bin_params)
            assert bin_params.seq_prefix.dtype == bin_params.seq_prefix_len.dtype == torch.int32
            # One entry per cu_seqlens segment; the segments behind the sequences hold nothing.
            assert len(bin_params.seq_prefix) == len(bin_params.cu_seqlens_q) - 1
            assert bin_params.seq_prefix[len(indices) :].eq(-1).all()
            assert bin_params.seq_prefix_len[len(indices) :].eq(0).all()
            assert (bin_params.seq_prefix_halo, bin_params.total_tokens) == (halo, bin_size)
        for slot, index in enumerate(indices):
            holder, held = info.seq_prefix.get(index, (None, 0))
            stored = info.seq_lengths[index]
            own = slice(starts[slot], starts[slot] + stored)
            sequence = tokens[bin_idx, own]
            if holder is not None:
                assert holder not in info.seq_prefix and held == prompt_lengths[index] - halo
                assert bin_params.seq_prefix[slot] == indices.index(holder)
                assert bin_params.seq_prefix_len[slot] == held
                head = tokens[bin_idx, starts[indices.index(holder)] :][:held]
                sequence = torch.cat([head, sequence])
            assert torch.equal(sequence, trajs[index, : lengths[index]])
            assert torch.equal(position_ids[bin_idx, own], held + torch.arange(stored))
            assert torch.equal(loss_mask[bin_idx, own], masks[index, held : lengths[index]].float())


def test_sequence_that_ends_inside_its_prompt_shares_nothing():
    """With a pad token that is also a real token, a prompt can end in it and the generation can
    be it alone: the stored sequence is then shorter than its prompt."""
    trajs, masks = _rollouts([(8, (4, 3, 1, 1))])
    trajs[:, 7] = PAD
    trajs[2:, 8] = PAD
    _, _, _, info, params = _pack(trajs, masks, halo=1)

    # The two sequences that keep their generation share; the two cut to 7 tokens stay whole.
    assert info.seq_prefix == {1: (0, 7)}
    assert [info.seq_lengths[index] for index in (2, 3)] == [7, 7]
    get_shared_prefix_plan(params[0])


def _cross_entropy(labels, logits):
    """Per-token loss [b, s] of logits [s, b, v], as the model's loss function returns it."""
    loss = F.cross_entropy(logits.transpose(0, 1).flatten(0, 1), labels.flatten(), reduction="none")
    return loss.view_as(labels)


class _PrefixMeanModel(torch.nn.Module):
    """A model with the interface get_logprobs calls. The state of a row is the mean over the
    tokens of its sequence up to that row, read through the shared-prefix plan, so a dependent
    needs the prompt its holder stores. Each MTP depth adds one more next token to the state."""

    def __init__(self, mtp_depth=2):
        super().__init__()
        self.config = TransformerConfig(
            num_layers=1, hidden_size=HIDDEN, num_attention_heads=1, mtp_num_layers=mtp_depth
        )
        self.pg_collection = SimpleNamespace(cp=None, pp=None, tp=None)
        generator = torch.Generator().manual_seed(1)
        for name, shape in (
            ("token", (VOCAB, HIDDEN)),
            ("position", (WIDTH, HIDDEN)),
            ("output", (HIDDEN, VOCAB)),
            ("mtp", (mtp_depth, VOCAB, HIDDEN)),
        ):
            weight = torch.randn(shape, generator=generator, dtype=torch.float64)
            setattr(self, name, torch.nn.Parameter(weight))

    def forward(self, tokens, position_ids, attention_mask, packed_seq_params, loss_mask, **_):
        self.loss_mask = loss_mask
        params = packed_seq_params
        if params.seq_prefix is None:
            # A flat pack is a plan in which every segment is independent.
            independent = torch.full((len(params.cu_seqlens_q) - 1,), -1)
            params = dataclasses.replace(
                params, seq_prefix=independent, seq_prefix_len=independent + 1, seq_prefix_halo=1
            )
        plan = get_shared_prefix_plan(params)
        inputs = self.token[tokens[0]] + self.position[position_ids[0]]
        states = torch.zeros_like(inputs)
        for rows, context in zip(
            plan.q_index.split(plan.cu_seqlens_q.diff().tolist()),
            plan.kv_index.split(plan.cu_seqlens_kv.diff().tolist()),
        ):
            mean = inputs[context].cumsum(0) / torch.arange(1, len(context) + 1)[:, None]
            states = states.index_copy(0, rows, mean[-len(rows) :])
        heads, ids = [states], tokens
        for depth in range(self.config.mtp_num_layers):
            ids, _ = roll_tensor(ids, packed_seq_params=packed_seq_params, return_sum=False)
            heads.append(states + self.mtp[depth][ids[0]])
        states = process_mtp_loss(
            hidden_states=torch.cat(heads)[:, None],
            labels=None,
            loss_mask=loss_mask,
            output_layer=lambda hidden, **_: (hidden @ self.output, None),
            output_weight=None,
            is_training=False,
            compute_language_model_loss=_cross_entropy,
            config=self.config,
            packed_seq_params=packed_seq_params,
            input_ids=tokens,
        )
        return (states @ self.output).transpose(0, 1)


@pytest.fixture
def rl_globals(monkeypatch):
    """The process-wide state get_logprobs reads."""
    monkeypatch.setattr(rl_utils, "get_args", lambda: SimpleNamespace(fp16=False, bf16=False))
    monkeypatch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=RLConfig()))
    monkeypatch.setattr(rl_utils, "get_nvtx_range", lambda: lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


def _train_step(model, trajs, masks, halo, multiple):
    """One bin through get_logprobs and the GRPO loss, as the RL training step runs it.

    Returns the logprobs of the generated tokens in sequence order, the loss and the gradients.
    """
    tokens, position_ids, loss_mask, info, params = _pack(trajs, masks, halo, multiple=multiple)
    assert len(tokens) == 1 and bool(info.seq_prefix) == bool(halo)
    indices, starts = info.bin_seq_indices[0], info.seq_starts[0]
    stored = [info.seq_lengths[index] for index in indices]
    generator = torch.Generator().manual_seed(2)
    inference_logprobs = [-torch.rand(int(mask.sum()), generator=generator) for mask in masks]
    packed_inference_logprobs, _ = pack_inference_logprobs(
        inference_logprobs, info, masks, tokens.shape[1]
    )
    mask = loss_mask[:, 1:]

    model.zero_grad()
    logprobs = rl_utils.get_logprobs(
        model,
        tokens,
        position_ids,
        sequence_packing=True,
        packed_seq_params=params[0],
        loss_mask=mask,
    )
    # The model gets the mask of the tokens, which is the packer's loss mask.
    assert torch.equal(model.loss_mask, loss_mask)
    loss, *_ = rl_utils.calculate_grpo_loss(
        current_logprobs=logprobs,
        old_logprobs=logprobs.detach(),
        ref_logprobs=logprobs.detach() - 0.5,
        advantages=torch.linspace(-1, 1, len(trajs), dtype=torch.float64)[indices],
        clamp_eps_lower=0.2,
        clamp_eps_upper=0.2,
        kl_beta=0.1,
        entropy_weight=0.01,
        inference_logprobs=packed_inference_logprobs,
        seq_starts=starts,
        seq_lengths=stored,
    )
    loss = (loss * mask).sum()
    loss.backward()

    generated = {
        index: logprobs[0, start : start + length - 1][mask[0, start : start + length - 1] > 0]
        for index, start, length in zip(indices, starts, stored)
    }
    return (
        torch.cat([generated[index] for index in range(len(trajs))]).detach(),
        loss.detach(),
        {name: param.grad.clone() for name, param in model.named_parameters()},
    )


@pytest.mark.parametrize(
    "multiple", [pytest.param(1, id="back_to_back"), pytest.param(4, id="aligned_slots")]
)
def test_shared_bin_trains_like_the_flat_bin(rl_globals, multiple):
    """A bin with shared prefixes gives the logprobs, the GRPO loss and the gradients of the bin
    that stores every sequence whole, the MTP loss included: its parameters get no other
    gradient."""
    model = _PrefixMeanModel()
    trajs, masks = _rollouts()
    halo = model.config.mtp_num_layers + 1
    flat_logprobs, flat_loss, flat_grads = _train_step(model, trajs, masks, 0, multiple)
    logprobs, loss, grads = _train_step(model, trajs, masks, halo, multiple)

    torch.testing.assert_close(logprobs, flat_logprobs)
    torch.testing.assert_close(loss, flat_loss)
    for name, grad in flat_grads.items():
        assert grad.abs().sum() > 0
        torch.testing.assert_close(grads[name], grad, msg=name)


def test_mtp_training_on_a_shared_bin_needs_the_loss_mask(rl_globals):
    """Over all tokens the MTP loss counts a shared prompt once, not once per sequence, so it
    refuses to train on such a bin when get_logprobs gets no mask. Forwards without gradients
    and bins without shared prefixes do not need one."""
    model = _PrefixMeanModel()
    trajs, masks = _rollouts()
    for halo, no_grad, refused in ((3, False, True), (3, True, False), (0, False, False)):
        tokens, position_ids, _, _, params = _pack(trajs, masks, halo)
        call = dict(sequence_packing=True, packed_seq_params=params[0], no_grad=no_grad)
        with pytest.raises(ValueError, match="loss_mask") if refused else nullcontext():
            rl_utils.get_logprobs(model, tokens, position_ids, **call)


def test_loss_mask_follows_the_context_parallel_partition(rl_globals, monkeypatch):
    """Under context parallelism the model gets the rows of the token mask that this rank holds."""
    tokens = torch.arange(1, 17)[None]
    mask = (torch.arange(15) % 3 > 0).float()[None]
    rows = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15])
    seen = {}

    def model(tokens, position_ids, attention_mask, **kwargs):
        seen.update(kwargs)
        return torch.zeros(1, tokens.shape[1], VOCAB)

    model.config = SimpleNamespace(flash_decode=False)
    model.pg_collection = SimpleNamespace(cp=object(), pp=None, tp=None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(rl_utils, "is_pp_last_stage", lambda group: False)
    monkeypatch.setattr(
        rl_utils,
        "_scatter_for_context_parallel",
        lambda tokens, position_ids, params, group: (
            tokens[:, rows],
            position_ids[:, rows],
            params,
            None,
            SimpleNamespace(partition_index=rows),
        ),
    )

    rl_utils.get_logprobs(model, tokens, tokens, loss_mask=mask)
    assert torch.equal(seen["loss_mask"], F.pad(mask, (1, 0))[:, rows])
    rl_utils.get_logprobs(model, tokens, tokens)
    assert seen["loss_mask"] is None


@pytest.mark.parametrize("share_prefixes", [False, True])
def test_training_step_passes_the_loss_mask_with_shared_prefixes(
    rl_globals, monkeypatch, share_prefixes
):
    """The training forward of train_rl.py gives get_logprobs the loss mask of the bin when the
    packer shares prefixes, so an MTP model trains on a bin with a dependent, and no mask
    otherwise."""
    with patch("logging.basicConfig"):  # train_rl.py reconfigures the root logger on import
        import train_rl

    model = _PrefixMeanModel()
    halo = model.config.mtp_num_layers + 1 if share_prefixes else 0
    tokens, position_ids, loss_mask, info, params = _pack(*_rollouts(), halo)
    assert bool(info.seq_prefix) == share_prefixes
    rl_config = RLConfig(
        rl_use_sequence_packing=True, rl_sequence_packing_share_prefixes=share_prefixes
    )
    packed = (tokens, None, None, loss_mask[:, 1:], position_ids, None, None)
    packed += (info.seq_starts[0], None, info.bin_seq_indices[0], params[0])
    monkeypatch.setattr(train_rl, "stimer", MagicMock())
    monkeypatch.setattr(train_rl, "get_timers", MagicMock)
    monkeypatch.setattr(train_rl, "get_rl_runtime_state", MagicMock)
    monkeypatch.setattr(train_rl, "get_run_config", lambda: SimpleNamespace(rl=rl_config))
    monkeypatch.setattr(train_rl, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(train_rl, "load_packed_data_by_index", lambda *args: packed)
    monkeypatch.setattr(train_rl, "calculate_grpo_loss", lambda **kwargs: (None,) * 6)

    # Without the mask the MTP loss refuses the bin that shares prefixes.
    train_rl.forward_step(iter([(torch.tensor(0),)]), model)
    # The model gets the mask of the tokens, which is the packer's loss mask.
    if share_prefixes:
        assert torch.equal(model.loss_mask, loss_mask)
    else:
        assert model.loss_mask is None


MODEL = dict(
    hidden_dropout=0.0,
    attention_dropout=0.0,
    batch_invariant_mode=False,
    mamba_kernel_backend="triton",
    gdp_backend="cudnn",
    cuda_graph_impl="local",
    cuda_graph_modules=[],
    moe_router_load_balancing_type="aux_loss",
    moe_aux_loss_coeff=1e-2,
)
ROUTER_GRAPH = dict(cuda_graph_modules=[CudaGraphModule.moe_router])
GLOBAL_LOSS = dict(moe_router_load_balancing_type=["aux_loss", "global_aux_loss"])


@pytest.mark.parametrize(
    "share_prefixes, skip_train, model, match",
    [
        (True, False, dict(hidden_dropout=0.1), "hidden dropout"),
        (True, False, dict(attention_dropout=0.1), "attention dropout"),
        (True, False, dict(batch_invariant_mode=True), "batch-invariant mode"),
        (True, False, dict(mamba_kernel_backend="cudnn"), "cuDNN Mamba"),
        (True, False, ROUTER_GRAPH, "MoE router"),
        (True, False, dict(GLOBAL_LOSS, moe_aux_loss_coeff=[1e-2, 1e-2]), "global_aux_loss"),
        (True, False, dict(GLOBAL_LOSS, moe_aux_loss_coeff=[1e-2, 0.0]), None),
        # Without local graphs no layer is built with a graph of its router.
        (True, False, dict(ROUTER_GRAPH, cuda_graph_impl="none"), None),
        (True, False, dict(cuda_graph_modules=[CudaGraphModule.attn]), None),
        # Without the option, and in a run that only evaluates, no bin shares a prefix.
        (False, False, dict(hidden_dropout=0.1), None),
        (True, True, dict(hidden_dropout=0.1), None),
    ],
)
def test_share_prefixes_model_validation(monkeypatch, share_prefixes, skip_train, model, match):
    """The RL setup refuses at launch the model settings that a bin with shared prefixes does
    not support: the first such bin reaches the model after the first rollouts."""
    model_config = SimpleNamespace(**{**MODEL, **model})
    run_config = SimpleNamespace(validation=SimpleNamespace(skip_train=skip_train))
    monkeypatch.setattr(training_setup, "get_args", SimpleNamespace)
    monkeypatch.setattr(training_setup, "get_run_config", lambda: run_config)
    monkeypatch.setattr(training_setup, "get_model_config", lambda chunk: model_config)
    monkeypatch.setattr(training_setup.mpu, "get_data_parallel_world_size", lambda: 1)
    for step in (
        "build_rl_inference_model",
        "load_reference_state_dict",
        "reinitialize_grpo_microbatch_calculator",
    ):
        monkeypatch.setattr(training_setup, step, MagicMock())
    rl_config = RLConfig(
        rl_use_sequence_packing=True, rl_sequence_packing_share_prefixes=share_prefixes
    )
    callback = training_setup.RLSetupCallback(rl_config, model_provider=None, model_type=None)
    with nullcontext() if match is None else pytest.raises(ValueError, match=match):
        callback.on_data_init_start(
            CallbackContext(model=[torch.nn.Identity()], optimizer=None, checkpointing_context={})
        )


@pytest.mark.parametrize(
    "backend, mixers, match",
    [
        ("cudnn", 1, "cuDNN gated delta product"),
        ("fla", 1, None),
        # cuDNN is the default backend of every config: a model without the mixer passes.
        ("cudnn", 0, None),
    ],
)
def test_share_prefixes_refuses_the_cudnn_gdp_backend(backend, mixers, match):
    """The launch check reads the backend only for a model that holds a gated delta product
    mixer, which refuses a bin with shared prefixes on the cuDNN backend."""
    config = SimpleNamespace(**{**MODEL, "gdp_backend": backend})
    # The check reads the class of a module only, so the mixer is not built.
    mixer = GatedDeltaProductMixer.__new__(GatedDeltaProductMixer)
    chunk = SimpleNamespace(modules=lambda: [torch.nn.Identity()] + [mixer] * mixers)
    with nullcontext() if match is None else pytest.raises(ValueError, match=match):
        training_setup.check_share_prefixes_model(config, [chunk])
