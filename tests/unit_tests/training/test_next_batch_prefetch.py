# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MCORE_FULL_CG_PREFETCH_BATCH: microbatches prefetched (and packed) while the full-iteration
CUDA graph replays are the ones each step would have read, in the same order, and training is
bit-identical with the switch on and off."""

import gc
import os
import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch

import megatron.core.full_cuda_graph as full_cuda_graph
import megatron.training.next_batch_prefetch as next_batch_prefetch
from megatron.core.datasets.data_schedule import (
    get_batch_on_this_rank_for_sequence_packing,
    schedule_global_batch_locally,
    wrap_data_iterator,
)
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, StaticBufferLoader
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.parallel_state import get_data_parallel_group
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import (
    RerunDataIterator,
    RerunMode,
    destroy_rerun_state_machine,
    initialize_rerun_state_machine,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_model_config
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.global_vars import (
    destroy_global_vars,
    get_args,
    initialize_runtime_services,
    set_args,
    set_run_config,
)
from megatron.training.next_batch_prefetch import NextBatchPrefetcher
from megatron.training.training import setup_model_and_optimizer, train_step
from tests.unit_tests.test_utilities import Utils

_NO_PACKING = SimpleNamespace(sequence_packing_scheduler=None)


@pytest.fixture
def rerun_machine(request):
    """A process-global rerun state machine in the requested mode."""
    destroy_rerun_state_machine()
    initialize_rerun_state_machine(mode=request.param)
    yield request.param
    destroy_rerun_state_machine()


class _FailingIterator:
    """Yields 0..n-1, then raises ``error`` on every further read."""

    def __init__(self, n, error):
        self.n, self.i, self.error = n, 0, error

    def __iter__(self):
        return self

    def __next__(self):
        if self.i == self.n:
            raise self.error
        self.i += 1
        return self.i - 1


def _read_steps(source, counts, prefetch):
    """Read counts[k] microbatches in step k the way train_step does.

    Returns, per step, what the step read (an exception's type name ends the step) and the
    rerun replay buffer after the reads.
    """
    data_iterator = RerunDataIterator(source)
    prefetcher = NextBatchPrefetcher()
    reads, buffers = [], []
    for step, count in enumerate(counts):
        data_iterator.advance()  # should_run_forward_backward, at the start of every step
        step_iterator = data_iterator
        if prefetch:
            step_iterator, packed = prefetcher.take(data_iterator, count)
            assert packed is None
        got = []
        try:
            for _ in range(count):
                got.append(next(step_iterator))
        except Exception as error:  # pylint: disable=broad-except
            got.append(type(error).__name__)
        reads.append(got)
        buffers.append(list(data_iterator.saved_microbatches))
        if prefetch and step + 1 < len(counts):
            # After the graph launch, with this step's microbatch count, as train_step does.
            prefetcher.prefetch(data_iterator, count, _NO_PACKING)
    return reads, buffers


@pytest.mark.parametrize(
    "rerun_machine", [RerunMode.VALIDATE_RESULTS, RerunMode.DISABLED], indirect=True
)
@pytest.mark.parametrize(
    "make_source, counts",
    [
        (lambda: iter(range(100)), [4] * 6),
        # The data ends inside a prefetch: the step that reads it gets StopIteration there.
        (lambda: iter(range(10)), [4] * 5),
        # The microbatch count changes: leftover prefetched microbatches stay queued, in order.
        (lambda: iter(range(100)), [3, 5, 2, 4, 4, 1]),
        # A data-loader error is raised where the step reads the failing microbatch.
        (lambda: _FailingIterator(6, RuntimeError("worker died")), [4] * 4),
    ],
)
def test_prefetched_reads_match_step_reads(rerun_machine, make_source, counts):
    expected_reads, expected_buffers = _read_steps(make_source(), counts, prefetch=False)
    reads, buffers = _read_steps(make_source(), counts, prefetch=True)
    assert reads == expected_reads
    assert buffers == expected_buffers
    if rerun_machine == RerunMode.DISABLED:
        assert all(not buffer for buffer in buffers)


@pytest.mark.parametrize("rerun_machine", [RerunMode.VALIDATE_RESULTS], indirect=True)
def test_no_prefetch_while_replaying_a_rerun(rerun_machine):
    data_iterator = RerunDataIterator(iter(range(100)))
    prefetcher = NextBatchPrefetcher()
    data_iterator.advance()
    first = [next(data_iterator) for _ in range(4)]
    data_iterator.rewind()  # a rerun of the step replays its microbatches
    prefetcher.prefetch(data_iterator, 4, _NO_PACKING)
    assert not prefetcher.pending()
    assert prefetcher.take(data_iterator, 4) == (data_iterator, None)
    assert [next(data_iterator) for _ in range(4)] == first


def test_changed_data_iterator_drops_prefetched_microbatches():
    old, new = iter(range(100)), iter(range(100, 200))
    prefetcher = NextBatchPrefetcher()
    prefetcher.prefetch(old, 4, _NO_PACKING)
    assert prefetcher.pending()
    assert prefetcher.take(new, 4) == (new, None)
    assert not prefetcher.pending()


def test_no_prefetcher_with_saved_data_loader_state(monkeypatch):
    """The data-loader state saved with a checkpoint (``dataloader_save``) would count prefetched
    microbatches as read: no prefetcher then."""
    monkeypatch.setattr(next_batch_prefetch, "FULL_CG_PREFETCH_BATCH", True)
    next_batch_prefetch.reset_next_batch_prefetcher()
    wrapper = object.__new__(FullCudaGraphWrapper)  # only its type is checked
    data_iterator = iter(range(100))

    def args(dataloader_save):
        return SimpleNamespace(
            rampup_batch_size=None,
            step_batch_size_schedule=None,
            hybrid_context_parallel=False,
            iterations_to_skip=[],
            perform_rl_step=False,
            dataloader_save=dataloader_save,
        )

    try:
        get = next_batch_prefetch.get_next_batch_prefetcher
        assert get(args("dataloader_state"), wrapper, data_iterator) is None
        for dataloader_save in (None, ""):
            prefetcher = get(args(dataloader_save), wrapper, data_iterator)
            assert isinstance(prefetcher, NextBatchPrefetcher), dataloader_save
    finally:
        next_batch_prefetch.reset_next_batch_prefetcher()


def test_failed_pack_ahead_raises(monkeypatch):
    """If packing ahead fails on a rank, the run stops with an error, chained from the failure,
    instead of packing that batch in its step on this rank alone (the other ranks would not join
    the collectives)."""
    monkeypatch.setattr(next_batch_prefetch, "_can_pack_locally", lambda config: True)
    # No model-parallel groups in this test: the group is only passed through.
    monkeypatch.setattr(
        next_batch_prefetch.parallel_state, "get_data_parallel_group", lambda **kwargs: None
    )

    def out_of_memory(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(next_batch_prefetch, "schedule_global_batch_locally", out_of_memory)
    prefetcher = NextBatchPrefetcher()
    config = SimpleNamespace(sequence_packing_scheduler="dp_balanced")
    with pytest.raises(RuntimeError) as raised:
        prefetcher.prefetch(iter(range(100)), 4, config)
    message = str(raised.value)
    assert message.startswith(
        "MCORE_FULL_CG_PREFETCH_BATCH: cannot schedule and pack the next global batch ahead"
    ), message
    assert "out of memory" in message
    cause = raised.value.__cause__
    assert isinstance(cause, RuntimeError) and str(cause) == "out of memory"


def test_full_cuda_graph_wrapper_runs_the_hook_after_training_calls(monkeypatch):
    """The hook runs after a training call's forward-backward (or graph launch) and before its
    deferred validations, and never after a validation call."""
    calls = []
    machine = SimpleNamespace(run_deferred_validations=lambda key: calls.append(f"validate {key}"))
    monkeypatch.setattr(full_cuda_graph, "get_rerun_state_machine", lambda: machine)
    monkeypatch.setattr(FullCudaGraphWrapper, "curr_iteration", {'training': 0, 'validation': 0})
    monkeypatch.setattr(FullCudaGraphWrapper, "cuda_graph", {'training': None, 'validation': None})
    monkeypatch.setattr(FullCudaGraphWrapper, "result", {'training': None, 'validation': None})
    wrapper = FullCudaGraphWrapper(
        lambda **kwargs: calls.append("forward_backward"), cuda_graph_warmup_steps=10
    )
    wrapper.after_training_launch = lambda: calls.append("hook")
    kwargs = dict(model=[torch.nn.Linear(1, 1)], data_iterator=None, num_microbatches=1)
    wrapper(forward_only=False, seq_length=1, **kwargs)
    wrapper(forward_only=True, seq_length=1, **kwargs)
    assert calls == [
        "forward_backward",
        "hook",
        "validate training",
        "forward_backward",
        "validate validation",
    ]


def _varlen_sample(index, length, padding, vocab=512):
    """One unpacked sample as VarlenDataset emits it (CPU tensors)."""
    generator = torch.Generator().manual_seed(1000 + index)
    tokens = torch.randint(0, vocab, (length,), generator=generator, dtype=torch.int64)
    loss_mask = torch.ones(length, dtype=torch.float32)
    loss_mask[length - padding :] = 0.0
    return {
        'tokens': tokens,
        'labels': torch.roll(tokens, -1),
        'loss_mask': loss_mask,
        'position_ids': torch.arange(length, dtype=torch.int64),
        'original_seq_len': torch.tensor([length - padding], dtype=torch.int32),
        'padded_seq_len': torch.tensor([length], dtype=torch.int32),
    }


def _prepacked_sample(index, lengths, vocab=512):
    """One pre-packed sample as SFTDataset emits it: sub-sequences and their cu_seqlens."""
    total = sum(lengths)
    generator = torch.Generator().manual_seed(2000 + index)
    tokens = torch.randint(0, vocab, (total,), generator=generator, dtype=torch.int64)
    cu_seqlens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)), dtype=torch.int32)
    return {
        'tokens': tokens,
        'labels': torch.roll(tokens, -1),
        'loss_mask': torch.ones(total, dtype=torch.float32),
        'position_ids': torch.cat([torch.arange(n) for n in lengths]),
        'cu_seqlens': cu_seqlens,
    }


def _pinned(item):
    return [{key: value.pin_memory() for key, value in sample.items()} for sample in item]


def _global_batch(kind, num_items, cp_size):
    """The raw microbatches of one global batch, identical on every rank (data-parallel size 1),
    each a list of one sample (identity collate), in pinned memory like the data loader's."""
    unit = 2 * cp_size
    items = []
    for i in range(num_items):
        if kind == "varlen":
            length = unit * (4 + (i * 37) % 60)
            items.append([_varlen_sample(i, length, padding=i % 3)])
        else:
            lengths = [unit * (2 + (i * 13 + j * 7) % 20) for j in range(1 + i % 3)]
            items.append([_prepacked_sample(i, lengths)])
    return [_pinned(item) for item in items]


@pytest.mark.parametrize("kind", ["varlen", "prepacked"])
def test_local_schedule_matches_wrap_data_iterator(kind):
    """With data-parallel size 1, scheduling without collectives on a side stream gives the
    packed microbatches of wrap_data_iterator bit for bit, without waiting for the busy current
    stream."""
    cp_size = Utils.world_size
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        config = SimpleNamespace(
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=256,
            virtual_pipeline_model_parallel_size=None,
            microbatch_group_size_per_vp_stage=None,
        )
        num_items = 24
        # Both paths unpack the samples in place: give each its own copy.
        expected_iterator, expected_count, expected_sum, expected_square_sum = wrap_data_iterator(
            RerunDataIterator(iter(_global_batch(kind, num_items, cp_size))), config, num_items
        )
        expected = [next(expected_iterator) for _ in range(expected_count)]
        assert expected_count > 1 and any(sample['cu_seqlens'].numel() > 2 for sample in expected)

        side = torch.cuda.Stream()
        torch.cuda.synchronize()
        torch.cuda._sleep(2_000_000_000)  # keeps the current stream busy for about a second
        busy = torch.cuda.Event()
        busy.record()
        with torch.cuda.stream(side):
            samples, count, seqlen_sum, square_sum = schedule_global_batch_locally(
                _global_batch(kind, num_items, cp_size),
                config,
                get_data_parallel_group(with_context_parallel=True),
                torch.cuda.current_device(),
            )
        # The host got here without waiting for the current stream.
        assert not busy.query()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        assert (count, seqlen_sum, square_sum) == (
            expected_count,
            expected_sum,
            expected_square_sum,
        )
        assert type(count) is int and type(seqlen_sum) is float and type(square_sum) is float
        for got, want in zip(samples, expected):
            assert list(got.keys()) == list(want.keys())
            for key, value in want.items():
                assert got[key].is_cuda and got[key].dtype == value.dtype, key
                assert torch.equal(got[key], value), key
    finally:
        Utils.destroy_model_parallel()


# ---- train_step trajectories with the full-iteration CUDA graph ----

_SEED = 1234
_SEQ = 256
_VOCAB = 512
_HIDDEN = 64
_STEPS = 7
_MICROBATCHES_PER_RANK = 8


class _Samples(torch.utils.data.Dataset):
    """Deterministic per-index samples.

    Packed: VarlenDataset's unpacked dicts, alternately a quarter and three quarters of the
    sequence length with 0-2 padding tokens, which the scheduler packs into full sequences.
    Unpacked: fixed-length dicts that the default collate stacks.
    """

    def __init__(self, packed, num_samples=4096):
        self.packed, self.num_samples = packed, num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if self.packed:
            length = _SEQ // 4 if idx % 2 == 0 else 3 * _SEQ // 4
            return _varlen_sample(idx, length, padding=idx % 3, vocab=_VOCAB)
        sample = _varlen_sample(idx, _SEQ, padding=idx % 5, vocab=_VOCAB)
        return {key: sample[key] for key in ('tokens', 'labels', 'loss_mask', 'position_ids')}


class _TinyLM(MegatronModule):
    """Token, position and THD-segment embeddings, a mixing layer and the vocabulary projection.

    Its per-token loss depends on every input of a microbatch (tokens, labels, loss mask,
    positions and the packing boundaries) and its kernels are deterministic run to run.
    """

    def __init__(self, config):
        super().__init__(config=config)
        self.pg_collection = None
        self.embedding = torch.nn.Embedding(_VOCAB, _HIDDEN)
        self.position = torch.nn.Embedding(_SEQ, _HIDDEN)
        self.segment = torch.nn.Embedding(4, _HIDDEN)
        self.mix = torch.nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.output = torch.nn.Linear(_HIDDEN, _VOCAB, bias=False)

    def set_input_tensor(self, input_tensor):
        """No pipeline parallelism."""

    def forward(self, tokens, position_ids, labels, segment_ids):
        hidden = self.embedding(tokens) + self.position(position_ids) + self.segment(segment_ids)
        logits = self.output(torch.tanh(self.mix(hidden)))
        losses = torch.nn.functional.cross_entropy(
            logits.view(-1, _VOCAB), labels.view(-1), reduction='none'
        )
        return losses.view_as(labels)


def _model_provider(pre_process=True, post_process=True, **kwargs):
    return _TinyLM(core_transformer_config_from_args(get_args()))


def _loss_func(loss_mask, output_tensor):
    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    return (
        loss,
        num_tokens,
        {'lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])},
    )


def _forward_step(data_iterator, model):
    if get_args().sequence_packing_scheduler is not None:
        tokens, labels, loss_mask, _, position_ids, packed_seq_params, _ = (
            get_batch_on_this_rank_for_sequence_packing(data_iterator, cp_layout="contiguous")
        )
        boundaries = packed_seq_params.cu_seqlens_q_padded[1:].contiguous()
        positions = torch.arange(tokens.numel(), device=tokens.device, dtype=boundaries.dtype)
        segment_ids = torch.searchsorted(boundaries, positions, right=True).view_as(tokens) % 4
    else:
        batch = next(data_iterator)
        tokens, labels, loss_mask, position_ids = (
            batch[key].cuda(non_blocking=True)
            for key in ('tokens', 'labels', 'loss_mask', 'position_ids')
        )
        segment_ids = torch.zeros_like(tokens)
    return model(tokens, position_ids, labels, segment_ids), partial(_loss_func, loss_mask)


def _prepare_full_graph_inputs(
    data_iterator, model, num_microbatches, *, static_loader, forward_only, capture_pending
):
    """A model input hook, as V4.1's symmetric Engram full graph has: it reads the step's
    microbatches itself and loads them into the graph's static inputs."""
    stage = 'validation' if forward_only else 'training'
    if isinstance(data_iterator, list):  # One model chunk, as prepare_v41_full_graph_inputs.
        (data_iterator,) = data_iterator
    loaded = [static_loader(next(data_iterator), stage, i) for i in range(num_microbatches)]
    return [iter(loaded)]


def _forward_step_with_input_hook(data_iterator, model):
    return _forward_step(data_iterator, model)


_forward_step_with_input_hook.prepare_full_graph_inputs = _prepare_full_graph_inputs


def _setup_args(packing, layout):
    destroy_global_vars()
    destroy_num_microbatches_calculator()
    sys.argv = ['test_next_batch_prefetch.py']
    args = parse_args()
    world = Utils.world_size
    cp_size = world if layout == "cp" else 1
    args.num_layers = 1
    args.hidden_size = _HIDDEN
    args.ffn_hidden_size = 2 * _HIDDEN
    args.num_attention_heads = 4
    args.padded_vocab_size = _VOCAB
    args.seq_length = _SEQ
    args.max_position_embeddings = _SEQ
    args.micro_batch_size = 1
    args.global_batch_size = _MICROBATCHES_PER_RANK * (world // cp_size)
    args.tensor_model_parallel_size = 1
    args.pipeline_model_parallel_size = 1
    args.context_parallel_size = cp_size
    args.train_iters = _STEPS
    args.lr = 1e-2
    args.lr_decay_style = 'constant'
    args.clip_grad = 1.0
    args.optimizer = 'adam'
    args.use_distributed_optimizer = True
    args.overlap_grad_reduce = True
    args.calculate_per_token_loss = True
    args.check_for_nan_in_loss_and_grad = False
    args.rerun_mode = 'validate_results'
    args.cuda_graph_impl = 'full_iteration'
    args.cuda_graph_warmup_steps = 2
    args.num_workers = 8
    args.dataloader_type = 'single'
    if packing:
        args.use_varlen_dataset = True
        args.sequence_packing_scheduler = 'dp_balanced'
        args.max_seqlen_per_dp_cp_rank = _SEQ // cp_size
    validate_args(args)
    set_args(args)
    set_run_config(pretrain_cfg_container_from_args(args))
    initialize_runtime_services(args, build_tokenizer=False, training=True)
    return args


def _clone_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clone_tensors(item) for item in value]
    return value


_ORIGINAL_PREFETCH = NextBatchPrefetcher.prefetch
_ORIGINAL_TAKE = NextBatchPrefetcher.take


def _trajectory(monkeypatch, *, prefetch, packing, layout, input_hook=False):
    """Train _STEPS steps through train_step; return per-step records, final parameters and
    what the prefetcher did."""
    monkeypatch.setattr(next_batch_prefetch, "FULL_CG_PREFETCH_BATCH", prefetch)
    next_batch_prefetch.reset_next_batch_prefetcher()
    events = {"prefetch": 0, "packed_ahead": 0, "taken": 0}

    def counting_prefetch(self, *args, **kwargs):
        events["prefetch"] += 1
        return _ORIGINAL_PREFETCH(self, *args, **kwargs)

    def counting_take(self, data_iterator, num_microbatches):
        queued = len(self._queue)
        result = _ORIGINAL_TAKE(self, data_iterator, num_microbatches)
        events["taken"] += queued
        events["packed_ahead"] += result[1] is not None
        return result

    monkeypatch.setattr(NextBatchPrefetcher, "prefetch", counting_prefetch)
    monkeypatch.setattr(NextBatchPrefetcher, "take", counting_take)

    cp_size = Utils.world_size if layout == "cp" else 1
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    args = _setup_args(packing, layout)
    destroy_rerun_state_machine()
    initialize_rerun_state_machine(mode=RerunMode.VALIDATE_RESULTS)
    torch.manual_seed(_SEED)
    model_parallel_cuda_manual_seed(
        _SEED, te_rng_tracker=args.te_rng_tracker, use_cudagraphable_rng=True, force_reset_rng=True
    )
    model, optimizer, scheduler = setup_model_and_optimizer(
        ModelType.encoder_or_decoder,
        _model_provider,
        # No model config: setup_model_and_optimizer then builds the model with the provider.
        cfg_container=pretrain_cfg_container_from_args(args),
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    config = get_model_config(model[0])
    config.grad_scale_func = optimizer.scale_loss
    config.no_sync_func = model[0].no_sync
    config.finalize_model_grads_func = finalize_model_grads
    loader = build_pretraining_data_loader(_Samples(packing), consumed_samples=0)
    data_iterator = RerunDataIterator(iter(loader))
    forward_backward_func = FullCudaGraphWrapper(
        get_forward_backward_func(), cuda_graph_warmup_steps=args.cuda_graph_warmup_steps
    )
    records = []
    try:
        for iteration in range(_STEPS):
            loss_dict, skipped_iter, _, should_exit, _, grad_norm, *_ = train_step(
                _forward_step_with_input_hook if input_hook else _forward_step,
                data_iterator,
                model,
                optimizer,
                scheduler,
                config,
                forward_backward_func,
                iteration=iteration,
            )
            torch.cuda.synchronize()
            assert not skipped_iter and not should_exit
            records.append(
                {
                    "loss": loss_dict['lm loss'].detach().clone(),
                    "grad_norm": grad_norm,
                    "inputs": _clone_tensors(StaticBufferLoader.static_buffers['training']),
                    "replay_buffer": _clone_tensors(data_iterator.saved_microbatches),
                }
            )
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None
        parameters = [param.detach().clone() for param in model[0].parameters()]
    finally:
        torch.cuda.synchronize()
        data_iterator.iterable._shutdown_workers()
        forward_backward_func.reset_cuda_graph()
        StaticBufferLoader.static_buffers = {'training': [], 'validation': []}
        next_batch_prefetch.reset_next_batch_prefetcher()
        destroy_rerun_state_machine()
        destroy_global_vars()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
        del model, optimizer, scheduler
        gc.collect()
    return records, parameters, events


def _assert_same(got, want, where):
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor) and got.dtype == want.dtype, where
        assert torch.equal(got, want), where
    elif isinstance(want, dict):
        assert list(got.keys()) == list(want.keys()), where
        for key in want:
            _assert_same(got[key], want[key], f"{where}.{key}")
    elif isinstance(want, list):
        assert len(got) == len(want), where
        for i, (got_item, want_item) in enumerate(zip(got, want)):
            _assert_same(got_item, want_item, f"{where}[{i}]")
    else:
        assert got == want, where


@pytest.mark.parametrize(
    "packing, layout, input_hook",
    [(True, "dp", False), (True, "cp", False), (False, "dp", False), (True, "cp", True)],
    ids=["packed-dp", "packed-cp", "unpacked-dp", "packed-cp-input-hook"],
)
def test_train_step_trajectory_bit_identical(monkeypatch, packing, layout, input_hook):
    """The same losses, gradient norms, graph inputs, rerun replay buffers and parameters for every
    step, with the data loader's 8 workers, eager warmup steps, the capture and the replays; also
    when a model input hook (``prepare_full_graph_inputs``) loads the static inputs."""
    if layout == "cp" and Utils.world_size == 1:
        pytest.skip("the CP layout equals the DP layout on one rank")
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    want_records, want_parameters, off_events = _trajectory(
        monkeypatch, prefetch=False, packing=packing, layout=layout, input_hook=input_hook
    )
    got_records, got_parameters, on_events = _trajectory(
        monkeypatch, prefetch=True, packing=packing, layout=layout, input_hook=input_hook
    )
    for step, (got, want) in enumerate(zip(got_records, want_records)):
        _assert_same(got, want, f"step {step}")
    _assert_same(got_parameters, want_parameters, "parameters")
    assert off_events == {"prefetch": 0, "packed_ahead": 0, "taken": 0}
    # Every step prefetched the next one; every step after the first read only prefetched
    # microbatches; the batch is packed ahead exactly where no collective is needed.
    assert on_events["prefetch"] == _STEPS
    assert on_events["taken"] == (_STEPS - 1) * _MICROBATCHES_PER_RANK
    data_parallel_size = 1 if layout == "cp" else Utils.world_size
    packs_ahead = packing and data_parallel_size == 1
    assert on_events["packed_ahead"] == (_STEPS - 1 if packs_ahead else 0)
