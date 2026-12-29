# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for reading the next training step's batches during the optimizer step."""

from argparse import ArgumentParser
from collections import deque
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode
from megatron.training import arguments
from megatron.training import training as training_mod
from megatron.training.datasets.data_samplers import (
    MegatronPretrainingRandomSampler,
    MegatronPretrainingSampler,
)
from megatron.training.datasets.prefetch import (
    PrefetchIterator,
    enable_batch_prefetch,
    prefetch_batches,
)


class CountingSource:
    """Iterator over `items` that records how many reads it served.

    An item that is an exception is raised instead of returned, and reading on past the end
    raises StopIteration, so tests can check that errors and exhaustion stay in order.
    """

    supports_batch_prefetch = True

    def __init__(self, items) -> None:
        self.items = list(items)
        self.reads = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.reads >= len(self.items):
            self.reads += 1
            raise StopIteration
        item = self.items[self.reads]
        self.reads += 1
        if isinstance(item, Exception):
            raise item
        return item


class StatefulSource(CountingSource):
    """Source that checkpoints its own position, like an external dataloader with save_state."""

    def save_state(self):
        return {"reads": self.reads}


class _RandomSampleDataset(Dataset):
    """Dataset whose samples draw from the process RNG when fetched in-process."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        return index, torch.randint(0, 10**6, (4,))


class _DeterministicSampleDataset(Dataset):
    """Dataset returning deterministic tensors for parent-process transform tests."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        return index, torch.full((4,), index, dtype=torch.int64)


class _OpaqueIteratorWrapper:
    """Custom iterator object wrapping a DataLoader without opting into batch prefetch."""

    def __init__(self, loader: DataLoader, add_parent_noise: bool = False) -> None:
        self._it = iter(loader)
        self._add_parent_noise = add_parent_noise

    def __iter__(self):
        return self

    def __next__(self):
        idx, vals = next(self._it)
        if self._add_parent_noise:
            vals = vals + torch.randint(0, 10**6, vals.shape)
        return idx, vals


class _RandomBatchSampler:
    """Custom batch sampler drawing indices from parent CPU RNG (unsafe for read-ahead)."""

    def __init__(self, size: int, num_batches: int) -> None:
        self.size = size
        self.num_batches = num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            yield [int(torch.randint(0, self.size, (1,)).item())]

    def __len__(self) -> int:
        return self.num_batches


def _make_loader(
    consumed_samples: int,
    num_workers: int,
    random_dataset: bool = True,
    *,
    dataloader_type: str = "single",
    dataset_size: int = 20,
    generator: torch.Generator | None = None,
    use_default_generator: bool = False,
    persistent_workers: bool = False,
) -> DataLoader:
    if not use_default_generator and generator is None:
        generator = torch.Generator()
        generator.manual_seed(0)
    dataset = (
        _RandomSampleDataset(dataset_size)
        if random_dataset
        else _DeterministicSampleDataset(dataset_size)
    )
    if dataloader_type == "cyclic":
        batch_sampler = MegatronPretrainingRandomSampler(
            dataset=dataset,
            total_samples=dataset_size,
            consumed_samples=consumed_samples,
            micro_batch_size=1,
            data_parallel_rank=0,
            data_parallel_size=1,
            data_sharding=False,
        )
    else:
        batch_sampler = MegatronPretrainingSampler(
            total_samples=dataset_size,
            consumed_samples=consumed_samples,
            micro_batch_size=1,
            data_parallel_rank=0,
            data_parallel_size=1,
        )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        generator=generator,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )


def _add_parent_random_noise(batch: tuple[torch.Tensor, torch.Tensor]):
    idx, vals = batch
    return idx, vals + torch.randint(0, 10**6, vals.shape)


def _make_dataloader_iterator(
    source_kind: str, consumed_samples: int, num_workers: int = 0
) -> RerunDataIterator:
    if source_kind == "single":
        source = iter(_make_loader(consumed_samples, num_workers, dataloader_type="single"))
    elif source_kind == "cyclic":
        source = iter(
            training_mod.cyclic_iter(
                _make_loader(consumed_samples, num_workers, dataloader_type="cyclic")
            )
        )
    elif source_kind == "external_map":
        source = map(lambda batch: batch, _make_loader(consumed_samples, num_workers=0))
    elif source_kind == "external_wrapper_obj":
        source = _OpaqueIteratorWrapper(_make_loader(consumed_samples, num_workers=0))
    elif source_kind == "external_lazy_gen":

        def _lazy_gen():
            loader = _make_loader(consumed_samples, num_workers=0)
            yield from loader

        source = _lazy_gen()
    elif source_kind == "external_multi_worker_map_transform":
        source = map(
            _add_parent_random_noise,
            _make_loader(consumed_samples, num_workers=1, random_dataset=False),
        )
    elif source_kind == "external_multi_worker_gen_transform":

        def _transform_gen():
            for batch in _make_loader(consumed_samples, num_workers=1, random_dataset=False):
                yield _add_parent_random_noise(batch)

        source = _transform_gen()
    elif source_kind == "external_multi_worker_obj_transform":
        source = _OpaqueIteratorWrapper(
            _make_loader(consumed_samples, num_workers=1, random_dataset=False),
            add_parent_noise=True,
        )
    else:
        raise ValueError(f"Unknown source_kind: {source_kind}")
    return RerunDataIterator(source)


class TestPrefetchIterator:
    def test_passes_through_without_prefetch(self):
        assert list(PrefetchIterator(CountingSource(range(3)))) == [0, 1, 2]

    def test_prefetch_reads_exactly_the_requested_depth(self):
        source = CountingSource(range(10))
        it = PrefetchIterator(source)

        it.prefetch(3)
        assert source.reads == 3
        it.prefetch(3)
        assert source.reads == 3, "a full buffer must not read further"
        assert next(it) == 0
        it.prefetch(3)
        assert source.reads == 4
        it.prefetch(0)
        assert source.reads == 4

    def test_default_depth_is_the_number_consumed_since_the_last_prefetch(self):
        source = CountingSource(range(20))
        it = PrefetchIterator(source)

        it.prefetch()
        assert source.reads == 0, "nothing consumed yet, nothing to read ahead"
        assert [next(it) for _ in range(3)] == [0, 1, 2]
        it.prefetch()
        assert source.reads == 6
        assert [next(it) for _ in range(5)] == [3, 4, 5, 6, 7]
        it.prefetch()
        assert source.reads == 13
        it.prefetch()
        assert source.reads == 13, "no reads since the last prefetch, so no further read-ahead"

    def test_interleaved_prefetch_preserves_order(self):
        it = PrefetchIterator(CountingSource(range(30)))
        consumed = []
        for num_microbatches in [3, 3, 5, 2, 4]:
            consumed += [next(it) for _ in range(num_microbatches)]
            it.prefetch()
        assert consumed == list(range(17))

    def test_exhaustion_is_raised_after_buffered_items(self):
        source = CountingSource(range(2))
        it = PrefetchIterator(source)

        it.prefetch(5)
        it.prefetch(5)
        assert source.reads == 3, "prefetch must stop at the first StopIteration"
        assert next(it) == 0
        assert next(it) == 1
        with pytest.raises(StopIteration):
            next(it)

    def test_error_is_raised_at_its_position_and_reading_resumes(self):
        error = ValueError("corrupt sample")
        source = CountingSource([0, 1, error, 3])
        it = PrefetchIterator(source)

        it.prefetch(4)
        assert source.reads == 3, "prefetch must not read past an error"
        assert next(it) == 0
        assert next(it) == 1
        with pytest.raises(ValueError) as raised:
            next(it)
        assert raised.value is error
        assert next(it) == 3, "the source is read again once the held error was delivered"

    def test_held_stop_iteration_is_delivered_once(self):
        queue = deque([0])

        class QueueSource:
            def __next__(self):
                if not queue:
                    raise StopIteration
                return queue.popleft()

        it = PrefetchIterator(QueueSource())
        it.prefetch(2)
        assert next(it) == 0
        with pytest.raises(StopIteration):
            next(it)
        queue.append(1)
        assert next(it) == 1, "a source that can be read again after StopIteration still works"

    def test_keyboard_interrupt_is_not_held(self):
        class InterruptedSource:
            def __next__(self):
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            PrefetchIterator(InterruptedSource()).prefetch(1)


class TestEnableAndPrefetchBatches:
    @pytest.mark.parametrize("data_iterator", [None, [], [None, None], iter(range(3))])
    def test_ignores_anything_but_rerun_iterators(self, data_iterator):
        enable_batch_prefetch(data_iterator)
        prefetch_batches(data_iterator)
        if hasattr(data_iterator, "__next__"):
            assert next(data_iterator) == 0

    def test_prefetch_without_enable_is_a_no_op(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)
        next(rerun_iterator)

        prefetch_batches(rerun_iterator)

        assert rerun_iterator.iterable is source
        assert source.reads == 1

    def test_wraps_below_the_rerun_iterator_and_reads_one_step_ahead(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        enable_batch_prefetch(rerun_iterator)
        assert isinstance(rerun_iterator.iterable, PrefetchIterator)
        assert rerun_iterator.iterable.source is source
        assert source.reads == 0, "enabling must not read"

        assert [next(rerun_iterator), next(rerun_iterator)] == [0, 1]
        prefetch_batches(rerun_iterator)
        assert source.reads == 4
        assert [next(rerun_iterator) for _ in range(3)] == [2, 3, 4]

    def test_enabling_is_idempotent(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        enable_batch_prefetch(rerun_iterator)
        wrapper = rerun_iterator.iterable
        enable_batch_prefetch(rerun_iterator)

        assert rerun_iterator.iterable is wrapper
        assert wrapper.source is source

    def test_training_loop_sees_the_unprefetched_sequence(self):
        rerun_iterator = RerunDataIterator(CountingSource(range(40)))
        enable_batch_prefetch(rerun_iterator)
        consumed = []
        # Changing microbatch counts (batch-size ramp-up) only change how far ahead it reads.
        for num_microbatches in [2, 2, 4, 4, 6, 6]:
            consumed += [next(rerun_iterator) for _ in range(num_microbatches)]
            prefetch_batches(rerun_iterator)
        assert consumed == list(range(24))

    def test_ranks_that_do_not_read_never_read_ahead(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)
        enable_batch_prefetch(rerun_iterator)

        for _ in range(3):
            prefetch_batches(rerun_iterator)

        assert source.reads == 0

    def test_leaves_stateful_sources_alone(self):
        source = StatefulSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        with pytest.warns(UserWarning, match="save_state"):
            enable_batch_prefetch(rerun_iterator)
        next(rerun_iterator)
        prefetch_batches(rerun_iterator)

        assert rerun_iterator.iterable is source
        assert source.reads == 1
        assert rerun_iterator.iterable.save_state() == {"reads": 1}

    @pytest.mark.parametrize(
        "source_kind",
        [
            "single",
            "cyclic",
            "external_map",
            "external_wrapper_obj",
            "external_lazy_gen",
            "external_multi_worker_map_transform",
            "external_multi_worker_gen_transform",
            "external_multi_worker_obj_transform",
        ],
    )
    def test_leaves_in_process_and_opaque_external_sources_alone_for_checkpoint_resume(
        self, source_kind
    ):
        torch.manual_seed(1234)
        continuous = _make_dataloader_iterator(source_kind, consumed_samples=0, num_workers=0)

        with pytest.warns(UserWarning, match="supports_batch_prefetch"):
            enable_batch_prefetch(continuous)
        assert not isinstance(continuous.iterable, PrefetchIterator)

        # Step 1 followed by prefetch and a checkpoint of RNG state + consumed_samples.
        _ = [next(continuous) for _ in range(2)]
        prefetch_batches(continuous)
        saved_rng_state = torch.get_rng_state()

        continuous_step2 = [next(continuous) for _ in range(2)]

        # Resume from consumed_samples=2 with the saved RNG state.
        torch.set_rng_state(saved_rng_state)
        resumed = _make_dataloader_iterator(source_kind, consumed_samples=2, num_workers=0)
        with pytest.warns(UserWarning, match="supports_batch_prefetch"):
            enable_batch_prefetch(resumed)
        resumed_step2 = [next(resumed) for _ in range(2)]

        for (c_idx, c_vals), (r_idx, r_vals) in zip(continuous_step2, resumed_step2):
            assert torch.equal(c_idx, r_idx)
            assert torch.equal(c_vals, r_vals)

    def test_leaves_opaque_external_iterator_alone_without_opt_in(self):
        source = iter(range(10))
        rerun_iterator = RerunDataIterator(source)

        with pytest.warns(UserWarning, match="supports_batch_prefetch"):
            enable_batch_prefetch(rerun_iterator)
        assert rerun_iterator.iterable is source

    @pytest.mark.parametrize("dataloader_type", ["single", "cyclic"])
    def test_wraps_multi_worker_dataloader(self, dataloader_type):
        rerun_iterator = _make_dataloader_iterator(
            dataloader_type, consumed_samples=0, num_workers=1
        )
        enable_batch_prefetch(rerun_iterator)
        assert isinstance(rerun_iterator.iterable, PrefetchIterator)
        first = next(rerun_iterator)
        prefetch_batches(rerun_iterator)
        second = next(rerun_iterator)
        if dataloader_type == "single":
            assert first[0].item() == 0
            assert second[0].item() == 1
        else:
            assert first[0].item() != second[0].item()

    def test_multi_worker_random_batch_sampler_with_validation_is_not_wrapped(self):
        def _run(enable_prefetch: bool):
            torch.manual_seed(1234)
            own_gen = torch.Generator()
            own_gen.manual_seed(0)
            train_loader = DataLoader(
                _DeterministicSampleDataset(1000),
                batch_sampler=_RandomBatchSampler(size=1000, num_batches=10),
                num_workers=1,
                generator=own_gen,
            )
            valid_loader = _make_loader(consumed_samples=0, num_workers=0, random_dataset=True)
            train_iter = RerunDataIterator(iter(train_loader))
            valid_iter = iter(valid_loader)
            if enable_prefetch:
                with pytest.warns(UserWarning, match="supports_batch_prefetch"):
                    enable_batch_prefetch(train_iter)
                assert not isinstance(train_iter.iterable, PrefetchIterator)

            train_samples = []
            valid_samples = []
            for _ in range(3):
                train_samples.extend(next(train_iter)[0].item() for _ in range(2))
                if enable_prefetch:
                    prefetch_batches(train_iter)
                valid_samples.append(next(valid_iter)[1].clone())
            return train_samples, valid_samples, torch.get_rng_state()

        off_train, off_valid, off_rng = _run(enable_prefetch=False)
        on_train, on_valid, on_rng = _run(enable_prefetch=True)
        assert on_train == off_train
        for off_v, on_v in zip(off_valid, on_valid):
            assert torch.equal(on_v, off_v)
        assert torch.equal(on_rng, off_rng)

    @pytest.mark.parametrize("generator", [None, torch.default_generator])
    def test_cyclic_default_generator_epoch_wrap_is_not_wrapped(self, generator):
        def _run(enable_prefetch: bool):
            torch.manual_seed(1234)
            loader = _make_loader(
                consumed_samples=0,
                num_workers=1,
                random_dataset=False,
                dataloader_type="cyclic",
                dataset_size=4,
                generator=generator,
                use_default_generator=generator is None,
            )
            train_iter = RerunDataIterator(iter(training_mod.cyclic_iter(loader)))
            if enable_prefetch:
                with pytest.warns(UserWarning, match="supports_batch_prefetch"):
                    enable_batch_prefetch(train_iter)
                assert not isinstance(train_iter.iterable, PrefetchIterator)

            batches = []
            parent_draws = []
            for _ in range(3):
                batches.extend(next(train_iter)[0].item() for _ in range(2))
                if enable_prefetch:
                    prefetch_batches(train_iter)
                parent_draws.append(torch.randint(0, 10**6, (4,)))
            return batches, parent_draws, torch.get_rng_state()

        off_batches, off_draws, off_rng = _run(enable_prefetch=False)
        on_batches, on_draws, on_rng = _run(enable_prefetch=True)
        assert on_batches == off_batches
        for off_d, on_d in zip(off_draws, on_draws):
            assert torch.equal(on_d, off_d)
        assert torch.equal(on_rng, off_rng)

    @pytest.mark.parametrize(
        ("dataloader_type", "persistent_workers"),
        [("single", False), ("cyclic", False), ("cyclic", True)],
    )
    def test_safe_repo_loader_preserves_batches_and_parent_rng_with_validation_and_epoch_wrap(
        self, dataloader_type, persistent_workers
    ):
        def _run(enable_prefetch: bool):
            torch.manual_seed(1234)
            train_loader = _make_loader(
                consumed_samples=0,
                num_workers=1,
                random_dataset=True,
                dataloader_type=dataloader_type,
                dataset_size=4 if dataloader_type == "cyclic" else 12,
                persistent_workers=persistent_workers,
            )
            valid_loader = _make_loader(consumed_samples=0, num_workers=0, random_dataset=True)
            train_source = (
                training_mod.cyclic_iter(train_loader)
                if dataloader_type == "cyclic"
                else train_loader
            )
            train_iter = RerunDataIterator(iter(train_source))
            valid_iter = iter(valid_loader)
            if enable_prefetch:
                enable_batch_prefetch(train_iter)
                assert isinstance(train_iter.iterable, PrefetchIterator)

            train_batches = []
            valid_batches = []
            parent_draws = []
            # 3 steps x 2 microbatches = 6 batches, crossing epoch 0 -> 1 for cyclic (size 4).
            for _ in range(3):
                for _ in range(2):
                    idx, vals = next(train_iter)
                    train_batches.append((idx.item(), vals.clone()))
                if enable_prefetch:
                    prefetch_batches(train_iter)
                valid_batches.append(next(valid_iter)[1].clone())
                parent_draws.append(torch.randint(0, 10**6, (4,)))
            return train_batches, valid_batches, parent_draws, torch.get_rng_state()

        off_train, off_valid, off_draws, off_rng = _run(enable_prefetch=False)
        on_train, on_valid, on_draws, on_rng = _run(enable_prefetch=True)
        for (off_idx, off_vals), (on_idx, on_vals) in zip(off_train, on_train):
            assert on_idx == off_idx
            assert torch.equal(on_vals, off_vals)
        for off_v, on_v in zip(off_valid, on_valid):
            assert torch.equal(on_v, off_v)
        for off_d, on_d in zip(off_draws, on_draws):
            assert torch.equal(on_d, off_d)
        assert torch.equal(on_rng, off_rng)

    @pytest.mark.parametrize("dataloader_type", ["single", "cyclic"])
    def test_allow_repo_dataloaders_false_requires_explicit_opt_in(self, dataloader_type):
        rerun_iterator = _make_dataloader_iterator(
            dataloader_type, consumed_samples=0, num_workers=1
        )
        with pytest.warns(UserWarning, match="supports_batch_prefetch"):
            enable_batch_prefetch(rerun_iterator, allow_repo_dataloaders=False)
        assert not isinstance(rerun_iterator.iterable, PrefetchIterator)

        opted_in = RerunDataIterator(CountingSource(range(4)))
        enable_batch_prefetch(opted_in, allow_repo_dataloaders=False)
        assert isinstance(opted_in.iterable, PrefetchIterator)

        stateful = RerunDataIterator(StatefulSource(range(4)))
        with pytest.warns(UserWarning, match="save_state"):
            enable_batch_prefetch(stateful, allow_repo_dataloaders=False)
        assert not isinstance(stateful.iterable, PrefetchIterator)

    def test_model_chunks_with_distinct_sources_are_each_prefetched(self):
        sources = [CountingSource(range(10)), CountingSource(range(10, 20))]
        rerun_iterators = [RerunDataIterator(source) for source in sources]
        enable_batch_prefetch(rerun_iterators)

        assert [next(rerun_iterators[0]) for _ in range(3)] == [0, 1, 2]
        assert next(rerun_iterators[1]) == 10
        prefetch_batches(rerun_iterators)

        assert [source.reads for source in sources] == [6, 2]

    def test_model_chunks_sharing_a_source_share_one_wrapper(self):
        source = CountingSource(range(20))
        rerun_iterators = [RerunDataIterator(source), RerunDataIterator(source)]
        enable_batch_prefetch(rerun_iterators)

        assert rerun_iterators[0].iterable is rerun_iterators[1].iterable
        assert [next(rerun_iterators[0]), next(rerun_iterators[1]), next(rerun_iterators[0])] == [
            0,
            1,
            2,
        ]
        prefetch_batches(rerun_iterators)

        assert source.reads == 6, "a shared source is read ahead once, by the reads of both chunks"
        assert [next(rerun_iterators[1]), next(rerun_iterators[0])] == [3, 4]

    def test_mixed_stateful_and_plain_sources(self):
        plain, stateful = CountingSource(range(10)), StatefulSource(range(10))
        rerun_iterators = [RerunDataIterator(plain), RerunDataIterator(stateful), None]

        with pytest.warns(UserWarning, match="save_state"):
            enable_batch_prefetch(rerun_iterators)
        next(rerun_iterators[0])
        next(rerun_iterators[1])
        prefetch_batches(rerun_iterators)

        assert plain.reads == 2
        assert stateful.reads == 1
        assert rerun_iterators[1].iterable is stateful

    def test_rerun_replay_only_holds_consumed_batches(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)
        enable_batch_prefetch(rerun_iterator)
        state_machine = mock.Mock(get_mode=mock.Mock(return_value=RerunMode.VALIDATE_RESULTS))

        with mock.patch(
            "megatron.core.rerun_state_machine.get_rerun_state_machine", return_value=state_machine
        ):
            assert [next(rerun_iterator), next(rerun_iterator)] == [0, 1]
            rerun_iterator.rewind()
            assert [next(rerun_iterator), next(rerun_iterator)] == [0, 1]
            prefetch_batches(rerun_iterator)
            assert source.reads == 4, "replayed batches are not counted as new reads"
            assert rerun_iterator.saved_microbatches == [0, 1]

            rerun_iterator.advance()
            assert [next(rerun_iterator), next(rerun_iterator)] == [2, 3]
            assert rerun_iterator.saved_microbatches == [2, 3]


def test_flag_is_off_by_default_and_exposed_on_the_cli():
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    assert not parser.parse_args([]).prefetch_next_step_batches
    assert parser.parse_args(["--prefetch-next-step-batches"]).prefetch_next_step_batches


class _RerunThroughOptimizer:
    """Run one forward/backward body and continue through the optimizer step."""

    _ran = False

    def should_run_forward_backward(self, data_iterator):
        run, self._ran = not self._ran, True
        return run

    def should_checkpoint_and_exit(self):
        return False, False, 0


def _run_train_step(data_iterator, events, forward_backward_func):
    args = SimpleNamespace(
        save_params_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_wgrads_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        vision_pretraining=False,
        qk_clip=False,
        log_num_zeros_in_grad=False,
        data_parallel_size=1,
        gtp_weight_remat_size=1,
    )
    pg_collection = SimpleNamespace(mp=object(), pp=object(), dp_cp=object(), dp_cp_gtp_remat=None)
    model = [
        SimpleNamespace(
            force_all_reduce=False, zero_grad_buffer=lambda: None, pg_collection=pg_collection
        )
    ]
    optimizer = SimpleNamespace(
        zero_grad=lambda: None, step=lambda: events.append("optimizer") or (True, 1.0, 0)
    )

    def success_reduction(value, group):
        events.append("success-sync")
        return value

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(
            training_mod, "get_rerun_state_machine", return_value=_RerunThroughOptimizer()
        ),
        mock.patch.object(training_mod, "get_num_microbatches", return_value=2),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "is_pp_last_stage", return_value=False),
        mock.patch.object(training_mod, "_get_samples_seen_in_iteration", return_value=2),
        mock.patch.object(
            training_mod, "logical_and_across_model_parallel_group", side_effect=success_reduction
        ),
        mock.patch.object(
            training_mod,
            "reduce_max_stat_across_model_parallel_group",
            side_effect=lambda value, group: value,
        ),
    ):
        training_mod.train_step(
            forward_step_func=lambda *a, **k: None,
            data_iterator=data_iterator,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=mock.MagicMock(),
            config=SimpleNamespace(barrier_with_L1_time=False, log_max_attention_logit=False),
            forward_backward_func=forward_backward_func,
            iteration=0,
        )


def _read_two(events):
    def forward_backward_func(data_iterator, **kwargs):
        events.append(("read", next(data_iterator), next(data_iterator)))
        return []

    return forward_backward_func


@pytest.mark.parametrize("enabled", [False, True])
def test_train_step_reads_ahead_after_the_optimizer_step(run_config, enabled):
    run_config.train.prefetch_next_step_batches = enabled
    source = CountingSource(range(10))
    data_iterator = RerunDataIterator(source)
    enable_batch_prefetch(data_iterator)
    events = []

    for _ in range(2):
        _run_train_step(data_iterator, events, _read_two(events))
        events.append(("source-reads", source.reads))

    assert [e for e in events if e[0] == "read"] == [("read", 0, 1), ("read", 2, 3)]
    assert events.count("optimizer") == 2
    if enabled:
        assert [e for e in events if e[0] == "source-reads"] == [
            ("source-reads", 4),
            ("source-reads", 6),
        ]
    else:
        assert [e for e in events if e[0] == "source-reads"] == [
            ("source-reads", 2),
            ("source-reads", 4),
        ]


def test_train_step_prefetches_before_the_host_waits_on_the_optimizer(run_config):
    run_config.train.prefetch_next_step_batches = True
    source = CountingSource(range(10))
    data_iterator = RerunDataIterator(source)
    enable_batch_prefetch(data_iterator)
    events = []

    def recorded_prefetch(it):
        events.append("prefetch")
        prefetch_batches(it)

    with mock.patch.object(training_mod, "prefetch_batches", side_effect=recorded_prefetch):
        _run_train_step(data_iterator, events, _read_two(events))

    assert events.index("optimizer") < events.index("prefetch") < events.index("success-sync")
    assert source.reads == 4
