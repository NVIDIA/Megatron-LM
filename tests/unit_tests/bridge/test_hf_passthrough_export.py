# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for skipping source-only HF passthrough loads on non-writer ranks."""

import json
import sys
import threading
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file as real_save_file

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.model_bridge import (
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
    suppress_hf_passthrough,
)
from megatron.bridge.conversion.modelopt_utils import ModelOptExportPlan
from megatron.bridge.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_bridge import (
    Nemotron35SuperVLBridge,
)


class _DummyPassthroughBridge(MegatronModelBridge):
    """Minimal bridge subclass exercising ``_should_emit_hf_passthrough`` during export."""

    _HF_PASSTHROUGH_PREFIXES = ("passthrough_a.", "passthrough_b.")

    def __init__(self, drained_mapped_keys: list[str] | None = None) -> None:
        super().__init__()
        self._drained_mapped_keys = drained_mapped_keys

    def provider_bridge(self, hf_pretrained):  # pragma: no cover - unused in export test
        return None

    def mapping_registry(self):  # pragma: no cover - unused in export test
        return None

    def stream_weights_megatron_to_hf(
        self,
        megatron_model,
        hf_pretrained,
        cpu=True,
        show_progress=True,
        conversion_tasks=None,
        merge_adapter_weights=True,
        weight_dtype="source",
        with_megatron_names=False,
        current_pp_stage_only=False,
    ):
        del (
            megatron_model,
            cpu,
            show_progress,
            conversion_tasks,
            merge_adapter_weights,
            weight_dtype,
            with_megatron_names,
        )
        # Simulate a mapped collective weight exported on every rank.
        if self._drained_mapped_keys is not None:
            self._drained_mapped_keys.append("model.embed_tokens.weight")
        yield HFWeightTuple("model.embed_tokens.weight", torch.tensor([1.0]))
        if not self._should_emit_hf_passthrough([], current_pp_stage_only=current_pp_stage_only):
            return
        state = hf_pretrained.state
        for key in state.source.get_all_keys():
            if key.startswith(self._HF_PASSTHROUGH_PREFIXES):
                yield HFWeightTuple(key, state[key])


class _FakeDistributed:
    """Thread-based stand-in for multi-rank ``torch.distributed`` export collectives."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._local = threading.local()
        self._barrier = threading.Barrier(world_size, timeout=10.0)
        self._gather_barrier = threading.Barrier(world_size, timeout=10.0)
        self._gather_slots: list[object] = [None] * world_size

    def set_rank(self, rank: int) -> None:
        self._local.rank = rank

    def get_rank(self) -> int:
        return self._local.rank

    def get_world_size(self) -> int:
        return self.world_size

    def barrier(self) -> None:
        self._barrier.wait()

    def all_gather_object(
        self, object_list: list[object], obj: object, group: object = None
    ) -> None:
        del group
        self._gather_slots[self.get_rank()] = obj
        self._gather_barrier.wait()
        object_list[:] = list(self._gather_slots)
        self._gather_barrier.wait()

    def abort(self) -> None:
        self._barrier.abort()
        self._gather_barrier.abort()


def _execute_distributed_threads(
    world_size: int,
    worker_fn: Callable[[int, _FakeDistributed], object],
    *,
    patches_factory: (
        Callable[[_FakeDistributed], Iterable[AbstractContextManager[object]]] | None
    ) = None,
    abort_on_error: bool = True,
) -> tuple[list[object], list[BaseException | None]]:
    fake_dist = _FakeDistributed(world_size)
    results: list[object] = [None] * world_size
    errors: list[BaseException | None] = [None] * world_size

    def _entry(rank: int) -> None:
        fake_dist.set_rank(rank)
        try:
            results[rank] = worker_fn(rank, fake_dist)
        except BaseException as exc:  # pragma: no cover - test failure/error propagation
            errors[rank] = exc
            if abort_on_error:
                fake_dist.abort()

    with ExitStack() as stack:
        stack.enter_context(patch("torch.distributed.is_available", return_value=True))
        stack.enter_context(patch("torch.distributed.is_initialized", return_value=True))
        stack.enter_context(
            patch("torch.distributed.get_world_size", side_effect=fake_dist.get_world_size)
        )
        stack.enter_context(patch("torch.distributed.get_rank", side_effect=fake_dist.get_rank))
        stack.enter_context(patch("torch.distributed.barrier", side_effect=fake_dist.barrier))
        stack.enter_context(
            patch("torch.distributed.all_gather_object", side_effect=fake_dist.all_gather_object)
        )
        if patches_factory is not None:
            for ctx in patches_factory(fake_dist):
                stack.enter_context(ctx)

        threads = [threading.Thread(target=_entry, args=(r,)) for r in range(world_size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive(), "Distributed test worker thread timed out"

    return results, errors


def _run_distributed_threads(
    world_size: int,
    worker_fn: Callable[[int, _FakeDistributed], object],
    patches_factory: (
        Callable[[_FakeDistributed], Iterable[AbstractContextManager[object]]] | None
    ) = None,
) -> list[object]:
    results, errors = _execute_distributed_threads(
        world_size, worker_fn, patches_factory=patches_factory, abort_on_error=True
    )
    for err in errors:
        if err is not None:
            raise err
    return results


def _run_distributed_capture_errors(
    world_size: int,
    worker_fn: Callable[[int, _FakeDistributed], object],
    patches_factory: (
        Callable[[_FakeDistributed], Iterable[AbstractContextManager[object]]] | None
    ) = None,
) -> list[BaseException | None]:
    _, errors = _execute_distributed_threads(
        world_size, worker_fn, patches_factory=patches_factory, abort_on_error=False
    )
    return errors


def _make_tracking_state(tensors: dict[str, torch.Tensor], read_keys: list[str]):
    class _TrackingSource:
        @staticmethod
        def get_all_keys():
            return list(tensors)

    class _TrackingState:
        source = _TrackingSource()

        def __getitem__(self, key):
            read_keys.append(key)
            return tensors[key]

    return _TrackingState()


def _write_sharded_safetensors(
    src_dir: Path, shards: dict[str, dict[str, torch.Tensor]]
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Write real safetensors shards and a matching ``model.safetensors.index.json``."""
    src_dir.mkdir(parents=True, exist_ok=True)
    all_tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    total_size = 0
    for shard_name, shard_tensors in shards.items():
        real_save_file(shard_tensors, src_dir / shard_name)
        for key, tensor in shard_tensors.items():
            all_tensors[key] = tensor
            weight_map[key] = shard_name
            total_size += tensor.numel() * tensor.element_size()
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return all_tensors, weight_map


def _make_super_vl_config(*, video_temporal_patch_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        llm_config=SimpleNamespace(num_nextn_predict_layers=0),
        vision_config=SimpleNamespace(separate_video_embedder=False),
        video_temporal_patch_size=video_temporal_patch_size,
    )


def _assert_saved_checkpoint_matches(
    out_dir: Path,
    expected_shards: dict[str, dict[str, torch.Tensor]],
    expected_weight_map: dict[str, str],
) -> None:
    """Verify saved shard files, exact per-shard key sets, tensor values, and index weight map."""
    index_data = json.loads((out_dir / "model.safetensors.index.json").read_text())
    assert index_data["weight_map"] == expected_weight_map

    saved_shard_files = {p.name for p in out_dir.glob("*.safetensors")}
    assert saved_shard_files == set(expected_shards)

    for shard_name, shard_expected in expected_shards.items():
        shard_tensors = load_file(out_dir / shard_name)
        expected_keys_in_index = {
            key for key, mapped_shard in expected_weight_map.items() if mapped_shard == shard_name
        }
        assert set(shard_tensors) == set(shard_expected) == expected_keys_in_index
        for key, expected_tensor in shard_expected.items():
            assert torch.equal(shard_tensors[key], expected_tensor)


def test_suppress_hf_passthrough_restores_context_on_error():
    bridge = _DummyPassthroughBridge()
    assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is True

    with pytest.raises(RuntimeError, match="boom"):
        with suppress_hf_passthrough():
            assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is False
            raise RuntimeError("boom")

    assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is True


@pytest.mark.parametrize("grouped", [False, True], ids=["flat", "grouped"])
@pytest.mark.parametrize("suppressed", [False, True], ids=["writer", "nonwriter"])
def test_kimi_source_only_keys_follow_mapped_weights(tmp_path, grouped, suppressed):
    tensors, _ = _write_sharded_safetensors(
        tmp_path,
        {
            "first.safetensors": {
                "vision_tower.weight": torch.tensor([3]),
                "unselected": torch.tensor([9]),
            },
            "second.safetensors": {
                "mm_projector.weight": torch.tensor([2]),
                "mapped": torch.tensor([0.0]),
            },
        },
    )
    source = SafeTensorsStateSource(tmp_path)
    auto = object.__new__(AutoBridge)
    auto.hf_pretrained = SimpleNamespace(state=StateDict(source))
    auto.export_weight_dtype = None
    model = torch.nn.Module()
    model.config = SimpleNamespace()
    model.weight = torch.nn.Parameter(torch.tensor([7.0]))
    task = WeightConversionTask(
        "weight",
        "weight",
        ReplicatedMapping("weight", "mapped"),
        megatron_module=model,
        param_weight=model.weight,
    )
    bridge = KimiK3Bridge()
    with (
        patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge),
        patch.object(source, "load_tensors", wraps=source.load_tensors) as reads,
        suppress_hf_passthrough() if suppressed else nullcontext(),
    ):
        if grouped:
            plan = ModelOptExportPlan([task], {}, frozenset(), {})
            groups = list(
                auto.export_hf_weight_groups_modelopt(
                    model, export_plan=plan, cpu=True, show_progress=False
                )
            )
            assert [len(group) for group in groups] == ([1, 0, 0] if suppressed else [1, 1, 1])
            weights = [weight for group in groups for weight in group]
        else:
            weights = list(
                auto.export_hf_weights(
                    model, conversion_tasks=[task], with_megatron_names=True, show_progress=False
                )
            )
            assert weights[0].megatron_param_names == ("weight",)
            assert all(w.megatron_param_names == () for w in weights[1:])

    keys = [] if suppressed else ["mm_projector.weight", "vision_tower.weight"]
    assert [w.param_name for w in weights] == ["mapped", *keys]
    torch.testing.assert_close(weights[0].weight, model.weight)
    for weight in weights[1:]:
        torch.testing.assert_close(weight.weight, tensors[weight.param_name])
    assert [call.args[0] for call in reads.call_args_list] == [[key] for key in keys]


@pytest.mark.parametrize("rank", [0, 1])
def test_save_generator_nondistributed_skips_passthrough_reads_on_non_writer_ranks(tmp_path, rank):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "passthrough_a.table.weight": torch.tensor([2.0]),
        "passthrough_b.head.weight": torch.tensor([3.0]),
    }
    read_keys: list[str] = []
    drained_mapped: list[str] = []

    src_dir = tmp_path / f"src_nondist_{rank}"
    src_dir.mkdir(exist_ok=True)
    source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
    source._resolved_path_cache = src_dir
    source._key_to_filename_map_cache = {k: "model.safetensors" for k in tensors}

    bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_mapped)
    hf_pretrained = SimpleNamespace(state=_make_tracking_state(tensors, read_keys))
    generator = bridge.stream_weights_megatron_to_hf([], hf_pretrained)

    out_dir = tmp_path / f"rank{rank}"
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        saved = source.save_generator(generator, out_dir, strict=True, distributed_save=False)

    assert drained_mapped == ["model.embed_tokens.weight"]
    if rank == 0:
        assert read_keys == ["passthrough_a.table.weight", "passthrough_b.head.weight"]
        assert saved == {"model.safetensors"}
        assert (out_dir / "model.safetensors").is_file()
    else:
        assert read_keys == []
        assert saved == set()


@pytest.mark.parametrize("has_sharding_map", [True, False])
def test_save_generator_distributed_skips_passthrough_reads_on_non_saver_ranks(
    tmp_path, has_sharding_map
):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "passthrough_a.table.weight": torch.tensor([2.0]),
    }
    read_keys_by_rank: list[list[str]] = [[], []]
    drained_by_rank: list[list[str]] = [[], []]

    src_dir = tmp_path / f"src_dist_{has_sharding_map}"
    src_dir.mkdir(exist_ok=True)
    out_dir = tmp_path / f"dist_{has_sharding_map}"
    out_dir.mkdir(exist_ok=True)

    def _worker(rank: int, _fake_dist: _FakeDistributed):
        source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
        source._resolved_path_cache = src_dir
        source._key_to_filename_map_cache = (
            {k: "model.safetensors" for k in tensors} if has_sharding_map else {}
        )
        bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_by_rank[rank])
        hf_pretrained = SimpleNamespace(
            state=_make_tracking_state(tensors, read_keys_by_rank[rank])
        )
        generator = bridge.stream_weights_megatron_to_hf([], hf_pretrained)
        return source.save_generator(
            generator, out_dir, strict=True, distributed_save=True, save_every_n_ranks=2
        )

    results = _run_distributed_threads(2, _worker)

    assert drained_by_rank == [["model.embed_tokens.weight"], ["model.embed_tokens.weight"]]
    assert read_keys_by_rank[0] == ["passthrough_a.table.weight"]
    assert read_keys_by_rank[1] == []
    assert results[0] == {"model.safetensors"}
    assert results[1] == set()
    assert (out_dir / "model.safetensors").is_file()


def test_save_generator_distributed_skips_passthrough_for_idle_saver_ranks(tmp_path):
    """With save_every_n_ranks=1 and 1 shard on 4 ranks, only rank 0 reads passthrough."""
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "passthrough_a.table.weight": torch.tensor([2.0]),
    }
    read_keys_by_rank: list[list[str]] = [[] for _ in range(4)]
    drained_by_rank: list[list[str]] = [[] for _ in range(4)]

    src_dir = tmp_path / "src_idle_savers"
    src_dir.mkdir(exist_ok=True)
    out_dir = tmp_path / "out_idle_savers"
    out_dir.mkdir(exist_ok=True)

    def _worker(rank: int, _fake_dist: _FakeDistributed):
        source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
        source._resolved_path_cache = src_dir
        source._key_to_filename_map_cache = {
            key: "model-00001-of-00001.safetensors" for key in tensors
        }
        bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_by_rank[rank])
        hf_pretrained = SimpleNamespace(
            state=_make_tracking_state(tensors, read_keys_by_rank[rank])
        )
        generator = bridge.stream_weights_megatron_to_hf([], hf_pretrained)
        return source.save_generator(
            generator, out_dir, strict=True, distributed_save=True, save_every_n_ranks=1
        )

    results = _run_distributed_threads(4, _worker)

    for rank in range(4):
        assert drained_by_rank[rank] == ["model.embed_tokens.weight"]
    assert read_keys_by_rank[0] == ["passthrough_a.table.weight"]
    for idle_rank in (1, 2, 3):
        assert read_keys_by_rank[idle_rank] == []
    assert results[0] == {"model-00001-of-00001.safetensors"}
    assert results[1:] == [set(), set(), set()]
    assert (out_dir / "model-00001-of-00001.safetensors").is_file()


def _setup_nemotron_super_vl_export(
    src_dir: Path,
    out_dir: Path,
    shards: dict[str, dict[str, torch.Tensor]],
    *,
    world_size: int,
    distributed_save: bool,
    save_every_n_ranks: int = 1,
    video_temporal_patch_size: int = 1,
    strict: bool = True,
):
    src_tensors, expected_weight_map = _write_sharded_safetensors(src_dir, shards)
    mapped_key = "language_model.backbone.embeddings.weight"

    loaded_keys_by_rank: list[list[str]] = [[] for _ in range(world_size)]
    drained_mapped_by_rank: list[list[str]] = [[] for _ in range(world_size)]
    written_shards_by_rank: list[set[str]] = [set() for _ in range(world_size)]
    rank_bridges: dict[int, Nemotron35SuperVLBridge] = {}
    auto_bridges: dict[int, AutoBridge] = {}

    hf_config = _make_super_vl_config(video_temporal_patch_size=video_temporal_patch_size)
    for rank in range(world_size):
        source = SafeTensorsStateSource(src_dir)
        state = StateDict(source)
        hf_pretrained = SimpleNamespace(config=hf_config, state=state)
        bridge = Nemotron35SuperVLBridge()
        bridge.hf_pretrained = hf_pretrained
        bridge.hf_config = hf_config
        rank_bridges[rank] = bridge
        ab = object.__new__(AutoBridge)
        ab.hf_pretrained = hf_pretrained
        auto_bridges[rank] = ab

    orig_load_tensors = SafeTensorsStateSource.load_tensors

    def _patches(fake_dist: _FakeDistributed) -> list[AbstractContextManager[object]]:
        def _fake_base_stream(
            self,
            megatron_model,
            hf_pretrained,
            cpu=True,
            show_progress=True,
            conversion_tasks=None,
            weight_dtype="source",
            with_megatron_names=False,
            current_pp_stage_only=False,
        ):
            del (
                self,
                megatron_model,
                hf_pretrained,
                cpu,
                show_progress,
                conversion_tasks,
                weight_dtype,
                with_megatron_names,
                current_pp_stage_only,
            )
            drained_mapped_by_rank[fake_dist.get_rank()].append(mapped_key)
            yield HFWeightTuple(mapped_key, src_tensors[mapped_key].clone())
            yield None

        def _spy_load_tensors(self, keys_to_load: list[str]) -> dict[str, torch.Tensor]:
            loaded_keys_by_rank[fake_dist.get_rank()].extend(keys_to_load)
            return orig_load_tensors(self, keys_to_load)

        import safetensors.torch as st_torch

        orig_save_file = st_torch.save_file

        def _spy_save_file(tensors: dict[str, torch.Tensor], filename, **kwargs):
            written_shards_by_rank[fake_dist.get_rank()].add(Path(filename).name)
            return orig_save_file(tensors, filename, **kwargs)

        return [
            patch.object(
                AutoBridge,
                "_model_bridge",
                property(lambda _self: rank_bridges[fake_dist.get_rank()]),
            ),
            patch.dict(
                sys.modules,
                {
                    "modelopt.torch.quantization.utils": SimpleNamespace(
                        is_quantized=lambda _m: False
                    )
                },
            ),
            patch.object(
                MegatronModelBridge,
                "_stream_weight_events_megatron_to_hf",
                autospec=True,
                side_effect=_fake_base_stream,
            ),
            patch.object(
                SafeTensorsStateSource, "load_tensors", autospec=True, side_effect=_spy_load_tensors
            ),
            patch("safetensors.torch.save_file", side_effect=_spy_save_file),
        ]

    def _worker(rank: int, _fake_dist: _FakeDistributed) -> None:
        auto_bridges[rank].save_hf_weights(
            [SimpleNamespace()],
            out_dir,
            show_progress=False,
            strict=strict,
            distributed_save=distributed_save,
            save_every_n_ranks=save_every_n_ranks,
        )

    return (
        _worker,
        _patches,
        mapped_key,
        expected_weight_map,
        loaded_keys_by_rank,
        drained_mapped_by_rank,
        written_shards_by_rank,
    )


def _run_nemotron_super_vl_export(
    src_dir: Path,
    out_dir: Path,
    shards: dict[str, dict[str, torch.Tensor]],
    *,
    world_size: int,
    distributed_save: bool,
    save_every_n_ranks: int = 1,
) -> tuple[list[list[str]], list[set[str]]]:
    (
        worker,
        patches_factory,
        mapped_key,
        expected_weight_map,
        loaded_keys_by_rank,
        drained_mapped_by_rank,
        written_shards_by_rank,
    ) = _setup_nemotron_super_vl_export(
        src_dir,
        out_dir,
        shards,
        world_size=world_size,
        distributed_save=distributed_save,
        save_every_n_ranks=save_every_n_ranks,
    )

    _run_distributed_threads(world_size, worker, patches_factory=patches_factory)

    _assert_saved_checkpoint_matches(out_dir, shards, expected_weight_map)
    for rank in range(world_size):
        assert drained_mapped_by_rank[rank] == [mapped_key]
    return loaded_keys_by_rank, written_shards_by_rank


@pytest.mark.parametrize(("distributed_save", "world_size"), [(False, 2), (True, 4)])
def test_nemotron_super_vl_real_passthrough_skips_non_writer_and_idle_saver_loads(
    tmp_path, distributed_save, world_size
):
    """Real Nemotron35SuperVLBridge skips source loads on non-writer and idle saver ranks."""
    shards = {
        "model-00001-of-00001.safetensors": {
            "language_model.backbone.embeddings.weight": torch.tensor([1.0, 2.0]),
            "vision_model.radio_model.input_conditioner.norm_mean": torch.tensor([0.5, 0.5]),
            "vision_model.radio_model.input_conditioner.norm_std": torch.tensor([0.25, 0.25]),
            "vision_model.summary_idxs": torch.tensor([0, 1], dtype=torch.long),
        }
    }
    loaded_keys_by_rank, written_shards_by_rank = _run_nemotron_super_vl_export(
        tmp_path / "src_single",
        tmp_path / "out_single",
        shards,
        world_size=world_size,
        distributed_save=distributed_save,
        save_every_n_ranks=1,
    )

    assert set(loaded_keys_by_rank[0]) == {
        "vision_model.radio_model.input_conditioner.norm_mean",
        "vision_model.radio_model.input_conditioner.norm_std",
        "vision_model.summary_idxs",
    }
    assert written_shards_by_rank[0] == {"model-00001-of-00001.safetensors"}
    for non_writer_rank in range(1, world_size):
        assert loaded_keys_by_rank[non_writer_rank] == []
        assert written_shards_by_rank[non_writer_rank] == set()


def test_nemotron_super_vl_real_passthrough_multi_writer_sharded_ownership(tmp_path):
    """Two active writers load passthrough and write their owned shards; idle ranks skip loads."""
    shards = {
        "model-00001-of-00002.safetensors": {
            "language_model.backbone.embeddings.weight": torch.tensor([1.0, 2.0]),
            "vision_model.radio_model.input_conditioner.norm_mean": torch.tensor([0.5, 0.5]),
        },
        "model-00002-of-00002.safetensors": {
            "vision_model.radio_model.input_conditioner.norm_std": torch.tensor([0.25, 0.25]),
            "vision_model.summary_idxs": torch.tensor([0, 1], dtype=torch.long),
        },
    }
    loaded_keys_by_rank, written_shards_by_rank = _run_nemotron_super_vl_export(
        tmp_path / "src_two_writers",
        tmp_path / "out_two_writers",
        shards,
        world_size=4,
        distributed_save=True,
        save_every_n_ranks=1,
    )

    expected_passthrough = {
        "vision_model.radio_model.input_conditioner.norm_mean",
        "vision_model.radio_model.input_conditioner.norm_std",
        "vision_model.summary_idxs",
    }
    assert set(loaded_keys_by_rank[0]) == expected_passthrough
    assert set(loaded_keys_by_rank[1]) == expected_passthrough
    assert written_shards_by_rank[0] == {"model-00001-of-00002.safetensors"}
    assert written_shards_by_rank[1] == {"model-00002-of-00002.safetensors"}
    for idle_rank in (2, 3):
        assert loaded_keys_by_rank[idle_rank] == []
        assert written_shards_by_rank[idle_rank] == set()


@pytest.mark.parametrize("distributed_save", [True, False])
def test_nemotron_super_vl_writer_passthrough_error_propagates_to_idle_ranks(
    tmp_path, distributed_save
):
    """Missing required video weight on writer propagates to idle ranks even with strict=False."""
    shards = {
        "model-00001-of-00001.safetensors": {
            "language_model.backbone.embeddings.weight": torch.tensor([1.0, 2.0]),
            "vision_model.radio_model.input_conditioner.norm_mean": torch.tensor([0.5, 0.5]),
        }
    }
    (
        worker,
        patches_factory,
        mapped_key,
        _expected_weight_map,
        _loaded_keys_by_rank,
        drained_mapped_by_rank,
        _written_shards_by_rank,
    ) = _setup_nemotron_super_vl_export(
        tmp_path / "src_video_err",
        tmp_path / "out_video_err",
        shards,
        world_size=4,
        distributed_save=distributed_save,
        save_every_n_ranks=1,
        video_temporal_patch_size=2,
        strict=False,
    )

    errors = _run_distributed_capture_errors(4, worker, patches_factory=patches_factory)

    for rank in range(4):
        assert drained_mapped_by_rank[rank] == [mapped_key]
    assert isinstance(errors[0], ValueError)
    assert "Cannot export Nemotron Omni" in str(errors[0])
    for idle_rank in (1, 2, 3):
        assert isinstance(errors[idle_rank], RuntimeError)
        assert "ValueError" in str(errors[idle_rank])


def test_save_generator_distributed_strict_error_propagates_to_idle_ranks(tmp_path):
    """Writer-only strict KeyError defers until status gather so idle ranks do not hang."""
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "passthrough_a.table.weight": torch.tensor([2.0]),
        "unexpected.passthrough.weight": torch.tensor([3.0]),
    }
    src_dir = tmp_path / "src_dist_strict"
    src_dir.mkdir()
    out_dir = tmp_path / "out_dist_strict"
    out_dir.mkdir()

    def _worker(rank: int, fake_dist: _FakeDistributed):
        source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
        source._resolved_path_cache = src_dir
        source._key_to_filename_map_cache = {
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            "passthrough_a.table.weight": "model-00001-of-00001.safetensors",
        }

        class _StrictPassthroughBridge(MegatronModelBridge):
            def provider_bridge(self, hf_pretrained):  # pragma: no cover - unused
                return None

            def mapping_registry(self):  # pragma: no cover - unused
                return None

            def stream_weights_megatron_to_hf(
                self,
                megatron_model,
                hf_pretrained,
                cpu=True,
                show_progress=True,
                conversion_tasks=None,
                weight_dtype="source",
                with_megatron_names=False,
                current_pp_stage_only=False,
            ):
                del (
                    megatron_model,
                    hf_pretrained,
                    cpu,
                    show_progress,
                    conversion_tasks,
                    weight_dtype,
                    with_megatron_names,
                )
                yield HFWeightTuple(
                    "model.embed_tokens.weight", tensors["model.embed_tokens.weight"]
                )
                fake_dist.barrier()
                if self._should_emit_hf_passthrough(
                    [], current_pp_stage_only=current_pp_stage_only
                ):
                    yield HFWeightTuple(
                        "unexpected.passthrough.weight", tensors["unexpected.passthrough.weight"]
                    )
                    yield HFWeightTuple(
                        "passthrough_a.table.weight", tensors["passthrough_a.table.weight"]
                    )

        generator = _StrictPassthroughBridge().stream_weights_megatron_to_hf([], SimpleNamespace())
        return source.save_generator(
            generator, out_dir, strict=True, distributed_save=True, save_every_n_ranks=1
        )

    errors = _run_distributed_capture_errors(2, _worker)

    assert isinstance(errors[0], KeyError)
    assert "unexpected.passthrough.weight" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "unexpected.passthrough.weight" in str(errors[1])


def test_save_generator_distributed_empty_map_writer_error_propagates_to_non_writer(tmp_path):
    """Empty-map writer error propagates cleanly to non-writer ranks instead of barrier hang."""
    src_dir = tmp_path / "src_dist_empty_err"
    src_dir.mkdir()
    out_dir = tmp_path / "out_dist_empty_err"
    out_dir.mkdir()

    def _worker(rank: int, fake_dist: _FakeDistributed):
        source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
        source._resolved_path_cache = src_dir
        source._key_to_filename_map_cache = {}

        def _stream():
            yield "model.embed_tokens.weight", torch.tensor([1.0])
            fake_dist.barrier()
            if rank == 0:
                raise ValueError("writer empty-map boom")

        return source.save_generator(
            _stream(), out_dir, strict=True, distributed_save=True, save_every_n_ranks=2
        )

    errors = _run_distributed_capture_errors(2, _worker)

    assert isinstance(errors[0], ValueError)
    assert "writer empty-map boom" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "writer empty-map boom" in str(errors[1])


@pytest.mark.parametrize("rank", [0, 1])
def test_auto_bridge_config_only_save_skips_passthrough_reads_on_non_writer_ranks(tmp_path, rank):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "passthrough_a.table.weight": torch.tensor([2.0]),
    }
    read_keys: list[str] = []
    drained_mapped: list[str] = []

    hf_pretrained = SimpleNamespace(state=_make_tracking_state(tensors, read_keys))
    model_bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_mapped)

    auto_bridge = object.__new__(AutoBridge)
    auto_bridge.hf_pretrained = hf_pretrained

    out_dir = tmp_path / f"cfg_only_rank{rank}"
    fake_modelopt = SimpleNamespace(is_quantized=lambda _m: False)
    with (
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=model_bridge
        ),
        patch.dict(sys.modules, {"modelopt.torch.quantization.utils": fake_modelopt}),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=rank),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda dst, val: dst.__setitem__(rank, val),
        ),
        patch("torch.distributed.barrier"),
    ):
        auto_bridge.save_hf_weights(
            [SimpleNamespace()], out_dir, show_progress=False, distributed_save=False
        )

    assert drained_mapped == ["model.embed_tokens.weight"]
    if rank == 0:
        assert read_keys == ["passthrough_a.table.weight"]
        assert (out_dir / "model.safetensors").is_file()
    else:
        assert read_keys == []
        assert not (out_dir / "model.safetensors").exists()


def test_auto_bridge_config_only_writer_error_propagates_to_non_writer(tmp_path):
    """Writer passthrough failure in config-only AutoBridge propagates instead of barrier hang."""
    out_dir = tmp_path / "cfg_only_writer_err"
    fake_modelopt = SimpleNamespace(is_quantized=lambda _m: False)

    class _ConfigOnlyWriterErrorBridge(MegatronModelBridge):
        def __init__(self, fake_dist: _FakeDistributed) -> None:
            super().__init__()
            self._fake_dist = fake_dist

        def provider_bridge(self, hf_pretrained):  # pragma: no cover - unused
            return None

        def mapping_registry(self):  # pragma: no cover - unused
            return None

        def stream_weights_megatron_to_hf(
            self,
            megatron_model,
            hf_pretrained,
            cpu=True,
            show_progress=True,
            conversion_tasks=None,
            weight_dtype="source",
            with_megatron_names=False,
            current_pp_stage_only=False,
        ):
            del (
                megatron_model,
                hf_pretrained,
                cpu,
                show_progress,
                conversion_tasks,
                weight_dtype,
                with_megatron_names,
            )
            yield HFWeightTuple("model.embed_tokens.weight", torch.tensor([1.0]))
            self._fake_dist.barrier()
            if self._should_emit_hf_passthrough([], current_pp_stage_only=current_pp_stage_only):
                raise ValueError("writer config-only passthrough boom")

    def _worker(_rank: int, _fake_dist: _FakeDistributed):
        auto_bridge = object.__new__(AutoBridge)
        auto_bridge.hf_pretrained = SimpleNamespace(state=SimpleNamespace())
        return auto_bridge.save_hf_weights(
            [SimpleNamespace()], out_dir, show_progress=False, distributed_save=False
        )

    errors = _run_distributed_capture_errors(
        2,
        _worker,
        patches_factory=lambda fd: [
            patch.object(
                AutoBridge,
                "_model_bridge",
                property(lambda _self, d=fd: _ConfigOnlyWriterErrorBridge(d)),
            ),
            patch.dict(sys.modules, {"modelopt.torch.quantization.utils": fake_modelopt}),
        ],
    )

    assert isinstance(errors[0], ValueError)
    assert "writer config-only passthrough boom" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "writer config-only passthrough boom" in str(errors[1])
