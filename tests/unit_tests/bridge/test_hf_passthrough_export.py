# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for skipping source-only HF passthrough reads on non-writer ranks."""

from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.conversion.model_bridge import (
    HFWeightTuple,
    MegatronModelBridge,
    suppress_hf_passthrough,
)
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource


class _DummyPassthroughBridge(MegatronModelBridge):
    """Minimal bridge subclass exercising ``_should_emit_hf_passthrough`` during export."""

    _HF_PASSTHROUGH_PREFIXES = ("engram.", "dfly.")

    def __init__(self, drained_mapped_keys: list[str] | None = None):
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
        weight_dtype=None,
        with_megatron_names=False,
        current_pp_stage_only=False,
    ):
        del megatron_model, cpu, show_progress, conversion_tasks, merge_adapter_weights, weight_dtype
        del with_megatron_names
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


def test_suppress_hf_passthrough_restores_context_on_error():
    bridge = _DummyPassthroughBridge()
    assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is True

    with pytest.raises(RuntimeError, match="boom"):
        with suppress_hf_passthrough():
            assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is False
            raise RuntimeError("boom")

    assert bridge._should_emit_hf_passthrough([], current_pp_stage_only=False) is True


@pytest.mark.parametrize("rank", [0, 1])
def test_save_generator_nondistributed_skips_passthrough_reads_on_non_writer_ranks(
    tmp_path, rank
):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "engram.table.weight": torch.tensor([2.0]),
        "dfly.head.weight": torch.tensor([3.0]),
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
        assert read_keys == ["engram.table.weight", "dfly.head.weight"]
        assert saved == {"model.safetensors"}
        assert (out_dir / "model.safetensors").is_file()
    else:
        assert read_keys == []
        assert saved == set()


@pytest.mark.parametrize("has_sharding_map", [True, False])
@pytest.mark.parametrize("rank", [0, 1])
def test_save_generator_distributed_skips_passthrough_reads_on_non_saver_ranks(
    tmp_path, has_sharding_map, rank
):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "engram.table.weight": torch.tensor([2.0]),
    }
    read_keys: list[str] = []
    drained_mapped: list[str] = []

    src_dir = tmp_path / f"src_dist_{has_sharding_map}_{rank}"
    src_dir.mkdir(exist_ok=True)
    source = SafeTensorsStateSource.__new__(SafeTensorsStateSource)
    source._resolved_path_cache = src_dir
    source._key_to_filename_map_cache = (
        {k: "model.safetensors" for k in tensors} if has_sharding_map else {}
    )

    bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_mapped)
    hf_pretrained = SimpleNamespace(state=_make_tracking_state(tensors, read_keys))
    generator = bridge.stream_weights_megatron_to_hf([], hf_pretrained)

    def _fake_all_gather_object(gathered, local_obj):
        gathered[0] = local_obj
        gathered[1] = (0, 0, None, ())

    out_dir = tmp_path / f"dist_{has_sharding_map}"
    out_dir.mkdir(exist_ok=True)
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=rank),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather_object),
    ):
        # save_every_n_ranks=2 makes rank 0 a saver and rank 1 a non-saver.
        saved = source.save_generator(
            generator, out_dir, strict=True, distributed_save=True, save_every_n_ranks=2
        )

    assert drained_mapped == ["model.embed_tokens.weight"]
    if rank == 0:
        assert read_keys == ["engram.table.weight"]
        assert saved == {"model.safetensors"}
        assert (out_dir / "model.safetensors").is_file()
    else:
        assert read_keys == []
        assert saved == set()


@pytest.mark.parametrize("rank", [0, 1])
def test_auto_bridge_config_only_save_skips_passthrough_reads_on_non_writer_ranks(tmp_path, rank):
    tensors = {
        "model.embed_tokens.weight": torch.tensor([1.0]),
        "engram.table.weight": torch.tensor([2.0]),
    }
    read_keys: list[str] = []
    drained_mapped: list[str] = []

    hf_pretrained = SimpleNamespace(state=_make_tracking_state(tensors, read_keys))
    model_bridge = _DummyPassthroughBridge(drained_mapped_keys=drained_mapped)

    auto_bridge = object.__new__(AutoBridge)
    auto_bridge.hf_pretrained = hf_pretrained

    out_dir = tmp_path / f"cfg_only_rank{rank}"
    with (
        patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=model_bridge),
        patch("modelopt.torch.quantization.utils.is_quantized", return_value=False),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=rank),
        patch("torch.distributed.all_gather_object", side_effect=lambda dst, val: dst.__setitem__(rank, val)),
        patch("torch.distributed.barrier"),
    ):
        auto_bridge.save_hf_weights(
            [SimpleNamespace()], out_dir, show_progress=False, distributed_save=False
        )

    assert drained_mapped == ["model.embed_tokens.weight"]
    if rank == 0:
        assert read_keys == ["engram.table.weight"]
        assert (out_dir / "model.safetensors").is_file()
    else:
        assert read_keys == []
        assert not (out_dir / "model.safetensors").exists()
