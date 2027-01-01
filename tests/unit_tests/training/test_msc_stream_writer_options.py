# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The msc_stream_* checkpoint settings build MSC streaming writer options for torch_dist saves."""

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from megatron.core.msc_utils import MultiStorageClientFeature
from megatron.training import arguments, checkpointing
from megatron.training.argument_utils import checkpoint_config_from_args
from megatron.training.config import CheckpointConfig

MiB = 1024 * 1024


class StreamingWriterOptions:
    """Stands in for multistorageclient.StreamingWriterOptions, which needs MSC 1.6.0."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _use_msc(monkeypatch, package):
    monkeypatch.setattr(MultiStorageClientFeature, "import_package", lambda: package)


def test_the_flags_set_the_fields():
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args(
        ["--msc-stream-part-size-bytes", str(16 * MiB), "--msc-stream-max-inflight-parts", "4"]
    )
    config = checkpoint_config_from_args(args)
    assert config.msc_stream_part_size_bytes == 16 * MiB
    assert config.msc_stream_max_inflight_parts == 4


def test_streaming_is_off_by_default(monkeypatch):
    _use_msc(monkeypatch, SimpleNamespace(StreamingWriterOptions=StreamingWriterOptions))
    assert checkpointing._msc_stream_writer_options(CheckpointConfig()) is None


def test_the_options_come_from_the_config(monkeypatch):
    _use_msc(monkeypatch, SimpleNamespace(StreamingWriterOptions=StreamingWriterOptions))
    checkpoint = CheckpointConfig(
        msc_stream_part_size_bytes=16 * MiB, msc_stream_max_inflight_parts=4
    )
    options = checkpointing._msc_stream_writer_options(checkpoint)
    assert isinstance(options, StreamingWriterOptions)
    assert options.kwargs == {"part_size_bytes": 16 * MiB, "max_inflight_parts": 4}


def test_streaming_needs_an_msc_with_streaming_writes(monkeypatch):
    _use_msc(monkeypatch, SimpleNamespace())
    with pytest.raises(RuntimeError, match="1.6.0"):
        checkpointing._msc_stream_writer_options(
            CheckpointConfig(msc_stream_part_size_bytes=16 * MiB)
        )


def test_streaming_needs_msc_enabled():
    MultiStorageClientFeature.disable()
    with pytest.raises(RuntimeError, match="--enable-msc|not available"):
        checkpointing._msc_stream_writer_options(
            CheckpointConfig(msc_stream_part_size_bytes=16 * MiB)
        )


def test_streaming_is_torch_dist_only():
    CheckpointConfig(msc_stream_part_size_bytes=16 * MiB).validate()
    with pytest.raises(AssertionError, match="only supported with torch_dist"):
        CheckpointConfig(ckpt_format="torch_dcp", msc_stream_part_size_bytes=16 * MiB).validate()
