# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bit-exact MXFP8 publication with resolved receive storage and precise release."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucket,
    _ParamAndGradBucketGroup,
    _resolve_param_gather_storage,
)
from megatron.core.fp8_utils import requantize_whole_params_from_high_precision
from megatron.core.optimizer.param_layout import ParamShard
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)
from tests.unit_tests.determinism.kernels.test_optimizer_kernels import (
    _fp8_buffers,
    _fp8_param_factory,
)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "layout", ["padded", "compact", "padded-local-sync", "padded-local-overlap"]
)
@pytest.mark.parametrize("borrow", [False, True])
def test_mxfp8_publication_replays(layout, borrow):
    """The actual post-gather path publishes identical bytes before releasing its exact view."""
    factory = _fp8_param_factory("mxfp8")
    seeded()
    shapes = [(256, 128), (384, 256)]
    values = tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)

    def publish(*sources):
        params = [factory(shape) for shape in shapes]
        sizes = [source.numel() for source in sources]
        total = sum(sizes)
        gradients = torch.full((total + 37,), 17, device="cuda", dtype=torch.float32)
        receive, borrowed = _resolve_param_gather_storage(
            None, gradients, dtype=torch.bfloat16, numel=total, allow_grad_reuse=borrow
        )
        receive.copy_(torch.cat([source.flatten() for source in sources]))
        bucket = _ParamAndGradBucket(
            params,
            receive,
            gradients,
            0,
            total,
            1.0,
            0,
            {params[0]: (0, sizes[0], 0), params[1]: (sizes[0], total, 0)},
            [],
        )
        bucket.param_gather_data = receive
        bucket.borrowed_grad_data = borrowed
        bucket.requires_param_staging = True
        group = object.__new__(_ParamAndGradBucketGroup)
        group.buckets = [bucket]
        group.num_optimizer_shards = None if layout == "compact" else 2
        group.intra_distributed_optimizer_instance_rank = 1
        if layout == "compact":
            bucket.set_layerwise_param_shards(
                [[ParamShard(param, 0, param.numel(), rank)] for rank, param in enumerate(params)]
            )
            bucket.layerwise_gather_list = list(receive.split(sizes))
        if layout.startswith("padded-local"):
            group.num_optimizer_shards = 1
            group.intra_distributed_optimizer_instance_size = 1
            group.intra_distributed_optimizer_instance_rank = 0
            group.param_gather_dispatched = False
            group.param_gather_handle = None
            group.ddp_config = SimpleNamespace(overlap_param_gather=layout.endswith("overlap"))
            for param, source in zip(params, sources):
                param.is_managed_by_layer_wise_optimizer = True
                param.main_param = source.float()
            receive.zero_()
            ddp = SimpleNamespace(ddp_config=group.ddp_config)
            # Exercise local master staging and the real synchronous/overlapped dispatcher.
            # There is intentionally no process group: DP1 must issue no collective.
            DistributedDataParallel._start_bucket_group_param_sync(ddp, group, force_sync=False)
            assert group.param_gather_dispatched and group.param_gather_handle is None
            # Repeated publication must not read receive bytes that were already released.
            DistributedDataParallel._start_bucket_group_param_sync(ddp, group, force_sync=True)
        else:
            group._post_param_sync()
        expected = [factory(shape) for shape in shapes]
        requantize_whole_params_from_high_precision(expected, list(sources))
        actual_buffers = [buffer for param in params for buffer in _fp8_buffers(param)]
        expected_buffers = [buffer for param in expected for buffer in _fp8_buffers(param)]
        assert all(
            bytes_equal(actual, reference)
            for actual, reference in zip(actual_buffers, expected_buffers)
        )
        if borrow:
            raw = gradients.view(torch.uint8)
            assert torch.count_nonzero(raw[: total * 2]) == 0
            assert bytes_equal(
                raw[total * 2 :], torch.full_like(gradients, 17).view(torch.uint8)[total * 2 :]
            )
        else:
            assert bytes_equal(gradients, torch.full_like(gradients, 17))
        return actual_buffers + [gradients]

    assert_replays_bit_exact(
        publish,
        values,
        replays=3,
        backward=False,
        contention=True,
        what=f"MXFP8 {layout} publication, borrowed={borrow}",
    )
