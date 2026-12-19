# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DDP post-all-gather processing leaves NVFP4 GTP shards that keep only their rowwise half.

Post-processing an NVFP4 param rebuilds its columnwise copy, which such a shard gave up
(``GTPRematConfig.nvfp4_rowwise_only_shards``). The storage predicate and the TE call are
mocked, so this needs neither a GPU nor Transformer Engine.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.distributed import param_and_grad_buffer as pgb

_PGB = 'megatron.core.distributed.param_and_grad_buffer'


@pytest.mark.parametrize("reuse_grad_buf", [False, True])
def test_post_param_sync_skips_nvfp4_shards_that_keep_only_their_rowwise_half(reuse_grad_buf):
    rowwise_only = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    both_halves = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    rowwise_only._gtp_nvfp4_rowwise_only = True
    # An NVFP4 bucket keeps its persistent packed param_data under the grad-buffer reuse.
    bucket = SimpleNamespace(params=[rowwise_only, both_halves], uses_mxfp8_grad_buf_ag=False)
    group = SimpleNamespace(
        buckets=[bucket],
        ddp_config=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buf),
        # A distributed-optimizer layout: one shard per data-parallel rank.
        num_optimizer_shards=2,
    )

    with (
        mock.patch(f'{_PGB}._param_uses_quantized_storage', return_value=True),
        mock.patch(f'{_PGB}.post_all_gather_processing') as post,
    ):
        pgb._ParamAndGradBucketGroup._post_param_sync(group)

    post.assert_called_once()
    assert [id(param) for param in post.call_args.args[0]] == [id(both_halves)]
