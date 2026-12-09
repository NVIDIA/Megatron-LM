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

"""Unit tests for empty grid_thw handling in Qwen3VLVisionModel."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel


class _StubVisionModel(nn.Module):
    """Lightweight stand-in exercising Qwen3VLVisionModel.forward and _empty_output."""

    def __init__(
        self, out_hidden_size: int = 32, deepstack_indexes=(2, 5), mixed_dtype: bool = False
    ):
        super().__init__()
        self.config = SimpleNamespace(
            out_hidden_size=out_hidden_size, deepstack_visual_indexes=list(deepstack_indexes)
        )
        self.input_tensor = None
        dtype = torch.bfloat16 if mixed_dtype else torch.float32
        self.pos_embed = nn.Embedding(8, 16).to(dtype=dtype)
        self.norm_weight = nn.Parameter(torch.ones(16, dtype=torch.float32))
        self.proj = nn.Linear(16, out_hidden_size, bias=False).to(dtype=dtype)

    def patch_embed(self, hidden_states):
        raise AssertionError("patch_embed must not be called for empty grid_thw")

    _empty_output = Qwen3VLVisionModel._empty_output
    forward = Qwen3VLVisionModel.forward


def test_empty_grid_shapes_dtype_and_zero_grad():
    """Empty grid_thw returns zero-row outputs, keeps dtype under mixed precision, and attaches grads."""
    model = _StubVisionModel(out_hidden_size=24, deepstack_indexes=(1, 3, 5), mixed_dtype=True)
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, 16), dtype=torch.bfloat16)

    out, deepstack = model(empty_pixels, empty_grid)

    assert out.shape == (0, 24)
    assert out.dtype == torch.bfloat16
    assert out.requires_grad
    assert len(deepstack) == 3
    for feat in deepstack:
        assert feat.shape == (0, 24)
        assert feat.dtype == torch.bfloat16
        assert feat.requires_grad

    loss = out.sum() + sum(f.sum() for f in deepstack)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)


def test_empty_grid_frozen_encoder():
    """Frozen vision encoder (no trainable parameters) returns empty outputs cleanly."""
    model = _StubVisionModel(out_hidden_size=16, deepstack_indexes=(0,))
    for p in model.parameters():
        p.requires_grad_(False)
    empty_grid = torch.empty((0, 3), dtype=torch.long)

    out, deepstack = model(None, empty_grid)

    assert out.shape == (0, 16)
    assert not out.requires_grad
    assert len(deepstack) == 1 and deepstack[0].shape == (0, 16)


def test_empty_grid_no_grad_and_large_weights_no_nan():
    """Verify torch.no_grad() skips autograd anchor and large bf16 weights never overflow to NaN."""
    model = _StubVisionModel(out_hidden_size=16, deepstack_indexes=(0,), mixed_dtype=True)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1e4)
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, 16), dtype=torch.bfloat16)

    with torch.no_grad():
        out_ng, ds_ng = model(empty_pixels, empty_grid)
    assert not out_ng.requires_grad and out_ng.shape == (0, 16)
    assert len(ds_ng) == 1 and not ds_ng[0].requires_grad

    out, ds = model(empty_pixels, empty_grid)
    (out.sum() + ds[0].sum()).backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and torch.all(p.grad == 0)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Run under torchrun --nproc_per_node=2 on >= 2 GPUs",
)
def test_empty_grid_ddp_no_deadlock_two_ranks():
    """In 2-rank DDP where rank 1 gets 0 images, backward + grad sync completes with exact grads."""
    created_pg = False
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        created_pg = True

    try:
        rank = dist.get_rank()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        class _TwoBranchVision(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(out_hidden_size=16, deepstack_visual_indexes=[0])
                self.input_tensor = None
                self.pos_embed = nn.Embedding(4, 16)
                self.proj = nn.Linear(16, 16, bias=False)

            _empty_output = Qwen3VLVisionModel._empty_output

            def forward(self, hidden_states, grid_thw):
                if grid_thw.shape[0] == 0:
                    return self._empty_output(hidden_states)
                h = self.proj(hidden_states + self.pos_embed.weight[: hidden_states.shape[0]])
                return h, [h]

        torch.manual_seed(42)
        base = _TwoBranchVision().to(device)
        ddp = nn.parallel.DistributedDataParallel(base, device_ids=[rank])

        if rank == 0:
            x = torch.ones((2, 16), device=device)
            grid = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
        else:
            x = torch.empty((0, 16), device=device)
            grid = torch.empty((0, 3), dtype=torch.long, device=device)

        out, ds = ddp(x, grid)
        loss = out.sum() + ds[0].sum()
        loss.backward()

        for p in ddp.parameters():
            assert p.grad is not None
            gathered = [torch.empty_like(p.grad) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, p.grad)
            assert torch.allclose(gathered[0], gathered[1])
            assert torch.count_nonzero(p.grad) > 0
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
