# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for empty grid_thw handling in Qwen3VLVisionModel."""

import os
from collections.abc import Callable, Generator
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR


class _StubVisionModel(nn.Module):
    """Lightweight stand-in exercising Qwen3VLVisionModel.forward and _empty_output."""

    def __init__(
        self,
        out_hidden_size: int = 32,
        deepstack_indexes: tuple[int, ...] = (2, 5),
        mixed_dtype: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            out_hidden_size=out_hidden_size, deepstack_visual_indexes=list(deepstack_indexes)
        )
        self.input_tensor = None
        dtype = torch.bfloat16 if mixed_dtype else torch.float32
        self.pos_embed = nn.Embedding(8, 16).to(dtype=dtype)
        self.norm_weight = nn.Parameter(torch.ones(16, dtype=torch.float32))
        self.proj = nn.Linear(16, out_hidden_size, bias=False).to(dtype=dtype)

    def patch_embed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise AssertionError("patch_embed must not be called for empty grid_thw")

    _empty_output = Qwen3VLVisionModel._empty_output
    forward = Qwen3VLVisionModel.forward


class _StructuredVisionModel(nn.Module):
    """Multi-submodule stand-in mirroring Qwen3VLVisionModel's interleaved forward order."""

    def __init__(
        self, hidden_size: int = 64, num_layers: int = 3, deepstack_indexes: tuple[int, ...] = (0,)
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            out_hidden_size=hidden_size, deepstack_visual_indexes=list(deepstack_indexes)
        )
        self.input_tensor = None
        self.patch_embed = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pos_embed = nn.Embedding(16, hidden_size)
        self.decoder = nn.Module()
        self.decoder.deepstack_visual_indexes = list(deepstack_indexes)
        self.decoder.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)]
        )
        self.decoder.deepstack_merger_list = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in deepstack_indexes]
        )
        self.decoder.final_layernorm = nn.LayerNorm(hidden_size)
        self.merger = nn.Linear(hidden_size, hidden_size, bias=False)

    _empty_output = Qwen3VLVisionModel._empty_output

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if grid_thw.shape[0] == 0:
            return self._empty_output(hidden_states)
        h = self.patch_embed(hidden_states)
        idx = torch.arange(h.shape[0], device=h.device)
        h = h + self.pos_embed(idx)
        deepstack_outputs = []
        for layer_idx, layer in enumerate(self.decoder.layers):
            h = layer(h)
            if layer_idx in self.decoder.deepstack_visual_indexes:
                ds_idx = self.decoder.deepstack_visual_indexes.index(layer_idx)
                deepstack_outputs.append(self.decoder.deepstack_merger_list[ds_idx](h))
        h = self.decoder.final_layernorm(h)
        return self.merger(h), deepstack_outputs


def test_empty_grid_shapes_dtype_and_zero_grad() -> None:
    """Empty grid_thw returns zero-row outputs, keeps dtype under mixed precision, and attaches grads."""
    model = _StubVisionModel(out_hidden_size=24, deepstack_indexes=(1, 3, 5), mixed_dtype=True)
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, 16), dtype=torch.bfloat16)

    out, deepstack = model(empty_pixels, empty_grid)

    assert out.shape == (0, 24)
    assert out.dtype == torch.bfloat16
    assert out.requires_grad is True
    assert len(deepstack) == 3
    for feat in deepstack:
        assert feat.shape == (0, 24)
        assert feat.dtype == torch.bfloat16
        assert feat.requires_grad is True

    # Backward through empty outputs must populate finite zero grads on every trainable param
    loss = out.sum() + sum(f.sum() for f in deepstack)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)
        assert torch.isfinite(p.grad).all()


def test_empty_grid_frozen_parameters_no_error() -> None:
    """When all vision parameters are frozen, empty grid_thw succeeds without requiring grad."""
    model = _StubVisionModel(out_hidden_size=16, deepstack_indexes=(0,))
    for p in model.parameters():
        p.requires_grad_(False)

    empty_grid = torch.empty((0, 3), dtype=torch.long)
    out, deepstack = model(None, empty_grid)

    assert out.shape == (0, 16)
    assert out.requires_grad is False
    assert len(deepstack) == 1
    assert deepstack[0].shape == (0, 16)
    assert deepstack[0].requires_grad is False


def test_empty_grid_no_grad_skips_anchor_graph() -> None:
    """Under torch.no_grad(), empty grid_thw produces detached zero-row outputs with no autograd graph."""
    model = _StubVisionModel(out_hidden_size=16, deepstack_indexes=(0, 2))
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, 16), dtype=torch.float32)

    with torch.no_grad():
        out, deepstack = model(empty_pixels, empty_grid)

    assert out.shape == (0, 16)
    assert out.requires_grad is False
    assert out.grad_fn is None
    assert len(deepstack) == 2
    for feat in deepstack:
        assert feat.shape == (0, 16)
        assert feat.requires_grad is False
        assert feat.grad_fn is None


def test_empty_grid_invokes_param_ready_callbacks_in_forward_order() -> None:
    """Empty-grid forward fires parameter-ready callbacks once per bucket in exact forward order."""
    model = _StructuredVisionModel(hidden_size=16, num_layers=3, deepstack_indexes=(0, 2))
    fired_order: list[str] = []

    named_groups = [
        ("patch_embed", model.patch_embed),
        ("pos_embed", model.pos_embed),
        ("layer_0", model.decoder.layers[0]),
        ("deepstack_0", model.decoder.deepstack_merger_list[0]),
        ("layer_1", model.decoder.layers[1]),
        ("layer_2", model.decoder.layers[2]),
        ("deepstack_1", model.decoder.deepstack_merger_list[1]),
        ("final_layernorm", model.decoder.final_layernorm),
        ("merger", model.merger),
    ]
    for label, submod in named_groups:

        def _make_cb(name: str) -> Callable[[], None]:
            def _cb() -> None:
                fired_order.append(name)

            return _cb

        cb = _make_cb(label)
        for p in submod.parameters():
            setattr(p, PARAM_READY_CALLBACK_ATTR, cb)

    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, 16), dtype=torch.float32)

    expected = [label for label, _ in named_groups]

    # Grad-enabled path
    model(empty_pixels, empty_grid)
    assert fired_order == expected

    # no_grad path must still complete parameter gathers if pre-hooks/callbacks are active
    fired_order.clear()
    with torch.no_grad():
        model(empty_pixels, empty_grid)
    assert fired_order == expected


@pytest.fixture(scope="module")
def _dist_env() -> Generator[tuple[int, int, torch.device], None, None]:
    """Module-scoped 2-GPU NCCL process group shared across distributed tests in this file."""
    created_pg = False
    if not dist.is_initialized():
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        created_pg = True
    else:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
    yield rank, world_size, torch.device(f"cuda:{rank}")
    if created_pg and dist.is_initialized():
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Requires >=2 GPUs under torchrun to verify DDP synchronization",
)
def test_empty_grid_ddp_mixed_rank_backward_no_deadlock(
    _dist_env: tuple[int, int, torch.device],
) -> None:
    """Rank 0 processes an image while Rank 1 gets empty grid_thw; DDP backward stays in sync."""
    rank, world_size, device = _dist_env

    class _TwoBranchVision(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(out_hidden_size=16, deepstack_visual_indexes=[0])
            self.input_tensor = None
            self.pos_embed = nn.Embedding(4, 16)
            self.proj = nn.Linear(16, 16, bias=False)

        _empty_output = Qwen3VLVisionModel._empty_output

        def forward(
            self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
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
        gathered = [torch.empty_like(p.grad) for _ in range(world_size)]
        dist.all_gather(gathered, p.grad)
        assert torch.allclose(gathered[0], gathered[1])
        assert torch.count_nonzero(p.grad) > 0


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Requires >=2 GPUs under torchrun to verify Megatron DDP overlap_param_gather",
)
def test_empty_grid_megatron_ddp_overlap_param_gather_multi_bucket(
    _dist_env: tuple[int, int, torch.device],
) -> None:
    """Megatron DDP with overlap_param_gather=True, align_param_gather=False, and >=3 buckets.

    Rank 0 processes a non-empty image while Rank 1 receives empty ``grid_thw`` across two
    training steps (covering both ``is_first_batch=True`` and steady-state overlapped
    ``overlap_grad_reduce=True``) with two microbatches per step. Both ranks must dispatch and
    complete every bucket's parameter all-gather (including interleaved ``deepstack_merger_list``
    and ``final_layernorm`` buckets) and synchronize gradients cleanly.
    """
    rank, world_size, device = _dist_env
    singleton = None
    try:
        for r in range(world_size):
            pg = dist.new_group(ranks=[r])
            if r == rank:
                singleton = pg

        pg_collection = ProcessGroupCollection(
            dp=dist.group.WORLD,
            dp_cp=dist.group.WORLD,
            tp=singleton,
            pp=singleton,
            cp=singleton,
            ep=singleton,
            expt_dp=singleton,
        )
        transformer_config = TransformerConfig(num_layers=3, hidden_size=64, num_attention_heads=4)
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            align_param_gather=False,
            use_distributed_optimizer=True,
            bucket_size=4096,
        )

        torch.manual_seed(123)
        base = _StructuredVisionModel(hidden_size=64, num_layers=3, deepstack_indexes=(0,)).to(
            device
        )
        ddp_model = DistributedDataParallel(
            config=transformer_config,
            ddp_config=ddp_config,
            module=base,
            pg_collection=pg_collection,
        )
        assert len(ddp_model.bucket_groups) >= 3, (
            f"Expected >=3 parameter buckets to exercise multi-bucket gather cascade, "
            f"got {len(ddp_model.bucket_groups)}"
        )

        if rank == 0:
            x = torch.ones((4, 64), device=device)
            grid = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
        else:
            x = torch.empty((0, 64), device=device)
            grid = torch.empty((0, 3), dtype=torch.long, device=device)

        for _step in range(2):
            # Simulate post-optimizer-step state: each rank only holds its updated local shard
            # inside each bucket's param_data and parameter all-gathers are not yet dispatched.
            ddp_model.zero_grad_buffer()
            ddp_model.reset_param_sync_dispatch_state()
            expected_bucket_params = []
            with torch.no_grad():
                for buf in ddp_model.buffers:
                    for bucket in buf.buckets:
                        expected_bucket_params.append(bucket.param_data.clone())
                        shard_len = bucket.param_data.numel() // world_size
                        for other_r in range(world_size):
                            if other_r != rank:
                                bucket.param_data[
                                    other_r * shard_len : (other_r + 1) * shard_len
                                ].fill_(-999.0)

            # Microbatch 0 under no_sync(): must dispatch and complete all bucket all-gathers
            with ddp_model.no_sync():
                out0, ds0 = ddp_model(x, grid)
                for bg in ddp_model.bucket_groups:
                    assert bg.param_gather_dispatched is True
                    assert bg.param_gather_handle is None
                bucket_idx = 0
                for buf in ddp_model.buffers:
                    for bucket in buf.buckets:
                        assert torch.allclose(bucket.param_data, expected_bucket_params[bucket_idx])
                        bucket_idx += 1
                (out0.sum() + sum(f.sum() for f in ds0)).backward()

            # Microbatch 1 (hot path after all buckets are gathered) + overlapped grad sync
            out1, ds1 = ddp_model(x, grid)
            (out1.sum() + sum(f.sum() for f in ds1)).backward()

            ddp_model.finish_grad_sync()
            for buf in ddp_model.buffers:
                for bucket in buf.buckets:
                    assert torch.isfinite(bucket.grad_data).all()
                    shard_len = bucket.grad_data.numel() // world_size
                    local_grad_shard = bucket.grad_data[rank * shard_len : (rank + 1) * shard_len]
                    assert torch.count_nonzero(local_grad_shard) > 0
            dist.barrier()
    finally:
        if singleton is not None and dist.is_initialized():
            dist.destroy_process_group(singleton)
