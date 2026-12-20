# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for empty grid_thw handling in Qwen3VLVisionModel."""

import os
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.bridge.models.qwen.qwen3.modeling.model import Qwen3VLModel
from megatron.bridge.models.qwen.qwen3.modeling.utils import Qwen3VLVisionPatchEmbed
from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig


class _MiniRotaryEmbedding(nn.Module):
    """Device-agnostic stand-in for Qwen3VLVisionRotaryEmbedding (avoids hardcoded CUDA device)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        return torch.zeros((seqlen, self.dim // 2), device=self._device_anchor.device)


class _MiniDecoder(nn.Module):
    """Minimal stand-in matching Qwen3VLVisionTransformerBlock's interleaved deepstack path."""

    def __init__(
        self,
        hidden_size: int,
        out_hidden_size: int,
        spatial_merge_size: int,
        num_layers: int,
        deepstack_indexes: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.deepstack_visual_indexes = list(deepstack_indexes)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)]
        )
        self.deepstack_merger_list = nn.ModuleList(
            [
                nn.Linear(hidden_size * self.spatial_merge_unit, out_hidden_size, bias=False)
                for _ in deepstack_indexes
            ]
        )
        self.final_layernorm = nn.LayerNorm(hidden_size)

    def forward(
        self, hidden_states: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # hidden_states arrives as [seq_len, 1, hidden_size]
        h = hidden_states.squeeze(1)
        deepstack_outputs: list[torch.Tensor] = []
        for layer_idx, layer in enumerate(self.layers):
            h = layer(h)
            if layer_idx in self.deepstack_visual_indexes:
                ds_idx = self.deepstack_visual_indexes.index(layer_idx)
                merged = h.reshape(-1, h.shape[-1] * self.spatial_merge_unit)
                deepstack_outputs.append(self.deepstack_merger_list[ds_idx](merged))
        h = self.final_layernorm(h)
        return h.unsqueeze(1), deepstack_outputs


class _MiniPatchMerger(nn.Module):
    """Minimal stand-in for Qwen3VLVisionPatchMerger."""

    def __init__(self, hidden_size: int, out_hidden_size: int, spatial_merge_size: int) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.proj = nn.Linear(hidden_size * self.spatial_merge_unit, out_hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states.squeeze(1)
        return self.proj(h.reshape(-1, h.shape[-1] * self.spatial_merge_unit))


class _MiniQwen3VLVisionModel(nn.Module):
    """Lightweight vision model running the real Qwen3VLVisionModel.forward() end-to-end."""

    def __init__(
        self,
        hidden_size: int = 16,
        out_hidden_size: int = 24,
        num_layers: int = 3,
        deepstack_indexes: tuple[int, ...] = (0, 2),
        spatial_merge_size: int = 2,
        patch_size: int = 2,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            out_hidden_size=out_hidden_size,
            deepstack_visual_indexes=list(deepstack_indexes),
            spatial_merge_size=spatial_merge_size,
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            num_position_embeddings=16,
            cuda_graph_impl="none",
        )
        self.spatial_merge_size = spatial_merge_size
        self.patch_size = patch_size
        self.spatial_merge_unit = spatial_merge_size**2
        self.num_grid_per_side = int(self.config.num_position_embeddings**0.5)
        self.input_tensor: Optional[torch.Tensor] = None

        self.patch_embed = Qwen3VLVisionPatchEmbed(self.config)
        self.pos_embed = nn.Embedding(self.config.num_position_embeddings, hidden_size)
        self.rotary_pos_emb = _MiniRotaryEmbedding(hidden_size // 4)
        self.decoder = _MiniDecoder(
            hidden_size=hidden_size,
            out_hidden_size=out_hidden_size,
            spatial_merge_size=spatial_merge_size,
            num_layers=num_layers,
            deepstack_indexes=deepstack_indexes,
        )
        self.merger = _MiniPatchMerger(hidden_size, out_hidden_size, spatial_merge_size)
        if dtype != torch.float32:
            self.to(dtype=dtype)

    @property
    def patch_dim(self) -> int:
        return self.config.in_channels * self.config.temporal_patch_size * self.patch_size**2

    rot_pos_emb = Qwen3VLVisionModel.rot_pos_emb
    fast_pos_embed_interpolate = Qwen3VLVisionModel.fast_pos_embed_interpolate
    _get_max_vision_seq_length = Qwen3VLVisionModel._get_max_vision_seq_length
    _uses_vision_cuda_graph = Qwen3VLVisionModel._uses_vision_cuda_graph
    build_packed_seq_params = Qwen3VLVisionModel.build_packed_seq_params
    forward = Qwen3VLVisionModel.forward


def test_empty_grid_shapes_dtype_and_zero_grad() -> None:
    """Empty grid_thw returns zero-row outputs, keeps dtype, and produces exact zero grads."""
    model = _MiniQwen3VLVisionModel(
        hidden_size=16, out_hidden_size=24, deepstack_indexes=(0, 2), dtype=torch.bfloat16
    )
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, model.patch_dim), dtype=torch.bfloat16)

    out, deepstack = model(empty_pixels, empty_grid)

    assert out.shape == (0, 24)
    assert out.dtype == torch.bfloat16
    assert out.requires_grad is True
    assert len(deepstack) == 2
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


def test_empty_grid_none_pixels_and_frozen_parameters() -> None:
    """Empty grid_thw handles hidden_states=None and all-frozen parameters cleanly."""
    model = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0,))
    for p in model.parameters():
        p.requires_grad_(False)

    empty_grid = torch.empty((0, 3), dtype=torch.long)
    out, deepstack = model(None, empty_grid)

    assert out.shape == (0, 20)
    assert out.requires_grad is False
    assert len(deepstack) == 1
    assert deepstack[0].shape == (0, 20)
    assert deepstack[0].requires_grad is False


def test_empty_grid_no_grad_returns_detached_empty_outputs() -> None:
    """Under torch.no_grad(), empty grid_thw returns detached zero-row outputs."""
    model = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2))
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, model.patch_dim), dtype=torch.float32)

    with torch.no_grad():
        out, deepstack = model(empty_pixels, empty_grid)

    assert out.shape == (0, 20)
    assert out.requires_grad is False
    assert out.grad_fn is None
    assert len(deepstack) == 2
    for feat in deepstack:
        assert feat.shape == (0, 20)
        assert feat.requires_grad is False
        assert feat.grad_fn is None


def test_empty_grid_runs_identical_submodule_forward_hooks_as_non_empty() -> None:
    """Empty-grid forward executes the exact same submodule forward pre-hooks as non-empty."""
    model = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2))
    fired_order: list[str] = []

    named_submodules = [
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
    handles = []
    for label, submod in named_submodules:

        def _make_hook(name: str) -> Callable[..., None]:
            def _hook(_mod: nn.Module, _inp: tuple[Any, ...]) -> None:
                fired_order.append(name)

            return _hook

        handles.append(submod.register_forward_pre_hook(_make_hook(label)))

    try:
        real_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        real_pixels = torch.ones((4, model.patch_dim), dtype=torch.float32)
        model(real_pixels, real_grid)
        non_empty_order = list(fired_order)

        empty_grid = torch.empty((0, 3), dtype=torch.long)
        empty_pixels = torch.empty((0, model.patch_dim), dtype=torch.float32)

        fired_order.clear()
        model(empty_pixels, empty_grid)
        assert fired_order == non_empty_order

        fired_order.clear()
        with torch.no_grad():
            model(empty_pixels, empty_grid)
        assert fired_order == non_empty_order
    finally:
        for h in handles:
            h.remove()


def test_empty_grid_cuda_graph_padding_path() -> None:
    """Empty grid_thw traverses the CUDA-graph padding & unpadding branch cleanly."""
    model = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2))
    model.config.cuda_graph_impl = "transformer_engine"
    model.config.max_vision_cuda_graph_seq_length = 16
    model.train()

    seen_seq_lens: list[int] = []
    orig_decoder_fwd = model.decoder.forward

    def _spy_decoder(
        hidden_states: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seen_seq_lens.append(hidden_states.shape[0])
        return orig_decoder_fwd(hidden_states, **kwargs)

    model.decoder.forward = _spy_decoder  # type: ignore[method-assign]

    empty_grid = torch.empty((0, 3), dtype=torch.long)
    empty_pixels = torch.empty((0, model.patch_dim), dtype=torch.float32)
    out, deepstack = model(empty_pixels, empty_grid)

    # Decoder ran at full padded CUDA-graph sequence length (16), then sliced back to 0 rows
    assert seen_seq_lens == [16]
    assert out.shape == (0, 20)
    assert len(deepstack) == 2
    assert all(feat.shape == (0, 20) for feat in deepstack)
    (out.sum() + sum(f.sum() for f in deepstack)).backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)


def test_empty_grid_zero_width_pixels_does_not_crash() -> None:
    """Empty 2D pixel tensor with trailing dim 0 still synthesizes valid patch_dim dummy input."""
    model = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0,))
    empty_grid = torch.empty((0, 3), dtype=torch.long)
    zero_width_pixels = torch.empty((0, 0), dtype=torch.float32)

    out, deepstack = model(zero_width_pixels, empty_grid)

    assert out.shape == (0, 20)
    assert len(deepstack) == 1
    assert deepstack[0].shape == (0, 20)
    (out.sum() + deepstack[0].sum()).backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)


def test_empty_grid_primary_only_backward_matches_non_empty_grad_set() -> None:
    """When downstream only consumes primary output (e.g., MIMO), active grad params match."""
    real_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    empty_grid = torch.empty((0, 3), dtype=torch.long)

    m_non_empty = _MiniQwen3VLVisionModel(
        hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2)
    )
    out_real, _ = m_non_empty(torch.ones((4, m_non_empty.patch_dim)), real_grid)
    out_real.sum().backward()
    non_empty_grad_names = {n for n, p in m_non_empty.named_parameters() if p.grad is not None}

    m_empty = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2))
    out_empty, _ = m_empty(torch.empty((0, m_empty.patch_dim)), empty_grid)
    out_empty.sum().backward()
    empty_grad_names = {n for n, p in m_empty.named_parameters() if p.grad is not None}

    assert empty_grad_names == non_empty_grad_names
    for n, p in m_empty.named_parameters():
        if n in empty_grad_names:
            assert p.grad is not None
            assert torch.all(p.grad == 0)
        else:
            assert p.grad is None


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

    torch.manual_seed(42)
    base = _MiniQwen3VLVisionModel(hidden_size=16, out_hidden_size=16, deepstack_indexes=(0,)).to(
        device
    )
    ddp = nn.parallel.DistributedDataParallel(base, device_ids=[rank])

    if rank == 0:
        x = torch.ones((4, base.patch_dim), device=device)
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
    else:
        x = torch.empty((0, base.patch_dim), device=device)
        grid = torch.empty((0, 3), dtype=torch.long, device=device)

    out, ds = ddp(x, grid)
    loss = out.sum() + ds[0].sum()
    loss.backward()

    for p in ddp.parameters():
        assert p.grad is not None
        gathered = [torch.empty_like(p.grad) for _ in range(world_size)]
        dist.all_gather(gathered, p.grad)
        for other in gathered[1:]:
            assert torch.allclose(gathered[0], other)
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
    ``overlap_grad_reduce=True``) with two microbatches per step. Both ranks execute the real
    ``Qwen3VLVisionModel.forward()`` path so every bucket's parameter all-gather and gradient
    reduce-scatter stays in sync.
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
        base = _MiniQwen3VLVisionModel(
            hidden_size=64, out_hidden_size=64, num_layers=3, deepstack_indexes=(0,)
        ).to(device)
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
            x = torch.ones((4, base.patch_dim), device=device)
            grid = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
        else:
            # Deliberately pass CPU empty tensors (including zero-width pixels) to verify
            # Megatron DDP path aligns dummy inputs & cu_seqlens to the model's CUDA device.
            x = torch.empty((0, 0), dtype=torch.float32)
            grid = torch.empty((0, 3), dtype=torch.long)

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
                assert out0.device == device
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
                    shard_len = bucket.grad_data.numel() // world_size
                    local_grad_shard = bucket.grad_data[rank * shard_len : (rank + 1) * shard_len]
                    all_finite = torch.tensor(
                        int(torch.isfinite(bucket.grad_data).all().item()), device=device
                    )
                    dist.all_reduce(all_finite, op=dist.ReduceOp.MIN)
                    assert all_finite.item() == 1
                    # Aggregate non-zero gradient count across DP ranks: at larger world sizes
                    # (e.g., 8 GPUs), a single rank's shard can fall entirely inside unused
                    # pos_embed rows whose true gradient is legitimately zero.
                    total_nonzero = torch.count_nonzero(local_grad_shard).to(dtype=torch.long)
                    dist.all_reduce(total_nonzero, op=dist.ReduceOp.SUM)
                    assert total_nonzero.item() > 0
            dist.barrier()
    finally:
        if singleton is not None and dist.is_initialized():
            dist.destroy_process_group(singleton)


class _MiniLanguageModel(nn.Module):
    """Minimal language-model stand-in for testing Qwen3VLModel.forward()."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 20) -> None:
        super().__init__()
        self.embed_weight = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)
        self.last_kwargs: dict[str, Any] | None = None

    def embedding(
        self, input_ids: torch.Tensor, position_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del position_ids
        # Return [s, b, h] matching Megatron language_model.embedding()
        return self.embed_weight(input_ids).transpose(0, 1).contiguous()

    def forward(
        self,
        decoder_input: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self.last_kwargs = {
            "visual_pos_masks": visual_pos_masks,
            "deepstack_visual_embeds": deepstack_visual_embeds,
            **kwargs,
        }
        h = self.proj(decoder_input)
        if deepstack_visual_embeds is not None and visual_pos_masks is not None:
            h_bh = h.transpose(0, 1).contiguous()
            for feat in deepstack_visual_embeds:
                h_bh[visual_pos_masks] = h_bh[visual_pos_masks] + feat
            h = h_bh.transpose(0, 1).contiguous()
        return h


class _MiniQwen3VLModel(nn.Module):
    """Lightweight multimodal model running the real Qwen3VLModel.forward()."""

    def __init__(
        self,
        hidden_size: int = 16,
        out_hidden_size: int = 20,
        num_layers: int = 3,
        deepstack_indexes: tuple[int, ...] = (0,),
        pg_collection: Optional[Any] = None,
        vision_dp_when_cp: bool = False,
    ) -> None:
        super().__init__()
        self.pre_process = True
        self.post_process = True
        self.use_dist_train = False
        self.image_token_id = 15
        self.video_token_id = 16
        self.vision_start_token_id = 14
        self.square_merge_size = 4
        self.config = SimpleNamespace(
            hidden_size=out_hidden_size,
            spatial_merge_size=2,
            sequence_parallel=False,
            vision_dp_when_cp=vision_dp_when_cp,
            params_dtype=torch.float32,
        )
        self.pg_collection = pg_collection or SimpleNamespace(
            cp=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
            tp=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
            pp=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
        )
        self.vision_model = _MiniQwen3VLVisionModel(
            hidden_size=hidden_size,
            out_hidden_size=out_hidden_size,
            num_layers=num_layers,
            deepstack_indexes=deepstack_indexes,
        )
        self.vision_transformer_config = self.vision_model.config
        self.language_model = _MiniLanguageModel(vocab_size=32, hidden_size=out_hidden_size)

    forward = Qwen3VLModel.forward


def _stub_model_nvtx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "megatron.bridge.models.qwen.qwen3.modeling.model.torch.cuda.nvtx.range_push",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.qwen.qwen3.modeling.model.torch.cuda.nvtx.range_pop",
        lambda *_args, **_kwargs: None,
    )


def test_qwen3vl_model_text_only_runs_vision_dummy_and_skips_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text-only Qwen3VLModel.forward() runs vision_model for sync without touching vision_mask."""
    _stub_model_nvtx(monkeypatch)
    model = _MiniQwen3VLModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0, 2))
    seen_grids: list[tuple[int, ...]] = []
    orig_vision_fwd = model.vision_model.forward

    def _spy_vision(
        hidden_states: Optional[torch.Tensor], grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seen_grids.append(tuple(grid_thw.shape))
        return orig_vision_fwd(hidden_states=hidden_states, grid_thw=grid_thw)

    model.vision_model.forward = _spy_vision  # type: ignore[method-assign]

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    position_ids = torch.arange(4).view(1, 1, 4).expand(3, -1, -1).clone()
    out = model(input_ids=input_ids, position_ids=position_ids)

    assert seen_grids == [(0, 3)]
    assert model.language_model.last_kwargs is not None
    assert model.language_model.last_kwargs["visual_pos_masks"] is None
    assert model.language_model.last_kwargs["deepstack_visual_embeds"] is None

    out.sum().backward()
    for p in model.vision_model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)
        assert torch.isfinite(p.grad).all()
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for p in model.language_model.parameters()
    )


def test_qwen3vl_model_text_only_runs_frozen_vision_and_handles_missing_vision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frozen vision_model still runs empty forward (needed for FSDP weight all-gather/CG sync);
    vision_model=None safely skips."""
    _stub_model_nvtx(monkeypatch)
    model = _MiniQwen3VLModel(hidden_size=16, out_hidden_size=20, deepstack_indexes=(0,))
    for p in model.vision_model.parameters():
        p.requires_grad_(False)

    seen_grids: list[tuple[int, ...]] = []
    orig_vision_fwd = model.vision_model.forward

    def _spy_vision(
        hidden_states: Optional[torch.Tensor], grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seen_grids.append(tuple(grid_thw.shape))
        return orig_vision_fwd(hidden_states=hidden_states, grid_thw=grid_thw)

    model.vision_model.forward = _spy_vision  # type: ignore[method-assign]

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    position_ids = torch.arange(4).view(1, 1, 4).expand(3, -1, -1).clone()

    out_frozen = model(input_ids=input_ids, position_ids=position_ids)
    assert seen_grids == [(0, 3)]
    out_frozen.sum().backward()
    assert all(p.grad is None for p in model.vision_model.parameters())
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for p in model.language_model.parameters()
    )

    # When vision_model is absent (e.g. add_encoder=False), text-only forward skips it and matches.
    model.vision_model = None  # type: ignore[assignment]
    out_no_vision = model(input_ids=input_ids, position_ids=position_ids)
    assert torch.equal(out_frozen.detach(), out_no_vision.detach())


def test_qwen3vl_model_empty_cp_shard_runs_vision_dummy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty CP shard under vision_dp_when_cp=True invokes vision_model with empty grid_thw."""
    _stub_model_nvtx(monkeypatch)

    def _fake_all_gather(
        local_tensor: torch.Tensor, seqlen_on_cp_ranks: list[torch.Tensor], cp_group: Any
    ) -> torch.Tensor:
        del cp_group
        assert local_tensor.shape[0] == 0
        assert local_tensor.requires_grad
        total_len = sum(int(s.sum().item()) for s in seqlen_on_cp_ranks)
        return (
            torch.zeros(
                (total_len, local_tensor.shape[-1]),
                device=local_tensor.device,
                dtype=local_tensor.dtype,
            )
            + local_tensor.sum()
        )

    monkeypatch.setattr(
        "megatron.bridge.models.qwen.qwen3.modeling.model.AllGatherVisionEmbeddings",
        SimpleNamespace(apply=_fake_all_gather),
    )

    pg_collection = SimpleNamespace(
        cp=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        tp=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
        pp=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
    )
    model = _MiniQwen3VLModel(
        hidden_size=16,
        out_hidden_size=20,
        deepstack_indexes=(0, 2),
        pg_collection=pg_collection,
        vision_dp_when_cp=True,
    )
    seen_grids: list[tuple[int, ...]] = []
    orig_vision_fwd = model.vision_model.forward

    def _spy_vision(
        hidden_states: Optional[torch.Tensor], grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seen_grids.append(tuple(grid_thw.shape))
        return orig_vision_fwd(hidden_states=hidden_states, grid_thw=grid_thw)

    model.vision_model.forward = _spy_vision  # type: ignore[method-assign]

    # Single 1x2x2 image -> CP rank 0 owns it, CP rank 1 receives 0 images.
    input_ids = torch.tensor([[1, 15, 2, 3]], dtype=torch.long)
    position_ids = torch.arange(4).view(1, 1, 4).expand(3, -1, -1).clone()
    pixel_values = torch.ones((4, model.vision_model.patch_dim))
    image_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)

    out = model(
        input_ids=input_ids,
        position_ids=position_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert seen_grids == [(0, 3)]
    out.sum().backward()
    for p in model.vision_model.parameters():
        assert p.grad is not None
        assert torch.all(p.grad == 0)
        assert torch.isfinite(p.grad).all()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Requires at least two GPUs under torchrun",
)
def test_qwen3vl_full_thd_empty_cp_shards(
    _dist_env: tuple[int, int, torch.device], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 encodes the only frame but consumes no visual tokens."""
    rank, size, device = _dist_env
    torch.manual_seed(42)
    model = _MiniQwen3VLModel(vision_dp_when_cp=True).to(device)
    model.config.global_cp_layout = "zigzag"
    length = 8 * size
    labels = torch.arange(length, device=device).view(1, -1)
    ids = labels % 12
    ids[:, 3] = model.vision_start_token_id
    ids[:, 4 : 4 + 4 * size] = model.video_token_id
    positions = torch.arange(3 * length, device=device).view(3, 1, length)
    batch = dict(
        input_ids=ids,
        position_ids=positions,
        labels=labels,
        loss_mask=(ids != model.video_token_id).float(),
        packed_seq_params=PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=torch.tensor([0, length], dtype=torch.int32, device=device),
        ),
        pixel_values_videos=torch.randn(16 * size, model.vision_model.patch_dim, device=device),
        video_grid_thw=torch.tensor([[1, 4, 4 * size]]),
    )
    expected = model(**batch)
    weight = model.vision_model.merger.proj.weight
    (expected_grad,) = torch.autograd.grad(expected.sum(), weight)

    model.pg_collection.cp = dist.group.WORLD
    monkeypatch.setattr(
        "megatron.bridge.models.qwen.qwen3.modeling.model.AllGatherVisionEmbeddings.apply",
        lambda *_: pytest.fail("Packed CP must not replicate the full vision table"),
    )
    actual, mask = model(**batch)
    actual.sum().backward()
    index = (
        torch.arange(length, device=device).view(2 * size, 4)[[rank, 2 * size - 1 - rank]].flatten()
    )
    torch.testing.assert_close(actual, expected[index])
    torch.testing.assert_close(
        weight.grad, expected_grad if rank == 0 else torch.zeros_like(weight)
    )
    torch.testing.assert_close(mask, batch["loss_mask"][:, index])
    kwargs = model.language_model.last_kwargs
    assert kwargs is not None
    torch.testing.assert_close(kwargs["input_ids"], ids[:, index])
    torch.testing.assert_close(kwargs["labels"], labels[:, index])
    torch.testing.assert_close(kwargs["position_ids"], positions[:, :, index])


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Requires >=2 GPUs under torchrun to verify Qwen3VLModel Megatron DDP mixed text/image sync",
)
def test_qwen3vl_model_megatron_ddp_mixed_text_only_and_image_no_deadlock(
    _dist_env: tuple[int, int, torch.device],
) -> None:
    """Rank 0 runs Qwen3VLModel with an image while other ranks run text-only (pixel_values=None)."""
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

        torch.manual_seed(321)
        base = _MiniQwen3VLModel(
            hidden_size=64,
            out_hidden_size=64,
            num_layers=3,
            deepstack_indexes=(0,),
            pg_collection=pg_collection,
        ).to(device)
        ddp_model = DistributedDataParallel(
            config=transformer_config,
            ddp_config=ddp_config,
            module=base,
            pg_collection=pg_collection,
        )
        assert len(ddp_model.bucket_groups) >= 3

        position_ids = torch.arange(4, device=device).view(1, 1, 4).expand(3, -1, -1).clone()
        if rank == 0:
            # Token 15 is base.image_token_id (1 placeholder token for 1x2x2 image -> 1 merged token)
            input_ids = torch.tensor([[1, 15, 2, 3]], dtype=torch.long, device=device)
            pixel_values: Optional[torch.Tensor] = torch.ones(
                (4, base.vision_model.patch_dim), device=device
            )
            image_grid_thw: Optional[torch.Tensor] = torch.tensor(
                [[1, 2, 2]], dtype=torch.long, device=device
            )
        else:
            # Pure text-only microbatch: no image placeholder tokens, pixel_values=None
            input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
            pixel_values = None
            image_grid_thw = None

        for _step in range(2):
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

            with ddp_model.no_sync():
                out0 = ddp_model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
                for bg in ddp_model.bucket_groups:
                    assert bg.param_gather_dispatched is True
                    assert bg.param_gather_handle is None
                bucket_idx = 0
                for buf in ddp_model.buffers:
                    for bucket in buf.buckets:
                        assert torch.allclose(bucket.param_data, expected_bucket_params[bucket_idx])
                        bucket_idx += 1
                out0.sum().backward()

            out1 = ddp_model(
                input_ids=input_ids,
                position_ids=position_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
            out1.sum().backward()

            ddp_model.finish_grad_sync()
            for buf in ddp_model.buffers:
                for bucket in buf.buckets:
                    shard_len = bucket.grad_data.numel() // world_size
                    local_grad_shard = bucket.grad_data[rank * shard_len : (rank + 1) * shard_len]
                    all_finite = torch.tensor(
                        int(torch.isfinite(bucket.grad_data).all().item()), device=device
                    )
                    dist.all_reduce(all_finite, op=dist.ReduceOp.MIN)
                    assert all_finite.item() == 1
                    total_nonzero = torch.count_nonzero(local_grad_shard).to(dtype=torch.long)
                    dist.all_reduce(total_nonzero, op=dist.ReduceOp.SUM)
                    assert total_nonzero.item() > 0
            dist.barrier()
    finally:
        if singleton is not None and dist.is_initialized():
            dist.destroy_process_group(singleton)
