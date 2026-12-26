# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import math
import os
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.models.multimodal.context_parallel import (
    GatherFromContextParallelRanks,
    _compute_token_balanced_split_points,
    _compute_tubelet_aware_split_points,
    _partition_contiguous_weights,
    _split_num_frames,
    gather_dynamic_res_vision_tensors,
    gather_from_context_parallel_ranks,
    gather_from_context_parallel_ranks_dynamic_res,
    split_to_context_parallel_ranks,
    split_to_context_parallel_ranks_dynamic_res,
)
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.test_utilities import Utils


def _assert_split_point_invariants(split_points, num_frames, temporal_patch_size, cp_size):
    """Check the contract of :func:`_compute_tubelet_aware_split_points`."""
    total_frames = sum(num_frames)

    assert len(split_points) == cp_size + 1
    assert split_points[0] == 0
    assert split_points[-1] == total_frames
    assert all(split_points[i] <= split_points[i + 1] for i in range(cp_size))

    if temporal_patch_size <= 1:
        return

    # Valid tubelet boundaries are: 0, total_frames, media_start + k*T (0 < k*T <= nf),
    # and media_end for each media.
    valid_boundaries = {0, total_frames}
    media_start = 0
    for nf in num_frames:
        media_end = media_start + nf
        valid_boundaries.add(media_start)
        valid_boundaries.add(media_end)
        for k in range(1, math.ceil(nf / temporal_patch_size)):
            valid_boundaries.add(media_start + k * temporal_patch_size)
        media_start = media_end

    for sp in split_points:
        assert (
            sp in valid_boundaries
        ), f"split point {sp} is not tubelet-aligned; valid={sorted(valid_boundaries)}"


class TestComputeTubeletAwareSplitPoints:
    """Unit tests for the pure tubelet-aware split-point helper."""

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "num_frames,temporal_patch_size,cp_size",
        [
            # Single video, tubelets align evenly with cp ranks.
            ([16], 4, 4),
            # Single video, tubelets > cp_size.
            ([24], 4, 3),
            # Two equal videos, split lands on a media boundary.
            ([8, 8], 8, 2),
            # Mixed-length videos across many cp ranks.
            ([8, 4, 12], 4, 4),
            # Temporal patch size 1 degenerates to frame-granular splits.
            ([10], 1, 5),
        ],
    )
    def test_invariants(self, num_frames, temporal_patch_size, cp_size):
        total = sum(num_frames)
        split_points = _compute_tubelet_aware_split_points(
            num_frames, temporal_patch_size, cp_size, total
        )
        _assert_split_point_invariants(split_points, num_frames, temporal_patch_size, cp_size)

    @pytest.mark.internal
    def test_single_video_even_split(self):
        # 16 frames, T=4 → 4 tubelets over 4 ranks → one tubelet per rank.
        split_points = _compute_tubelet_aware_split_points([16], 4, 4, 16)
        assert split_points == [0, 4, 8, 12, 16]

    @pytest.mark.internal
    def test_tubelet_size_1_matches_contiguous_split(self):
        # With T=1 every frame is its own tubelet; splits should land on
        # near-equal chunks and cover [0, total].
        split_points = _compute_tubelet_aware_split_points([10], 1, 5, 10)
        assert split_points == [0, 2, 4, 6, 8, 10]

    @pytest.mark.internal
    def test_single_tubelet_media_snaps_to_nearest_boundary(self):
        # num_tubelets == 1 ⇒ the split snaps to whichever of media_start /
        # media_end is closer to the target. [4, 2] frames, T=4, cp=2: the
        # target lands in the first media (1 tubelet, [0,4]); target=3 is
        # closer to media_end than media_start so we snap to 4.
        split_points = _compute_tubelet_aware_split_points([4, 2], 4, 2, 6)
        assert split_points == [0, 4, 6]

    @pytest.mark.internal
    def test_every_rank_receives_at_least_one_tubelet(self):
        split_points = _compute_tubelet_aware_split_points([9, 1], 4, 4, 10)
        assert split_points == [0, 4, 8, 9, 10]

    @pytest.mark.internal
    def test_requires_padding_when_there_are_too_few_tubelets(self):
        with pytest.raises(ValueError, match="after padding"):
            _compute_tubelet_aware_split_points([3], 2, 3, 3)


class TestSplitNumFrames:
    """Unit tests for the ``[lb, ub)`` per-media clipper."""

    @pytest.mark.internal
    def test_full_range_returns_all(self):
        assert _split_num_frames([8, 4, 12], 0, 24) == [8, 4, 12]

    @pytest.mark.internal
    def test_first_media_only(self):
        assert _split_num_frames([8, 4, 12], 0, 8) == [8]

    @pytest.mark.internal
    def test_spans_boundary_partial_tail(self):
        # [8,16) covers all of the second media (4 frames) plus the first 4
        # of the third (which starts at 12).
        assert _split_num_frames([8, 4, 12], 8, 16) == [4, 4]

    @pytest.mark.internal
    def test_partial_all_three(self):
        # [5,15) clips the first (5..8), all of the second (8..12), and the
        # first 3 frames of the third (12..15).
        assert _split_num_frames([8, 4, 12], 5, 15) == [3, 4, 3]

    @pytest.mark.internal
    def test_empty_range_drops_all(self):
        assert _split_num_frames([8, 4, 12], 10, 10) == []

    @pytest.mark.internal
    def test_range_past_end_drops_all(self):
        assert _split_num_frames([8, 4, 12], 100, 200) == []

    @pytest.mark.internal
    def test_empty_num_frames(self):
        assert _split_num_frames([], 0, 10) == []


class TestTokenBalancedSplitPoints:
    """Tests for token-balanced contiguous CP partitioning."""

    @pytest.mark.internal
    def test_minimizes_maximum_contiguous_load(self):
        weights = [16, 16, 8, 8, 4, 4, 2, 2]

        boundaries = _partition_contiguous_weights(weights, num_parts=4)
        loads = [sum(weights[boundaries[i] : boundaries[i + 1]]) for i in range(4)]

        assert boundaries == [0, 1, 2, 4, 8]
        assert loads == [16, 16, 16, 12]

    @pytest.mark.internal
    def test_non_temporal_split_uses_image_token_weights(self):
        seqlens = torch.tensor([8, 7, 6, 5, 4, 3, 2, 1], dtype=torch.int32)

        split_points = _compute_token_balanced_split_points(seqlens, cp_size=2)

        assert split_points == [0, 2, 8]
        loads = [int(seqlens[split_points[i] : split_points[i + 1]].sum()) for i in range(2)]
        assert loads == [15, 21]

    @pytest.mark.internal
    def test_temporal_split_preserves_tubelet_boundaries(self):
        seqlens = torch.tensor([8, 8, 8, 8, 3, 5, 5, 5], dtype=torch.int32)
        num_frames = [4, 1, 3]

        split_points = _compute_token_balanced_split_points(
            seqlens, cp_size=3, num_frames=num_frames, temporal_patch_size=2
        )

        _assert_split_point_invariants(split_points, num_frames, 2, 3)
        assert all(split_points[i] < split_points[i + 1] for i in range(3))


class TestSplitToContextParallelRanks:
    """Single-rank tests for ``split_to_context_parallel_ranks``.

    With ``cp_size=1`` the helper is a no-op pass-through that just returns
    the original tensor and ``global_pad=0``. We use a single-rank
    ``Utils.initialize_model_parallel`` setup so we can exercise the public
    API without spinning up multi-rank CP.
    """

    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_cp_size_1_is_passthrough(self):
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
        global_t = torch.arange(12, dtype=torch.float32, device="cuda").reshape(4, 3)

        local_t, global_pad = split_to_context_parallel_ranks(
            global_t, cp_group=parallel_state.get_context_parallel_group()
        )

        assert torch.equal(local_t, global_t)
        assert global_pad == 0


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) < 2,
    reason="Dynamic-res CP split/gather require WORLD_SIZE >= 2",
)
class TestDynamicResCPDistributed:
    """Tests for the distributed split / gather helpers.

    These exercise the all_to_all code path, so they require ``cp_size >= 2``.
    """

    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_gather_dynamic_res_roundtrip(self):
        """Each rank contributes a rank-shaped slice; gather concatenates them in rank order."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import (
            get_context_parallel_rank,
            get_context_parallel_world_size,
        )

        cp_rank = get_context_parallel_rank()
        cp_size = get_context_parallel_world_size()

        # Rank 0 contributes 1 tubelet, rank 1 contributes 2 — variable-size gather.
        local_num_tubelets = cp_rank + 1
        patches, hidden = 4, 8
        local_t = torch.full(
            (local_num_tubelets, patches, hidden),
            float(cp_rank),
            dtype=torch.float32,
            device="cuda",
        )

        gathered = gather_from_context_parallel_ranks_dynamic_res(
            local_t, cp_group=parallel_state.get_context_parallel_group()
        )

        total_tubelets = sum(r + 1 for r in range(cp_size))
        assert gathered.shape == (total_tubelets, patches, hidden)

        # Rank-0 rows come first (value 0.0), then rank-1 rows (value 1.0), etc.
        offset = 0
        for r in range(cp_size):
            n = r + 1
            assert torch.all(gathered[offset : offset + n] == float(r))
            offset += n

    @pytest.mark.internal
    def test_gather_dynamic_res_drops_padded_ranks(self):
        """``num_padded_imgs`` drops the trailing outputs before concatenation."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        local_t = torch.full((1, 2, 4), float(cp_rank), dtype=torch.float32, device="cuda")

        gathered = gather_from_context_parallel_ranks_dynamic_res(
            local_t, num_padded_imgs=1, cp_group=parallel_state.get_context_parallel_group()
        )

        # With cp_size=2 and one padded rank, only rank 0's tensor survives.
        assert gathered.shape == (1, 2, 4)
        assert torch.all(gathered == 0.0)

    @pytest.mark.internal
    @pytest.mark.parametrize("num_padded_ranks", [0, 1])
    def test_gather_dynamic_res_vision_tensors(self, num_padded_ranks):
        """Embeddings and tubelet metadata retain rank order, dtypes and gradients."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)
        cp_group = parallel_state.get_context_parallel_group()
        rank = torch.distributed.get_rank(cp_group)
        device = "cuda"
        local_embeddings = torch.full(
            (2 + 3 * rank, 1, 4), rank + 1, dtype=torch.bfloat16, device=device, requires_grad=True
        )
        sizes_by_rank = [[[28, 14]], [[14, 14], [28, 28]]]
        counts_by_rank = [[2], [1, 4]]
        local_sizes = torch.tensor(sizes_by_rank[rank], dtype=torch.int64, device=device)
        local_counts = torch.tensor(counts_by_rank[rank], dtype=torch.int32, device=device)

        embeddings, sizes, counts = gather_dynamic_res_vision_tensors(
            (local_embeddings, local_sizes, local_counts), num_padded_ranks, cp_group=cp_group
        )

        real_ranks = 2 - num_padded_ranks
        expected_embeddings = [1, 1] if num_padded_ranks else [1, 1, 2, 2, 2, 2, 2]
        expected_embeddings = torch.tensor(
            expected_embeddings, dtype=torch.bfloat16, device=device
        )[:, None, None].expand(-1, 1, 4)
        expected_sizes = [size for rows in sizes_by_rank[:real_ranks] for size in rows]
        expected_counts = [count for rows in counts_by_rank[:real_ranks] for count in rows]
        torch.testing.assert_close(embeddings, expected_embeddings, rtol=0, atol=0)
        torch.testing.assert_close(
            sizes, torch.tensor(expected_sizes, dtype=torch.int64, device=device)
        )
        torch.testing.assert_close(
            counts, torch.tensor(expected_counts, dtype=torch.int32, device=device)
        )

        (embeddings.sum() * (rank + 1)).backward()
        expected_grad = 3 if rank < real_ranks else 0
        torch.testing.assert_close(
            local_embeddings.grad, torch.full_like(local_embeddings, expected_grad), rtol=0, atol=0
        )

    @pytest.mark.internal
    def test_split_dynamic_res_distributes_images_across_ranks(self):
        """Split without temporal compression and without dummy padding.

        With cp_size=2 and 2 equal-sized images, each rank should receive
        exactly one image worth of tokens and an image-size tensor of length 1.
        """
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        patch_dim = 16
        # Each "image" is 16x16 patches, flattened into a length-256 sequence.
        per_img_seq = patch_dim * patch_dim
        hidden = 3 * patch_dim * patch_dim  # so dummy_seqlen works out to 1 if triggered
        num_imgs = 2

        # Token-valued so we can trace which image each rank receives.
        chunks = [
            torch.full((per_img_seq, hidden), float(i), dtype=torch.float32, device="cuda")
            for i in range(num_imgs)
        ]
        global_t = torch.cat(chunks, dim=0).unsqueeze(0)  # [1, num_imgs*per_img_seq, hidden]

        global_imgs_sizes = torch.tensor(
            [[patch_dim, patch_dim]] * num_imgs, dtype=torch.int32, device="cuda"
        )
        cu_seqlens = torch.tensor(
            [i * per_img_seq for i in range(num_imgs + 1)], dtype=torch.int32, device="cuda"
        )
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=per_img_seq,
            max_seqlen_kv=per_img_seq,
        )

        (
            local_t,
            local_imgs_sizes,
            local_packed_seq_params,
            has_padding,
            num_padded_ranks,
            local_num_frames,
        ) = split_to_context_parallel_ranks_dynamic_res(
            global_t,
            global_imgs_sizes,
            global_packed_seq_params,
            cp_group=parallel_state.get_context_parallel_group(),
            fp8_enabled=False,
            patch_dim=patch_dim,
            temporal_patch_size=1,
        )

        # Non-temporal, no FP8, and num_imgs==cp_size ⇒ no padding of any kind.
        assert has_padding is False
        assert num_padded_ranks == 0
        assert local_num_frames is None

        # Each rank owns exactly one image.
        assert local_t.shape == (1, per_img_seq, hidden)
        assert local_imgs_sizes.shape == (1, 2)
        # The value in local_t identifies which image this rank owns.
        assert torch.all(local_t == float(cp_rank))

    @pytest.mark.internal
    def test_token_balanced_split_preserves_global_order(self):
        """Uneven image sizes are balanced and split/gather remains an exact roundtrip."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        patch_dim = 16
        hidden = 3 * patch_dim * patch_dim
        image_seqlens = [8, 7, 6, 5, 4, 3, 2, 1]
        chunks = [
            torch.full((seqlen, hidden), float(image_index), device="cuda")
            for image_index, seqlen in enumerate(image_seqlens)
        ]
        global_t = torch.cat(chunks, dim=0).unsqueeze(0)
        global_imgs_sizes = torch.tensor(
            [[patch_dim, patch_dim * seqlen] for seqlen in image_seqlens],
            dtype=torch.int32,
            device="cuda",
        )
        cu_seqlens = torch.tensor(
            [0, *torch.tensor(image_seqlens).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
        )
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=max(image_seqlens),
            max_seqlen_kv=max(image_seqlens),
        )

        local_t, local_sizes, _packed, _has_pad, _num_padded, _local_frames = (
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                balance_by_tokens=True,
                profile_partition=True,
            )
        )

        expected_num_images = 2 if cp_rank == 0 else 6
        expected_num_tokens = 15 if cp_rank == 0 else 21
        assert local_sizes.shape[0] == expected_num_images
        assert local_t.shape[1] == expected_num_tokens

        gathered = gather_from_context_parallel_ranks_dynamic_res(
            local_t.permute(1, 0, 2).contiguous(),
            cp_group=parallel_state.get_context_parallel_group(),
        )
        torch.testing.assert_close(gathered, global_t.permute(1, 0, 2).contiguous(), rtol=0, atol=0)

    @pytest.mark.internal
    def test_split_dynamic_res_temporal_aware_tubelets(self):
        """``temporal_patch_size > 1`` triggers the tubelet-aware split.

        ``split_to_context_parallel_ranks_dynamic_res`` is called **before**
        :meth:`RADIOViTModel._apply_temporal_grouping`, so its inputs are
        per-frame (one ``imgs_sizes`` entry and one ``cu_seqlens`` segment per
        frame). With two videos of 4 frames each (T=2 ⇒ 2 tubelets/video, 4
        tubelets total) split across cp_size=2, each rank owns 1 video = 4
        frames = 2 tubelets.
        """
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        patch_dim = 16
        per_img_seq = patch_dim * patch_dim
        hidden = 3 * patch_dim * patch_dim
        num_videos = 2
        frames_per_video = 4
        temporal_patch_size = 2
        total_frames = num_videos * frames_per_video  # = 8 (per-frame entries)

        chunks = [
            torch.full((per_img_seq, hidden), float(i), dtype=torch.float32, device="cuda")
            for i in range(total_frames)
        ]
        global_t = torch.cat(chunks, dim=0).unsqueeze(0)
        global_imgs_sizes = torch.tensor(
            [[patch_dim, patch_dim]] * total_frames, dtype=torch.int32, device="cuda"
        )
        cu_seqlens = torch.tensor(
            [i * per_img_seq for i in range(total_frames + 1)], dtype=torch.int32, device="cuda"
        )
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=per_img_seq,
            max_seqlen_kv=per_img_seq,
        )
        num_frames = torch.tensor([frames_per_video] * num_videos, dtype=torch.int32, device="cuda")

        local_t, local_imgs_sizes, _packed, has_padding, num_padded_ranks, local_num_frames = (
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                num_frames=num_frames,
                temporal_patch_size=temporal_patch_size,
            )
        )

        assert has_padding is False
        assert num_padded_ranks == 0
        # With a clean media-boundary split (target_split == media boundary),
        # each rank owns exactly one full video: frames_per_video frames.
        assert local_num_frames is not None
        assert int(local_num_frames.sum().item()) == frames_per_video
        # Each rank owns frames_per_video frames worth of patches.
        assert local_t.shape == (1, frames_per_video * per_img_seq, hidden)
        assert local_imgs_sizes.shape == (frames_per_video, 2)

    @pytest.mark.internal
    def test_split_dynamic_res_pads_when_too_few_images(self):
        """``num_padded_imgs`` > 0 path: 1 image with cp_size=2 must pad with a dummy."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        patch_dim = 16
        per_img_seq = patch_dim * patch_dim
        hidden = 3 * patch_dim * patch_dim
        global_t = torch.zeros((1, per_img_seq, hidden), dtype=torch.float32, device="cuda")
        global_imgs_sizes = torch.tensor([[patch_dim, patch_dim]], dtype=torch.int32, device="cuda")
        cu_seqlens = torch.tensor([0, per_img_seq], dtype=torch.int32, device="cuda")
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=per_img_seq,
            max_seqlen_kv=per_img_seq,
        )

        _local_t, _local_sizes, _packed, _has_pad, num_padded_ranks, _ = (
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                temporal_patch_size=1,
            )
        )
        # cp_size=2, num_imgs=1 ⇒ one dummy added ⇒ one rank is padded.
        assert num_padded_ranks == 1

    @pytest.mark.internal
    def test_token_balanced_split_preserves_dummy_rank_padding(self):
        """Token balancing keeps trailing CP dummy ranks removable by the gather."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        patch_dim = 16
        per_img_seq = patch_dim * patch_dim
        hidden = 3 * patch_dim * patch_dim
        global_t = torch.zeros((1, per_img_seq, hidden), device="cuda")
        global_imgs_sizes = torch.tensor([[patch_dim, patch_dim]], dtype=torch.int32, device="cuda")
        cu_seqlens = torch.tensor([0, per_img_seq], dtype=torch.int32, device="cuda")
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=per_img_seq,
            max_seqlen_kv=per_img_seq,
        )

        local_t, local_sizes, _packed, _has_pad, num_padded_ranks, _ = (
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                balance_by_tokens=True,
            )
        )

        assert local_t.numel() > 0
        assert local_sizes.shape == (1, 2)
        assert num_padded_ranks == 1

    @pytest.mark.internal
    def test_split_dynamic_res_sizes_dummy_for_pixel_shuffle(self):
        """CP dummy images can provide the 2x2 patch grid required by pixel shuffle."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        patch_dim = 16
        hidden = 3 * patch_dim * patch_dim
        global_t = torch.zeros((1, 1, hidden), dtype=torch.float32, device="cuda")
        global_imgs_sizes = torch.tensor([[patch_dim, patch_dim]], dtype=torch.int32, device="cuda")
        cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=1,
            max_seqlen_kv=1,
        )

        local_t, local_sizes, _packed, _has_pad, num_padded_ranks, _ = (
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                dummy_image_size=2 * patch_dim,
            )
        )

        expected_size = patch_dim if cp_rank == 0 else 2 * patch_dim
        expected_seqlen = 1 if cp_rank == 0 else 4
        assert local_sizes.tolist() == [[expected_size, expected_size]]
        assert local_t.shape == (1, expected_seqlen, hidden)
        assert num_padded_ranks == 1

    @pytest.mark.internal
    def test_split_dynamic_res_asserts_on_wrong_hidden_dim(self):
        """B10 regression: hidden dim must equal 3*patch_dim*patch_dim."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        patch_dim = 16
        per_img_seq = patch_dim * patch_dim
        wrong_hidden = 3 * patch_dim * patch_dim + 1  # off by one
        global_t = torch.zeros(
            (1, 2 * per_img_seq, wrong_hidden), dtype=torch.float32, device="cuda"
        )
        global_imgs_sizes = torch.tensor(
            [[patch_dim, patch_dim]] * 2, dtype=torch.int32, device="cuda"
        )
        cu_seqlens = torch.tensor(
            [0, per_img_seq, 2 * per_img_seq], dtype=torch.int32, device="cuda"
        )
        global_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=per_img_seq,
            max_seqlen_kv=per_img_seq,
        )

        with pytest.raises(AssertionError, match="3\\*patch_dim\\*patch_dim"):
            split_to_context_parallel_ranks_dynamic_res(
                global_t,
                global_imgs_sizes,
                global_packed_seq_params,
                cp_group=parallel_state.get_context_parallel_group(),
                patch_dim=patch_dim,
                temporal_patch_size=1,
            )

    @pytest.mark.internal
    def test_gather_from_context_parallel_ranks_drops_global_pad(self):
        """``gather_from_context_parallel_ranks`` removes the trailing pad columns."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        # Each rank contributes a [batch=1, seq=3, h=4] tensor of value cp_rank.
        local_t = torch.full((1, 3, 4), float(cp_rank), dtype=torch.float32, device="cuda")

        # Simulate global_pad=2 ⇒ trailing 2 columns of the gathered tensor get dropped.
        out = gather_from_context_parallel_ranks(
            local_t, global_pad=2, cp_group=parallel_state.get_context_parallel_group()
        )

        # cp_size * seq - global_pad = 2*3 - 2 = 4 effective columns.
        assert out.shape == (1, 4, 4)

    @pytest.mark.internal
    def test_gather_from_context_parallel_ranks_autograd_backward(self):
        """``GatherFromContextParallelRanks.backward`` must reduce-scatter gradients.

        We feed a ``[1, seq, h]`` tensor on each rank, all-gather along seq,
        sum the result, and backprop. The autograd backward path should run the
        reduce-scatter and yield a finite per-rank gradient.
        """
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=2)

        from megatron.core.parallel_state import get_context_parallel_rank

        cp_rank = get_context_parallel_rank()
        local_t = torch.full(
            (1, 4, 8), float(cp_rank + 1), dtype=torch.float32, device="cuda", requires_grad=True
        )

        gathered = GatherFromContextParallelRanks.apply(
            local_t, parallel_state.get_context_parallel_group()
        )
        loss = gathered.sum()
        loss.backward()

        assert local_t.grad is not None
        assert local_t.grad.shape == local_t.shape
        # Reduce-scatter of an all-ones grad gives a positive gradient on every rank.
        assert torch.all(local_t.grad > 0)
