# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for megatron.core.inference.moe.permute.

Tests cover:
- compute_local_tokens_per_expert: token counting against PyTorch reference
- compute_expert_offsets: prefix sums with and without alignment
- permute_tokens: expert grouping, data integrity, alignment padding
- slot map: recorded by permute_tokens and permute_and_quantize_mxfp8
- unpermute_tokens: weighted gather through the slot map, fp32 accumulation
- permute -> unpermute roundtrip
"""

import pytest
import torch


def _ref_tokens_per_expert(routing_map, local_expert_start, num_local_experts):
    """PyTorch reference for compute_local_tokens_per_expert."""
    counts = torch.zeros(num_local_experts, dtype=torch.int32, device=routing_map.device)
    for eid in routing_map.flatten():
        lid = eid.item() - local_expert_start
        if 0 <= lid < num_local_experts:
            counts[lid] += 1
    return counts


def _ref_expert_offsets(tokens_per_expert, alignment):
    """PyTorch reference for compute_expert_offsets."""
    aligned = tokens_per_expert.clone().to(torch.int32)
    for i in range(len(aligned)):
        if aligned[i] > 0 and alignment > 1:
            aligned[i] = ((aligned[i] + alignment - 1) // alignment) * alignment
    inc = torch.cumsum(aligned, dim=0)
    exc = inc - aligned
    return exc.to(torch.int32), inc.to(torch.int32)


def _vt(n):
    """Create a valid_tokens scalar int32 CUDA tensor."""
    return torch.tensor(n, dtype=torch.int32, device="cuda")


def _make_inputs(num_tokens, hidden_dim, topk, num_experts, seed=42):
    """Create random hidden states, probs, and routing_map."""
    torch.manual_seed(seed)
    hidden = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
    routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")
    return hidden, probs, routing_map


def _slot_map(rows):
    """Slot map from a nested list: the permuted row of each (token, slot), -1 if none."""
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def test_batch_invariant_squared_relu_applies_probs_before_fc2():
    """Match training's probability placement and BF16 rounding before FC2."""
    from megatron.core.activations import squared_relu
    from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu
    from megatron.core.inference.moe.activations import padded_squared_relu
    from megatron.core.inference.moe.batch_invariant import squared_relu_with_probs

    torch.manual_seed(17)
    rows, hidden, output_size = 37, 1856, 512
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(rows, device="cuda", dtype=torch.float32)
    fc2_weight = torch.randn(output_size, hidden, device="cuda", dtype=torch.bfloat16)
    permutation_map = torch.arange(rows, device="cuda", dtype=torch.int32)

    unweighted = padded_squared_relu(x, permutation_map, _vt(rows))
    actual = squared_relu_with_probs(x, permutation_map, _vt(rows), probs)
    expected_unweighted = squared_relu(x)
    # The kernel reproduces the fused training op (use_fused_weighted_squared_relu=True),
    # which keeps the square in FP32 and rounds to BF16 once. Eager ops would round the
    # square to BF16 first and land one ULP away for some elements.
    expected = weighted_squared_relu(x, probs.unsqueeze(1))

    assert torch.equal(unweighted, expected_unweighted)
    assert torch.equal(actual, expected)

    training_output = expected @ fc2_weight.T
    inference_output = actual @ fc2_weight.T
    old_inference_output = ((unweighted @ fc2_weight.T).float() * probs.unsqueeze(1)).to(
        torch.bfloat16
    )

    assert torch.equal(inference_output, training_output)
    assert not torch.equal(old_inference_output, training_output)


def test_padded_squared_relu_applies_tanh_soft_clamp():
    """config.activation_func_tanh_clamp_scale bounds the activation by ``s ** 2``.

    The reference keeps the clamped pre-activation in FP32 to match training's fused
    ``weighted_clamped_squared_relu``, rather than composing
    ``squared_relu(tanh_soft_clamp(x, s))`` — ``tanh_soft_clamp`` downcasts on return, so
    that composition squares a BF16 value instead.
    """
    from megatron.core.activations import squared_relu
    from megatron.core.inference.moe.activations import padded_squared_relu

    torch.manual_seed(23)
    rows, hidden, clamp_scale = 37, 512, 16.0
    # Scaled past the clamp so the tanh saturates; inside the linear region a dropped
    # clamp would be indistinguishable.
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 50.0
    permutation_map = torch.arange(rows, device="cuda", dtype=torch.int32)

    clamped = padded_squared_relu(x, permutation_map, _vt(rows), clamp_scale=clamp_scale)
    c = clamp_scale * torch.tanh(torch.clamp(x.float(), min=0.0) / clamp_scale)
    expected = (c**2).to(torch.bfloat16)

    # Bit-exact: no GEMM is involved, so the only op that could differ from the reference
    # is libdevice.tanh vs torch.tanh, and those agree in fp32.
    assert torch.equal(clamped, expected)
    assert clamped.max().item() <= clamp_scale**2
    # clamp_scale=None must leave the existing unclamped path bit-identical.
    assert torch.equal(padded_squared_relu(x, permutation_map, _vt(rows)), squared_relu(x))


def test_batch_invariant_clamped_squared_relu_matches_training_rounding():
    """The clamped batch-invariant kernel reproduces training's rounding sequence exactly.

    Compares against the fused training kernel itself, so a change to its rounding order
    surfaces here rather than silently diverging.
    """
    from megatron.core.fusions.fused_weighted_squared_relu import weighted_clamped_squared_relu
    from megatron.core.inference.moe.batch_invariant import squared_relu_with_probs

    torch.manual_seed(29)
    rows, hidden, clamp_scale = 37, 512, 16.0
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 50.0
    probs = torch.rand(rows, device="cuda", dtype=torch.float32)
    permutation_map = torch.arange(rows, device="cuda", dtype=torch.int32)

    actual = squared_relu_with_probs(x, permutation_map, _vt(rows), probs, clamp_scale)
    # Training applies the routing probability as a [rows, 1] weight broadcast over hidden.
    expected = weighted_clamped_squared_relu(x, probs.unsqueeze(1), clamp_scale)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("clamp_scale", [None, 16.0])
@pytest.mark.parametrize(
    "rows,n_used,hidden", [(1, 1, 1856), (37, 37, 1856), (300, 129, 1856), (256, 256, 2688)]
)
def test_batch_invariant_squared_relu_quantize_matches_unfused(rows, n_used, hidden, clamp_scale):
    """The fused BI activation + MXFP8 quantize kernel is bitwise the two-kernel sequence.

    Covers alignment-padding rows (permutation map -1), rows past n_used, magnitudes across
    the whole BF16 range (MXFP8 scale saturation, subnormals) and signed zeros.
    """
    from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu
    from megatron.core.inference.moe.batch_invariant import (
        squared_relu_with_probs,
        squared_relu_with_probs_quantize_mxfp8,
    )
    from megatron.core.inference.moe.fused_moe import _quantize_mxfp8_used_rows

    torch.manual_seed(rows * 7 + n_used)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
    x = x * torch.exp2(torch.randint(-60, 60, (rows, hidden // 32, 1), device="cuda")).repeat(
        1, 1, 32
    ).view(rows, hidden)
    x = x.to(torch.bfloat16)
    x[0, :32] = 0.0
    x[0, 32:64] = -0.0
    probs = torch.rand(rows, device="cuda", dtype=torch.float32)
    permutation_map = torch.arange(rows, device="cuda", dtype=torch.int32)
    permutation_map[1::5] = -1
    n_used_t = _vt(n_used)

    unfused = _quantize_mxfp8_used_rows(
        squared_relu_with_probs(
            x, permutation_map, n_used_t, probs, clamp_scale, zero_padding=True
        ),
        n_used_t,
    )
    fused = squared_relu_with_probs_quantize_mxfp8(x, permutation_map, n_used_t, probs, clamp_scale)

    assert torch.equal(
        fused.data[:n_used].view(torch.uint8), unfused.data[:n_used].view(torch.uint8)
    )
    assert torch.equal(fused.scale.view(torch.uint8), unfused.scale.view(torch.uint8))

    if clamp_scale is None:
        # Live rows also match quantizing training's fused weighted squared ReLU output.
        live = (permutation_map[:n_used] >= 0).nonzero().flatten()
        expected = weighted_squared_relu(x, probs.unsqueeze(1))
        expected[permutation_map < 0] = 0
        reference = _quantize_mxfp8_used_rows(expected, n_used_t)
        assert torch.equal(
            fused.data[live].view(torch.uint8), reference.data[live].view(torch.uint8)
        )
        assert torch.equal(fused.scale.view(torch.uint8), reference.scale.view(torch.uint8))


@pytest.mark.internal
class TestComputeLocalTokensPerExpert:

    @pytest.mark.parametrize("persistent", [False, True])
    @pytest.mark.parametrize("num_tokens", [1, 4, 16, 64, 128, 256, 512])
    @pytest.mark.parametrize("topk", [1, 2, 4, 6, 8])
    @pytest.mark.parametrize(
        "num_experts,num_local,start",
        [
            (4, 4, 0),  # all local, small expert count
            (8, 8, 0),  # all local (EP=1)
            (8, 4, 0),  # first half local (EP=2, rank 0)
            (8, 4, 4),  # second half local (EP=2, rank 1)
            (8, 2, 2),  # middle slice (EP=4, rank 1)
            (8, 1, 7),  # single expert local (EP=8, last rank)
            (32, 8, 0),  # 32 experts, first 8 local
            (32, 8, 24),  # 32 experts, last 8 local
            (128, 32, 0),  # 128 experts, first 32 local (EP=4, rank 0)
            (128, 32, 96),  # 128 experts, last 32 local (EP=4, rank 3)
        ],
    )
    def test_matches_reference(self, num_tokens, topk, num_experts, num_local, start, persistent):
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")
        result = compute_local_tokens_per_expert(
            routing_map, start, num_local, _vt(num_tokens), persistent=persistent
        )
        expected = _ref_tokens_per_expert(routing_map, start, num_local)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("persistent", [False, True])
    def test_no_local_tokens(self, persistent):
        """All tokens routed to non-local experts -> all zeros."""
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        routing_map = torch.full((16, 4), 99, dtype=torch.int64, device="cuda")
        result = compute_local_tokens_per_expert(routing_map, 0, 8, _vt(16), persistent=persistent)
        assert result.sum().item() == 0

    @pytest.mark.parametrize("persistent", [False, True])
    def test_single_expert_all_tokens(self, persistent):
        """All token-topk pairs route to a single local expert."""
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        num_tokens, topk, num_local = 32, 4, 8
        # The backing row makes an out-of-bounds count visible without an invalid read.
        routing_map = torch.full((num_tokens + 1, topk), 3, dtype=torch.int64, device="cuda")
        result = compute_local_tokens_per_expert(
            routing_map[:num_tokens], 0, num_local, _vt(num_tokens + 1), persistent=persistent
        )
        assert result[3].item() == num_tokens * topk
        assert result.sum().item() == num_tokens * topk

    @pytest.mark.parametrize("persistent", [False, True])
    @pytest.mark.parametrize("seed", [0, 7, 42, 123, 999])
    def test_total_count_equals_local_pairs(self, seed, persistent):
        """Sum of tokens_per_expert equals total routing pairs hitting local experts."""
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        torch.manual_seed(seed)
        num_tokens, topk, num_experts = 64, 6, 16
        local_start, num_local = 4, 4
        routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")
        result = compute_local_tokens_per_expert(
            routing_map, local_start, num_local, _vt(num_tokens), persistent=persistent
        )
        local_mask = (routing_map >= local_start) & (routing_map < local_start + num_local)
        assert result.sum().item() == local_mask.sum().item()

    @pytest.mark.parametrize("persistent", [False, True])
    def test_counts_into_caller_zeroed_buffer(self, persistent):
        """A caller-zeroed counter buffer is filled in place and returned."""
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        routing_map = torch.randint(0, 32, (64, 6), device="cuda")
        counts = torch.zeros(8, dtype=torch.int32, device="cuda")
        result = compute_local_tokens_per_expert(
            routing_map, 8, 8, _vt(64), persistent=persistent, pre_initialized_output_buffer=counts
        )
        assert result is counts
        expected = _ref_tokens_per_expert(routing_map, 8, 8)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("invalid", ["shape", "dtype", "stride"])
    def test_rejects_invalid_counter_buffer(self, invalid):
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        counts = {
            "shape": torch.zeros(7, dtype=torch.int32, device="cuda"),
            "dtype": torch.zeros(8, dtype=torch.int64, device="cuda"),
            "stride": torch.zeros(16, dtype=torch.int32, device="cuda")[::2],
        }[invalid]
        routing_map = torch.zeros(4, 2, dtype=torch.int64, device="cuda")
        with pytest.raises(AssertionError):
            compute_local_tokens_per_expert(
                routing_map, 0, 8, _vt(4), pre_initialized_output_buffer=counts
            )


@pytest.mark.internal
class TestComputeExpertOffsets:

    @pytest.mark.parametrize("alignment", [1, 8, 16, 32, 64, 128])
    @pytest.mark.parametrize(
        "tpe_values",
        [
            [5, 0, 12, 3, 0, 7, 1, 20],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [100, 0, 0, 50],
            [1],
            [33, 33, 33, 33, 33, 33, 33, 33],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            [127, 0, 129, 0, 1, 0, 255, 0],
        ],
    )
    def test_matches_reference(self, alignment, tpe_values):
        from megatron.core.inference.moe.permute import compute_expert_offsets

        tpe = torch.tensor(tpe_values, dtype=torch.int32, device="cuda")
        exc, inc = compute_expert_offsets(tpe, alignment=alignment)
        ref_exc, ref_inc = _ref_expert_offsets(tpe, alignment)
        torch.testing.assert_close(exc, ref_exc, atol=0, rtol=0)
        torch.testing.assert_close(inc, ref_inc, atol=0, rtol=0)

    @pytest.mark.parametrize("n_experts", [1, 2, 4, 8, 16, 32, 64, 128])
    def test_exclusive_starts_at_zero(self, n_experts):
        from megatron.core.inference.moe.permute import compute_expert_offsets

        tpe = torch.randint(1, 50, (n_experts,), dtype=torch.int32, device="cuda")
        exc, inc = compute_expert_offsets(tpe, alignment=1)
        assert exc[0].item() == 0
        assert inc[-1].item() == tpe.sum().item()

    def test_zero_experts_skipped(self):
        """Experts with 0 tokens should not consume any aligned space."""
        from megatron.core.inference.moe.permute import compute_expert_offsets

        tpe = torch.tensor([0, 5, 0, 3], dtype=torch.int32, device="cuda")
        exc, inc = compute_expert_offsets(tpe, alignment=32)
        # Expert 0: 0 tokens -> 0 aligned -> exc=0, inc=0
        assert exc[0].item() == 0
        assert inc[0].item() == 0
        # Expert 1: 5 tokens -> 32 aligned -> exc=0, inc=32
        assert exc[1].item() == 0
        assert inc[1].item() == 32
        # Expert 2: 0 tokens -> exc=32, inc=32
        assert exc[2].item() == 32
        assert inc[2].item() == 32

    @pytest.mark.parametrize("alignment", [16, 32, 128])
    def test_all_offsets_aligned(self, alignment):
        """Every inclusive offset should be a multiple of alignment."""
        from megatron.core.inference.moe.permute import compute_expert_offsets

        tpe = torch.tensor([3, 7, 0, 15, 1, 0, 50, 2], dtype=torch.int32, device="cuda")
        exc, inc = compute_expert_offsets(tpe, alignment=alignment)
        for i in range(len(tpe)):
            assert (
                inc[i].item() % alignment == 0
            ), f"inc[{i}]={inc[i].item()} not aligned to {alignment}"
            assert (
                exc[i].item() % alignment == 0
            ), f"exc[{i}]={exc[i].item()} not aligned to {alignment}"


class TestPermuteTokens:

    @pytest.mark.parametrize(
        "num_tokens,hidden_dim,topk,num_experts",
        [
            (1, 64, 1, 4),
            (1, 128, 8, 8),
            (4, 64, 2, 4),
            (16, 128, 2, 8),
            (32, 64, 4, 8),
            (64, 256, 6, 8),
            (128, 128, 8, 128),
            (256, 64, 2, 32),
            (512, 128, 6, 16),
        ],
    )
    def test_data_integrity(self, num_tokens, hidden_dim, topk, num_experts):
        """Every permuted row matches the original token's hidden state."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(num_tokens, hidden_dim, topk, num_experts)
        perm_h, perm_p, perm_map, offs = permute_tokens(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=1
        )

        # Only rows [0, n_used) are initialized; the rest are uninitialized padding.
        n_used = offs[-1].item()
        for i in range(n_used):
            src = perm_map[i].item()
            if src < 0:
                continue
            torch.testing.assert_close(
                perm_h[i], hidden[src], msg=f"Row {i} (src={src}) hidden mismatch"
            )

    @pytest.mark.parametrize("alignment", [1, 16, 32, 64, 128])
    @pytest.mark.parametrize("num_tokens,topk,num_experts", [(16, 2, 4), (64, 4, 8), (128, 8, 32)])
    def test_offsets_are_aligned(self, alignment, num_tokens, topk, num_experts):
        """Inclusive offsets are multiples of alignment."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(num_tokens, 128, topk, num_experts)
        _, _, _, offs = permute_tokens(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=alignment
        )
        if alignment > 1:
            for i in range(offs.shape[0]):
                assert (
                    offs[i].item() % alignment == 0
                ), f"Offset {i}={offs[i].item()} not aligned to {alignment}"

    @pytest.mark.parametrize(
        "num_tokens,topk,num_experts,alignment",
        [(8, 2, 4, 128), (32, 2, 4, 128), (16, 4, 8, 64), (64, 6, 8, 32)],
    )
    def test_padding_rows_have_neg1(self, num_tokens, topk, num_experts, alignment):
        """Padding rows in permutation_map are -1."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(num_tokens, 64, topk, num_experts)
        _, _, perm_map, offs = permute_tokens(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=alignment
        )
        # Only [0, n_used) is initialized; beyond that is uninitialized padding.
        perm_map_used = perm_map[: offs[-1].item()]
        padding_mask = perm_map_used == -1
        real_mask = perm_map_used >= 0
        assert padding_mask.sum() > 0, "Expected some padding rows with large alignment"
        assert real_mask.sum() > 0, "Expected some real rows"

    def test_zero_padding_rows_for_grouped_gemm(self):
        """The MXFP8 path materializes zeros while empty experts stay at zero rows."""
        from megatron.core.inference.moe.permute import permute_tokens

        num_tokens, hidden_dim, num_experts = 19, 64, 4
        hidden = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(num_tokens, 2, device="cuda", dtype=torch.float32)
        # Expert 3 is deliberately absent; the other counts are not 128-aligned.
        routing_map = torch.tensor(
            [[token % 3, (token + 1) % 3] for token in range(num_tokens)],
            device="cuda",
            dtype=torch.int64,
        )

        permuted, _, permutation_map, offsets = permute_tokens(
            hidden,
            probs,
            routing_map,
            0,
            num_experts,
            _vt(num_tokens),
            alignment=128,
            row_alignment=128,
            zero_padding=True,
        )

        n_used = offsets[-1].item()
        padding_mask = permutation_map[:n_used] == -1
        assert padding_mask.any()
        assert torch.count_nonzero(permuted[:n_used][padding_mask]) == 0

        splits = torch.cat((offsets[:1], offsets[1:] - offsets[:-1]))
        assert splits.tolist() == [128, 128, 128, 0]

    @pytest.mark.parametrize("activation", ["squared_relu", "swiglu"])
    def test_activation_zeroes_grouped_gemm_padding(self, activation):
        """FC2 quantization sees zeros for every aligned padding row."""
        from megatron.core.inference.moe.activations import padded_squared_relu, padded_swiglu

        rows, width, real_rows = 256, 64, 13
        permutation_map = torch.full((rows,), -1, device="cuda", dtype=torch.int32)
        permutation_map[:real_rows] = torch.arange(real_rows, device="cuda", dtype=torch.int32)
        input_width = 2 * width if activation == "swiglu" else width
        x = torch.randn(rows, input_width, device="cuda", dtype=torch.bfloat16)
        func = padded_swiglu if activation == "swiglu" else padded_squared_relu

        output = func(x, permutation_map, _vt(rows), zero_padding=True)

        assert torch.count_nonzero(output[real_rows:]) == 0

    @pytest.mark.parametrize(
        "num_tokens,topk,num_experts", [(16, 2, 4), (32, 4, 8), (64, 6, 16), (128, 8, 128)]
    )
    @pytest.mark.parametrize("alignment", [1, 32, 128])
    def test_total_real_rows_equals_routed_pairs(self, num_tokens, topk, num_experts, alignment):
        """Number of non-padding rows equals total (token, topk) pairs routed locally."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(num_tokens, 64, topk, num_experts)
        _, _, perm_map, offs = permute_tokens(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=alignment
        )
        real_count = (perm_map[: offs[-1].item()] >= 0).sum().item()
        # All experts are local, so every pair should appear
        assert real_count == num_tokens * topk

    @pytest.mark.parametrize(
        "num_tokens,topk,num_experts,local_start,num_local",
        [
            (64, 4, 8, 2, 3),  # experts 2, 3, 4
            (64, 4, 8, 0, 1),  # only expert 0
            (64, 4, 8, 7, 1),  # only expert 7
            (128, 6, 16, 4, 8),  # experts 4-11
            (32, 2, 32, 16, 16),  # second half of 32
            (256, 8, 128, 0, 32),  # first 32 of 128
        ],
    )
    def test_expert_subset(self, num_tokens, topk, num_experts, local_start, num_local):
        """Only tokens routed to local experts appear in output."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(num_tokens, 64, topk, num_experts)
        _, _, perm_map, offs = permute_tokens(
            hidden, probs, routing_map, local_start, num_local, _vt(num_tokens), alignment=1
        )
        real_count = (perm_map[: offs[-1].item()] >= 0).sum().item()
        local_mask = (routing_map >= local_start) & (routing_map < local_start + num_local)
        expected_count = local_mask.sum().item()
        assert real_count == expected_count

    @pytest.mark.parametrize("hidden_dim", [32, 64, 128, 256, 512, 1024, 2688])
    def test_various_hidden_dims(self, hidden_dim):
        """Permute works across various hidden dimensions including non-power-of-2."""
        from megatron.core.inference.moe.permute import permute_tokens

        hidden, probs, routing_map = _make_inputs(32, hidden_dim, 4, 8)
        perm_h, _, perm_map, offs = permute_tokens(
            hidden, probs, routing_map, 0, 8, _vt(32), alignment=1
        )
        # Spot-check first real row within the initialized range
        for i in range(offs[-1].item()):
            src = perm_map[i].item()
            if src >= 0:
                torch.testing.assert_close(perm_h[i], hidden[src])
                break


@pytest.mark.internal
class TestSlotMap:

    @pytest.mark.parametrize("producer", ["permute_tokens", "permute_and_quantize_mxfp8"])
    def test_slot_map_indexes_each_local_pair(self, producer):
        """slot_map[t, k] is the permuted row of (t, k) for local experts and -1 otherwise."""
        from megatron.core.inference.moe import permute

        num_tokens, topk, num_experts, local_start, num_local = 300, 6, 16, 4, 8
        hidden, probs, routing_map = _make_inputs(num_tokens, 64, topk, num_experts)
        _, perm_p, perm_map, offs, slot_map = getattr(permute, producer)(
            hidden,
            probs,
            routing_map,
            local_start,
            num_local,
            _vt(num_tokens),
            alignment=128,
            return_slot_map=True,
        )
        is_local = (routing_map >= local_start) & (routing_map < local_start + num_local)
        assert is_local.any() and not is_local.all()
        assert slot_map.shape == (num_tokens, topk) and slot_map.dtype == torch.int32
        assert torch.all(slot_map[~is_local] == -1)
        # Every local pair owns one live row, which holds its token and its probability.
        rows = slot_map[is_local].long()
        assert rows.min().item() >= 0 and rows.max().item() < offs[-1].item()
        assert rows.unique().numel() == rows.numel()
        tokens = is_local.nonzero(as_tuple=True)[0].to(torch.int32)
        assert torch.equal(perm_map[rows], tokens)
        assert torch.equal(perm_p[rows], probs[is_local])

    @pytest.mark.parametrize("valid", [5, 17])
    def test_unpermute_writes_only_valid_rows(self, valid):
        """Only the first valid_tokens rows are read from the slot map and written to out."""
        from megatron.core.inference.moe.permute import permute_tokens, unpermute_tokens

        num_tokens, topk, hidden_dim = 16, 2, 32
        live = min(valid, num_tokens)
        hidden, probs, routing_map = _make_inputs(num_tokens, hidden_dim, topk, 4)
        perm_h, perm_p, _, _, slot_map = permute_tokens(
            hidden, probs, routing_map, 0, 4, _vt(valid), return_slot_map=True
        )
        # Back both views with a guard row so an off-by-one is visible and safe to test.
        slots = torch.nn.functional.pad(slot_map, (0, 0, 0, 1), value=-1)
        out = torch.full((num_tokens + 1, hidden_dim), 7.0, device="cuda", dtype=torch.float32)
        unpermute_tokens(perm_h, perm_p, slots[:num_tokens], _vt(valid), out=out[:num_tokens])
        ref = hidden[:live].float() * probs[:live].sum(dim=1, keepdim=True)
        torch.testing.assert_close(out[:live], ref, atol=1e-2, rtol=1e-2)
        assert torch.all(out[live:] == 7.0)


@pytest.mark.internal
class TestUnpermuteTokens:

    def test_weighted_gather(self):
        """Unpermute correctly accumulates prob-weighted expert outputs."""
        from megatron.core.inference.moe.permute import unpermute_tokens

        num_tokens, hidden_dim = 4, 8
        expert_output = torch.ones(3, hidden_dim, device="cuda", dtype=torch.bfloat16)
        permuted_probs = torch.tensor([0.5, 0.3, 0.7], device="cuda", dtype=torch.float32)
        # Rows 0 and 1 belong to token 0, row 2 to token 2's second slot (its first slot
        # is not local); tokens 1 and 3 have no local expert.
        slot_map = _slot_map([[0, 1], [-1, -1], [-1, 2], [-1, -1]])

        result = unpermute_tokens(expert_output, permuted_probs, slot_map, _vt(num_tokens))

        assert result.dtype == torch.float32
        # Token 0: 0.5 * 1.0 + 0.3 * 1.0 = 0.8
        torch.testing.assert_close(
            result[0], torch.full((hidden_dim,), 0.8, device="cuda"), atol=1e-5, rtol=1e-5
        )
        # Tokens 1 and 3: no local expert -> written as 0
        assert torch.count_nonzero(result[1]) == 0 and torch.count_nonzero(result[3]) == 0
        # Token 2: 0.7 * 1.0 = 0.7
        torch.testing.assert_close(
            result[2], torch.full((hidden_dim,), 0.7, device="cuda"), atol=1e-5, rtol=1e-5
        )

    @pytest.mark.parametrize("hidden_dim", [8, 64, 128, 256, 512, 2688])
    def test_various_hidden_dims(self, hidden_dim):
        """Unpermute works across various hidden dimensions."""
        from megatron.core.inference.moe.permute import unpermute_tokens

        num_tokens = 8
        expert_output = torch.randn(4, hidden_dim, device="cuda", dtype=torch.bfloat16)
        permuted_probs = torch.tensor([1.0, 1.0, 1.0, 1.0], device="cuda", dtype=torch.float32)
        slot_map = _slot_map([[0], [1], [2], [3], [-1], [-1], [-1], [-1]])

        result = unpermute_tokens(expert_output, permuted_probs, slot_map, _vt(num_tokens))
        assert result.shape == (num_tokens, hidden_dim)
        # First 4 tokens should have values, rest should be zero
        for t in range(4):
            torch.testing.assert_close(result[t], expert_output[t].float(), atol=1e-5, rtol=1e-5)
        for t in range(4, num_tokens):
            assert result[t].sum().item() == 0

    def test_batch_invariant_unpermute_is_token_local(self):
        """Unrelated earlier tokens must not affect another token's top-k sum."""
        from megatron.core.inference.moe.permute import unpermute_tokens
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        hidden_dim = 8

        # Token 1 has two unit contributions in both layouts. Layout B adds a
        # huge unrelated token-0 contribution before it; token 1 must not drift.
        expert_output_a = torch.ones(2, hidden_dim, device="cuda", dtype=torch.bfloat16)
        slots_a = _slot_map([[-1, -1], [0, 1]])

        expert_output_b = torch.ones(3, hidden_dim, device="cuda", dtype=torch.bfloat16)
        expert_output_b[0] = 1e20
        slots_b = _slot_map([[0, -1], [1, 2]])

        with set_batch_invariant_mode(True):
            out_a = unpermute_tokens(expert_output_a, None, slots_a, _vt(2))
            out_b = unpermute_tokens(expert_output_b, None, slots_b, _vt(2))

        expected = torch.full((hidden_dim,), 2.0, device="cuda")
        torch.testing.assert_close(out_a[1], expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_b[1], expected, rtol=0.0, atol=0.0)

    def test_batch_invariant_unpermute_accumulates_in_fp64_in_expert_order(self):
        from megatron.core.inference.moe.permute import unpermute_tokens
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        # In row order the unit survives in fp64 only in column 0. Two of the slot orders
        # add the unit last and would preserve it in both columns.
        rows = torch.tensor(
            [[2**24, 2**60], [1, 1], [-(2**24), -(2**60)]], dtype=torch.bfloat16, device="cuda"
        )
        slots = _slot_map([[0, 1, 2, -1], [2, -1, 0, 1], [0, 2, -1, 1], [-1, 2, 1, 0]])
        with set_batch_invariant_mode(True):
            out = unpermute_tokens(rows, None, slots, _vt(4))
        expected = torch.tensor([1.0, 0.0], device="cuda").expand(4, 2)
        assert torch.equal(out, expected)


@pytest.mark.internal
class TestPermuteUnpermuteRoundtrip:

    @pytest.mark.parametrize(
        "num_tokens,hidden_dim,topk,num_experts,alignment",
        [
            (1, 64, 1, 4, 1),
            (1, 128, 1, 4, 128),
            (8, 64, 1, 4, 1),
            (16, 64, 2, 4, 1),
            (16, 64, 2, 4, 32),
            (32, 128, 4, 8, 32),
            (32, 128, 4, 8, 128),
            (64, 256, 6, 8, 1),
            (64, 256, 6, 8, 128),
            (128, 128, 8, 32, 1),
            (128, 128, 8, 32, 128),
            (256, 64, 2, 128, 32),
            (64, 2688, 8, 128, 128),  # nanov3-like hidden_dim
        ],
    )
    def test_roundtrip_identity(self, num_tokens, hidden_dim, topk, num_experts, alignment):
        """permute -> (identity transform) -> unpermute recovers weighted sum of inputs."""
        from megatron.core.inference.moe.permute import permute_tokens, unpermute_tokens

        torch.manual_seed(42)
        hidden = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
        routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")

        perm_h, perm_p, _, _, slot_map = permute_tokens(
            hidden,
            probs,
            routing_map,
            0,
            num_experts,
            _vt(num_tokens),
            alignment=alignment,
            return_slot_map=True,
        )
        # Pass permuted hidden directly through (identity expert)
        result = unpermute_tokens(perm_h, perm_p, slot_map, _vt(num_tokens))

        # Build reference: for each token, sum prob[k] * hidden[token] over topk
        ref = torch.zeros(num_tokens, hidden_dim, device="cuda", dtype=torch.float32)
        for t in range(num_tokens):
            prob_sum = probs[t].sum()
            ref[t] = hidden[t].float() * prob_sum

        torch.testing.assert_close(result, ref, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize(
        "local_start,num_local,num_experts",
        [(0, 4, 8), (4, 4, 8), (0, 1, 8), (0, 8, 8), (0, 32, 128), (96, 32, 128)],
    )
    def test_roundtrip_with_expert_subset(self, local_start, num_local, num_experts):
        """Roundtrip works when only a subset of experts are local."""
        from megatron.core.inference.moe.permute import permute_tokens, unpermute_tokens

        torch.manual_seed(42)
        num_tokens, hidden_dim, topk = 64, 128, 4
        hidden = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
        routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")

        perm_h, perm_p, _, _, slot_map = permute_tokens(
            hidden,
            probs,
            routing_map,
            local_start,
            num_local,
            _vt(num_tokens),
            alignment=32,
            return_slot_map=True,
        )
        result = unpermute_tokens(perm_h, perm_p, slot_map, _vt(num_tokens))

        # Reference: only accumulate probs for local experts
        ref = torch.zeros(num_tokens, hidden_dim, device="cuda", dtype=torch.float32)
        for t in range(num_tokens):
            local_prob_sum = 0.0
            for k in range(topk):
                eid = routing_map[t, k].item()
                if local_start <= eid < local_start + num_local:
                    local_prob_sum += probs[t, k].item()
            ref[t] = hidden[t].float() * local_prob_sum

        torch.testing.assert_close(result, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.internal
class TestPermuteNonContiguousStrides:
    """Regression tests ensuring permute.py kernels honor arbitrary 2D/1D strides (#10533)."""

    @pytest.mark.parametrize("persistent", [False, True])
    def test_compute_local_tokens_noncontiguous_routing_map(self, persistent):
        from megatron.core.inference.moe.permute import compute_local_tokens_per_expert

        torch.manual_seed(101)
        base_rm = torch.randint(0, 8, (32, 8), dtype=torch.int32, device="cuda")
        col_slice = base_rm[:, :4]
        row_slice = base_rm[::2, :4]
        transposed = base_rm[:4, :16].T

        for view in (col_slice, row_slice, transposed):
            expected = _ref_tokens_per_expert(view, 2, 4)
            actual = compute_local_tokens_per_expert(
                view, 2, 4, _vt(view.shape[0]), persistent=persistent
            )
            assert torch.equal(actual, expected)

    def test_permute_and_unpermute_noncontiguous_views(self):
        from megatron.core.inference.moe.permute import permute_tokens, unpermute_tokens
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        torch.manual_seed(202)
        num_tokens, hidden_dim, topk, num_experts = 24, 96, 4, 8
        valid = 18

        hidden_base = torch.randn(
            num_tokens * 2, hidden_dim * 2, device="cuda", dtype=torch.bfloat16
        )
        probs_base = torch.rand(num_tokens * 2, topk * 2, device="cuda", dtype=torch.float32)
        rm_base = torch.randint(
            0, num_experts, (num_tokens * 2, topk * 2), device="cuda", dtype=torch.int32
        )

        hidden_nc = hidden_base[::2, :hidden_dim]
        probs_nc = probs_base[::2, :topk]
        rm_nc = rm_base[::2, :topk]

        assert not hidden_nc.is_contiguous()
        assert not probs_nc.is_contiguous()
        assert not rm_nc.is_contiguous()

        ph_ref, pp_ref, _, offs_ref, sm_ref = permute_tokens(
            hidden_nc.contiguous(),
            probs_nc.contiguous(),
            rm_nc.contiguous(),
            0,
            num_experts,
            _vt(valid),
            alignment=16,
            return_slot_map=True,
        )
        ph_nc, pp_nc, _, offs_nc, sm_nc = permute_tokens(
            hidden_nc,
            probs_nc,
            rm_nc,
            0,
            num_experts,
            _vt(valid),
            alignment=16,
            return_slot_map=True,
        )
        assert torch.equal(offs_nc, offs_ref)

        # Also test non-contiguous expert_output, permuted_probs, slot_map, and pre-allocated out.
        exp_parent = torch.zeros(
            ph_nc.shape[0] * 2, hidden_dim * 2, dtype=ph_nc.dtype, device="cuda"
        )
        exp_parent[::2, :hidden_dim].copy_(ph_nc)
        exp_nc = exp_parent[::2, :hidden_dim]

        pp_parent = torch.zeros(pp_nc.shape[0] * 2, dtype=pp_nc.dtype, device="cuda")
        pp_parent[::2].copy_(pp_nc)
        pp_strided = pp_parent[::2]

        sm_parent = torch.full((num_tokens, topk * 2), -99, dtype=torch.int32, device="cuda")
        sm_parent[:, :topk].copy_(sm_nc)
        sm_strided = sm_parent[:, :topk]

        out_parent = torch.full(
            (num_tokens, hidden_dim * 2), 7.5, dtype=torch.float32, device="cuda"
        )
        out_nc = out_parent[:, :hidden_dim]
        expected_siblings = out_parent[:, hidden_dim:].clone()

        out_ref = unpermute_tokens(ph_ref, pp_ref, sm_ref, _vt(valid))
        unpermute_tokens(exp_nc, pp_strided, sm_strided, _vt(valid), out=out_nc)

        assert torch.equal(out_nc[:valid], out_ref[:valid])
        assert torch.equal(out_parent[:, hidden_dim:], expected_siblings)

        # Also verify batch_invariant=True path with non-contiguous expert_output, slot_map, out.
        with set_batch_invariant_mode(True):
            out_bi_ref = unpermute_tokens(ph_ref, None, sm_ref, _vt(valid))
            out_bi_parent = torch.full(
                (num_tokens, hidden_dim * 2), 3.25, dtype=torch.float32, device="cuda"
            )
            out_bi_nc = out_bi_parent[:, :hidden_dim]
            expected_bi_siblings = out_bi_parent[:, hidden_dim:].clone()
            unpermute_tokens(exp_nc, None, sm_strided, _vt(valid), out=out_bi_nc)
            assert torch.equal(out_bi_nc[:valid], out_bi_ref[:valid])
            assert torch.equal(out_bi_parent[:, hidden_dim:], expected_bi_siblings)

    def test_permute_and_quantize_mxfp8_noncontiguous_views(self):
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8, unpermute_tokens

        torch.manual_seed(303)
        num_tokens, K, topk, num_experts = 16, 128, 2, 4
        valid = 12

        hidden_base = torch.randn(num_tokens, K * 2, device="cuda", dtype=torch.bfloat16)
        probs_base = torch.rand(num_tokens, topk * 2, device="cuda", dtype=torch.float32)
        rm_base = torch.randint(
            0, num_experts, (num_tokens, topk * 2), device="cuda", dtype=torch.int32
        )

        hidden_nc = hidden_base[:, :K]
        probs_nc = probs_base[:, :topk]
        rm_nc = rm_base[:, :topk]

        mxfp8_ref, pp_ref, _, offs_ref, sm_ref = permute_and_quantize_mxfp8(
            hidden_nc.contiguous(),
            probs_nc.contiguous(),
            rm_nc.contiguous(),
            0,
            num_experts,
            _vt(valid),
            alignment=128,
            return_slot_map=True,
        )
        mxfp8_nc, pp_nc, _, offs_nc, sm_nc = permute_and_quantize_mxfp8(
            hidden_nc,
            probs_nc,
            rm_nc,
            0,
            num_experts,
            _vt(valid),
            alignment=128,
            return_slot_map=True,
        )
        assert torch.equal(offs_nc, offs_ref)
        # Gather through slot_map so atomic row ordering differences cancel out.
        out_ref = unpermute_tokens(mxfp8_ref.data.to(torch.bfloat16), pp_ref, sm_ref, _vt(valid))
        out_nc = unpermute_tokens(mxfp8_nc.data.to(torch.bfloat16), pp_nc, sm_nc, _vt(valid))
        assert torch.equal(out_nc[:valid], out_ref[:valid])
