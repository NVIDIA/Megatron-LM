# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CSA_OPERATION_DETERMINISM,
    CompressedSparseAttention,
    CompressedSparseAttentionSubmodules,
    Compressor,
    CompressorSubmodules,
    CSAIndexer,
    CSAIndexerSubmodules,
    _apply_rope,
    _compute_unfused_csa_non_compressed_lse,
    _get_compress_causal_mask_cached,
    _get_compress_valid_counts_cached,
    _pool_compressor_values,
    build_cu_seqlens_kv_full,
    cat_per_segment,
    get_compress_topk_idxs,
    get_compress_topk_idxs_thd,
    get_window_topk_idxs,
    get_window_topk_idxs_thd,
    unfused_compressed_sparse_attn,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    FusedDSAIndexerLoss,
    compute_dsa_indexer_loss,
    fused_qk_topk_naive,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from fast_hadamard_transform import hadamard_transform as _hadamard_transform

    HAVE_HADAMARD = True
except ImportError:
    HAVE_HADAMARD = False
    _hadamard_transform = None

pytestmark = pytest.mark.single_rank


def mock_hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Mock implementation of hadamard_transform for testing without the library installed."""
    return x * scale


class _DisabledContextTracker:
    """Track whether a projection runs inside the FP8-disabled context."""

    def __init__(self):
        self.depth = 0
        self.entries = 0

    def __call__(self, _config, is_init=False):
        assert not is_init
        return self

    def __enter__(self):
        self.depth += 1
        self.entries += 1
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.depth -= 1
        return False


@pytest.fixture(autouse=True)
def patch_hadamard_if_needed():
    """Automatically patch hadamard_transform in both dsa and csa modules if not installed."""
    if not HAVE_HADAMARD:
        with (
            patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.hadamard_transform',
                mock_hadamard_transform,
            ),
            patch(
                'megatron.core.transformer.experimental_attention_variant.csa.rotate_activation',
                lambda x: x * (x.size(-1) ** -0.5),
            ),
        ):
            yield
    else:
        yield


# ===========================================================================
# Helper function tests
# ===========================================================================


class _SingleRankTP:
    @staticmethod
    def size():
        return 1


class _SingleRankPG:
    tp = _SingleRankTP()


class _TwoRankTP:
    @staticmethod
    def size():
        return 2


class _TwoRankPG:
    tp = _TwoRankTP()


def test_csa_rejects_explicit_attention_mask():
    """The native SBHD slice must not silently ignore padding or document boundaries."""
    with pytest.raises(ValueError, match="implicit causal mask"):
        CompressedSparseAttention.forward(
            None, query=None, key=None, value=None, attention_mask=torch.zeros(1, 1, 1, 1)
        )


def test_all_csa_operations_declare_determinism():
    """Every eager CSA operation declares a valid bit-exact determinism status."""
    valid_statuses = {"deterministic", "nondeterministic", "unknown"}
    assert set(CSA_OPERATION_DETERMINISM) == {
        "unfused_sparse_attention",
        "non_compressed_lse",
        "compressor_pooling",
    }
    assert set(CSA_OPERATION_DETERMINISM.values()) <= valid_statuses


def test_compressed_causal_metadata_is_cached_and_correct():
    ratio, seqlen, n_compressed = 4, 12, 3
    device_str = "cpu"
    _get_compress_causal_mask_cached.cache_clear()
    _get_compress_valid_counts_cached.cache_clear()

    mask = _get_compress_causal_mask_cached(ratio, seqlen, n_compressed, device_str)
    valid_counts = _get_compress_valid_counts_cached(ratio, seqlen, device_str)

    assert mask is _get_compress_causal_mask_cached(ratio, seqlen, n_compressed, device_str)
    assert valid_counts is _get_compress_valid_counts_cached(ratio, seqlen, device_str)
    expected_counts = torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
    expected_mask = torch.where(
        torch.arange(n_compressed).unsqueeze(0) >= expected_counts, float("-inf"), 0.0
    )
    torch.testing.assert_close(valid_counts, expected_counts)
    torch.testing.assert_close(mask, expected_mask)
    assert mask.unsqueeze(0).expand(2, -1, -1).stride(0) == 0


@pytest.mark.parametrize("layout", ["sbhd", "thd"])
def test_unfused_csa_non_compressed_lse_matches_window_and_sink_oracle(layout):
    torch.manual_seed(17)
    num_heads, head_dim = 2, 4
    sink = torch.randn(num_heads, requires_grad=True)

    if layout == "sbhd":
        seqlen_q, batch_size, n_kv = 3, 2, 5
        query = torch.randn(seqlen_q, batch_size, num_heads, head_dim, requires_grad=True)
        kv_full = torch.randn(n_kv, batch_size, head_dim, requires_grad=True)
        window_indices = torch.tensor([[[-1, 0], [0, 1], [1, 2]], [[-1, 0], [0, 2], [2, 4]]])
        expected = torch.empty(batch_size, num_heads, seqlen_q)
        with torch.no_grad():
            for batch in range(batch_size):
                for row in range(seqlen_q):
                    for head in range(num_heads):
                        logits = [sink[head]]
                        for key_index in window_indices[batch, row]:
                            if key_index >= 0:
                                logits.append(
                                    torch.dot(query[row, batch, head], kv_full[key_index, batch])
                                )
                        expected[batch, head, row] = torch.logsumexp(torch.stack(logits), dim=0)
    else:
        seqlen_q, batch_size, n_kv = 4, 1, 6
        query = torch.randn(seqlen_q, num_heads, head_dim, requires_grad=True)
        kv_full = torch.randn(n_kv, head_dim, requires_grad=True)
        window_indices = torch.tensor([[-1, 0], [0, 1], [2, 3], [4, 5]])
        expected = torch.empty(batch_size, num_heads, seqlen_q)
        with torch.no_grad():
            for row in range(seqlen_q):
                for head in range(num_heads):
                    logits = [sink[head]]
                    for key_index in window_indices[row]:
                        if key_index >= 0:
                            logits.append(torch.dot(query[row, head], kv_full[key_index]))
                    expected[0, head, row] = torch.logsumexp(torch.stack(logits), dim=0)

    actual = _compute_unfused_csa_non_compressed_lse(
        query, kv_full, sink, window_indices, softmax_scale=1.0
    )

    assert actual.shape == (batch_size, num_heads, seqlen_q)
    assert actual.dtype == torch.float32
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected)

    for teacher_tensor in (query, kv_full, sink):
        assert teacher_tensor.grad is None


def _independent_csa_indexer_loss(
    index_scores,
    topk_indices,
    query,
    compressed_kv,
    window_kv,
    window_indices,
    sink,
    *,
    sparse_loss,
    loss_coeff,
):
    """Compute a small-loop CSA teacher oracle with the complete denominator."""
    batch_size, seqlen_q, n_compressed = index_scores.shape
    num_heads = query.shape[2]
    losses = []
    for batch in range(batch_size):
        for row in range(seqlen_q):
            selected = (
                topk_indices[batch, row].tolist() if sparse_loss else list(range(n_compressed))
            )
            target = []
            for compressed_index in selected:
                head_mass = 0.0
                for head in range(num_heads):
                    non_compressed_logits = [sink[head]]
                    for window_index in window_indices[batch, row]:
                        if window_index >= 0:
                            non_compressed_logits.append(
                                torch.dot(query[row, batch, head], window_kv[window_index, batch])
                            )
                    compressed_logits = [
                        torch.dot(query[row, batch, head], compressed_kv[key_index, batch])
                        for key_index in selected
                    ]
                    denominator = torch.logsumexp(
                        torch.stack(non_compressed_logits + compressed_logits), dim=0
                    )
                    selected_position = selected.index(compressed_index)
                    head_mass = head_mass + torch.exp(
                        compressed_logits[selected_position] - denominator
                    )
                target.append(head_mass)
            target = torch.stack(target)
            target = target / target.sum()
            predict_log = torch.log_softmax(index_scores[batch, row, selected], dim=-1)
            losses.append((target * (torch.log(target) - predict_log)).sum())
    return torch.stack(losses).mean() * loss_coeff


@pytest.mark.parametrize("sparse_loss", [False, True], ids=["dense", "sparse"])
def test_csa_indexer_loss_uses_full_attention_denominator(sparse_loss):
    torch.manual_seed(29)
    seqlen_q, batch_size, num_heads, head_dim = 4, 1, 2, 3
    n_compressed, index_heads, index_dim = 3, 2, 2
    index_topk, loss_coeff = 2, 0.7

    q = torch.randn(seqlen_q, batch_size, index_heads, index_dim, requires_grad=True)
    weights = torch.randn(seqlen_q, batch_size, index_heads, requires_grad=True)
    k = torch.randn(n_compressed, batch_size, index_dim, requires_grad=True)
    query = torch.randn(seqlen_q, batch_size, num_heads, head_dim, requires_grad=True)
    window_kv = torch.randn(seqlen_q, batch_size, head_dim, requires_grad=True)
    compressed_kv = torch.randn(n_compressed, batch_size, head_dim, requires_grad=True)
    sink = torch.randn(num_heads, requires_grad=True)
    window_indices = torch.tensor([[[-1, 0], [0, 1], [1, 2], [2, 3]]])
    non_compressed_lse = _compute_unfused_csa_non_compressed_lse(
        query, window_kv, sink, window_indices, softmax_scale=1.0
    )
    key_for_loss = compressed_kv.unsqueeze(2).expand(-1, -1, num_heads, -1)
    compressed_mask = torch.zeros(seqlen_q, n_compressed)

    q_reference = q.detach().clone().requires_grad_(True)
    weights_reference = weights.detach().clone().requires_grad_(True)
    k_reference = k.detach().clone().requires_grad_(True)
    index_scores_reference, topk_reference = fused_qk_topk_naive(
        q_reference, k_reference, weights_reference, index_topk
    )
    loss_reference = compute_dsa_indexer_loss(
        index_scores_reference,
        topk_reference,
        query.detach(),
        key_for_loss.detach(),
        1.0,
        loss_coeff,
        sparse_loss,
        _SingleRankPG(),
        mask=compressed_mask,
        non_compressed_lse=non_compressed_lse,
    )
    loss_reference.backward()

    topk_actual, loss_actual = FusedDSAIndexerLoss.apply(
        q,
        weights,
        k,
        query,
        key_for_loss,
        1.0,
        index_topk,
        loss_coeff,
        compressed_mask,
        sparse_loss,
        _SingleRankPG(),
        None,
        None,
        None,
        None,
        False,
        True,
        non_compressed_lse,
    )
    loss_actual.backward()

    independent_loss = _independent_csa_indexer_loss(
        index_scores_reference.detach(),
        topk_reference,
        query.detach(),
        compressed_kv.detach(),
        window_kv.detach(),
        window_indices,
        sink.detach(),
        sparse_loss=sparse_loss,
        loss_coeff=loss_coeff,
    )

    torch.testing.assert_close(loss_actual, independent_loss)
    torch.testing.assert_close(loss_actual, loss_reference)
    torch.testing.assert_close(topk_actual, topk_reference)
    torch.testing.assert_close(q.grad, q_reference.grad)
    torch.testing.assert_close(weights.grad, weights_reference.grad)
    torch.testing.assert_close(k.grad, k_reference.grad)
    for teacher_tensor in (query, window_kv, compressed_kv, sink):
        assert teacher_tensor.grad is None


class TestGetWindowTopkIdxs:
    """Test get_window_topk_idxs helper."""

    def test_basic_shape(self):
        batch_size, seqlen, window_size = 2, 16, 4
        idxs = get_window_topk_idxs(window_size, batch_size, seqlen, torch.device("cpu"))
        assert idxs.shape == (batch_size, seqlen, window_size)

    def test_causal_no_future(self):
        """Indices should never exceed the query position."""
        seqlen, window_size = 32, 8
        idxs = get_window_topk_idxs(window_size, 1, seqlen, torch.device("cpu"))
        for i in range(seqlen):
            valid = idxs[0, i][idxs[0, i] >= 0]
            assert torch.all(valid <= i), f"Position {i} has future indices"

    def test_invalid_marked_minus_one(self):
        """Early positions that cannot fill the window should use -1."""
        seqlen, window_size = 8, 4
        idxs = get_window_topk_idxs(window_size, 1, seqlen, torch.device("cpu"))
        assert idxs[0, 0, 0] == -1 or idxs[0, 0, 0] == 0
        for pos in range(window_size, seqlen):
            assert torch.all(idxs[0, pos] >= 0), f"Position {pos} has invalid -1"

    def test_window_larger_than_seqlen(self):
        """Window larger than sequence length should still work."""
        seqlen, window_size = 4, 16
        idxs = get_window_topk_idxs(window_size, 1, seqlen, torch.device("cpu"))
        assert idxs.shape == (1, seqlen, window_size)


class TestGetCompressTopkIdxs:
    """Test get_compress_topk_idxs helper."""

    def test_basic_shape(self):
        ratio, batch_size, seqlen, offset = 4, 2, 32, 32
        idxs = get_compress_topk_idxs(ratio, batch_size, seqlen, offset, torch.device("cpu"))
        n_compressed = seqlen // ratio
        assert idxs.shape == (batch_size, seqlen, n_compressed)

    def test_offset_applied(self):
        """Valid indices should be >= offset."""
        ratio, seqlen, offset = 4, 32, 100
        idxs = get_compress_topk_idxs(ratio, 1, seqlen, offset, torch.device("cpu"))
        valid = idxs[idxs >= 0]
        if valid.numel() > 0:
            assert torch.all(valid >= offset), "Valid indices should be offset"

    def test_causal_no_future(self):
        """Compressed indices should respect causality."""
        ratio, seqlen, offset = 4, 32, 32
        idxs = get_compress_topk_idxs(ratio, 1, seqlen, offset, torch.device("cpu"))
        for i in range(seqlen):
            n_valid = (i + 1) // ratio
            valid = idxs[0, i][idxs[0, i] >= 0]
            assert valid.numel() <= n_valid, f"Position {i} has too many valid compressed indices"

    def test_ratio_128(self):
        """Test with large compression ratio."""
        ratio, seqlen, offset = 128, 256, 256
        idxs = get_compress_topk_idxs(ratio, 1, seqlen, offset, torch.device("cpu"))
        assert idxs.shape == (1, seqlen, seqlen // ratio)


# ===========================================================================
# unfused_compressed_sparse_attn tests
# ===========================================================================


def test_unfused_sparse_attention_rejects_sink_head_mismatch():
    with pytest.raises(ValueError, match="one value per query head"):
        unfused_compressed_sparse_attn(
            query=torch.zeros(2, 1, 2, 4),
            kv_full=torch.zeros(2, 1, 4),
            attn_sink=torch.zeros(1),
            topk_indices=torch.zeros(1, 2, 1, dtype=torch.int32),
            softmax_scale=1.0,
        )


class TestUnfusedCompressedSparseAttn:
    """Test the unfused compressed sparse attention kernel."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_output_shape(self):
        """Test output shape of unfused compressed sparse attention."""
        sq, b, np_, hn = 16, 2, 4, 64
        n_kv = sq + sq // 4
        topk = 8

        query = torch.randn(sq, b, np_, hn, dtype=torch.bfloat16).cuda()
        kv_full = torch.randn(n_kv, b, hn, dtype=torch.bfloat16).cuda()
        attn_sink = torch.zeros(np_, dtype=torch.float32).cuda()
        topk_indices = torch.randint(0, n_kv, (b, sq, topk), dtype=torch.int32).cuda()
        softmax_scale = hn**-0.5

        output = unfused_compressed_sparse_attn(
            query, kv_full, attn_sink, topk_indices, softmax_scale
        )

        assert output.shape == (sq, b, np_ * hn)
        assert output.dtype == query.dtype

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_invalid_indices_masked(self):
        """Test that -1 indices are properly masked."""
        sq, b, np_, hn = 8, 1, 2, 32
        n_kv = sq
        topk = 4

        query = torch.randn(sq, b, np_, hn, dtype=torch.bfloat16).cuda()
        kv_full = torch.randn(n_kv, b, hn, dtype=torch.bfloat16).cuda()
        attn_sink = torch.zeros(np_, dtype=torch.float32).cuda()

        topk_indices = torch.full((b, sq, topk), -1, dtype=torch.int32).cuda()
        topk_indices[:, :, 0] = 0
        softmax_scale = hn**-0.5

        output = unfused_compressed_sparse_attn(
            query, kv_full, attn_sink, topk_indices, softmax_scale
        )
        assert not torch.isnan(output).any(), "Output should not contain NaN"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gradient_flow(self):
        """Test that gradients flow through sparse attention."""
        sq, b, np_, hn = 8, 1, 2, 32
        n_kv = sq
        topk = 4

        query = torch.randn(sq, b, np_, hn, dtype=torch.float32).cuda().requires_grad_(True)
        kv_full = torch.randn(n_kv, b, hn, dtype=torch.float32).cuda().requires_grad_(True)
        attn_sink = torch.nn.Parameter(torch.zeros(np_, dtype=torch.float32).cuda())

        topk_indices = torch.randint(0, n_kv, (b, sq, topk), dtype=torch.int32).cuda()
        softmax_scale = hn**-0.5

        output = unfused_compressed_sparse_attn(
            query, kv_full, attn_sink, topk_indices, softmax_scale
        )
        loss = output.sum()
        loss.backward()

        assert query.grad is not None
        assert kv_full.grad is not None
        assert attn_sink.grad is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_batched_repeated_and_invalid_indices_match_loop_oracle(self):
        """Batch-flattened gather preserves forward and backward sparse-attention semantics."""
        torch.manual_seed(41)
        sq, b, np_, hn, n_kv = 3, 2, 2, 4, 5
        topk_indices = torch.tensor(
            [[[0, 0, -1], [1, 3, 1], [4, -1, 2]], [[2, -1, 2], [4, 0, -1], [1, 1, 3]]],
            dtype=torch.int32,
            device="cuda",
        )
        query = torch.randn(sq, b, np_, hn, device="cuda", requires_grad=True)
        kv_full = torch.randn(n_kv, b, hn, device="cuda", requires_grad=True)
        attn_sink = torch.randn(np_, device="cuda", requires_grad=True)
        grad_output = torch.randn(sq, b, np_ * hn, device="cuda")

        with patch("torch.gather", side_effect=AssertionError("expanded gather must not be used")):
            actual = unfused_compressed_sparse_attn(
                query, kv_full, attn_sink, topk_indices, softmax_scale=0.5
            )
        (actual * grad_output).sum().backward()
        actual_grads = (query.grad.clone(), kv_full.grad.clone(), attn_sink.grad.clone())

        query_ref = query.detach().clone().requires_grad_(True)
        kv_ref = kv_full.detach().clone().requires_grad_(True)
        sink_ref = attn_sink.detach().clone().requires_grad_(True)
        rows = []
        for row in range(sq):
            batches = []
            for batch in range(b):
                heads = []
                for head in range(np_):
                    valid_indices = topk_indices[batch, row]
                    valid_indices = valid_indices[valid_indices >= 0].long()
                    logits = (
                        torch.einsum(
                            "h,kh->k", query_ref[row, batch, head], kv_ref[valid_indices, batch]
                        )
                        * 0.5
                    )
                    probabilities = torch.softmax(
                        torch.cat([logits, sink_ref[head : head + 1]]), dim=0
                    )
                    heads.append(
                        torch.einsum("k,kh->h", probabilities[:-1], kv_ref[valid_indices, batch])
                    )
                batches.append(torch.cat(heads))
            rows.append(torch.stack(batches))
        expected = torch.stack(rows)
        (expected * grad_output).sum().backward()

        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(
            actual_grads, (query_ref.grad, kv_ref.grad, sink_ref.grad)
        ):
            torch.testing.assert_close(actual_grad, expected_grad)


# ===========================================================================
# Compressor tests
# ===========================================================================


def test_compressor_pooling_matches_fp32_forward_and_backward_oracle():
    torch.manual_seed(43)
    kv = torch.randn(2, 4, 2, 6, dtype=torch.bfloat16, requires_grad=True)
    score = torch.randn(2, 4, 2, 6, dtype=torch.bfloat16, requires_grad=True)
    grad_output = torch.randn(2, 2, 6, dtype=torch.bfloat16)

    actual = _pool_compressor_values(kv, score, torch.bfloat16)
    (actual * grad_output).sum().backward()
    actual_grads = (kv.grad.clone(), score.grad.clone())

    kv_ref = kv.detach().clone().requires_grad_(True)
    score_ref = score.detach().clone().requires_grad_(True)
    expected = (
        (kv_ref.float() * torch.softmax(score_ref, dim=1, dtype=torch.float32))
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    (expected * grad_output).sum().backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grads[0], kv_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(actual_grads[1], score_ref.grad, rtol=0, atol=0)


def _make_mla_config(
    num_layers=4,
    hidden_size=256,
    num_attention_heads=16,
    v_head_dim=64,
    qk_pos_emb_head_dim=32,
    csa_compress_ratios=None,
    csa_window_size=8,
    csa_dense_mode=False,
    tensor_model_parallel_size=1,
    sequence_parallel=False,
    dsa_indexer_n_heads=8,
    dsa_indexer_head_dim=64,
    dsa_indexer_topk=8,
    dsa_indexer_loss_coeff=0.0,
    dsa_indexer_use_sparse_loss=False,
    dsa_kernel_backend='none',
    rope_type='rope',
    **extra_config_kwargs,
):
    """Helper to create MLATransformerConfig for CSA tests."""
    if csa_compress_ratios is None:
        csa_compress_ratios = [0] * num_layers
    return MLATransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=tensor_model_parallel_size,
        sequence_parallel=sequence_parallel,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=v_head_dim - qk_pos_emb_head_dim,
        qk_pos_emb_head_dim=qk_pos_emb_head_dim,
        v_head_dim=v_head_dim,
        rope_type=rope_type,
        rotary_base=10000,
        rotary_percent=1.0,
        multi_latent_attention=True,
        experimental_attention_variant='dsv4_hybrid',
        csa_compress_ratios=csa_compress_ratios,
        csa_window_size=csa_window_size,
        csa_dense_mode=csa_dense_mode,
        dsa_indexer_n_heads=dsa_indexer_n_heads,
        dsa_indexer_head_dim=dsa_indexer_head_dim,
        dsa_indexer_topk=dsa_indexer_topk,
        dsa_indexer_loss_coeff=dsa_indexer_loss_coeff,
        dsa_indexer_use_sparse_loss=dsa_indexer_use_sparse_loss,
        dsa_kernel_backend=dsa_kernel_backend,
        **extra_config_kwargs,
    )


def _make_compressor_submodules():
    """Create Compressor submodules spec."""
    from megatron.core.extensions.transformer_engine import TELinear, TENorm
    from megatron.core.transformer.spec_utils import ModuleSpec

    return CompressorSubmodules(
        linear_wkv=ModuleSpec(module=TELinear),
        linear_wgate=ModuleSpec(module=TELinear),
        norm=ModuleSpec(module=TENorm),
    )


def _make_csa_indexer_submodules():
    """Create CSAIndexer submodules spec."""
    from megatron.core.extensions.transformer_engine import TELinear
    from megatron.core.transformer.spec_utils import ModuleSpec

    return CSAIndexerSubmodules(
        linear_wq_b=ModuleSpec(module=TELinear),
        linear_weights_proj=ModuleSpec(module=TELinear),
        compressor=partial(Compressor, submodules=_make_compressor_submodules()),
    )


def _make_csa_submodules():
    """Create CompressedSparseAttention submodules spec."""
    return CompressedSparseAttentionSubmodules(
        compressor=partial(Compressor, submodules=_make_compressor_submodules()),
        indexer=partial(CSAIndexer, submodules=_make_csa_indexer_submodules()),
    )


def test_compressed_sparse_attention_rejects_tensor_parallelism():
    config = _make_mla_config(num_attention_heads=2, csa_compress_ratios=[0] * 4)
    with pytest.raises(ValueError, match="tensor-parallel size 1"):
        CompressedSparseAttention(
            config=config,
            submodules=CompressedSparseAttentionSubmodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            pg_collection=_TwoRankPG(),
            compress_ratio=0,
        )


def test_compressed_sparse_attention_rejects_query_head_mismatch():
    config = _make_mla_config(num_attention_heads=2, csa_compress_ratios=[0] * 4)
    attention = CompressedSparseAttention(
        config=config,
        submodules=CompressedSparseAttentionSubmodules(),
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        pg_collection=_SingleRankPG(),
        compress_ratio=0,
    )

    with pytest.raises(ValueError, match="query head count"):
        attention(
            query=torch.zeros(2, 1, 1, config.v_head_dim), key=None, value=None, attention_mask=None
        )


# ===========================================================================
# Compressor tests
# ===========================================================================


@pytest.mark.parametrize("compress_ratio", [4, 128])
class TestCompressor:
    """Test Compressor module."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(csa_compress_ratios=[4, 128, 4, 128])
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_compressor_output_shape(self, compress_ratio):
        """Test that compressor produces correct output shape."""
        seq_len = 256
        batch_size = 2
        head_dim = self.config.v_head_dim

        compressor = Compressor(
            config=self.config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()

        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        output = compressor(x)

        expected_len = seq_len // compress_ratio
        assert output is not None
        assert output.shape == (expected_len, batch_size, head_dim)
        assert output.dtype == torch.bfloat16

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_packed_unfused_rope_uses_explicit_row_positions(self, compress_ratio):
        from dataclasses import replace

        config = replace(self.config, apply_rope_fusion=False)
        compressor = Compressor(
            config=config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=config.v_head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()
        hidden = torch.randn(
            3 * compress_ratio,
            1,
            config.hidden_size,
            dtype=torch.bfloat16,
            device='cuda',
            requires_grad=True,
        )
        output = compressor.forward_packed(
            hidden,
            torch.tensor([0, 2, 3], dtype=torch.int32, device='cuda'),
            max_seqlen_q=2 * compress_ratio,
            compressed_group_ids=torch.tensor([0, 1, 0], device='cuda'),
            compressed_position_ids=torch.tensor([0, compress_ratio, 0], device='cuda'),
        )
        assert output.shape == (3, 1, config.v_head_dim)
        assert torch.isfinite(output).all()
        output.float().sum().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        assert torch.count_nonzero(hidden.grad) > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_compressor_too_short_input(self, compress_ratio):
        """Test that compressor returns None when input is shorter than compress_ratio."""
        short_len = compress_ratio - 1
        batch_size = 2
        head_dim = self.config.v_head_dim

        compressor = Compressor(
            config=self.config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()

        x = torch.randn(short_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        output = compressor(x)
        assert output is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_compressor_gradient_flow(self, compress_ratio):
        """Test that gradients flow through the compressor."""
        seq_len = 256
        batch_size = 2
        head_dim = self.config.v_head_dim

        compressor = Compressor(
            config=self.config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()

        x = (
            torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16)
            .cuda()
            .requires_grad_(True)
        )
        output = compressor(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        for name, param in compressor.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_projection_disables_fp8(self, compress_ratio, monkeypatch):
        compressor = Compressor(
            config=self.config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=self.config.v_head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()
        tracker = _DisabledContextTracker()
        calls = []

        for name, projection in (
            ('linear_wkv', compressor.linear_wkv),
            ('linear_wgate', compressor.linear_wgate),
        ):
            original_forward = projection.forward

            def checked_forward(*args, _name=name, _forward=original_forward, **kwargs):
                assert tracker.depth > 0, f"{_name} ran outside the FP8-disabled context"
                calls.append(_name)
                return _forward(*args, **kwargs)

            monkeypatch.setattr(projection, 'forward', checked_forward)

        monkeypatch.setattr(
            'megatron.core.transformer.experimental_attention_variant.csa.get_fp8_disabled_context',
            tracker,
        )
        x = torch.randn(
            compress_ratio * 2, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda'
        )
        compressor(x)

        assert calls == ['linear_wkv', 'linear_wgate']
        assert tracker.entries == 1


# ===========================================================================
# CSAIndexer tests
# ===========================================================================


@pytest.mark.parametrize("seqlen", [32, 128])
class TestCSAIndexer:
    """Test CSAIndexer module basic functionality."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.compress_ratio = 4
        cls.config = _make_mla_config(csa_compress_ratios=[4, 4, 4, 4], dsa_indexer_topk=8)
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        cls.indexer = CSAIndexer(
            config=cls.config,
            submodules=_make_csa_indexer_submodules(),
            compress_ratio=cls.compress_ratio,
            rotary_pos_emb=cls.rotary_pos_emb,
            pg_collection=cls.pg_collection,
        )

        yield
        Utils.destroy_model_parallel()

    def test_csa_indexer_constructor(self, seqlen):
        """Test CSAIndexer initialization."""
        assert isinstance(self.indexer, CSAIndexer)
        assert self.indexer.compress_ratio == self.compress_ratio
        assert self.indexer.index_n_heads == self.config.dsa_indexer_n_heads
        assert self.indexer.index_head_dim == self.config.dsa_indexer_head_dim
        assert self.indexer.index_topk == self.config.dsa_indexer_topk

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_csa_indexer_forward(self, seqlen):
        """Test CSAIndexer forward pass."""
        batch_size = 2
        self.indexer.cuda()

        x = torch.randn(seqlen, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seqlen, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        index_scores, topk_indices = self.indexer(x, qr)
        n_compressed = seqlen // self.compress_ratio
        effective_topk = min(self.config.dsa_indexer_topk, n_compressed)

        assert index_scores.shape == (batch_size, seqlen, n_compressed)
        assert topk_indices.shape == (batch_size, seqlen, effective_topk)
        assert index_scores.dtype == torch.float32
        assert topk_indices.dtype == torch.long

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_csa_indexer_forward_before_topk(self, seqlen):
        """Test CSAIndexer forward_before_topk."""
        batch_size = 2
        self.indexer.cuda()

        x = torch.randn(seqlen, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seqlen, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        q, k, weights = self.indexer.forward_before_topk(x, qr)

        assert q.shape == (
            seqlen,
            batch_size,
            self.config.dsa_indexer_n_heads,
            self.config.dsa_indexer_head_dim,
        )
        n_compressed = seqlen // self.compress_ratio
        assert k.shape == (n_compressed, batch_size, self.config.dsa_indexer_head_dim)
        assert weights.shape == (seqlen, batch_size, self.config.dsa_indexer_n_heads)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_weights_projection_disables_fp8(self, seqlen, monkeypatch):
        tracker = _DisabledContextTracker()
        self.indexer.cuda()
        original_forward = self.indexer.linear_weights_proj.forward

        def checked_forward(*args, **kwargs):
            assert tracker.depth > 0, "indexer weights projection ran under FP8"
            return original_forward(*args, **kwargs)

        monkeypatch.setattr(self.indexer.linear_weights_proj, 'forward', checked_forward)
        monkeypatch.setattr(
            'megatron.core.transformer.experimental_attention_variant.csa.get_fp8_disabled_context',
            tracker,
        )
        x = torch.randn(seqlen, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        weights = self.indexer._project_weights(x)

        assert weights.shape == (seqlen, 1, self.config.dsa_indexer_n_heads)
        assert tracker.entries == 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_csa_indexer_with_mask(self, seqlen):
        """Test CSAIndexer with causal mask."""
        batch_size = 2
        self.indexer.cuda()

        x = torch.randn(seqlen, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seqlen, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        n_compressed = seqlen // self.compress_ratio
        causal_mask = torch.arange(n_compressed, device=x.device).unsqueeze(0).expand(seqlen, -1)
        positions = torch.arange(1, seqlen + 1, device=x.device).unsqueeze(1)
        causal_mask = (
            torch.where(causal_mask >= positions // self.compress_ratio, float("-inf"), 0.0)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )

        index_scores, topk_indices = self.indexer(x, qr, mask=causal_mask)

        effective_topk = min(self.config.dsa_indexer_topk, n_compressed)
        assert index_scores.shape == (batch_size, seqlen, n_compressed)
        assert topk_indices.shape == (batch_size, seqlen, effective_topk)


# ===========================================================================
# CompressedSparseAttention tests
# ===========================================================================


class TestCompressedSparseAttentionRatio1:
    """Test CompressedSparseAttention with compress_ratio=1 (window-only)."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(csa_compress_ratios=[0, 0, 0, 0], csa_window_size=8)
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        cls.csa = CompressedSparseAttention(
            config=cls.config,
            submodules=_make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=cls.pg_collection,
            rotary_pos_emb=rotary_pos_emb,
            compress_ratio=0,
        )

        yield
        Utils.destroy_model_parallel()

    def test_ratio1_no_compressor(self):
        """With ratio=1, compressor and indexer should not be built."""
        assert self.csa.compressor is None
        assert self.csa.indexer is None

    def test_mtp_layer_number_is_offset(self):
        """MTP attention layers are numbered after all decoder layers."""
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            compress_ratio=0,
            is_mtp_layer=True,
        )

        assert csa.layer_number == self.config.num_layers + 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_ratio1_forward(self):
        """Test forward pass with window-only attention."""
        seq_len = 32
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        self.csa.cuda()

        query = torch.randn(seq_len, batch_size, np_, hn, dtype=torch.bfloat16).cuda()
        key = torch.randn(seq_len, batch_size, 1, hn, dtype=torch.bfloat16).cuda()
        value = key.clone()
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        output = self.csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)

        assert output.shape == (seq_len, batch_size, np_ * hn)
        assert output.dtype == torch.bfloat16

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_ratio1_backward(self):
        """Test backward pass with window-only attention."""
        seq_len = 32
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        self.csa.train()
        self.csa.cuda()

        query = (
            torch.randn(seq_len, batch_size, np_, hn, dtype=torch.float32)
            .cuda()
            .requires_grad_(True)
        )
        key = (
            torch.randn(seq_len, batch_size, 1, hn, dtype=torch.float32).cuda().requires_grad_(True)
        )
        value = key.clone().detach().requires_grad_(True)
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        output = self.csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)
        loss = output.sum()
        loss.backward()

        assert query.grad is not None
        assert key.grad is not None


@pytest.mark.parametrize("compress_ratio", [4, 128])
class TestCompressedSparseAttentionCompressed:
    """Test CompressedSparseAttention with compress_ratio > 1."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(
            csa_compress_ratios=[4, 128, 4, 128],
            csa_window_size=8,
            dsa_indexer_topk=8,
            dsa_indexer_loss_coeff=1.0,
        )
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    def _get_layer_number(self, compress_ratio):
        """Return a layer_number (1-indexed) whose compress_ratio matches."""
        for i, r in enumerate(self.config.csa_compress_ratios):
            if r == compress_ratio:
                return i + 1
        raise ValueError(f"No layer with compress_ratio={compress_ratio}")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_constructor(self, compress_ratio):
        """Test that compressor/indexer are conditionally built."""
        layer_number = self._get_layer_number(compress_ratio)
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()

        assert csa.compressor is not None
        if compress_ratio == 4:
            assert csa.indexer is not None
        elif compress_ratio == 128:
            assert csa.indexer is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward(self, compress_ratio):
        """Test forward pass with compressed attention."""
        seq_len = 256
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        layer_number = self._get_layer_number(compress_ratio)
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()

        query = torch.randn(seq_len, batch_size, np_, hn, dtype=torch.bfloat16).cuda()
        key = torch.randn(seq_len, batch_size, 1, hn, dtype=torch.bfloat16).cuda()
        value = key.clone()
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        output = csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)

        assert output.shape == (seq_len, batch_size, np_ * hn)
        assert not torch.isnan(output).any()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_backward(self, compress_ratio):
        """Test backward pass with compressed attention."""
        seq_len = 256
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        layer_number = self._get_layer_number(compress_ratio)
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()
        csa.train()

        query = (
            torch.randn(seq_len, batch_size, np_, hn, dtype=torch.float32)
            .cuda()
            .requires_grad_(True)
        )
        key = (
            torch.randn(seq_len, batch_size, 1, hn, dtype=torch.float32).cuda().requires_grad_(True)
        )
        value = key.clone().detach().requires_grad_(True)
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        output = csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)
        loss = output.sum()
        loss.backward()

        assert query.grad is not None
        assert key.grad is not None

        for name, param in csa.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_eval_mode(self, compress_ratio):
        """Test forward pass in eval mode."""
        seq_len = 256
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        layer_number = self._get_layer_number(compress_ratio)
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()
        csa.eval()

        query = torch.randn(seq_len, batch_size, np_, hn, dtype=torch.bfloat16).cuda()
        key = torch.randn(seq_len, batch_size, 1, hn, dtype=torch.bfloat16).cuda()
        value = key.clone()
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        with torch.no_grad():
            output = csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)

        assert output.shape == (seq_len, batch_size, np_ * hn)
        assert not torch.isnan(output).any()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_bshd_compact_workspace_prepared_in_warmup_and_reused_in_capture(self, compress_ratio):
        """CUDA capture reuses the BSHD workspace created during eager warmup."""
        if compress_ratio != 4:
            pytest.skip("compact indexer workspace applies only to ratio-4 layers")

        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=self._get_layer_number(compress_ratio),
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()
        previous_cuda_graph_impl = csa.config.cuda_graph_impl
        csa.config.cuda_graph_impl = "local"
        # per-layer workspace ownership is what this test checks: opt out of cross-layer sharing
        previous_sharing = csa.config.dsa_compact_indexer_workspace_sharing
        csa.config.dsa_compact_indexer_workspace_sharing = False
        q = torch.empty(8, 1, 64, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.empty(2, 1, 128, dtype=torch.bfloat16, device="cuda")
        workspace = MagicMock()
        workspace.matches_shape.return_value = True

        try:
            with (
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "bshd_compact_indexer_available",
                    return_value=True,
                ),
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "prepare_bshd_compact_indexer_workspace",
                    return_value=workspace,
                ) as prepare_workspace,
                patch.object(torch.cuda, "is_current_stream_capturing", side_effect=[False, True]),
            ):
                warmup_workspace = csa._get_bshd_compact_indexer_workspace(q, k, topk=8, ratio=4)
                capture_workspace = csa._get_bshd_compact_indexer_workspace(q, k, topk=8, ratio=4)

            assert warmup_workspace is workspace
            assert capture_workspace is workspace
            assert csa._bshd_compact_indexer_workspaces == [workspace]
            prepare_workspace.assert_called_once()
            prepared_q, prepared_k = prepare_workspace.call_args.args
            assert prepared_q.shape == (1, 8, 64, 128)
            assert prepared_k.shape == (1, 2, 128)
            workspace.matches_shape.assert_called_once()
        finally:
            csa.config.cuda_graph_impl = previous_cuda_graph_impl
            csa.config.dsa_compact_indexer_workspace_sharing = previous_sharing


# ===========================================================================
# _apply_rope tests
# ===========================================================================


class TestApplyRope:
    """Test ``_apply_rope`` — the layout-aware RoPE wrapper used by
    Compressor / CSAIndexer / hybrid-attention callers.

    Behaviours covered:

    * 3-D ``[seq, batch, head_dim]`` and 4-D ``[seq, batch, heads, head_dim]``
      inputs both work (3-D gets a temporary head-dim unsqueeze).
    * Only the trailing ``pos_dim`` components are rotated; the leading
      ``nope_dim`` slice is bit-exact unchanged.
    * Both ``RotaryEmbedding`` (returns ``Tensor``) and
      ``YarnRotaryEmbedding`` (returns ``(emb, mscale)`` tuple) — DSv4
      hybrid silently swaps the class based on ``compress_ratio``.
    * Both unfused and fused (``config.apply_rope_fusion=True``) paths
      produce the same output (within bf16 precision).
    * For ``ratio > 1`` the rotary table is built at
      ``rotary_seq_len * ratio`` and strided by ``ratio``.
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(0)
        model_parallel_cuda_manual_seed(0)
        cls = request.cls
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        # head_dim 32 = nope 24 + pos 8
        cls.config = _make_mla_config(v_head_dim=32, qk_pos_emb_head_dim=8)
        yield
        Utils.destroy_model_parallel()

    def _make_rotary(self, kind: str):
        from megatron.core.models.common.embeddings import RotaryEmbedding, YarnRotaryEmbedding

        pos_dim = self.config.qk_pos_emb_head_dim
        if kind == 'rope':
            return RotaryEmbedding(
                pos_dim, rotary_percent=1.0, rotary_base=10000, cp_group=self.pg_collection.cp
            )
        if kind == 'yarn':
            return YarnRotaryEmbedding(
                pos_dim,
                rotary_base=40000,
                scaling_factor=40,
                original_max_position_embeddings=4096,
                beta_fast=32,
                beta_slow=1,
                mscale=1.0,
                mscale_all_dim=0.0,
                cp_group=self.pg_collection.cp,
            )
        raise ValueError(kind)

    def _config_with(self, *, apply_rope_fusion: bool):
        # Reuse the class-level config; only flip the fusion flag.
        cfg = self.config
        cfg.apply_rope_fusion = apply_rope_fusion
        return cfg

    _ROTARY_FUSION_COMBOS = [
        pytest.param('rope', False, id='rope-unfused'),
        pytest.param('rope', True, id='rope-fused'),
        pytest.param('yarn', False, id='yarn-unfused'),
        pytest.param('yarn', True, id='yarn-fused'),
    ]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(("rotary_kind", "apply_rope_fusion"), _ROTARY_FUSION_COMBOS)
    @pytest.mark.parametrize("input_ndim", [3, 4], ids=['3d', '4d'])
    @pytest.mark.parametrize("ratio", [1, 4], ids=['ratio_1', 'ratio_4'])
    def test_apply_rope(self, rotary_kind, apply_rope_fusion, input_ndim, ratio):
        """Output shape == input shape; no NaN; nope-dim slice is
        bit-exact unchanged. Sweeps the valid combinations of rotary
        class × apply_rope_fusion × input rank × ratio. Yarn's
        tuple-return is covered by the ``'yarn-*'`` combos.
        """
        rotary = self._make_rotary(rotary_kind).cuda()
        nope = self.config.v_head_dim - self.config.qk_pos_emb_head_dim
        pos = self.config.qk_pos_emb_head_dim
        head_dim = nope + pos
        seq, batch, heads = 8, 2, 4
        cfg = self._config_with(apply_rope_fusion=apply_rope_fusion)

        shape = (seq, batch, head_dim) if input_ndim == 3 else (seq, batch, heads, head_dim)
        x = torch.randn(*shape, dtype=torch.bfloat16, device='cuda')
        # ``fused_mla_rope_inplace`` mutates the input — give it a copy so
        # the nope-dim equality check below still has the original.
        out = _apply_rope(
            x.clone(),
            nope,
            pos,
            rotary,
            cfg,
            rotary_seq_len=seq,
            ratio=ratio,
            cp_group=self.pg_collection.cp,
        )

        assert out.shape == x.shape
        assert out.dtype == x.dtype
        assert not torch.isnan(out).any()
        # The leading nope_dim slice is the identity portion of RoPE.
        assert torch.equal(
            out[..., :nope], x[..., :nope]
        ), "RoPE must not touch the first nope_dim components"
        # Trailing pos_dim should rotate at non-zero positions.
        pe_changed = (out[..., nope:] != x[..., nope:]).any(dim=-1).flatten()
        assert pe_changed[
            1:
        ].any(), "RoPE should rotate the trailing pos_dim components for seq > 0"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("rotary_kind", ['rope', 'yarn'])
    def test_3d_input_matches_4d_with_single_head(self, rotary_kind):
        """For a single-head input, the 3-D ``(s, b, d)`` and 4-D
        ``(s, b, 1, d)`` invocations must produce numerically identical
        output (3-D path just inserts a temporary head dim).
        """
        rotary = self._make_rotary(rotary_kind).cuda()
        nope = self.config.v_head_dim - self.config.qk_pos_emb_head_dim
        pos = self.config.qk_pos_emb_head_dim
        head_dim = nope + pos
        seq, batch = 8, 2
        cfg = self._config_with(apply_rope_fusion=False)

        x_3d = torch.randn(seq, batch, head_dim, dtype=torch.bfloat16, device='cuda')
        x_4d = x_3d.unsqueeze(-2)

        out_3d = _apply_rope(
            x_3d,
            nope,
            pos,
            rotary,
            cfg,
            rotary_seq_len=seq,
            ratio=1,
            cp_group=self.pg_collection.cp,
        )
        out_4d = _apply_rope(
            x_4d,
            nope,
            pos,
            rotary,
            cfg,
            rotary_seq_len=seq,
            ratio=1,
            cp_group=self.pg_collection.cp,
        )

        assert out_3d.shape == x_3d.shape
        assert out_4d.shape == x_4d.shape
        assert torch.equal(out_3d, out_4d.squeeze(-2))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("rotary_kind", ['rope', 'yarn'])
    def test_ratio_strides_rotary_table(self, rotary_kind):
        """For ``ratio > 1``, the rotary table is built at
        ``rotary_seq_len * ratio`` and strided by ``ratio``. The result
        with ``ratio=k`` must equal an ``apply_rope`` call on the same
        positions of a length-``rotary_seq_len * k`` table.
        """
        rotary = self._make_rotary(rotary_kind).cuda()
        nope = self.config.v_head_dim - self.config.qk_pos_emb_head_dim
        pos = self.config.qk_pos_emb_head_dim
        head_dim = nope + pos
        seq, batch, heads, ratio = 4, 1, 2, 4
        cfg = self._config_with(apply_rope_fusion=False)

        x_comp = torch.randn(seq, batch, heads, head_dim, dtype=torch.bfloat16, device='cuda')
        out_comp = _apply_rope(
            x_comp.clone(),
            nope,
            pos,
            rotary,
            cfg,
            rotary_seq_len=seq,
            ratio=ratio,
            cp_group=self.pg_collection.cp,
        )

        x_full = torch.zeros(
            seq * ratio, batch, heads, head_dim, dtype=torch.bfloat16, device='cuda'
        )
        x_full[::ratio][:seq] = x_comp
        out_full = _apply_rope(
            x_full,
            nope,
            pos,
            rotary,
            cfg,
            rotary_seq_len=seq * ratio,
            ratio=1,
            cp_group=self.pg_collection.cp,
        )
        out_ref = out_full[::ratio][:seq]

        assert torch.allclose(out_comp, out_ref, rtol=1e-3, atol=1e-3), (
            f"ratio={ratio} stride mismatch: "
            f"max abs diff = {(out_comp - out_ref).abs().max().item():.3e}"
        )


# ===========================================================================
# csa_dense_mode tests
# ===========================================================================


class TestCompressedSparseAttentionDenseMode:
    """Test that csa_dense_mode=True disables the indexer for ratio=4 layers."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(
            csa_compress_ratios=[4, 128, 4, 128], csa_window_size=8, csa_dense_mode=True
        )
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_dense_mode_disables_indexer_for_ratio4(self):
        """With csa_dense_mode=True, ratio=4 layers should NOT build an indexer."""
        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=4,
        ).cuda()

        assert csa.compress_ratio == 4
        assert csa.compressor is not None, "Compressor should still be built"
        assert csa.indexer is None, "Indexer should be disabled in dense mode"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_dense_mode_forward_ratio4(self):
        """Forward pass should work for ratio=4 in dense mode (uses all compressed positions)."""
        seq_len = 256
        batch_size = 2
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=4,
        ).cuda()

        query = torch.randn(seq_len, batch_size, np_, hn, dtype=torch.bfloat16).cuda()
        key = torch.randn(seq_len, batch_size, 1, hn, dtype=torch.bfloat16).cuda()
        value = key.clone()
        x = torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16).cuda()
        qr = torch.randn(seq_len, batch_size, self.config.q_lora_rank, dtype=torch.bfloat16).cuda()

        output = csa(query=query, key=key, value=value, attention_mask=None, x=x, qr=qr)

        assert output.shape == (seq_len, batch_size, np_ * hn)
        assert not torch.isnan(output).any()


class TestCSAHighPrecisionParams:
    """Reference-checkpoint FP32 parameters survive BF16 model conversion."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(csa_compress_ratios=[4, 4, 4, 4])
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_ape_and_attn_sink_stay_fp32_after_bf16_conversion(self):
        from megatron.core.transformer.module import Float16Module

        csa = CompressedSparseAttention(
            config=self.config,
            submodules=_make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=4,
            name="decoder.layers.0.self_attention.core_attention",
        )

        assert csa.attn_sink.dtype == torch.float32
        assert csa.compressor.ape.dtype == torch.float32
        assert csa.indexer.compressor.ape.dtype == torch.float32

        bf16_module = Float16Module(config=self.config, module=csa)

        assert bf16_module.module.attn_sink.dtype == torch.float32
        assert bf16_module.module.compressor.ape.dtype == torch.float32
        assert bf16_module.module.indexer.compressor.ape.dtype == torch.float32
        assert bf16_module.module.compressor.linear_wkv.weight.dtype == torch.bfloat16
        assert bf16_module.module.compressor.linear_wgate.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("sparse_loss", [False, True], ids=["dense", "sparse"])
def test_csa_lse_custom_autograd_matches_full_teacher_and_reference(sparse_loss):
    torch.manual_seed(29)
    seqlen_q, batch_size, num_heads, head_dim = 4, 1, 2, 3
    n_compressed, index_heads, index_dim = 3, 2, 2
    index_topk, loss_coeff = 2, 0.7

    q = torch.randn(seqlen_q, batch_size, index_heads, index_dim, requires_grad=True)
    weights = torch.randn(seqlen_q, batch_size, index_heads, requires_grad=True)
    k = torch.randn(n_compressed, batch_size, index_dim, requires_grad=True)
    query = torch.randn(seqlen_q, batch_size, num_heads, head_dim, requires_grad=True)
    window_kv = torch.randn(seqlen_q, batch_size, head_dim, requires_grad=True)
    compressed_kv = torch.randn(n_compressed, batch_size, head_dim, requires_grad=True)
    sink = torch.randn(num_heads, requires_grad=True)
    window_indices = torch.tensor([[[-1, 0], [0, 1], [1, 2], [2, 3]]])
    kv_full = torch.cat([window_kv, compressed_kv], dim=0)
    non_compressed_lse = _compute_unfused_csa_non_compressed_lse(
        query, kv_full, sink, window_indices, softmax_scale=1.0
    )
    key_for_loss = compressed_kv.unsqueeze(2).expand(-1, -1, num_heads, -1)
    compressed_mask = torch.zeros(seqlen_q, n_compressed)

    q_ref = q.detach().clone().requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    index_scores_ref, topk_ref = fused_qk_topk_naive(q_ref, k_ref, weights_ref, index_topk)
    index_scores_oracle = index_scores_ref.detach().clone()
    loss_ref = compute_dsa_indexer_loss(
        index_scores_ref,
        topk_ref,
        query.detach(),
        key_for_loss.detach(),
        1.0,
        loss_coeff,
        sparse_loss,
        _SingleRankPG(),
        mask=compressed_mask,
        non_compressed_lse=non_compressed_lse,
    )
    loss_ref.backward()

    saved_shapes = []

    def pack_hook(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda tensor: tensor):
        topk_actual, loss_actual = FusedDSAIndexerLoss.apply(
            q,
            weights,
            k,
            query,
            key_for_loss,
            1.0,
            index_topk,
            loss_coeff,
            compressed_mask,
            sparse_loss,
            _SingleRankPG(),
            None,
            None,
            None,
            None,
            False,
            True,
            non_compressed_lse,
        )
        loss_actual.backward()

    independent_loss = _independent_csa_indexer_loss(
        index_scores_oracle,
        topk_ref,
        query.detach(),
        compressed_kv.detach(),
        window_kv.detach(),
        window_indices,
        sink.detach(),
        sparse_loss=sparse_loss,
        loss_coeff=loss_coeff,
    )

    torch.testing.assert_close(loss_actual, independent_loss)
    torch.testing.assert_close(loss_actual, loss_ref)
    torch.testing.assert_close(topk_actual, topk_ref)
    torch.testing.assert_close(q.grad, q_ref.grad)
    torch.testing.assert_close(weights.grad, weights_ref.grad)
    torch.testing.assert_close(k.grad, k_ref.grad)
    assert (batch_size, seqlen_q, n_compressed) not in saved_shapes
    assert tuple(non_compressed_lse.shape) in saved_shapes

    for teacher_tensor in (query, window_kv, compressed_kv, sink):
        assert teacher_tensor.grad is None


def _cu_seqlens(seg_lens, device='cpu'):
    """``(B+1,)`` int32 cu_seqlens from a list of per-segment lengths."""
    return torch.tensor(
        [0] + list(torch.tensor(seg_lens, dtype=torch.int64).cumsum(0).tolist()),
        dtype=torch.int32,
        device=device,
    )


class TestCsaThdIndexHelpers:
    """CSA THD index helpers — pure-Python, no GPU. Mirrors the
    organisation of ``TestThdPureHelpers`` in ``test_csa_kernels.py``:
    one mega-class with section comments per helper, since each helper
    only needs 2–3 tests and they share no fixtures.

    Helpers covered:

    * ``get_window_topk_idxs_thd``     — per-segment sliding window.
    * ``get_compress_topk_idxs_thd``   — per-segment all-compressed
                                         indices shifted to full-KV space.
    * ``build_cu_seqlens_kv_full``     — per-segment lens of the
                                         ``[kv, compressed_kv]`` concat.
    * ``cat_per_segment``              — per-segment concat into the
                                         THD-packed full-KV layout.
    """

    # ---- get_window_topk_idxs_thd --------------------------------------

    def test_window_shape_dtype_and_local_indices(self):
        """Window indices are LOCAL within each segment — they reset to 0
        at each segment boundary (not global flat KV ids).
        """
        cu = _cu_seqlens([4, 3])  # = [0, 4, 7]
        out = get_window_topk_idxs_thd(window_size=3, cu_seqlens_q=cu)
        assert out.shape == (7, 3)
        assert out.dtype == torch.int32
        expected = torch.tensor(
            [[0, -1, -1], [0, 1, -1], [0, 1, 2], [1, 2, 3], [0, -1, -1], [0, 1, -1], [0, 1, 2]],
            dtype=torch.int32,
        )
        assert torch.equal(out, expected)

    def test_window_causality_no_future(self):
        """No window index should exceed the query's position-in-segment."""
        cu = _cu_seqlens([5, 6, 3])
        out = get_window_topk_idxs_thd(window_size=4, cu_seqlens_q=cu)
        seq_lens = (cu[1:] - cu[:-1]).tolist()
        offsets = cu[:-1].tolist()
        for b, (offset, slen) in enumerate(zip(offsets, seq_lens)):
            for s in range(slen):
                row = out[offset + s]
                valid = row[row >= 0]
                assert (valid <= s).all(), f"seg {b}, pos {s}: window index exceeds position"

    # ---- get_compress_topk_idxs_thd ------------------------------------

    @pytest.mark.parametrize(
        "q_segs, kv_segs, comp_segs, expected_shape, expected_ranges",
        [
            ([8, 4], [5, 3], [2, 1], (12, 2), {(0, 8): (5, 7), (8, 12): (3, 4)}),
            ([3, 2], [3, 2], [0, 0], (5, 0), {}),
        ],
        ids=["multi_seg_offsets", "no_compressed_empty"],
    )
    def test_compress_shape_and_offset(
        self, q_segs, kv_segs, comp_segs, expected_shape, expected_ranges
    ):
        """Valid indices live in the correct per-segment range, or output is
        empty when all segments are shorter than ratio.
        """
        ratio = 4
        out = get_compress_topk_idxs_thd(
            ratio, _cu_seqlens(q_segs), _cu_seqlens(kv_segs), _cu_seqlens(comp_segs)
        )
        assert out.shape == expected_shape
        for (start, end), (lo, hi) in expected_ranges.items():
            valid = out[start:end][out[start:end] >= 0]
            assert (valid >= lo).all() and (valid < hi).all()

    def test_compress_causal_n_valid_per_pos(self):
        """Per-row valid count == ``min(seqlen_compressed[b], (pos+1)//ratio)``."""
        ratio = 4
        out = get_compress_topk_idxs_thd(
            ratio, _cu_seqlens([8]), _cu_seqlens([5]), _cu_seqlens([2])
        )
        for pos in range(8):
            n_valid_expected = min(2, (pos + 1) // ratio)
            n_valid_actual = int((out[pos] >= 0).sum())
            assert n_valid_actual == n_valid_expected, f"pos {pos}: count mismatch"

    # ---- build_cu_seqlens_kv_full --------------------------------------

    def test_build_cu_seqlens_kv_full_basic(self):
        cu_kv = _cu_seqlens([4, 3, 5])
        cu_comp = _cu_seqlens([1, 0, 2])
        out = build_cu_seqlens_kv_full(cu_kv, cu_comp)
        # full lens = [4+1, 3+0, 5+2] = [5, 3, 7]; cumsum = [0, 5, 8, 15].
        assert out.tolist() == [0, 5, 8, 15]
        assert out.dtype == cu_kv.dtype

    def test_build_cu_seqlens_kv_full_empty_compressed(self):
        """When compressed is all zeros, full == kv."""
        cu_kv = _cu_seqlens([3, 4])
        cu_comp = _cu_seqlens([0, 0])
        out = build_cu_seqlens_kv_full(cu_kv, cu_comp)
        assert torch.equal(out, cu_kv)

    # ---- cat_per_segment ------------------------------------------------

    def test_cat_per_segment_basic_concat(self):
        kv_lens = [3, 2]
        comp_lens = [1, 2]
        d = 2
        cu_kv = _cu_seqlens(kv_lens)
        cu_comp = _cu_seqlens(comp_lens)
        cu_full = build_cu_seqlens_kv_full(cu_kv, cu_comp)

        # Distinct values so we can verify each row's source.
        kv = torch.arange(sum(kv_lens) * d, dtype=torch.float32).reshape(-1, d)
        comp = (torch.arange(sum(comp_lens) * d, dtype=torch.float32) + 100).reshape(-1, d)

        out = cat_per_segment(kv, comp, cu_kv, cu_comp, cu_full)
        assert out.shape == (sum(kv_lens) + sum(comp_lens), d)
        # Segment 0: kv rows 0..2, then comp row 0.
        assert torch.equal(out[0:3], kv[0:3])
        assert torch.equal(out[3:4], comp[0:1])
        # Segment 1: kv rows 3..4, then comp rows 1..2.
        assert torch.equal(out[4:6], kv[3:5])
        assert torch.equal(out[6:8], comp[1:3])

    def test_cat_per_segment_none_compressed_returns_kv(self):
        """``compressed_kv_thd is None`` short-circuits to ``kv_thd``."""
        cu_kv = _cu_seqlens([3, 2])
        cu_comp = _cu_seqlens([0, 0])
        cu_full = build_cu_seqlens_kv_full(cu_kv, cu_comp)
        kv = torch.randn(5, 2)
        out = cat_per_segment(kv, None, cu_kv, cu_comp, cu_full)
        assert out is kv


class TestUnfusedCompressedSparseAttnThd:
    """``unfused_compressed_sparse_attn`` dispatches on ``query.ndim``:
    3-D selects the THD branch (flat layout, global topk ids).
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_output_shape(self):
        """THD inputs (3-D query, 2-D kv) produce 2-D ``(total_q, np * hn)``."""
        total_q, np_, hn = 12, 4, 64
        total_kv = 24
        topk = 4

        query = torch.randn(total_q, np_, hn, dtype=torch.bfloat16).cuda()
        kv_full = torch.randn(total_kv, hn, dtype=torch.bfloat16).cuda()
        attn_sink = torch.zeros(np_, dtype=torch.float32).cuda()
        topk_indices = torch.randint(0, total_kv, (total_q, topk), dtype=torch.int32).cuda()

        out = unfused_compressed_sparse_attn(query, kv_full, attn_sink, topk_indices, hn**-0.5)
        assert out.shape == (total_q, np_ * hn)
        assert out.dtype == query.dtype

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_invalid_indices_masked(self):
        """``-1`` indices in the THD topk should contribute 0 (no NaN)."""
        total_q, np_, hn = 6, 2, 32
        total_kv = 8
        topk = 4

        query = torch.randn(total_q, np_, hn, dtype=torch.bfloat16).cuda()
        kv_full = torch.randn(total_kv, hn, dtype=torch.bfloat16).cuda()
        attn_sink = torch.zeros(np_, dtype=torch.float32).cuda()

        topk_indices = torch.full((total_q, topk), -1, dtype=torch.int32).cuda()
        topk_indices[:, 0] = 0  # one valid position per row

        out = unfused_compressed_sparse_attn(query, kv_full, attn_sink, topk_indices, hn**-0.5)
        assert not torch.isnan(out).any()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_matches_sbhd_b1_equivalent(self):
        """THD (3-D query) on a single-batch problem produces the same
        per-token output as SBHD (4-D query) with ``b=1`` on the same
        data — both should hit the shared core inlined into the function.
        """
        sq, np_, hn = 8, 2, 32
        n_kv = 16
        topk = 4
        sm = hn**-0.5

        torch.manual_seed(0)
        # SBHD layout (b=1) and THD-equivalent (squeezed).
        query_sbhd = torch.randn(sq, 1, np_, hn, dtype=torch.bfloat16).cuda()
        kv_sbhd = torch.randn(n_kv, 1, hn, dtype=torch.bfloat16).cuda()
        attn_sink = torch.zeros(np_, dtype=torch.float32).cuda()

        # SBHD topk: per-batch LOCAL ids in [0, n_kv).
        topk_local = torch.randint(0, n_kv, (1, sq, topk), dtype=torch.int32).cuda()

        # THD topk: flat-global ids; for b=1 these match the local ids.
        topk_global = topk_local.squeeze(0)

        out_sbhd = unfused_compressed_sparse_attn(
            query_sbhd, kv_sbhd, attn_sink, topk_local, sm
        )  # (sq, 1, np * hn)
        out_thd = unfused_compressed_sparse_attn(
            query_sbhd.squeeze(1), kv_sbhd.squeeze(1), attn_sink, topk_global, sm
        )  # (sq, np * hn)

        # Same math, just different output layout.
        assert torch.allclose(out_sbhd.squeeze(1), out_thd, atol=1e-3, rtol=1e-3)


def _make_packed_seq_params_thd(seg_lens, device='cuda'):
    """Build a ``PackedSeqParams(qkv_format='thd', ...)`` from a list of
    per-segment seq lengths. Self-attention contract: ``cu_seqlens_q ==
    cu_seqlens_kv``; ``*_padded`` mirrors the unpadded (no padding tested).
    """
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(seg_lens, dtype=torch.int64).cumsum(0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    max_len = int(max(seg_lens)) if seg_lens else 0
    return PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=max_len,
        max_seqlen_kv=max_len,
        qkv_format='thd',
    )


@pytest.mark.parametrize("compress_ratio", [4, 128])
class TestCompressorThd:
    """``Compressor`` THD-packed forward path
    (``Compressor.forward(x, packed_seq_params=...)`` → ``_forward_thd``).

    Covers:
      * Per-segment compressed-length contract:
        ``cu_seqlens_compressed[b+1] - cu_seqlens_compressed[b]
          == seqlen[b] // ratio``.
      * Shape + dtype of the packed compressed-KV tensor.
      * All-segments-too-short fast path (returns ``(None, cu_seqlens_compressed)``).
      * B=1 single-segment THD matches SBHD-b=1 (numerical parity — same
        per-segment math, just different layout glue).
      * Gradient flow through the THD compression path.
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(csa_compress_ratios=[4, 128, 4, 128])
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    def _make_compressor(self, compress_ratio):
        return Compressor(
            config=self.config,
            submodules=_make_compressor_submodules(),
            compress_ratio=compress_ratio,
            head_dim=self.config.v_head_dim,
            rotate=False,
            rotary_pos_emb=self.rotary_pos_emb,
            pg_collection=self.pg_collection,
        ).cuda()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_output_shape_and_cu_seqlens(self, compress_ratio):
        """Multi-segment THD: each segment's compressed length is
        ``seqlen[b] // ratio``; totals match the concat'd output.
        """
        # Pick three segment lengths that each compress non-trivially.
        seg_lens = [compress_ratio * 5, compress_ratio * 3, compress_ratio * 7]
        total = sum(seg_lens)
        packed = _make_packed_seq_params_thd(seg_lens)
        compressor = self._make_compressor(compress_ratio)

        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        out, cu_seqlens_compressed = compressor(x, packed_seq_params=packed)

        # Per-segment compressed lengths.
        expected_per_seg = [s // compress_ratio for s in seg_lens]
        expected_total = sum(expected_per_seg)

        assert out is not None
        assert out.shape == (expected_total, 1, self.config.v_head_dim), (
            f"compressed_thd shape {tuple(out.shape)} != expected "
            f"{(expected_total, 1, self.config.v_head_dim)}"
        )
        assert out.dtype == torch.bfloat16
        # cu_seqlens_compressed[b+1] - cu_seqlens_compressed[b] == seqlen[b] // ratio.
        diffs = (cu_seqlens_compressed[1:] - cu_seqlens_compressed[:-1]).cpu().tolist()
        assert (
            diffs == expected_per_seg
        ), f"cu_seqlens_compressed segment lengths {diffs} != {expected_per_seg}"
        assert not torch.isnan(out).any()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_all_segments_too_short(self, compress_ratio):
        """All segments shorter than ``ratio`` → returns
        ``(None, cu_seqlens_compressed_all_zeros)``.
        """
        seg_lens = [compress_ratio - 1, compress_ratio - 1]
        total = sum(seg_lens)
        packed = _make_packed_seq_params_thd(seg_lens)
        compressor = self._make_compressor(compress_ratio)

        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        out, cu_seqlens_compressed = compressor(x, packed_seq_params=packed)

        assert out is None
        # All per-segment compressed lengths are zero.
        diffs = (cu_seqlens_compressed[1:] - cu_seqlens_compressed[:-1]).cpu().tolist()
        assert all(
            d == 0 for d in diffs
        ), f"all-short batch should have cu_seqlens_compressed all zero, got {diffs}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_b1_matches_sbhd_b1(self, compress_ratio):
        """B=1 single-segment THD output matches SBHD-b=1 on identical
        input (compressor weights shared between the two calls). For the
        same hidden states the per-segment math is identical, so the
        outputs must agree within bf16-precision tolerance.
        """
        seq_len = compress_ratio * 8
        compressor = self._make_compressor(compress_ratio)

        torch.manual_seed(42)
        x_thd = torch.randn(
            seq_len, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda'
        )
        # SBHD-b=1 input is the same data, no reshape needed (already (sq, 1, h)).
        x_sbhd = x_thd

        # SBHD path: pass packed_seq_params=None → _forward_sbhd.
        out_sbhd = compressor(x_sbhd, packed_seq_params=None)

        # THD path: pass packed_seq_params with single segment.
        packed = _make_packed_seq_params_thd([seq_len])
        out_thd, cu_comp = compressor(x_thd, packed_seq_params=packed)

        assert out_sbhd is not None and out_thd is not None
        assert (
            out_sbhd.shape == out_thd.shape
        ), f"shape mismatch: sbhd={tuple(out_sbhd.shape)}, thd={tuple(out_thd.shape)}"
        # cu_seqlens_compressed = [0, n_compressed].
        assert cu_comp[-1].item() == seq_len // compress_ratio

        # Numerical parity. bf16 + small per-segment-loop ordering differences
        # mean we need a wider tol than fp32 would warrant.
        assert torch.allclose(out_sbhd.float(), out_thd.float(), atol=5e-2, rtol=5e-2), (
            f"B=1 SBHD/THD parity failed: max abs diff = "
            f"{(out_sbhd.float() - out_thd.float()).abs().max().item():.4e}"
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_gradient_flow(self, compress_ratio):
        """Backward through Compressor THD populates grad on ``x`` and
        every learnable parameter in the Compressor.
        """
        seg_lens = [compress_ratio * 4, compress_ratio * 6]
        total = sum(seg_lens)
        packed = _make_packed_seq_params_thd(seg_lens)
        compressor = self._make_compressor(compress_ratio)

        x = torch.randn(
            total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda'
        ).requires_grad_(True)
        out, _ = compressor(x, packed_seq_params=packed)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None and not torch.isnan(x.grad).any()
        for name, p in compressor.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Compressor param {name} has no grad"


class TestCSAIndexerThd:
    """``CSAIndexer`` THD-packed paths:
      * ``forward_before_topk(packed_seq_params=...)`` — 4-tuple return
        with ``cu_seqlens_compressed_idx``.
      * ``forward(packed_seq_params=...)`` — THD dispatch through ordinary
        DSA top-k with CSA-provided row-wise compressed-key bounds.

    Multi-segment shape contract + B=1 SBHD-b=1 parity.
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.compress_ratio = 4
        cls.config = _make_mla_config(csa_compress_ratios=[4, 4, 4, 4], dsa_indexer_topk=8)
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        cls.indexer = CSAIndexer(
            config=cls.config,
            submodules=_make_csa_indexer_submodules(),
            compress_ratio=cls.compress_ratio,
            rotary_pos_emb=cls.rotary_pos_emb,
            pg_collection=cls.pg_collection,
        ).cuda()

        yield
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_forward_before_topk_returns_4_tuple(self):
        """THD ``forward_before_topk`` returns
        ``(q, k, weights, cu_seqlens_compressed_idx)`` with THD shapes
        (dummy ``b=1`` dim retained for layout consistency with the SBHD
        4-D / 3-D contract that downstream THD callers ``.squeeze(1)``).
        """
        ratio = self.compress_ratio
        seg_lens = [ratio * 6, ratio * 4]
        total = sum(seg_lens)
        expected_total_comp = sum(s // ratio for s in seg_lens)
        packed = _make_packed_seq_params_thd(seg_lens)

        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(total, 1, self.config.q_lora_rank, dtype=torch.bfloat16, device='cuda')

        result = self.indexer.forward_before_topk(x, qr, packed)
        assert len(result) == 4, "THD forward_before_topk should return a 4-tuple"
        q, k, weights, cu_seqlens_compressed_idx = result

        assert q.shape == (
            total,
            1,
            self.config.dsa_indexer_n_heads,
            self.config.dsa_indexer_head_dim,
        )
        assert weights.shape == (total, 1, self.config.dsa_indexer_n_heads)
        assert k.shape == (expected_total_comp, 1, self.config.dsa_indexer_head_dim)
        # cu_seqlens_compressed_idx mirrors the compressor's cu_seqlens.
        diffs = (cu_seqlens_compressed_idx[1:] - cu_seqlens_compressed_idx[:-1]).cpu().tolist()
        assert diffs == [s // ratio for s in seg_lens]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_forward_shape_and_dtype(self):
        """THD ``forward`` returns ``(None, (total_q, topk) int64)``."""
        ratio = self.compress_ratio
        seg_lens = [ratio * 5, ratio * 3]
        total = sum(seg_lens)
        packed = _make_packed_seq_params_thd(seg_lens)

        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(total, 1, self.config.q_lora_rank, dtype=torch.bfloat16, device='cuda')

        index_scores, topk = self.indexer(x, qr, packed_seq_params=packed)
        # THD return contract: per-segment scores aren't surfaced
        # (heterogeneous shapes); only consumers in csa.py
        # force_unfused inference use this path and discard scores.
        assert index_scores is None
        assert topk.shape == (total, self.config.dsa_indexer_topk)
        assert topk.dtype == torch.int64

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_per_segment_kv_scope(self):
        """Top-K LOCAL ids stay in ``[0, seqlen_compressed[b])`` per-segment
        (NOT flat-global ids into the concat'd indexer-K).
        """
        ratio = self.compress_ratio
        seg_lens = [ratio * 8, ratio * 4]
        total = sum(seg_lens)
        n_comp_per_seg = [s // ratio for s in seg_lens]
        packed = _make_packed_seq_params_thd(seg_lens)

        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(total, 1, self.config.q_lora_rank, dtype=torch.bfloat16, device='cuda')

        _, topk = self.indexer(x, qr, packed_seq_params=packed)

        # Segment 0 rows: valid ids must be in [0, n_comp_per_seg[0]).
        seg0 = topk[: seg_lens[0]]
        seg0_valid = seg0[seg0 >= 0]
        if seg0_valid.numel() > 0:
            assert (seg0_valid < n_comp_per_seg[0]).all(), (
                f"segment 0 ids out of range: max={seg0_valid.max().item()}, "
                f"expected < {n_comp_per_seg[0]}"
            )
        # Segment 1 rows: valid ids must be in [0, n_comp_per_seg[1]).
        seg1 = topk[seg_lens[0] :]
        seg1_valid = seg1[seg1 >= 0]
        if seg1_valid.numel() > 0:
            assert (seg1_valid < n_comp_per_seg[1]).all(), (
                f"segment 1 ids out of range: max={seg1_valid.max().item()}, "
                f"expected < {n_comp_per_seg[1]}"
            )


class TestCompressedSparseAttentionThd:
    """End-to-end ``CompressedSparseAttention(packed_seq_params=...)``
    integration tests covering all THD-supported Path × fused/force_unfused
    combinations. Each test verifies no NaN + expected output shape; the
    deep numerical correctness is established at lower layers by the
    real-kernel parity tests (``TestRealKernelFusedIndexerSparseAttn*``,
    ``TestFusedDSAIndexerLossThd``, ``TestFusedQkTopkNaiveThd``).

    THD output shape is ``(total_q, 1, np * v_head_dim)`` — the dummy
    ``b=1`` axis is re-added inside ``_forward_thd`` so downstream
    callers can keep the SBHD ``(seq, batch, hidden)`` 3-D contract.
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.config = _make_mla_config(
            v_head_dim=512,
            csa_compress_ratios=[4, 128, 4, 128],
            csa_window_size=8,
            dsa_indexer_n_heads=64,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=8,
            dsa_indexer_loss_coeff=1.0,
            dsa_indexer_use_sparse_loss=True,
            dsa_kernel_backend='cudnn',
        )
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        from megatron.core.models.common.embeddings import RotaryEmbedding

        cls.rotary_pos_emb = RotaryEmbedding(
            cls.config.qk_pos_emb_head_dim,
            rotary_percent=cls.config.rotary_percent,
            rotary_base=cls.config.rotary_base,
            cp_group=cls.pg_collection.cp,
        )

        yield
        Utils.destroy_model_parallel()

    def _get_layer_number(self, compress_ratio):
        """Return the (1-indexed) layer number whose
        ``csa_compress_ratios`` entry matches ``compress_ratio``."""
        for i, r in enumerate(self.config.csa_compress_ratios):
            if r == compress_ratio:
                return i + 1
        raise ValueError(f"No layer with compress_ratio={compress_ratio}")

    def _build_csa(self, compress_ratio, *, force_unfused_dsa=False):
        # The canonical backend selector replaced the old force_unfused attribute.
        # Exercise both implementations rather than merely changing an unused flag.
        config = replace(self.config, dsa_kernel_backend='none' if force_unfused_dsa else 'cudnn')
        csa = CompressedSparseAttention(
            config=config,
            submodules=_make_csa_submodules(),
            layer_number=self._get_layer_number(compress_ratio),
            attn_mask_type=AttnMaskType.causal,
            attention_type='self',
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
        ).cuda()
        assert csa.use_fused_kernels is (not force_unfused_dsa)
        return csa

    def test_shared_compact_workspace_serves_capture_of_another_layer(self):
        """With sharing (default) a layer's capture reuses the compact-indexer workspace that
        another layer of the same model warmed up (one persistent workspace per geometry
        instead of one per layer)."""
        assert self.config.dsa_compact_indexer_workspace_sharing is True
        saved_impl = getattr(self.config, "cuda_graph_impl", None)
        self.config.cuda_graph_impl = "local"

        def compact_workspace(layer):
            q = torch.empty(64, 8, 128, dtype=torch.bfloat16, device="cuda")
            k = torch.empty(16, 128, dtype=torch.bfloat16, device="cuda")
            return layer._get_thd_compact_indexer_workspace(
                q,
                k,
                topk=8,
                ratio=4,
                cu_seqlens_q=torch.tensor([0, 32, 64], dtype=torch.int32, device="cuda"),
                cu_seqlens_k=torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda"),
                max_seqlen_q=64,
                max_seqlen_k=8,
            )

        try:
            # Layers 1 and 3 of the template are the ratio-4 CSA layers.
            layer_a, layer_b = (
                CompressedSparseAttention(
                    config=self.config,
                    submodules=_make_csa_submodules(),
                    layer_number=layer_number,
                    attn_mask_type=AttnMaskType.causal,
                    attention_type='self',
                    pg_collection=self.pg_collection,
                    rotary_pos_emb=self.rotary_pos_emb,
                    compress_ratio=4,
                ).cuda()
                for layer_number in (1, 3)
            )
            workspace = MagicMock()
            workspace.matches.return_value = True
            with (
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "thd_compact_indexer_available",
                    return_value=True,
                ),
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "prepare_thd_compact_indexer_workspace",
                    return_value=workspace,
                ) as prepare,
                patch.object(
                    torch.cuda, "is_current_stream_capturing", side_effect=[False, True, True]
                ),
            ):
                assert compact_workspace(layer_a) is workspace  # eager warm-up on layer A
                assert compact_workspace(layer_b) is workspace  # capture on B: no own warm-up
                assert compact_workspace(layer_a) is workspace  # capture on A
            prepare.assert_called_once()
            assert (
                layer_a._thd_compact_indexer_workspaces is layer_b._thd_compact_indexer_workspaces
            )
            assert layer_a._thd_compact_indexer_workspaces == [workspace]
            assert layer_a._active_thd_compact_indexer_workspace is workspace
            assert layer_b._active_thd_compact_indexer_workspace is workspace
            # The balanced-indexer slots are shared the same way.
            assert (
                layer_a._balanced_thd_compact_indexer_workspaces
                is layer_b._balanced_thd_compact_indexer_workspaces
            )
        finally:
            # The shared store hangs off the class-scoped config: drop the mocked workspace so
            # the other tests of this class start from an empty store.
            self.config.__dict__.pop("_compact_indexer_workspace_stores", None)
            self.config.cuda_graph_impl = saved_impl

    def _make_thd_inputs(self, seg_lens):
        """Build a ``(query, key, value, x, qr, packed_seq_params)``
        tuple for a multi-segment THD batch of given segment lengths.
        """
        total = sum(seg_lens)
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim
        query = torch.randn(total, np_, hn, dtype=torch.bfloat16, device='cuda')
        key = torch.randn(total, 1, 1, hn, dtype=torch.bfloat16, device='cuda')
        value = key.clone()
        x = torch.randn(total, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(total, 1, self.config.q_lora_rank, dtype=torch.bfloat16, device='cuda')
        packed = _make_packed_seq_params_thd(seg_lens)
        return query, key, value, x, qr, packed

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_compact_workspace_reused_across_dynamic_boundaries(self):
        """Dynamic sequence boundaries share one workspace for the same static geometry."""
        csa = self._build_csa(compress_ratio=4)
        previous_cuda_graph_impl = csa.config.cuda_graph_impl
        csa.config.cuda_graph_impl = "local"
        # per-layer workspace ownership is what this test checks: opt out of cross-layer sharing
        previous_sharing = csa.config.dsa_compact_indexer_workspace_sharing
        csa.config.dsa_compact_indexer_workspace_sharing = False
        q = torch.empty(64, 64, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.empty(16, 128, dtype=torch.bfloat16, device="cuda")
        cu_q_variants = [
            torch.tensor([0, split, 64], dtype=torch.int32, device="cuda") for split in range(1, 33)
        ]
        cu_k = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
        workspace = MagicMock()
        workspace.matches.return_value = True

        try:
            with (
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "thd_compact_indexer_available",
                    return_value=True,
                ),
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "prepare_thd_compact_indexer_workspace",
                    return_value=workspace,
                ) as prepare_workspace,
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=[False] * len(cu_q_variants) + [True],
                ),
            ):
                warmup_workspaces = [
                    csa._get_thd_compact_indexer_workspace(
                        q,
                        k,
                        topk=8,
                        ratio=4,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_k,
                        max_seqlen_q=64,
                        max_seqlen_k=8,
                    )
                    for cu_q in cu_q_variants
                ]
                capture_workspace = csa._get_thd_compact_indexer_workspace(
                    q,
                    k,
                    topk=8,
                    ratio=4,
                    cu_seqlens_q=cu_q_variants[-1],
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=64,
                    max_seqlen_k=8,
                )

            assert all(warmup_workspace is workspace for warmup_workspace in warmup_workspaces)
            assert capture_workspace is workspace
            assert csa._thd_compact_indexer_workspaces == [workspace]
            prepare_workspace.assert_called_once()
            assert workspace.matches.call_count == len(cu_q_variants)
            assert all(
                "check_sequence_values" not in call.kwargs
                for call in workspace.matches.call_args_list
            )
        finally:
            csa.config.cuda_graph_impl = previous_cuda_graph_impl
            csa.config.dsa_compact_indexer_workspace_sharing = previous_sharing

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_compact_workspace_capture_requires_matching_warmup(self):
        """Capture must fail clearly when eager warmup did not seed a matching workspace."""
        csa = self._build_csa(compress_ratio=4)
        previous_cuda_graph_impl = csa.config.cuda_graph_impl
        csa.config.cuda_graph_impl = "local"
        # per-layer workspace ownership is what this test checks: opt out of cross-layer sharing
        previous_sharing = csa.config.dsa_compact_indexer_workspace_sharing
        csa.config.dsa_compact_indexer_workspace_sharing = False
        q = torch.empty(8, 64, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.empty(2, 128, dtype=torch.bfloat16, device="cuda")
        cu_q = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 2], dtype=torch.int32, device="cuda")

        try:
            with (
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "thd_compact_indexer_available",
                    return_value=True,
                ),
                patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            ):
                with pytest.raises(ValueError, match="Run eager warmup before capture"):
                    csa._get_thd_compact_indexer_workspace(
                        q,
                        k,
                        topk=8,
                        ratio=4,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_k,
                        max_seqlen_q=8,
                        max_seqlen_k=2,
                    )
        finally:
            csa.config.cuda_graph_impl = previous_cuda_graph_impl
            csa.config.dsa_compact_indexer_workspace_sharing = previous_sharing

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_compact_workspace_unavailable_keeps_dense_fallback(self):
        """Capture needs no compact workspace when the compact kernel cannot dispatch."""
        csa = self._build_csa(compress_ratio=4)
        previous_cuda_graph_impl = csa.config.cuda_graph_impl
        csa.config.cuda_graph_impl = "local"
        q = torch.empty(8, 64, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.empty(2, 128, dtype=torch.bfloat16, device="cuda")
        cu_q = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 2], dtype=torch.int32, device="cuda")

        try:
            with (
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "thd_compact_indexer_available",
                    return_value=False,
                ),
                patch(
                    "megatron.core.transformer.experimental_attention_variant.csa."
                    "prepare_thd_compact_indexer_workspace"
                ) as prepare_workspace,
                patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            ):
                workspace = csa._get_thd_compact_indexer_workspace(
                    q,
                    k,
                    topk=8,
                    ratio=4,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=8,
                    max_seqlen_k=2,
                )

            assert workspace is None
            prepare_workspace.assert_not_called()
        finally:
            csa.config.cuda_graph_impl = previous_cuda_graph_impl

    # ---- Path A (compress_ratio=128: indexer disabled, all-compressed) ----

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_path_a_forward(self):
        """Path A (THD): compress_ratio=128 → indexer=None → attend to
        all visible compressed positions via final-index lowering.
        """
        compress_ratio = 128
        csa = self._build_csa(compress_ratio)
        # Make segment lengths long enough that each compresses ≥1 position.
        seg_lens = [compress_ratio * 2 + 50, compress_ratio + 30]
        total = sum(seg_lens)
        query, key, value, x, qr, packed = self._make_thd_inputs(seg_lens)

        csa.eval()
        with torch.no_grad():
            output = csa(
                query=query,
                key=key,
                value=value,
                attention_mask=None,
                x=x,
                qr=qr,
                packed_seq_params=packed,
            )
        np_ = self.config.num_attention_heads
        assert output.shape == (total, 1, np_ * self.config.v_head_dim)
        assert not torch.isnan(output).any()

    # ---- Path B (compress_ratio=4, training): fused × sparse/dense × force_unfused ----

    @pytest.mark.parametrize(
        "sparse_loss, force_unfused_dsa",
        [
            (False, False),  # fused, dense loss (cuDNN dense kernels)
            (True, False),  # fused, sparse loss (cuDNN sparse kernels)
            (True, True),  # force_unfused (PyTorch ref) — uses
            # config.dsa_indexer_use_sparse_loss directly
        ],
        ids=['fused_dense', 'fused_sparse', 'force_unfused'],
    )
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_path_b_training_forward_backward(self, sparse_loss, force_unfused_dsa):
        """Path B (THD training): all three supported combos exercise
        the indexer + KL-loss path with grad flow through Q/K/x/qr.
        """
        # Set the sparse-loss config flag (read inside _forward_thd).
        self.config.dsa_indexer_use_sparse_loss = sparse_loss

        compress_ratio = 4
        if not sparse_loss and not force_unfused_dsa and torch.cuda.get_device_capability()[0] == 9:
            # Keep the production SM90 reliability restriction, rather than bypassing
            # config validation when switching this fixture from sparse to dense loss.
            with pytest.raises(ValueError, match="dense indexer loss is not supported on SM90"):
                self._build_csa(compress_ratio)
            return
        csa = self._build_csa(compress_ratio, force_unfused_dsa=force_unfused_dsa)
        # Multi-segment with enough length for indexer top-K to be exercised.
        seg_lens = [compress_ratio * 16, compress_ratio * 8]
        total = sum(seg_lens)
        query, key, value, x, qr, packed = self._make_thd_inputs(seg_lens)

        # Require grad on differentiable inputs (mirrors the SBHD backward test).
        query.requires_grad_(True)
        key.requires_grad_(True)
        x.requires_grad_(True)
        qr.requires_grad_(True)

        csa.train()
        output = csa(
            query=query,
            key=key,
            value=value,
            attention_mask=None,
            x=x,
            qr=qr,
            packed_seq_params=packed,
        )
        np_ = self.config.num_attention_heads
        assert output.shape == (total, 1, np_ * self.config.v_head_dim)
        assert not torch.isnan(output).any()

        # Backward: indexer loss is attached via DSAIndexerLossAutoScaler so
        # ``output.sum().backward()`` triggers grads through both the attn
        # output path AND the indexer-loss path.
        output.sum().backward()
        # Differentiable leaves should have grads.
        assert query.grad is not None and not torch.isnan(query.grad).any()
        assert key.grad is not None and not torch.isnan(key.grad).any()
        # CSA params (compressor + indexer + attn_sink) should be reached.
        seen_any_param_grad = False
        for name, p in csa.named_parameters():
            if p.requires_grad and p.grad is not None:
                seen_any_param_grad = True
                assert not torch.isnan(p.grad).any(), f"param {name} grad has NaN"
        assert seen_any_param_grad, "no CSA param received a gradient"

    # ---- Path C (compress_ratio=4, inference): fused × force_unfused ----

    @pytest.mark.parametrize("force_unfused_dsa", [False, True], ids=['fused', 'force_unfused'])
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_path_c_inference_forward(self, force_unfused_dsa):
        """Path C (THD inference): indexer top-K + sparse attn, no loss.
        Both the cuDNN fused path and the PyTorch-ref force_unfused path
        produce a well-formed output.
        """
        compress_ratio = 4
        csa = self._build_csa(compress_ratio, force_unfused_dsa=force_unfused_dsa)
        seg_lens = [compress_ratio * 16, compress_ratio * 12]
        total = sum(seg_lens)
        query, key, value, x, qr, packed = self._make_thd_inputs(seg_lens)

        csa.eval()
        with torch.no_grad():
            output = csa(
                query=query,
                key=key,
                value=value,
                attention_mask=None,
                x=x,
                qr=qr,
                packed_seq_params=packed,
            )
        np_ = self.config.num_attention_heads
        assert output.shape == (total, 1, np_ * self.config.v_head_dim)
        assert not torch.isnan(output).any()

    # ---- B=1 SBHD/THD parity (one happy-path sanity check) ----

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_b1_sbhd_thd_parity_inference_path_c(self):
        """B=1 single-segment THD inference output matches SBHD-b=1 on
        the same data (force_unfused path → fully deterministic, no
        cuDNN/FlashMLA topk-tie nondeterminism).

        Wider tol than the kernel-level tests because the full CSA
        forward chains many bf16 ops together; we just verify "no
        plumbing bug" rather than tight numerical equality.
        """
        compress_ratio = 4
        # force_unfused → uses the PyTorch indexer reference (no cuDNN
        # radix-topK tie-breaking nondeterminism).
        csa = self._build_csa(compress_ratio, force_unfused_dsa=True)
        sq = compress_ratio * 16
        np_ = self.config.num_attention_heads
        hn = self.config.v_head_dim

        torch.manual_seed(7)
        query = torch.randn(sq, 1, np_, hn, dtype=torch.bfloat16, device='cuda')
        key = torch.randn(sq, 1, 1, hn, dtype=torch.bfloat16, device='cuda')
        value = key.clone()
        x = torch.randn(sq, 1, self.config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(sq, 1, self.config.q_lora_rank, dtype=torch.bfloat16, device='cuda')

        csa.eval()
        with torch.no_grad():
            # SBHD path: packed_seq_params=None.
            out_sbhd = csa(
                query=query,
                key=key,
                value=value,
                attention_mask=None,
                x=x,
                qr=qr,
                packed_seq_params=None,
            )
            # THD path: single-segment packed_seq_params. Query is 3-D
            # ``(total_q, np, hn)`` per TE THD convention, so drop the
            # SBHD b=1 head dimension for the THD call.
            packed = _make_packed_seq_params_thd([sq])
            out_thd = csa(
                query=query.squeeze(1),
                key=key,
                value=value,
                attention_mask=None,
                x=x,
                qr=qr,
                packed_seq_params=packed,
            )

        # SBHD output: (sq, 1, np*hn). THD output: (sq, 1, np*hn). Same shape.
        assert out_sbhd.shape == out_thd.shape
        assert torch.allclose(out_sbhd.float(), out_thd.float(), atol=5e-2, rtol=5e-2), (
            f"SBHD/THD B=1 parity failed: max abs diff = "
            f"{(out_sbhd.float() - out_thd.float()).abs().max().item():.4e}"
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_fused_no_grad_and_grad_forwards_share_key_order(self, monkeypatch):
        """Path C (no autograd) and Path B (grad-enabled) hand FlashMLA the same
        compacted key ids in the same slot order, so re-scoring a batch without
        gradients reproduces the training forward's attention exactly."""
        from megatron.core.transformer.experimental_attention_variant.csa_utils import (
            fused_sparse_attention as fsa,
        )

        try:
            fsa._ensure_dsa_namespace()
        except ImportError:
            pytest.skip("cuDNN Frontend DSA namespace not available")

        captured = []

        def fake_flash(q, kv, topk_idxs, softmax_scale, d_v=512, **kwargs):
            topk_length = kwargs.get("topk_length")
            captured.append(
                (topk_idxs.clone(), None if topk_length is None else topk_length.clone())
            )
            lse = torch.zeros(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
            return torch.zeros_like(q), lse, None

        monkeypatch.setattr(fsa, "_csa_fwd_flash_mla", fake_flash)

        overrides = {
            "dsa_kernel_backend": "cudnn",
            "deterministic_mode": True,
            "dsa_indexer_loss_coeff": 0.0,
            "dsa_indexer_n_heads": 64,
            "dsa_indexer_head_dim": 128,
        }
        saved = {name: getattr(self.config, name) for name in overrides}
        for name, value in overrides.items():
            setattr(self.config, name, value)
        try:
            csa = self._build_csa(compress_ratio=4)
            torch.manual_seed(7)
            query, key, value, x, qr, packed = self._make_thd_inputs([96, 40, 72])
            csa.train()
            with torch.no_grad():
                csa(
                    query=query,
                    key=key,
                    value=value,
                    attention_mask=None,
                    x=x,
                    qr=qr,
                    packed_seq_params=packed,
                )
            csa(
                query=query,
                key=key,
                value=value,
                attention_mask=None,
                x=x,
                qr=qr,
                packed_seq_params=packed,
            )
        finally:
            for name, value in saved.items():
                setattr(self.config, name, value)

        assert len(captured) == 2
        (no_grad_idxs, no_grad_lengths), (grad_idxs, grad_lengths) = captured
        assert torch.equal(no_grad_lengths, grad_lengths)
        assert torch.equal(no_grad_idxs, grad_idxs)

    # The marker routes this file to the GB200 unit-test bucket, the only CI
    # runner with SM100 for the pinned FlashMLA kernels.
    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_thd_real_kernel_no_grad_forward_matches_grad_forward(self, monkeypatch):
        """With the real cuDNN indexer and FlashMLA kernels, a forward-only pass
        reproduces the grad-enabled forward bit for bit under deterministic_mode."""
        from megatron.core.transformer.experimental_attention_variant.csa_utils import (
            fused_sparse_attention as fsa,
        )

        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("pinned FlashMLA sparse kernels require SM100+")
        try:
            fsa._ensure_dsa_namespace()
            fsa._ensure_flash_mla()
        except ImportError as error:
            pytest.skip(str(error))

        # FlashMLA's sparse kernel is built for the 512-wide DSA value head.
        config = _make_mla_config(
            num_layers=1,
            num_attention_heads=64,
            v_head_dim=512,
            csa_compress_ratios=[4],
            dsa_indexer_n_heads=64,
            dsa_indexer_head_dim=128,
            dsa_indexer_loss_coeff=0.0,
        )
        config.dsa_kernel_backend = "cudnn"
        config.deterministic_mode = True
        monkeypatch.setattr(self, "config", config)
        csa = self._build_csa(compress_ratio=4).train()
        torch.manual_seed(7)
        query, key, value, x, qr, packed = self._make_thd_inputs([96, 40, 72])
        inputs = dict(
            query=query,
            key=key,
            value=value,
            attention_mask=None,
            x=x,
            qr=qr,
            packed_seq_params=packed,
        )

        def forward(grad_enabled):
            with torch.set_grad_enabled(grad_enabled):
                return csa(**inputs).detach()

        # First calls compile and autotune; compare only steady-state outputs.
        forward(False)
        forward(True)
        no_grad_1, no_grad_2 = forward(False), forward(False)
        grad_1, grad_2 = forward(True), forward(True)

        torch.testing.assert_close(no_grad_1, no_grad_2, rtol=0, atol=0)
        torch.testing.assert_close(grad_1, grad_2, rtol=0, atol=0)
        torch.testing.assert_close(no_grad_1, grad_1, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestApplyRopeThd:
    """Direct tests of :func:`_apply_rope` THD branches.

    The class is parametrized over ``rope_type`` (``"rope"`` /
    ``"yarn"``), so every test runs with both ``RotaryEmbedding``
    and ``YarnRotaryEmbedding``.

    For each rope type the function has four distinct THD paths:
      * (ratio=1, fused=False): forward ``cu_seqlens`` to the rotary
        module's packed mode + ``apply_rotary_pos_emb``.
      * (ratio=1, fused=True): forward ``cu_seqlens`` to the fused MLA
        RoPE kernel.
      * (ratio>1, fused=False): build a per-segment-strided rotary
        table by slicing a global ``max_seg * ratio`` table with stride
        ``ratio`` per segment, concat into a packed table aligned with
        ``cu_seqlens``, then ``apply_rotary_pos_emb``.
      * (ratio>1, fused=True): same per-segment-strided slice + concat
        construction but applied to cos/sin tables instead of the
        rotary embedding tensor, fed to the fused kernel.

    For each corner we verify:
      * Output shape == input shape (RoPE is in-place w.r.t. shape).
      * No NaN in the output (per-segment).
      * B=1 single-segment THD output matches the equivalent SBHD-b=1
        call on the same input (numerical parity within bf16 tol).
    """

    @pytest.fixture(scope='class', autouse=True, params=["rope", "yarn"], ids=["rope", "yarn"])
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        rope_type = request.param
        cls = request.cls
        cls.rope_type = rope_type
        cls.config = _make_mla_config(rope_type=rope_type)
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])

        if rope_type == "yarn":
            from megatron.core.models.common.embeddings import YarnRotaryEmbedding

            cls.rotary_pos_emb = YarnRotaryEmbedding(
                cls.config.qk_pos_emb_head_dim,
                rotary_base=cls.config.rotary_base,
                scaling_factor=cls.config.rotary_scaling_factor,
                original_max_position_embeddings=cls.config.original_max_position_embeddings,
                beta_fast=cls.config.beta_fast,
                beta_slow=cls.config.beta_slow,
                mscale=cls.config.mscale,
                mscale_all_dim=cls.config.mscale_all_dim,
                cp_group=cls.pg_collection.cp,
            )
        else:
            from megatron.core.models.common.embeddings import RotaryEmbedding

            cls.rotary_pos_emb = RotaryEmbedding(
                cls.config.qk_pos_emb_head_dim,
                rotary_percent=cls.config.rotary_percent,
                rotary_base=cls.config.rotary_base,
                cp_group=cls.pg_collection.cp,
            )

        cls.pos_dim = cls.config.qk_pos_emb_head_dim
        cls.nope_dim = cls.config.v_head_dim - cls.pos_dim
        cls.head_dim = cls.config.v_head_dim

        yield
        Utils.destroy_model_parallel()

    def _make_input_thd(self, total_q):
        # 3-D input ``(seq, batch=1, head_dim)`` — the shape that
        # ``Compressor._forward_thd`` and ``CSAIndexer.forward_before_topk``
        # feed in (with the dummy ``b=1`` axis preserved). ``_apply_rope``
        # also accepts 4-D (with explicit head dim); both branches go
        # through the same code path after a temporary head-dim insert.
        return torch.randn(total_q, 1, self.head_dim, dtype=torch.bfloat16, device='cuda')

    @pytest.mark.parametrize("ratio", [1, 4], ids=["ratio_1", "ratio_4"])
    @pytest.mark.parametrize("apply_rope_fusion", [False, True], ids=["unfused", "fused"])
    def test_thd_shape_and_no_nan(self, ratio, apply_rope_fusion):
        """All 4 corners produce same-shape, NaN-free output for a
        multi-segment THD batch.
        """
        prev_fusion = self.config.apply_rope_fusion
        self.config.apply_rope_fusion = apply_rope_fusion
        try:
            seg_lens = [16, 24, 8]
            total = sum(seg_lens)
            x = self._make_input_thd(total)
            cu_seqlens = _cu_seqlens(seg_lens, device='cuda')

            out = _apply_rope(
                x,
                self.nope_dim,
                self.pos_dim,
                self.rotary_pos_emb,
                self.config,
                rotary_seq_len=0,  # unused when cu_seqlens supplied
                ratio=ratio,
                cp_group=self.pg_collection.cp,
                cu_seqlens=cu_seqlens,
                max_seqlen_rope=max(seg_lens) * ratio,
            )

            tag = f"(rope={self.rope_type}, ratio={ratio}, fused={apply_rope_fusion})"
            assert (
                out.shape == x.shape
            ), f"{tag}: shape {tuple(out.shape)} != input {tuple(x.shape)}"
            offset = 0
            for i, seg_len in enumerate(seg_lens):
                assert not torch.isnan(
                    out[offset : offset + seg_len]
                ).any(), f"{tag}: segment {i} produced NaN"
                offset += seg_len
        finally:
            self.config.apply_rope_fusion = prev_fusion

    @pytest.mark.parametrize("ratio", [1, 4], ids=["ratio_1", "ratio_4"])
    @pytest.mark.parametrize("apply_rope_fusion", [False, True], ids=["unfused", "fused"])
    def test_thd_b1_matches_sbhd_b1(self, ratio, apply_rope_fusion):
        """B=1 single-segment THD matches SBHD-b=1 on the same input
        for all 4 corners. The two paths build their rotary tables
        independently but for a single segment with ``cu_seqlens = [0,
        sq]`` they should produce numerically identical output.
        """
        prev_fusion = self.config.apply_rope_fusion
        self.config.apply_rope_fusion = apply_rope_fusion
        try:
            sq = 16
            x = self._make_input_thd(sq)
            cu_seqlens = _cu_seqlens([sq], device='cuda')

            # SBHD: cu_seqlens=None. For ratio>1 the SBHD branch slices
            # a length ``sq*ratio`` table with stride ratio. ``x`` must
            # have a sequence-first layout (which it does: (sq, 1, head_dim)).
            out_sbhd = _apply_rope(
                x.clone(),
                self.nope_dim,
                self.pos_dim,
                self.rotary_pos_emb,
                self.config,
                rotary_seq_len=sq,
                ratio=ratio,
                cp_group=self.pg_collection.cp,
                cu_seqlens=None,
            )
            out_thd = _apply_rope(
                x.clone(),
                self.nope_dim,
                self.pos_dim,
                self.rotary_pos_emb,
                self.config,
                rotary_seq_len=0,  # unused for THD
                ratio=ratio,
                cp_group=self.pg_collection.cp,
                cu_seqlens=cu_seqlens,
                max_seqlen_rope=sq * ratio,
            )

            tag = f"(rope={self.rope_type}, ratio={ratio}, fused={apply_rope_fusion})"
            assert out_sbhd.shape == out_thd.shape, f"{tag} shape mismatch"
            assert torch.allclose(out_sbhd.float(), out_thd.float(), atol=1e-2, rtol=1e-2), (
                f"{tag} SBHD/THD B=1 parity failed: max abs diff = "
                f"{(out_sbhd.float() - out_thd.float()).abs().max().item():.4e}"
            )
        finally:
            self.config.apply_rope_fusion = prev_fusion


# ===========================================================================
# csa_indexer_skip_bf16_hadamard
# ===========================================================================


@pytest.mark.parametrize(
    ("skip", "precision", "expected"),
    [(False, "bf16", True), (True, "bf16", False), (False, "mxfp8", True), (True, "mxfp8", True)],
)
def test_csa_indexer_rotates_qk_predicate(skip, precision, expected):
    """Only the BF16 indexer may drop the rotation, and only when asked to."""
    from types import SimpleNamespace

    from megatron.core.transformer.experimental_attention_variant.csa import csa_indexer_rotates_qk

    config = SimpleNamespace(csa_indexer_skip_bf16_hadamard=skip, dsa_indexer_precision=precision)
    assert csa_indexer_rotates_qk(config) is expected
    # Configs that predate the flag keep rotating.
    assert csa_indexer_rotates_qk(SimpleNamespace()) is True


def test_skip_bf16_hadamard_config_validation():
    """The flag is BF16-indexer only and DSv4 only; it defaults off."""
    from megatron.core.transformer.transformer_config import TransformerConfig

    assert _make_mla_config().csa_indexer_skip_bf16_hadamard is False
    assert _make_mla_config(csa_indexer_skip_bf16_hadamard=True).csa_indexer_skip_bf16_hadamard
    with pytest.raises(ValueError, match="csa_indexer_skip_bf16_hadamard requires"):
        _make_mla_config(csa_indexer_skip_bf16_hadamard=True, dsa_indexer_precision="mxfp8")
    with pytest.raises(ValueError, match="applies only to the CSA indexer"):
        TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            csa_indexer_skip_bf16_hadamard=True,
        )


class TestCSAIndexerSkipBF16Hadamard:
    """Skipping the orthonormal rotation on both q and k leaves the indexer logits unchanged."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        cls = request.cls
        cls.compress_ratio = 4
        cls.pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        cls.indexers = {}
        for skip in (False, True):
            config = _make_mla_config(
                csa_compress_ratios=[4, 4, 4, 4],
                dsa_indexer_topk=8,
                csa_indexer_skip_bf16_hadamard=skip,
            )
            from megatron.core.models.common.embeddings import RotaryEmbedding

            rotary_pos_emb = RotaryEmbedding(
                config.qk_pos_emb_head_dim,
                rotary_percent=config.rotary_percent,
                rotary_base=config.rotary_base,
                cp_group=cls.pg_collection.cp,
            )
            cls.indexers[skip] = CSAIndexer(
                config=config,
                submodules=_make_csa_indexer_submodules(),
                compress_ratio=cls.compress_ratio,
                rotary_pos_emb=rotary_pos_emb,
                pg_collection=cls.pg_collection,
            )
        cls.indexers[True].load_state_dict(cls.indexers[False].state_dict())

        yield
        Utils.destroy_model_parallel()

    def test_q_and_k_rotation_switch_together(self):
        """The flag turns off both the query rotation and the indexer compressor's rotation."""
        assert self.indexers[False].rotate_qk and self.indexers[False].compressor.rotate
        assert not self.indexers[True].rotate_qk
        assert not self.indexers[True].compressor.rotate

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.skipif(
        not HAVE_HADAMARD,
        reason="needs fast_hadamard_transform: the fallback mock is not orthonormal",
    )
    @pytest.mark.parametrize("layout", ["sbhd", "thd"])
    def test_logits_and_input_grads_match_rotated_indexer(self, layout):
        """``q @ k^T`` and its input gradients agree with and without the Hadamard rotation."""
        torch.manual_seed(7)
        ratio = self.compress_ratio
        config = self.indexers[False].config
        if layout == "sbhd":
            seq_len, batch = 64, 2
            packed = None
        else:
            seg_lens = [ratio * 6, ratio * 9 + 3]
            seq_len, batch = sum(seg_lens), 1
            packed = _make_packed_seq_params_thd(seg_lens)
        x = torch.randn(seq_len, batch, config.hidden_size, dtype=torch.bfloat16, device='cuda')
        qr = torch.randn(seq_len, batch, config.q_lora_rank, dtype=torch.bfloat16, device='cuda')

        logits, grads = {}, {}
        for skip in (False, True):
            indexer = self.indexers[skip].cuda()
            x_in = x.clone().requires_grad_(True)
            qr_in = qr.clone().requires_grad_(True)
            q, k = indexer.forward_before_topk(x_in, qr_in, packed)[:2]
            if layout == "sbhd":
                # q: [s, b, h, d], k: [s / ratio, b, d] -> [b, s, h, s / ratio]
                logit = torch.einsum("sbhd,tbd->bsht", q.float(), k.float())
            else:
                logit = torch.einsum("shd,td->sht", q.squeeze(1).float(), k.squeeze(1).float())
            torch.manual_seed(11)
            logit.mul(torch.randn_like(logit)).sum().backward()
            logits[skip] = logit.detach()
            grads[skip] = (x_in.grad, qr_in.grad)

        # Only the bf16 rounding point differs between the two.
        scale = logits[False].abs().max()
        torch.testing.assert_close(logits[True], logits[False], atol=2e-2 * scale, rtol=2e-2)
        for got, want in zip(grads[True], grads[False]):
            assert got is not None and want is not None
            torch.testing.assert_close(
                got.float(), want.float(), atol=3e-2 * want.abs().max(), rtol=3e-2
            )
