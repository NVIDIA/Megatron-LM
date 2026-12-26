# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""cuDNN frontend version compatibility of the DSA cuDNN dense call sites.

cuDNN frontend 1.26 (NVIDIA/cudnn-frontend#316) changed the default ``q_causal_offset`` of
the dense DSA kernels from the bottom-right alignment (``seqlen_k * ratio - seqlen_q``) to
zero: FE <= 1.25 aligns bottom-right, FE >= 1.26 top-left. These CPU tests use fake
frontends that model both defaults and check that MCore produces the same top-k on either
one.
"""

import sys
import types

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
from tests.unit_tests.transformer.experimental_attention_variant import dsa_cudnn_fe_fakes as fakes


@pytest.fixture
def frontend(monkeypatch):
    """Install a fake frontend namespace and version for one test."""

    def install(namespace, version):
        namespace.reset()
        monkeypatch.setattr(dsa_cudnn_kernels, "_ensure_dsa_namespace", lambda: None)
        monkeypatch.setattr(dsa_cudnn_kernels, "_cudnn_dsa", namespace)
        monkeypatch.setattr(dsa_cudnn_kernels, "_cudnn_frontend_version", lambda: version)
        return namespace

    return install


def _inputs(sq, sk, heads=4, dim=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn((1, sq, heads, dim), generator=generator).to(torch.bfloat16)
    k = torch.randn((1, sk, 1, dim), generator=generator).to(torch.bfloat16)
    w = torch.rand((1, sq, heads), generator=generator).to(torch.bfloat16)
    return q, k, w


@pytest.mark.parametrize(
    "version_string, expected",
    [("1.31.0", (1, 31)), ("1.25.0", (1, 25)), ("1.32.0.dev74371060", (1, 32)), ("dev", None)],
)
def test_frontend_version_is_parsed_from_the_cudnn_package(monkeypatch, version_string, expected):
    monkeypatch.setitem(sys.modules, "cudnn", types.SimpleNamespace(__version__=version_string))
    dsa_cudnn_kernels._cudnn_frontend_version.cache_clear()
    try:
        assert dsa_cudnn_kernels._cudnn_frontend_version() == expected
    finally:
        dsa_cudnn_kernels._cudnn_frontend_version.cache_clear()


def test_missing_frontend_has_no_version(monkeypatch):
    monkeypatch.setitem(sys.modules, "cudnn", None)
    dsa_cudnn_kernels._cudnn_frontend_version.cache_clear()
    try:
        assert dsa_cudnn_kernels._cudnn_frontend_version() is None
        assert not dsa_cudnn_kernels._cudnn_frontend_at_least((1, 26))
    finally:
        dsa_cudnn_kernels._cudnn_frontend_version.cache_clear()


@pytest.mark.parametrize("version", [(1, 21), (1, 25)])
def test_bottom_right_offsets_are_omitted_on_legacy_frontends(frontend, version):
    """Frontends <= 1.25 keep their exact call and compile key."""
    dsa = frontend(fakes.BottomRightDefaultDSA, version)
    kwargs = dsa_cudnn_kernels._bottom_right_q_offset_kwargs(
        dsa.indexer_forward_wrapper, batch=2, seqlen_q=4, seqlen_k=12, ratio=1, device="cpu"
    )
    assert kwargs == {}


def test_bottom_right_offsets_are_omitted_when_both_alignments_agree(frontend):
    dsa = frontend(fakes.Fe131DSA, (1, 31))
    kwargs = dsa_cudnn_kernels._bottom_right_q_offset_kwargs(
        dsa.indexer_forward_wrapper, batch=2, seqlen_q=12, seqlen_k=12, ratio=1, device="cpu"
    )
    assert kwargs == {}


@pytest.mark.parametrize("version", [(1, 26), (1, 29), (1, 31)])
def test_bottom_right_offsets_are_explicit_on_top_left_frontends(frontend, version):
    dsa = frontend(fakes.Fe131DSA, version)
    kwargs = dsa_cudnn_kernels._bottom_right_q_offset_kwargs(
        dsa.indexer_forward_wrapper, batch=2, seqlen_q=4, seqlen_k=12, ratio=1, device="cpu"
    )
    torch.testing.assert_close(kwargs["q_causal_offsets"], torch.tensor([8, 8], dtype=torch.int32))


def test_top_left_frontend_without_offsets_fails_closed(frontend):
    def wrapper(q, k, w, ratio=1, sm_scale=1.0):
        raise AssertionError("must not be called")

    frontend(fakes.Fe131DSA, (1, 31))
    with pytest.raises(RuntimeError, match="bottom-right alignment"):
        dsa_cudnn_kernels._bottom_right_q_offset_kwargs(
            wrapper, batch=1, seqlen_q=4, seqlen_k=12, ratio=1, device="cpu"
        )


@pytest.mark.parametrize("cp_rank", [0, 1])
@pytest.mark.parametrize("return_topk_scores", [False, True])
def test_cropped_segment_scorer_matches_across_frontend_defaults(
    frontend, cp_rank, return_topk_scores
):
    """The single-sequence CP scorer crops K so bottom-right masking gives absolute lengths."""
    cp_size, local_sq, topk = 2, 8, 4
    q, k, w = _inputs(local_sq, local_sq * cp_size, seed=cp_rank)

    def run():
        return dsa_cudnn_kernels._indexer_topk_single_packed_cp_segments(
            q, k, w, topk, return_topk_scores, cp_size, cp_rank
        )

    frontend(fakes.BottomRightDefaultDSA, (1, 21))
    legacy_indices, legacy_scores = run()
    assert all(call["q_causal_offsets"] is None for call in fakes.BottomRightDefaultDSA.calls)

    dsa = frontend(fakes.Fe131DSA, (1, 31))
    new_indices, new_scores = run()
    assert any(call["q_causal_offsets"] is not None for call in dsa.calls)

    torch.testing.assert_close(new_indices, legacy_indices)
    if return_topk_scores:
        torch.testing.assert_close(new_scores, legacy_scores)


def test_cropped_segment_scorer_detects_the_top_left_default(frontend, monkeypatch):
    """Without the explicit offsets FE 1.31 would select keys from the wrong prefix."""
    cp_size, local_sq, topk = 2, 8, 4
    q, k, w = _inputs(local_sq, local_sq * cp_size, seed=3)
    frontend(fakes.BottomRightDefaultDSA, (1, 21))
    legacy_indices, _ = dsa_cudnn_kernels._indexer_topk_single_packed_cp_segments(
        q, k, w, topk, False, cp_size, 1
    )
    frontend(fakes.Fe131DSA, (1, 31))
    monkeypatch.setattr(dsa_cudnn_kernels, "_bottom_right_q_offset_kwargs", lambda *a, **kw: {})
    broken_indices, _ = dsa_cudnn_kernels._indexer_topk_single_packed_cp_segments(
        q, k, w, topk, False, cp_size, 1
    )
    assert not torch.equal(broken_indices, legacy_indices)


def test_plain_causal_dense_scores_keep_the_call_unchanged(frontend):
    """Square plain-causal scoring has a zero offset, so no offsets reach either frontend."""
    q, k, w = _inputs(6, 6, seed=5)
    outputs = []
    for namespace, version in ((fakes.BottomRightDefaultDSA, (1, 21)), (fakes.Fe131DSA, (1, 31))):
        dsa = frontend(namespace, version)
        outputs.append(
            dsa_cudnn_kernels._indexer_topk_bshd(q, k[:, :, 0, :], w, topk=3, return_scores=True)
        )
        assert all(call["q_causal_offsets"] is None for call in dsa.calls)
    torch.testing.assert_close(outputs[0][0], outputs[1][0])
    torch.testing.assert_close(outputs[0][2], outputs[1][2])


def _sparse_backward_call(monkeypatch, wrapper):
    monkeypatch.setattr(
        dsa_cudnn_kernels, "_cudnn_dsa", types.SimpleNamespace(indexer_backward_wrapper=wrapper)
    )
    tensors = [torch.zeros(1) for _ in range(6)]
    return dsa_cudnn_kernels._call_sparse_indexer_backward(
        *tensors, loss_coeff=0.5, grad_loss=torch.ones(()), block_i=64
    )


def test_sparse_indexer_backward_keeps_the_historical_call(monkeypatch):
    """A wrapper without topk_indices_global gets the historical call, without a TypeError."""

    def historical(q, w, k, attn, index, topk, sm_scale, loss_coeff, grad_loss, block_I):
        return {"block_I": block_I}

    assert _sparse_backward_call(monkeypatch, historical) == {"block_I": 64}


@pytest.mark.parametrize("keyword_style", ["named", "var_keyword"])
def test_sparse_indexer_backward_requests_global_ids(monkeypatch, keyword_style):
    """A wrapper that names topk_indices_global, or takes **kwargs, gets True."""
    if keyword_style == "named":

        def wrapper(
            q,
            w,
            k,
            attn,
            index,
            topk,
            sm_scale,
            loss_coeff,
            grad_loss,
            block_I,
            topk_indices_global=False,
        ):
            return {"topk_indices_global": topk_indices_global}

    else:

        def wrapper(q, w, k, attn, index, topk, **kwargs):
            return {"topk_indices_global": kwargs.get("topk_indices_global", False)}

    assert _sparse_backward_call(monkeypatch, wrapper) == {"topk_indices_global": True}


def test_topk_tie_break_keeps_historical_call_when_unset(monkeypatch):
    """A wrapper without tie_break still works when policy is unset and resolved mode is 0."""
    seen = {}

    def historical(scores, seq_lens, top_k, next_n=1, return_val=True):
        del scores, seq_lens, next_n, return_val
        seen["called"] = True
        return {"indices": torch.zeros((1, top_k), dtype=torch.int32), "values": None}

    monkeypatch.setattr(
        dsa_cudnn_kernels, "_cudnn_dsa", types.SimpleNamespace(indexer_top_k_wrapper=historical)
    )
    result = dsa_cudnn_kernels._indexer_top_k_wrapper_chunked(
        torch.zeros((1, 4), dtype=torch.float32),
        torch.tensor([4], dtype=torch.int32),
        topk_k=4,
        return_topk_scores=False,
        topk_tie_break=None,
    )
    assert seen["called"] is True
    assert result["indices"].shape == (1, 4)


@pytest.mark.parametrize(("topk_k", "topk_tie_break"), [(2, None), (4, 0), (4, 1), (4, 2)])
def test_topk_tie_break_fails_closed_on_historical_wrapper(monkeypatch, topk_k, topk_tie_break):
    """Explicit or non-zero tie-break policies fail closed when wrapper lacks tie_break."""

    def historical(scores, seq_lens, top_k, next_n=1, return_val=True):
        raise AssertionError("must not be called")

    monkeypatch.setattr(
        dsa_cudnn_kernels, "_cudnn_dsa", types.SimpleNamespace(indexer_top_k_wrapper=historical)
    )
    with pytest.raises(RuntimeError, match="nvidia-cudnn-frontend >= 1.31.0"):
        dsa_cudnn_kernels._indexer_top_k_wrapper_chunked(
            torch.zeros((1, 4), dtype=torch.float32),
            torch.tensor([4], dtype=torch.int32),
            topk_k=topk_k,
            return_topk_scores=False,
            topk_tie_break=topk_tie_break,
        )


@pytest.mark.parametrize("keyword_style", ["named", "var_keyword"])
@pytest.mark.parametrize("topk_tie_break", [0, 1, 2])
def test_topk_tie_break_forwards_policy_to_supported_wrapper(
    monkeypatch, keyword_style, topk_tie_break
):
    """Wrappers that declare tie_break or **kwargs receive the resolved tie_break policy."""
    seen = {}
    if keyword_style == "named":

        def wrapper(scores, seq_lens, top_k, next_n=1, return_val=True, tie_break=0):
            del scores, seq_lens, next_n, return_val
            seen["tie_break"] = tie_break
            return {"indices": torch.zeros((1, top_k), dtype=torch.int32), "values": None}

    else:

        def wrapper(scores, seq_lens, top_k, **kwargs):
            del scores, seq_lens
            seen["tie_break"] = kwargs["tie_break"]
            return {"indices": torch.zeros((1, top_k), dtype=torch.int32), "values": None}

    monkeypatch.setattr(
        dsa_cudnn_kernels, "_cudnn_dsa", types.SimpleNamespace(indexer_top_k_wrapper=wrapper)
    )
    dsa_cudnn_kernels._indexer_top_k_wrapper_chunked(
        torch.zeros((1, 4), dtype=torch.float32),
        torch.tensor([4], dtype=torch.int32),
        topk_k=2,
        return_topk_scores=False,
        topk_tie_break=topk_tie_break,
    )
    assert seen["tie_break"] == topk_tie_break
