# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointError, checkpoint

from megatron.core.transformer.moe.moe_utils import (
    apply_router_token_dropping,
    compute_routing_scores_for_aux_loss,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
)
from megatron.core.transformer.moe.router_replay import (
    CheckpointRouterReplayScope,
    RouterReplay,
    RouterReplayAction,
    checkpoint_with_router_replay,
    get_active_checkpoint_router_replay,
)
from megatron.core.transformer.transformer_config import TransformerConfig


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_function():
    RouterReplay.global_router_replay_instances.clear()


def teardown_function():
    RouterReplay.global_router_replay_instances.clear()


class _GroupedLinearFn(torch.autograd.Function):
    """Single-tensor grouped expert linear matching TE op_fuser saved-tensor layout."""

    @staticmethod
    def forward(ctx, ph, pp, we, pcounts):
        ctx.pcounts = [int(c) for c in pcounts.tolist()]
        ctx.save_for_backward(ph, pp, we)
        out_p = torch.empty_like(ph)
        pos = 0
        for e, pc in enumerate(ctx.pcounts):
            if pc > 0:
                out_p[pos : pos + pc] = (ph[pos : pos + pc] @ we[e]) * pp[pos : pos + pc].unsqueeze(
                    -1
                )
                pos += pc
        return out_p

    @staticmethod
    def backward(ctx, grad_out):
        ph, pp, we = ctx.saved_tensors
        dph = torch.zeros_like(ph)
        dpp = torch.zeros_like(pp)
        dwe = torch.zeros_like(we)
        pos = 0
        for e, pc in enumerate(ctx.pcounts):
            if pc > 0:
                go = grad_out[pos : pos + pc]
                h_e = ph[pos : pos + pc]
                p_e = pp[pos : pos + pc]
                hw = h_e @ we[e]
                dpp[pos : pos + pc] = (go * hw).sum(dim=-1)
                gp = go * p_e.unsqueeze(-1)
                dph[pos : pos + pc] = gp @ we[e].t()
                dwe[e] = h_e.t() @ gp
                pos += pc
        return dph, dpp, dwe, None


def _pad256_moe_dispatch_and_experts(hidden, probs, indices, expert_weights, pad_multiple=256):
    num_tokens, hidden_size = hidden.shape
    num_experts = expert_weights.shape[0]
    topk = indices.shape[1]
    flat_e = indices.reshape(-1)
    flat_t = torch.arange(num_tokens, device=hidden.device).unsqueeze(1).expand(num_tokens, topk)
    flat_t = flat_t.reshape(-1)
    flat_p = probs.reshape(-1)

    counts = torch.bincount(flat_e, minlength=num_experts)
    padded_counts = ((counts + pad_multiple - 1) // pad_multiple) * pad_multiple
    total_padded = int(padded_counts.sum().item())

    order = torch.argsort(flat_e, stable=True)
    sorted_t = flat_t[order]
    sorted_p = flat_p[order]
    sorted_e = flat_e[order]
    offsets = torch.cumsum(padded_counts, dim=0) - padded_counts
    cum_counts = torch.cumsum(counts, dim=0) - counts
    within = torch.arange(flat_e.numel(), device=hidden.device) - cum_counts[sorted_e]
    dst = offsets[sorted_e] + within

    padded_h = hidden.new_zeros((total_padded, hidden_size))
    padded_h[dst] = hidden[sorted_t]
    padded_p = flat_p.new_zeros((total_padded,))
    padded_p[dst] = sorted_p
    out_padded = _GroupedLinearFn.apply(padded_h, padded_p, expert_weights, padded_counts)
    out = hidden.new_zeros((num_tokens, hidden_size))
    out.index_add_(0, sorted_t, out_padded[dst])
    return out


def _run_pad256_flip_case(
    num_experts: int,
    topk: int,
    num_tokens: int,
    hidden_size: int,
    init_counts: list[tuple[int, int]],
    recompute_logit_perturb,
    freeze_router: bool = False,
):
    device = _device()
    torch.manual_seed(123)
    wr0 = torch.randn(num_experts, hidden_size, device=device) * 0.05
    we0 = torch.randn(num_experts, hidden_size, hidden_size, device=device) * 0.05
    bias = torch.randn(num_experts, device=device) * 0.02
    x0 = torch.randn(num_tokens, hidden_size, device=device)
    offset = torch.zeros(num_tokens, num_experts, device=device)
    cur = 0
    for expert_id, count in init_counts:
        offset[cur : cur + count, expert_id] = 2.0
        if topk == 2:
            offset[cur : cur + count, (expert_id + 1) % num_experts] = 1.5
        cur += count

    def run(mode: str):
        x = x0.clone().requires_grad_(True)
        wr = wr0.clone().requires_grad_(not freeze_router)
        we = we0.clone().requires_grad_(True)
        passes = [0]

        def layer_fn(h, w_r, w_e):
            is_second = passes[0] > 0
            passes[0] += 1
            logits = F.linear(h, w_r) + offset
            if is_second and recompute_logit_perturb is not None:
                logits = recompute_logit_perturb(logits)
            probs, indices = topk_routing_with_score_function(
                logits,
                topk=topk,
                scaling_factor=2.5,
                score_function="sigmoid",
                expert_bias=bias,
                fused=False,
                dense_output=True,
                checkpoint_router_replay=(mode == "with_replay"),
            )
            return _pad256_moe_dispatch_and_experts(h, probs, indices, w_e).square().sum()

        if mode == "ref":
            layer_fn(x, wr, we).backward()
        elif mode == "no_replay":
            checkpoint(layer_fn, x, wr, we, use_reentrant=False).backward()
        else:
            checkpoint_with_router_replay(layer_fn, x, wr, we, enabled=True).backward()
        return (
            x.grad.detach().clone(),
            None if freeze_router else wr.grad.detach().clone(),
            we.grad.detach().clone(),
        )

    ref = run("ref")
    no_rep, no_rep_err = None, None
    try:
        no_rep = run("no_replay")
    except CheckpointError as exc:
        no_rep_err = str(exc)
    rep = run("with_replay")
    torch.testing.assert_close(rep[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(rep[2], ref[2], rtol=0, atol=0)
    if not freeze_router:
        torch.testing.assert_close(rep[1], ref[1], rtol=0, atol=0)
    return ref, no_rep, no_rep_err


def test_naive_topk_forward_precomputed_indices_recompute_raises_checkpoint_error():
    """Naive topk(forward) -> precomputed_indices(recompute) breaks non-reentrant checkpoint."""
    device = _device()
    torch.manual_seed(0)
    logits = torch.randn(256, 288, device=device, requires_grad=True)
    bias = torch.randn(288, device=device) * 0.05
    stashed = []

    def broken(z):
        if not stashed:
            probs, routing_map = topk_routing_with_score_function(
                z,
                topk=8,
                scaling_factor=2.5,
                score_function="sigmoid",
                expert_bias=bias,
                fused=False,
                dense_output=True,
            )
            stashed.append(routing_map.detach())
        else:
            probs, _ = topk_routing_with_score_function(
                z,
                topk=8,
                scaling_factor=2.5,
                score_function="sigmoid",
                expert_bias=bias,
                fused=False,
                dense_output=True,
                precomputed_indices=stashed[0],
            )
        return probs.square().sum()

    with pytest.raises(CheckpointError):
        checkpoint(broken, logits, use_reentrant=False).backward()


@pytest.mark.parametrize(
    "score_function,use_pre_softmax,with_bias,group_cfg,dense_output",
    [
        ("sigmoid", False, True, (None, None), False),
        ("sigmoid", False, True, (None, None), True),
        ("sigmoid", False, False, (None, None), True),
        ("sigmoid", False, True, (8, 4), True),
        ("softmax", True, False, (None, None), False),
        ("softmax", False, False, (None, None), True),
        ("sqrtsoftplus", False, True, (None, None), True),
    ],
)
def test_checkpoint_router_replay_all_score_functions_bitwise_parity(
    score_function, use_pre_softmax, with_bias, group_cfg, dense_output
):
    """Shared no_grad selection + gather path matches uncheckpointed gradients bit-for-bit."""
    device = _device()
    torch.manual_seed(42)
    num_groups, group_topk = group_cfg
    logits0 = torch.randn(128, 64, device=device)
    bias = torch.randn(64, device=device) * 0.05 if with_bias else None

    l_ref = logits0.clone().requires_grad_(True)
    p_ref, m_ref = topk_routing_with_score_function(
        l_ref,
        topk=8,
        use_pre_softmax=use_pre_softmax,
        num_groups=num_groups,
        group_topk=group_topk,
        scaling_factor=2.5,
        score_function=score_function,
        expert_bias=bias,
        fused=False,
        dense_output=dense_output,
    )
    p_ref.square().sum().backward()

    l_ckpt = logits0.clone().requires_grad_(True)

    def routed(z):
        probs, routing_map = topk_routing_with_score_function(
            z,
            topk=8,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=2.5,
            score_function=score_function,
            expert_bias=bias,
            fused=False,
            dense_output=dense_output,
            checkpoint_router_replay=True,
        )
        return probs, routing_map

    p_ckpt, m_ckpt = checkpoint_with_router_replay(routed, l_ckpt, enabled=True)
    torch.testing.assert_close(p_ckpt, p_ref, rtol=0, atol=0)
    assert torch.equal(m_ckpt, m_ref)
    p_ckpt.square().sum().backward()
    torch.testing.assert_close(l_ckpt.grad, l_ref.grad, rtol=0, atol=0)
    assert get_active_checkpoint_router_replay() is None


def test_boundary_crossings_and_silent_wrong_gradients():
    """Verify +256/-256 crashes and 255->256 / canceling +-256 silent gradient corruption."""

    def flip_token(tok: int, dst_expert: int):
        def _perturb(logits):
            perturbed = logits.clone()
            # Keep the gradient path intact while forcing a discrete top-1 flip on recompute.
            delta = torch.zeros_like(logits)
            delta[tok, dst_expert] = 25.0
            return perturbed + delta

        return _perturb

    # +256 crossing (256 -> 257)
    _, _, err1 = _run_pad256_flip_case(4, 1, 260, 32, [(0, 256), (1, 4)], flip_token(256, 0))
    assert err1 is not None

    # -256 crossing (257 -> 256)
    _, _, err2 = _run_pad256_flip_case(4, 1, 260, 32, [(0, 257), (1, 3)], flip_token(0, 1))
    assert err2 is not None

    # 255 -> 256 (0 row diff -> silent wrong gradient without replay)
    ref3, no_rep3, err3 = _run_pad256_flip_case(
        4, 1, 260, 32, [(0, 255), (1, 5)], flip_token(255, 0)
    )
    assert err3 is None
    assert (no_rep3[0] - ref3[0]).abs().max().item() > 1e-3

    # Canceling +-256 (0 net row diff -> silent wrong gradient without replay)
    ref4, no_rep4, err4 = _run_pad256_flip_case(
        4, 1, 513, 32, [(0, 256), (1, 257)], flip_token(256, 0)
    )
    assert err4 is None
    assert (no_rep4[0] - ref4[0]).abs().max().item() > 1e-3


def test_topk_order_swap_preserves_exact_gradients(monkeypatch):
    """Recompute replays stashed indices directly (never re-invoking topk) and keeps 0.0 diff."""
    import megatron.core.transformer.moe.moe_utils as moe_utils_mod

    device = _device()
    torch.manual_seed(9)
    logits0 = torch.randn(64, 8, device=device)
    bias = torch.randn(8, device=device) * 0.05

    l_ref = logits0.clone().requires_grad_(True)
    p_ref, _ = topk_routing_with_score_function(
        l_ref,
        topk=2,
        scaling_factor=2.5,
        score_function="sigmoid",
        expert_bias=bias,
        dense_output=True,
    )
    p_ref.square().sum().backward()

    orig_topk = torch.topk
    topk_calls = [0]

    def tracking_topk(tensor, k, dim=-1, largest=True, sorted=True):
        topk_calls[0] += 1
        vals, idx = orig_topk(tensor, k, dim=dim, largest=largest, sorted=sorted)
        if topk_calls[0] > 1 and k >= 2:
            vals = torch.stack([vals[:, 1], vals[:, 0]], dim=1)
            idx = torch.stack([idx[:, 1], idx[:, 0]], dim=1)
        return vals, idx

    monkeypatch.setattr(moe_utils_mod.torch, "topk", tracking_topk)
    l_ck = logits0.clone().requires_grad_(True)

    def routed(z):
        p, _ = topk_routing_with_score_function(
            z,
            topk=2,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=bias,
            dense_output=True,
            checkpoint_router_replay=True,
        )
        return p.square().sum()

    checkpoint_with_router_replay(routed, l_ck, enabled=True).backward()
    assert topk_calls[0] == 1
    torch.testing.assert_close(l_ck.grad, l_ref.grad, rtol=0, atol=0)


def test_frozen_router_weights_with_trainable_activations():
    """Replay protects frozen MoE routers carrying activation gradients to upstream layers."""

    def flip_256(logits):
        delta = torch.zeros_like(logits)
        delta[256, 0] = 25.0
        return logits + delta

    _, _, err = _run_pad256_flip_case(
        4, 1, 260, 32, [(0, 256), (1, 4)], flip_256, freeze_router=True
    )
    assert err is not None


def test_expert_bias_affects_selection_only_not_weights():
    """Expert bias guides discrete selection while routing weights remain unbiased."""
    device = _device()
    logits = torch.zeros(1, 4, device=device, requires_grad=True)
    expert_bias = torch.tensor([0.0, 10.0, 0.0, 0.0], device=device)

    def routed(z):
        return topk_routing_with_score_function(
            z,
            topk=1,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=expert_bias,
            fused=False,
            dense_output=True,
            checkpoint_router_replay=True,
        )

    probs, indices = checkpoint_with_router_replay(routed, logits, enabled=True)
    assert indices[0, 0].item() == 1
    assert abs(probs[0, 0].item() - 1.25) < 1e-6


def test_multiple_routers_in_single_checkpoint():
    """Two routers inside one checkpoint invocation record and replay independently."""
    device = _device()
    torch.manual_seed(11)
    x0 = torch.randn(32, 16, device=device)
    w1 = torch.randn(8, 16, device=device) * 0.1
    w2 = torch.randn(8, 16, device=device) * 0.1
    b1 = torch.randn(8, device=device) * 0.05
    b2 = torch.randn(8, device=device) * 0.05

    def two_routers(h, r1, r2, use_replay: bool):
        p1, _ = topk_routing_with_score_function(
            F.linear(h, r1),
            topk=2,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=b1,
            dense_output=True,
            checkpoint_router_replay=use_replay,
        )
        h2 = h + p1.sum(dim=-1, keepdim=True)
        p2, _ = topk_routing_with_score_function(
            F.linear(h2, r2),
            topk=2,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=b2,
            dense_output=True,
            checkpoint_router_replay=use_replay,
        )
        return p1.square().sum() + p2.square().sum()

    xref, w1ref, w2ref = (
        x0.clone().requires_grad_(True),
        w1.clone().requires_grad_(True),
        w2.clone().requires_grad_(True),
    )
    two_routers(xref, w1ref, w2ref, use_replay=False).backward()

    xck, w1ck, w2ck = (
        x0.clone().requires_grad_(True),
        w1.clone().requires_grad_(True),
        w2.clone().requires_grad_(True),
    )
    checkpoint_with_router_replay(
        lambda h, r1, r2: two_routers(h, r1, r2, use_replay=True), xck, w1ck, w2ck
    ).backward()

    torch.testing.assert_close(xck.grad, xref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w1ck.grad, w1ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w2ck.grad, w2ref.grad, rtol=0, atol=0)


def test_interleaved_1f1b_microbatches_and_retain_graph():
    """Two in-flight microbatches (LIFO/1F1B) and retain_graph=True repeated backward."""
    device = _device()
    torch.manual_seed(21)
    bias = torch.randn(8, device=device) * 0.05
    wr = torch.randn(8, 16, device=device, requires_grad=True)
    x1 = torch.randn(32, 16, device=device, requires_grad=True)
    x2 = torch.randn(32, 16, device=device, requires_grad=True)

    def single(h, w):
        probs, _ = topk_routing_with_score_function(
            F.linear(h, w),
            topk=2,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=bias,
            dense_output=True,
            checkpoint_router_replay=True,
        )
        return probs.square().sum()

    l1 = checkpoint_with_router_replay(single, x1, wr)
    l2 = checkpoint_with_router_replay(single, x2, wr)

    # Reverse (LIFO / 1F1B) order with retain_graph=True repeated backward on l2.
    g2a = torch.autograd.grad(l2, x2, retain_graph=True)[0]
    g2b = torch.autograd.grad(l2, x2, retain_graph=False)[0]
    torch.testing.assert_close(g2a, g2b, rtol=0, atol=0)

    l1.backward()
    assert x1.grad is not None
    assert get_active_checkpoint_router_replay() is None


def test_non_reentrant_early_stop_and_exception_recovery():
    """Early stop during non-reentrant recompute and exceptions leave thread-local state clean."""
    device = _device()
    torch.manual_seed(31)
    bias = torch.zeros(4, device=device)
    w = torch.randn(4, 16, device=device, requires_grad=True)
    x = torch.randn(16, 16, device=device, requires_grad=True)

    # Non-reentrant early stop: only the first router output contributes to the loss.
    def two_outputs(h, wr):
        p1, _ = topk_routing_with_score_function(
            F.linear(h, wr),
            topk=2,
            score_function="sigmoid",
            expert_bias=bias,
            dense_output=True,
            checkpoint_router_replay=True,
        )
        p2, _ = topk_routing_with_score_function(
            F.linear(h + 1.0, wr),
            topk=2,
            score_function="sigmoid",
            expert_bias=bias,
            dense_output=True,
            checkpoint_router_replay=True,
        )
        return p1, p2

    out1, _out2 = checkpoint_with_router_replay(two_outputs, x, w)
    out1.square().sum().backward()
    assert x.grad is not None
    assert get_active_checkpoint_router_replay() is None

    # Exception during forward restores thread-local scope cleanly.
    def boom(h, wr):
        _ = topk_routing_with_score_function(
            F.linear(h, wr),
            topk=2,
            score_function="sigmoid",
            expert_bias=bias,
            dense_output=True,
            checkpoint_router_replay=True,
        )
        raise RuntimeError("injected forward failure")

    with pytest.raises(RuntimeError, match="injected forward failure"):
        checkpoint_with_router_replay(boom, x, w)
    assert get_active_checkpoint_router_replay() is None


def test_compact_int16_and_int32_storage_budget():
    """Compact int16 stashing uses 512 KiB for T=32768, topk=8 and promotes to int32 > 32768."""
    scope = CheckpointRouterReplayScope()
    with scope.step(is_recompute=False) as state:
        idx_288 = torch.randint(0, 288, (32768, 8), dtype=torch.int64)
        state.record(idx_288, num_experts=288)
        idx_large = torch.randint(0, 40000, (4, 2), dtype=torch.int64)
        state.record(idx_large, num_experts=40000)

    assert scope.records[0].dtype == torch.int16
    assert scope.records[0].numel() * scope.records[0].element_size() == 512 * 1024
    assert scope.records[1].dtype == torch.int32

    with scope.step(is_recompute=True) as state:
        r0 = state.replay(device=torch.device("cpu"))
        r1 = state.replay(device=torch.device("cpu"))
        assert r0.dtype == torch.int64 and torch.equal(r0, idx_288)
        assert r1.dtype == torch.int64 and torch.equal(r1, idx_large)
        with pytest.raises(RuntimeError, match="more router calls during recomputation"):
            state.replay(device=torch.device("cpu"))


def test_external_router_replay_takes_precedence():
    """Active external RouterReplay actions take precedence without double-recording."""
    device = _device()
    rr = RouterReplay()
    rr.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    target = torch.tensor([[1, 2], [0, 3], [2, 4]], dtype=torch.long, device=device)
    rr.set_target_indices(target)
    logits = torch.randn(3, 5, device=device, requires_grad=True)

    scope = CheckpointRouterReplayScope()
    with scope.step(is_recompute=False):
        probs, routing_map = topk_routing_with_score_function(
            logits,
            topk=2,
            use_pre_softmax=True,
            score_function="softmax",
            router_replay=rr,
            dense_output=True,
            checkpoint_router_replay=True,
        )

    assert torch.equal(routing_map, target)
    assert len(scope.records) == 0
    expected = torch.softmax(logits, dim=-1, dtype=torch.float32).gather(1, target)
    torch.testing.assert_close(probs, expected, rtol=0, atol=0)


def test_no_grad_outer_pass_skips_scope_activation():
    """Under torch.no_grad(), checkpoint_with_router_replay does not activate a replay scope."""
    device = _device()
    seen_scope = []

    def fn(x):
        seen_scope.append(get_active_checkpoint_router_replay())
        return x * 2.0

    with torch.no_grad():
        out = checkpoint_with_router_replay(fn, torch.randn(4, 4, device=device))
    assert out.shape == (4, 4)
    assert seen_scope == [None]


def test_transformer_config_validation():
    """Validate opt-in default and fail-fast checks for unsupported combinations."""
    cfg_default = TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4)
    assert cfg_default.moe_router_replay_on_recompute is False

    cfg_valid = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_replay_on_recompute=True,
    )
    assert cfg_valid.moe_router_replay_on_recompute is True

    with pytest.raises(ValueError, match="moe_router_fusion=True"):
        TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_fusion=True,
            moe_router_replay_on_recompute=True,
        )

    with pytest.raises(ValueError, match="quantile_balancing"):
        TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_load_balancing_type="quantile_balancing",
            moe_router_replay_on_recompute=True,
        )

    with pytest.raises(ValueError, match="sinkhorn"):
        TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="sinkhorn",
            moe_aux_loss_coeff=0.0,
            moe_router_replay_on_recompute=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_moe_layer_recompute_and_non_reentrant_replay():
    """End-to-end Megatron Core MoELayer test with precision_aware_checkpoint and non-reentrant replay."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        base_kwargs = dict(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_topk_scaling_factor=2.5,
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        )

        # 1) Uncheckpointed reference MoELayer
        cfg_ref = TransformerConfig(**base_kwargs)
        moe_ref = MoELayer(cfg_ref, submodules, layer_number=1).cuda()
        moe_ref.router.expert_bias.copy_(torch.linspace(-0.05, 0.05, 8, device="cuda"))

        # 2) Selective recompute (precision_aware_checkpoint) with moe_router_replay_on_recompute=True
        cfg_sel = TransformerConfig(
            **base_kwargs,
            recompute_granularity="selective",
            recompute_modules=["moe"],
            moe_router_replay_on_recompute=True,
        )
        moe_sel = MoELayer(cfg_sel, submodules, layer_number=1).cuda()
        moe_sel.load_state_dict(moe_ref.state_dict())

        # 3) Non-reentrant torch.utils.checkpoint via checkpoint_with_router_replay
        cfg_nr = TransformerConfig(**base_kwargs, moe_router_replay_on_recompute=True)
        moe_nr = MoELayer(cfg_nr, submodules, layer_number=1).cuda()
        moe_nr.load_state_dict(moe_ref.state_dict())

        torch.manual_seed(7)
        x0 = torch.randn(16, 2, 64, device="cuda", dtype=torch.bfloat16)

        x_ref = x0.clone().requires_grad_(True)
        out_ref, _ = moe_ref(x_ref)
        out_ref.float().square().sum().backward()

        x_sel = x0.clone().requires_grad_(True)
        out_sel, _ = moe_sel(x_sel)
        out_sel.float().square().sum().backward()

        # Inject a recompute-only router flip onto an unselected expert to prove replay blocks it
        calls = [0]
        unselected_expert = [0]
        orig_gating = moe_nr.router.gating

        def perturbed_gating(inp):
            logits = orig_gating(inp)
            calls[0] += 1
            if calls[0] == 1:
                unselected_expert[0] = int(torch.argmin(logits[0, 0].detach()).item())
            else:
                delta = torch.zeros_like(logits)
                delta[0, 0, unselected_expert[0]] = 50.0
                return logits + delta
            return logits

        moe_nr.router.gating = perturbed_gating
        x_nr = x0.clone().requires_grad_(True)
        out_nr, _ = checkpoint_with_router_replay(moe_nr, x_nr, enabled=True)
        out_nr.float().square().sum().backward()

        torch.testing.assert_close(out_sel, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_sel.grad, x_ref.grad, rtol=0, atol=0)
        torch.testing.assert_close(
            moe_sel.router.weight.grad, moe_ref.router.weight.grad, rtol=0, atol=0
        )

        torch.testing.assert_close(out_nr, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_nr.grad, x_ref.grad, rtol=0, atol=0)
        torch.testing.assert_close(
            moe_nr.router.weight.grad, moe_ref.router.weight.grad, rtol=0, atol=0
        )
        assert get_active_checkpoint_router_replay() is None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "outer_reentrant,inner_reentrant", [(True, True), (True, False), (False, True), (False, False)]
)
def test_nested_checkpoints_preserve_router_scope_ownership(outer_reentrant, inner_reentrant):
    """Nested replay checkpoints keep parent and child scopes isolated across both passes.

    Even when the outer checkpoint uses ``use_reentrant=True`` (running forward under
    ``torch.no_grad()`` and recomputation with gradients enabled), the inner router and the
    following outer router must each replay their own forward expert IDs across backward and
    repeated ``retain_graph=True`` passes.
    """
    device = _device()
    num_tokens, num_experts, topk = 8, 8, 1

    # Inner router selects expert 0; following outer router selects expert 5.
    w1 = torch.zeros(num_experts, num_experts, device=device, dtype=torch.float32)
    w1[:, 0] = 2.0
    w2 = torch.zeros(num_experts, num_experts, device=device, dtype=torch.float32)
    w2[:, 5] = 2.0
    # Distinct expert weights so replaying expert 0 instead of expert 5 produces a huge grad error.
    expert_scales = torch.arange(1, num_experts + 1, device=device, dtype=torch.float32)

    x0 = torch.ones(num_tokens, num_experts, device=device, dtype=torch.float32) * 0.5

    def _run_model(x, w1_p, w2_p, use_ckpt: bool, perturb_on_recompute: bool):
        calls = {"inner": 0, "outer": 0}
        replayed = {"inner": [], "outer": []}

        def inner_block(h):
            calls["inner"] += 1
            logits = h @ w1_p
            if perturb_on_recompute and calls["inner"] > 1:
                # Perturb recomputed logits so naive re-selection would pick expert 3.
                delta = torch.zeros_like(logits)
                delta[:, 3] = 20.0
                logits = logits + delta
            probs, routing_map = topk_routing_with_score_function(
                logits, topk=topk, score_function="sigmoid", checkpoint_router_replay=use_ckpt
            )
            replayed["inner"].append(routing_map.int().argmax(dim=-1).detach().clone())
            return h + (probs * expert_scales).sum(dim=-1, keepdim=True)

        def outer_block(h):
            if use_ckpt:
                h = checkpoint_with_router_replay(
                    inner_block, h, enabled=True, use_reentrant=inner_reentrant
                )
            else:
                h = inner_block(h)
            calls["outer"] += 1
            logits = h @ w2_p
            if perturb_on_recompute and calls["outer"] > 1:
                delta = torch.zeros_like(logits)
                delta[:, 7] = 20.0
                logits = logits + delta
            probs, routing_map = topk_routing_with_score_function(
                logits, topk=topk, score_function="sigmoid", checkpoint_router_replay=use_ckpt
            )
            replayed["outer"].append(routing_map.int().argmax(dim=-1).detach().clone())
            return (probs * expert_scales).sum(dim=-1, keepdim=True) * h

        if use_ckpt:
            out = checkpoint_with_router_replay(
                outer_block, x, enabled=True, use_reentrant=outer_reentrant
            )
        else:
            out = outer_block(x)
        return out, replayed

    x_ref = x0.clone().requires_grad_(True)
    w1_ref = w1.clone().requires_grad_(True)
    w2_ref = w2.clone().requires_grad_(True)
    out_ref, _ = _run_model(x_ref, w1_ref, w2_ref, use_ckpt=False, perturb_on_recompute=False)
    out_ref.square().sum().backward()

    x_ck = x0.clone().requires_grad_(True)
    w1_ck = w1.clone().requires_grad_(True)
    w2_ck = w2.clone().requires_grad_(True)
    out_ck, replayed = _run_model(x_ck, w1_ck, w2_ck, use_ckpt=True, perturb_on_recompute=True)
    loss_ck = out_ck.square().sum()
    loss_ck.backward(retain_graph=True)

    torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_ck.grad, x_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w1_ck.grad, w1_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w2_ck.grad, w2_ref.grad, rtol=0, atol=0)

    # Every inner execution must select expert 0, and every outer execution must select expert 5.
    assert len(replayed["inner"]) >= 2
    assert len(replayed["outer"]) >= 2
    for idx in replayed["inner"]:
        assert torch.all(idx == 0)
    for idx in replayed["outer"]:
        assert torch.all(idx == 5)

    # Verify retain_graph=True second backward pass also stays exact.
    x_ck.grad.zero_()
    w1_ck.grad.zero_()
    w2_ck.grad.zero_()
    loss_ck.backward()
    torch.testing.assert_close(x_ck.grad, x_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w1_ck.grad, w1_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w2_ck.grad, w2_ref.grad, rtol=0, atol=0)
    assert get_active_checkpoint_router_replay() is None


@pytest.mark.parametrize("replay_val", ["omitted", False, True])
def test_yaml_config_moe_router_replay_on_recompute_key(replay_val):
    """Existing YAML configs omitting moe_router_replay_on_recompute load cleanly as False."""
    from argparse import ArgumentParser, Namespace

    from megatron.training import arguments
    from megatron.training.yaml_arguments import core_transformer_config_from_yaml

    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args([])
    args.params_dtype = torch.float32
    language_model = vars(TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4))
    del language_model["moe_router_replay_on_recompute"]
    if replay_val != "omitted":
        language_model["moe_router_replay_on_recompute"] = replay_val
    args.language_model = Namespace(**language_model)
    args.language_model.activation_func = "gelu"
    args.language_model.embedding_init_method = "xavier_uniform"
    args.model_parallel = Namespace()

    config = core_transformer_config_from_yaml(args)
    expected = False if replay_val == "omitted" else replay_val
    assert config.moe_router_replay_on_recompute is expected


def test_precision_aware_checkpoint_accepts_minimal_config_without_replay_attr(monkeypatch):
    """precision_aware_checkpoint tolerates minimal mock configs lacking moe_router_replay_on_recompute."""
    from types import SimpleNamespace

    from megatron.core import tensor_parallel
    from megatron.core.activation_policy.recompute import checkpointing as ckpt_mod

    called = []

    def fake_checkpoint(function, distribute_saved_activations, *args, tp_group):
        called.append((distribute_saved_activations, tp_group))
        return function(*args)

    monkeypatch.setattr(tensor_parallel, "checkpoint", fake_checkpoint)
    minimal_cfg = SimpleNamespace(fp8=None, fp4=None)
    out = ckpt_mod.precision_aware_checkpoint(lambda v: v * 2, minimal_cfg, None, 5)
    assert out == 10
    assert called == [(False, None)]


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("drop_policy", ["probs", "position"])
@pytest.mark.parametrize("pad_to_capacity", [False, True])
def test_capacity_token_dropping_replays_under_recompute_score_swap(
    use_reentrant, drop_policy, pad_to_capacity
):
    """Recompute-only score swap with unchanged expert IDs cannot flip token dropping under replay."""
    device = _device()
    # Two tokens both select expert 0, expert capacity = 1 (2 * 1 / 2 * 1.0 = 1).
    # Lowering token 0's recomputed logit by 0.002 keeps both tokens on expert 0 while
    # swapping which token has the higher probability under drop_policy="probs".
    logits0 = torch.tensor([[1.001, -5.0], [1.000, -5.0]], device=device, dtype=torch.float32)

    def _run(logits, use_ckpt: bool, replay_enabled: bool, perturb_recompute: bool):
        calls = [0]

        def block(inp):
            calls[0] += 1
            cur = inp
            if perturb_recompute and calls[0] > 1:
                delta = torch.zeros_like(inp)
                delta[0, 0] = -0.002
                cur = inp + delta
            probs, routing_map = topk_routing_with_score_function(
                cur, topk=1, score_function="sigmoid", checkpoint_router_replay=replay_enabled
            )
            probs, routing_map = apply_router_token_dropping(
                probs,
                routing_map,
                router_topk=1,
                capacity_factor=1.0,
                drop_policy=drop_policy,
                pad_to_capacity=pad_to_capacity,
                checkpoint_router_replay=replay_enabled,
            )
            return probs, routing_map

        if use_ckpt:
            probs, _ = checkpoint_with_router_replay(
                block, logits, enabled=replay_enabled, use_reentrant=use_reentrant
            )
        else:
            probs, _ = block(logits)
        return probs

    # Reference without checkpointing or perturbation.
    x_ref = logits0.clone().requires_grad_(True)
    out_ref = _run(x_ref, use_ckpt=False, replay_enabled=False, perturb_recompute=False)
    out_ref.sum().backward()

    # Negative control: with drop_policy="probs" and no replay, the -0.002 recompute perturbation
    # keeps expert IDs identical but silently moves the gradient from token 0 to token 1.
    if drop_policy == "probs" and not pad_to_capacity:
        x_bad = logits0.clone().requires_grad_(True)
        out_bad = _run(x_bad, use_ckpt=True, replay_enabled=False, perturb_recompute=True)
        out_bad.sum().backward()
        assert x_bad.grad[0, 0].item() == 0.0 and x_bad.grad[1, 0].item() > 0.0
        assert x_ref.grad[0, 0].item() > 0.0 and x_ref.grad[1, 0].item() == 0.0

    # With checkpoint-scoped replay enabled, capacity selection matches forward even under
    # recompute score swap (only the continuous sigmoid derivative shifts by O(1e-3), while
    # the surviving token mask stays identical, and unperturbed replay matches bit-for-bit).
    x_exact = logits0.clone().requires_grad_(True)
    out_exact = _run(x_exact, use_ckpt=True, replay_enabled=True, perturb_recompute=False)
    out_exact.sum().backward()
    torch.testing.assert_close(out_exact, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_exact.grad, x_ref.grad, rtol=0, atol=0)

    x_pert = logits0.clone().requires_grad_(True)
    out_pert = _run(x_pert, use_ckpt=True, replay_enabled=True, perturb_recompute=True)
    out_pert.sum().backward()
    torch.testing.assert_close(out_pert, out_ref, rtol=0, atol=0)
    # Token 0 still owns the gradient; token 1 remains dropped (zero gradient).
    assert (x_pert.grad[:, 0] != 0).equal(x_ref.grad[:, 0] != 0)
    torch.testing.assert_close(x_pert.grad, x_ref.grad, rtol=1e-2, atol=1e-3)
    assert get_active_checkpoint_router_replay() is None


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
def test_aux_loss_routing_replays_under_recompute_flip(use_reentrant, score_function):
    """Auxiliary-loss top-k assignments stay locked to forward under recompute logit flips."""
    device = _device()
    # Two tokens near a tie: forward selects expert 0 for both ([2, 0]);
    # recompute perturbation flips token 1 to expert 1 ([1, 1]) if unguarded.
    logits0 = torch.tensor([[1.0, -1.0], [0.001, 0.0]], device=device, dtype=torch.float32)

    def _run(logits, use_ckpt: bool, replay_enabled: bool, perturb_recompute: bool):
        calls = [0]
        observed_counts = []

        def block(inp):
            calls[0] += 1
            cur = inp
            if perturb_recompute and calls[0] > 1:
                delta = torch.zeros_like(inp)
                delta[1, 1] = 0.01
                cur = inp + delta
            aux_map, aux_scores = compute_routing_scores_for_aux_loss(
                cur,
                topk=1,
                score_function=score_function,
                fused=False,
                checkpoint_router_replay=replay_enabled,
            )
            counts = aux_map.sum(dim=0).float()
            observed_counts.append(counts.detach().clone())
            loss = switch_load_balancing_loss_func(
                probs=aux_scores,
                tokens_per_expert=counts,
                total_num_tokens=cur.shape[0],
                topk=1,
                num_experts=2,
                moe_aux_loss_coeff=1.0,
            )
            return loss

        if use_ckpt:
            loss = checkpoint_with_router_replay(
                block, logits, enabled=replay_enabled, use_reentrant=use_reentrant
            )
        else:
            loss = block(logits)
        return loss, observed_counts

    x_ref = logits0.clone().requires_grad_(True)
    loss_ref, counts_ref = _run(
        x_ref, use_ckpt=False, replay_enabled=False, perturb_recompute=False
    )
    loss_ref.backward()
    assert counts_ref[0].tolist() == [2.0, 0.0]

    # Negative control: without replay, recompute flips counts to [1, 1], driving aux grad to ~0.
    x_bad = logits0.clone().requires_grad_(True)
    loss_bad, counts_bad = _run(x_bad, use_ckpt=True, replay_enabled=False, perturb_recompute=True)
    loss_bad.backward()
    assert counts_bad[-1].tolist() == [1.0, 1.0]
    assert x_bad.grad.abs().max().item() < 1e-5
    assert x_ref.grad.abs().max().item() > 0.05

    # Exact parity without perturbation.
    x_exact = logits0.clone().requires_grad_(True)
    loss_exact, counts_exact = _run(
        x_exact, use_ckpt=True, replay_enabled=True, perturb_recompute=False
    )
    loss_exact.backward()
    torch.testing.assert_close(loss_exact, loss_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_exact.grad, x_ref.grad, rtol=0, atol=0)
    assert all(c.tolist() == [2.0, 0.0] for c in counts_exact)

    # With replay enabled under recompute perturbation, aux counts stay [2, 0] and grad is preserved.
    x_pert = logits0.clone().requires_grad_(True)
    loss_pert, counts_pert = _run(
        x_pert, use_ckpt=True, replay_enabled=True, perturb_recompute=True
    )
    loss_pert.backward()
    assert all(c.tolist() == [2.0, 0.0] for c in counts_pert)
    torch.testing.assert_close(x_pert.grad, x_ref.grad, rtol=2e-2, atol=5e-3)
    assert get_active_checkpoint_router_replay() is None


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_topk_router_replays_aux_loss_and_token_dropping_end_to_end(use_reentrant):
    """TopKRouter.routing replays dispatch, capacity dropping, and aux-loss assignments cleanly
    under both non-reentrant and reentrant activation checkpointing."""
    from types import SimpleNamespace

    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
    from megatron.core.transformer.moe.router import TopKRouter

    class _SingleRankGroup:
        def size(self):
            return 1

        def rank(self):
            return 0

    g = _SingleRankGroup()
    pg = SimpleNamespace(tp=g, expt_tp=g, cp=g, tp_cp=g, tp_dp_cp=g)

    device = _device()
    cfg_kwargs = dict(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=1,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_score_function="sigmoid",
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=1.0,
        moe_expert_capacity_factor=1.0,
        moe_token_drop_policy="probs",
        moe_token_dispatcher_type="alltoall",
        use_cpu_initialization=True,
    )
    router_ref = TopKRouter(TransformerConfig(**cfg_kwargs), pg_collection=pg).to(device).train()
    router_ck = (
        TopKRouter(
            TransformerConfig(**cfg_kwargs, moe_router_replay_on_recompute=True), pg_collection=pg
        )
        .to(device)
        .train()
    )
    router_ck.load_state_dict(router_ref.state_dict())

    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0, device=device))

    # Craft logits where both tokens choose expert 0 (near tie on token 1 for aux loss,
    # and close probs for token dropping).
    logits0 = torch.tensor([[[1.001, -1.0]], [[0.001, 0.0]]], device=device, dtype=torch.float32)

    l_ref = logits0.clone().requires_grad_(True)
    probs_ref, map_ref = router_ref.routing(l_ref)
    probs_ref.sum().backward()

    calls = [0]

    def ckpt_routing(inp):
        calls[0] += 1
        cur = inp
        if calls[0] > 1:
            # Flip both the token-dropping rank and the aux-loss near tie on recompute.
            delta = torch.zeros_like(inp)
            delta[0, 0, 0] = -1.002
            delta[1, 0, 1] = 0.01
            cur = inp + delta
        return router_ck.routing(cur)

    # First check exact unperturbed parity.
    l_exact = logits0.clone().requires_grad_(True)
    probs_exact, map_exact = checkpoint_with_router_replay(
        router_ck.routing, l_exact, enabled=True, use_reentrant=use_reentrant
    )
    probs_exact.sum().backward()
    torch.testing.assert_close(probs_exact, probs_ref, rtol=0, atol=0)
    assert torch.equal(map_exact, map_ref)
    torch.testing.assert_close(l_exact.grad, l_ref.grad, rtol=0, atol=0)

    # Next verify recompute-only perturbation preserves routing_map and aux-loss gradient sign.
    l_pert = logits0.clone().requires_grad_(True)
    probs_pert, map_pert = checkpoint_with_router_replay(
        ckpt_routing, l_pert, enabled=True, use_reentrant=use_reentrant
    )
    probs_pert.sum().backward()
    assert torch.equal(map_pert, map_ref)
    # Token 0 remains selected for dispatch; token 1 still receives non-trivial aux-loss grad.
    assert l_pert.grad[0, 0, 0].item() > 0.0
    assert l_pert.grad[1, 0, 0].item() > 0.05
    assert get_active_checkpoint_router_replay() is None
