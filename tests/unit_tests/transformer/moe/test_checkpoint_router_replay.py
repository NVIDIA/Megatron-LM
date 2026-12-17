# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointError, checkpoint

from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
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
