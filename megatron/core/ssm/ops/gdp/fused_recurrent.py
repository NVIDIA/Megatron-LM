# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Forked from `fla/ops/gated_delta_rule/fused_recurrent.py` in flash-linear-attention
# v0.5.1 (https://github.com/fla-org/flash-linear-attention).
#
# Licensed under the MIT license; see the LICENSE file in the repository root.

"""Fused recurrent Gated Delta Rule step, used by the decode path.

Gated Delta Product decode reaches this kernel by folding the `M` Householder
copies into the sequence dimension, so a single decode token becomes an
`M`-length sequence with the query placed on the last copy and the decay on the
first; `compact_output` stores that last copy directly. Under speculative decoding
a step carries `S` draft tokens per request, so the folded sequence is `S * M` long.

Speculative decoding also needs the state *between* draft tokens, because
verification may accept only a prefix of them and the recurrence must roll back
to the last accepted token. `intermediate_states` asks the kernel to snapshot
`b_h` every `steps_per_token` recurrence steps -- once per draft token, after
its `M` Householder updates have all been applied -- which is the direct analog
of the `intermediate_ssm_states` dump in the Mamba2 `selective_state_update`
kernel. The snapshot is taken inside the step loop, so it costs one extra store
per draft token and no re-read of the running state.
"""

import torch

from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

from .common import HAVE_TRITON, HAVE_TRITON_LIBDEVICE, exp, libdevice, softplus, tl, triton


@triton.heuristics(
    {
        'USE_G': lambda args: args['g'] is not None,
        'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
        'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
        'HAS_STATE_INDICES': lambda args: args['state_indices'] is not None,
        'STORE_INTERMEDIATE': lambda args: args['intermediate_states'] is not None,
        'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
        'USE_GATE_IN_KERNEL': lambda args: args['A_log'] is not None,
        'HAS_DT_BIAS': lambda args: args['dt_bias'] is not None,
    }
)
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    state_indices,
    state_slot_stride,
    state_head_stride,
    intermediate_states,
    int_slot_stride,
    int_token_stride,
    int_head_stride,
    cu_seqlens,
    scale,
    T,
    STEPS_PER_TOKEN: tl.constexpr,
    PREFETCH_NEXT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    HAS_STATE_INDICES: tl.constexpr,
    STORE_INTERMEDIATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    COMPACT_OUTPUT: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """Walk one sequence token by token, carrying the `[K, V]` state."""
    if USE_PDL:
        gdc_wait()
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    # Dynamic batching addresses a persistent per-request cache by slot; a
    # padding request carries -1 (see the early exit below). Static batching
    # keeps the dense layout, where request i owns row i.
    if HAS_STATE_INDICES:
        i_s = tl.load(state_indices + i_n).to(tl.int64)
        state_offset = i_s * state_slot_stride + i_hv * state_head_stride
    else:
        i_s = i_n
        state_offset = i_nh * K * V
    # The intermediate buffer is addressed by cache slot, like the state cache
    # and like Mamba2's `intermediate_ssm_states`, so that the rollback kernel
    # can pair the two without knowing this step's batch order.
    # int64 throughout: the buffer carries a full step of drafts for every cache
    # slot, so `slot * int_slot_stride` overflows int32 at production sizes.
    int_offset = i_s.to(tl.int64) * int_slot_stride + i_hv * int_head_stride

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if USE_G:
        p_g = g + bos * HV + i_hv
    if IS_BETA_HEADWISE:
        p_beta = beta + bos * HV + i_hv
    else:
        p_beta = beta + (bos * HV + i_hv) * V + o_v

    if COMPACT_OUTPUT:
        p_o = o + (i_n * (T // STEPS_PER_TOKEN) * HV + i_hv) * V + o_v
    else:
        p_o = o + (bos * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # A padding request writes a zero output and returns before reading its
    # inputs or touching the state cache.
    if HAS_STATE_INDICES:
        if i_s < 0:
            if COMPACT_OUTPUT:
                num_outputs = T // STEPS_PER_TOKEN
            else:
                num_outputs = T
            for _ in tl.range(0, num_outputs):
                tl.store(p_o, tl.zeros([BV], dtype=p_o.dtype.element_ty), mask=mask_v)
                p_o += HV * V
            return

    if USE_GATE_IN_KERNEL:
        b_A = tl.load(A_log + i_hv).to(tl.float32)
        if HAS_DT_BIAS:
            b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + state_offset + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    # The longer folded sequence has draft tokens to overlap with the
    # current recurrence. Keep the original loop for a single decode token.
    if PREFETCH_NEXT:
        b_q = tl.load(p_q, mask=mask_k & (T > 0), other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k & (T > 0), other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v & (T > 0), other=0).to(tl.float32)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=T > 0, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta, mask=mask_v & (T > 0), other=0).to(tl.float32)
        if USE_G:
            b_g = tl.load(p_g, mask=T > 0, other=0).to(tl.float32)

        for i_t in tl.range(0, T):
            # Fetch the next step before this step's reductions. The math below and
            # its operation order remain unchanged; the last iteration uses masked
            # loads so it does not read past the input sequence.
            has_next = i_t + 1 < T
            next_q = tl.load(p_q + H * K, mask=mask_k & has_next, other=0).to(tl.float32)
            next_k = tl.load(p_k + H * K, mask=mask_k & has_next, other=0).to(tl.float32)
            next_v = tl.load(p_v + HV * V, mask=mask_v & has_next, other=0).to(tl.float32)
            if IS_BETA_HEADWISE:
                next_beta = tl.load(p_beta + HV, mask=has_next, other=0).to(tl.float32)
            else:
                next_beta = tl.load(p_beta + HV * V, mask=mask_v & has_next, other=0).to(tl.float32)
            if USE_G:
                next_g = tl.load(p_g + HV, mask=has_next, other=0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)

            if USE_G:
                if USE_GATE_IN_KERNEL:
                    # `g` is the raw gate input; GDN's decay is formed here, through
                    # libdevice, bit for bit the eager gate that GDN prefill forms.
                    if HAS_DT_BIAS:
                        b_g = b_g + b_dt_bias
                    b_g = -libdevice.exp(b_A) * softplus(b_g)
                b_h *= exp(b_g)

            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            if not COMPACT_OUTPUT or (i_t + 1) % STEPS_PER_TOKEN == 0:
                b_o = tl.sum(b_h * b_q[:, None], 0)
                if HAS_STATE_INDICES:
                    # Select, rather than multiply: padded inputs may contain NaN/Inf.
                    b_o = tl.where(i_s >= 0, b_o, 0.0)
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
                p_o += HV * V

            # Snapshot the state once per draft token, on the step that closes that
            # token's group of `STEPS_PER_TOKEN` Householder updates -- so the
            # snapshot is the state a rollback to "this token accepted" must restore.
            if (i_t + 1) % STEPS_PER_TOKEN == 0:
                if STORE_INTERMEDIATE:
                    p_int = (
                        intermediate_states
                        + int_offset
                        + (i_t // STEPS_PER_TOKEN) * int_token_stride
                        + o_k[:, None] * V
                        + o_v[None, :]
                    )
                    tl.store(p_int, b_h.to(p_int.dtype.element_ty), mask=mask_h)
                # A serial decode runs one launch per token and the next launch
                # reloads the state rounded to the cache dtype, so fold the same
                # rounding into the accumulator at each token boundary: snapshots,
                # the final state, and every later token's output then match
                # one-token-at-a-time decode bit for bit.
                if STORE_FINAL_STATE and i_t + 1 < T:
                    b_h = b_h.to(ht.dtype.element_ty).to(tl.float32)

            p_q += H * K
            p_k += H * K
            p_v += HV * V
            if USE_G:
                p_g += HV
            p_beta += HV * (1 if IS_BETA_HEADWISE else V)
            b_q, b_k, b_v, b_beta = next_q, next_k, next_v, next_beta
            if USE_G:
                b_g = next_g
    else:
        for i_t in tl.range(0, T):
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            if IS_BETA_HEADWISE:
                b_beta = tl.load(p_beta).to(tl.float32)
            else:
                b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)

            if USE_G:
                b_g = tl.load(p_g).to(tl.float32)
                if USE_GATE_IN_KERNEL:
                    # `g` is the raw gate input; GDN's decay is formed here, through
                    # libdevice, bit for bit the eager gate that GDN prefill forms.
                    if HAS_DT_BIAS:
                        b_g = b_g + b_dt_bias
                    b_g = -libdevice.exp(b_A) * softplus(b_g)
                b_h *= exp(b_g)

            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            if not COMPACT_OUTPUT or (i_t + 1) % STEPS_PER_TOKEN == 0:
                b_o = tl.sum(b_h * b_q[:, None], 0)
                if HAS_STATE_INDICES:
                    # Zero padding rows in this store, so o needs no masked_fill_ after the launch.
                    # A padding row's recurrence ran over whatever the padded input buffer
                    # held, so its output is overwritten rather than merely left unwritten:
                    # the contract is zero, and a stale inf/NaN would survive a mask.
                    # Select, rather than multiply: padded inputs may contain NaN/Inf.
                    b_o = tl.where(i_s >= 0, b_o, 0.0)
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
                p_o += HV * V

            # Snapshot the state once per draft token, on the step that closes that
            # token's group of `STEPS_PER_TOKEN` Householder updates -- so the
            # snapshot is the state a rollback to "this token accepted" must restore.
            if (i_t + 1) % STEPS_PER_TOKEN == 0:
                if STORE_INTERMEDIATE:
                    p_int = (
                        intermediate_states
                        + int_offset
                        + (i_t // STEPS_PER_TOKEN) * int_token_stride
                        + o_k[:, None] * V
                        + o_v[None, :]
                    )
                    tl.store(p_int, b_h.to(p_int.dtype.element_ty), mask=mask_h)
                # A serial decode runs one launch per token and the next launch
                # reloads the state rounded to the cache dtype, so fold the same
                # rounding into the accumulator at each token boundary: snapshots,
                # the final state, and every later token's output then match
                # one-token-at-a-time decode bit for bit.
                if STORE_FINAL_STATE and i_t + 1 < T:
                    b_h = b_h.to(ht.dtype.element_ty).to(tl.float32)

            p_q += H * K
            p_k += H * K
            p_v += HV * V
            if USE_G:
                p_g += HV
            p_beta += HV * (1 if IS_BETA_HEADWISE else V)

    if STORE_FINAL_STATE:
        p_ht = ht + state_offset + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def fused_recurrent_gated_delta_rule_update(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    intermediate_states: torch.Tensor | None = None,
    steps_per_token: int = 1,
    compact_output: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the recurrent Gated Delta Rule forward pass.

    Args:
        q: Queries `[B, T, H, K]`.
        k: Keys `[B, T, H, K]`.
        v: Values `[B, T, HV, V]`.
        g: Log decays `[B, T, HV]`, or `None`.
        beta: Betas `[B, T, HV]` (head-wise) or `[B, T, HV, V]`.
        scale: Score scale; defaults to `K ** -0.5`.
        initial_state: Starting state `[N, HV, K, V]`, or `None` for zeros.
        output_final_state: Whether to return the final state.
        use_qk_l2norm_in_kernel: Whether to L2-normalize `q` and `k` in-kernel.
        cu_seqlens: Sequence boundaries `[N+1]` for variable-length input.
        state: `[S, HV, K, V]` per-request state cache for dynamic batching,
            read and written in place at `state_indices`. Supersedes
            `initial_state` / `output_final_state`, which gather and scatter a
            dense state instead.
        state_indices: `[N]` cache slot per sequence; `-1` marks a padding
            request, whose output is zeroed and whose state is untouched.
        intermediate_states: `[S, T // steps_per_token, HV, K, V]` buffer for
            speculative decoding, written at the same cache slots as `state`:
            entry `[slot, i]` receives the state after draft token `i`, so
            verification can roll the recurrence back to any accepted prefix.
            Padding requests write nothing. `None` disables the snapshots.
        steps_per_token: Recurrence steps that make up one draft token, i.e. the
            Householder count `M` folded into the sequence dimension. Used for
            snapshot placement and compact output placement.
        compact_output: Store only the last recurrence output for each token.
            Requires fixed-length input and a whole number of steps per token.
        A_log: `[HV]` log decay rates. When given, `g` is the raw gate input and
            the kernel forms the decay `-exp(A_log) * softplus(g + dt_bias)` in
            fp32, bit for bit as torch computes it from the same inputs.
        dt_bias: `[HV]` gate bias, used only together with `A_log`.
        use_beta_sigmoid_in_kernel: Whether `beta` is a logit to be passed
            through a sigmoid in-kernel.

    Returns `(o, final_state)` with `o` shaped like `v`, or with its time
    dimension divided by `steps_per_token` when `compact_output` is true.
    When `state` is given, `final_state` is that same cache tensor, updated in place.
    """
    assert HAVE_TRITON, "fused_recurrent_gated_delta_rule_update requires Triton"
    assert dt_bias is None or A_log is not None, "dt_bias requires A_log"
    assert A_log is None or HAVE_TRITON_LIBDEVICE, (
        "the in-kernel gate (A_log) needs `triton.language.extra.libdevice`, which requires "
        f"Triton >= 3.0; found {getattr(triton, '__version__', 'unknown')}"
    )
    # The kernel indexes with raw pointer arithmetic and would read garbage from
    # a strided input, so force every tensor argument contiguous.
    q, k, v, beta = q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous()
    if g is not None:
        g = g.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()

    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    BV = min(8, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)
    if scale is None:
        scale = K**-0.5

    # Slot indices without a cache to index would leave the slot/head strides at
    # zero below, aliasing every request onto slot 0 while the padding mask still
    # runs -- wrong results behind well-formed output. The reverse is fine:
    # `state` with no indices is the static-batching identity mapping.
    assert (
        state_indices is None or state is not None
    ), "state_indices requires the state cache it indexes into"
    # Checked before the launch, which updates the shared state cache in place.
    if state_indices is not None:
        assert cu_seqlens is None, "state_indices with cu_seqlens is not supported yet"

    if compact_output:
        assert cu_seqlens is None, "compact_output requires fixed-length input"
        assert (
            steps_per_token >= 1 and T % steps_per_token == 0
        ), "compact_output requires a whole number of steps per token"
        o = torch.empty((B, T // steps_per_token, HV, V), device=v.device, dtype=v.dtype)
    else:
        o = torch.empty_like(v)
    if state is not None:
        assert state.shape[1:] == (HV, K, V), (
            f"state is expected to have shape [num_slots, {HV}, {K}, {V}], "
            f"got {tuple(state.shape)}"
        )
        assert (
            state.stride(3) == 1 and state.stride(2) == V
        ), "the last two dimensions of the state cache must be contiguous"
        # One cache, read at the top of the step and written at the bottom.
        initial_state = final_state = state
        if intermediate_states is not None:
            assert steps_per_token >= 1, f"steps_per_token must be positive, got {steps_per_token}"
            assert T % steps_per_token == 0, (
                f"the folded sequence length {T} is not a whole number of draft tokens at "
                f"{steps_per_token} steps per token"
            )
            num_draft_tokens = T // steps_per_token
            assert intermediate_states.shape[1:] == (num_draft_tokens, HV, K, V), (
                f"intermediate_states is expected to have shape "
                f"[num_slots, {num_draft_tokens}, {HV}, {K}, {V}], "
                f"got {tuple(intermediate_states.shape)}"
            )
            assert intermediate_states.shape[0] == state.shape[0], (
                "intermediate_states must have one row per state cache slot: "
                f"{intermediate_states.shape[0]} vs {state.shape[0]}"
            )
            # The kernel addresses the trailing (K, V) block with a single flat
            # offset, matching how it addresses the state cache.
            assert (
                intermediate_states.stride(4) == 1 and intermediate_states.stride(3) == V
            ), "the last two dimensions of intermediate_states must be contiguous"
    else:
        assert (
            intermediate_states is None
        ), "intermediate_states requires the slot-indexed state cache it shadows"
        final_state = q.new_empty(N, HV, K, V, dtype=torch.float32) if output_final_state else None

    fused_recurrent_gated_delta_rule_fwd_kernel[(NV, N * HV)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        h0=initial_state,
        ht=final_state,
        state_indices=state_indices,
        state_slot_stride=state.stride(0) if state is not None else 0,
        state_head_stride=state.stride(1) if state is not None else 0,
        intermediate_states=intermediate_states,
        int_slot_stride=intermediate_states.stride(0) if intermediate_states is not None else 0,
        int_token_stride=intermediate_states.stride(1) if intermediate_states is not None else 0,
        int_head_stride=intermediate_states.stride(2) if intermediate_states is not None else 0,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        STEPS_PER_TOKEN=steps_per_token,
        PREFETCH_NEXT=T > steps_per_token,
        COMPACT_OUTPUT=compact_output,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_BETA_HEADWISE=beta.ndim != v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        num_warps=1,
        num_stages=3,
        **pdl_kwargs(),
    )
    return o, final_state
