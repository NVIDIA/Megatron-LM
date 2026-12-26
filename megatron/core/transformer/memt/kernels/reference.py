# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""PyTorch reference implementation of MemT-1.0-Pro GDN2 / stable_gdn2 recurrence.

For one head with head dimension ``d`` and per-token operands:

- ``k_t``: L2-normalized key (or symmetrized ``r_t * k_t`` for ``stable_gdn2``) ``[d]``
- ``u_t``: gated value ``w_t * v_t`` ``[d]``
- ``b_t``: channel-wise erase gate in ``(0, 1)`` (or unit ``1`` for ``stable_gdn2``) ``[d]``
- ``g_t``: per-channel log-decay ``<= 0`` ``[d]``

the recurrent state ``M_t`` in ``R^{d x d}`` evolves as::

    M_t = (I - k_t (b_t * k_t)^T) diag(exp(g_t)) M_{t-1} + k_t u_t^T

Under forward/commit separation, every token in chunk ``c`` reads from the snapshot frozen
at the start of chunk ``c``: ``r_t = scale * q_t^T M_{start(c)}``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def l2_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Normalize ``x`` to unit L2 norm along the last dimension."""
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(eps)


def prepare_stable_gdn2_qk(
    q: Tensor, k: Tensor, erase_factor: Tensor, *, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Normalize raw Q/K in FP32 and form the symmetrized ``stable_gdn2`` key ``r * k_norm``.

    Args:
        q: Raw queries ``[..., d]``.
        k: Raw keys ``[..., d]``.
        erase_factor: Per-channel multiplier ``r`` (``sqrt(b)`` or ``b``), matching ``k.shape``.
        eps: Clamp denominator for L2 normalization.

    Returns:
        Tuple ``(q_norm, k_sym)`` in the original input dtype.
    """
    q_work = q.float() if q.dtype in (torch.float16, torch.bfloat16) else q
    k_work = k.float() if k.dtype in (torch.float16, torch.bfloat16) else k
    q_norm = l2_normalize(q_work, eps=eps).to(q.dtype)
    k_norm = l2_normalize(k_work, eps=eps).to(k.dtype)
    return q_norm, k_norm * erase_factor.to(k.dtype)


def gdn2_sequential_step(m0: Tensor, k: Tensor, u: Tensor, b: Tensor | None, g: Tensor) -> Tensor:
    """Literal per-token GDN2 recurrence oracle.

    Args:
        m0: Entry state ``[..., d, d]``.
        k: Keys ``[..., L, d]``.
        u: Gated values ``[..., L, d]``.
        b: Erase gates ``[..., L, d]`` or ``None`` for unit erase (``stable_gdn2``).
        g: Per-channel log decays ``[..., L, d]``.

    Returns:
        Final state ``M_L`` of shape ``[..., d, d]``.
    """
    m = m0.float().clone()
    kf = k.float()
    uf = u.float()
    gf = g.float()
    bf = None if b is None else b.float()
    length = kf.shape[-2]
    for t in range(length):
        kt = kf[..., t, :]
        decayed = m * torch.exp(gf[..., t, :]).unsqueeze(-1)
        ak = kt if bf is None else bf[..., t, :] * kt
        erase = torch.einsum("...i,...ij->...j", ak, decayed)
        m = decayed + kt.unsqueeze(-1) * (uf[..., t, :] - erase).unsqueeze(-2)
    return m


def _wy_subchunk_step(m0: Tensor, k: Tensor, u: Tensor, b: Tensor | None, g: Tensor) -> Tensor:
    """Apply one WY sub-chunk of ``C`` tokens in FP32."""
    kf = k.float()
    uf = u.float()
    gf = g.float()
    bf = None if b is None else b.float()
    m0f = m0.float()

    gamma = torch.cumsum(gf, dim=-2)
    k_tilde = kf * torch.exp(-gamma)
    a_tilde = (kf if bf is None else kf * bf) * torch.exp(gamma)
    length = kf.shape[-2]
    eye = torch.eye(length, dtype=torch.float32, device=kf.device)
    upper = torch.triu(torch.matmul(k_tilde, a_tilde.transpose(-1, -2)), diagonal=1)
    t_mat = torch.linalg.solve_triangular(eye + upper, eye, upper=True)
    w_mat = torch.matmul(t_mat, k_tilde)

    an = torch.matmul(a_tilde, m0f)
    n_c = m0f - torch.matmul(w_mat.transpose(-1, -2), an - uf)
    return n_c * torch.exp(gamma[..., -1, :]).unsqueeze(-1)


def gdn2_wy_transition(
    m0: Tensor, k: Tensor, u: Tensor, b: Tensor | None, g: Tensor, *, sub_chunk_size: int = 64
) -> Tensor:
    """Apply the chunked WY GDN2 transition over ``L`` tokens.

    Args:
        m0: Initial state ``[..., d, d]``.
        k: Keys ``[..., L, d]``.
        u: Gated values ``[..., L, d]``.
        b: Erase gates ``[..., L, d]`` or ``None`` for unit erase.
        g: Per-channel log decays ``[..., L, d]``.
        sub_chunk_size: Number of tokens per WY block.

    Returns:
        Updated FP32 state ``M_L`` of shape ``[..., d, d]``.
    """
    length = k.shape[-2]
    m = m0.float()
    for start in range(0, length, sub_chunk_size):
        end = min(start + sub_chunk_size, length)
        sl = slice(start, end)
        b_sl = None if b is None else b[..., sl, :]
        m = _wy_subchunk_step(m, k[..., sl, :], u[..., sl, :], b_sl, g[..., sl, :])
    return m


def gdn2_chunk_states_reference(
    k: Tensor,
    u: Tensor,
    b: Tensor | None,
    g: Tensor,
    m0: Tensor,
    chunk_size: int,
    sub_chunk_size: int = 64,
) -> Tensor:
    """Compute post-chunk states at every ``chunk_size`` boundary along a contiguous sequence.

    Args:
        k: Keys ``[..., L, d]``.
        u: Gated values ``[..., L, d]``.
        b: Erase gates ``[..., L, d]`` or ``None`` for unit erase.
        g: Per-channel log decays ``[..., L, d]``.
        m0: Initial state ``[..., d, d]``.
        chunk_size: Tokens per committed chunk (final chunk may be shorter).
        sub_chunk_size: Internal WY sub-chunk size.

    Returns:
        FP32 tensor of shape ``[..., n_chunks, d, d]`` containing the state after each chunk.
    """
    length = k.shape[-2]
    n_chunks = (length + chunk_size - 1) // chunk_size
    outputs: list[Tensor] = []
    m = m0.float()
    for chunk_idx in range(n_chunks):
        sl = slice(chunk_idx * chunk_size, min((chunk_idx + 1) * chunk_size, length))
        b_sl = None if b is None else b[..., sl, :]
        m = gdn2_wy_transition(
            m, k[..., sl, :], u[..., sl, :], b_sl, g[..., sl, :], sub_chunk_size=sub_chunk_size
        )
        outputs.append(m)
    return torch.stack(outputs, dim=-3)


def memt_memory_scan_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    b: Tensor | None,
    w: Tensor,
    *,
    sample_offsets: Tensor,
    turn_offsets: Tensor,
    commit_mask: Tensor,
    scale: float,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    sub_chunk_size: int = 64,
) -> tuple[Tensor, Tensor | None]:
    """Reference packed/THD MemT memory scan with forward/commit separation.

    Supports both MHA (``Hq == Hkv``) and GQA (``Hq % Hkv == 0``). For each sample and each
    chunk ``[ts, te)``, tokens read from the snapshot frozen at ``ts`` and then commit their
    writes to the sample's state if ``commit_mask[c]`` is ``True``.

    Args:
        q: Queries ``[1, T, Hq, D]`` (already L2-normalized).
        k: Keys ``[1, T, Hkv, D]`` (already L2-normalized; scaled by ``r`` for ``stable_gdn2``).
        v: Values ``[1, T, Hkv, D]``.
        g: Per-channel log decays ``[1, T, Hkv, D]``.
        b: Erase gates ``[1, T, Hkv, D]`` or ``None`` for unit erase (``stable_gdn2``).
        w: Write gates ``[1, T, Hkv, D]``.
        sample_offsets: 1-D cumulative sample boundaries ``[0, ..., T]``.
        turn_offsets: 1-D cumulative chunk boundaries ``[0, ..., T]``.
        commit_mask: 1-D boolean tensor of length ``len(turn_offsets) - 1``.
        scale: Query read scaling factor (typically ``D ** -0.5``).
        initial_state: Optional FP32 initial states ``[num_samples, Hkv, D, D]``.
        output_final_state: If ``True``, also return final FP32 states ``[num_samples, Hkv, D, D]``.
        sub_chunk_size: Internal WY sub-chunk size.

    Returns:
        Tuple ``(readout, final_state)`` where ``readout`` has shape ``[1, T, Hq, D]`` in
        ``v.dtype`` and ``final_state`` is ``[num_samples, Hkv, D, D]`` (FP32) or ``None``.
    """
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError(f"Expected packed [1, T, H, D] query tensor, got {tuple(q.shape)}.")
    _, total_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must divide num_q_heads ({num_q_heads}).")
    groups = num_q_heads // num_kv_heads

    samples = [int(x) for x in sample_offsets.detach().cpu().tolist()]
    turns = [int(x) for x in turn_offsets.detach().cpu().tolist()]
    commits = [bool(x) for x in commit_mask.detach().cpu().tolist()]
    num_samples = len(samples) - 1

    if samples[0] != 0 or samples[-1] != total_tokens:
        raise ValueError(
            f"sample_offsets endpoints ({samples[0]}, {samples[-1]}) do not match T={total_tokens}."
        )
    if turns[0] != 0 or turns[-1] != total_tokens:
        raise ValueError(
            f"turn_offsets endpoints ({turns[0]}, {turns[-1]}) do not match T={total_tokens}."
        )

    # Transpose to [H, T, D] for efficient per-head batched matmuls.
    q_h = q[0].transpose(0, 1).float()  # [Hq, T, D]
    k_h = k[0].transpose(0, 1).float()  # [Hkv, T, D]
    u_h = (w[0].float() * v[0].float()).transpose(0, 1)  # [Hkv, T, D]
    g_h = g[0].transpose(0, 1).float()  # [Hkv, T, D]
    b_h = None if b is None else b[0].transpose(0, 1).float()

    read_segments: list[Tensor] = []
    final_states: list[Tensor] = []

    turn_idx = 0
    num_turns = len(turns) - 1
    for sample_idx in range(num_samples):
        s_start, s_end = samples[sample_idx], samples[sample_idx + 1]
        if initial_state is not None:
            state = initial_state[sample_idx].float()
        else:
            state = q_h.new_zeros(num_kv_heads, head_dim, head_dim)

        while turn_idx < num_turns and turns[turn_idx] < s_end:
            t_start, t_end = turns[turn_idx], turns[turn_idx + 1]
            if t_start < s_start or t_end > s_end:
                raise ValueError(
                    f"Turn [{t_start}, {t_end}) crosses sample boundary [{s_start}, {s_end})."
                )
            # Read snapshot frozen at chunk start (GQA-aware: reshape [Hkv, groups, L, D]).
            q_chunk = q_h[:, t_start:t_end, :]  # [Hq, L, D]
            if groups == 1:
                r_chunk = torch.matmul(q_chunk, state) * scale
            else:
                q_grouped = q_chunk.view(num_kv_heads, groups, t_end - t_start, head_dim)
                r_chunk = (
                    torch.matmul(q_grouped, state.unsqueeze(1)).reshape(
                        num_q_heads, t_end - t_start, head_dim
                    )
                    * scale
                )
            read_segments.append(r_chunk.transpose(0, 1).to(v.dtype))  # [L, Hq, D]

            # Commit chunk writes if requested and either future turns or final state need it.
            has_more_turns_in_sample = (turn_idx + 1) < num_turns and turns[turn_idx + 1] < s_end
            if commits[turn_idx] and (has_more_turns_in_sample or output_final_state):
                b_chunk = None if b_h is None else b_h[:, t_start:t_end, :]
                state = gdn2_wy_transition(
                    state,
                    k_h[:, t_start:t_end, :],
                    u_h[:, t_start:t_end, :],
                    b_chunk,
                    g_h[:, t_start:t_end, :],
                    sub_chunk_size=sub_chunk_size,
                )
            turn_idx += 1

        if output_final_state:
            final_states.append(state)

    readout = torch.cat(read_segments, dim=0).unsqueeze(0)  # [1, T, Hq, D]
    final_state_tensor = torch.stack(final_states, dim=0) if output_final_state else None
    return readout, final_state_tensor
