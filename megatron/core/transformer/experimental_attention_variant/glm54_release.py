# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Eager reference arithmetic for the GLM-5.4 BF16 text release.

This module has no dependencies on model-parallel initialization or fused kernels.
Public tensors use [batch, sequence, ...]. The production adapter handles SBHD,
THD and per-visit state. The release's selector is discrete. Training optionally
adds MCore's sparse distillation objective on the first producing visit.
"""

import torch
import torch.nn.functional as F

_HF_TO_MCORE = {
    "q_a_proj.weight": "linear_q_down_proj.weight",
    "q_a_layernorm.weight": "q_layernorm.weight",
    "q_b_proj.weight": "linear_q_up_proj.weight",
    "kv_a_proj_with_mqa.weight": "linear_kv_down_proj.weight",
    "kv_a_layernorm.weight": "kv_layernorm.weight",
    "kv_b_proj.weight": "linear_kv_up_proj.weight",
    "o_proj.weight": "linear_proj.weight",
    "indexer.wq_b.weight": "core_attention.indexer.linear_wq_b.weight",
    "indexer.wk.weight": "core_attention.indexer.linear_wk.weight",
    "indexer.k_norm.weight": "core_attention.indexer.k_norm.weight",
    "indexer.k_norm.bias": "core_attention.indexer.k_norm.bias",
    "indexer.weights_proj.weight": "core_attention.indexer.linear_weights_proj.weight",
}


def from_hf_weights(weights):
    """Rename one attention module's parameters without copying or permuting rows."""
    out = {}
    for name, value in weights.items():
        key = name.removeprefix("self_attn.")
        mapped = _HF_TO_MCORE.get(key, key)
        if mapped in out:
            raise ValueError(f"Duplicate release attention tensor {mapped}")
        out[mapped] = value
    return out


def rms_norm(x, weight, eps=1e-5):
    """Round normalized latents to model precision before multiplying by gamma."""
    xf = x.float()
    return weight * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def text_rope(position_ids, width=64, base=8_000_000, dtype=torch.bfloat16):
    """The three text axes coincide. Preserve the release's FP32 frequency order."""
    # The release builds the frequency buffer on the host, then copies it to
    # the activation device. CUDA pow can differ by an ulp before BF16 rounding.
    inv = 1.0 / (base ** (torch.arange(0, width, 2, device="cpu", dtype=torch.float32) / width))
    inv = inv.to(device=position_ids.device)
    phase = position_ids.float().unsqueeze(-1) * inv
    return tuple(torch.cat((v, v), dim=-1).to(dtype) for v in (phase.cos(), phase.sin()))


def rotary(x, cos, sin):
    """Interleaved pairs in, all real components followed by all imaginary ones out."""
    half = x.size(-1) // 2
    if x.ndim != 4 or x.size(-1) != 2 * half or cos.shape != sin.shape or cos.size(-1) != 2 * half:
        raise ValueError("Expected [B,S,H,2R] values and matching [B,S,2R] RoPE tables")
    c = cos[..., :half].unsqueeze(-2)
    s = sin[..., :half].unsqueeze(-2)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.cat((even * c - odd * s, odd * c + even * s), dim=-1)


def normalized_hadamard(x):
    """Apply the orthonormal Walsh-Hadamard transform in ascending butterfly order."""
    n = x.size(-1)
    if n < 1 or n & (n - 1):
        raise ValueError("Hadamard requires a power-of-two width")
    a = x.float()
    for level in range(n.bit_length() - 1):
        stride = 1 << level
        left, right = a.unflatten(-1, (-1, 2, stride)).unbind(-2)
        a = torch.stack((left + right, left - right), dim=-2).flatten(-3)
    return (a * (n**-0.5)).to(x.dtype)


def indexer_inputs(
    x,
    qr,
    wq_b,
    wk,
    k_norm_weight,
    k_norm_bias,
    weights_proj,
    cos,
    sin,
    *,
    num_heads=32,
    rope_dim=64,
):
    """Project the indexer, apply RoPE to the leading slice, and rotate all channels."""
    dim = wk.size(0)
    with torch.autocast(x.device.type, enabled=False):
        q = F.linear(qr, wq_b).unflatten(-1, (num_heads, dim))
        k = F.linear(x, wk)
        k = (
            F.layer_norm(k.float(), (dim,), k_norm_weight.float(), k_norm_bias.float(), eps=1e-6)
            .to(k.dtype)
            .unsqueeze(-2)
        )

        def transform(t):
            rotated = rotary(t[..., :rope_dim], cos, sin)
            return normalized_hadamard(torch.cat((rotated, t[..., rope_dim:]), dim=-1))

        weights = F.linear(x.float(), weights_proj.float()) * (num_heads**-0.5)
        return transform(q), transform(k).squeeze(-2), weights


def indexer_scores(q, k, w, mask=None):
    """FP32 QK, scale, ReLU, then a signed head reduction with the FP32 projection."""
    with torch.autocast(q.device.type, enabled=False):
        dots = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
        each = F.relu(dots * (q.size(-1) ** -0.5))
        scores = torch.matmul(w.float().unsqueeze(-2), each).squeeze(-2)
        return scores if mask is None else scores + mask


def sparse_kl(
    index_scores, teacher_probs, support, *, coefficient=1.0, calculate_per_token_loss=False
):
    """KL(teacher || student) over selected causal keys, ignoring wholly invalid rows."""
    valid = support.any(-1, keepdim=True)
    teacher = teacher_probs.detach().float().sum(dim=1).masked_fill(~support, 0.0)
    target = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-10)
    selected = index_scores.masked_fill(~support, -torch.inf).masked_fill(~valid, 0.0)
    logp = selected.log_softmax(-1).masked_fill(~support, 0.0)
    total = (target * (target.clamp_min(1e-10).log() - logp)).sum()
    if not calculate_per_token_loss:
        total = total / valid.sum().clamp_min(1)
    return coefficient * total


def _expand(kv, projection, heads, nope):
    latent, rope = kv
    values = F.linear(latent, projection).view(latent.size(0), latent.size(2), heads, -1)
    key, value = values.transpose(1, 2).split((nope, values.size(-1) - nope), dim=-1)
    return torch.cat((key, rope.expand(-1, heads, -1, -1)), dim=-1), value


def release_attention(
    x,
    weights,
    cos,
    sin,
    *,
    attention_mask=None,
    topk_indices=None,
    prefix=None,
    window_mask=None,
    num_heads=64,
    index_heads=32,
    topk=2048,
    window=128,
    eps=1e-5,
    indexer_loss_coeff=0.0,
    calculate_per_token_loss=False,
):
    """Compute expanded attention. Pass both first-visit kv and topk to the next visit.

    Masks are additive [B,1,S,S]. Input names are relative to the attention
    module. KV contains the normalized latent and the rotated shared key.
    """
    if x.ndim != 3 or topk < 1 or window < 1:
        raise ValueError("Expected [B,S,D] text with positive top-k and window")
    if prefix is not None and topk_indices is None:
        raise ValueError("A recurrent read needs the original layer's selection")
    b, n, _ = x.shape
    w = from_hf_weights(weights)
    m = torch.finfo(x.dtype).min
    rows = torch.arange(n, device=x.device)
    distance = rows[:, None] - rows[None, :]
    if attention_mask is None:
        attention_mask = x.new_zeros((b, 1, n, n)).masked_fill(distance < 0, m)
    elif attention_mask.ndim == 3:
        attention_mask = attention_mask.unsqueeze(1)
    if (
        attention_mask.ndim != 4
        or attention_mask.size(1) != 1
        or not attention_mask.is_floating_point()
    ):
        raise ValueError("Expected an additive [B,1,S,S] mask")
    allowed = attention_mask[:, 0] > m
    with torch.autocast(x.device.type, enabled=False):
        q_resid = rms_norm(
            F.linear(x, w["linear_q_down_proj.weight"]), w["q_layernorm.weight"], eps
        )
        q = F.linear(q_resid, w["linear_q_up_proj.weight"]).view(b, n, num_heads, -1)
        rope_dim = cos.size(-1)
        nope = q.size(-1) - rope_dim
        query = torch.cat((q[..., :nope], rotary(q[..., nope:], cos, sin)), dim=-1).transpose(1, 2)
        down = F.linear(x, w["linear_kv_down_proj.weight"])
        kv = (
            rms_norm(down[..., :-rope_dim], w["kv_layernorm.weight"], eps).unsqueeze(1),
            rotary(down[..., -rope_dim:].unsqueeze(2), cos, sin).transpose(1, 2),
        )
        key, value = _expand(kv, w["linear_kv_up_proj.weight"], num_heads, nope)
        scores = None
        if topk_indices is None:
            # As in MCore, the optional student loss trains only indexer parameters.
            with torch.set_grad_enabled(torch.is_grad_enabled() and indexer_loss_coeff > 0):
                idx = "core_attention.indexer."
                iq, ik, iw = indexer_inputs(
                    x.detach(),
                    q_resid.detach(),
                    w[idx + "linear_wq_b.weight"],
                    w[idx + "linear_wk.weight"],
                    w[idx + "k_norm.weight"],
                    w[idx + "k_norm.bias"],
                    w[idx + "linear_weights_proj.weight"],
                    cos,
                    sin,
                    num_heads=index_heads,
                    rope_dim=rope_dim,
                )
                scores = indexer_scores(iq, ik, iw, attention_mask[:, 0])
                topk_indices = scores.detach().topk(min(topk, n), dim=-1).indices.int()
        if topk_indices.shape[:2] != (b, n) or topk_indices.ndim != 3:
            raise ValueError("Expected one vector of selected keys per query")
        support = torch.zeros((b, n, n), device=x.device, dtype=torch.bool)
        support.scatter_(-1, topk_indices.long(), True)
        support = support & allowed
        mask = attention_mask.masked_fill(~support.unsqueeze(1), m)
        valid = support.any(-1)
        if prefix is not None:
            prior_k, prior_v = _expand(prefix, w["linear_kv_up_proj.weight"], num_heads, nope)
            key = torch.cat((prior_k, key), dim=-2)
            value = torch.cat((prior_v, value), dim=-2)
            if window_mask is None:
                window_mask = attention_mask.masked_fill((distance < 0) | (distance >= window), m)
            elif window_mask.ndim == 3:
                window_mask = window_mask.unsqueeze(1)
            mask = torch.cat((mask, window_mask), dim=-1)
            valid = valid | (window_mask[:, 0] > m).any(-1)
        logits = torch.matmul(query, key.transpose(-1, -2)) * (query.size(-1) ** -0.5)
        masked = (logits + mask).masked_fill(~valid[:, None, :, None], 0)
        teacher = masked.softmax(-1, dtype=torch.float32).masked_fill(~valid[:, None, :, None], 0)
        probs = teacher.to(query.dtype)
        attention = torch.matmul(probs, value).transpose(1, 2).contiguous().reshape(b, n, -1)
        output = F.linear(attention, w["linear_proj.weight"])
        kl = None
        if scores is not None and indexer_loss_coeff > 0:
            # The release has no training loss. Match MCore's reference sparse KL,
            # whose detached teacher uses FP32 QK rather than the BF16 model logits.
            with torch.no_grad():
                target = query.float().matmul(key.float().transpose(-1, -2))
                target = target * (query.size(-1) ** -0.5) + attention_mask.float()
                target.masked_fill_(~support[:, None], -torch.inf)
                target.masked_fill_(~valid[:, None, :, None], 0)
                target = target.softmax(-1)
            kl = sparse_kl(
                scores,
                target,
                support,
                coefficient=indexer_loss_coeff,
                calculate_per_token_loss=calculate_per_token_loss,
            )
    return dict(output=output, probs=probs, topk=topk_indices, kv=kv, index_scores=scores, kl=kl)


def text_geometry(x, packed=None, position_ids=None, attention_mask=None, padding_mask=None):
    """Return text positions and the additive causal mask for SBHD or packed THD.

    The input is batch major. MCore boolean attention and padding masks mark
    invalid positions with True. THD uses the padded starts and the real lengths.
    """
    b, n, _ = x.shape
    tokens = torch.arange(n, device=x.device)
    positions = tokens.expand(b, -1)
    allowed = (tokens[:, None] >= tokens[None, :]).expand(b, n, n)
    valid = torch.ones_like(positions, dtype=torch.bool)
    if packed is not None:
        if packed.qkv_format != "thd" or b != 1:
            raise ValueError("Packed release attention requires a singleton THD batch")
        cu = packed.cu_seqlens_q
        padded = getattr(packed, "cu_seqlens_q_padded", None)
        padded = cu if padded is None else padded
        if cu.ndim != 1 or cu.numel() < 2 or padded.shape != cu.shape:
            raise ValueError("Invalid THD query boundaries")
        lengths = cu.diff()
        if (
            padded[0] != 0
            or padded[-1] != n
            or cu[0] != 0
            or (lengths < 0).any()
            or (padded.diff() < lengths).any()
        ):
            raise ValueError("THD boundaries must cover the local sequence including padding")
        doc = torch.searchsorted(padded[1:], tokens, right=True)
        positions = (tokens - padded[doc]).unsqueeze(0)
        valid = positions < lengths[doc]
        real = getattr(packed, "real_token_mask_q", None)
        if real is not None:
            valid = valid & real.reshape(1, n).bool()
        allowed = allowed & (doc[:, None] == doc[None, :])
    if position_ids is not None:
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.ndim != 2 or position_ids.shape[1] != n:
            raise ValueError("Expected text-only position IDs of shape [B,S]")
        positions = position_ids.expand(b, n)
    if padding_mask is not None:
        valid = valid & ~padding_mask.reshape(b, n).bool()
    allowed = allowed & valid[:, :, None] & valid[:, None, :]
    additive = x.new_zeros((b, 1, n, n))
    if attention_mask is not None:
        if attention_mask.ndim == 2 and attention_mask.shape == (b, n):
            blocked = attention_mask[:, None, None, :]
        elif attention_mask.ndim == 3:
            blocked = attention_mask.unsqueeze(1)
        else:
            blocked = attention_mask
        if blocked.dtype == torch.bool:
            allowed = allowed & ~blocked.expand_as(additive)[:, 0]
        elif blocked.is_floating_point():
            additive = additive + blocked.to(x.dtype)
        else:
            raise ValueError("Expected a boolean exclusion mask or floating point attention bias")
    return positions, additive.masked_fill(~allowed[:, None], torch.finfo(x.dtype).min)


def mcore_weights(module):
    """Read an MCore attention module in its native layout, retaining autograd edges."""
    weights = dict(module.named_parameters())
    if "linear_kv_up_proj.weight" not in weights:
        key, value = module._get_kv_up_weights()
        weights["linear_kv_up_proj.weight"] = torch.cat((key, value), dim=1).flatten(0, 1)
    return weights
