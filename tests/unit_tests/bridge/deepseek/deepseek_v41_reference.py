# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The forward pass below is a port of DeepSeek's reference implementation of DeepSeek-V4.1,
# without its activation quantization and incremental-decoding caches:
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py
# Source license: MIT (Copyright (c) 2023 DeepSeek).

"""Reference forward pass of DeepSeek-V4.1 over tensors named as in the released checkpoint.

``config`` is any object with the fields of ``DeepSeekV41TransformerConfig``; layer lists count
physical layers, so the attention layer of block ``i`` is layer ``2 * i``. The functions work
on batch-major tensors and read weights from a ``{released name: tensor}`` dict.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash


def depth(config: Any) -> int:
    """Number of released blocks."""
    return config.num_layers // 2


def engram_blocks(config: Any) -> list[int]:
    """Released blocks that carry an Engram."""
    return [layer // 2 for layer in config.engram_layers or []]


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    x = x.float()
    return weight.float() * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def rope_frequencies(config: Any, ratio: int, seq_len: int) -> Tensor:
    dim = config.qk_pos_emb_head_dim
    base = config.csa_compress_rotary_base if ratio else config.attention_rotary_base
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if ratio:
        original = config.original_max_position_embeddings

        def corrected_dim(rotations):
            return dim * np.log(original / (rotations * 2 * np.pi)) / (2 * np.log(base))

        low = max(int(np.floor(corrected_dim(config.beta_fast))), 0)
        high = min(int(np.ceil(corrected_dim(config.beta_slow))), dim - 1)
        ramp = (torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)
        smooth = 1 - ramp.clamp(0, 1)
        freqs = freqs / config.rotary_scaling_factor * (1 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seq_len).float(), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def rotate(x: Tensor, freqs: Tensor, rope_dim: int, inverse: bool = False) -> Tensor:
    x = x.clone()
    tail = torch.view_as_complex(x[..., -rope_dim:].float().unflatten(-1, (-1, 2)).contiguous())
    freqs = (freqs.conj() if inverse else freqs).to(x.device)
    half = rope_dim // 2
    freqs = freqs.view(1, x.size(1), half) if x.ndim == 3 else freqs.view(1, x.size(1), 1, half)
    x[..., -rope_dim:] = torch.view_as_real(tail * freqs).flatten(-2).to(x.dtype)
    return x


def sparse_attention(
    query: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, scale: float
) -> Tensor:
    """Dense masked softmax over all rows instead of a gather of the selected ones."""
    batch, seq_len, heads, _ = query.shape
    rows = kv.size(1)
    mask = torch.zeros(batch, seq_len, rows + 1, dtype=torch.bool, device=query.device)
    mask.scatter_(2, torch.where(indices < 0, rows, indices), True)
    logits = torch.einsum("bshd,bnd->bshn", query.float(), kv.float()) * scale
    logits = logits.masked_fill(~mask[..., :rows].unsqueeze(2), -torch.inf)
    sink = sink.float().view(1, 1, heads, 1).expand(batch, seq_len, heads, 1)
    probs = torch.cat([logits, sink], dim=-1).softmax(dim=-1)[..., :rows]
    return torch.einsum("bshn,bnd->bshd", probs, kv.float())


def candidate_blocks(
    logits: Tensor, compress_lens: Tensor, topk_blocks: int, block_size: int
) -> Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    # Ties go to the lowest index: the release leaves them to torch.topk, which is backend-defined.
    order = scores.argsort(dim=-1, descending=True, stable=True)[
        ..., : min(topk_blocks, num_blocks)
    ]
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, order, scores.gather(-1, order) > -torch.inf
    )
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def attention(sd: dict, prefix: str, config: Any, block: int, x: Tensor, shared: dict) -> Tensor:
    """One attention sublayer; ``shared`` carries what the layers hand down the stack."""
    batch, seq_len, _ = x.shape
    eps = config.layernorm_epsilon
    heads, head_dim, rope = (
        config.num_attention_heads,
        config.v_head_dim,
        config.qk_pos_emb_head_dim,
    )
    kv_sources = [layer // 2 for layer in config.csa2_kv_source_layers or []]
    index_sources = [layer // 2 for layer in config.csa2_index_source_layers or []]
    candidate_source = config.csa2_candidate_source_layer
    candidate_source = -1 if candidate_source is None else candidate_source // 2
    ratio = config.csa_compress_ratios[2 * block]
    freqs = rope_frequencies(config, ratio, seq_len)
    x = x.float()

    qr = rms_norm(x @ sd[prefix + "wq_a.weight"].float().T, sd[prefix + "q_norm.weight"], eps)
    q = (qr @ sd[prefix + "wq_b.weight"].float().T).unflatten(-1, (heads, head_dim))
    q = rotate(q, freqs, rope)
    kv = rms_norm(x @ sd[prefix + "wkv.weight"].float().T, sd[prefix + "kv_norm.weight"], eps)
    kv = rotate(kv, freqs, rope)
    end = torch.arange(seq_len, device=x.device).unsqueeze(1)
    window = config.csa_window_size
    idxs = (end - window + 1).clamp(0) + torch.arange(min(seq_len, window), device=x.device)
    idxs = torch.where(idxs > end, -1, idxs).unsqueeze(0).expand(batch, -1, -1)

    if ratio:
        compress_len = seq_len // ratio
        group_freqs = freqs[: seq_len - seq_len % ratio : ratio]
        latent = None
        # A sequence shorter than one group compresses nothing yet.
        if block in kv_sources and compress_len:
            cp = prefix + "compressor."
            latent = x @ sd[cp + "wkv.weight"].float().T
            if ratio > 1:
                score = x @ sd[cp + "wgate.weight"].float().T
                cutoff = seq_len - seq_len % ratio
                latent = latent[:, :cutoff].unflatten(1, (-1, ratio))
                score = score[:, :cutoff].unflatten(1, (-1, ratio))
                latent = (latent * score.softmax(dim=2)).sum(dim=2)
            latent = rms_norm(latent, sd[cp + "norm.weight"], eps)
        if block in index_sources and not compress_len:
            shared["topk_idxs"] = torch.empty(batch, seq_len, 0, dtype=torch.long, device=x.device)
        elif block in index_sources:
            ip = prefix + "indexer."
            index_heads, index_dim = config.dsa_indexer_n_heads, config.dsa_indexer_head_dim
            if block in kv_sources:
                k = rms_norm(latent @ sd[ip + "wk.weight"].float().T, sd[ip + "k_norm.weight"], eps)
                shared["index_k"] = rotate(k, group_freqs, rope)
            iq = (qr @ sd[ip + "wq_b.weight"].float().T).unflatten(-1, (index_heads, index_dim))
            iq = rotate(iq, freqs, rope)
            index_k = shared["index_k"][:, :compress_len]
            weights = (x @ sd[ip + "weights_proj.weight"].float().T) * (
                index_dim**-0.5 * index_heads**-0.5
            )
            score = torch.einsum("bshd,btd->bsht", iq, index_k)
            score = (score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
            compress_lens = (torch.arange(1, seq_len + 1, device=x.device) // ratio).unsqueeze(-1)
            score.masked_fill_(
                torch.arange(compress_len, device=x.device) >= compress_lens, -torch.inf
            )
            if block == candidate_source:
                shared["candidates"] = candidate_blocks(
                    score,
                    compress_lens,
                    config.csa2_candidate_topk_blocks,
                    config.csa2_candidate_block_size,
                )
            elif 0 <= candidate_source < block:
                score = score.masked_fill(~shared["candidates"], -torch.inf)
            topk = min(config.dsa_indexer_topk, compress_len)
            picked = score.argsort(dim=-1, descending=True, stable=True)[..., :topk]
            picked = torch.where(score.gather(-1, picked) > -torch.inf, picked, compress_len)
            picked = picked.sort(dim=-1).values
            shared["topk_idxs"] = torch.where(picked < compress_len, picked + seq_len, -1)
        if latent is not None:
            shared["compress_kv"] = rotate(latent, group_freqs, rope)
        elif block in kv_sources:
            shared["compress_kv"] = x.new_zeros(batch, 0, head_dim)
        kv = torch.cat([kv, shared["compress_kv"][:, :compress_len]], dim=1)
        idxs = torch.cat([idxs, shared["topk_idxs"]], dim=-1)

    o = sparse_attention(q, kv, sd[prefix + "attn_sink"], idxs, head_dim**-0.5)
    o = rotate(o, freqs, rope, inverse=True)
    groups, rank = config.output_projection_groups, config.output_projection_lora_rank
    o = o.reshape(batch, seq_len, groups, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, sd[prefix + "wo_a.weight"].float().view(groups, rank, -1))
    return o.flatten(2) @ sd[prefix + "wo_b.weight"].float().T


def hc_mixes(x: Tensor, fn: Tensor, scale: Tensor, base: Tensor, config: Any):
    n, eps = config.mhc_num_residual_streams, config.mhc_epsilon
    x = x.flatten(2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + config.layernorm_epsilon)
    mixes = (x @ fn.float().T) * rsqrt
    scale, base = scale.float(), base.float()
    pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[..., 2 * n :] * scale[2] + base[2 * n :]).unflatten(-1, (n, n))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(config.mhc_sinkhorn_iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x: Tensor, pre_mix: Tensor) -> Tensor:
    return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)


def hc_post(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    return post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(
        comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
    )


def dense_ffn(sd: dict, prefix: str, config: Any, x: Tensor) -> Tensor:
    """A dense SwiGLU stand-in for the MoE, for tests that do not build Megatron Core's MoE."""
    gate, up = x @ sd[prefix + "w1.weight"].T, x @ sd[prefix + "w3.weight"].T
    return (F.silu(gate) * up) @ sd[prefix + "w2.weight"].T


def _expert(sd: dict, prefix: str, limit: float, x: Tensor, weights: Tensor | None = None):
    gate = x @ sd[prefix + "w1.weight"].float().T
    up = x @ sd[prefix + "w3.weight"].float().T
    if limit and limit > 0:
        up = up.clamp(min=-limit, max=limit)
        gate = gate.clamp(max=limit)
    hidden = F.silu(gate) * up
    if weights is not None:
        hidden = weights * hidden
    return hidden @ sd[prefix + "w2.weight"].float().T


def moe(sd: dict, prefix: str, config: Any, x: Tensor) -> Tensor:
    """Top-k routed experts plus the shared expert, with the released gate.

    The selection bias picks the experts; the routing weights come from the unbiased scores,
    normalized over the selected experts and multiplied by the routing scale.
    """
    shape = x.shape
    x = x.reshape(-1, shape[-1]).float()
    scores = x @ sd[prefix + "gate.weight"].float().T
    function = config.moe_router_score_function
    if function == "softmax":
        scores = scores.softmax(dim=-1)
    elif function == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    indices = (scores + sd[prefix + "gate.bias"].float()).topk(config.moe_router_topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * config.moe_router_topk_scaling_factor
    limit = config.activation_func_clamp_value or 0.0
    output = torch.zeros_like(x)
    for expert in range(config.num_moe_experts):
        tokens, slot = torch.where(indices == expert)
        if tokens.numel():
            output[tokens] += _expert(
                sd, f"{prefix}experts.{expert}.", limit, x[tokens], weights[tokens, slot, None]
            )
    output += _expert(sd, prefix + "shared_experts.", limit, x)
    return output.view(shape)


def engram_constants(config: Any, token_map: Tensor) -> dict:
    """Hash constants of the fused per-layer tables, as the reference holds them."""
    blocks = engram_blocks(config)
    table_sizes = engram_hash.engram_table_sizes(
        len(blocks),
        config.engram_max_ngram_size,
        config.engram_n_heads,
        config.engram_table_vocab_size,
    )
    compressed_vocab = int(token_map.max()) + 1
    multipliers = [
        engram_hash.engram_hash_multipliers(block, config.engram_max_ngram_size, compressed_vocab)
        for block in blocks
    ]
    flat = [[prime for order in layer for prime in order] for layer in table_sizes]
    return dict(
        table_sizes=table_sizes,
        token_map=token_map,
        pad_id=int(token_map[config.engram_pad_token_id]),
        multiplier_rows=multipliers,
        multipliers=torch.tensor(multipliers, device=token_map.device),
        primes=torch.tensor(table_sizes, device=token_map.device),
        offsets=torch.tensor(
            np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat]), device=token_map.device
        ),
        rows=[sum(sizes) for sizes in flat],
    )


def engram_hashes(config: Any, constants: dict, input_ids: Tensor) -> Tensor:
    """Rows of the fused per-layer tables, ``[batch, sequence, engram layers, columns]``."""
    batch, seq_len = input_ids.shape
    compressed = constants["token_map"][input_ids]
    positions = torch.arange(seq_len, device=input_ids.device).expand(batch, seq_len)
    tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
    for shift in range(config.engram_max_ngram_size):
        source = compressed.gather(1, (positions - shift).clamp_min(0))
        blocked = blocked | (positions < shift)
        tokens.append(torch.where(blocked, constants["pad_id"], source))
    tokens = torch.stack(tokens, dim=-1)
    products = tokens.unsqueeze(2) * constants["multipliers"]
    rolling, hashes = products[..., 0], []
    for i in range(1, config.engram_max_ngram_size):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % constants["primes"][:, i - 1])
    return torch.cat(hashes, dim=-1) + constants["offsets"]


def engram(sd: dict, prefix: str, config: Any, x: Tensor, hash_ids: Tensor) -> Tensor:
    n, dim = config.mhc_num_residual_streams, config.hidden_size
    eps = config.layernorm_epsilon
    memory = sd[prefix + "embed.weight"].float()[hash_ids].flatten(-2)
    key, value = (memory @ sd[prefix + "wkv.weight"].float().T).split([n * dim, dim], dim=-1)
    key = key.unflatten(-1, (n, dim))
    weight = sd[prefix + "q_weight"].float() * sd[prefix + "k_weight"].float()
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return h + gate.unsqueeze(-1) * value.unsqueeze(-2)


def forward(
    sd: dict,
    config: Any,
    constants: dict | None,
    input_ids: Tensor,
    ffn: Callable[[dict, str, Any, Tensor], Tensor] = moe,
) -> Tensor:
    """Final normalized hidden states ``[batch, sequence, hidden]`` of every row of ``input_ids``."""
    n, eps = config.mhc_num_residual_streams, config.layernorm_epsilon
    blocks = engram_blocks(config)
    hashes = engram_hashes(config, constants, input_ids) if blocks else None
    h = sd["embed.weight"].float()[input_ids].unsqueeze(2).repeat(1, 1, n, 1)
    pre_mix = h.new_zeros(h.size(0), h.size(1), n)
    pre_mix[:, :, 0] = 1.0
    shared: dict = {}
    for block in range(depth(config)):
        p = f"layers.{block}."
        if block in blocks:
            h = engram(sd, p + "engram.", config, h, hashes[:, :, blocks.index(block)])
        residual = h
        attn_pre, attn_post, attn_comb = hc_mixes(
            h, sd[p + "hc_attn_fn"], sd[p + "hc_attn_scale"], sd[p + "hc_attn_base"], config
        )
        x = rms_norm(hc_pre(h, pre_mix), sd[p + "attn_norm.weight"], eps)
        h = hc_post(
            attention(sd, p + "attn.", config, block, x, shared), residual, attn_post, attn_comb
        )

        residual = h
        ffn_pre, ffn_post, ffn_comb = hc_mixes(
            h, sd[p + "hc_ffn_fn"], sd[p + "hc_ffn_scale"], sd[p + "hc_ffn_base"], config
        )
        x = rms_norm(hc_pre(h, attn_pre), sd[p + "ffn_norm.weight"], eps)
        h = hc_post(ffn(sd, p + "ffn.", config, x), residual, ffn_post, ffn_comb)
        pre_mix = ffn_pre
    return rms_norm(hc_pre(h, pre_mix), sd["norm.weight"], eps)


def released_state(
    config: Any, vocab_size: int, constants: dict | None, *, dense_ffn_width: int = 0
):
    """Random tensors under the released checkpoint's names and shapes.

    Args:
        config: Model settings.
        vocab_size: Rows of the embedding and of the prediction head.
        constants: Result of :func:`engram_constants`; required when the model has Engrams.
        dense_ffn_width: When positive, write the three projections of :func:`dense_ffn` in
            place of the MoE tensors.
    """
    dim, heads, head_dim = config.hidden_size, config.num_attention_heads, config.v_head_dim
    n, groups = config.mhc_num_residual_streams, config.output_projection_groups
    rank, mixes = config.output_projection_lora_rank, (2 + config.mhc_num_residual_streams) * n

    def weight(*shape, scale=0.3):
        return torch.randn(*shape) * scale

    def gain(size):
        return torch.rand(size) + 0.5

    sd = {
        "embed.weight": weight(vocab_size, dim, scale=1.0),
        "head.weight": weight(vocab_size, dim),
        "norm.weight": gain(dim),
    }
    kv_sources = [layer // 2 for layer in config.csa2_kv_source_layers or []]
    index_sources = [layer // 2 for layer in config.csa2_index_source_layers or []]
    blocks = engram_blocks(config)
    for block in range(depth(config)):
        p = f"layers.{block}."
        ratio = config.csa_compress_ratios[2 * block]
        sd |= {
            p + "attn_norm.weight": gain(dim),
            p + "ffn_norm.weight": gain(dim),
            p + "attn.wq_a.weight": weight(config.q_lora_rank, dim),
            p + "attn.q_norm.weight": gain(config.q_lora_rank),
            p + "attn.wq_b.weight": weight(heads * head_dim, config.q_lora_rank),
            p + "attn.wkv.weight": weight(head_dim, dim),
            p + "attn.kv_norm.weight": gain(head_dim),
            p + "attn.wo_a.weight": weight(groups * rank, heads * head_dim // groups),
            p + "attn.wo_b.weight": weight(dim, groups * rank),
            p + "attn.attn_sink": weight(heads, scale=1.0),
        }
        for branch in ("attn", "ffn"):
            sd |= {
                p + f"hc_{branch}_fn": weight(mixes, n * dim),
                p + f"hc_{branch}_base": weight(mixes, scale=1.0),
                p + f"hc_{branch}_scale": weight(3, scale=1.0),
            }
        if dense_ffn_width:
            sd |= {
                p + "ffn.w1.weight": weight(dense_ffn_width, dim),
                p + "ffn.w3.weight": weight(dense_ffn_width, dim),
                p + "ffn.w2.weight": weight(dim, dense_ffn_width),
            }
        else:
            width = config.moe_ffn_hidden_size
            sd[p + "ffn.gate.weight"] = weight(config.num_moe_experts, dim)
            sd[p + "ffn.gate.bias"] = weight(config.num_moe_experts, scale=0.1)
            for expert in [f"experts.{e}" for e in range(config.num_moe_experts)] + [
                "shared_experts"
            ]:
                sd |= {
                    f"{p}ffn.{expert}.w1.weight": weight(width, dim),
                    f"{p}ffn.{expert}.w3.weight": weight(width, dim),
                    f"{p}ffn.{expert}.w2.weight": weight(dim, width),
                }
        if block in kv_sources:
            sd[p + "attn.compressor.wkv.weight"] = weight(head_dim, dim)
            sd[p + "attn.compressor.norm.weight"] = gain(head_dim)
            if ratio > 1:
                sd[p + "attn.compressor.wgate.weight"] = weight(head_dim, dim)
            sd[p + "attn.indexer.wk.weight"] = weight(config.dsa_indexer_head_dim, head_dim)
            sd[p + "attn.indexer.k_norm.weight"] = gain(config.dsa_indexer_head_dim)
        if block in index_sources:
            sd[p + "attn.indexer.wq_b.weight"] = weight(
                config.dsa_indexer_n_heads * config.dsa_indexer_head_dim, config.q_lora_rank
            )
            sd[p + "attn.indexer.weights_proj.weight"] = weight(config.dsa_indexer_n_heads, dim)
        if block in blocks:
            columns = (config.engram_max_ngram_size - 1) * config.engram_n_heads
            rows = constants["rows"][blocks.index(block)]
            sd |= {
                p + "engram.embed.weight": weight(rows, config.engram_head_dim, scale=1.0),
                p + "engram.wkv.weight": weight(dim * (n + 1), columns * config.engram_head_dim),
                p + "engram.q_weight": gain(n * dim).view(n, dim),
                p + "engram.k_weight": gain(n * dim).view(n, dim),
            }
    return sd
