# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 tensor arithmetic against per-query reference loops. Runs on the CPU."""

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash, kernels, ops

INT64_MASK = (1 << 64) - 1


def _signed64(value: int) -> int:
    value &= INT64_MASK
    return value - (1 << 64) if value >= 1 << 63 else value


def test_rms_norm_matches_definition_and_keeps_dtype():
    x = torch.randn(3, 5, 8, dtype=torch.float64)
    weight = torch.rand(8, dtype=torch.float64) + 0.5
    expected = x / (x.pow(2).mean(-1, keepdim=True) + 1e-20).sqrt() * weight
    actual = ops.rms_norm(x, weight, 1e-20)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rms_norm", "project_streams"])
def test_recomputing_backward_matches_autograd(name):
    """Both keep only their input for the backward pass and recompute the FP32 arithmetic."""
    torch.manual_seed(0)
    x = torch.randn(3, 5, 16, requires_grad=True)
    weight = torch.randn(16 if name == "rms_norm" else (6, 16), requires_grad=True)
    wide = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    expected = weight * wide if name == "rms_norm" else wide @ weight.t()
    actual = getattr(ops, name)(x, weight, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    seed = torch.randn_like(expected)
    for mine, autograd in zip(
        torch.autograd.grad((actual * seed).sum(), [x, weight]),
        torch.autograd.grad((expected * seed).sum(), [x, weight]),
    ):
        torch.testing.assert_close(mine, autograd, rtol=1e-4, atol=1e-5)


def test_rope_frequencies_without_yarn_are_the_plain_geometric_series():
    freqs = ops.rope_frequencies(8, 5, base=10000.0)
    expected = torch.tensor([10000.0 ** (-2 * i / 8) for i in range(4)])
    torch.testing.assert_close(freqs.angle()[1], expected)
    torch.testing.assert_close(freqs.abs(), torch.ones(5, 4))
    torch.testing.assert_close(freqs[0], torch.ones(4, dtype=torch.complex64))


def test_yarn_scales_only_wavelengths_beyond_the_training_context():
    plain = ops.rope_frequencies(64, 2, base=160000.0)
    yarn = ops.rope_frequencies(
        64, 2, base=160000.0, original_seq_len=65536, factor=16.0, beta_fast=32.0, beta_slow=1.0
    )
    ratio = yarn.angle()[1] / plain.angle()[1]
    # The fastest dimensions keep their frequency; the slowest are divided by the factor.
    torch.testing.assert_close(ratio[0], torch.tensor(1.0))
    torch.testing.assert_close(ratio[-1], torch.tensor(1 / 16.0))
    assert bool((ratio[1:] <= ratio[:-1] + 1e-6).all())


def test_rope_rotations_of_positions_are_the_rows_of_the_table():
    frequencies = ops.rope_angular_frequencies(8, base=10000.0)
    positions = torch.tensor([[0, 3, 9], [40, 41, 2]])
    table = ops.rope_frequencies(8, 42, base=10000.0)
    assert torch.equal(ops.rope_rotations(frequencies, positions), table[positions])


@pytest.mark.parametrize("per_row", [False, True], ids=["rows-from-zero", "rows-from-anywhere"])
def test_rotation_in_the_memory_of_its_input_matches_rotate_tail(per_row):
    """Values and gradient of ``rotate_tail_`` against the rotation that autograd differentiates."""
    batch, seq_len, heads, dim, rope_dim = 2, 5, 3, 8, 4
    table = ops.rope_frequencies(rope_dim, 7, base=100.0)
    freqs = table[torch.tensor([[0, 1, 2, 3, 4], [2, 3, 4, 5, 6]])] if per_row else table[:seq_len]
    x = torch.randn(batch, seq_len, heads * dim, requires_grad=True)
    seed = torch.randn(batch, seq_len, heads, dim)

    expected = ops.rotate_tail(x.unflatten(-1, (heads, dim)), freqs, rope_dim)
    (expected_grad,) = torch.autograd.grad((expected * seed).sum(), x)
    # The rotation takes over its input: hand it a tensor that nothing else reads.
    rotated = ops.rotate_tail_(x * 1.0, freqs, rope_dim, heads=heads)
    rotated = rotated.unflatten(-1, (heads, dim))
    (grad,) = torch.autograd.grad((rotated * seed).sum(), x)

    torch.testing.assert_close(rotated, expected)
    torch.testing.assert_close(grad, expected_grad)


def test_grouped_projection_matches_the_batched_product():
    x = torch.randn(2, 5, 3, 8, requires_grad=True)
    weight = torch.randn(3, 4, 8, requires_grad=True)
    seed = torch.randn(2, 5, 3, 4)

    expected = torch.einsum("bsgd,grd->bsgr", x, weight)
    expected_grads = torch.autograd.grad((expected * seed).sum(), [x, weight])
    output = ops.grouped_projection(x, weight)
    grads = torch.autograd.grad((output * seed).sum(), [x, weight])

    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    for grad, expected_grad in zip(grads, expected_grads):
        torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("heads", [None, 3])
def test_rotate_tail_rotates_pairs_and_inverts(heads):
    seq_len, dim, rope_dim = 6, 10, 4
    shape = (2, seq_len, dim) if heads is None else (2, seq_len, heads, dim)
    x = torch.randn(shape)
    freqs = ops.rope_frequencies(rope_dim, seq_len, base=100.0)
    rotated = ops.rotate_tail(x, freqs, rope_dim)
    torch.testing.assert_close(rotated[..., :-rope_dim], x[..., :-rope_dim])
    torch.testing.assert_close(ops.rotate_tail(rotated, freqs, rope_dim, inverse=True), x)

    position, pair = 3, 1
    angle = position * 100.0 ** (-2 * pair / rope_dim)
    first = x[:, position, ..., dim - rope_dim + 2 * pair]
    second = x[:, position, ..., dim - rope_dim + 2 * pair + 1]
    torch.testing.assert_close(
        rotated[:, position, ..., dim - rope_dim + 2 * pair],
        first * math.cos(angle) - second * math.sin(angle),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(("seq_len", "window"), [(1, 4), (3, 4), (4, 4), (9, 4)])
def test_window_indices_cover_each_causal_window(seq_len, window):
    idxs = ops.window_indices(seq_len, window)
    assert idxs.shape == (seq_len, min(seq_len, window))
    for query in range(seq_len):
        expected = set(range(max(0, query - window + 1), query + 1))
        assert {int(i) for i in idxs[query] if i >= 0} == expected


@pytest.mark.parametrize("seq_len", [1, 2, 7, 8])
def test_pool_compressed_kv_matches_group_loop(seq_len):
    ratio, dim = 2, 3
    kv, gate = torch.randn(2, seq_len, dim), torch.randn(2, seq_len, dim)
    pooled = ops.pool_compressed_kv(kv, gate, ratio)
    assert pooled.shape == (2, seq_len // ratio, dim)
    for group in range(seq_len // ratio):
        rows = slice(group * ratio, (group + 1) * ratio)
        weights = gate[:, rows].softmax(dim=1)
        torch.testing.assert_close(pooled[:, group], (kv[:, rows] * weights).sum(dim=1))


def _reference_scores(query, keys, weights, ratio):
    """Indexer scores written as plain loops over queries, positions and heads."""
    batch, seq_len, heads, _ = query.shape
    scores = torch.full((batch, seq_len, keys.size(1)), -torch.inf)
    for b in range(batch):
        for t in range(seq_len):
            for j in range((t + 1) // ratio):
                scores[b, t, j] = sum(
                    torch.relu(query[b, t, h] @ keys[b, j]) * weights[b, t, h] for h in range(heads)
                )
    return scores


def _assert_best_k(picked, scores, allowed, k):
    """``picked`` holds ``min(k, len(allowed))`` of ``allowed``, none worse than one left out.

    Rectified scores tie at exactly zero, so the choice among equals is not unique.
    """
    assert len(set(picked)) == len(picked) == min(k, len(allowed))
    assert set(picked) <= set(allowed)
    left_out = [scores[j] for j in allowed if j not in picked]
    if picked and left_out:
        assert min(scores[j] for j in picked) >= max(left_out)


@pytest.mark.parametrize("ratio", [1, 2])
def test_indexer_scores_candidates_and_topk_match_reference_loops(ratio):
    torch.manual_seed(0)
    batch, seq_len, heads, dim, topk, offset = 2, 23, 3, 4, 5, 23
    topk_blocks, block_size = 3, 2
    positions = seq_len // ratio
    query = torch.randn(batch, seq_len, heads, dim)
    keys = torch.randn(batch, positions, dim)
    weights = torch.randn(batch, seq_len, heads)
    visible = ops.visible_compressed_lengths(seq_len, ratio)

    scores = ops.indexer_scores(query, keys, weights, visible)
    torch.testing.assert_close(
        scores, _reference_scores(query, keys, weights, ratio), rtol=1e-5, atol=1e-5
    )

    blocks = ops.select_candidate_blocks(scores, visible, topk_blocks, block_size)
    candidates = ops.candidate_mask(blocks, block_size, positions)
    picked = ops.select_topk_positions(scores, visible, topk, offset)
    assert picked.shape == (batch, seq_len, min(topk, positions))

    # A later layer scores with its own weights inside the source layer's candidate blocks.
    later_scores = ops.indexer_scores(query, keys, torch.randn(batch, seq_len, heads), visible)
    later_picked = ops.select_topk_positions(
        later_scores.masked_fill(~candidates, -torch.inf), visible, topk, offset
    )

    for b in range(batch):
        for t in range(seq_len):
            reachable = list(range((t + 1) // ratio))
            row = scores[b, t].tolist()

            blocks = sorted({j // block_size for j in reachable})
            block_scores = {
                block: max(row[j] for j in reachable if j // block_size == block)
                for block in blocks
            }
            if reachable:
                block_scores[(len(reachable) - 1) // block_size] = math.inf
            kept = sorted({j // block_size for j in reachable if bool(candidates[b, t, j])})
            _assert_best_k(kept, block_scores, blocks, topk_blocks)
            assert not reachable or (len(reachable) - 1) // block_size in kept
            # A kept block is kept whole.
            assert all(bool(candidates[b, t, j]) == (j // block_size in kept) for j in reachable)

            chosen = [int(i) - offset for i in picked[b, t] if i >= 0]
            assert chosen == sorted(chosen)
            assert int((picked[b, t] < 0).sum()) == picked.size(-1) - len(chosen)
            _assert_best_k(chosen, row, reachable, topk)

            allowed = [j for j in reachable if bool(candidates[b, t, j])]
            later = [int(i) - offset for i in later_picked[b, t] if i >= 0]
            # With fewer candidates than slots, the rest of the slots fall on other reachable
            # positions in an unspecified order; the candidates themselves are all present.
            if len(allowed) >= topk:
                _assert_best_k(later, later_scores[b, t].tolist(), allowed, topk)
            else:
                assert set(allowed) <= set(later) <= set(reachable)


def test_sparse_attention_matches_per_query_softmax_with_sink():
    torch.manual_seed(1)
    batch, seq_len, heads, dim, rows, slots = 2, 7, 3, 4, 11, 5
    query = torch.randn(batch, seq_len, heads, dim)
    kv = torch.randn(batch, rows, dim)
    sink = torch.randn(heads)
    indices = torch.randint(0, rows, (batch, seq_len, slots))
    indices[indices % 4 == 0] = -1
    indices[0, 2] = -1  # a query with no slot at all
    scale = dim**-0.5

    output = ops.sparse_attention(query, kv, sink, indices, scale)
    assert output.shape == query.shape
    for b in range(batch):
        for t in range(seq_len):
            chosen = [int(i) for i in indices[b, t] if i >= 0]
            for h in range(heads):
                logits = torch.stack(
                    [query[b, t, h] @ kv[b, i] * scale for i in chosen] + [sink[h]]
                )
                probs = logits.softmax(dim=0)[:-1]
                expected = sum(
                    (p * kv[b, i] for p, i in zip(probs, chosen)), start=torch.zeros(dim)
                )
                torch.testing.assert_close(output[b, t, h], expected, rtol=1e-5, atol=1e-5)
    assert not output[0, 2].any()


def test_sparse_attention_chunking_does_not_change_the_result(monkeypatch):
    torch.manual_seed(2)
    query, kv = torch.randn(1, 9, 2, 4), torch.randn(1, 6, 4)
    sink, indices = torch.randn(2), torch.randint(-1, 6, (1, 9, 3))
    weights, visible = torch.randn(1, 9, 2), ops.visible_compressed_lengths(9, 2)
    whole = ops.sparse_attention(query, kv, sink, indices, 0.5)
    whole_scores = ops.indexer_scores(query, kv[:, :4], weights, visible)
    # One query per chunk.
    monkeypatch.setattr(ops, "_SCORE_CHUNK_BYTES", 1)
    torch.testing.assert_close(ops.sparse_attention(query, kv, sink, indices, 0.5), whole)
    torch.testing.assert_close(ops.indexer_scores(query, kv[:, :4], weights, visible), whole_scores)


def test_ngram_hash_rows_match_integer_reference():
    torch.manual_seed(3)
    batch, seq_len, heads, max_ngram = 2, 9, 2, 4
    vocab, pad_id = 50, 7
    compressed = torch.randint(0, vocab, (batch, seq_len))
    compressed[1, 4] = ops.ENGRAM_DEAD_TOKEN
    multipliers = engram_hash.engram_hash_multipliers(3, max_ngram, vocab)
    primes = engram_hash.engram_table_sizes(1, max_ngram, heads, 97)[0]

    rows = ops.ngram_hash_rows(compressed, torch.tensor(multipliers), torch.tensor(primes), pad_id)
    assert rows.shape == (batch, seq_len, (max_ngram - 1) * heads)
    for b in range(batch):
        for t in range(seq_len):
            tokens, blocked = [], False
            for shift in range(max_ngram):
                source = int(compressed[b, max(t - shift, 0)])
                blocked = blocked or t < shift or source == ops.ENGRAM_DEAD_TOKEN
                tokens.append(pad_id if blocked else source)
            rolling, expected = _signed64(tokens[0] * multipliers[0]), []
            for order in range(1, max_ngram):
                rolling ^= _signed64(tokens[order] * multipliers[order])
                expected += [rolling % prime for prime in primes[order - 1]]
            assert rows[b, t].tolist() == expected
    assert bool((rows >= 0).all())


def test_engram_gated_residual_matches_formula_and_mask():
    torch.manual_seed(4)
    streams, dim, eps = 4, 6, 1e-20
    hidden = torch.randn(2, 5, streams, dim)
    key = torch.randn(2, 5, streams, dim)
    value = torch.randn(2, 5, dim)
    gamma = torch.rand(streams, dim) + 0.5
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[0, 3] = False

    output = ops.engram_gated_residual(hidden, key, value, gamma, eps, token_mask=mask)
    for b in range(2):
        for t in range(5):
            for n in range(streams):
                h, k = hidden[b, t, n], key[b, t, n]
                dot = (h * gamma[n] * k).sum() / (
                    h.pow(2).mean().sqrt() * k.pow(2).mean().sqrt() * math.sqrt(dim)
                )
                gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
                gate = gate if bool(mask[b, t]) else torch.zeros(())
                torch.testing.assert_close(
                    output[b, t, n], h + gate * value[b, t], rtol=1e-5, atol=1e-5
                )
    torch.testing.assert_close(output[0, 3], hidden[0, 3])


def test_engram_table_sizes_reproduce_the_released_row_counts():
    sizes = engram_hash.engram_table_sizes(2, 4, 8, 16_000_000)
    assert [sum(sum(order) for order in layer) for layer in sizes] == [384006168, 384016682]
    flat = [prime for layer in sizes for order in layer for prime in order]
    assert len(set(flat)) == len(flat) == 48
    assert all(engram_hash.is_prime(prime) and prime >= 16_000_000 for prime in flat)


def test_is_prime_agrees_with_trial_division():
    def trial(value):
        return value > 1 and all(value % d for d in range(2, math.isqrt(value) + 1))

    assert all(engram_hash.is_prime(value) == trial(value) for value in range(2000))
    assert engram_hash.is_prime(2**61 - 1) and not engram_hash.is_prime(2**61 + 1)


def test_engram_hash_multipliers_are_odd_bounded_and_layer_specific():
    first = engram_hash.engram_hash_multipliers(1, 4, 99092)
    assert first == engram_hash.engram_hash_multipliers(1, 4, 99092)
    assert first != engram_hash.engram_hash_multipliers(14, 4, 99092)
    assert len(first) == 4 and all(value % 2 == 1 for value in first)
    assert all(0 < value * 99092 < 2**63 for value in first)


def test_load_token_map_validates_the_artifact(tmp_path):
    path = tmp_path / "map.pt"
    torch.save(torch.tensor([0, 1, 1, 2], dtype=torch.int32), path)
    token_map = engram_hash.load_token_map(path)
    assert token_map.dtype == torch.int64 and token_map.tolist() == [0, 1, 1, 2]
    torch.save(torch.tensor([[0, 1]]), path)
    with pytest.raises(ValueError, match="1-D"):
        engram_hash.load_token_map(path)


def test_compressed_token_map_merges_tokens_that_normalize_alike():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    vocab = {" The": 0, "the": 1, "THE": 2, " ": 3, "cat": 4, "é": 5, "e": 6}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="cat"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend)
    lookup, size = engram_hash.build_compressed_token_map(tokenizer)
    assert lookup[0] == lookup[1] == lookup[2]
    assert lookup[5] == lookup[6]
    assert len({lookup[0], lookup[3], lookup[4], lookup[5]}) == 4
    assert size == 4 and len(lookup) == len(vocab)


@pytest.mark.parametrize("with_padding", [False, True])
def test_indexer_supervision_loss_matches_the_definition(with_padding):
    """KL from the attention's mass on the supervised compressed keys to the indexer's softmax."""
    torch.manual_seed(21)
    batch, seq, heads, dim, positions, window, scale = 2, 9, 3, 6, 4, 3, 0.4
    scores = torch.randn(batch, seq, positions, requires_grad=True)
    supervised = torch.rand(batch, seq, positions) < 0.6
    supervised[0, 0] = False  # a query with nothing to learn from
    supervised[1, 3] = True  # and one supervised on everything
    query = torch.randn(batch, seq, heads, dim)
    window_kv = torch.randn(batch, seq, dim)
    compressed_kv = torch.randn(batch, positions, dim)
    sink = torch.randn(heads)
    valid = torch.ones(batch, seq, dtype=torch.bool)
    if with_padding:
        valid[1, 6:] = False

    expected = torch.zeros(())
    for b in range(batch):
        for t in range(seq):
            keys = supervised[b, t].nonzero().flatten()
            if not keys.numel() or not valid[b, t]:
                continue
            target = torch.zeros(keys.numel())
            for h in range(heads):
                to_keys = scale * compressed_kv[b, keys] @ query[b, t, h]
                to_window = scale * window_kv[b, max(0, t - window + 1) : t + 1] @ query[b, t, h]
                denominator = sink[h].exp() + to_window.exp().sum() + to_keys.exp().sum()
                target += to_keys.exp() / denominator
            target = target / target.sum()
            student = scores[b, t, keys].log_softmax(dim=0)
            expected = expected + (target * (target.clamp_min(1e-10).log() - student)).sum()

    actual = ops.indexer_supervision_loss(
        scores,
        supervised,
        query,
        window_kv,
        compressed_kv,
        sink,
        window,
        scale,
        valid if with_padding else None,
    )
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-5, atol=1e-5)
    (gradient,) = torch.autograd.grad(actual, scores)
    (expected_gradient,) = torch.autograd.grad(expected, scores)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-4, atol=1e-6)


def test_selected_positions_mask_marks_the_kept_positions():
    selected = torch.tensor([[[7, 9, -1], [-1, -1, -1]]])
    mask = ops.selected_positions_mask(selected, offset=6, positions=5)
    assert mask.tolist() == [[[False, True, False, True, False], [False] * 5]]


def test_kernels_are_not_chosen_unasked_below_the_tested_gpu_generation(monkeypatch):
    """A FlashMLA build may have no kernels for Hopper: there a model has to ask for them."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    config = SimpleNamespace(v_head_dim=256, num_attention_heads=8, params_dtype=torch.bfloat16)

    assert "compute capability 10.x" in kernels.unavailable_reason(config)
    # Asked for by name, the model's own requirements decide: here the head width.
    assert "256" in kernels.unavailable_reason(config, requested=True)
