# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for the speculative-sampling primitives of the sampling backends.

Covers the chain speculative sampling primitive (the torch reference and FlashInfer's kernel, and
each backend's `chain_speculative_sampling`), and the backends' `probs_kernel` and
`sample_from_probs`.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.sampling.speculative import chain_speculative_sampling_torch
from megatron.core.inference.sampling.torch_sampling import TorchSampling
from tests.unit_tests.inference.sampling.sampling_reference import reference_probs

try:
    import flashinfer

    HAVE_FLASHINFER = True
except ImportError:
    HAVE_FLASHINFER = False

DEVICE = "cuda"


def _tv(a: torch.Tensor, b: torch.Tensor) -> float:
    return 0.5 * (a.double() - b.double()).abs().sum().item()


def _hist(tokens: torch.Tensor, vocab: int) -> torch.Tensor:
    return torch.bincount(tokens.long(), minlength=vocab).double() / max(tokens.numel(), 1)


def _tv_tol(vocab: int, n: int) -> float:
    # E[TV] of an n-sample empirical histogram is <= ~0.4 sqrt(V / n); allow ~4x that.
    return 1.6 * math.sqrt(vocab / max(n, 1))


def _random_dist(num: int, vocab: int, scale: float, gen: torch.Generator) -> torch.Tensor:
    logits = torch.randn(num, vocab, generator=gen, device=DEVICE) * scale
    return torch.softmax(logits, dim=-1)


def _chain_impls():
    impls = [("torch", lambda d, x, t, g: chain_speculative_sampling_torch(d, x, t, generator=g))]
    if HAVE_FLASHINFER:

        def _fi(d, x, t, g):
            out, _, emitted = flashinfer.sampling.chain_speculative_sampling(
                d.float().contiguous(),
                x.to(torch.int32).contiguous(),
                t.float().contiguous(),
                deterministic=True,
                generator=g,
            )
            return out.long(), emitted.long()

        impls.append(("flashinfer", _fi))
    return impls


CHAIN_IMPLS = _chain_impls()


def _emitted_token_stats(out: torch.Tensor, num_acc: torch.Tensor, vocab: int, depth: int):
    """Histogram of the token emitted at chain position `j`, over rows that reach position j."""
    reached = num_acc >= depth
    return _hist(out[reached, depth], vocab), int(reached.sum().item())


class TestChainSpeculativeSampling:
    """The chain sampler emits target-distributed tokens with sum_x min(p, q) acceptance."""

    VOCAB = 8
    TRIALS = 200_000

    def _setup(self, num_drafts, q_mode, seed):
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        p = _random_dist(num_drafts + 1, self.VOCAB, 1.5, gen)  # [D+1, V]
        if q_mode == "close":
            q = torch.softmax(
                torch.log(p[:num_drafts]) + 0.3 * torch.randn_like(p[:num_drafts]), -1
            )
        elif q_mode == "different":
            # q concentrated where p is small.
            q = torch.softmax(-3.0 * torch.log(p[:num_drafts]), dim=-1)
        else:  # "disjoint-ish": q puts almost all mass on p's least likely token.
            q = torch.full_like(p[:num_drafts], 1e-4)
            q[torch.arange(num_drafts), p[:num_drafts].argmin(-1)] = 1.0
            q = q / q.sum(-1, keepdim=True)
        draft_probs = q.unsqueeze(0).expand(self.TRIALS, -1, -1).contiguous()
        target_probs = p.unsqueeze(0).expand(self.TRIALS, -1, -1).contiguous()
        drafts = torch.multinomial(
            q.repeat(self.TRIALS, 1), 1, replacement=True, generator=gen
        ).view(self.TRIALS, num_drafts)
        return p, q, draft_probs, drafts, target_probs, gen

    @pytest.mark.parametrize("impl_name,impl", CHAIN_IMPLS)
    @pytest.mark.parametrize("num_drafts", [1, 2, 3])
    @pytest.mark.parametrize("q_mode", ["close", "different", "disjoint"])
    def test_emitted_distribution_matches_target(self, impl_name, impl, num_drafts, q_mode):
        p, q, draft_probs, drafts, target_probs, gen = self._setup(num_drafts, q_mode, seed=1)
        out, num_acc = impl(draft_probs, drafts, target_probs, gen)

        assert out.shape == (self.TRIALS, num_drafts + 1)
        assert ((num_acc >= 0) & (num_acc <= num_drafts)).all()
        # Contract: accepted drafts, then a real token at num_acc, then -1 padding.
        pos = torch.arange(num_drafts + 1, device=DEVICE).unsqueeze(0)
        padded = torch.cat([drafts, torch.full_like(drafts[:, :1], -1)], dim=1)
        acc_rows = pos < num_acc.unsqueeze(1)
        assert torch.equal(out[acc_rows], padded[acc_rows])
        emitted = out.gather(1, num_acc.unsqueeze(1)).squeeze(1)
        assert ((emitted >= 0) & (emitted < self.VOCAB)).all()
        assert (out[pos > num_acc.unsqueeze(1)] == -1).all()

        # Conditional on reaching chain position j, the emitted token is distributed as p_{j+1}.
        for depth in range(num_drafts + 1):
            hist, n = _emitted_token_stats(out, num_acc, self.VOCAB, depth)
            if n < 2000:
                continue
            assert _tv(hist, p[depth]) < _tv_tol(self.VOCAB, n), (impl_name, depth, n)

    @pytest.mark.parametrize("impl_name,impl", CHAIN_IMPLS)
    @pytest.mark.parametrize("q_mode", ["close", "different", "disjoint"])
    def test_single_draft_acceptance_matches_analytic(self, impl_name, impl, q_mode):
        p, q, draft_probs, drafts, target_probs, gen = self._setup(1, q_mode, seed=2)
        _, num_acc = impl(draft_probs, drafts, target_probs, gen)
        rate = num_acc.double().mean().item()
        analytic = torch.minimum(p[0], q[0]).sum().item()
        exact_match = (p[0] * q[0]).sum().item()
        sigma = math.sqrt(max(analytic * (1 - analytic), 1e-6) / self.TRIALS)
        assert abs(rate - analytic) < 5 * sigma + 1e-4, (impl_name, rate, analytic)
        assert analytic >= exact_match - 1e-9
        assert rate >= exact_match - 5 * sigma

    @pytest.mark.parametrize("impl_name,impl", CHAIN_IMPLS)
    def test_chain_acceptance_matches_analytic(self, impl_name, impl):
        # Position-independent p/q: P(num_acc >= k) = prod_{i<=k} sum_x min(p_i, q_i).
        p, q, draft_probs, drafts, target_probs, gen = self._setup(3, "close", seed=3)
        _, num_acc = impl(draft_probs, drafts, target_probs, gen)
        alpha = torch.minimum(p[:3], q).sum(-1)
        for k in range(1, 4):
            expected = alpha[:k].prod().item()
            rate = (num_acc >= k).double().mean().item()
            sigma = math.sqrt(expected * (1 - expected) / self.TRIALS)
            assert abs(rate - expected) < 5 * sigma + 1e-4, (impl_name, k, rate, expected)

    @pytest.mark.parametrize("impl_name,impl", CHAIN_IMPLS)
    def test_one_hot_matches_exact_match(self, impl_name, impl):
        # Greedy p and q (one-hot): accept iff the draft is the target argmax, else emit argmax p.
        num_drafts, vocab, batch = 3, 16, 64
        gen = torch.Generator(device=DEVICE).manual_seed(4)
        target_arg = torch.randint(0, vocab, (batch, num_drafts + 1), device=DEVICE, generator=gen)
        drafts = torch.where(
            torch.rand(batch, num_drafts, device=DEVICE, generator=gen) < 0.7,
            target_arg[:, :num_drafts],
            torch.randint(0, vocab, (batch, num_drafts), device=DEVICE, generator=gen),
        )
        target_probs = torch.nn.functional.one_hot(target_arg, vocab).float()
        draft_probs = torch.nn.functional.one_hot(drafts, vocab).float()
        out, num_acc = impl(draft_probs, drafts, target_probs, gen)

        match = (drafts == target_arg[:, :num_drafts]).long().cumprod(1)
        expected_acc = match.sum(1)
        assert torch.equal(num_acc, expected_acc)
        emitted = out.gather(1, num_acc.unsqueeze(1)).squeeze(1)
        assert torch.equal(emitted, target_arg.gather(1, expected_acc.unsqueeze(1)).squeeze(1))

    @pytest.mark.skipif(not HAVE_FLASHINFER, reason="flashinfer unavailable")
    @pytest.mark.parametrize("num_drafts", [1, 3])
    def test_torch_and_flashinfer_agree(self, num_drafts):
        (_, torch_impl), (_, fi_impl) = CHAIN_IMPLS[0], CHAIN_IMPLS[1]
        p, q, draft_probs, drafts, target_probs, gen = self._setup(num_drafts, "different", 5)
        out_t, acc_t = torch_impl(draft_probs, drafts, target_probs, gen)
        out_f, acc_f = fi_impl(draft_probs, drafts, target_probs, gen)
        n = self.TRIALS
        assert _tv(_hist(acc_t, num_drafts + 1), _hist(acc_f, num_drafts + 1)) < 2 * _tv_tol(
            num_drafts + 1, n
        )
        for depth in range(num_drafts + 1):
            h_t, n_t = _emitted_token_stats(out_t, acc_t, self.VOCAB, depth)
            h_f, n_f = _emitted_token_stats(out_f, acc_f, self.VOCAB, depth)
            if min(n_t, n_f) < 2000:
                continue
            assert _tv(h_t, h_f) < 2 * _tv_tol(self.VOCAB, min(n_t, n_f))


# ---------------------------------------------------------------------------
# Backend methods: chain_speculative_sampling, probs_kernel, sample_from_probs
# ---------------------------------------------------------------------------

BACKENDS = ["torch"] + (["flashinfer"] if HAVE_FLASHINFER else [])


def _make_sampling(backend, vocab, seed):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    if backend == "torch":
        return TorchSampling(rng, vocab)
    from megatron.core.inference.sampling.flashinfer_sampling import FlashInferSampling

    return FlashInferSampling(vocab, rng)


# Greedy requests are stored as the context stores them: neutral sampling metadata
# (`_GREEDY_SAMPLING_METADATA`) plus the `is_greedy` flag.
GREEDY = "greedy"


def _context(rows):
    """Stand-in dynamic context for `(temperature, top_k, top_p)` or `GREEDY` rows: the CPU
    sampling metadata, its GPU view and the batch filter flags."""
    greedy = [row == GREEDY for row in rows]
    temperature, top_k, top_p = zip(
        *((1.0, 0, 0.0) if is_greedy else row for row, is_greedy in zip(rows, greedy))
    )
    metadata = {
        "temperature": torch.tensor(temperature, dtype=torch.float32),
        "top_k": torch.tensor(top_k, dtype=torch.int32),
        "top_p": torch.tensor(top_p, dtype=torch.float32),
        "is_greedy": torch.tensor(greedy, dtype=torch.bool),
    }
    no_top_k = bool((metadata["top_k"] <= 0).all())
    no_top_p = bool(((metadata["top_p"] <= 0) | (metadata["top_p"] >= 1)).all())
    return SimpleNamespace(
        total_request_count=len(rows),
        paused_request_count=0,
        active_request_metadata=metadata,
        gpu_view=SimpleNamespace(**{k: v.to(DEVICE) for k, v in metadata.items()}),
        active_sampling_filter_flags=lambda active_request_count=None: (no_top_k, no_top_p),
    )


class TestBackendPrimitives:

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_chain_speculative_sampling_runs_the_reference_kernel(self, backend):
        """Each backend's `chain_speculative_sampling` is its chain kernel driven by the
        backend's generator: bit-identical to the kernel under the same seed, int64 outputs."""
        batch, num_drafts, vocab = 4096, 3, 8
        gen = torch.Generator(device=DEVICE).manual_seed(41)
        target = _random_dist(batch * (num_drafts + 1), vocab, 1.5, gen)
        draft = _random_dist(batch * num_drafts, vocab, 1.5, gen).view(batch, num_drafts, vocab)
        target = target.view(batch, num_drafts + 1, vocab)
        drafts = torch.multinomial(draft.view(-1, vocab), 1, generator=gen).view(batch, num_drafts)

        out, num_acc = _make_sampling(backend, vocab, 42).chain_speculative_sampling(
            draft, drafts, target
        )
        kernel = dict(CHAIN_IMPLS)[backend]
        ref_out, ref_acc = kernel(
            draft, drafts, target, torch.Generator(device=DEVICE).manual_seed(42)
        )
        assert out.dtype == num_acc.dtype == torch.int64
        assert torch.equal(out, ref_out) and torch.equal(num_acc, ref_acc)
        assert 0 < num_acc.double().mean().item() < num_drafts

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("batch", ["mixed", "unfiltered"])
    @pytest.mark.parametrize("with_index", [False, True])
    def test_probs_kernel_matches_reference(self, backend, batch, with_index):
        """`probs_kernel` is the backend's filtered sampling distribution: temperature, then
        top-k, then top-p on the renormalized top-k set; filtered-out tokens have probability 0.
        Rows map to requests directly or through `token_to_request_index`."""
        vocab = 64
        params = (
            [(1.0, 0, 0.0), (0.7, 5, 0.0), (1.3, 0, 0.8), (0.9, 6, 0.9)]
            if batch == "mixed"
            else [(1.0, 0, 0.0), (0.6, 0, 0.0), (1.4, 0, 1.0)]
        )
        rows = [params[i % len(params)] for i in range(16)]
        context = _context(rows)
        index = torch.arange(len(rows)).repeat_interleave(2) if with_index else None
        request_of_row = index.tolist() if with_index else list(range(len(rows)))
        gen = torch.Generator(device=DEVICE).manual_seed(51)
        logits = torch.randn(len(request_of_row), vocab, device=DEVICE, generator=gen) * 3

        probs = _make_sampling(backend, vocab, 52).probs_kernel(
            logits, context, token_to_request_index=index
        )
        assert probs.dtype == torch.float32 and probs.shape == logits.shape
        for row, request in enumerate(request_of_row):
            expected = reference_probs(logits[row], *rows[request])
            assert torch.equal(probs[row].cpu() > 0, expected > 0), (backend, row, rows[request])
            torch.testing.assert_close(probs[row].double().cpu(), expected, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("with_index", [False, True])
    def test_probs_kernel_greedy_rows_are_one_hot(self, backend, with_index):
        """Greedy requests in a mixed batch get a one-hot distribution on the lowest-index
        argmax of their logits (ties included), directly or through `token_to_request_index`;
        the sampled requests' distributions are unchanged, and `sample_from_probs` draws the
        argmax for the greedy rows."""
        vocab = 64
        params = [GREEDY, (0.7, 5, 0.0), (1.3, 0, 0.8), GREEDY, (0.9, 6, 0.9), (1.0, 0, 0.0)]
        rows = [params[i % len(params)] for i in range(12)]
        context = _context(rows)
        index = torch.arange(len(rows)).flip(0).repeat_interleave(2) if with_index else None
        request_of_row = index.tolist() if with_index else list(range(len(rows)))
        gen = torch.Generator(device=DEVICE).manual_seed(71)
        logits = torch.randn(len(request_of_row), vocab, device=DEVICE, generator=gen) * 3
        # Tied maxima: the lowest tied index is the greedy token.
        tied = torch.arange(len(request_of_row), device=DEVICE) % 3 != 2
        top = logits.max(dim=-1).values + 1.0
        lo = torch.arange(len(request_of_row), device=DEVICE) % 7 + 10
        logits[tied, lo[tied]] = top[tied]
        logits[tied, lo[tied] + 20] = top[tied]

        sampling = _make_sampling(backend, vocab, 72)
        probs = sampling.probs_kernel(logits, context, token_to_request_index=index)
        greedy_rows = torch.tensor([rows[r] == GREEDY for r in request_of_row])
        assert greedy_rows.any() and not greedy_rows.all()
        argmax = torch.where(tied, lo, logits.argmax(dim=-1)).cpu()
        for row, request in enumerate(request_of_row):
            if greedy_rows[row]:
                one_hot = torch.zeros(vocab, dtype=torch.float32)
                one_hot[argmax[row]] = 1.0
                assert torch.equal(probs[row].cpu(), one_hot), (backend, row)
            else:
                expected = reference_probs(logits[row], *rows[request])
                assert torch.equal(probs[row].cpu() > 0, expected > 0), (backend, row)
                torch.testing.assert_close(
                    probs[row].double().cpu(), expected, atol=1e-5, rtol=1e-4
                )
        tokens = sampling.sample_from_probs(probs).cpu()
        assert torch.equal(tokens[greedy_rows], argmax[greedy_rows])

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_sample_from_probs_follows_the_distribution(self, backend):
        """`sample_from_probs` draws int64 tokens distributed as each row of `probs`, never a
        zero-probability token, reproducibly from the backend's seed."""
        num, vocab = 200_000, 8
        gen = torch.Generator(device=DEVICE).manual_seed(61)
        p = _random_dist(1, vocab, 1.5, gen)[0]
        p[torch.tensor([1, 6])] = 0.0
        p /= p.sum()
        probs = p.unsqueeze(0).expand(num, -1).contiguous()

        tokens = _make_sampling(backend, vocab, 62).sample_from_probs(probs)
        assert tokens.dtype == torch.int64 and tokens.shape == (num,)
        assert not bool(((tokens == 1) | (tokens == 6)).any())
        assert _tv(_hist(tokens, vocab), p) < _tv_tol(vocab, num)
        assert torch.equal(_make_sampling(backend, vocab, 62).sample_from_probs(probs), tokens)
