# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from collections import defaultdict
from typing import Any, List, Optional, Tuple

import torch
from torch import Tensor

from megatron.core.inference.sampling.base import Sampling
from megatron.core.inference.sampling_params import is_no_op_top_k, is_no_op_top_p

# Triton is only required for request-local seeded draws.
try:
    from megatron.core.inference.sampling.request_seed_noise import fill_request_seed_noise
except ImportError:
    fill_request_seed_noise = None


class TorchSampling(Sampling):
    """Sampling via a bucketed Gumbel-max (exponential-race) draw.

    Groups requests into unique buckets by `(temperature, top_k, top_p, is_greedy)` for separate
    launches. Greedy requests take their lowest-index argmax.
    """

    def __init__(self, rng: torch.Generator, vocab_size: int) -> None:
        self._rng = rng
        self._vocab_size = vocab_size

    @staticmethod
    def _greedy_logits(logits: Tensor, vocab_size: Optional[int] = None) -> Tensor:
        """fp32 logits of greedy decoding: 0 at the lowest-index argmax, -inf elsewhere.

        The argmax is of the logits as given, the token `torch.argmax` samples. No temperature
        applies: dividing by one first could round two distinct logits into a tie.
        """
        greedy = torch.full_like(logits, float("-inf"), dtype=torch.float32)
        return greedy.scatter_(-1, logits[..., :vocab_size].argmax(dim=-1, keepdim=True), 0.0)

    @staticmethod
    def _modify_logits_for_top_k_filtering(logits: Tensor, top_k: int) -> None:
        """In-place: set logits outside the top-k set to -inf."""
        filter_ = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits.masked_fill_(filter_, float("-Inf"))

    @staticmethod
    def _modify_logits_for_top_p_filtering(logits: Tensor, top_p: float) -> None:
        """In-place: set logits outside the top-p (nucleus) set to -inf."""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = sorted_logits.softmax(dim=-1, dtype=torch.float32).cumsum(dim=-1)

        filter_ = cumulative_probs > top_p
        # Clone needed: filter_[:, 1:] and filter_[:, :-1] are overlapping views;
        # without clone, each write would corrupt the next read during the shift.
        filter_[:, 1:] = filter_[:, :-1].clone()
        filter_[..., 0] = 0

        filter_ = filter_.scatter(1, sorted_indices, filter_)
        logits.masked_fill_(filter_, float("-Inf"))

    @staticmethod
    def filter_logits(
        last_token_logits: Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        *,
        vocab_size: Optional[int] = None,
    ) -> Tensor:
        """Temperature-scale then top-k/top-p filter logits; filtered entries become -inf.

        Scaling runs in fp32 whatever the logits' dtype. With both filters active, top-p
        applies to the renormalized top-k set (FlashInfer's `top_k_first` order). Top-1 keeps
        only the lowest-index argmax of the unscaled logits, the token `sample_from_logits`
        returns. The temperature must be positive: greedy decoding takes no temperature.

        Returns a new fp32 tensor (input unmodified). Shared by `sample_from_logits` and
        `log_probs_kernel` so sampling and processed log-probs apply the same filter.
        """
        if top_k == 1:
            return TorchSampling._greedy_logits(last_token_logits, vocab_size)
        assert temperature > 0, f"temperature must be positive, got {temperature}"
        # An fp32 copy: .div_() and the filters below modify in-place, and dividing bf16 logits
        # in bf16 would round the scaled logits, and so the distribution, to bf16 precision.
        last_token_logits = last_token_logits.to(torch.float32, copy=True)
        if vocab_size is not None and vocab_size < last_token_logits.size(-1):
            last_token_logits[..., vocab_size:] = float("-inf")
        if temperature != 1.0:
            last_token_logits.div_(temperature)
        if not is_no_op_top_k(top_k):
            assert top_k <= last_token_logits.size(1), "top-k is larger than logit size."
            if vocab_size:
                assert top_k < vocab_size, "top-k is larger than vocab size."
            TorchSampling._modify_logits_for_top_k_filtering(last_token_logits, top_k)
        if not is_no_op_top_p(top_p):
            TorchSampling._modify_logits_for_top_p_filtering(last_token_logits, top_p)
        return last_token_logits

    @staticmethod
    def sample_from_logits(
        last_token_logits: Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        *,
        generator: torch.Generator,
        vocab_size: Optional[int] = None,
        row_seeds: Optional[List[Optional[int]]] = None,
        row_positions: Optional[List[int]] = None,
    ) -> Tensor:
        """Sample tokens from logits with temperature, top-k, and top-p filtering.

        Shared between dynamic batching and static batching.

        Args:
            last_token_logits: Logits of shape `[batch_size, vocab_size]`.
            temperature: Temperature scaling factor.
            top_k: Top-k filtering value (0 = disabled, 1 = greedy argmax).
            top_p: Top-p (nucleus) filtering value (0.0 or >= 1.0 = disabled), applied to
                the renormalized top-k set when top-k is also active.
            generator: Shared RNG for requests without an explicit seed.
            row_seeds: Optional per-row request seeds. None entries use the shared RNG.
                Explicit seeds do not advance that RNG.
            row_positions: Absolute next-token positions paired with row_seeds.
            vocab_size: When provided, exclude padded columns before sampling.

        Returns:
            Sampled token ids of shape `[batch_size]`.
        """
        assert isinstance(top_p, float)
        assert isinstance(top_k, int)
        if row_seeds is not None and any(seed is not None for seed in row_seeds):
            assert last_token_logits.is_cuda, "Request-local seeded sampling requires CUDA logits"
        if top_k == 1:
            return torch.argmax(last_token_logits[..., :vocab_size], dim=-1)

        filtered = TorchSampling.filter_logits(
            last_token_logits, temperature, top_k, top_p, vocab_size=vocab_size
        )
        probabilities = filtered.softmax(dim=-1, dtype=torch.float32)
        # Gumbel-max in exponential form: draw q ~ Exp(1) per vocabulary entry and
        # take argmax(p / q). Distributionally identical to `torch.multinomial`,
        # but it never forms a cumulative sum, so the low-probability tail is not
        # eroded by the rounding an inverse-CDF walk accumulates across a 100k+
        # vocabulary. Matches vLLM's sampler:
        # https://github.com/vllm-project/vllm/blob/7702ee87dba0d8eed7f201e77a0a6613aac738a8/vllm/v1/sample/ops/topk_topp_sampler.py#L464
        # which keeps the two engines' sampling paths aligned; vLLM also uses it to
        # avoid the CPU-GPU sync that `torch.multinomial` incurs.
        q = torch.empty_like(probabilities)
        if row_seeds is not None:
            if len(row_seeds) != q.shape[0]:
                raise ValueError("row_seeds must contain one entry per logits row")
            if row_positions is not None and len(row_positions) != q.shape[0]:
                raise ValueError("row_positions must contain one entry per logits row")
            # Another sampling bucket may contain the batch's only seeded rows.
            if all(seed is None for seed in row_seeds):
                row_seeds = None
        if row_seeds is None:
            q.exponential_(generator=generator)
        else:
            if fill_request_seed_noise is None:
                raise ImportError("Request-local seeded sampling requires Triton")
            unseeded = [i for i, seed in enumerate(row_seeds) if seed is None]
            if unseeded:
                indices = torch.tensor(unseeded, device=q.device, dtype=torch.long)
                noise = torch.empty((len(unseeded), q.shape[1]), device=q.device, dtype=q.dtype)
                noise.exponential_(generator=generator)
                q.index_copy_(0, indices, noise)
            fill_request_seed_noise(q, row_seeds, row_positions)
        sampled = probabilities.div_(q).argmax(dim=-1).view(-1)

        if vocab_size:
            sampled = torch.clamp(sampled, min=0, max=(vocab_size - 1))

        return sampled

    def log_probs_kernel(
        self, logits: Tensor, context, *, token_to_request_index: Optional[Tensor] = None
    ) -> Tensor:
        """Per-row log-probs of the temperature, top-k/top-p sampling distribution.

        Buckets rows by identical (temperature, top_k, top_p, is_greedy) and reuses
        `filter_logits` (the same filter as `sample_from_logits`) so log-probs match how this
        backend samples. A greedy row's distribution is one-hot on its argmax.

        Args:
            logits (Tensor): Raw logits with shape `[num_rows, vocab_size]`.
            context: Active dynamic inference context providing CPU sampling metadata.
            token_to_request_index (Optional[Tensor]): Optional CPU mapping from
                each logits row to its request index.

        Returns:
            Tensor: Per-row float32 log probabilities for the processed distribution.
        """
        active_request_count = context.total_request_count - context.paused_request_count
        metadata = context.active_request_metadata
        columns = [
            metadata[label][:active_request_count]
            for label in ("temperature", "top_k", "top_p", "is_greedy")
        ]
        if token_to_request_index is not None:
            assert not token_to_request_index.is_cuda
            columns = [column[token_to_request_index] for column in columns]

        buckets: dict = defaultdict(list)
        for row, key in enumerate(zip(*(column.tolist() for column in columns))):
            buckets[key].append(row)

        # fp32: `torch.log_softmax(..., dtype=torch.float32)` below is computed in
        # fp32 precisely to avoid the tail erosion bf16/fp16 causes on wide vocabularies;
        # allocating this buffer in `logits.dtype` would silently downcast the result
        # back on assignment and defeat that precision fix.
        log_probs = torch.empty_like(logits, dtype=torch.float32)
        for (t, k, p, greedy), rows in buckets.items():
            idx = torch.tensor(rows, device=logits.device, dtype=torch.long)
            if greedy:
                log_probs[idx] = TorchSampling._greedy_logits(logits[idx], self._vocab_size)
                continue
            filtered = TorchSampling.filter_logits(
                logits[idx], float(t), int(k), float(p), vocab_size=self._vocab_size
            )
            log_probs[idx] = torch.log_softmax(filtered, dim=-1, dtype=torch.float32)
        return log_probs

    def sample_kernel(
        self,
        logits: Tensor,
        n: int,
        context,
        *,
        no_top_k: bool,
        no_top_p: bool,
        gather_indices: Optional[Tensor] = None,
        token_to_request_index: Optional[Tensor] = None,
        output: Optional[Tensor] = None,
        sequence_lengths: Optional[Tensor] = None,
        eager: bool = False,
        cache_key: Any = None,
    ) -> Tensor:
        """Bucket active requests by sampling parameters and sample each bucket.

        Args:
            logits: Logits tensor of shape `[>=n, vocab_size]`.
            n: Number of rows to sample.
            context: The active DynamicInferenceContext.
            no_top_k, no_top_p: Batch-level dispatch flags (part of the shared kernel
                contract). Unused: the exact per-bucket sort handles any top-k / top-p
                combination.
            gather_indices: When set, sample from `logits[gather_indices[:n], :]`.
            token_to_request_index: When set, the loop dispatches per-token rather than
                per-request (used by the speculative path).
            output: Optional caller-owned destination tensor of shape `[n]`.
            sequence_lengths: Positions of the pending logits, before async scheduling
                advances the live context. Used by request-local sampling.
            eager: Accepted for API symmetry; ignored (TorchSampling has no graph wrapper).
            cache_key: Accepted for API symmetry; ignored.

        Returns:
            Sampled token IDs in `output`, or a newly allocated tensor when it is not provided.
        """
        del no_top_k, no_top_p, eager, cache_key

        # Padding must not participate in either the greedy or bucketed path.
        logits = logits[..., : self._vocab_size]
        # Group active requests into sampling buckets by (temperature, top_k, top_p, is_greedy).
        active_request_count = context.total_request_count - context.paused_request_count
        md = context.active_request_metadata

        # With every request greedy, every row uses argmax regardless of its request
        # mapping. Avoid building GPU bucket indices, torch.isin masks, and the scatter
        # that otherwise serialize this eager sampling path once for the base logits and
        # once per MTP depth.
        if active_request_count > 0 and bool(md["is_greedy"][:active_request_count].all()):
            selected_logits = (
                logits[gather_indices[:n], :] if gather_indices is not None else logits[:n, :]
            )
            sampled = torch.argmax(selected_logits, dim=-1)
            if output is None:
                return sampled
            output.copy_(sampled)
            return output

        device = logits.device
        seed_metadata = md.get("seed")
        seeds = (
            [-1] * active_request_count
            if seed_metadata is None
            else seed_metadata[:active_request_count].tolist()
        )
        row_seeds = None
        positions = None
        if any(seed >= 0 for seed in seeds):
            if token_to_request_index is not None or context.config.num_speculative_tokens:
                raise ValueError("Request-local seeds do not yet support speculative decoding")
            positions = (
                context.get_active_sequence_lengths()
                if sequence_lengths is None
                else sequence_lengths
            ).tolist()
            row_seeds = [seed if seed >= 0 else None for seed in seeds]

        bucket_map: dict = defaultdict(list)
        keys = zip(
            *(
                md[label][:active_request_count].tolist()
                for label in ("temperature", "top_k", "top_p", "is_greedy")
            )
        )
        for request_index, key in enumerate(keys):
            bucket_map[key].append(request_index)

        buckets: List[Tuple] = [(indices, *params) for params, indices in bucket_map.items()]
        bucket_index_tensors: List[Tensor] = [
            torch.tensor(indices, device=device, dtype=torch.long) for indices, *_ in buckets
        ]

        if gather_indices is not None:
            logits = logits[gather_indices[:n], :]

        if output is None:
            output = torch.empty(n, device=logits.device, dtype=torch.int64)
        token_list = []
        indices_list = []
        for idx_tensor, (indices, temp, top_k, top_p, greedy) in zip(bucket_index_tensors, buckets):
            if token_to_request_index is None:
                row_indices = idx_tensor
            else:
                row_indices = torch.where(torch.isin(token_to_request_index, idx_tensor))[0]
            if greedy:
                token_list.append(torch.argmax(logits[row_indices, :], dim=-1))
                indices_list.append(row_indices)
                continue
            token_list.append(
                TorchSampling.sample_from_logits(
                    logits[row_indices, :],
                    temp,
                    top_k,
                    top_p,
                    generator=self._rng,
                    vocab_size=self._vocab_size,
                    row_seeds=None if row_seeds is None else [row_seeds[i] for i in indices],
                    row_positions=None if positions is None else [positions[i] for i in indices],
                )
            )
            indices_list.append(row_indices)

        sampled_tokens = torch.cat(token_list, dim=0)
        sampled_indices = torch.cat(indices_list, dim=0)
        output[sampled_indices] = sampled_tokens
        return output
