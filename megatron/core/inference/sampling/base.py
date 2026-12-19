# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from megatron.core.inference.sampling.speculative import (
    chain_speculative_sampling_torch,
    sample_from_probs_torch,
)


class Sampling(ABC):
    """Abstract base for inference sampling backends.

    Subclasses implement `sample_kernel` and `log_probs_kernel`.
    CUDA graphs are added via `CudaGraphManager`.
    """

    @abstractmethod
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
        """Sample `n` tokens from `logits` and return them.

        Args:
            logits: Logits tensor of shape `[>=n, vocab_size]`.
            n: Number of rows to sample.
            context: The active DynamicInferenceContext.
            no_top_k, no_top_p: Required batch-level dispatch flags (whether NO active
                request uses top-k / top-p). The caller computes them once from the
                pinned CPU sampling metadata (see the context's
                `active_sampling_filter_flags`), so the kernel never has to.
            gather_indices: If provided, only sample from `logits[gather_indices[:n], :]`.
            token_to_request_index: Per-token request mapping; when set, sampling
                parameters are gathered per-token instead of per-request.
            output: Optional caller-owned destination tensor of shape `[n]`.
            sequence_lengths: Positions of the pending logits, before async scheduling
                advances the live context. Used by request-local sampling.
            eager, cache_key: Accepted for API symmetry; ignored (no CUDA graph).

        Returns:
            Sampled token ids of shape `[n]`.
        """
        ...

    def sample_speculative(
        self,
        required_logits: Tensor,
        num_decode: int,
        num_prefill: int,
        num_speculative_tokens: int,
        context,
        *,
        gather_indices: Optional[Tensor] = None,
        eager: bool = False,
        cache_key: Any = None,
    ) -> Tensor:
        """Sample tokens for the speculative-verify path.

        Decode requests contribute `1 + num_speculative_tokens` rows; prefill requests contribute 1.
        Builds the per-token request mapping and dispatches to the return-valued `sample_kernel`.

        When `gather_indices` is supplied, the kernel selects via `logits[gather_indices[:n], :]`.
        When `gather_indices` is None, `required_logits` is expected to be already pre-gathered to
        the layout described above (e.g. when `materialize_only_last_token_logits=True` upstream).

        Args:
            required_logits: Logits containing base and speculative rows.
            num_decode: Number of decode requests.
            num_prefill: Number of prefill requests.
            num_speculative_tokens: Number of draft tokens per decode request.
            context: The active DynamicInferenceContext.
            gather_indices: Optional rows to gather from `required_logits`.
            eager: Whether to bypass a wrapped CUDA graph.
            cache_key: CUDA graph lookup key.

        Returns:
            Sampled token IDs for all required base and speculative rows.
        """
        # CudaGraphManager consumes these args, if it exists.
        del eager, cache_key

        n_spec = num_speculative_tokens
        num_decode_tokens = num_decode * (1 + n_spec)
        num_tokens = num_decode_tokens + num_prefill
        device = required_logits.device

        token_to_request_index = torch.cat(
            [
                torch.arange(num_decode, device=device).repeat_interleave(
                    1 + n_spec, output_size=num_decode_tokens
                ),
                torch.arange(num_decode, num_decode + num_prefill, device=device),
            ]
        )
        # Batch-level dispatch flags, required by `sample_kernel`. Read from the same
        # pinned CPU sampling metadata as the controller's filter flags (sync-free): a
        # filter is absent only when NO active request uses it.
        active_request_count = context.total_request_count - context.paused_request_count
        md = context.active_request_metadata
        no_top_k = bool((md["top_k"][:active_request_count] == 0).all())
        no_top_p = bool((md["top_p"][:active_request_count] == 0.0).all())
        return self.sample_kernel(
            required_logits,
            num_tokens,
            context,
            no_top_k=no_top_k,
            no_top_p=no_top_p,
            gather_indices=gather_indices,
            token_to_request_index=token_to_request_index,
            eager=True,
        )

    @abstractmethod
    def log_probs_kernel(
        self, logits: Tensor, context, *, token_to_request_index: Optional[Tensor] = None
    ) -> Tensor:
        """Per-row log-probs of the distribution this backend samples from.

        Args:
            logits: `[num_rows, vocab_size]` raw logits.
            context: The active DynamicInferenceContext.
            token_to_request_index: Optional per-row request mapping. When
                omitted, each logits row maps to the request at the same index.

        Returns:
            `[num_rows, vocab_size]` log-probs; filtered-out tokens are `-inf`.
        """
        ...

    def probs_kernel(
        self, logits: Tensor, context, *, token_to_request_index: Optional[Tensor] = None
    ) -> Tensor:
        """Per-row probabilities of the distribution this backend samples from.

        Temperature-scaled, top-k / top-p filtered and renormalized, exactly as for
        `log_probs_kernel`; filtered-out tokens have probability 0. A greedy (`is_greedy`)
        row is one-hot on the lowest-index argmax of its logits.

        Args:
            logits: `[num_rows, vocab_size]` raw logits.
            context: The active DynamicInferenceContext.
            token_to_request_index: Optional per-row request mapping (see `log_probs_kernel`).

        Returns:
            `[num_rows, vocab_size]` float32 probabilities.
        """
        return self.log_probs_kernel(
            logits, context, token_to_request_index=token_to_request_index
        ).exp_()

    def sample_from_probs(self, probs: Tensor) -> Tensor:
        """Draw one token per row of `probs` (`[N, V]`, rows with positive mass).

        Returns:
            `[N]` int64 token ids.
        """
        return sample_from_probs_torch(probs, self._rng)

    def chain_speculative_sampling(
        self, draft_probs: Tensor, draft_token_ids: Tensor, target_probs: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Speculative (rejection) sampling verification of a chain of drafts per request.

        See `chain_speculative_sampling_torch` for the semantics.

        Args:
            draft_probs: `[B, D, V]` draft distributions.
            draft_token_ids: `[B, D]` draft tokens.
            target_probs: `[B, D + 1, V]` target distributions.

        Returns:
            (`[B, D + 1]` int64 tokens padded with -1, `[B]` int64 accepted-draft counts).
        """
        return chain_speculative_sampling_torch(
            draft_probs, draft_token_ids, target_probs, generator=self._rng
        )
