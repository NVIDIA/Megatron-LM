# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from typing import Any, Optional, Tuple

import torch
from torch import Tensor

try:
    import flashinfer
except ImportError:
    flashinfer = None

from megatron.core.inference.sampling.base import Sampling
from megatron.core.inference.sampling_params import is_no_op_top_k, is_no_op_top_p


class FlashInferSampling(Sampling):
    """FlashInfer sampling with per-step unfiltered / top-p-only / top-k-only / joint dispatch.

    Each step selects a kernel from the batch's active filters: the logits kernel
    when nothing filters, the dedicated exact top-p or top-k kernel when only one filter is in use,
    and the joint kernel only for genuinely mixed batches. Greedy requests (`is_greedy`) take
    the lowest-index argmax instead, as in `TorchSampling`. Their sampling metadata is neutral,
    so they never change the kernel the other rows sample with.
    The dispatch flags are read from the pinned CPU sampling metadata.

    The sampler runs eagerly. Its kernel choice is data-dependent (it varies with
    which filters the batch uses), so it cannot be captured in a CUDA graph; running
    eagerly also lets the controller's seeded RNG generator advance its philox offset
    normally between steps -- fresh randomness per step, reproducible from the seed.
    (FlashInfer bakes the philox state into a graph as a by-value constant at capture,
    so a captured sampler replays identical random numbers; see
    https://www.linkedin.com/pulse/pinned-rng-drifting-crash-from-cuda-graph-chenyang-zhao-csuac/)
    """

    def __init__(
        self, vocab_size: int, rng: torch.Generator, config=None, enable_cuda_graph: bool = False
    ) -> None:
        # `config` / `enable_cuda_graph` are accepted for factory API symmetry but
        # intentionally unused: the sampler is never graphed (see class docstring).
        del config, enable_cuda_graph
        self._vocab_size = vocab_size
        self._rng = rng

    @staticmethod
    def _greedy_requests(context) -> Tensor:
        """CPU mask of the active requests that decode greedily (`is_greedy`).

        FlashInfer's top-k kernels accept every token tied at the maximum and draw among them
        by batch row, so greedy rows bypass them. Read from the pinned CPU metadata (no sync).
        """
        active_request_count = context.total_request_count - context.paused_request_count
        return context.active_request_metadata["is_greedy"][:active_request_count]

    def _one_hot_greedy_rows(
        self, log_probs: Tensor, logits: Tensor, greedy_rows: Tensor, context
    ) -> Tensor:
        """Make each greedy row's distribution one-hot on its lowest-index argmax, in place.

        Greedy rows sample that token. Masked writes into `log_probs`, so no second
        `[rows, vocab]` tensor is materialized; a batch without greedy rows is left as is.
        """
        if not bool(self._greedy_requests(context).any()):
            return log_probs
        token = logits.argmax(dim=-1, keepdim=True)
        greedy_rows = (greedy_rows != 0).unsqueeze(1)
        kept = log_probs.gather(1, token).masked_fill_(greedy_rows, 0.0)
        return log_probs.masked_fill_(greedy_rows, float("-inf")).scatter_(1, token, kept)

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
        """Sample tokens, dispatching top-p-only / top-k-only / joint by filter flags.

        Args:
            logits: Logits tensor of shape `[>=n, vocab_size]`.
            n: Number of rows to sample.
            context: The active DynamicInferenceContext.
            no_top_k, no_top_p: Required batch-level dispatch flags (whether NO active
                request uses top-k / top-p). The caller computes them once from the
                pinned CPU sampling metadata (the context's
                `active_sampling_filter_flags`).
            gather_indices: When set, sample from `logits[gather_indices[:n], :]`.
            token_to_request_index: When set, sampling parameters are gathered
                per-token rather than per-request (speculative decoding path).
            output: Optional caller-owned destination tensor of shape `[n]`.
            eager, cache_key: Accepted for API symmetry; ignored (no CUDA graph).

        Returns:
            Sampled token IDs in `output`, or a newly allocated tensor when it is not provided.
        """
        del eager, cache_key

        # Per-row sampling params (GPU) for the kernel. gpu_view mirrors the pinned
        # CPU `active_request_metadata` via the per-step coalesced H2D.
        gv = context.gpu_view
        if token_to_request_index is None:
            temperature = gv.temperature[:n]
            top_k = gv.top_k[:n]
            top_p = gv.top_p[:n]
            greedy_rows = gv.is_greedy[:n]
        else:
            temperature = gv.temperature[token_to_request_index]
            top_k = gv.top_k[token_to_request_index]
            top_p = gv.top_p[token_to_request_index]
            greedy_rows = gv.is_greedy[token_to_request_index]

        logits = logits[:n] if gather_indices is None else logits[gather_indices[:n], :]

        # Greedy requests take the lowest-index argmax: an all-greedy batch launches no kernel.
        greedy = self._greedy_requests(context)
        if greedy.numel() > 0 and bool(greedy.all()):
            sampled_tokens = torch.argmax(logits, dim=-1)
            if output is None:
                return sampled_tokens
            output.copy_(sampled_tokens)
            return output

        # Temperature scale. `temperature` is a float32 tensor, so `bf16 logits /
        # temperature` promotes `scaled` to fp32 -- the softmax / nucleus math must
        # run in fp32 (a bf16 softmax over the vocab loses precision in exactly the
        # tail region top-p depends on). The assert pins that guarantee. Every temperature
        # is positive: greedy requests carry the neutral 1.0.
        scaled = logits / temperature.unsqueeze(1)
        assert scaled.dtype == torch.float32, f"sampling math must be fp32, got {scaled.dtype}"

        # `no_top_k` / `no_top_p` are the caller-supplied batch-level dispatch flags:
        # a filter is absent only when NO active request uses it. Per-row sentinels
        # disable a filter for a row (top_k=vocab keeps all tokens, top_p=1.0 keeps
        # the full mass). Every kernel gets `self._rng` so sampling is seeded and its
        # philox offset advances per launch.
        if no_top_k and no_top_p:
            # No filtering: sample the temperature-scaled dist with the Gumbel-race logits kernel.
            sampled_tokens = flashinfer.sampling.sampling_from_logits(
                scaled, deterministic=True, generator=self._rng
            ).long()
        elif no_top_k:
            # Top-p only -> dedicated exact nucleus kernel.
            probs = torch.softmax(scaled, dim=-1)
            top_p_safe = top_p.masked_fill(is_no_op_top_p(top_p), 1.0)
            sampled_tokens = flashinfer.sampling.top_p_sampling_from_probs(
                probs, top_p_safe, deterministic=True, generator=self._rng
            ).long()
        elif no_top_p:
            # Top-k only -> dedicated exact top-k kernel.
            probs = torch.softmax(scaled, dim=-1)
            top_k_safe = top_k.masked_fill(is_no_op_top_k(top_k), self._vocab_size)
            sampled_tokens = flashinfer.sampling.top_k_sampling_from_probs(
                probs, top_k_safe, deterministic=True, generator=self._rng
            ).long()
        else:
            # Mixed batch (some top-k, some top-p, or requests using both) -> joint
            # kernel, fed the temperature-scaled logits.
            top_k_safe = top_k.masked_fill(is_no_op_top_k(top_k), self._vocab_size)
            top_p_safe = top_p.masked_fill(is_no_op_top_p(top_p), 1.0)
            sampled_tokens = flashinfer.sampling.top_k_top_p_sampling_from_logits(
                scaled, top_k_safe, top_p_safe, deterministic=True, generator=self._rng
            ).long()
        # In a mixed batch the kernel draws for every row, as dispatched by the rows that
        # sample; the greedy rows' draws are then replaced by their argmax.
        if bool(greedy.any()):
            sampled_tokens = torch.where(
                greedy_rows != 0, torch.argmax(logits, dim=-1), sampled_tokens
            )

        if output is None:
            return sampled_tokens
        output.copy_(sampled_tokens)
        return output

    def _filter_params(self, context, num_rows: int, token_to_request_index: Optional[Tensor]):
        """Per-row (temperature, top_k, top_p, is_greedy) for the probs / log-probs kernels.

        Disabled filters become the renorm kernels' keep-all sentinels: top_k = vocab_size,
        top_p = 1.0.
        """
        gpu_view = context.gpu_view
        rows = slice(num_rows)
        if token_to_request_index is not None:
            rows = token_to_request_index.to(gpu_view.top_k.device, non_blocking=True)
        top_k, top_p = gpu_view.top_k[rows], gpu_view.top_p[rows]
        top_k = top_k.masked_fill(
            is_no_op_top_k(top_k) | (top_k >= self._vocab_size), self._vocab_size
        )
        top_p = top_p.masked_fill(is_no_op_top_p(top_p), 1.0)
        return gpu_view.temperature[rows], top_k, top_p, gpu_view.is_greedy[rows]

    def probs_kernel(
        self, logits: Tensor, context, *, token_to_request_index: Optional[Tensor] = None
    ) -> Tensor:
        """Per-row fp32 probabilities of the FlashInfer top-k / top-p sampling distribution.

        Top-k masks the logits, FlashInfer's fused temperature softmax renormalizes over the kept
        set, then its top-p renorm runs (each filter is skipped when no request in the batch uses
        it). Every step is deterministic, so the stored draft distribution q and the target p are
        bitwise reproducible and identical on every TP rank, which sample from them with the same
        generator. `top_k_mask_logits` then `softmax` equals `top_k_renorm_probs` of the softmax,
        but the mask kernel selects its pivot with integer counts only, on every FlashInfer
        release; `top_k_renorm_probs` sums the kept mass with float atomics across CTAs unless
        given `is_deterministic=True`, which FlashInfer 0.6 does not accept.

        A greedy (`is_greedy`) row's distribution is one-hot on the lowest-index argmax of its
        logits, as in `log_probs_kernel` and `sample_kernel`.
        """
        temperature, top_k, top_p, greedy_rows = self._filter_params(
            context, logits.size(0), token_to_request_index
        )
        no_top_k_batch, no_top_p_batch = context.active_sampling_filter_flags()
        filtered = logits
        if not no_top_k_batch:
            filtered = flashinfer.sampling.top_k_mask_logits(logits, top_k)
        probs = flashinfer.sampling.softmax(filtered, temperature)
        if not no_top_p_batch:
            probs = flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)
        return self._one_hot_greedy_probs(probs, logits, greedy_rows, context)

    def _one_hot_greedy_probs(
        self, probs: Tensor, logits: Tensor, greedy_rows: Tensor, context
    ) -> Tensor:
        """Make each greedy row of `probs` one-hot on its lowest-index argmax, in place.

        The probability counterpart of `_one_hot_greedy_rows`: masked device-side writes, with
        no host sync. A batch without greedy requests (pinned CPU metadata) is left as is.
        """
        if not bool(self._greedy_requests(context).any()):
            return probs
        token = logits.argmax(dim=-1, keepdim=True)
        greedy_rows = (greedy_rows != 0).unsqueeze(1)
        kept = probs.gather(1, token).masked_fill_(greedy_rows, 1.0)
        return probs.masked_fill_(greedy_rows, 0.0).scatter_(1, token, kept)

    def sample_from_probs(self, probs: Tensor) -> Tensor:
        """Draw one token per row of `probs` with FlashInfer's seeded sampling kernel."""
        return flashinfer.sampling.sampling_from_probs(
            probs, deterministic=True, generator=self._rng
        ).long()

    def chain_speculative_sampling(
        self, draft_probs: Tensor, draft_token_ids: Tensor, target_probs: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """FlashInfer's fused chain speculative sampling kernel.

        It returns `[B, D + 1]` tokens with the accepted drafts, then the replacement/bonus
        token at index `emitted_draft_token_num`, then -1 padding; `emitted_draft_token_num`
        counts accepted drafts (no bonus).
        """
        output_token_ids, _, emitted = flashinfer.sampling.chain_speculative_sampling(
            draft_probs,
            draft_token_ids.int(),
            target_probs,
            deterministic=True,
            generator=self._rng,
        )
        return output_token_ids.long(), emitted.long()

    def log_probs_kernel(
        self, logits: Tensor, context, *, token_to_request_index: Optional[Tensor] = None
    ) -> Tensor:
        """Per-row log-probs of the FlashInfer top-k / top-p sampling distribution.

        Args:
            logits (Tensor): Raw logits with shape `[num_rows, vocab_size]`.
            context: Active dynamic inference context providing GPU sampling metadata.
            token_to_request_index (Optional[Tensor]): Optional mapping from each
                logits row to its request index.

        Returns:
            Tensor: Per-row log probabilities for the processed distribution.
        """
        temperature, top_k, top_p, greedy_rows = self._filter_params(
            context, logits.size(0), token_to_request_index
        )
        # Every temperature is positive: greedy requests carry the neutral 1.0.
        scaled = logits / temperature.unsqueeze(1)

        # Batch-level no-op check.
        no_top_k_batch, no_top_p_batch = context.active_sampling_filter_flags()
        if no_top_k_batch and no_top_p_batch:
            return self._one_hot_greedy_rows(
                torch.log_softmax(scaled, dim=-1), logits, greedy_rows, context
            )

        # Renormalize to the kept set (top-k first, then top-p).
        renormed = flashinfer.sampling.top_k_renorm_probs(torch.softmax(scaled, dim=-1), top_k)
        renormed = flashinfer.sampling.top_p_renorm_probs(renormed, top_p)
        # Unfiltered rows of a mixed batch bypass the renorm rounding entirely.
        log_probs = torch.where(
            ((top_k == self._vocab_size) & (top_p == 1.0)).unsqueeze(1),
            torch.log_softmax(scaled, dim=-1),
            torch.log(renormed),
        )
        return self._one_hot_greedy_rows(log_probs, logits, greedy_rows, context)
