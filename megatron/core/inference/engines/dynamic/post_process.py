# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from itertools import repeat
from typing import Dict, List, Optional, Tuple

import torch

from megatron.core.inference.inference_request import (
    DynamicInferenceEvent,
    DynamicInferenceEventType,
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    Status,
)
from megatron.core.inference.utils import detokenize_tokens
from megatron.core.utils import internal_api

from .requests import RequestEntry

# Decoding tokens that start mid-text can garble the first characters: the continuation
# bytes of a split UTF-8 character decode to up to three replacement characters.
_STOP_WORD_GARBLED_PREFIX_CHARS = 3
# Each byte-level token holds at least one byte, and a character at most four.
_STOP_WORD_MAX_TOKENS_PER_CHAR = 4


@internal_api
# pylint: disable=line-too-long
class StepPostProcessingMixin:
    """Per-step request post-processing for `DynamicInferenceEngine`."""

    def _place_cached_prompt_log_probs(self, request: DynamicInferenceRequest) -> None:
        """Append the cached prompt log-probs that continue a request's prompt scores.

        A chunk that skips cached tokens is given their rows at admission. Under
        async scheduling that precedes post-processing of the previous chunk, so
        each cached run is placed only once every score before it has arrived.

        Args:
            request (DynamicInferenceRequest): Request whose prompt scores to extend.
        """
        pending = request.cached_prompt_log_probs
        while pending and pending[0][0] == len(request.prompt_log_probs or []):
            _, log_probs, top_n_log_probs, top_n_token_ids = pending.pop(0)
            if request.prompt_log_probs is None:
                request.prompt_log_probs = []
            request.prompt_log_probs.extend(log_probs.tolist())
            if request.sampling_params.top_n_logprobs > 0:
                if request.prompt_top_n_logprobs is None:
                    request.prompt_top_n_logprobs = []
                detokenize = self.controller.tokenizer.detokenize
                for values, token_ids in zip(top_n_log_probs.tolist(), top_n_token_ids.tolist()):
                    request.prompt_top_n_logprobs.append(
                        {
                            detokenize([token_id]): value
                            for value, token_id in zip(values, token_ids)
                        }
                    )

    def _promote_recomputed_prompt_scores(self, entry: RequestEntry) -> None:
        """Restore the original prompt scores from the first complete recomputation.

        A request checkpointed before its prompt scores arrive recomputes them into
        a later record segment, but completion and streaming read them from the first.

        Args:
            entry (RequestEntry): Entry whose first record segment to repair.
        """
        record = entry.record
        original_request = record[0]
        expected_count = len(original_request.prompt_tokens) - 1
        needs_top_n = original_request.sampling_params.top_n_logprobs > 0

        def has_complete_prompt_scores(request: DynamicInferenceRequest) -> bool:
            return len(request.prompt_log_probs or []) >= expected_count and (
                not needs_top_n or len(request.prompt_top_n_logprobs or []) >= expected_count
            )

        if (
            len(record.requests) == 1
            or not original_request.sampling_params.return_log_probs
            or original_request.sampling_params.skip_prompt_log_probs
            or expected_count <= 0
            or has_complete_prompt_scores(original_request)
        ):
            return

        # A recomputation scores its whole prompt from position zero, with cached
        # rows placed ahead of computed ones, so its leading rows are the originals.
        for recomputed_request in record.requests[1:]:
            if has_complete_prompt_scores(recomputed_request):
                original_request.prompt_log_probs = list(
                    recomputed_request.prompt_log_probs[:expected_count]
                )
                if needs_top_n:
                    original_request.prompt_top_n_logprobs = list(
                        recomputed_request.prompt_top_n_logprobs[:expected_count]
                    )
                return

    @staticmethod
    def _generated_token_suffix(
        segments: List[DynamicInferenceRequest], count: int, skip: int = 0
    ) -> List[int]:
        """Return up to ``count`` generated tokens that precede the last ``skip`` tokens.

        Args:
            segments: The request's checkpoint segments, oldest first.
            count: Number of tokens to return.
            skip: Number of trailing generated tokens to leave out.

        Returns:
            The tokens, oldest first, read across checkpoint segments.
        """
        tokens: List[int] = []
        wanted = count + skip
        for segment in reversed(segments):
            take = min(wanted - len(tokens), len(segment.generated_tokens))
            if take > 0:
                tokens[:0] = segment.generated_tokens[-take:]
            if len(tokens) == wanted:
                break
        return tokens[: max(0, len(tokens) - skip)]

    def _stop_word_text(self, tokens: List[int], first: bool = False) -> str:
        """Decode generated tokens for stop-word matching, as their result text is decoded.

        Args:
            tokens: The tokens to decode.
            first: Whether ``tokens`` begin at the first generated token. A response reads
                its first text after the prompt, but some decoders read a text's first token
                differently: Llama 2 style (Metaspace) drops the space it starts with, and
                WordPiece puts no space before it. So such tokens are decoded after a copy
                of the first one with text of its own (tokens before it, such as skipped
                special tokens, have none), whose own text is then removed.

        Returns:
            The decoded text.
        """
        tokenizer = self.controller.tokenizer
        for token in tokens if first else ():
            lead = detokenize_tokens(tokenizer, [token], remove_EOD=False)
            if lead:
                text = detokenize_tokens(tokenizer, [token] + tokens, remove_EOD=False)
                if text.startswith(lead):
                    return text[len(lead) :]
                break
        return detokenize_tokens(tokenizer, tokens, remove_EOD=False)

    def _stop_word_history(
        self,
        max_stop_length: int,
        segments: List[DynamicInferenceRequest],
        skip: int = 0,
        bounded: bool = True,
    ) -> Tuple[List[int], str, bool, bool]:
        """Return the latest generated tokens whose text can hold a stop word, and that text.

        Args:
            max_stop_length: Length in characters of the longest stop word.
            segments: The request's checkpoint segments, oldest first.
            skip: Number of trailing generated tokens to leave out.
            bounded: Read at most `_STOP_WORD_MAX_TOKENS_PER_CHAR` tokens per character
                needed. That is enough unless tokens that decode to nothing, such as
                skipped special tokens, fill them.

        Returns:
            The tokens, oldest first; their decoded text; whether they begin at the first
            generated token; and whether they do or their text holds the characters a stop
            word needs. Bounded, neither may hold when tokens that decode to nothing fill
            the tokens read.
        """
        # Hold a stop word's first characters past any garbled leading ones.
        needed_chars = max_stop_length - 1 + _STOP_WORD_GARBLED_PREFIX_CHARS
        max_count = _STOP_WORD_MAX_TOKENS_PER_CHAR * needed_chars if bounded else None
        available = sum(len(segment.generated_tokens) for segment in segments) - skip
        count = needed_chars
        while True:
            tokens = self._generated_token_suffix(segments, count, skip)
            first = len(tokens) == available
            text = self._stop_word_text(tokens, first)
            complete = first or len(text.rstrip("\ufffd")) >= needed_chars
            if complete or count == max_count:
                return tokens, text, first, complete
            count = 2 * count if max_count is None else min(2 * count, max_count)

    def _find_stop_word_match(
        self,
        stop_words: Optional[List[str]],
        segments: List[DynamicInferenceRequest],
        step_tokens: List[int],
        num_appended: int = 0,
        final: bool = False,
    ) -> Optional[Tuple[int, int]]:
        """Find the stop word that the current step completes earliest in the generated text.

        Stop words match the text, not token ids: a stop word may begin or end inside a
        token, and its tokens on its own may differ from the tokens that produce it in
        context. Only the step's tokens and enough earlier ones to hold the longest stop
        word are decoded, not the whole output.

        Args:
            stop_words: The request's stop strings. Empty strings never match.
            segments: The request's checkpoint segments, oldest first.
            step_tokens: Tokens the current step produced.
            num_appended: How many of ``step_tokens`` already end the segments'
                generated tokens.
            final: Whether the output ends with ``step_tokens``, as when the request
                finishes this step. No later token can then complete a split character.

        Returns:
            The zero-based position in ``step_tokens`` of the token that completes the stop
            word, and the number of tokens from the one in which it begins through that one;
            or ``None`` when no stop word ends in this step's text. At the same end, the
            longer stop word wins.
        """
        stop_words = [word for word in stop_words or () if word]
        if not stop_words or not step_tokens:
            return None
        max_stop_length = max(map(len, stop_words))
        history, history_text, first, complete = self._stop_word_history(
            max_stop_length, segments, num_appended
        )
        window = history + list(step_tokens)
        text = self._stop_word_text(window, first)
        if text == history_text and not final:
            # The step adds no text (as skipped special tokens add none): no stop word ends in it.
            return None
        if not complete:
            # Tokens that decode to nothing fill the bounded history, and a stop word may begin
            # before them: read back to enough text.
            history, history_text, first, _ = self._stop_word_history(
                max_stop_length, segments, num_appended, bounded=False
            )
            window = history + list(step_tokens)
            text = self._stop_word_text(window, first)
        # A trailing replacement character may be a split character that a later token
        # completes, so only the text before it is final, unless no token follows.
        final_text = text if final else text.rstrip("\ufffd")
        history_final_text = history_text.rstrip("\ufffd")
        # The step can also rewrite the end of the earlier text, as when it completes a
        # character, so a match must end after the text both decodes share.
        if final_text.startswith(history_final_text):
            shared = len(history_final_text)
        else:
            shared = len(os.path.commonprefix([history_final_text, final_text]))
        best = None
        for word in stop_words:
            start = final_text.find(word, max(0, shared - len(word) + 1))
            if start != -1 and (best is None or (start + len(word), start) < best):
                best = (start + len(word), start)
        if best is None:
            return None

        # Map the match to tokens by decoding prefixes of the window. Its last token is the
        # first one whose final text reaches the match's end; its first token holds the first
        # byte of its first character.
        end, start = best
        first_step_index = len(history)
        end_index = len(window) - 1
        for index in range(first_step_index, len(window) - 1):
            if len(self._stop_word_text(window[: index + 1], first).rstrip("\ufffd")) >= end:
                end_index = index
                break
        start_index = end_index
        while start_index > 0 and len(self._stop_word_text(window[:start_index], first)) > start:
            start_index -= 1
        # A decoder that drops an incomplete character (or trailing whitespace) hides the stop
        # word's first bytes from the shorter prefix. Tokens before it that add no text there,
        # such as those bytes and skipped special tokens, may hold them: the stop word begins
        # at the first one without which its text changes.
        tail = self._stop_word_text(window[: end_index + 1], first)[start:]
        prefix_text = self._stop_word_text(window[:start_index], first)
        hidden_start = start_index
        while (
            hidden_start > 0
            and self._stop_word_text(window[: hidden_start - 1], first) == prefix_text
        ):
            hidden_start -= 1
        for index in range(hidden_start, start_index):
            if not self._stop_word_text(
                window[:index] + window[index + 1 : end_index + 1], first
            ).endswith(tail):
                start_index = index
                break
        return end_index - first_step_index, end_index - start_index + 1

    def _stop_word_holdback(self, segments: List[DynamicInferenceRequest]) -> int:
        """Count the trailing generated tokens that a later stop word could still remove.

        A stop word removed from the output takes the tokens from the one in which it
        begins. One that later tokens complete can begin only where the generated text ends
        in a proper prefix of a stop word, or in a split character, which a decoder shows as
        a replacement character or not at all.

        Args:
            segments: The request's checkpoint segments, oldest first.

        Returns:
            The number of trailing generated tokens a stream must not send yet.
        """
        sampling_params = segments[-1].sampling_params
        stop_words = [word for word in getattr(sampling_params, "stop_words", None) or () if word]
        if not stop_words or getattr(sampling_params, "detokenize_stop_sequence", False):
            return 0
        window, text, first, complete = self._stop_word_history(max(map(len, stop_words)), segments)
        if not complete:
            # Tokens that decode to nothing fill the window, and a stop word may begin before
            # them: send nothing until text follows them.
            return sum(len(segment.generated_tokens) for segment in segments)
        final_text = text.rstrip("\ufffd")
        prefix_length = 0
        for word in stop_words:
            for length in range(min(len(word) - 1, len(final_text)), prefix_length, -1):
                if final_text.endswith(word[:length]):
                    prefix_length = length
                    break
        hold_from = len(final_text) - prefix_length
        if hold_from == len(text):
            # A decoder that drops an incomplete character (or trailing whitespace) shows no
            # sign of it in the text: hold the trailing tokens that decode to nothing alone,
            # if they add no text.
            start_index = len(window)
            while start_index > 0 and not detokenize_tokens(
                self.controller.tokenizer, window[start_index - 1 : start_index], remove_EOD=False
            ):
                start_index -= 1
            if (
                start_index == len(window)
                or self._stop_word_text(window[:start_index], first) != text
            ):
                return 0
            return len(window) - start_index
        start_index = len(window) - 1
        while (
            start_index > 0 and len(self._stop_word_text(window[:start_index], first)) > hold_from
        ):
            start_index -= 1
        return len(window) - start_index

    @staticmethod
    def _get_usable_speculative_proposal_count(
        num_speculative_tokens: int,
        accepted_token_count: int,
        terminal_token_position: Optional[int],
    ) -> int:
        """Count proposal positions usable before a semantic terminal boundary.

        A terminal accepted draft makes only proposals through that draft usable.
        A replacement-token boundary still required verification of the entire
        speculative group, as did a step with no terminal boundary.

        Args:
            num_speculative_tokens: Configured proposals per decode request.
            accepted_token_count: Accepted draft prefix length for this request.
            terminal_token_position: Earliest logical output-burst boundary, ``-1``
                for a boundary before this burst, or ``None`` for no boundary.

        Returns:
            Number of leading proposal positions to include in acceptance metrics.
        """
        if terminal_token_position is None:
            return num_speculative_tokens
        if terminal_token_position < 0:
            return 0
        if terminal_token_position < accepted_token_count:
            return min(num_speculative_tokens, terminal_token_position + 1)
        return num_speculative_tokens

    def _process_request_outputs(
        self,
        request_ids: torch.Tensor,
        finished_request_ids: torch.Tensor,
        sample: torch.Tensor,
        accepted_tokens: torch.Tensor,
        log_probs: torch.Tensor,
        consumed_chunked_prefill_request_id: int,
        top_n_logprobs: Optional[Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        pre_fwd_active_token_count: Optional[int] = None,
        pre_fwd_step_count: Optional[int] = None,
        finished_routing_block_ids: Optional[Dict[int, list[int]]] = None,
        finished_handoff_block_ids: Optional[Dict[int, list[int]]] = None,
        finished_handoff_ssm_slots: Optional[Dict[int, int]] = None,
        finished_handoff_decode_tokens: Optional[Dict[int, list[int]]] = None,
        process_request_ids: Optional[set[int]] = None,
        record_step_latency: bool = False,
    ) -> Tuple[List[int], List[DynamicInferenceRequest], Dict[int, Tuple[int, int]]]:
        """
        Apply sampled output and assemble results while request storage is valid.

        Args:
            request_ids (torch.Tensor): A list of request_ids
            finished_request_ids (torch.Tensor): A list of finished request ids
            sample: Tensor: The newly generated token for each request
            accepted_tokens: Tensor: The additional accepted tokens for each request
            log_probs: (List): Log probs for each request
            consumed_chunked_prefill_request_id (int): Chunked-prefill request ID
                associated with the consumed forward, or -1 if it had no partial chunk.
            top_n_logprobs: (Dict): Top-n log probs for each request. Maps request_idx to
                list of (top_n_logprobs, top_n_indices) tuples.
            pre_fwd_active_token_count (Optional[int]): Active token count for the
                consumed forward.
            pre_fwd_step_count (Optional[int]): Step count for the consumed forward.
            finished_routing_block_ids: (Dict[int, List[int]]): Block IDs for
                finished requests, saved before update_requests released them.
                Used for per-block routing reconstruction.
            finished_handoff_block_ids: Prompt KV block IDs retained for state handoff.
            finished_handoff_ssm_slots: Live SSM slots detached for state handoff.
            finished_handoff_decode_tokens: First sampled token and optional MTP proposals
                needed to resume directly from imported prefill state on decode.
            process_request_ids: Requests to process in this phase, or None for the full batch.
            record_step_latency: Reserve this step's latency entries before stop-word trimming.

        Returns:
            Active request IDs, completed requests, and latency-entry starting
            offsets with pre-trim token counts for the later timing update.
        """
        active_request_ids: list[int] = []
        finished_request_ids = set(finished_request_ids.tolist())
        finished_requests: list[DynamicInferenceRequest] = []
        tpot_updates = {}

        log_probs_iter = log_probs if log_probs else repeat(None)
        block_allocator = self.context.kv_block_allocator

        # Pre-compute step-level block stats (before the per-request loop)
        if self.track_generated_token_events:
            blocks_allocated = block_allocator.pool_size - block_allocator.pool_avail
            if block_allocator.enable_prefix_caching:
                block_ref_counts = block_allocator.pc_state.block_ref_counts
                blocks_hashed_active = int((block_ref_counts > 0).sum().item())
                blocks_ref_count = block_ref_counts.sum().item()
            else:
                blocks_hashed_active = blocks_allocated
                blocks_ref_count = None

        # When accepted_tokens is None (no speculative decoding), use repeat([]) to provide
        # empty lists for each request, so the zip produces the correct number of iterations
        accepted_tokens_iter = repeat([]) if accepted_tokens is None else accepted_tokens.tolist()

        # Convert the step's request IDs once, then batch-prepare handoff metadata for
        # finished requests using the KV blocks retained before context cleanup.
        request_id_list = request_ids.tolist()
        handoff_blocks_by_request = finished_handoff_block_ids or {}
        handoff_ssm_slots_by_request = finished_handoff_ssm_slots or {}
        handoff_log_probs_by_request = {}
        # Save the sampled continuation token before prefill result trimming.
        if log_probs:
            for request_id, request_log_probs in zip(request_id_list, log_probs):
                if request_id in finished_request_ids and request_log_probs:
                    handoff_log_probs_by_request[request_id] = [float(request_log_probs[-1])]
        prepared_handoff_metadata = self._prepare_handoff_metadata_batch(
            [
                (
                    self.get_request(request_id),
                    handoff_blocks_by_request.get(request_id, []),
                    handoff_ssm_slots_by_request.get(request_id),
                )
                for request_id in request_id_list
                if request_id in finished_request_ids
                and (process_request_ids is None or request_id in process_request_ids)
            ],
            finished_handoff_decode_tokens or {},
            handoff_log_probs_by_request,
        )

        for req_idx, (request_id, tokens, accepted_tokens_list, request_log_probs) in enumerate(
            zip(request_id_list, sample.tolist(), accepted_tokens_iter, log_probs_iter)
        ):
            if process_request_ids is not None and request_id not in process_request_ids:
                continue
            finished_entry = None

            # Ensure tokens is always a list for consistent handling
            if not isinstance(tokens, list):
                tokens = [tokens]

            request: DynamicInferenceRequest = self.get_request(request_id)

            if self.num_speculative_tokens > 0:
                accepted_tokens = list(filter(lambda tok: tok != -1, accepted_tokens_list))

                # The order `accepted_tokens + tokens` is correct here.
                # `accepted_tokens` contains the sequence of
                # successfully verified draft tokens. `tokens` (from `sample`) is the
                # brand new token generated by the target model based on that accepted prefix.
                # Therefore, the newly sampled token must go at the end of the sequence.
                tokens = accepted_tokens + tokens

            num_stop_word_trim = 0
            num_stop_word_prompt_score_trim = 0
            eos_mid_block_hit = False
            is_prefill = len(request.generated_tokens) == 0
            semantic_terminal_position = None
            accepted_token_count = len(accepted_tokens_list) - accepted_tokens_list.count(-1)
            if self.num_speculative_tokens > 0 and not is_prefill:
                boundaries = []
                eos_position = self._find_mid_block_eos(request, tokens)
                if eos_position is not None:
                    boundaries.append(eos_position)
                remaining = request.sampling_params.num_tokens_to_generate - len(
                    request.generated_tokens
                )
                if remaining <= len(tokens):
                    boundaries.append(max(-1, remaining - 1))
                if request.sampling_params.stop_words:
                    # The text before this step includes tokens retained in older
                    # checkpoint segments.
                    stop_match = self._find_stop_word_match(
                        request.sampling_params.stop_words,
                        self.requests[request_id].record.requests,
                        tokens,
                    )
                    if stop_match is not None:
                        boundaries.append(stop_match[0])
                semantic_terminal_position = min(boundaries) if boundaries else None
                if request_id in self.stop_word_being_finished_ids:
                    semantic_terminal_position = -1
            if request_id != consumed_chunked_prefill_request_id:
                tokens, request_log_probs, eos_mid_block_hit = self._truncate_at_mid_block_eos(
                    request, tokens, request_log_probs, top_n_logprobs, req_idx
                )

                # Skip appending token for requests being finished due to stop words
                # (they already have their final token from the previous step)
                # If the request already has more tokens, then we only append as much as is necessary
                if (
                    len(request.generated_tokens) + len(tokens)
                    >= request.sampling_params.num_tokens_to_generate
                ):
                    keep = request.sampling_params.num_tokens_to_generate - len(
                        request.generated_tokens
                    )
                    num_tokens_before_trim = len(tokens)
                    tokens = tokens[:keep]
                    # Drop only the excess *trailing* log probs / top-n so the counts stay
                    # in sync. We must trim from the end, not the front: on a prefill step
                    # request_log_probs covers the whole prompt and is laid out as
                    # [<prompt log probs...>, <sampled token log prob>], so front-slicing
                    # (e.g. [:keep] with keep == 0 when num_tokens_to_generate == 0) would
                    # discard the prompt log probs that echo+logprobs requests need. In a
                    # decode step all entries are generated, so trailing == front-equivalent.
                    num_dropped = num_tokens_before_trim - len(tokens)
                    if num_dropped > 0:
                        if request_log_probs is not None:
                            request_log_probs = request_log_probs[:-num_dropped]
                        if top_n_logprobs is not None and req_idx in top_n_logprobs:
                            top_n_logprobs[req_idx] = top_n_logprobs[req_idx][:-num_dropped]
                if eos_mid_block_hit:
                    eos_mid_block_hit = bool(tokens) and tokens[-1] in self._terminating_token_ids(
                        request
                    )
                if request_id not in self.stop_word_being_finished_ids:
                    is_first_token = len(request.generated_tokens) == 0
                    request.generated_tokens += tokens
                    first_token_event = None
                    if self.track_generated_token_events:
                        for token in tokens:
                            if block_allocator.enable_prefix_caching:
                                event = request.add_event_generated_token(
                                    token,
                                    blocks_total=block_allocator.pool_size,
                                    blocks_hashed_total=blocks_allocated,
                                    blocks_hashed_active=blocks_hashed_active,
                                    blocks_ref_count=blocks_ref_count,
                                    pre_fwd_active_token_count=pre_fwd_active_token_count,
                                    pre_fwd_step_count=pre_fwd_step_count,
                                )
                            else:
                                event = request.add_event_generated_token(
                                    token,
                                    blocks_total=block_allocator.pool_size,
                                    blocks_hashed_total=blocks_allocated,
                                    blocks_hashed_active=blocks_hashed_active,
                                    pre_fwd_active_token_count=pre_fwd_active_token_count,
                                    pre_fwd_step_count=pre_fwd_step_count,
                                )
                            if first_token_event is None:
                                first_token_event = event
                    if is_first_token and tokens:
                        if not self.track_generated_token_events:
                            first_token_event = DynamicInferenceEvent(
                                type=DynamicInferenceEventType.GENERATED_TOKEN,
                                payload={"token_id": tokens[0]},
                            )
                        request.ttft = (
                            first_token_event.timestamp - request.event_add_engine.timestamp
                        )
                    if record_step_latency and tokens:
                        # Reserve entries now so stop-word trimming sees the original
                        # token-aligned layout. Fill the measured latency before publication.
                        tpot_updates[request_id] = (len(request.tpot), len(tokens))
                        request.tpot.extend([0.0] * len(tokens))

                # Check for stop words (after token is appended).
                # With speculative decoding, a stop word may end before the last
                # appended token. The check truncates generated_tokens in-place and
                # returns how many trailing tokens were removed so we can also trim
                # the corresponding log probs below.
                num_new_tokens = (
                    len(tokens) if request_id not in self.stop_word_being_finished_ids else 0
                )
                stop_word_hit, num_stop_word_trim, num_stop_word_prompt_score_trim = (
                    self._check_stop_words_for_request_post_append(
                        request,
                        record=self.requests[request_id].record,
                        num_new_tokens=num_new_tokens,
                    )
                )

                # Record tokens emitted (and kept) this step so a client can reconstruct
                # per-step acceptance lengths. Runs AFTER the stop-word check, which may
                # truncate the last step in place, so subtract the trim to keep the list
                # summing to `generated_length`. The same reason excludes a consumed chunked
                # prefill: it samples tokens that are never appended. Spec decoding only.
                if (
                    self.num_speculative_tokens > 0
                    and request_id != consumed_chunked_prefill_request_id
                    and request_id not in self.stop_word_being_finished_ids
                ):
                    emitted = len(tokens) - num_stop_word_trim
                    if emitted > 0:
                        request.acceptance_step_lengths.append(emitted)
                    else:
                        # A stop sequence can reach back past this step's tokens, removing ones
                        # earlier entries already counted. Unwind them so the list keeps summing
                        # to `generated_length`; a client reconstructing acceptance from it
                        # would otherwise read a length longer than the output.
                        residual = -emitted
                        while residual > 0 and request.acceptance_step_lengths:
                            last = request.acceptance_step_lengths[-1]
                            if last > residual:
                                request.acceptance_step_lengths[-1] = last - residual
                                residual = 0
                            else:
                                residual -= last
                                request.acceptance_step_lengths.pop()

                # Track per-position acceptance statistics for logging.
                # Skip prefill requests: MTP heads only propose speculative tokens
                # for decode requests, so counting prefill requests would inflate
                # the denominator and artificially deflate the acceptance rate.
                if not is_prefill and self.num_speculative_tokens > 0:
                    actual_proposed = self._get_usable_speculative_proposal_count(
                        self.num_speculative_tokens,
                        accepted_token_count,
                        semantic_terminal_position,
                    )
                    if actual_proposed > 0:
                        self._spec_tokens_proposed_per_pos[:actual_proposed] += 1
                        accepted_t = torch.tensor(accepted_tokens_list[:actual_proposed])
                        self._spec_tokens_accepted_per_pos[:actual_proposed] += (
                            accepted_t != -1
                        ).long()

                if (
                    stop_word_hit or eos_mid_block_hit
                ) and not request.sampling_params.do_kv_handoff:
                    request.finish_reason = "stop"

                if request_id in finished_request_ids:
                    self._set_finish_reason(request)
                    # Reconstruct routing from per-block storage before popping.
                    if finished_routing_block_ids and request_id in finished_routing_block_ids:
                        block_ids = finished_routing_block_ids[request_id]
                        total_tokens = len(request.prompt_tokens) + len(request.generated_tokens)
                        routing_replay = self.context.kv_block_allocator.routing_replay
                        request.routing_indices = routing_replay.reconstruct_routing_from_blocks(
                            block_ids, total_tokens - 1
                        )

                    # Request finished by normal means (termination_id, max_length, or stop word from previous step)
                    request.generated_length = len(request.generated_tokens)
                    request.status = Status.COMPLETED
                    # Keep handoff blocks only when the request needs them.
                    handoff_blocks = handoff_blocks_by_request.get(request_id, [])
                    if request.sampling_params.do_kv_handoff:
                        self._capture_handoff_meta(
                            request, prepared_handoff_metadata.get(request_id)
                        )
                    # A prefill-role engine may also serve regular requests; release the
                    # temporary state ownership when no handoff was requested.
                    elif handoff_blocks or request_id in handoff_ssm_slots_by_request:
                        self._release_pinned_handoff_blocks(handoff_blocks)
                        self._release_pinned_handoff_ssm_slot(
                            handoff_ssm_slots_by_request.get(request_id)
                        )
                    finished_entry = self.requests[request_id]
                elif stop_word_hit or eos_mid_block_hit:
                    # Stop word or mid-speculative-block EOS detected - mark for removal in
                    # next step's bookkeeping. Don't pop yet; let the next step handle it
                    # properly via callback. Both share this deferred-finish channel
                    # because the context still has the request active at this point.
                    self.stop_word_finished_request_ids.add(request_id)
                    active_request_ids.append(request_id)
                else:
                    active_request_ids.append(request_id)
            else:
                # The chunked prefill produces useless tokens
                # so we are not appending them to the generated tokens.
                # Additionally, chunked prefill request do not finish.
                active_request_ids.append(request_id)

            # When a stop word was found mid-speculative-batch, trim log probs
            # and top_n_logprobs to match the truncated generated_tokens.
            num_stop_word_score_trim = num_stop_word_trim + num_stop_word_prompt_score_trim
            if num_stop_word_score_trim > 0:
                if request_log_probs is not None:
                    request_log_probs = request_log_probs[:-num_stop_word_score_trim]
                if top_n_logprobs is not None and req_idx in top_n_logprobs:
                    top_n_logprobs[req_idx] = top_n_logprobs[req_idx][:-num_stop_word_score_trim]

            # Cached rows that precede this step's rows go first.
            self._place_cached_prompt_log_probs(request)

            # Process requested log_probs (unified for both regular and chunked prefill)
            # Skip for requests being finished due to stop words — tokens are not
            # appended for these requests, so log probs must also be skipped to keep
            # the two lists in sync.
            if (
                request.sampling_params.return_log_probs
                and request_id not in self.stop_word_being_finished_ids
            ):
                assert (
                    request_log_probs is not None
                ), f"Request {request_id} requested log probs, but none were produced."
                # Initialize lists if they don't exist
                if not request.prompt_log_probs:
                    request.prompt_log_probs = []
                if not request.generated_log_probs:
                    request.generated_log_probs = []

                is_chunked_prefill = request_id == consumed_chunked_prefill_request_id
                is_prefill = len(request.generated_log_probs) == 0

                if request.sampling_params.skip_prompt_log_probs:
                    # We only want decode log probs.
                    if is_chunked_prefill:
                        pass
                    elif is_prefill:
                        if request.generated_tokens and len(request_log_probs) > 0:
                            request.generated_log_probs.append(request_log_probs[-1])
                    else:
                        request.generated_log_probs.extend(request_log_probs)
                else:
                    # Split log probs between prompt and generated based on remaining prompt slots.
                    prompt_length = len(request.prompt_tokens)
                    total_accumulated = len(request.prompt_log_probs) + len(
                        request.generated_log_probs
                    )
                    remaining_prompt_slots = max(0, prompt_length - 1 - total_accumulated)
                    split_idx = min(remaining_prompt_slots, len(request_log_probs))

                    if split_idx > 0:
                        request.prompt_log_probs.extend(request_log_probs[:split_idx])
                    if split_idx < len(request_log_probs):
                        request.generated_log_probs.extend(request_log_probs[split_idx:])

            # Process top_n_logprobs if available (unified for both regular and chunked prefill)
            # Same stop-word guard as log probs above.
            if (
                top_n_logprobs is not None
                and req_idx in top_n_logprobs
                and request_id not in self.stop_word_being_finished_ids
                and not (
                    request_id == consumed_chunked_prefill_request_id
                    and request.sampling_params.skip_prompt_log_probs
                )
            ):
                # Initialize lists if they don't exist
                if request.prompt_top_n_logprobs is None:
                    request.prompt_top_n_logprobs = []
                if request.generated_top_n_logprobs is None:
                    request.generated_top_n_logprobs = []

                top_n_data_list = top_n_logprobs[req_idx]
                prompt_length = len(request.prompt_tokens)

                # Process each token's top-n logprobs
                for top_n_values, top_n_indices in top_n_data_list:
                    logit_dict = {}
                    for logprob, logprob_index in zip(
                        top_n_values.cpu().tolist(), top_n_indices.cpu().tolist()
                    ):
                        key = self.controller.tokenizer.detokenize([logprob_index])
                        logit_dict[key] = logprob

                    # Simple decision: check total count accumulated so far
                    total_accumulated = len(request.prompt_top_n_logprobs) + len(
                        request.generated_top_n_logprobs
                    )

                    # If skip_prompt_log_probs is False and we haven't reached prompt end,
                    # append to prompt_top_n_logprobs. Otherwise append to generated_top_n_logprobs.
                    if (
                        not request.sampling_params.skip_prompt_log_probs
                        and total_accumulated < prompt_length - 1
                    ):
                        request.prompt_top_n_logprobs.append(logit_dict)
                    else:
                        request.generated_top_n_logprobs.append(logit_dict)

            # Cached rows that follow this step's rows, i.e. the skipped start of
            # the next chunk, go after them.
            self._place_cached_prompt_log_probs(request)

            # Both record.merge() and coordinator streaming read original prompt
            # scores from record[0], so repair it as soon as recomputation completes.
            self._promote_recomputed_prompt_scores(self.requests[request_id])

            # Merge only after the final token's scores and metadata have been applied.
            if finished_entry is not None:
                finished = self._finalize_request(finished_entry)
                if request_id in tpot_updates:
                    start, count = tpot_updates[request_id]
                    tpot_updates[request_id] = (
                        len(finished.tpot) - len(request.tpot) + start,
                        count,
                    )
                finished_requests.append(finished)

        return active_request_ids, finished_requests, tpot_updates

    def _finalize_finished_requests(
        self,
        completed_requests: Dict[int, Tuple[DynamicInferenceRequest, Optional[Tuple[int, int]]]],
        context_state: Dict,
        record_step_latency: bool,
        **output,
    ) -> None:
        """Finalize only completed rows before their context storage is released.

        Args:
            completed_requests: Step-owned results and pending latency entries.
            context_state: Metadata describing the consumed forward.
            record_step_latency: Whether this step will have a measured latency.
            **output: Sampled tokens, scores, finished IDs, and retained handoff state.
        """
        finished_ids = set(output["finished_request_ids"].tolist())
        if not finished_ids:
            return
        _, finished, tpot_updates = self._process_request_outputs(
            **output,
            consumed_chunked_prefill_request_id=context_state["chunked_prefill_request_id"],
            pre_fwd_active_token_count=context_state["active_token_count"],
            pre_fwd_step_count=context_state["step_count"],
            process_request_ids=finished_ids,
            record_step_latency=record_step_latency,
        )
        for request in finished:
            completed_requests[request.request_id] = (request, tpot_updates.get(request.request_id))

    def post_process_requests(
        self,
        request_ids: torch.Tensor,
        finished_request_ids: torch.Tensor,
        evict_request_ids: torch.Tensor,
        step_time: float,
        sample: torch.Tensor,
        accepted_tokens: torch.Tensor,
        log_probs: torch.Tensor,
        consumed_chunked_prefill_request_id: int,
        top_n_logprobs: Optional[Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        pre_fwd_active_token_count: Optional[int] = None,
        pre_fwd_step_count: Optional[int] = None,
        finished_routing_block_ids: Optional[Dict[int, list[int]]] = None,
        finished_handoff_block_ids: Optional[Dict[int, list[int]]] = None,
        finished_handoff_ssm_slots: Optional[Dict[int, int]] = None,
        finished_handoff_decode_tokens: Optional[Dict[int, list[int]]] = None,
        completed_requests: Optional[
            Dict[int, Tuple[DynamicInferenceRequest, Optional[Tuple[int, int]]]]
        ] = None,
    ) -> Tuple[List[int], List[DynamicInferenceRequest]]:
        """Process survivors and publish completed results after a controller step.

        Args:
            request_ids: IDs in the consumed forward's row order.
            finished_request_ids: IDs completed by the controller.
            evict_request_ids: IDs to checkpoint and requeue.
            step_time: Measured step latency, or zero on non-logging steps.
            sample: Sampled tokens in consumed row order.
            accepted_tokens: Accepted MTP tokens, or None.
            log_probs: Selected-token scores per request, or None.
            consumed_chunked_prefill_request_id: Partial-chunk ID, or -1.
            top_n_logprobs: Optional top-n scores by consumed row.
            pre_fwd_active_token_count: Consumed forward's token count.
            pre_fwd_step_count: Consumed forward's step count.
            finished_routing_block_ids: Block lists for results not finalized early.
            finished_handoff_block_ids: Retained handoff KV blocks.
            finished_handoff_ssm_slots: Detached handoff SSM slots.
            finished_handoff_decode_tokens: Tokens for resuming the handed-off request.
            completed_requests: Results assembled by the pre-release callback and
                pending latency entries. Futures are published here, not in the callback.

        Returns:
            Active request IDs and completed requests.
        """
        finished_ids = finished_request_ids.tolist()
        if evict_request_ids is not None:
            self.evicted_request_count += evict_request_ids.numel()
        if self.num_speculative_tokens > 0 and accepted_tokens is not None:
            self._spec_steps += 1

        # Completed rows were already processed before lifecycle cleanup.
        completed_requests = completed_requests or {}
        active_request_ids, finished_requests, tpot_updates = self._process_request_outputs(
            request_ids,
            finished_request_ids,
            sample,
            accepted_tokens,
            log_probs,
            consumed_chunked_prefill_request_id,
            top_n_logprobs,
            pre_fwd_active_token_count,
            pre_fwd_step_count,
            finished_routing_block_ids,
            finished_handoff_block_ids,
            finished_handoff_ssm_slots,
            finished_handoff_decode_tokens,
            process_request_ids=(
                set(request_ids.tolist()) - completed_requests.keys()
                if completed_requests
                else None
            ),
            record_step_latency=step_time > 0,
        )
        for request_id, (request, timing_update) in completed_requests.items():
            finished_requests.append(request)
            if timing_update is not None:
                tpot_updates[request_id] = timing_update
        finished_by_id = {request.request_id: request for request in finished_requests}
        finished_requests = [finished_by_id[request_id] for request_id in finished_ids]

        # Timing is only known after controller execution; preserve sparse TPOT samples.
        for request_id, (start, count) in tpot_updates.items():
            request = (
                finished_by_id[request_id]
                if request_id in finished_by_id
                else self.get_request(request_id)
            )
            retained = max(0, len(request.tpot) - start)
            request.tpot[start:] = [step_time / count] * retained if step_time > 0 else []
        for request in finished_requests:
            self._complete_request(self.requests.pop(request.request_id), request)

        # Handle evicted requests.
        if evict_request_ids is not None and evict_request_ids.numel() > 0:

            evict_request_ids = evict_request_ids.tolist()

            # Insert into waiting_request_ids after any chunk prefill request.
            self.waiting_request_ids.extendleft(evict_request_ids)
            if self.context.chunked_prefill_request_id != -1:
                chunked_prefill_id = self.waiting_request_ids[len(evict_request_ids)]
                del self.waiting_request_ids[len(evict_request_ids)]
                self.waiting_request_ids.appendleft(chunked_prefill_id)

            # Checkpoint requests (i.e., prompt += generations) + add eviction event.
            for request_id in evict_request_ids:
                self.requests[request_id].record.checkpoint()
                self.get_request(request_id).add_event_evict()

        # Clear the stop word being finished set after processing
        self.stop_word_being_finished_ids.clear()

        return active_request_ids, finished_requests

    def _get_and_clear_stop_word_finished_ids(self, active_request_ids: list[int]) -> set[int]:
        """Get and clear the set of request IDs that should be finished due to stop words.

        This callback is called from the controller during bookkeeping to get request IDs
        that were detected as hitting stop words in the previous step's post_process_requests.

        Args:
            active_request_ids: List of currently active request IDs.

        Returns:
            Set of request IDs from active_request_ids that should be marked as finished.
        """
        if not self.stop_word_finished_request_ids:
            return set()

        # Find which stop word finished IDs are in the current active requests
        result = self.stop_word_finished_request_ids & set(active_request_ids)
        # Partial prefill cannot finish; preserve its stop until the final chunk.
        result.discard(self.context.chunked_prefill_request_id)
        # Move to "being finished" set so post_process_requests can skip the extra token
        self.stop_word_being_finished_ids = result
        # Clear the IDs that we're returning (they'll be marked as finished)
        self.stop_word_finished_request_ids -= result
        return result

    def _set_finish_reason(self, request: DynamicInferenceRequest) -> None:
        """Record final termination semantics without re-inferring them in clients."""
        if request.finish_reason is not None or request.sampling_params.do_kv_handoff:
            return
        is_stop = request.request_id in self.stop_word_being_finished_ids or (
            bool(request.generated_tokens)
            and request.generated_tokens[-1] in self._terminating_token_ids(request)
        )
        request.finish_reason = "stop" if is_stop else "length"

    def _terminating_token_ids(self, request: DynamicInferenceRequest) -> frozenset:
        """Token ids that end generation for this request.

        The CPU-side counterpart of the controller's per-step tensor check, resolved
        through the controller, including explicit request stop ids.
        Disabling model EOS (`ignore_eos`) does not disable explicit stops.

        Args:
            request (DynamicInferenceRequest): Request to resolve ids for.

        Returns:
            frozenset: Model EOS ids (unless disabled) and explicit request stop ids.
        """
        return self.controller.terminating_token_ids(
            request.sampling_params.termination_id,
            stop_token_ids=request.sampling_params.stop_token_ids,
        )

    def _truncate_at_mid_block_eos(
        self,
        request: DynamicInferenceRequest,
        tokens: list[int],
        request_log_probs: Optional[list],
        top_n_logprobs: Optional[Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]],
        req_idx: int,
    ) -> Tuple[list, Optional[list], bool]:
        """Drop everything a speculative step emitted after an EOS.

        An EOS can land on an *accepted* speculative token rather than on the step's
        last token, which is the only one the controller's termination check sees
        (`sampled_tokens_cpu` is the target model's own sample at the last accepted
        position). Accepted tokens are verified target tokens, not rolled-back drafts,
        so an EOS among them is real and must end the request -- otherwise the rest of
        the block, plus every later step, is emitted after EOS. This mirrors the
        stop-word check, which truncates a stop sequence that ends mid-block.

        Trailing log probs / top-n are trimmed to match, keeping them aligned with
        `tokens`. `top_n_logprobs` is trimmed in place; log probs are returned.

        Args:
            request (DynamicInferenceRequest): Request the tokens belong to.
            tokens (list[int]): Tokens emitted by this step, in order.
            request_log_probs (Optional[list]): This step's log probs, or None.
            top_n_logprobs (Optional[Dict]): Per-request top-n log probs, or None.
            req_idx (int): This request's index into `top_n_logprobs`.

        Returns:
            Tuple[list, Optional[list], bool]: Truncated tokens, truncated log probs,
            and whether an EOS was found (the caller defers the finish by a step).
        """
        eos_idx = self._find_mid_block_eos(request, tokens)
        if eos_idx is None:
            return tokens, request_log_probs, False

        num_trim = len(tokens) - (eos_idx + 1)
        if num_trim > 0:
            if request_log_probs is not None:
                request_log_probs = request_log_probs[:-num_trim]
            if top_n_logprobs is not None and req_idx in top_n_logprobs:
                top_n_logprobs[req_idx] = top_n_logprobs[req_idx][:-num_trim]
        return tokens[: eos_idx + 1], request_log_probs, True

    def _find_mid_block_eos(
        self, request: DynamicInferenceRequest, tokens: list[int]
    ) -> Optional[int]:
        """Locate an explicit stop token or a speculative-block model EOS.

        Model EOS is scanned when a step emits more than one token. Explicit
        request stop tokens are also checked for single-token steps, since the
        controller does not hold their variable-length sets. Its EOS check inspects
        just the step's last token,
        so an EOS on an accepted draft position is otherwise missed and generation runs
        past it. A single-token step was already checked by the controller, and a request
        the controller has already finished does not reach here as unfinished.

        Args:
            request (DynamicInferenceRequest): Request the tokens belong to.
            tokens (list[int]): Tokens emitted by this step, in order.

        Returns:
            Optional[int]: Index of the first EOS in `tokens`, or None if there is none.
        """
        if not tokens or request.request_id in self.stop_word_being_finished_ids:
            return None
        if len(tokens) == 1:
            # Model EOS was checked by the controller. Explicit request stops
            # are handled here, including the non-speculative single-token path.
            return 0 if tokens[0] in (request.sampling_params.stop_token_ids or ()) else None
        terminating_ids = self._terminating_token_ids(request)
        if not terminating_ids:
            return None
        for idx, token in enumerate(tokens):
            if token in terminating_ids:
                return idx
        return None

    def _check_stop_words_for_request_post_append(
        self,
        request: DynamicInferenceRequest,
        *,
        record: Optional[DynamicInferenceRequestRecord] = None,
        num_new_tokens: Optional[int] = None,
    ) -> Tuple[bool, int, int]:
        """Check if a request should stop due to stop words (after token is appended).

        This method is called from post_process_requests after the token has already
        been appended to request.generated_tokens. In the speculative decoding case,
        multiple tokens may have been appended at once. If a stop word is found in the
        middle of the speculative tokens, the trailing tokens after the stop word are
        truncated from generated_tokens.

        With speculative decoding, multiple tokens are appended at once. The stop word
        may end before the last appended token, leaving extra tokens that must be
        trimmed. When this happens, generated_tokens is truncated in-place and the
        number of trimmed tokens is returned so the caller can also trim log probs.

        Stop words match the generated text (see `_find_stop_word_match`), and tokens
        are trimmed whole: the output keeps the tokens through the one that completes
        the stop word, or with the stop word removed, the tokens before the one in which
        it begins. When the request's last token ends it, no later token can complete a
        split character, so a trailing U+FFFD is matched as text.

        Args:
            request: The request to check.
            record: Full checkpoint history for the request. Supplying the record
                lets stop sequences span checkpoint boundaries.
            num_new_tokens: Number of tokens appended in the current step. The
                returned trim count is limited to these tokens so the caller can
                trim pending log-probability results without deleting prompt data.

        Returns:
            Tuple of (stop_word_hit, num_new_tokens_trimmed,
            num_recomputed_prompt_scores_trimmed):
                stop_word_hit: True if the generated sequence contains a stop word.
                num_new_tokens_trimmed: Number of current-step tokens removed
                    from the end of generated_tokens.
                num_recomputed_prompt_scores_trimmed: Number of prompt-score
                    entries corresponding to stripped tokens from older
                    checkpoint segments.
        """
        if not request.sampling_params.stop_words:
            return False, 0, 0

        segments = record.requests if record is not None else [request]
        if record is not None:
            assert record[-1] is request

        # Legacy direct callers do not have pending score tensors to align and
        # expect the complete token trim count. The engine path always supplies
        # num_new_tokens.
        engine_call = num_new_tokens is not None
        endpoint_count = num_new_tokens if engine_call else self.num_speculative_tokens + 1
        pending_token_count = num_new_tokens if engine_call else len(request.generated_tokens)
        step_tokens = self._generated_token_suffix(segments, endpoint_count)
        tpot_is_token_aligned = {
            id(segment): len(segment.tpot) == len(segment.generated_tokens) for segment in segments
        }

        def trim_segment_tail(
            segment: DynamicInferenceRequest, trim: int, *, trim_stored_scores: bool
        ) -> None:
            """Trim token-correlated state from one request segment."""
            if trim == 0:
                return

            removed_tokens = list(segment.generated_tokens[-trim:])
            segment.generated_tokens = segment.generated_tokens[:-trim]

            if trim_stored_scores:
                for key in ("generated_log_probs", "generated_top_n_logprobs"):
                    values = getattr(segment, key, None)
                    if values is not None:
                        setattr(segment, key, values[:-trim])

            # TPOT is intentionally sparse on non-logging steps. Trim it only
            # when it is demonstrably one value per generated token.
            if tpot_is_token_aligned[id(segment)]:
                segment.tpot = segment.tpot[:-trim]

            generated_event_indexes = [
                idx
                for idx, event in enumerate(segment.events)
                if event.type == DynamicInferenceEventType.GENERATED_TOKEN
            ]
            if generated_event_indexes:
                assert len(generated_event_indexes) >= trim
                indexes_to_remove = generated_event_indexes[-trim:]
                event_tokens = [
                    segment.events[idx].payload["token_id"] for idx in indexes_to_remove
                ]
                assert event_tokens == removed_tokens
                for idx in reversed(indexes_to_remove):
                    del segment.events[idx]

            if segment.generated_length is not None:
                segment.generated_length = len(segment.generated_tokens)

        # The request ends with its last token when that token reaches its token limit or
        # ends generation (an EOS or a stop token id): the rules by which the controller, the
        # speculative-step scan and a handoff admission end it.
        tokens = request.generated_tokens
        budget = request.sampling_params.num_tokens_to_generate
        final = bool(tokens) and (
            (budget is not None and len(tokens) >= budget)
            or tokens[-1] in self._terminating_token_ids(request)
        )

        # Search every endpoint produced in this step before mutating state.
        matched_stop = self._find_stop_word_match(
            request.sampling_params.stop_words,
            segments,
            step_tokens,
            num_appended=len(step_tokens),
            final=final,
        )
        if matched_stop is None:
            return False, 0, 0

        stop_position, stop_len = matched_stop
        trailing_token_count = len(step_tokens) - 1 - stop_position
        total_trim = (
            trailing_token_count
            if request.sampling_params.detokenize_stop_sequence
            else trailing_token_count + stop_len
        )
        pending_trim = min(total_trim, pending_token_count)
        if pending_trim > 0:
            trim_segment_tail(request, pending_trim, trim_stored_scores=False)

        # Any remainder belongs to tokens generated before this step. Remove
        # their already-stored result metadata from newest to oldest so merged
        # tokens, logprobs, and top-N values stay aligned.
        stored_trim = total_trim - pending_trim
        older_segment_trim = 0
        for segment in reversed(segments):
            if stored_trim == 0:
                break
            segment_trim = min(stored_trim, len(segment.generated_tokens))
            if segment_trim == 0:
                continue
            trim_segment_tail(segment, segment_trim, trim_stored_scores=True)
            if segment is not request:
                older_segment_trim += segment_trim
            stored_trim -= segment_trim
        assert stored_trim == 0, "Stop-word trim exceeds generated history."

        # Tokens from older checkpoint segments are duplicated at the end of
        # the active segment's cumulative prompt. Drop the same suffix so
        # terminal routing/serialization lengths describe the visible result.
        if older_segment_trim > 0:
            old_prompt_tokens = request.prompt_tokens
            old_remaining_prompt_tokens = request.remaining_prompt_tokens
            request.prompt_tokens = old_prompt_tokens[:-older_segment_trim]
            if old_remaining_prompt_tokens is not None:
                remaining_length = max(0, len(old_remaining_prompt_tokens) - older_segment_trim)
                request.remaining_prompt_tokens = (
                    request.prompt_tokens[-remaining_length:]
                    if remaining_length > 0
                    else request.prompt_tokens[:0]
                )

        prompt_score_trim = 0
        if older_segment_trim > 0 and not request.sampling_params.skip_prompt_log_probs:
            # Chunked prefill may already have stored some prompt scores. Remove
            # any suffix now outside the shortened prompt and ask the caller to
            # trim only the remainder from this step's pending score tensors.
            target_prompt_score_count = max(0, len(request.prompt_tokens) - 1)
            existing_prompt_score_count = len(request.prompt_log_probs or [])
            stored_prompt_score_trim = min(
                older_segment_trim, max(0, existing_prompt_score_count - target_prompt_score_count)
            )
            if stored_prompt_score_trim > 0:
                request.prompt_log_probs = request.prompt_log_probs[:-stored_prompt_score_trim]
                if request.prompt_top_n_logprobs is not None:
                    request.prompt_top_n_logprobs = request.prompt_top_n_logprobs[
                        :-stored_prompt_score_trim
                    ]
            prompt_score_trim = older_segment_trim - stored_prompt_score_trim
        return True, pending_trim, prompt_score_trim
