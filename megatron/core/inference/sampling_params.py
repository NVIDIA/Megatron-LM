# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar, List, Optional

# A temperature below this decodes greedily: its limit is the argmax, and dividing logits by
# a much smaller one overflows fp32.
GREEDY_TEMPERATURE = 1e-6


def is_no_op_top_k(top_k):
    """True where a top-k value does not truncate (top_k <= 0 is the disabled sentinel).

    Works on Python scalars and torch tensors alike.
    """
    return top_k <= 0


def is_no_op_top_p(top_p):
    """True where a top-p value does not truncate (0.0 sentinel, or >= 1.0 = full mass).

    Works on Python scalars and torch tensors alike.
    """
    return (top_p <= 0.0) | (top_p >= 1.0)


@dataclass
class SamplingParams:
    """Inference parameters sent along with the prompts.
    This class contains request-level attributes that control the sampling techniques used when
    generating text. This is distinct from megatron.core.inference.contexts.BaseInferenceContext,
        which is sets model-level
    inference attributes such as the maximum sequence length, and contains the KV cache.

    For an explanation of these parameters refer to this blog
    https://ivibudh.medium.com/a-guide-to-controlling-llm-model-output-exploring-top-k-top-p-and-
    temperature-parameters-ed6a31313910
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    return_log_probs: bool = False
    skip_prompt_log_probs: bool = False
    return_segments: bool = False  # Whether to return individually detokenized tokens
    num_tokens_to_generate: int = None
    num_tokens_total: Optional[int] = None  # Cannot set both this and num_tokens_to_generate
    termination_id: Optional[int] = None
    # Explicit token stops remain active even when model EOS stopping is disabled.
    stop_token_ids: Optional[List[int]] = None
    top_n_logprobs: int = 0
    return_prompt_top_n_logprobs: bool = False  # Deprecated field for backwards compatibility
    add_BOS: bool = False
    stop_words: Optional[List[str]] = (
        None  # List of strings that will stop generation when produced
    )
    detokenize_stop_sequence: bool = False  # Keep stop words and EOD in generated text
    # Limits on the stop lists, checked on construction: the engine checks every stop word and
    # stop token id of a request on every step it runs, so a long list slows the whole batch. A
    # request over a limit raises ValueError, which the HTTP server answers with 400. They are
    # class attributes, not request fields: set one on the class to change it in that process,
    # or to None to remove it.
    max_stop_words: ClassVar[Optional[int]] = 256
    max_stop_words_total_chars: ClassVar[Optional[int]] = 4096  # Summed over stop_words
    max_stop_token_ids: ClassVar[Optional[int]] = 1024
    # Echo prompt token ids back in the response. When False (default), the engine
    # drops prompt_tokens before serializing the finished request, saving the ZMQ
    # transmission cost for long prompts. Opt in when the client needs them.
    return_prompt_tokens: bool = False
    # When False, the DP coordinator skips detokenizing this request's output. The
    # coordinator is a single process serving every DP rank, so per-request work there
    # is a throughput ceiling; callers that can detokenize themselves (e.g. the HTTP
    # frontend, which is replicated) should set this to False.
    detokenize_generations: bool = True
    streaming: bool = False  # Emit incremental ENGINE_REPLY_PARTIAL frames.
    streaming_interval: int = 1  # Minimum unsent tokens per ENGINE_REPLY_PARTIAL.
    do_kv_handoff: bool = False  # Pin KV blocks and expose metadata for peer transfer.

    # Optional request-local RNG; independent of dynamic batch position.
    seed: Optional[int] = None

    # Greedy decoding: the lowest-index argmax of the logits, ignoring temperature, top_k and
    # top_p. Set it directly, or pass a temperature of 0 (below GREEDY_TEMPERATURE) or top_k=1;
    # `_normalize_filters` derives it from those, and once set it stays set.
    is_greedy: bool = False

    def __post_init__(self):
        """Validate parameters and maintain backward compatibility.

        Sets return_prompt_top_n_logprobs based on skip_prompt_log_probs and top_n_logprobs:
        - return_prompt_top_n_logprobs = not skip_prompt_log_probs and top_n_logprobs > 0
        """
        self._validate_stop_list_sizes()
        if self.stop_token_ids is not None:
            if not isinstance(self.stop_token_ids, list) or any(
                isinstance(token, bool) or not isinstance(token, int) or token < 0
                for token in self.stop_token_ids
            ):
                raise ValueError("stop_token_ids must be a list of nonnegative integers")
            self.stop_token_ids = sorted(set(self.stop_token_ids))
        self._validate_seed()
        self._normalize_filters()
        self._sync_prompt_logprobs_fields()
        self._validate_streaming_interval()

    def _validate_stop_list_sizes(self):
        """Enforce max_stop_words, max_stop_words_total_chars and max_stop_token_ids.

        Runs before the stop ids are type-checked and deduplicated, so an oversized list is
        refused without being scanned.
        """
        if self.stop_words:
            count = len(self.stop_words)
            if self.max_stop_words is not None and count > self.max_stop_words:
                raise ValueError(
                    f"stop_words must hold at most {self.max_stop_words} strings, got {count}"
                )
            if self.max_stop_words_total_chars is not None:
                total_chars = sum(len(word) for word in self.stop_words)
                if total_chars > self.max_stop_words_total_chars:
                    raise ValueError(
                        f"stop_words must hold at most {self.max_stop_words_total_chars} "
                        f"characters in total, got {total_chars}"
                    )
        if isinstance(self.stop_token_ids, list):
            count = len(self.stop_token_ids)
            if self.max_stop_token_ids is not None and count > self.max_stop_token_ids:
                raise ValueError(
                    f"stop_token_ids must hold at most {self.max_stop_token_ids} ids, got {count}"
                )

    def _validate_seed(self):
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("seed must be a nonnegative int64 or null")

    def _normalize_filters(self):
        """Derive `is_greedy`, and map no-op filter values to the disabled sentinels (top_k=0,
        top_p=0.0).

        A temperature below GREEDY_TEMPERATURE (the limit of temperature -> 0 is the argmax) or
        top_k=1 (top-1 keeps only the argmax) is greedy. top_p is never consulted, so a disabled
        top-p spelled 0.0 or 1.0 cannot change whether a request is greedy. A greedy request's
        filters read top_k=1 without top-p, as the HTTP front ends have always set them; its
        temperature is kept. The samplers read only `is_greedy`: the context gives greedy
        requests neutral sampling metadata.

        A top_k at or above the vocabulary is a no-op too; the engine, which knows the
        vocabulary, disables it when it admits the request.
        """
        try:
            temperature = float(self.temperature)
        except (TypeError, ValueError):
            temperature = math.nan
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be a finite number >= 0, got {self.temperature!r}")
        if temperature < GREEDY_TEMPERATURE or self.top_k == 1:
            self.is_greedy = True
        if self.is_greedy:
            self.top_k = 1
            self.top_p = 0.0
        if is_no_op_top_p(self.top_p):
            self.top_p = 0.0
        if is_no_op_top_k(self.top_k):
            self.top_k = 0

    def _sync_prompt_logprobs_fields(self):
        """Synchronize return_prompt_top_n_logprobs with skip_prompt_log_probs."""

        if self.return_prompt_top_n_logprobs:
            warnings.warn(
                "return_prompt_top_n_logprobs is deprecated, use skip_prompt_log_probs instead",
                DeprecationWarning,
            )
            assert (
                not self.skip_prompt_log_probs
            ), "return_prompt_top_n_logprobs requires skip_prompt_log_probs to be False"
        if self.top_n_logprobs > 0:
            self.return_prompt_top_n_logprobs = not self.skip_prompt_log_probs
        else:
            self.return_prompt_top_n_logprobs = False

    def _validate_streaming_interval(self):
        """Validate the minimum number of tokens emitted in a streaming delta."""
        if (
            isinstance(self.streaming_interval, bool)
            or not isinstance(self.streaming_interval, int)
            or self.streaming_interval < 1
        ):
            raise ValueError("streaming_interval must be an integer greater than or equal to 1")

    def add_attributes(self, attribute_value_pair: dict):
        """Utility to add more attributes to sampling params

        Use this method to pass in a custom dictionary to add more sampling parameter attributes.
        c = SamplingParams
        c.add_attributes({'min_length':4, 'eod_id':153})

        Args:
            attribute_value_pair (dict): A dictionary containing attributes as the key names and
            their values as the values.
        """
        for key, value in attribute_value_pair.items():
            setattr(self, key, value)

        # Synchronize fields after setting attributes
        self._validate_seed()
        self._normalize_filters()
        self._sync_prompt_logprobs_fields()
        self._validate_streaming_interval()

    def serialize(self) -> dict:
        """Return a dictionary that is msgpack-serializable."""
        return self.__dict__.copy()

    @classmethod
    def deserialize(cls, data: dict) -> "SamplingParams":
        """Construct SamplingParams from a msgpack-compatible dictionary."""
        obj = cls()
        obj.add_attributes(data)
        return obj
