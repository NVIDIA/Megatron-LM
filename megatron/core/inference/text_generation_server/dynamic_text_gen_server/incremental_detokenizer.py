# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2025 The vLLM authors.

"""Incremental detokenization for OpenAI-compatible streaming responses."""

import itertools
import logging
import re
from typing import Any

from megatron.core.inference.utils import detokenize_tokens, model_eos_token_ids

logger = logging.getLogger(__name__)

_INVALID_PREFIX_ERROR = "Invalid prefix encountered"
# The decoder starts from at most this many of the prompt's last kept ids. They are enough to
# decode the first generated tokens as they read after the prompt (with or without a leading
# space), and they bound the cost of a long prompt, which would otherwise be decoded in full.
_PROMPT_CONTEXT_TOKENS = 8
# A ByteFallback byte piece, as the decoder recognizes it, and one that continues a character.
_BYTE_PIECE = re.compile(r"<0x[0-9A-Fa-f]{2}>")
_CONTINUATION_BYTE_PIECE = re.compile(r"<0x[89ABab][0-9A-Fa-f]>")


class HuggingFaceFastIncrementalDetokenizer:
    """Incrementally decode generated tokens with a Hugging Face fast tokenizer.

    This implementation follows vLLM's prompt-prefilled ``DecodeStream`` design.
    Streaming support is intentionally limited to Hugging Face fast tokenizers
    until equivalent incremental decoders exist for the other tokenizer backends.
    """

    def __init__(
        self, tokenizer: Any, prompt_token_ids: list[int], *, remove_eos: bool = True
    ) -> None:
        try:
            import tokenizers
            from transformers import PreTrainedTokenizerFast
        except ImportError as exc:
            raise ImportError(
                "Incremental detokenization requires the tokenizers and transformers packages."
            ) from exc

        self._tokenizers = tokenizers
        tokenizer_wrapper = getattr(tokenizer, "_tokenizer", None)
        huggingface_tokenizer = getattr(tokenizer_wrapper, "tokenizer", None)
        if not isinstance(huggingface_tokenizer, PreTrainedTokenizerFast):
            raise ValueError(
                "Streaming is currently supported only for Hugging Face fast tokenizers."
            )
        if not hasattr(self._tokenizers.decoders, "DecodeStream"):
            raise ValueError(
                "Streaming with Hugging Face fast tokenizers requires tokenizers>=0.22.0."
            )

        self._native_tokenizer = huggingface_tokenizer._tokenizer
        # Streaming must drop exactly what the non-streaming response drops, or its
        # concatenated deltas differ from `generated_text`. That is the tokens in the
        # tokenizer's special-tokens map (`all_special_ids`) and the trailing EOS ids
        # (`remove_EOD`), not every added token flagged `special`: chat models flag
        # their reasoning and tool-call markers (`<think>`, `</think>`,
        # `<tool_call>`) as special, and the reasoning and tool parsers need them.
        # `DecodeStream(skip_special_tokens=True)` would drop those markers too.
        self._remove_eos = remove_eos
        self._eos_token_ids = model_eos_token_ids(tokenizer)
        # An EOS id in the special-tokens map is dropped wherever it is, like any mapped
        # special token. Other EOS ids are held until a later token shows they are interior,
        # and only a trailing run is dropped, when `remove_eos` is set.
        self._skipped_token_ids = frozenset(huggingface_tokenizer.all_special_ids)
        self._pending_eos_token_ids: list[int] = []
        # The text the held EOS ids add after the decoded text, for `text_length`.
        self._pending_eos_text_length = 0
        # The decoder withholds an incomplete UTF-8 character until a later token
        # completes it. Track the withheld ids, and the last decoded ids as their context,
        # so `finish` can flush them like a batch decode.
        self._withheld_token_ids: list[int] = []
        self._context_token_ids = self._prompt_context(prompt_token_ids)
        self._decode_stream = self._new_decode_stream(self._context_token_ids)
        self._text_fragments: list[str] = []
        self._text_length = 0
        self._finished = False

    def _prompt_context(self, prompt_token_ids: list[int]) -> list[int]:
        """Return the prompt's last kept ids, trimmed to whole characters at both ends.

        `DecodeStream` takes the text of its starting ids as the prefix to remove only if that
        text does not end in U+FFFD (a cut character, or a literal one); otherwise its first
        fragment would repeat that text. A start in the middle of a character can turn a whole
        run of byte-fallback tokens into U+FFFD, so the context starts on a whole character too.

        The context stops at a negative id: a media position of a pre-expanded prompt (LLaVA's
        image sentinel is -200), which the tokenizer cannot decode. The text after it decodes
        on its own, as Megatron's multimodal tokenizer decodes it.
        """
        text_token_ids = itertools.takewhile(
            lambda token_id: token_id >= 0, reversed(prompt_token_ids)
        )
        kept = (token_id for token_id in text_token_ids if token_id not in self._skipped_token_ids)
        context = list(itertools.islice(kept, _PROMPT_CONTEXT_TOKENS))[::-1]
        while context and self._decode_text(context).startswith("\ufffd"):
            context.pop(0)
        while context and self._decode_text(context).endswith("\ufffd"):
            context.pop()
        return context

    def _decode_text(self, token_ids: list[int]) -> str:
        return self._native_tokenizer.decode(token_ids, skip_special_tokens=False)

    def _new_decode_stream(self, context_token_ids: list[int] | None = None):
        kwargs = {"skip_special_tokens": False}
        if context_token_ids is not None:
            kwargs["ids"] = context_token_ids
        return self._tokenizers.decoders.DecodeStream(**kwargs)

    def update(self, token_ids: list[int]) -> str:
        """Decode token IDs and return only newly stable text."""
        decode_ids = []
        newly_held = len(self._pending_eos_token_ids)
        for token_id in token_ids:
            if token_id in self._eos_token_ids:
                if token_id not in self._skipped_token_ids:
                    self._pending_eos_token_ids.append(token_id)
                continue
            # Any later token, even a filtered one, makes the held EOS ids interior, so only
            # a trailing run of EOS ids is left for `finish` to apply the removal policy to.
            decode_ids.extend(self._pending_eos_token_ids)
            self._pending_eos_token_ids.clear()
            self._pending_eos_text_length = newly_held = 0
            if token_id not in self._skipped_token_ids:
                decode_ids.append(token_id)
        delta = self._decode(decode_ids)

        # Decode each newly held id once, after the text and held ids before it, so it keeps
        # its spacing and a long run of held ids (with `ignore_eos`) costs linear time.
        held = self._pending_eos_token_ids
        for index in range(newly_held, len(held)):
            context = self._context_token_ids + self._withheld_token_ids
            context += held[max(0, index - _PROMPT_CONTEXT_TOKENS) : index]
            held_text = self._withheld_text(token_ids=held[index : index + 1], context=context)
            self._pending_eos_text_length += len(held_text)
        return delta

    def finish(self) -> str:
        """Resolve buffered EOS tokens and flush text the decoder still withholds."""
        if self._finished:
            return ""
        self._finished = True
        decode_ids = [] if self._remove_eos else self._pending_eos_token_ids
        self._pending_eos_token_ids = []
        self._pending_eos_text_length = 0
        return self._decode(decode_ids, flush=True)

    def _decode(self, token_ids: list[int], *, flush: bool = False) -> str:
        fragments = []
        for token_id in token_ids:
            fragment = self._decode_next(token_id)
            if fragment:
                fragments.append(fragment)
        if flush and self._withheld_token_ids:
            fragments.append(self._withheld_text())

        delta = "".join(fragments)
        if delta:
            self._text_fragments.append(delta)
            self._text_length += len(delta)
        return delta

    def _decode_next(self, token_id: int) -> str:
        withheld_text = ""
        restart = False
        try:
            fragment = self._decode_stream.step(self._native_tokenizer, token_id)
        except (OverflowError, TypeError):
            logger.exception("Encountered invalid token ID during streaming: %r", token_id)
            return ""
        except Exception as exc:
            if not str(exc).startswith(_INVALID_PREFIX_ERROR):
                raise
            logger.warning(
                "Resetting the incremental decoder after an invalid prefix for token ID %r.",
                token_id,
            )
            # Emit what the decoder withheld, then this token as it reads after them, and
            # restart the decoder from there. Decoding the token after the withheld ids keeps
            # its spacing even when no context precedes the byte run that broke the prefix.
            context = self._context_token_ids + self._withheld_token_ids
            withheld_text = self._withheld_text()
            fragment = self._withheld_text(token_ids=[token_id], context=context)
            self._context_token_ids = context
            restart = True
        if fragment:
            context = self._context_token_ids + self._withheld_token_ids + [token_id]
            context = context[-_PROMPT_CONTEXT_TOKENS:]
            self._context_token_ids = self._before_byte_run(context, leading=True)
            self._withheld_token_ids = []
        else:
            self._withheld_token_ids.append(token_id)
        if restart:
            self._decode_stream = self._new_decode_stream(self._context_token_ids)
        return withheld_text + (fragment or "")

    def _withheld_text(
        self, *, token_ids: list[int] | None = None, context: list[int] | None = None
    ) -> str:
        """Decode ids after their context as a batch decode would, e.g. a cut character as U+FFFD.

        By default, flush the ids the decoder withholds, after the decoded context.
        """
        if token_ids is None:
            token_ids, self._withheld_token_ids = self._withheld_token_ids, []
        if not token_ids:
            return ""
        if context is None:
            context = self._context_token_ids
        for candidate in (context, self._before_byte_run(context)):
            context_text = self._decode_text(candidate)
            text = self._decode_text(candidate + token_ids)
            if text.startswith(context_text):
                return text[len(context_text) :]
        return self._decode_text(token_ids)

    def _before_byte_run(self, token_ids: list[int], *, leading: bool = False) -> list[int]:
        """Drop a trailing run of byte-fallback pieces (`<0xNN>`).

        The ByteFallback decoder decodes a run of byte pieces as one, so withheld bytes after
        such a run can change how its bytes decode, and the context text is then no prefix.

        With `leading`, drop instead the continuation bytes (`<0x80>` to `<0xBF>`) that start
        the ids, so a context cut inside a character starts on a whole one. Otherwise the run
        it starts decodes to U+FFFD, which hides how withheld bytes after it decode.
        """
        pattern = _CONTINUATION_BYTE_PIECE if leading else _BYTE_PIECE

        def is_byte_piece(token_id: int) -> bool:
            return bool(pattern.fullmatch(self._native_tokenizer.id_to_token(token_id) or ""))

        if leading:
            return list(itertools.dropwhile(is_byte_piece, token_ids))
        return list(itertools.dropwhile(is_byte_piece, token_ids[::-1]))[::-1]

    @property
    def text(self) -> str:
        """Return all text emitted by the incremental decoder."""
        return "".join(self._text_fragments)

    @property
    def text_length(self) -> int:
        """Return the text offset of the next token: emitted text plus held EOS text."""
        return self._text_length + self._pending_eos_text_length


def detokenize_generated_tokens(
    tokenizer: Any,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    *,
    remove_eos: bool = True,
) -> str:
    """Decode a completed generation with the same prompt context used for streaming.

    Tokenizers may insert or withhold text at the prompt/generation boundary. A
    prompt-prefilled decoder therefore produces the authoritative generated suffix for
    Hugging Face fast tokenizers. Non-streaming-only tokenizer backends retain the
    established generated-token decoding behavior.
    """
    try:
        detokenizer = HuggingFaceFastIncrementalDetokenizer(
            tokenizer, prompt_token_ids, remove_eos=remove_eos
        )
    except (ImportError, TypeError, ValueError):
        return detokenize_tokens(
            tokenizer, generated_token_ids, remove_EOD=remove_eos, skip_special_tokens=True
        )
    return detokenizer.update(generated_token_ids) + detokenizer.finish()


def detokenize_after_prompt(
    tokenizer: Any,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    *,
    remove_eos: bool = True,
) -> str:
    """Decode a completed generation in one pass, as its text reads after the prompt.

    A decoder may read a sequence's first token differently from the same token after other
    text: a Llama 2 style decoder drops the space that starts the first word, so `▁world` reads
    "world" alone but " world" after "Hello". The generated ids are therefore decoded after the
    prompt context that streaming starts from, and that context's text is removed. Unlike
    `detokenize_generated_tokens`, which steps a decoder once per token, this decodes once, so a
    caller that finishes many requests on one thread (the DP coordinator) pays about what
    decoding the generated ids alone costs. Special tokens and trailing EOS ids are dropped as
    `detokenize_tokens` drops them. Tokenizers without a Hugging Face fast tokenizer decode the
    generated ids alone, as before.
    """
    try:
        detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_token_ids)
        context_token_ids = detokenizer._context_token_ids
    except (ImportError, TypeError, ValueError):
        context_token_ids = []
    if context_token_ids:
        context_text = detokenize_tokens(tokenizer, context_token_ids, remove_EOD=False)
        text = detokenize_tokens(
            tokenizer, context_token_ids + list(generated_token_ids), remove_EOD=remove_eos
        )
        if text.startswith(context_text):
            return text[len(context_text) :]
    return detokenize_tokens(tokenizer, generated_token_ids, remove_EOD=remove_eos)
