# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import logging
import math
import os
from typing import Optional

from megatron.core._rank_utils import safe_get_rank
from megatron.core.tokenizers import MegatronTokenizer

MEGATRON_TOKENIZERS = ['BertWordPieceLowerCase', 'BertWordPieceCase', 'GPT2BPETokenizer']

SP_TOKENIZERS = ['SentencePieceTokenizer', 'GPTSentencePieceTokenizer', 'Llama2Tokenizer']

SUPPORTED_TOKENIZERS = [
    'HuggingFaceTokenizer',
    'TikTokenizer',
    'MultimodalTokenizer',
    'NullTokenizer',
    'NullMultimodalTokenizer',
    'SFTTokenizer',
    *MEGATRON_TOKENIZERS,
    *SP_TOKENIZERS,
]

logger = logging.getLogger(__name__)


def load_chat_template(chat_template: Optional[str]) -> Optional[str]:
    """Resolve a ``--chat-template`` value into the template text.

    A value that names an existing file is read from that file. Any other value is the
    inline Jinja template itself, so it must contain Jinja markup ('{', '}' or a newline):
    one without markup is almost certainly a mistyped path, and installing it as the
    template would make that text the whole prompt of every conversation.

    Raises:
        ValueError: the value names no file and has no Jinja markup.
    """
    if chat_template is None:
        return None
    if os.path.isfile(chat_template):
        with open(chat_template) as f:
            return f.read()
    if not any(c in chat_template for c in "{}\n"):
        raise ValueError(
            f"Chat template {chat_template!r} is not an existing file and has no Jinja markup "
            "('{', '}' or a newline), so it is neither a template path nor an inline template."
        )
    return chat_template


def build_tokenizer(args, **kwargs):
    """Initialize tokenizer."""
    if args.tokenizer_type not in SUPPORTED_TOKENIZERS:
        raise ValueError(
            f"tokenizer_type {args.tokenizer_type} is not supported. "
            f"See list of available tokenizers: {SUPPORTED_TOKENIZERS}"
        )

    kwargs = {}
    tokenizer_library = None
    tokenizer_path = None
    if args.tokenizer_type in MEGATRON_TOKENIZERS:
        tokenizer_library = 'megatron'
        tokenizer_path = args.tokenizer_type
        kwargs['additional_special_tokens'] = args.special_tokens if args.special_tokens else []
        if tokenizer_path == 'BertWordPieceCase':
            special_tokens = {}
            special_tokens['additional_special_tokens'] = [f'<extra_id_{i}>' for i in range(100)]
            kwargs = special_tokens
        kwargs['vocab_file'] = args.vocab_file
        kwargs['merges_file'] = args.merge_file
        kwargs['use_fast'] = not args.tokenizer_hf_no_use_fast
        kwargs['trust_remote_code'] = args.trust_remote_code
        kwargs['include_special_tokens'] = not args.tokenizer_hf_no_include_special_tokens
        kwargs['use_gigatoken'] = args.use_gigatoken
    elif args.tokenizer_type in SP_TOKENIZERS:
        tokenizer_library = 'sentencepiece'
        tokenizer_path = args.tokenizer_model
        kwargs['chat_template'] = load_chat_template(args.chat_template)
        kwargs['ignore_extra_whitespaces'] = args.tokenizer_sentencepiece_ignore_extra_whitespaces
        kwargs['legacy'] = args.tokenizer_sentencepiece_legacy
        kwargs['special_tokens'] = args.special_tokens
    elif args.tokenizer_type == 'TikTokenizer':
        tokenizer_library = 'tiktoken'
        tokenizer_path = args.tokenizer_model
        kwargs['chat_template'] = load_chat_template(args.chat_template)
        if args.tiktoken_pattern:
            kwargs['pattern'] = args.tiktoken_pattern
        if args.vocab_size:
            kwargs['vocab_size'] = args.vocab_size
        kwargs['num_special_tokens'] = args.tiktoken_num_special_tokens
        kwargs['special_tokens'] = args.special_tokens
    elif args.tokenizer_type == 'HuggingFaceTokenizer':
        tokenizer_library = 'huggingface'
        tokenizer_path = args.tokenizer_model
        kwargs['chat_template'] = load_chat_template(args.chat_template)
        kwargs['vocab_file'] = args.vocab_file
        kwargs['merges_file'] = args.merge_file
        kwargs['additional_special_tokens'] = args.special_tokens if args.special_tokens else []
        kwargs['use_fast'] = not args.tokenizer_hf_no_use_fast
        kwargs['trust_remote_code'] = args.trust_remote_code
        kwargs['include_special_tokens'] = not args.tokenizer_hf_no_include_special_tokens
        kwargs['use_gigatoken'] = args.use_gigatoken
    elif args.tokenizer_type == 'MultimodalTokenizer':
        tokenizer_library = 'multimodal'
        tokenizer_path = args.tokenizer_model
        kwargs['prompt_format'] = args.tokenizer_prompt_format
        # Fall back to the pre-rename attribute name when the checkpoint or CLI
        # populated only args.special_tokens.
        kwargs['special_tokens'] = (
            getattr(args, 'tokenizer_special_tokens', None)
            or getattr(args, 'special_tokens', None)
            or []
        )
        kwargs['image_tag_type'] = args.image_tag_type
        kwargs['force_system_message'] = args.force_system_message
        kwargs['keep_history_thinking'] = getattr(args, 'tokenizer_keep_history_thinking', False)
        kwargs['use_gigatoken'] = args.use_gigatoken
    elif args.tokenizer_type == 'SFTTokenizer':
        tokenizer_library = 'sft'
        tokenizer_path = args.tokenizer_model
        kwargs['prompt_format'] = args.sft_tokenizer_prompt_format
        kwargs['use_gigatoken'] = args.use_gigatoken
    elif args.tokenizer_type in ['NullTokenizer', 'NullMultimodalTokenizer']:
        tokenizer_library = (
            'null-text' if args.tokenizer_type == 'NullTokenizer' else 'null-multimodal'
        )
        metadata = {'library': tokenizer_library}
        if args.vocab_size:
            kwargs['vocab_size'] = args.vocab_size
        if args.tokenizer_type == 'NullTokenizer':
            null_eod_id = getattr(args, 'null_tokenizer_eod_id', None)
            if null_eod_id is not None:
                kwargs['eod_id'] = null_eod_id
            null_pad_id = getattr(args, 'null_tokenizer_pad_id', None)
            if null_pad_id is not None:
                kwargs['pad_id'] = null_pad_id
        tokenizer = MegatronTokenizer.from_pretrained(
            metadata_path=metadata,
            trust_remote_class=getattr(args, 'trust_remote_class', False),
            **kwargs,
        )

        return tokenizer

    if args.metadata_path:
        metadata = args.metadata_path
    else:
        metadata = {'library': tokenizer_library}
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path=tokenizer_path,
        metadata_path=metadata,
        trust_remote_class=getattr(args, 'trust_remote_class', False),
        **kwargs,
    )

    return tokenizer


def vocab_size_with_padding(
    orig_vocab_size: int,
    make_vocab_size_divisible_by: int,
    tensor_model_parallel_size: int,
    logging_enabled=True,
):
    """Pad vocab size so it is divisible by model parallel size and
    still having GPU friendly size."""

    after = orig_vocab_size
    multiple = make_vocab_size_divisible_by * tensor_model_parallel_size
    after = int(math.ceil(after / multiple) * multiple)
    if safe_get_rank() == 0 and logging_enabled:
        logger.info(
            f' > padded vocab (size: {orig_vocab_size}) with '
            f'{after - orig_vocab_size} dummy tokens '
            f'(new size: {after})'
        )
    return after
