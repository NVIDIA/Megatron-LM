# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

import logging
from typing import Optional

from megatron.core.tokenizers.text import MegatronTokenizerText
from megatron.core.tokenizers.vision import MegatronTokenizerVision

logger = logging.getLogger(__name__)

SAFE_CLASSES = [MegatronTokenizerText, MegatronTokenizerVision]


def has_gigatoken_support() -> bool:
    """Check if gigatoken library is installed."""
    try:
        import gigatoken

        return True
    except ModuleNotFoundError:
        return False


def init_gigatoken_from_hf(tokenizer: "AutoTokenizer", tokenizer_path: str) -> "HFCompat":
    """Initialize gigatoken tokenizer from Hugging Face."""
    if has_gigatoken_support():
        import gigatoken as gt

        logger.info(f"Restoring {tokenizer_path} tokenizer with gigatoken.")
        return gt.Tokenizer(tokenizer).as_hf()
    else:
        raise ModuleNotFoundError(
            "gigatoken library is not installed. "
            "Please, install gigatoken to use fast tokenizers: `pip install gigatoken`."
        )


def check_if_safe_class(
    tokenizer_class: "MegatronTokenizerBase" | str | None,
    trust_remote_class: bool = False,
    tokenizer_class_path: Optional[str] = None,
) -> None:
    """Check if tokenizer class is safe to use."""
    if tokenizer_class is None:
        return

    error_message = _get_error_message(tokenizer_class)
    # Require a real bool True: config paths may pass strings such as "false" or "0",
    # which are truthy and must not enable loading custom classes.
    trusted = trust_remote_class is True
    if not isinstance(tokenizer_class, str):
        if tokenizer_class not in SAFE_CLASSES:
            if not trusted:
                raise ValueError(error_message)
    else:
        assert tokenizer_class_path is not None
        if not any(
            tokenizer_class == cls.__name__ and tokenizer_class_path == cls.__module__
            for cls in SAFE_CLASSES
        ):
            if not trusted:
                raise ValueError(error_message)


def _get_error_message(tokenizer_class: "MegatronTokenizerBase" | str) -> str:
    """Get error message for unsafe tokenizer class."""
    if not isinstance(tokenizer_class, str):
        tokenizer_class = tokenizer_class.__name__

    return (
        f"Tokenizer class {tokenizer_class} is not safe to use. "
        "Please, set `trust_remote_class=True` to allow using remote class code. "
        "Or use one of the following classes: "
        f"{', '.join([cls.__name__ for cls in SAFE_CLASSES])} "
    )
