# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import logging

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


def check_if_safe_class(tokenizer_class: MegatronTokenizerBase, trust_remote_class: bool = False):
    """Check if tokenizer class is safe to use."""
    if tokenizer_class not in SAFE_CLASSES:
        if not trust_remote_class:
            raise ValueError(
                f"Tokenizer class {tokenizer_class.__name__} is not safe to use. "
                "Please, set `trust_remote_class=True` to allow using remote class code. "
                "Or use one of the following classes: "
                f"{', '.join([cls.__name__ for cls in SAFE_CLASSES])} "
            )
