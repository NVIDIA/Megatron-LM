# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from megatron.training.distillation.legacy.cached_logits_loss import LossFuncCallable
from megatron.training.distillation.legacy.logits_saver import LogitsSaverHooks
from megatron.training.distillation.loss import StudentLogitsCapture
from megatron.training.distillation.saver import (
    CorpusLogitsSaver,
    PairedLogitsSaver,
    check_logits_saver_failure,
    get_logits_saver,
)

__all__ = [
    "CorpusLogitsSaver",
    "LogitsSaverHooks",
    "LossFuncCallable",
    "PairedLogitsSaver",
    "StudentLogitsCapture",
    "check_logits_saver_failure",
    "get_logits_saver",
]
