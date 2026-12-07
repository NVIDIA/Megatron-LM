# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration for producing or consuming an offline teacher-logits cache."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(kw_only=True)
class LogitsSaveConfig:
    """Teacher-side cache generation; independent of whether the model is frozen."""

    directory: str | None = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--logits-save-dir"]}}
    )
    """Directory or MSC URL to write teacher log-probability shards. Required."""

    top_k: int = 128
    """Maximum number of vocabulary entries to retain per token."""

    top_p: float | None = None
    """Optional nucleus threshold applied after top-k selection."""

    min_k: int = field(
        default=1, metadata={"argparse_meta": {"arg_names": ["--logits-save-top-p-min-k"]}}
    )
    """Minimum entries retained per token when top-p truncation is enabled."""

    dtype: Literal["fp16", "fp32"] = "fp16"
    """On-disk dtype of the retained log-probabilities."""

    inputs: bool = False
    """Select the dump format: False (default) writes V2 targets only; True writes
    V3 replay inputs and their paired targets. Setting corpus_source selects V3
    corpus dumping regardless of this flag."""

    corpus_source: str | None = field(
        default=None, metadata={"argparse_meta": {"metavar": "SOURCE"}}
    )
    """Write a V3 corpus source of this name under the directory: score the single
    training dataset once, in dataset order, with a frozen teacher. The run sizes itself
    to the source, ignoring the training iterations and split."""

    @property
    def paired_inputs(self) -> bool:
        """Whether this writer produces V3 paired samples."""
        return self.inputs or self.corpus_source is not None

    def validate(self) -> None:
        """Check cache settings before attaching model hooks."""
        if not self.directory:
            raise ValueError("teacher_save requires a directory.")
        if self.top_k < 1:
            raise ValueError("teacher_save.top_k must be positive.")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError("teacher_save.top_p must be in (0, 1].")
        if not 1 <= self.min_k <= self.top_k:
            raise ValueError("teacher_save.min_k must be between 1 and top_k.")
        if self.dtype not in ("fp16", "fp32"):
            raise ValueError("teacher_save.dtype must be fp16 or fp32.")


@dataclass(kw_only=True)
class LogitsLoadConfig:
    """Student-side cache reading and offline KD loss."""

    directory: str | None = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--logits-load-dir"]}}
    )
    """Directory or MSC URL containing the teacher log-probability shards. Required."""

    loss_alpha: float = field(
        default=1.0, metadata={"argparse_meta": {"arg_names": ["--logits-load-kd-loss-alpha"]}}
    )
    """Loss mixture: alpha * KD loss + (1 - alpha) * language-model loss."""

    decode_threads: int = 4
    """Threads for decompressing and decoding cached teacher targets."""

    msc_prefetch_depth: int = 2
    """Number of remote tar shards to prefetch; zero disables prefetch."""

    ignore_errors: bool = False
    """Fall back to language-model loss when computing the KD loss fails."""

    ignore_hash: bool = False
    """Skip validation of the cache's dataset-identity hash."""

    inputs: bool = False
    """Select the loading method: False (default) reads legacy V1/V2 targets alongside
    the ordinary training dataset; True reads V3 inputs and paired targets, replacing
    the training dataloader. Setting corpus_blend selects V3 corpus loading regardless
    of this flag."""

    corpus_blend: str | None = field(
        default=None, metadata={"argparse_meta": {"metavar": "CONFIG"}}
    )
    """Train on a blend of V3 corpus sources described by this JSON config. The schedule
    is planned at startup for the training budget and fixed by the checkpoint."""

    shuffle_shards: int | None = field(
        default=None, metadata={"argparse_meta": {"metavar": "SEED"}}
    )
    """Shuffle V3 replay flushes with this seed. The shuffled extent is fixed at the first
    launch; a larger budget replays it in repeated, freshly shuffled passes."""

    @property
    def paired_inputs(self) -> bool:
        """Whether the training data comes from a V3 cache."""
        return self.inputs or self.corpus_blend is not None

    def validate(self) -> None:
        """Check reader and loss settings before opening the cache."""
        if not self.directory and not self.corpus_blend:
            raise ValueError("student_load requires a directory or corpus_blend.")
        if not 0.0 <= self.loss_alpha <= 1.0:
            raise ValueError("student_load.loss_alpha must be in [0, 1].")
        if self.decode_threads < 1:
            raise ValueError("student_load.decode_threads must be positive.")
        if self.msc_prefetch_depth < 0:
            raise ValueError("student_load.msc_prefetch_depth must be nonnegative.")


@dataclass(kw_only=True)
class OfflineDistillationConfig:
    """Exactly one phase of offline logits KD; no live teacher or ModelOpt dependency."""

    teacher_save: LogitsSaveConfig | None = None
    """Produce a teacher cache. Mutually exclusive with student_load."""

    student_load: LogitsLoadConfig | None = None
    """Train against a teacher cache. Mutually exclusive with teacher_save."""

    def validate(self) -> None:
        """Require exactly one phase, then validate its settings."""
        if (self.teacher_save is None) == (self.student_load is None):
            raise ValueError(
                "offline_distillation requires exactly one of teacher_save or student_load."
            )
        config = self.teacher_save if self.teacher_save is not None else self.student_load
        config.validate()
