# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Select base parameters on the unwrapped model, before DDP and adapter insertion."""

from dataclasses import dataclass, field

import torch
from torch import nn

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.models.module_matching import matching_patterns


@dataclass(kw_only=True)
class FreezeConfig:
    """Select modules or individual parameters by their native, pre-wrap names."""

    target_modules: list[str] = field(default_factory=list)
    """Freeze these base parameters and forbid adapters on the selected modules."""

    exclude_modules: list[str] = field(default_factory=list)
    """Skip matching modules or parameters when freezing, including nested children."""

    train_only: list[str] = field(default_factory=list)
    """Restrict full-weight updates to these parameters. LoRA targets must be disjoint."""

    freeze_all: bool = False
    """Run forward-only, including any adapters, as with train.freeze_all_layers."""

    def validate(self) -> None:
        """Reject ambiguous settings without needing a materialized model."""
        for patterns in (self.target_modules, self.exclude_modules, self.train_only):
            if not isinstance(patterns, list) or any(
                not isinstance(pattern, str) or not pattern.strip() for pattern in patterns
            ):
                raise ValueError("FreezeConfig selectors must be lists of nonempty names")
        if self.freeze_all and (self.target_modules or self.exclude_modules or self.train_only):
            raise ValueError("FreezeConfig.freeze_all cannot be combined with named selectors")
        if self.exclude_modules and not self.target_modules:
            raise ValueError("FreezeConfig.exclude_modules requires target_modules")
        if not self.exclude_modules and set(self.target_modules).intersection(self.train_only):
            raise ValueError("FreezeConfig cannot freeze and train the same target")

    def _resolve(self, chunks, adapter_targets):
        """Select once per parameter identity, checking every alias for conflicts."""
        selected = {}
        hits = set()
        for chunk in chunks:
            for name, param in chunk.named_parameters(remove_duplicate=False):
                # Matching an ancestor selects its entire subtree.
                parts = name.split(".")
                paths = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
                frozen = matching_patterns(
                    paths, self.target_modules, self.exclude_modules, seen=hits
                )
                trained = matching_patterns(paths, self.train_only, seen=hits)
                if not frozen and not trained:
                    continue
                if adapter_targets is not None and param in adapter_targets:
                    raise ValueError(
                        f"FreezeConfig pattern {min(frozen or trained)!r} overlaps LoRA target "
                        f"{adapter_targets[param]!r} at {name!r}. Scope target_modules "
                        "to the intended tower or use exclude_modules."
                    )
                train = bool(trained)
                if (frozen and trained) or selected.setdefault(param, train) != train:
                    raise ValueError(
                        f"FreezeConfig selects {name!r} for both freezing and training"
                    )
                if train and not param.requires_grad:
                    raise ValueError(f"FreezeConfig.train_only matched already frozen {name!r}")

        # Without LoRA or a positive selection, preserve existing gradient flags.
        default = adapter_targets is None and not self.train_only and not self.freeze_all
        trainable = {
            p
            for chunk in chunks
            for p in chunk.parameters()
            if p.requires_grad and selected.get(p, default)
        }
        return hits, trainable

    def apply(
        self,
        chunks: list[nn.Module],
        *,
        pg_collection: ProcessGroupCollection | None = None,
        adapter_targets: dict[nn.Parameter, str] | None = None,
    ) -> list[nn.Module]:
        """Apply to local chunks before wrapping. A PP stage may own no matching weights.

        Passing resolved adapter targets (even an empty mapping on a pipeline stage)
        freezes the base by default and rejects overlap with either selector list.
        """
        self.validate()
        # All stages must reach the same decision before modifying any parameters.
        error = None
        try:
            hits, trainable = self._resolve(chunks, adapter_targets)
        except ValueError as exc:
            hits, trainable, error = set(), set(), str(exc)
        report = (hits, error, bool(trainable))
        if pg_collection is None and chunks:
            pg_collection = getattr(chunks[0], "pg_collection", None)
        pp = getattr(pg_collection, "pp", None)
        if pp is not None and pp.size() > 1:
            reports = [None] * pp.size()
            torch.distributed.all_gather_object(reports, report, group=pp)
        else:
            reports = [report]
        for found, problem, _ in reports:
            if problem:
                raise ValueError(problem)
            hits.update(found)
        missing = set(self.target_modules + self.train_only) - hits
        if missing:
            raise ValueError(f"FreezeConfig matched no parameters for {sorted(missing)}")
        if adapter_targets is None and not self.freeze_all and not any(r[2] for r in reports):
            raise ValueError("FreezeConfig leaves no trainable parameters. Use freeze_all=True.")

        for chunk in chunks:
            for param in chunk.parameters():
                if param not in trainable:
                    param.requires_grad_(False)
        return chunks
