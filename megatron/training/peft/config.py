# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""User settings for native LoRA training; no model or hook state is stored here."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

import torch


@dataclass
class LoRAConfig:
    """Configure low-rank adapters on selected linear projections."""

    target_modules: list[str] = field(
        default_factory=lambda: ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    )
    """Module names or full-path wildcard patterns to adapt."""

    exclude_modules: list[str] = field(default_factory=list)
    """Module paths or names to leave frozen; exclusions take precedence."""

    dim: int = 32
    """Low-rank dimension."""

    alpha: float = 32.0
    """Scale adapter output by alpha / dim."""

    dropout: float = 0.0
    """Dropout probability on the adapter branch."""

    dropout_position: Literal["pre", "post"] = "pre"
    """Apply dropout before or after the low-rank projections."""

    lora_A_init_method: Literal["xavier", "normal", "kaiming", "zero"] = "xavier"
    """Initialization for the input projection: xavier, normal, kaiming or zero."""

    lora_B_init_method: Literal["xavier", "normal", "kaiming", "zero"] = "zero"
    """Initialization for the output projection."""

    lora_dtype: torch.dtype | None = None
    """Adapter parameter dtype; None follows the base layer."""

    canonical_qkv_projections: bool = False
    """Use independent Q, K and V adapters while keeping the base projection fused."""

    canonical_mlp_projections: bool = False
    """Use independent gate/up adapters on dense gated MLP projections."""

    share_expert_adapters: bool = True
    """Share adapters across experts; False creates a pair per local expert."""

    experts_shared_outer_loras: bool = False
    """Share gate/up A and down B across experts; overrides share_expert_adapters.

    Grouped-expert adapter modes (A is the input projection, B the output projection):

    | share_expert_adapters | experts_shared_outer_loras | FC1 A      | FC1 B      | FC2 A      | FC2 B      |
    | --------------------- | -------------------------- | ---------- | ---------- | ---------- | ---------- |
    | True                  | False                      | Shared     | Shared     | Shared     | Shared     |
    | False                 | False                      | Per-expert | Per-expert | Per-expert | Per-expert |
    | Either                | True                       | Shared     | Per-expert | Per-expert | Shared     |

    FC1 is gate/up; FC2 is down. Shared means shared across experts within that
    layer, not across layers. Per-expert means each expert has its own matrix.
    """

    normalize_moe_lora: bool = False
    """Divide expert rank by router top-k, retaining the full rank elsewhere."""

    sequence_parallel_input_regather: bool = False
    """Keep eligible sequence-parallel inputs sharded and regather them in backward."""

    a2a_experimental: bool = False
    """Use the experimental all-to-all communication path for parallel adapters."""

    def validate(self) -> None:
        """Check settings without changing them or requiring an initialized runtime."""
        if not isinstance(self.dim, int) or self.dim <= 0:
            raise ValueError("LoRA dim must be a positive integer")
        if not isfinite(self.alpha):
            raise ValueError("LoRA alpha must be finite")
        if not 0 <= self.dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1)")
        if self.dropout_position not in ("pre", "post"):
            raise ValueError("LoRA dropout_position must be pre or post")
        methods = {"xavier", "normal", "kaiming", "zero"}
        if self.lora_A_init_method not in methods or self.lora_B_init_method not in methods:
            raise ValueError(f"LoRA initialization must be one of {sorted(methods)}")
        if not self.target_modules or any(not name for name in self.target_modules):
            raise ValueError("LoRA requires at least one nonempty target pattern")
        if self.lora_dtype not in (None, torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("LoRA dtype must be float32, float16 or bfloat16")
        for name in self.target_modules:
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("linear_q", "linear_k", "linear_v") and not self.canonical_qkv_projections:
                raise ValueError("Q/K/V targets require canonical_qkv_projections=True")
            if leaf in ("linear_fc1_gate", "linear_fc1_up") and not self.canonical_mlp_projections:
                raise ValueError("Gate/up targets require canonical_mlp_projections=True")


@dataclass
class MultiLoRAConfig(LoRAConfig):
    """Train multiple adapters on contiguous token spans within one packed microbatch."""

    n_adapters: int = 2
    share_expert_adapters: bool = False
    slot_ranks: list[int] | None = None
    slot_alphas: list[float] | None = None

    def validate(self) -> None:
        super().validate()
        if self.n_adapters < 1:
            raise ValueError("n_adapters must be positive")
        if self.slot_ranks is not None and (
            len(self.slot_ranks) != self.n_adapters
            or any(type(rank) is not int or not 0 < rank <= self.dim for rank in self.slot_ranks)
        ):
            raise ValueError("Specify one positive slot rank up to dim per adapter")
        if self.slot_alphas is not None and (
            len(self.slot_alphas) != self.n_adapters
            or not all(isfinite(alpha) for alpha in self.slot_alphas)
        ):
            raise ValueError("Specify one finite slot alpha per adapter")
        if any(
            (
                self.canonical_qkv_projections,
                self.canonical_mlp_projections,
                self.share_expert_adapters,
                self.experts_shared_outer_loras,
                self.normalize_moe_lora,
                self.dropout,
                self.sequence_parallel_input_regather,
                self.lora_dtype is not None,
                self.a2a_experimental,
            )
        ):
            raise ValueError(
                "MultiLoRA requires fused projections, per-expert adapters, "
                "native dtype, and zero adapter dropout"
            )
