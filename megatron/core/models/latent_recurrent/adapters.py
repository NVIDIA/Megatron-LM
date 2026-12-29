# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Input and output transforms for the latent recurrent loop.

Input transforms combine the recurrent state with the input-block output at each loop
entry; output transforms update the state from the recurrent block's output at each
loop exit. All transforms act on the last dimension and are layout-agnostic.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mark_sequence_parallel_parameters(module: nn.Module, sequence_parallel: bool) -> None:
    """Mark replicated parameters whose gradients span sequence-parallel shards.

    These small dense modules consume the SP-scattered residual stream, so like norm
    weights their gradients must be SUM-all-reduced across the TP group under SP.
    """
    for parameter in module.parameters():
        setattr(parameter, "sequence_parallel", sequence_parallel)


# ============================================================================
# Input transforms: (state, input) -> combined
# ============================================================================


class InputTransform(nn.Module):
    """Base class for input transforms."""

    def forward(self, state: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        """Combine ``state`` and ``input_h`` into the recurrent block's input."""
        raise NotImplementedError


class StateIdentityTransform(InputTransform):
    """Return the state and ignore the input.

    Returns ``state.clone()`` so downstream in-place ops cannot alias the stored state.
    """

    def forward(self, state: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        """Clone of ``state``."""
        return state.clone()


class ResidualInputTransform(InputTransform):
    """state + input."""

    def forward(self, state: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        """Sum of state and input."""
        return state + input_h


class GatedInputTransform(InputTransform):
    """Learned gate between state and input: g * state + (1 - g) * input."""

    def __init__(self, dim: int, sequence_parallel: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(dim * 2, dim)
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(self, state: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        """Gated interpolation."""
        gate = torch.sigmoid(self.gate_proj(torch.cat([state, input_h], dim=-1)))
        return gate * state + (1 - gate) * input_h


class ConcatMLPInputTransform(InputTransform):
    """Concatenate state and input and project through a 2-layer GELU MLP."""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, sequence_parallel: bool = False):
        super().__init__()
        hidden_dim = hidden_dim or dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim)
        )
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(self, state: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        """MLP over the concatenation."""
        return self.mlp(torch.cat([state, input_h], dim=-1))


# ============================================================================
# Output transforms: (prev_state, new_state, loop_input) -> updated_state
# ============================================================================


class OutputTransform(nn.Module):
    """Base class for output transforms."""

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Update the state from the recurrent block output."""
        raise NotImplementedError


class ReplaceTransform(OutputTransform):
    """new_state replaces prev_state."""

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Return ``new_state``."""
        return new_state


class ResidualOutputTransform(OutputTransform):
    """prev_state + new_state."""

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Sum of previous and new state."""
        return prev_state + new_state


class GatedOutputTransform(OutputTransform):
    """Learned interpolation between prev_state and new_state."""

    def __init__(self, dim: int, sequence_parallel: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(dim * 2, dim)
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Gated interpolation."""
        gate = torch.sigmoid(self.gate_proj(torch.cat([prev_state, new_state], dim=-1)))
        return gate * prev_state + (1 - gate) * new_state


class DeltaTransform(OutputTransform):
    """prev_state + alpha * (new_state - prev_state) with a learned per-channel alpha."""

    def __init__(self, dim: int, sequence_parallel: bool = False):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim) * 0.05)
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Delta update."""
        return prev_state + self.alpha * (new_state - prev_state)


class AdaptiveDeltaTransform(OutputTransform):
    """Delta update with an input-dependent rate.

    beta = sigmoid(beta_proj(loop_input)) * softplus(base_alpha_raw)
    updated = prev_state + beta * (new_state - prev_state)

    beta_proj is zero-initialized, so at init beta = 0.5 * softplus(initial_base_alpha_raw)
    for every token (0.05 at the default -2.25, ~0.35 at 0.0).
    """

    def __init__(
        self,
        dim: int,
        initial_base_alpha_raw: float = -2.25,
        sequence_parallel: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.beta_proj = nn.Linear(dim, dim)
        self.base_alpha_raw = nn.Parameter(torch.ones(dim) * initial_base_alpha_raw)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Adaptive delta update."""
        base_alpha = F.softplus(self.base_alpha_raw)
        beta = torch.sigmoid(self.beta_proj(loop_input)) * base_alpha
        return prev_state + beta * (new_state - prev_state)


class AdaptiveDeltaBoundedTransform(OutputTransform):
    """Delta update with an input-dependent rate hard-bounded to (0, 1).

    beta = sigmoid(beta_proj(loop_input) + beta_bias)
    updated = prev_state + beta * (new_state - prev_state)

    Always a convex interpolation between prev and new (no overshoot). Zero-init weight
    plus logit(beta_init) bias gives beta = beta_init exactly at init.
    """

    def __init__(
        self, dim: int, beta_init: float = 0.35, sequence_parallel: bool = False, **kwargs
    ):
        super().__init__()
        self.beta_proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.beta_proj.weight)
        init_logit = math.log(beta_init / (1.0 - beta_init))
        self.beta_bias = nn.Parameter(torch.full((dim,), init_logit))
        _mark_sequence_parallel_parameters(self, sequence_parallel)

    def forward(
        self, prev_state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        """Bounded adaptive delta update."""
        beta = torch.sigmoid(self.beta_proj(loop_input) + self.beta_bias)
        return prev_state + beta * (new_state - prev_state)


# ============================================================================
# Factories
# ============================================================================


def create_input_transform(
    transform_type: str, dim: int, sequence_parallel: bool = False
) -> InputTransform:
    """Create an InputTransform by name."""
    transforms = {
        "state_identity": lambda: StateIdentityTransform(),
        "residual": lambda: ResidualInputTransform(),
        "gated": lambda: GatedInputTransform(dim, sequence_parallel=sequence_parallel),
        "concat_mlp": lambda: ConcatMLPInputTransform(dim, sequence_parallel=sequence_parallel),
    }
    if transform_type not in transforms:
        raise ValueError(
            f"Unknown input transform: '{transform_type}'. Choose from: {list(transforms)}"
        )
    return transforms[transform_type]()


def create_output_transform(
    transform_type: str, dim: int, sequence_parallel: bool = False, **kwargs
) -> OutputTransform:
    """Create an OutputTransform by name."""
    transforms = {
        "replace": lambda: ReplaceTransform(),
        "residual": lambda: ResidualOutputTransform(),
        "gated": lambda: GatedOutputTransform(dim, sequence_parallel=sequence_parallel),
        "delta": lambda: DeltaTransform(dim, sequence_parallel=sequence_parallel),
        "adaptive_delta": lambda: AdaptiveDeltaTransform(
            dim, sequence_parallel=sequence_parallel, **kwargs
        ),
        "adaptive_delta_bounded": lambda: AdaptiveDeltaBoundedTransform(
            dim, sequence_parallel=sequence_parallel, **kwargs
        ),
    }
    if transform_type not in transforms:
        raise ValueError(
            f"Unknown output transform: '{transform_type}'. Choose from: {list(transforms)}"
        )
    return transforms[transform_type]()
