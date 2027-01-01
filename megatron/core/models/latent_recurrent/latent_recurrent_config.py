# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration for latent-recurrent (looped) hybrid models."""

from dataclasses import dataclass
from typing import Dict, Literal, Optional


@dataclass
class LatentRecurrentConfig:
    """Configuration for a latent recurrent (looped) decoder.

    Architecture:
        Embeddings -> [Input Block] -> [Recurrent Block x K loops] -> [Output Block] -> Logits

    The recurrent block reuses the same weights K times, giving deeper effective
    computation with fewer parameters. All three blocks are ``HybridStack`` instances
    built from consecutive slices of ``hybrid_layer_pattern``.
    """

    n_input_layers: int = 0
    """Number of layers before the recurrent block (can be 0)."""

    n_recurrent_layers: int = 12
    """Number of layers in the recurrent block (must be > 0)."""

    n_output_layers: int = 0
    """Number of layers after the recurrent block (can be 0)."""

    n_recurrent_loops: int = 3
    """Number of times to run the recurrent block (K). With a loop distribution this is
    the maximum, and the value used for effective-parameter accounting."""

    inference_n_recurrent_loops: Optional[int] = None
    """If set, overrides n_recurrent_loops whenever the module is not in training mode."""

    recurrent_loop_distribution: Optional[Dict[int, float]] = None
    """Training-time loop-count sampling distribution {loop_count: probability}.
    Example: {3: 0.75, 2: 0.25}. Probabilities must sum to 1.0. None = fixed
    n_recurrent_loops. Sampling is a deterministic hash of (iteration, microbatch),
    so every rank agrees and restarts reproduce the sequence."""

    independent_rank_sampling: bool = False
    """If True, each data-parallel rank samples its loop count independently
    (the hash additionally includes the DP rank). Requires recurrent_loop_distribution."""

    rank_loop_override_fraction: float = 0.0
    """Fraction of DP ranks per step (rotating) whose loop count is forced to 1.
    Injects a 1-loop gradient signal at no wall-clock cost. 0.0 disables. Mutually
    exclusive with independent_rank_sampling. Silently inactive when dp_world_size <= 1."""

    truncation_depth: Optional[int] = None
    """If set, only the last `truncation_depth` loops receive gradients; earlier loops
    run under torch.no_grad(). None = full backpropagation through all loops."""

    initial_state: Literal["input_copy", "zero", "learned_init", "learned_projection"] = (
        "input_copy"
    )
    """How to initialize the recurrent state before the first loop.
    - input_copy: clone of the input-block output (default, no new params)
    - zero: zeros
    - learned_init: learned vector broadcast to all tokens
    - learned_projection: learned linear projection of the input"""

    input_transform: Literal["state_identity", "residual", "gated", "concat_mlp"] = "state_identity"
    """How state and input are combined at each loop entry.
    - state_identity: pass the state through, ignore the input (default)
    - residual: state + input
    - gated: learned gate interpolating state and input
    - concat_mlp: concatenate and project through a 2-layer MLP"""

    output_transform: Literal[
        "replace", "residual", "gated", "delta", "adaptive_delta", "adaptive_delta_bounded"
    ] = "replace"
    """How the state is updated after the recurrent block at each loop exit.
    - replace: new output replaces the state (default)
    - residual: state + new output
    - gated: learned gate interpolating previous and new state
    - delta: learned per-channel alpha, state + alpha * (new - state)
    - adaptive_delta: input-dependent rate, beta = sigmoid(W x) * softplus(base)
    - adaptive_delta_bounded: input-dependent rate hard-bounded to (0, 1)"""

    initial_base_alpha_raw: float = -2.25
    """Initial value of adaptive_delta's base_alpha_raw. beta = sigmoid(0) * softplus(init):
    -2.25 gives beta ~ 0.05 (conservative); 0.0 gives ~0.35; 1.68 gives ~1.0."""

    def __post_init__(self):
        if self.n_recurrent_layers <= 0:
            raise ValueError(f"n_recurrent_layers must be > 0, got {self.n_recurrent_layers}")
        if self.n_input_layers < 0 or self.n_output_layers < 0:
            raise ValueError("n_input_layers and n_output_layers must be >= 0")
        if self.n_recurrent_loops < 1:
            raise ValueError(f"n_recurrent_loops must be >= 1, got {self.n_recurrent_loops}")
        if self.inference_n_recurrent_loops is not None and self.inference_n_recurrent_loops < 1:
            raise ValueError(
                f"inference_n_recurrent_loops must be >= 1, got {self.inference_n_recurrent_loops}"
            )

        if self.recurrent_loop_distribution is not None:
            if not self.recurrent_loop_distribution:
                raise ValueError("recurrent_loop_distribution must not be empty")
            for loops, prob in self.recurrent_loop_distribution.items():
                if loops < 1:
                    raise ValueError(f"Loop counts must be >= 1, got {loops}")
                if prob <= 0:
                    raise ValueError(f"Probabilities must be > 0, got {prob} for {loops} loops")
            total = sum(self.recurrent_loop_distribution.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"recurrent_loop_distribution probabilities must sum to 1.0, got {total}"
                )
            if max(self.recurrent_loop_distribution) > self.n_recurrent_loops:
                raise ValueError(
                    "recurrent_loop_distribution contains a loop count larger than "
                    f"n_recurrent_loops ({self.n_recurrent_loops})"
                )

        if self.independent_rank_sampling and self.recurrent_loop_distribution is None:
            raise ValueError(
                "independent_rank_sampling=True requires recurrent_loop_distribution to be set"
            )

        if not 0.0 <= self.rank_loop_override_fraction <= 1.0:
            raise ValueError(
                f"rank_loop_override_fraction must be in [0.0, 1.0], "
                f"got {self.rank_loop_override_fraction}"
            )
        if self.rank_loop_override_fraction > 0 and self.independent_rank_sampling:
            raise ValueError(
                "rank_loop_override_fraction is mutually exclusive with independent_rank_sampling"
            )

        if self.truncation_depth is not None:
            if self.truncation_depth <= 0:
                raise ValueError(
                    f"truncation_depth must be > 0 (or None for full backprop), "
                    f"got {self.truncation_depth}"
                )
            if self.input_transform == "state_identity":
                raise ValueError(
                    "input_transform='state_identity' is incompatible with truncated "
                    "backpropagation: the input block would receive no gradients. "
                    "Use 'residual', 'gated', or 'concat_mlp' instead."
                )

        if self.input_transform == "state_identity":
            if self.initial_state not in ("input_copy", "learned_projection"):
                raise ValueError(
                    "input_transform='state_identity' requires initial_state='input_copy' or "
                    f"'learned_projection', got initial_state='{self.initial_state}'"
                )

    @property
    def total_layers(self) -> int:
        """Number of physical layers across the three blocks."""
        return self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
