# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in pre-projection loss for labeled GPTModel and HybridModel forwards."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from megatron.core.ops._backends import require
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.utils import ensure_params_ready

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


class LigerFusedLinearCrossEntropy:
    """Compute per-token FP32 losses in place of the standard LM head and cross entropy.

    Construct once and pass as ``output_processor`` on labeled forwards. ``chunk_size``
    counts tokens per projection; None delegates the memory budget to Liger.
    """

    def __init__(self, chunk_size: int | None = None) -> None:
        if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
            raise ValueError("chunk_size must be a positive integer or None")
        liger = require(
            "liger_kernel.megatron",
            "LigerMegatronFusedLinearCrossEntropy",
            needed_by="Liger fused linear cross entropy",
        )
        self.loss = liger.LigerMegatronFusedLinearCrossEntropy(chunk_size=chunk_size)

    def __call__(
        self,
        *,
        hidden_states: Tensor,
        output_layer: ColumnParallelLinear,
        output_weight: Tensor | None,
        labels: Tensor | None,
        config: TransformerConfig,
        runtime_gather_output: bool | None = None,
        inference_context: object | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Return [batch, sequence] losses; masking and normalization stay with the caller."""
        if labels is None or inference_context is not None:
            raise ValueError(
                "Liger fused linear cross entropy requires labels and no inference context"
            )
        if not isinstance(output_layer, ColumnParallelLinear) or output_layer.bias is not None:
            raise ValueError("Liger requires a bias-free ColumnParallelLinear output layer")
        group = output_layer.tp_group
        if group is None or group.size() != config.tensor_model_parallel_size:
            raise ValueError("Liger requires the output layer's tensor-parallel group")
        gather = (
            output_layer.gather_output if runtime_gather_output is None else runtime_gather_output
        )
        if gather or output_layer.gtp_remat_size != 1 or output_layer.disable_grad_reduce:
            raise ValueError("Liger requires a vocabulary-sharded head with standard TP gradients")
        if config.defer_embedding_wgrad_compute or output_layer.gradient_accumulation_fusion:
            raise ValueError(
                "Liger does not support deferred or fused weight gradient accumulation"
            )
        if config.use_mup and config.mup_output_mult != 1.0:
            raise ValueError("Liger does not support MuP logit scaling")
        if config.batch_invariant_mode or output_layer.output_dtype not in (
            None,
            hidden_states.dtype,
        ):
            raise ValueError(
                "Liger does not support batch-invariant or mixed-output-dtype projection"
            )

        weight = output_weight if output_weight is not None else output_layer.weight
        if hasattr(weight, "__fsdp_param__"):
            raise ValueError("Liger fused linear cross entropy does not support Megatron FSDP")
        # Calling Liger directly bypasses the LM head's DDP parameter-gather pre-hook.
        ensure_params_ready((weight,))
        if output_layer.sequence_parallel:
            # Liger already sums dHidden across TP. Backward must only split the sequence.
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=group
            )
        loss = self.loss(hidden_states, weight, labels.t(), tp_group=group)
        return loss.t().contiguous()
