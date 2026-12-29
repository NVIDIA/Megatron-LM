# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import Literal, Optional, Tuple, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.fusions.fused_linear_cross_entropy import linear_cross_entropy


def materialize_gtp_output_weight(output_layer, weight: Optional[torch.Tensor]):
    """Keep the TP-local vocabulary weight valid through all head consumers and their backward."""
    owner = weight if weight is not None else getattr(output_layer, "weight", None)
    if getattr(owner, "is_gtp_weight_remat", False) is not True:
        return weight

    from megatron.core.tensor_parallel.gtp_api import GTPEmbeddingWeight

    # The GTP gather returns a reusable cache slot. CE saves this weight for dgrad,
    # and MTP may read it again during checkpoint replay after that slot was recycled.
    return GTPEmbeddingWeight.apply(owner).clone()


class LinearCrossEntropyModule(tensor_parallel.ColumnParallelLinear):
    """
    A module that combines a ColumnParallelLinear layer with fused
    linear + cross-entropy loss computation over a tensor-parallel vocabulary.
    """

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        output_cross_entropy_loss: bool = False,
        labels: Optional[torch.Tensor] = None,
        reduction: Literal["none", "sum", "mean"] = "none",
        ignore_index: int = -100,
        output_dtype: Optional[torch.dtype] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Run either the plain ColumnParallelLinear or fused linear+cross-entropy.

        ``output_dtype`` applies to the plain logits path only (see
        ``ColumnParallelLinear.forward``); the fused path returns the loss.
        """
        if output_cross_entropy_loss:
            assert labels is not None, "labels cannot be None when outputting cross-entropy loss."
            weight = materialize_gtp_output_weight(self, weight)
            return self._compute_linear_and_cross_entropy_loss(
                hidden=input_,
                weight=weight if weight is not None else self.weight,
                labels=labels,
                reduction=reduction,
                ignore_index=ignore_index,
            )

        # Fall back to standard ColumnParallelLinear forward.
        # ColumnParallelLinear.forward returns (output, bias) or just output
        # depending on configuration, so keep the return type as Tensor.
        return super().forward(input_, weight, runtime_gather_output, output_dtype=output_dtype)

    def _compute_linear_and_cross_entropy_loss(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        reduction: Literal["none", "sum", "mean"] = "none",
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Compute fused linear + cross-entropy over tensor-parallel vocab."""
        assert self.config.cross_entropy_loss_fusion, "Cross-entropy loss fusion must be enabled."
        assert self.config.cross_entropy_fusion_impl == "linear", (
            "Cross-entropy loss fusion implementation must be 'linear' to use "
            "_compute_linear_and_cross_entropy_loss."
        )
        assert weight is not None, "weight cannot be None when using fused linear cross entropy."
        assert labels is not None, "labels cannot be None when using fused linear cross entropy."

        # [b s] => [s b]
        labels = labels.transpose(0, 1).contiguous()
        loss = linear_cross_entropy(
            hidden,
            weight,
            labels,
            sequence_parallel=self.sequence_parallel,
            reduction=reduction,
            ignore_index=ignore_index,
            tp_group=self.tp_group,
        )
        # If reduction != "none" this will be a scalar; for "none" it should
        # match [s, b] and can be reshaped back to [b, s].
        if reduction == "none":
            loss = loss.view_as(labels).transpose(0, 1).contiguous()

        return loss
