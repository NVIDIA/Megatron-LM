# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Operation-local compatibility with TE's NCCL EP overlap fuser.

The extension points used here follow NVIDIA/TransformerEngine (Apache-2.0),
https://github.com/NVIDIA/TransformerEngine/tree/d86ae3f0/transformer_engine/pytorch/ops
This module is loaded only on the explicitly selected TE megakernel path.
"""

from transformer_engine.pytorch import ops
from transformer_engine.pytorch.ops.fused.moe_overlap import FusedMoE, mark_not_offload
from transformer_engine.pytorch.ops.fuser import OperationFuser

from .replay import restore_routing, save_routing


class ReplayFusedMoE(FusedMoE, inherit_compile_ops=True):
    """Use TE's native forward and backward with replay-safe receive metadata."""

    def _save_for_backward(
        self, basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
    ):
        super()._save_for_backward(
            basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
        )
        if not buffer.handle_mem.is_cuda:
            raise RuntimeError("TE EP receive metadata must be device-resident")
        save_routing(basic_op_ctxs[1], buffer, expert_token_offsets, mark_not_offload)

    def fuser_backward(self, basic_op_ctxs, grad_output, **kwargs):
        """Pair dispatch metadata with the activation rows restored by autograd."""
        contexts = list(basic_op_ctxs)
        contexts[1] = restore_routing(contexts[1])
        return super().fuser_backward(contexts, grad_output, **kwargs)


class _EpcoFuser(OperationFuser):
    """Require TE's joint fusion and pair the forward and backward in this fuser only."""

    def maybe_fuse_ops(self, is_grad_enabled, recipe, input_, extra_inputs):
        """Install the replay-aware operation only on this EPCO execution plan."""
        super().maybe_fuse_ops(is_grad_enabled, recipe, input_, extra_inputs)
        if len(self._forward_ops) != 1 or len(self._backward_ops) != 1:
            raise RuntimeError("TE did not fuse dispatch, grouped experts and combine")
        op, indices = self._forward_ops[0]
        backward, backward_indices = self._backward_ops[0]
        if (
            not isinstance(op, FusedMoE)
            or backward is not op
            or indices != backward_indices
            or indices != [0, 1, 2, 3, 4]
        ):
            raise RuntimeError("Expected one joint TE FusedMoE plan in both directions")
        if isinstance(op, ReplayFusedMoE):
            return

        # TE caches separate plans for no-grad MTP, grad-enabled replay, and
        # recipe changes. Update the two lists owned by this cached plan only.
        dispatch, fc1, activation, fc2, combine = op.basic_ops
        wrapped = ReplayFusedMoE(
            dispatch=dispatch,
            fc1=fc1,
            activation=activation,
            fc2=fc2,
            combine=combine,
            recipe=recipe,
        )
        self._forward_ops[0] = (wrapped, indices)
        self._backward_ops[0] = (wrapped, backward_indices)


class EpcoSequential(ops.Sequential):
    """Group the five operations without modifying TE's process-wide fusion registry."""

    @classmethod
    def _make_module_groups(cls, modules):
        return [_EpcoFuser(list(modules))]
