# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
from typing import Optional, Union

import torch
import torch.nn as nn

from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.utils import get_default_causal_mask, get_sliding_window_causal_mask


class ScaledUpperTriangMaskedSoftmax(torch.autograd.Function):
    """
    Fused operation which performs following three operations in sequence
    1. Scale the tensor.
    2. Apply upper triangular mask (typically used in gpt models).
    3. Perform softmax.
    """

    @staticmethod
    def forward(ctx, inputs, scale):
        """Forward pass for scaled upper-triangular masked softmax.

        Args:
            ctx: Autograd context used to stash tensors for backward.
            inputs (torch.Tensor): Input tensor of shape [attn_batches, sq, sk].
            scale (float): Scaling factor applied prior to softmax.

        Returns:
            torch.Tensor: Softmax results after applying scale and causal upper-triangular mask.
        """
        import scaled_upper_triang_masked_softmax_cuda

        scale_t = torch.tensor([scale])
        softmax_results = scaled_upper_triang_masked_softmax_cuda.forward(inputs, scale_t[0])

        ctx.save_for_backward(softmax_results, scale_t)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        """Backward pass for scaled upper-triangular masked softmax.

        Args:
            ctx: Autograd context containing saved tensors from forward.
            output_grads (torch.Tensor): Upstream gradients matching forward output shape.

        Returns:
            Tuple[torch.Tensor, None]: Gradient with respect to inputs and None for scale.
        """
        import scaled_upper_triang_masked_softmax_cuda

        softmax_results, scale_t = ctx.saved_tensors
        input_grads = scaled_upper_triang_masked_softmax_cuda.backward(
            output_grads, softmax_results, scale_t[0]
        )

        return input_grads, None


class ScaledMaskedSoftmax(torch.autograd.Function):
    """
    Fused operation which performs following three operations in sequence
    1. Scale the tensor.
    2. Apply the mask.
    3. Perform softmax.
    """

    @staticmethod
    def forward(ctx, inputs, mask, scale):
        """Forward pass for scaled masked softmax.

        Args:
            ctx: Autograd context used to stash tensors for backward.
            inputs (torch.Tensor): Input tensor of shape [b, np, sq, sk].
            mask (torch.Tensor): Additive mask broadcastable to inputs.
            scale (float): Scaling factor applied prior to softmax.

        Returns:
            torch.Tensor: Softmax results after applying scale and mask.
        """
        import scaled_masked_softmax_cuda

        scale_t = torch.tensor([scale])

        softmax_results = scaled_masked_softmax_cuda.forward(inputs, mask, scale_t[0])
        ctx.save_for_backward(softmax_results, scale_t)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        """Backward pass for scaled masked softmax.

        Args:
            ctx: Autograd context containing saved tensors from forward.
            output_grads (torch.Tensor): Upstream gradients matching forward output shape.

        Returns:
            Tuple[torch.Tensor, None, None]: Gradient w.r.t inputs; None for mask and scale.
        """
        import scaled_masked_softmax_cuda

        softmax_results, scale_t = ctx.saved_tensors

        input_grads = scaled_masked_softmax_cuda.backward(output_grads, softmax_results, scale_t[0])
        return input_grads, None, None


class ScaledSoftmax(torch.autograd.Function):
    """
    Fused operation which performs following two operations in sequence
    1. Scale the tensor.
    2. Perform softmax.
    """

    @staticmethod
    def forward(ctx, inputs, scale):
        """Forward pass for scaled softmax (no mask).

        Args:
            ctx: Autograd context used to stash tensors for backward.
            inputs (torch.Tensor): Input tensor of shape [b, np, sq, sk] or [attn_batches, sq, sk].
            scale (float): Scaling factor applied prior to softmax.

        Returns:
            torch.Tensor: Softmax results after applying scale.
        """
        import scaled_softmax_cuda

        scale_t = torch.tensor([scale])

        softmax_results = scaled_softmax_cuda.forward(inputs, scale_t[0])
        ctx.save_for_backward(softmax_results, scale_t)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        """Backward pass for scaled softmax (no mask).

        Args:
            ctx: Autograd context containing saved tensors from forward.
            output_grads (torch.Tensor): Upstream gradients matching forward output shape.

        Returns:
            Tuple[torch.Tensor, None, None]: Gradient w.r.t inputs; None for unused args.
        """
        import scaled_softmax_cuda

        softmax_results, scale_t = ctx.saved_tensors

        input_grads = scaled_softmax_cuda.backward(output_grads, softmax_results, scale_t[0])
        return input_grads, None, None


class SoftmaxOne(nn.Module):
    r"""
    Softmax-off-by-one function as introduced in
    https://www.evanmiller.org/attention-is-off-by-one.html
    Supports fixed or learnable logit-space offset, where logit ``0.0`` adds
    ``exp(0.0) = 1.0`` to the denominator (and logit ``log(c)`` adds ``c``).
    """

    def __init__(
        self, dim: Optional[int] = None, denominator_offset: Union[torch.Tensor, float] = 0.0
    ) -> None:
        super().__init__()
        self.dim = dim
        self.denominator_offset = denominator_offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """forward pass"""
        ndim = x.ndim
        if ndim == 0:
            raise ValueError("SoftmaxOne expects an input tensor with at least 1 dimension.")

        dim = -1 if self.dim is None else self.dim
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], "
                f"but got {self.dim})"
            )

        sink_shape = list(x.shape)
        sink_shape[dim] = 1
        offset = self.denominator_offset
        if isinstance(offset, torch.Tensor):
            offset_t = offset.to(device=x.device, dtype=x.dtype)
            if offset_t.ndim == 0:
                sink = offset_t.reshape([1] * ndim).expand(sink_shape)
            elif ndim == 4 and offset_t.ndim == 1 and offset_t.size(0) in (1, x.size(1)):
                if dim == 1 and offset_t.size(0) > 1:
                    raise ValueError(
                        "Per-head denominator_offset matching x.size(1) cannot be applied along "
                        "dim=1."
                    )
                # sink: [np] --> [1, np, 1, 1] --> sink_shape (unit size along dim)
                sink = offset_t.reshape(1, -1, 1, 1).expand(sink_shape)
            else:
                raise ValueError(
                    "Tensor denominator_offset must be a 0-D scalar or a 1-D per-head tensor "
                    f"matching x.size(1) for 4D inputs; got shape {tuple(offset_t.shape)} "
                    f"for input shape {tuple(x.shape)}."
                )
        else:
            sink = torch.full(sink_shape, float(offset), dtype=x.dtype, device=x.device)

        qk = torch.cat([x, sink], dim=dim)
        ret = torch.softmax(qk, dim=dim).narrow(dim, 0, x.size(dim))
        return ret


class FusedScaleMaskSoftmax(nn.Module):
    """
    fused operation: scaling + mask + softmax

    Args:
        input_in_fp16: flag to indicate if input in fp16 data format.
        input_in_bf16: flag to indicate if input in bf16 data format.
        attn_mask_type: attention mask type (pad or causal)
        scaled_masked_softmax_fusion: flag to indicate user want to use softmax fusion
        mask_func: mask function to be applied.
        softmax_in_fp32: if true, softmax in performed at fp32 precision.
        scale: scaling factor used in input tensor scaling.
    """

    def __init__(
        self,
        input_in_fp16,
        input_in_bf16,
        attn_mask_type,
        scaled_masked_softmax_fusion,
        mask_func,
        softmax_in_fp32,
        scale,
        window_size=None,
    ):
        super(FusedScaleMaskSoftmax, self).__init__()
        self.input_in_fp16 = input_in_fp16
        self.input_in_bf16 = input_in_bf16
        assert not (
            self.input_in_fp16 and self.input_in_bf16
        ), "both fp16 and bf16 flags cannot be active at the same time."
        self.input_in_float16 = self.input_in_fp16 or self.input_in_bf16
        self.attn_mask_type = attn_mask_type
        self.scaled_masked_softmax_fusion = scaled_masked_softmax_fusion
        self.mask_func = mask_func
        self.softmax_in_fp32 = softmax_in_fp32
        self.scale = scale
        self.window_size = window_size
        assert self.scale is None or softmax_in_fp32, "softmax should be in fp32 when scaled"

    def forward(
        self,
        input: torch.Tensor,
        mask: Optional[torch.Tensor],
        softmax_offset: Optional[torch.Tensor] = None,
    ):
        """Forward pass of softmax with masked input.

        In case attn_mask_type is causal the mask is generated and None can be passed.
        A user-defined mask is only needed when attn_mask_type is not causal.
        """
        # [b, np, sq, sk]
        assert input.dim() == 4

        if self.is_kernel_available(mask, *input.size()) and softmax_offset is None:
            return self.forward_fused_softmax(input, mask)
        else:
            return self.forward_torch_softmax(input, mask, softmax_offset)

    def is_kernel_available(self, mask, b, np, sq, sk):
        """Check whether the fused CUDA kernel can be used for the given shapes and settings.

        Args:
            mask (Optional[torch.Tensor]): Attention mask or None.
            b (int): Batch size.
            np (int): Number of attention heads per tensor-parallel partition.
            sq (int): Query sequence length.
            sk (int): Key sequence length.

        Returns:
            bool: True if the fused kernel constraints are satisfied; otherwise False.
        """
        attn_batches = b * np

        if (
            self.scaled_masked_softmax_fusion  # user want to fuse
            and self.input_in_float16  # input must be fp16
            and self.window_size is None  # apex kernels have no sliding-window support
            and 16 < sk <= 4096  # sk must be 16 ~ 2048
            and sq % 4 == 0  # sq must be divisor of 4
            and sk % 4 == 0  # sk must be divisor of 4
            and attn_batches % 4 == 0  # np * b must be divisor of 4
        ):
            if 0 <= sk <= 4096:
                batch_per_block = self.get_batch_per_block(sq, sk, b, np)

                if self.attn_mask_type == AttnMaskType.causal:
                    if attn_batches % batch_per_block == 0:
                        return True
                else:
                    if sq % batch_per_block == 0:
                        return True
        return False

    def forward_fused_softmax(self, input, mask):
        """Compute softmax using fused CUDA kernels when available.

        Args:
            input (torch.Tensor): Attention scores of shape [b, np, sq, sk].
            mask (Optional[torch.Tensor]): Optional mask for non-causal attention.

        Returns:
            torch.Tensor: Attention probabilities of shape [b, np, sq, sk].
        """
        b, np, sq, sk = input.size()
        scale = self.scale if self.scale is not None else 1.0

        if self.attn_mask_type == AttnMaskType.causal:
            assert sq == sk, "causal mask is only for self attention"

            # input is 3D tensor (attn_batches, sq, sk)
            input = input.view(-1, sq, sk)
            probs = ScaledUpperTriangMaskedSoftmax.apply(input, scale)
            return probs.view(b, np, sq, sk)
        else:
            # input is 4D tensor (b, np, sq, sk)
            if mask is not None:
                return ScaledMaskedSoftmax.apply(input, mask, scale)
            else:
                return ScaledSoftmax.apply(input, scale)

    def forward_torch_softmax(self, input, mask, softmax_offset=None):
        """Fallback PyTorch implementation for masked softmax.

        Applies optional scaling, constructs a causal or sliding-window mask if needed,
        applies the mask, and computes softmax in PyTorch. Optionally casts back to
        float16/bfloat16 when requested.

        Args:
            input (torch.Tensor): Attention scores of shape [b, np, sq, sk].
            mask (Optional[torch.Tensor]): Optional additive mask.

        Returns:
            torch.Tensor: Attention probabilities of shape [b, np, sq, sk].
        """
        if self.input_in_float16 and self.softmax_in_fp32:
            input = input.float()

        if self.scale is not None:
            input = input * self.scale

        # Generate causal mask if not given
        sq, sk = input.size(2), input.size(3)
        if self.window_size is not None:
            sliding_window_mask = get_sliding_window_causal_mask(sq, sk, self.window_size)
            # Compose with a caller-provided (e.g. padding or packed-sequence) mask
            # instead of silently discarding it; both are bool with True = masked.
            mask = sliding_window_mask if mask is None else (mask | sliding_window_mask)
        elif self.attn_mask_type == AttnMaskType.causal and mask is None and sq > 1:
            # If sq == 1 then either KV cache is used or one-element context is passed
            # so keeping mask=None in this case; subsequent code should handle it
            assert sq == sk, "causal mask is only for self attention"
            mask = get_default_causal_mask(sq)

        mask_output = self.mask_func(input, mask) if mask is not None else input
        if softmax_offset is None:
            softmax_fn = torch.nn.Softmax(dim=-1)
        else:
            softmax_fn = SoftmaxOne(-1, softmax_offset.to(input.device))

        probs = softmax_fn(mask_output)
        if self.input_in_float16 and self.softmax_in_fp32:
            if self.input_in_fp16:
                probs = probs.half()
            else:
                probs = probs.bfloat16()

        return probs

    @staticmethod
    def get_batch_per_block(sq, sk, b, np):
        """Return CUDA kernel's batch-per-block parameter for masked softmax.

        Args:
            sq (int): Query sequence length.
            sk (int): Key sequence length.
            b (int): Batch size.
            np (int): Number of attention heads per tensor-parallel partition.

        Returns:
            int: Batch-per-block value as computed by the CUDA extension.
        """
        import scaled_masked_softmax_cuda

        return scaled_masked_softmax_cuda.get_batch_per_block(sq, sk, b, np)
