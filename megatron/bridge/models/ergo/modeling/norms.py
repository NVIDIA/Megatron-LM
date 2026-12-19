# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""FP32 normalization and gated residuals for Amazon Ergo."""

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.transformer.module import mark_keep_in_fp32


class ErgoRMSNorm(nn.Module):
    """Keep the gain and normalization in FP32. Round once at the branch boundary."""

    def __init__(self, config, hidden_size, eps, *, output_dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        mark_keep_in_fp32(self.weight)
        self.weight.sequence_parallel = config.sequence_parallel
        self.eps = eps
        self.output_dtype = output_dtype or config.params_dtype
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize the gain, including MFSDP v2's deferred meta materialization."""
        nn.init.ones_(self.weight)

    def forward(self, x):
        return F.rms_norm(x.float(), self.weight.shape, self.weight.float(), self.eps).to(
            self.output_dtype
        )


class ErgoResidual(nn.Module):
    """Apply the post-branch RMSNorm and the learned per-channel residual gate."""

    def __init__(self, config):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32))
        mark_keep_in_fp32(self.scale)
        self.scale.sequence_parallel = config.sequence_parallel
        self.post_norm = ErgoRMSNorm(
            config, config.hidden_size, config.layernorm_epsilon, output_dtype=torch.float32
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.scale)

    def forward(self, training, fused):
        # TransformerLayer's BDA slot requests a callable before passing the activations.
        return self.mix

    def mix(self, output_with_bias, residual, dropout):
        output, bias = output_with_bias
        if bias is not None or dropout:
            raise ValueError("Ergo residual gates require bias-free branches and zero dropout.")
        scale = self.scale.float()
        branch = scale.sigmoid()
        skip = (1 + branch).sqrt() * (-0.5 * F.softplus(scale)).exp()
        return skip * residual.float() + branch * self.post_norm(output)
