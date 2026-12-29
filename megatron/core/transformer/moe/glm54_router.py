# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Released GLM-5.4 text router, with FP32 expert selection and unbiased weights."""

import torch
import torch.nn.functional as F


def gate_logits(x, weight):
    """Compute router logits using a single FP32 projection."""
    with torch.autocast(x.device.type, enabled=False):
        # Match the reference projection's matrix rank before restoring SBH.
        logits = F.linear(x.reshape(-1, weight.shape[-1]).float(), weight.float())
        return logits.reshape(*x.shape[:-1], weight.shape[0])


def route(logits, expert_bias, topk=8, scale=2.5):
    """Choose experts with the correction bias and normalize their unbiased scores."""
    if expert_bias is None or expert_bias.shape != logits.shape[-1:]:
        raise ValueError('The GLM-5.4 release router requires one correction bias per expert')
    with torch.autocast(logits.device.type, enabled=False):
        scores = logits.float().sigmoid()
        choice = torch.topk(scores + expert_bias.float(), topk, dim=-1, sorted=False).indices
        selected = scores.gather(-1, choice)
        return (selected / (selected.sum(-1, keepdim=True) + 1e-20)) * scale, choice
