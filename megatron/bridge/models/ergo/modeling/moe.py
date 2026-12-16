# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Routing and expert computation for Amazon Ergo."""

import torch
from torch import nn
from torch.nn import functional as F

from megatron.bridge.models.ergo.modeling.norms import ErgoRMSNorm
from megatron.core.ops._backends import require
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_utils import get_align_size_for_quantization
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.utils import make_sharded_tensor_for_checkpoint


class ErgoRouter(TopKRouter):
    """Accumulate sigmoid router logits in FP32 from branch-precision operands."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if self.expert_bias is not None:
            mark_keep_in_fp32(self.expert_bias)

    def reset_parameters(self):
        super().reset_parameters()
        self.weight.data = self.weight.data.float()
        mark_keep_in_fp32(self.weight)

    def _apply(self, fn, recurse=True):
        # Module device moves may replace a buffer and discard its keep_in_fp32 annotation.
        bias = self.expert_bias
        result = super()._apply(fn, recurse=recurse)
        if bias is not None:
            if bias.is_meta:
                restored = torch.zeros_like(self.expert_bias, dtype=torch.float32)
            else:
                restored = bias.to(self.expert_bias.device, torch.float32)
            self.expert_bias = mark_keep_in_fp32(restored)
        return result

    def gating(self, input):
        return F.linear(input.float(), self.weight.to(input.dtype).float())

    def forward(self, input, *args, **kwargs):
        probs, routing = super().forward(input, *args, **kwargs)
        return probs.to(input.dtype).float(), routing


class ErgoSharedExpert(SharedExpertMLP):
    """Normalize the shared expert before adding it to the combined routed outputs."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.post_norm = ErgoRMSNorm(config, config.hidden_size, config.layernorm_epsilon)

    def forward(self, hidden_states):
        return self.post_norm(super().forward(hidden_states))


class _ExpertOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.post_norm = ErgoRMSNorm(config, config.hidden_size, config.layernorm_epsilon)
        self.post_norm.weight.allreduce = False
        self.post_norm.weight.sequence_parallel = False

    def forward(self, x):
        return self.post_norm(x)


class ErgoExperts(TEGroupedMLP):
    """Run both grouped GEMMs, then normalize each expert before route weighting."""

    _fused_output = None

    def __init__(self, num_local_experts, config, **kwargs):
        super().__init__(num_local_experts, config, **kwargs)
        self.local_experts = nn.ModuleList(_ExpertOutput(config) for _ in range(num_local_experts))
        self.expert_dp = kwargs["pg_collection"].expt_dp
        if (
            config.moe_token_dispatcher_type == "flex"
            and config.moe_flex_dispatcher_backend == "ncclep"
        ):
            if (
                not self._use_grouped_tensor
                or config.moe_expert_rank_capacity_factor is not None
                or config.moe_ncclep_zero_copy
                or config.params_dtype != torch.bfloat16
            ):
                raise ValueError(
                    "Ergo NCCL EP requires eager dispatch and BF16 GroupedTensor experts."
                )
            self._alignment = get_align_size_for_quantization(config)
            self._fused_output = require(
                "megatron.bridge.models.ergo.modeling.ops.expert_rmsnorm",
                "fused_expert_rmsnorm",
                needed_by="Ergo NCCL EP",
            ).fused_expert_rmsnorm

    def forward(self, hidden_states, tokens_per_expert, permuted_probs):
        # Ergo weights the post-normalized result, not the intermediate activation.
        output, _ = super().forward(
            hidden_states, tokens_per_expert, torch.ones_like(permuted_probs)
        )
        if self._fused_output is not None:
            # NCCL EP combines BF16 rows. Keep the counts on device and avoid
            # materializing the entire routed batch in FP32 on heavily loaded ranks.
            gains = torch.stack([expert.post_norm.weight for expert in self.local_experts])
            weighted = self._fused_output(
                output,
                gains.float(),
                permuted_probs,
                tokens_per_expert,
                self.config.layernorm_epsilon,
                self._alignment,
            )
            return weighted, None
        counts = (
            tokens_per_expert.tolist()
            if isinstance(tokens_per_expert, torch.Tensor)
            else tokens_per_expert
        )
        parts = output.split(counts)
        normalized = torch.cat(
            [expert(x) for expert, x in zip(self.local_experts, parts, strict=True)]
        )
        # Keep weighted routes in FP32 across EP all-to-all and token reduction.
        return normalized.float() * permuted_probs.reshape(-1, 1), None

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        singleton = (metadata or {}).get("singleton_local_shards", False)
        for index, expert in enumerate(self.local_experts):
            expert_id = self.ep_group.rank() * self.num_local_experts + index
            offsets = sharded_offsets
            if singleton:
                key = f"{prefix}experts.{expert_id}.post_norm.weight"
            else:
                key = f"{prefix}experts.post_norm.weight"
                offsets = (*offsets, (len(offsets), expert_id, self.config.num_moe_experts))
            local_key = f"{prefix}local_experts.{index}.post_norm.weight"
            state[local_key] = make_sharded_tensor_for_checkpoint(
                expert.post_norm.weight,
                key,
                prepend_offsets=offsets,
                tp_group=self.tp_group,
                dp_cp_group=self.expert_dp,
            )
        return state


class ErgoMoE(MoELayer):
    """Round the sum over routed experts once, before the branch-precision shared addition."""

    def postprocess(self, output, shared_expert_output):
        routed = super().postprocess(output, None).to(shared_expert_output.dtype)
        return routed + shared_expert_output
