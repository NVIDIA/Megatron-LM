# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Ergo's residual stream, normalization, and expert computation."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.utils import make_sharded_tensor_for_checkpoint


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


class _RotaryInputNorm(ErgoRMSNorm):
    """Round normalized Q/K to the branch dtype before doing rotary arithmetic in FP32."""

    def forward(self, x):
        return super().forward(x).float()


class _RotaryDotProductAttention(TEDotProductAttention):
    """Round the rotated queries and keys once at the attention-kernel boundary."""

    def forward(self, query, key, value, *args, **kwargs):
        return super().forward(query.to(value.dtype), key.to(value.dtype), value, *args, **kwargs)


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

    def __init__(self, num_local_experts, config, **kwargs):
        super().__init__(num_local_experts, config, **kwargs)
        self.local_experts = nn.ModuleList(_ExpertOutput(config) for _ in range(num_local_experts))
        self.expert_dp = kwargs["pg_collection"].expt_dp

    def forward(self, hidden_states, tokens_per_expert, permuted_probs):
        output, _ = super().forward(
            hidden_states, tokens_per_expert, torch.ones_like(permuted_probs)
        )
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


class ErgoSelfAttention(SelfAttention):
    """Select local rotary or global NoPE attention by the physical Hybrid layer number."""

    def __init__(self, config, layer_number, **kwargs):
        global_attention = config.no_rope_freq[layer_number - 1]
        norm = ErgoRMSNorm if global_attention else _RotaryInputNorm
        if global_attention and config.ergo_global_attention_scale is not None:
            norm = partial(_ScaledQKNorm, scale=config.ergo_global_attention_scale**0.5)
        super().__init__(
            config=config,
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            submodules=SelfAttentionSubmodules(
                linear_qkv=TEColumnParallelLinear,
                core_attention=(
                    TEDotProductAttention if global_attention else _RotaryDotProductAttention
                ),
                linear_proj=TERowParallelLinear,
                q_layernorm=norm,
                k_layernorm=norm,
            ),
            **kwargs,
        )


def ergo_stack_spec(config):
    """Use independent attention and FFN TransformerLayers as MFSDP v2 sharding units."""
    projections = MLPSubmodules(linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear)
    experts = partial(
        ErgoExperts,
        submodules=GroupedMLPSubmodules(
            linear_fc1=TEColumnParallelGroupedLinear, linear_fc2=TERowParallelGroupedLinear
        ),
    )
    moe = partial(
        ErgoMoE,
        submodules=MoESubmodules(
            router=ErgoRouter,
            experts=experts,
            shared_experts=partial(ErgoSharedExpert, submodules=projections),
        ),
    )
    residual = ModuleSpec(module=ErgoResidual, params={"config": config})

    def feed_forward(mlp):
        return ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=ErgoRMSNorm, mlp=mlp, mlp_bda=residual
            ),
        )

    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            attention_layer=ModuleSpec(
                module=TransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=ErgoRMSNorm,
                    self_attention=ErgoSelfAttention,
                    self_attn_bda=residual,
                ),
            ),
            mlp_layer=feed_forward(partial(MLP.as_mlp_submodule, submodules=projections)),
            moe_layer=feed_forward(moe),
            final_norm=ErgoRMSNorm,
        ),
    )


class _ScaledQKNorm(ErgoRMSNorm):
    def __init__(self, *args, scale, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale = scale

    def forward(self, x):
        x = super().forward(x)
        return x * x.new_tensor(self.scale)
