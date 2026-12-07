# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bit-exact TE grouped-expert, MultiHeadLatentMoE, and mHC replay under competing GPU work."""

import unittest

import torch
import torch.nn.functional as F

from megatron.core.models.dit.grouped_layers import CoordinateFourierEmbedding
from megatron.core.models.dit.multi_head_moe import GroupedExpertLinear, MultiHeadLatentMoE
from megatron.core.models.dit.multistream_model import (
    ManifoldTransformerLayer,
    MultiStreamDiTConfig,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)


class _GroupedLinearReplayWrapper(torch.nn.Module):
    def __init__(self, proj: GroupedExpertLinear, counts: torch.Tensor):
        super().__init__()
        self.proj = proj
        self.register_buffer("counts", counts)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.proj(inp, self.counts)


class _ManifoldLayerReplayWrapper(torch.nn.Module):
    def __init__(
        self,
        layer: ManifoldTransformerLayer,
        token_tags: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ):
        super().__init__()
        self.layer = layer
        self.register_buffer("token_tags", token_tags)
        self.register_buffer("rot_sin", rotary[0])
        self.register_buffer("rot_cos", rotary[1])
        self.register_buffer("cu_seqlens", cu_seqlens)
        self.max_seqlen = max_seqlen

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.layer(
            hidden, self.token_tags, (self.rot_sin, self.rot_cos), self.cu_seqlens, self.max_seqlen
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA TE grouped expert replay")
class TestGroupedProjectionReplay(unittest.TestCase):
    """Replay TE grouped GEMM, fused MoE permute/router, and fused mHC deterministically."""

    def test_grouped_expert_and_moe_replay_bit_exactly(self):
        seeded(853)
        counts = torch.tensor([257, 0, 31, 736], device="cuda", dtype=torch.int64)
        proj = GroupedExpertLinear(4, 256, 1280, torch.bfloat16).cuda()
        wrapper = _GroupedLinearReplayWrapper(proj, counts)
        x = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        moe = MultiHeadLatentMoE(
            256, 1, 4, 2, 128, torch.bfloat16, moe_permute_fusion=True, moe_router_fusion=True
        ).cuda()
        h = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        cfg = TransformerConfig(
            num_layers=5,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=4,
            kv_channels=16,
            ffn_hidden_size=128,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=32,
            moe_permute_fusion=True,
            moe_router_fusion=True,
            moe_router_load_balancing_type="none",
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            hidden_dropout=0,
            attention_dropout=0,
            transformer_impl="local",
            bf16=True,
            params_dtype=torch.bfloat16,
            gated_linear_unit=True,
            activation_func=F.silu,
            add_bias_linear=False,
            gradient_accumulation_fusion=False,
            cuda_graph_impl="none",
        )
        arch = MultiStreamDiTConfig(
            in_channels=4,
            audio_in_channels=3,
            text_dim=8,
            modality_layers=(0, 1, 3, 4),
            moe_layers=(2,),
            moe_num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=32,
            shared_expert_intermediate_size=32,
            modality_expert_intermediate_size=32,
        )
        layer = ManifoldTransformerLayer(cfg, arch, layer_number=3).cuda()
        tags = torch.tensor([0] * 16 + [1] * 8 + [2] * 8, device="cuda", dtype=torch.long)
        coords = torch.ones(32, 9, device="cuda", dtype=torch.float32)
        coords[:, 2] = torch.arange(32, device="cuda", dtype=torch.float32)
        rotary = CoordinateFourierEmbedding(16)(coords)
        cu_seqlens = torch.tensor([0, 16, 32], device="cuda", dtype=torch.int32)
        mhc_wrapper = _ManifoldLayerReplayWrapper(layer, tags, rotary, cu_seqlens, 16)
        streams_in = torch.randn(
            32, 4 * 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

        with deterministic_algorithms(True):
            assert_module_replays_bit_exact(
                wrapper, (x,), replays=3, contention=True, what="te_grouped_expert_linear_bf16"
            )
            assert_module_replays_bit_exact(
                moe, (h,), replays=3, contention=True, what="multi_head_latent_moe_bf16"
            )
            assert_module_replays_bit_exact(
                mhc_wrapper,
                (streams_in,),
                replays=3,
                contention=True,
                what="manifold_transformer_layer_mhc_bf16",
            )


if __name__ == "__main__":
    unittest.main()
