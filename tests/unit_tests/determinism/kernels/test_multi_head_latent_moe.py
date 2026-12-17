# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact determinism tests for Multi-Head (Latent) MoE on native ``MoELayer``."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HAVE_TE = moe_utils.HAVE_TE


def _multi_head_moe_config(**overrides) -> TransformerConfig:
    """Construct a deterministic Multi-Head MoE ``TransformerConfig``."""
    kwargs = dict(
        num_layers=1,
        hidden_size=512,
        ffn_hidden_size=1024,
        moe_ffn_hidden_size=256,
        num_attention_heads=8,
        num_moe_experts=16,
        moe_num_heads=4,
        moe_head_parallel_size=1,
        moe_latent_size=256,
        moe_use_norm_before_up_proj=True,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.01,
        moe_router_dtype="fp32",
        moe_grouped_gemm=HAVE_TE,
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=True,
        gradient_accumulation_fusion=False,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        deterministic_mode=True,
        normalization="RMSNorm",
        sequence_parallel=False,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _build_moe_layer(config: TransformerConfig) -> MoELayer:
    """Instantiate a ``MoELayer`` with TE or local expert specs."""
    assert config.num_moe_experts is not None
    if config.moe_grouped_gemm and HAVE_TE:
        mlp_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts, moe_grouped_gemm=True
        ).submodules.mlp
    else:
        config.moe_grouped_gemm = False
        mlp_spec = get_gpt_layer_local_submodules(
            num_experts=config.num_moe_experts, moe_grouped_gemm=False
        ).mlp
    layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
    layer.set_layer_number(0)
    with torch.no_grad():
        if layer.router.expert_bias is not None:
            layer.router.expert_bias.copy_(
                torch.linspace(
                    -0.05,
                    0.05,
                    config.num_moe_experts,
                    device=layer.router.expert_bias.device,
                    dtype=layer.router.expert_bias.dtype,
                )
            )
    return layer


class TestMultiHeadMoEDeterminism:
    """Bit-exact contention replay for Multi-Head (Latent) ``MoELayer``."""

    def teardown_method(self, method):
        """Destroy model-parallel state after each test."""
        Utils.destroy_model_parallel()

    def _init(self, ep: int = 1):
        Utils.initialize_model_parallel(expert_model_parallel_size=ep)
        model_parallel_cuda_manual_seed(123)

    @pytest.mark.single_rank
    @pytest.mark.parametrize("moe_num_heads", [1, 4])
    @pytest.mark.parametrize("dispatcher", ["allgather", "alltoall"])
    @pytest.mark.parametrize("grouped_gemm", [False, True])
    def test_single_rank_multi_head_moe_replays(
        self, moe_num_heads: int, dispatcher: str, grouped_gemm: bool
    ):
        """Single-rank Multi-Head Latent ``MoELayer`` replays bit-exactly under contention."""
        if grouped_gemm and not HAVE_TE:
            pytest.skip("TEGroupedMLP requires TransformerEngine")
        self._init(ep=1)
        seeded()
        config = _multi_head_moe_config(
            moe_num_heads=moe_num_heads,
            moe_token_dispatcher_type=dispatcher,
            moe_grouped_gemm=grouped_gemm,
            moe_shared_expert_intermediate_size=256,
        )
        layer = _build_moe_layer(config)
        hidden = torch.randn(512, 2, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            layer,
            (hidden,),
            replays=3,
            contention=True,
            what=(
                f"MoELayer[H={moe_num_heads}, dispatcher={dispatcher}, "
                f"grouped_gemm={grouped_gemm}]"
            ),
        )

    @pytest.mark.parametrize(
        "dispatcher,ep,hp,extra",
        [
            pytest.param("allgather", 4, 2, {}, id="allgather-ep4-hp2"),
            pytest.param("alltoall", 4, 2, {}, id="alltoall-ep4-hp2"),
            pytest.param(
                "alltoall",
                4,
                2,
                {"moe_shared_expert_intermediate_size": 256, "moe_shared_expert_overlap": True},
                id="alltoall-ep4-hp2-shared-overlap",
            ),
            pytest.param("alltoall", 4, 4, {}, id="alltoall-ep4-hp4"),
            pytest.param(
                "flex",
                4,
                2,
                {"moe_flex_dispatcher_backend": "deepep"},
                id="flex-deepep-ep4-hp2",
                marks=pytest.mark.skipif(not HAVE_DEEP_EP, reason="DeepEP not installed"),
            ),
        ],
    )
    def test_distributed_2d_hp_ep_moe_replays(self, dispatcher: str, ep: int, hp: int, extra: dict):
        """Distributed 2D ``(HP, inner_EP)`` ``MoELayer`` replays bit-exactly under contention."""
        if Utils.world_size < ep or Utils.world_size % ep != 0:
            pytest.skip(f"needs world_size divisible by EP={ep}")
        self._init(ep=ep)
        seeded()
        config = _multi_head_moe_config(
            expert_model_parallel_size=ep,
            moe_head_parallel_size=hp,
            moe_token_dispatcher_type=dispatcher,
            **extra,
        )
        layer = _build_moe_layer(config)
        hidden = torch.randn(256, 2, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            layer,
            (hidden,),
            replays=3,
            contention=True,
            what=f"MoELayer[dispatcher={dispatcher}, ep={ep}, hp={hp}, extra={extra}]",
        )
