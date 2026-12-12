# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for inference-optimized MoE components.

Config is modeled after nanov3 (Nemotron-6 3B Hybrid MoE) with smaller
dimensions for fast unit test execution:
- squared_relu activation (not swiglu/gated)
- sigmoid router score function with expert bias
- topk=6, topk_scaling_factor=2.5
- shared experts
"""

import contextlib
import gc

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.inference.communication.torch_symm_triton import are_tensors_nvls_eligible
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.enums import AttnBackend, InferenceCudaGraphScope
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version, is_torch_min_version
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

# Reusable skip decorators
requires_te = pytest.mark.skipif(
    not is_te_min_version("1.7.0.dev0"), reason="Requires transformer-engine >= 1.7.0"
)
requires_torch_grouped_mm = pytest.mark.skipif(
    not is_torch_min_version("2.10") or not hasattr(torch, '_grouped_mm'),
    reason="Requires PyTorch >= 2.10 with torch._grouped_mm",
)


_NVFP4_ACTIVATIONS = {
    "squared_relu": dict(activation_func=squared_relu, gated_linear_unit=False),
    "swiglu": dict(activation_func=torch.nn.functional.silu, gated_linear_unit=True),
}


def _skip_unless_flashinfer_nvfp4():
    from megatron.core.inference.moe.flashinfer_nvfp4 import HAVE_FLASHINFER_ROUTED_NVFP4

    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("per-token NVFP4 MoE requires Blackwell")
    if not HAVE_FLASHINFER_ROUTED_NVFP4:
        pytest.skip("FlashInfer >= 0.7.0 per-token NVFP4 MoE is unavailable")


# ──────────────────────────────────────────────────────────────────────
# NanoV3-like config (scaled down from 2688→128 hidden, 128→8 experts)
# ──────────────────────────────────────────────────────────────────────

NANOV3_BASE = dict(
    num_layers=4,
    hidden_size=128,
    ffn_hidden_size=128,
    num_attention_heads=4,
    num_query_groups=2,
    num_moe_experts=8,
    moe_ffn_hidden_size=128,
    moe_router_topk=6,
    moe_router_score_function="sigmoid",
    moe_router_enable_expert_bias=True,
    moe_router_topk_scaling_factor=2.5,
    moe_shared_expert_intermediate_size=256,
    moe_router_dtype='fp32',
    moe_shared_expert_overlap=False,
    moe_grouped_gemm=True,
    moe_token_dispatcher_type="alltoall",
    moe_aux_loss_coeff=0.01,
    activation_func=squared_relu,
    normalization="RMSNorm",
    add_bias_linear=False,
    bf16=True,
    params_dtype=torch.bfloat16,
    transformer_impl="inference_optimized",
    expert_tensor_parallel_size=1,
    use_cpu_initialization=True,
    attention_backend=AttnBackend.local,
    cuda_graph_impl="local",
    inference_cuda_graph_scope=InferenceCudaGraphScope.block,
    moe_pad_experts_for_cuda_graph_inference=False,
    mamba_state_dim=128,
    mamba_head_dim=64,
    mamba_num_groups=8,
    mamba_num_heads=64,
)


def _make_base_config(**overrides):
    """Create a TransformerConfig with nanov3-like defaults."""
    params = {**NANOV3_BASE, **overrides}
    return TransformerConfig(**params)


def test_config_accepts_vllm_mxfp8():
    config = _make_base_config(
        inference_grouped_gemm_backend="vllm", fp8="hybrid", fp8_recipe="mxfp8", fp8_param=True
    )

    assert config.inference_grouped_gemm_backend.value == "vllm"


@pytest.mark.parametrize("backend", ["torch", "vllm"])
@pytest.mark.parametrize("gated_linear_unit", [False, True])
def test_config_accepts_mxfp8_batch_invariant_backends(backend, gated_linear_unit):
    """Torch and MXFP8-via-vLLM support squared ReLU and SwiGLU experts."""
    config = _make_base_config(
        inference_grouped_gemm_backend=backend,
        fp8="hybrid",
        fp8_recipe="mxfp8",
        fp8_param=True,
        gated_linear_unit=gated_linear_unit,
        activation_func=(torch.nn.functional.silu if gated_linear_unit else squared_relu),
        batch_invariant_mode=True,
        batch_invariant_backend="te_native",
        attention_backend=AttnBackend.flash,
        flash_attention_version=4,
        attention_dropout=0.0,
    )

    assert config.batch_invariant_mode


@pytest.mark.parametrize("grouped_tensor", [False, True])
def test_config_batch_invariant_device_metadata_gemm(monkeypatch, grouped_tensor):
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "0" if grouped_tensor else "1")
    expected = (
        contextlib.nullcontext()
        if grouped_tensor
        else pytest.raises(AssertionError, match="not just NVTE_GROUPED_LINEAR")
    )
    with expected:
        _make_base_config(
            transformer_impl="transformer_engine",
            moe_token_dispatcher_type="alltoall",
            moe_use_grouped_tensor=grouped_tensor,
            fp8="hybrid",
            fp8_recipe="mxfp8",
            fp8_param=True,
            batch_invariant_mode=True,
            batch_invariant_backend="te_native",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
        )


# ──────────────────────────────────────────────────────────────────────
# InferenceTopKRouter
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.internal
class TestInferenceTopKRouter:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def _make_router(self, **config_overrides):
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.transformer.moe.router import InferenceTopKRouter

        config = _make_base_config(**config_overrides)
        return (
            InferenceTopKRouter(config=config, pg_collection=get_default_pg_collection())
            .cuda()
            .to(torch.bfloat16)
        )

    @pytest.mark.single_rank
    def test_init_rejects_num_groups(self):
        """InferenceTopKRouter requires moe_router_num_groups=None."""
        with pytest.raises(AssertionError, match="moe_router_num_groups"):
            self._make_router(moe_router_num_groups=2)

    def test_config_rejects_non_fp32_router_dtype(self):
        """inference_optimized config requires moe_router_dtype='fp32'."""
        with pytest.raises(ValueError, match="moe-router-dtype"):
            _make_base_config(
                transformer_impl="inference_optimized", add_qkv_bias=False, moe_router_dtype=None
            )

    @pytest.mark.parametrize("score_fn", ["none", "invalid"])
    def test_init_rejects_unsupported_score_function(self, score_fn):
        """InferenceTopKRouter requires sigmoid or softmax score function."""
        with pytest.raises(AssertionError, match="moe_router_score_function"):
            self._make_router(
                moe_router_score_function=score_fn, moe_router_enable_expert_bias=False
            )

    @pytest.mark.parametrize("score_fn", ["sigmoid", "softmax"])
    def test_init_accepts_valid_score_function(self, score_fn):
        """InferenceTopKRouter accepts sigmoid and softmax."""
        # Expert bias only valid with sigmoid; disable it for softmax
        enable_bias = score_fn == "sigmoid"
        router = self._make_router(
            moe_router_score_function=score_fn, moe_router_enable_expert_bias=enable_bias
        )
        assert router is not None

    @pytest.mark.single_rank
    def test_training_mode_forward_returns_sparse(self):
        """In training mode, forward delegates to parent and returns sparse tensors."""
        router = self._make_router()
        router.train()
        num_tokens = 16
        num_experts = NANOV3_BASE["num_moe_experts"]

        input_tensor = torch.randn(
            num_tokens, NANOV3_BASE["hidden_size"], device="cuda", dtype=torch.bfloat16
        )
        probs, routing_map = router(input_tensor)

        # Parent TopKRouter returns [num_tokens, num_experts] sparse routing_map
        assert routing_map.shape == (num_tokens, num_experts)

    def test_inference_vs_training_selects_same_experts(self):
        """Inference and training modes should select the same top-k experts."""
        router = self._make_router()
        num_tokens = 16
        topk = NANOV3_BASE["moe_router_topk"]

        input_tensor = torch.randn(
            num_tokens, NANOV3_BASE["hidden_size"], device="cuda", dtype=torch.bfloat16
        )

        # Training mode: get routing_map (sparse) and extract top expert indices
        _, routing_map = router(input_tensor.clone())
        # routing_map is [num_tokens, num_experts] bool
        training_experts = set()
        for i in range(num_tokens):
            experts_for_token = routing_map[i].nonzero(as_tuple=True)[0]
            for e in experts_for_token:
                training_experts.add((i, e.item()))

        # Inference mode: get top_indices (dense)
        with InferenceMode.active():
            _, top_indices = router(input_tensor.clone())

        inference_experts = set()
        for i in range(num_tokens):
            for k in range(topk):
                inference_experts.add((i, top_indices[i, k].item()))

        # Same expert selections
        assert training_experts == inference_experts


# ──────────────────────────────────────────────────────────────────────
# NCCLAllGatherDispatcher
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.internal
class TestNCCLAllGatherDispatcher:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        gc.collect()
        torch.cuda.empty_cache()

    def _make_dispatcher(self, **config_overrides):
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.transformer.moe.token_dispatcher_inference import NCCLAllGatherDispatcher

        NCCLAllGatherDispatcher.allocate_buffers()
        config_overrides.setdefault("expert_model_parallel_size", Utils.world_size)
        config = _make_base_config(**config_overrides)
        num_local_experts = config.num_moe_experts // Utils.world_size
        ep_rank = torch.distributed.get_rank() if Utils.world_size > 1 else 0
        local_expert_indices = [ep_rank * num_local_experts + i for i in range(num_local_experts)]
        return NCCLAllGatherDispatcher(
            num_local_experts=num_local_experts,
            local_expert_indices=local_expert_indices,
            config=config,
            pg_collection=get_default_pg_collection(),
            runs_metadata_sync=True,
        )

    def test_init(self):
        """Dispatcher can be constructed with nanov3-like config and EP=world_size."""
        dispatcher = self._make_dispatcher()
        assert dispatcher.topk == NANOV3_BASE["moe_router_topk"]
        assert dispatcher.ep_size == Utils.world_size

    def test_init_rejects_batch_invariant_ep(self):
        """Batch-invariant MoE on the inference EP path is NVLS-only on this branch."""
        if Utils.world_size == 1:
            pytest.skip("NCCL batch-invariant rejection is only relevant with expert parallelism.")

        with pytest.raises(ValueError, match="requires inference_moe_token_dispatcher_type"):
            self._make_dispatcher(
                batch_invariant_mode=True,
                attention_backend=AttnBackend.flash,
                flash_attention_version=4,
                attention_dropout=0.0,
                inference_grouped_gemm_backend="torch",
                inference_moe_token_dispatcher_type="nccl",
            )

    @pytest.mark.parametrize(
        "use_allgather_v,empty_first_rank",
        [(False, False), (True, False), (True, True)],
        ids=["False", "True", "True-empty-rank0"],
    )
    def test_dispatch_combine(self, use_allgather_v, empty_first_rank):
        """Dispatch+combine correctness for both CG (equal-count) and prefill (variable-count) paths.

        All ranks share the same global reference tensors (broadcast from rank 0).
        Each rank contributes its own slice, then we verify:
        - dispatch gathers all slices back to the full global tensor
        - combine reduce-scatters the gathered data, giving each rank ep_size * its_slice
        """
        from megatron.core.transformer.moe.token_dispatcher_inference import NCCLAllGatherDispatcher

        if use_allgather_v and Utils.world_size == 1:
            pytest.skip("Variable-token prefill path requires EP > 1")

        dispatcher = self._make_dispatcher()
        ep_size = dispatcher.ep_size
        rank = torch.distributed.get_rank() if ep_size > 1 else 0
        hidden_size = NANOV3_BASE["hidden_size"]
        topk = NANOV3_BASE["moe_router_topk"]
        num_experts = NANOV3_BASE["num_moe_experts"]

        if use_allgather_v:
            # Variable token counts: rank r contributes (r+1)*8 tokens
            tokens_per_rank = [(r + 1) * 8 for r in range(ep_size)]
            if empty_first_rank:
                tokens_per_rank[0] = 0
        else:
            tokens_per_rank = [16] * ep_size

        local_tokens = tokens_per_rank[rank]
        total_tokens = sum(tokens_per_rank)

        NCCLAllGatherDispatcher._use_allgather_v = use_allgather_v

        global_hidden = torch.randn(total_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        global_probs = torch.randn(total_tokens, topk, device="cuda", dtype=torch.float32)
        global_routing_map = torch.randint(0, num_experts, (total_tokens, topk), device="cuda")
        if ep_size > 1:
            torch.distributed.broadcast(global_hidden, src=0)
            torch.distributed.broadcast(global_probs, src=0)
            torch.distributed.broadcast(global_routing_map, src=0)

        offset = sum(tokens_per_rank[:rank])
        hidden = global_hidden[offset : offset + local_tokens].contiguous()
        probs = global_probs[offset : offset + local_tokens].contiguous()
        dispatcher.routing_map = global_routing_map[offset : offset + local_tokens].contiguous()

        if ep_size == 1:
            d_hidden, d_probs = dispatcher.token_dispatch(hidden, probs)
            assert d_hidden is hidden
            assert d_probs is probs
            return

        d_hidden, d_probs = dispatcher.token_dispatch(hidden, probs)

        assert d_hidden.shape == (total_tokens, hidden_size)
        assert d_probs.shape == (total_tokens, topk)
        torch.testing.assert_close(d_hidden, global_hidden, atol=0, rtol=0)
        torch.testing.assert_close(d_probs, global_probs, atol=0, rtol=0)
        torch.testing.assert_close(dispatcher.routing_map, global_routing_map, atol=0, rtol=0)

        # All ranks have identical gathered data, so rank r's reduce-scatter output
        # is ep_size * its slice of global_hidden.
        combined = dispatcher.token_combine(d_hidden)
        assert combined.shape == (local_tokens, hidden_size)
        expected = (global_hidden[offset : offset + local_tokens].float() * ep_size).bfloat16()
        torch.testing.assert_close(combined, expected)


# ──────────────────────────────────────────────────────────────────────
# NVLSAllGatherVDispatcher
# ──────────────────────────────────────────────────────────────────────

_NVLS_ENGINE_MAX_TOKENS = 512

_QWEN3_30B_A3B_MOE = dict(
    hidden_size=2048,
    moe_ffn_hidden_size=768,
    num_moe_experts=128,
    moe_router_topk=8,
    moe_router_score_function="softmax",
    moe_router_pre_softmax=False,
    moe_router_enable_expert_bias=False,
    moe_router_topk_scaling_factor=None,
)


@pytest.mark.internal
class TestNVLSAllGatherVDispatcher:

    @classmethod
    def setup_class(cls):
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        # Contexts built by earlier tests leave class-level dispatcher state, such as the
        # real-token count that masks padded routing rows; start from a clean dispatcher.
        NVLSAllGatherVDispatcher._delete_buffers()
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    @classmethod
    def teardown_class(cls):
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _make_dispatcher(self):
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        if Utils.world_size <= 0 or Utils.world_size & (Utils.world_size - 1):
            pytest.skip("NVLS Triton symmetric-memory barrier requires power-of-two EP size.")

        config = _make_base_config(expert_model_parallel_size=Utils.world_size)
        num_local_experts = config.num_moe_experts // Utils.world_size
        ep_rank = torch.distributed.get_rank() if Utils.world_size > 1 else 0
        local_expert_indices = [ep_rank * num_local_experts + i for i in range(num_local_experts)]
        ep_group = get_expert_model_parallel_group()

        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_NVLS_ENGINE_MAX_TOKENS,
            topk=NANOV3_BASE["moe_router_topk"],
            hidden_size=NANOV3_BASE["hidden_size"],
            tp_ep_group=ep_group,
        )

        return NVLSAllGatherVDispatcher(
            num_local_experts=num_local_experts,
            local_expert_indices=local_expert_indices,
            config=config,
            pg_collection=get_default_pg_collection(),
            runs_metadata_sync=True,
        )

    def test_init(self):
        """Dispatcher can be constructed with nanov3-like config and EP=world_size."""
        dispatcher = self._make_dispatcher()
        assert dispatcher.topk == NANOV3_BASE["moe_router_topk"]
        assert dispatcher.ep_size == Utils.world_size

    @pytest.mark.parametrize("seed", [42, 123, 7])
    @pytest.mark.parametrize(
        "max_rank_tokens",
        # Covers: small, unaligned, power-of-2, and large up to engine_max
        [1, 7, 16, 24, 64, 128, 256, 512],
    )
    def test_cuda_graph_dispatch_combine(self, max_rank_tokens, seed):
        """Dispatch+combine can be captured in a CUDA graph and replayed.

        Uses uneven token counts across EP ranks (rank r gets
        max(1, max_rank_tokens + r - (ep_size - 1)) tokens) to exercise the
        AllGatherV variable-length path. Verifies:
        - AllGatherV output matches the global reference (valid prefix only)
        - ReduceScatterV output matches fp32-accumulated reference
        Exact match (atol=0) is possible because the NVLS triton kernels
        accumulate in fp32 before writing bf16 output.
        """

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        dispatcher = self._make_dispatcher()
        ep_size = dispatcher.ep_size
        hidden_size = NANOV3_BASE["hidden_size"]
        topk = NANOV3_BASE["moe_router_topk"]
        num_experts = NANOV3_BASE["num_moe_experts"]
        rank = torch.distributed.get_rank() if ep_size > 1 else 0

        # Uneven token counts: rank r gets max(1, max_rank_tokens + r - (ep_size-1))
        # so the last rank always has max_rank_tokens (≤ engine_max) and earlier
        # ranks have fewer, exercising the variable-length AllGatherV path.
        tokens_per_rank = [max(1, max_rank_tokens + r - (ep_size - 1)) for r in range(ep_size)]
        local_tokens = tokens_per_rank[rank]
        total_tokens = sum(tokens_per_rank)
        global_max = _NVLS_ENGINE_MAX_TOKENS * ep_size

        global_hidden = torch.randn(total_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        global_probs = torch.randn(total_tokens, topk, device="cuda", dtype=torch.float32)
        global_routing_map = torch.randint(0, num_experts, (total_tokens, topk), device="cuda")
        if ep_size > 1:
            torch.distributed.broadcast(global_hidden, src=0)
            torch.distributed.broadcast(global_probs, src=0)
            torch.distributed.broadcast(global_routing_map, src=0)

        start = sum(tokens_per_rank[:rank])
        end = start + local_tokens
        static_hidden = global_hidden[start:end].contiguous()
        static_probs = global_probs[start:end].contiguous()
        static_routing_map = global_routing_map[start:end].contiguous()

        # Warmup on a side stream
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    dispatcher.routing_map = static_routing_map
                    dispatcher._local_tokens = local_tokens
                    d_hidden, d_probs = dispatcher.token_dispatch(static_hidden, static_probs)
                    dispatcher.token_combine(d_hidden.clone())
            torch.cuda.current_stream().wait_stream(s)

        # Capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dispatcher.routing_map = static_routing_map
            dispatcher._local_tokens = local_tokens
            d_hidden, d_probs = dispatcher.token_dispatch(static_hidden, static_probs)
            graph_hidden = d_hidden[:total_tokens].clone()
            graph_probs = d_probs[:total_tokens].clone()
            graph_routing_map = dispatcher.routing_map[:total_tokens].clone()
            graph_combined = dispatcher.token_combine(d_hidden.clone())

        # dispatch output is (global_max, *); only first total_tokens are valid
        assert d_hidden.shape == (global_max, hidden_size)
        assert d_probs.shape == (global_max, topk)
        assert graph_combined.shape == (local_tokens, hidden_size)

        graph.replay()

        torch.testing.assert_close(graph_hidden, global_hidden, atol=0, rtol=0)
        torch.testing.assert_close(graph_probs, global_probs, atol=0, rtol=0)
        torch.testing.assert_close(graph_routing_map, global_routing_map, atol=0, rtol=0)

        expected_combined = (global_hidden[start:end].float() * ep_size).bfloat16()
        torch.testing.assert_close(graph_combined, expected_combined, atol=0, rtol=0)

    def test_cuda_graph_batch_invariant_combine_uses_ordered_symmetric_memory(self, monkeypatch):
        """Batch-invariant mode should use ordered peer loads on NVLS dispatcher.

        The graph path still writes local partials into the symmetric RSV buffer,
        but the combine must not use multimem.ld_reduce in batch-invariant mode.
        """
        from megatron.core.inference.moe import batch_invariant
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        if Utils.world_size < 2:
            pytest.skip("Ordered RSV combine requires expert-parallel world_size > 1.")

        torch.manual_seed(2026)
        torch.cuda.manual_seed(2026)

        dispatcher = self._make_dispatcher()
        ep_size = dispatcher.ep_size
        hidden_size = NANOV3_BASE["hidden_size"]
        topk = NANOV3_BASE["moe_router_topk"]
        num_experts = NANOV3_BASE["num_moe_experts"]
        rank = torch.distributed.get_rank() if ep_size > 1 else 0

        max_rank_tokens = 24
        tokens_per_rank = [max(1, max_rank_tokens + r - (ep_size - 1)) for r in range(ep_size)]
        local_tokens = tokens_per_rank[rank]
        total_tokens = sum(tokens_per_rank)
        global_max = _NVLS_ENGINE_MAX_TOKENS * ep_size

        global_hidden = torch.randn(total_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        global_probs = torch.randn(total_tokens, topk, device="cuda", dtype=torch.float32)
        global_routing_map = torch.randint(0, num_experts, (total_tokens, topk), device="cuda")
        if ep_size > 1:
            torch.distributed.broadcast(global_hidden, src=0)
            torch.distributed.broadcast(global_probs, src=0)
            torch.distributed.broadcast(global_routing_map, src=0)

        start = sum(tokens_per_rank[:rank])
        end = start + local_tokens
        static_hidden = global_hidden[start:end].contiguous()
        static_probs = global_probs[start:end].contiguous()
        static_routing_map = global_routing_map[start:end].contiguous()

        ordered_calls = {"value": 0}
        orig_ordered_reduce_scatter_v = batch_invariant.ordered_reduce_scatter_v

        def _tracked_ordered_reduce_scatter_v(*args, **kwargs):
            ordered_calls["value"] += 1
            return orig_ordered_reduce_scatter_v(*args, **kwargs)

        monkeypatch.setattr(
            batch_invariant, "ordered_reduce_scatter_v", _tracked_ordered_reduce_scatter_v
        )

        with torch.no_grad(), set_batch_invariant_mode(True):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    dispatcher.routing_map = static_routing_map
                    dispatcher._local_tokens = local_tokens
                    d_hidden, _ = dispatcher.token_dispatch(static_hidden, static_probs)
                    dispatcher.token_combine(d_hidden.clone())
            torch.cuda.current_stream().wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dispatcher.routing_map = static_routing_map
                dispatcher._local_tokens = local_tokens
                d_hidden, _ = dispatcher.token_dispatch(static_hidden, static_probs)
                assert d_hidden.shape[0] == global_max
                graph_combined = dispatcher.token_combine(d_hidden.clone())

            graph.replay()

        assert ordered_calls["value"] > 0
        assert graph_combined.shape == (local_tokens, hidden_size)
        expected_combined = (global_hidden[start:end].float() * ep_size).bfloat16()
        torch.testing.assert_close(graph_combined, expected_combined, atol=0, rtol=0)

    @pytest.mark.parametrize("ep_invariant_combine", [False, True])
    def test_cuda_graph_batch_invariant_moe_layer_uses_ordered_rsv(
        self, monkeypatch, ep_invariant_combine
    ):
        """A real inference MoE layer should use ordered RSV combine in batch-invariant mode.

        This catches the production branch in InferenceGroupedMLP: mcore_fused_moe
        writes deterministic local partials into the symmetric RSV buffer, then
        token_combine uses explicit rank-order fp32 loads.
        """
        from megatron.core.inference.moe import batch_invariant
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        if Utils.world_size < 2:
            pytest.skip("NVLS RSV branch test requires expert-parallel world_size > 1.")
        if Utils.world_size & (Utils.world_size - 1):
            pytest.skip("NVLS Triton symmetric-memory barrier requires power-of-two EP size.")

        torch.manual_seed(2027)
        torch.cuda.manual_seed(2027)

        config = _make_base_config(
            expert_model_parallel_size=Utils.world_size,
            inference_grouped_gemm_backend="torch",
            inference_moe_token_dispatcher_type="nvls",
            batch_invariant_mode=True,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
            moe_shared_expert_intermediate_size=None,
            moe_ep_invariant_combine=ep_invariant_combine,
        )
        ep_group = get_expert_model_parallel_group()
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_NVLS_ENGINE_MAX_TOKENS,
            topk=config.moe_router_topk,
            hidden_size=config.hidden_size,
            tp_ep_group=ep_group,
            ep_invariant_combine=ep_invariant_combine,
        )

        layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()
        assert isinstance(layer._inference_token_dispatcher, NVLSAllGatherVDispatcher)
        layer.token_dispatcher = layer._inference_token_dispatcher
        layer.shared_expert_overlap = layer._inference_token_dispatcher.shared_experts is not None
        assert not hasattr(layer.experts, "_batch_invariant_global_unpermute")

        used_rsv = {"value": False}
        orig_get_rsv_tensor = NVLSAllGatherVDispatcher._get_rsv_tensor.__func__

        def _tracked_get_rsv_tensor(cls):
            tensor = orig_get_rsv_tensor(cls)
            used_rsv["value"] = used_rsv["value"] or tensor is not None
            return tensor

        monkeypatch.setattr(
            NVLSAllGatherVDispatcher, "_get_rsv_tensor", classmethod(_tracked_get_rsv_tensor)
        )
        ordered_calls = {"value": 0}
        orig_ordered_reduce_scatter_v = batch_invariant.ordered_reduce_scatter_v

        def _tracked_ordered_reduce_scatter_v(*args, **kwargs):
            ordered_calls["value"] += 1
            assert kwargs.get("pairwise_tree", False) == ep_invariant_combine
            return orig_ordered_reduce_scatter_v(*args, **kwargs)

        monkeypatch.setattr(
            batch_invariant, "ordered_reduce_scatter_v", _tracked_ordered_reduce_scatter_v
        )

        local_tokens = 16
        hidden_states = torch.randn(
            local_tokens, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        probs = torch.randn(
            local_tokens, config.moe_router_topk, device="cuda", dtype=torch.float32
        )
        routing_map = (
            torch.arange(local_tokens * config.moe_router_topk, device="cuda")
            .reshape(local_tokens, config.moe_router_topk)
            .remainder(config.num_moe_experts)
            .to(torch.int64)
        )

        def _run_expert_and_combine():
            preprocessed_hidden, preprocessed_probs = layer.preprocess(
                hidden_states, probs, routing_map
            )
            dispatched_hidden, dispatched_probs = layer.dispatch(
                preprocessed_hidden, preprocessed_probs
            )
            output, _ = layer.routed_experts_compute(dispatched_hidden, dispatched_probs)
            output = layer.combine(output)
            return layer.postprocess(output, None)

        with torch.no_grad(), InferenceMode.active(), set_batch_invariant_mode(True):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _run_expert_and_combine()
            torch.cuda.current_stream().wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = _run_expert_and_combine()

            graph.replay()
            expected = graph_output.clone()
            graph.replay()
            assert torch.equal(
                graph_output.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
            )

        assert used_rsv["value"]
        assert ordered_calls["value"] > 0
        assert graph_output.shape == hidden_states.shape
        assert graph_output.dtype == torch.bfloat16

    @pytest.mark.parametrize(
        (
            "inference_grouped_gemm_backend",
            "activation_clamp_scale",
            "mxfp8_swiglu",
            "grouped_tensor",
            "shared_expert_overlap",
        ),
        [
            pytest.param("torch", None, False, False, False, id="torch"),
            pytest.param("torch", 0.5, False, False, False, id="torch-clamped"),
            # The vLLM case also overlaps a shared expert with dispatch.
            pytest.param("vllm", None, False, False, True, id="vllm"),
            pytest.param("vllm", 0.5, False, False, False, id="vllm-clamped"),
            pytest.param("torch", None, True, False, False, id="torch-mxfp8-swiglu"),
            pytest.param("vllm", None, True, False, False, id="vllm-mxfp8-swiglu"),
            pytest.param("torch", None, True, True, False, id="torch-mxfp8-device-metadata"),
            pytest.param("vllm", None, True, True, False, id="vllm-mxfp8-device-metadata"),
        ],
    )
    def test_batch_invariant_moe_matches_training(
        self,
        inference_grouped_gemm_backend,
        activation_clamp_scale,
        mxfp8_swiglu,
        grouped_tensor,
        shared_expert_overlap,
        config_overrides=None,
        base_local_tokens=17,
        outlier_tokens=False,
        collect_inference_evidence=False,
        bf16_swiglu=False,
        dispatcher_type="nvls",
    ):
        """The NVLS inference MoE path should exactly match training AllToAll.

        With activation_func_tanh_clamp_scale set, this is the only check that the
        inference clamp kernels reproduce training's ``weighted_clamped_squared_relu``
        through a whole layer rather than one kernel in isolation. The scale is small
        relative to this layer's pre-activations so the tanh saturates rather than
        staying in its near-linear region, where the two paths agree more easily.
        """
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NCCLAllGatherDispatcher,
            NVLSAllGatherVDispatcher,
        )

        if Utils.world_size < 2:
            pytest.skip("Training-to-inference MoE parity requires expert parallelism.")
        if dispatcher_type == "nvls" and Utils.world_size & (Utils.world_size - 1):
            pytest.skip("NVLS Triton symmetric-memory barrier requires power-of-two EP size.")
        if mxfp8_swiglu:
            from megatron.core.fp8_utils import get_fp8_context
            from megatron.core.inference.moe.fused_moe import HAVE_SCALED_GMM
            from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
            from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec

            if not HAVE_SCALED_GMM or torch.cuda.get_device_capability()[0] < 10:
                pytest.skip("MXFP8 scaled_grouped_mm requires PyTorch 2.10+ and Blackwell")

        if grouped_tensor:
            from megatron.core.extensions.transformer_engine import (
                _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR,
            )
            from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
                te_supports_batch_invariant_grouped_gemm,
            )

            if (
                not _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR
                or not te_supports_batch_invariant_grouped_gemm()
            ):
                pytest.skip("Requires TE grouped-tensor API, SM100, and cuBLASLt 13.5.1")

        torch.manual_seed(2028)
        torch.cuda.manual_seed(2028)
        config_overrides = config_overrides or {}
        use_swiglu = mxfp8_swiglu or bf16_swiglu

        config = _make_base_config(
            **config_overrides,
            expert_model_parallel_size=Utils.world_size,
            inference_grouped_gemm_backend=inference_grouped_gemm_backend,
            inference_moe_token_dispatcher_type=dispatcher_type,
            batch_invariant_mode=dispatcher_type == "nvls",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
            moe_shared_expert_intermediate_size=64 if shared_expert_overlap else None,
            moe_shared_expert_overlap=shared_expert_overlap,
            activation_func_tanh_clamp_scale=activation_clamp_scale,
            # The inference clamp kernels target the fused weighted_clamped_squared_relu.
            # The inference squared-ReLU kernel reproduces the fused training op, so train
            # with it. use_fused_weighted_squared_relu defaults to False, which rounds the
            # square to BF16 first (and, when clamped, routes through tanh_soft_clamp,
            # which rounds the clamp to BF16): one ULP away from the kernel either way.
            use_fused_weighted_squared_relu=True,
            gated_linear_unit=use_swiglu,
            activation_func=(torch.nn.functional.silu if use_swiglu else squared_relu),
            bias_activation_fusion=use_swiglu,
            fp8=("hybrid" if mxfp8_swiglu else None),
            fp8_recipe=("mxfp8" if mxfp8_swiglu else "delayed"),
            fp8_param=mxfp8_swiglu,
            use_cpu_initialization=not mxfp8_swiglu,
            batch_invariant_backend="te_native",
        )
        if dispatcher_type == "nvls":
            # The class's symmetric buffers serve every case: SymmetricMemoryManager.get_buffer
            # grows a buffer when a case (e.g. a wider hidden size) needs more room.
            NVLSAllGatherVDispatcher._delete_buffers()
            NVLSAllGatherVDispatcher.allocate_buffers(
                per_rank_worst_case_token_count=_NVLS_ENGINE_MAX_TOKENS,
                topk=config.moe_router_topk,
                hidden_size=config.hidden_size,
                tp_ep_group=get_expert_model_parallel_group(),
                ep_invariant_combine=config.moe_ep_invariant_combine,
            )
        else:
            NCCLAllGatherDispatcher.allocate_buffers()
            NCCLAllGatherDispatcher._use_allgather_v = True

        if mxfp8_swiglu:
            training_config = _make_base_config(
                **config_overrides,
                moe_use_grouped_tensor=grouped_tensor,
                expert_model_parallel_size=Utils.world_size,
                transformer_impl="transformer_engine",
                moe_token_dispatcher_type="alltoall",
                batch_invariant_mode=True,
                batch_invariant_backend="te_native",
                attention_backend=AttnBackend.flash,
                flash_attention_version=4,
                attention_dropout=0.0,
                moe_shared_expert_intermediate_size=64 if shared_expert_overlap else None,
                moe_shared_expert_overlap=shared_expert_overlap,
                gated_linear_unit=True,
                activation_func=torch.nn.functional.silu,
                bias_activation_fusion=True,
                fp8="hybrid",
                fp8_recipe="mxfp8",
                fp8_param=True,
                use_cpu_initialization=False,
            )
            with get_fp8_context(training_config, 0, is_init=True):
                training_layer = (
                    get_moe_module_spec(
                        use_te=True,
                        num_experts=training_config.num_moe_experts,
                        moe_grouped_gemm=True,
                    )(config=training_config)
                    .cuda()
                    .eval()
                )
            with get_fp8_context(config, 0, is_init=True):
                layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()
            layer.load_state_dict(training_layer.state_dict())
            quantize_model_to_mxfp8(layer, backend="triton")
        else:
            layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()

        routes = []

        def record_route(router, _inputs, output):
            probs, routing = output
            if routing.dtype == torch.bool:
                dense_probs = probs.reshape(-1, router.num_experts)
                dense_map = routing.reshape_as(dense_probs)
            else:
                routing = routing.reshape(-1, router.topk).long()
                probs = probs.reshape_as(routing)
                shape = (routing.shape[0], router.num_experts)
                dense_probs = probs.new_zeros(shape).scatter(1, routing, probs)
                dense_map = dense_probs.new_zeros(shape, dtype=torch.bool).scatter(1, routing, True)
            routes.append((dense_probs.detach().clone(), dense_map.detach().clone()))

        routers = (training_layer.router, layer.router) if mxfp8_swiglu else (layer.router,)
        route_handles = [router.register_forward_hook(record_route) for router in routers]
        evidence = None
        original_expert_forward = None
        original_mcore_forward = None
        original_vllm_forward = None
        original_shared_forward = None
        original_token_dispatch = None
        original_token_combine = None
        # The shared-expert overlap run checks where the shared expert ran.
        collect_inference_evidence = collect_inference_evidence or shared_expert_overlap
        if collect_inference_evidence:
            dispatcher = layer._inference_token_dispatcher
            evidence = {
                "dispatch": [],
                "expert": [],
                "expert_backend": [],
                "shared": [],
                "combine": [],
            }
            original_expert_forward = layer.experts.forward
            original_mcore_forward = layer.experts._mcore_fused_moe_forward
            original_vllm_forward = layer.experts._vllm_forward
            original_token_dispatch = dispatcher.token_dispatch
            original_token_combine = dispatcher.token_combine

            def fp64_expert_reference(hidden, probs, routing_map):
                """Independent local-expert arithmetic, then the production EP sum."""
                assert config.activation_func is squared_relu and not config.gated_linear_unit
                valid = int(NCCLAllGatherDispatcher._valid_tokens().item())
                hidden, probs, routing_map = hidden[:valid], probs[:valid], routing_map[:valid]
                experts, local_experts = layer.experts, layer.experts.num_local_experts
                local_route = routing_map - experts.ep_group.rank() * local_experts
                selected = (local_route >= 0) & (local_route < local_experts)
                weights = hidden.new_zeros((valid, local_experts), dtype=torch.float64)
                weights.scatter_add_(
                    1, local_route.clamp(0, local_experts - 1), probs.double() * selected
                )
                fc1 = torch.einsum("th,eih->tei", hidden.double(), experts._fc1_weight.double())
                activated = torch.relu(fc1).square()
                fc2 = torch.einsum("tei,ehi->teh", activated, experts._fc2_weight.double())
                contributions = fc2 * weights.unsqueeze(-1)
                reference = torch.stack((contributions.sum(1), contributions.abs().sum(1)))
                torch.distributed.all_reduce(reference, group=experts.ep_group)
                return reference

            def tracked_expert_forward(*args, **kwargs):
                result = original_expert_forward(*args, **kwargs)
                if InferenceMode.is_active():
                    evidence["expert"].append(
                        {
                            "input_rows": args[0].shape[0],
                            "route_rows": kwargs["routing_map"].shape[0],
                        }
                    )
                    if dispatcher_type == "nccl":
                        evidence["fp64_reference"] = fp64_expert_reference(
                            args[0], args[2], kwargs["routing_map"]
                        )
                return result

            def tracked_mcore_forward(*args, **kwargs):
                evidence["expert_backend"].append("mcore")
                return original_mcore_forward(*args, **kwargs)

            def tracked_vllm_forward(*args, **kwargs):
                evidence["expert_backend"].append("vllm")
                return original_vllm_forward(*args, **kwargs)

            def tracked_token_dispatch(hidden, probs):
                evidence["dispatch"].append(
                    {
                        "local_rows": hidden.shape[0],
                        "local_route_rows": dispatcher.routing_map.shape[0],
                    }
                )
                dispatched_hidden, dispatched_probs = original_token_dispatch(hidden, probs)
                evidence["dispatch"][-1]["dispatched_rows"] = dispatched_hidden.shape[0]
                evidence["dispatch"][-1]["dispatched_route_rows"] = dispatcher.routing_map.shape[0]
                evidence["dispatch"][-1]["valid_rows"] = int(
                    NVLSAllGatherVDispatcher._valid_tokens().item()
                )
                return dispatched_hidden, dispatched_probs

            def tracked_token_combine(hidden):
                combined = original_token_combine(hidden)
                evidence["combine"].append(
                    {"input_rows": hidden.shape[0], "local_output_rows": combined.shape[0]}
                )
                return combined

            layer.experts.forward = tracked_expert_forward
            layer.experts._mcore_fused_moe_forward = tracked_mcore_forward
            layer.experts._vllm_forward = tracked_vllm_forward
            if layer.shared_experts is not None:
                from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

                original_shared_forward = layer.shared_experts.forward

                def tracked_shared_forward(*args, **kwargs):
                    if InferenceMode.is_active():
                        evidence["shared"].append(
                            {
                                "input_rows": args[0].shape[0],
                                "overlap_stream": (
                                    torch.cuda.current_stream() == SharedExpertMLP.stream
                                ),
                            }
                        )
                    return original_shared_forward(*args, **kwargs)

                layer.shared_experts.forward = tracked_shared_forward
            dispatcher.token_dispatch = tracked_token_dispatch
            dispatcher.token_combine = tracked_token_combine

        local_tokens = base_local_tokens + torch.distributed.get_rank()
        if outlier_tokens:
            # Per-token and per-channel log-normal scales give rows the outliers real
            # activations have; plain Gaussian rows do not reach the mismatch.
            generator = torch.Generator(device="cuda").manual_seed(
                4242 + torch.distributed.get_rank()
            )
            hidden_states = torch.randn(
                local_tokens, 1, config.hidden_size, device="cuda", generator=generator
            )
            hidden_states *= torch.exp(
                torch.randn(local_tokens, 1, 1, device="cuda", generator=generator)
            )
            hidden_states *= torch.exp(
                0.5 * torch.randn(1, 1, config.hidden_size, device="cuda", generator=generator)
            )
            hidden_states = hidden_states.to(torch.bfloat16)
        else:
            hidden_states = torch.randn(
                local_tokens, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16
            )

        backend = "te_native" if mxfp8_swiglu or inference_grouped_gemm_backend == "vllm" else None
        synchronous_inference_output = None
        try:
            with torch.no_grad(), set_batch_invariant_mode(config.batch_invariant_mode, backend):
                if mxfp8_swiglu:
                    with get_fp8_context(training_config, 0):
                        training_output, _ = training_layer(hidden_states.clone())
                    with get_fp8_context(config, 0), InferenceMode.active():
                        inference_output, _ = layer(hidden_states.clone())
                else:
                    training_output, _ = layer(hidden_states.clone())
                    if shared_expert_overlap:
                        inference_dispatcher = layer._inference_token_dispatcher
                        shared_experts = inference_dispatcher.shared_experts
                        assert shared_experts is layer.shared_experts
                        inference_dispatcher.shared_experts = None
                        try:
                            with InferenceMode.active():
                                synchronous_inference_output, _ = layer(hidden_states.clone())
                        finally:
                            inference_dispatcher.shared_experts = shared_experts
                    with InferenceMode.active():
                        inference_output, _ = layer(hidden_states.clone())
        finally:
            for handle in route_handles:
                handle.remove()
            if collect_inference_evidence:
                layer.experts.forward = original_expert_forward
                layer.experts._mcore_fused_moe_forward = original_mcore_forward
                layer.experts._vllm_forward = original_vllm_forward
                if original_shared_forward is not None:
                    layer.shared_experts.forward = original_shared_forward
                dispatcher.token_dispatch = original_token_dispatch
                dispatcher.token_combine = original_token_combine
        assert len(routes) == 2 + int(shared_expert_overlap)
        route_rtol = 8 * torch.finfo(torch.float32).eps * (not config.batch_invariant_mode)
        for probs, routing_map in routes[1:]:
            torch.testing.assert_close(probs, routes[0][0], atol=0, rtol=route_rtol)
            assert torch.equal(routing_map, routes[0][1])
        assert torch.isfinite(training_output).all() and torch.isfinite(inference_output).all()
        if config.batch_invariant_mode:
            assert torch.equal(
                inference_output.contiguous().view(torch.uint8),
                training_output.contiguous().view(torch.uint8),
            )
        else:
            counts = dispatcher._local_tokens_per_rank
            start = sum(counts[: torch.distributed.get_rank()])
            rows = slice(start, start + hidden_states.shape[0])
            reference, cancellation_scale = (value[rows] for value in evidence["fp64_reference"])
            for name, output in (("training", training_output), ("inference", inference_output)):
                if not reference.numel():
                    continue
                error = output.reshape_as(reference).double().sub(reference).abs()
                reference_norm, reference_scale = reference.norm(), reference.abs().max()
                cancellation_norm = cancellation_scale.norm()
                assert reference_norm or cancellation_norm or not error.any()
                relative_l2 = error.norm() / (reference_norm or cancellation_norm or 1)
                relative_linf = error.max() / (reference_scale or cancellation_scale.max() or 1)
                evidence[f"{name}_fp64_error"] = (relative_l2.item(), relative_linf.item())
                assert max(relative_l2, relative_linf) <= 6 * 2**-8, evidence
        if synchronous_inference_output is not None:
            torch.testing.assert_close(
                inference_output, synchronous_inference_output, atol=0, rtol=0
            )
        if evidence is not None:
            evidence["shared_cleanup"] = getattr(dispatcher, "_shared_expert_output", None) is None
        if shared_expert_overlap:
            assert len(evidence["dispatch"]) == 2
            assert len(evidence["expert"]) == 2
            assert len(evidence["shared"]) == 2
            assert {receipt["overlap_stream"] for receipt in evidence["shared"]} == {False, True}
            assert all(
                receipt["input_rows"] == evidence["dispatch"][0]["local_rows"]
                for receipt in evidence["shared"]
            )
            assert len(evidence["combine"]) == 2
            assert evidence["shared_cleanup"]
        return evidence

    @pytest.mark.parametrize("backend", ["torch", "vllm"])
    def test_batch_invariant_bf16_swiglu_matches_training(self, backend):
        evidence = self.test_batch_invariant_moe_matches_training(
            backend,
            None,
            False,
            False,
            shared_expert_overlap=False,
            collect_inference_evidence=True,
            bf16_swiglu=True,
        )
        assert evidence["expert_backend"] == ["mcore" if backend == "torch" else "vllm"]

    # vLLM runs MXFP8 experts through the MCore grouped GEMM, which "torch" covers.
    @pytest.mark.parametrize(
        "grouped_gemm_backend,mxfp8_swiglu", [("torch", False), ("torch", True), ("vllm", False)]
    )
    def test_ep_invariant_combine_moe_matches_training(
        self, monkeypatch, grouped_gemm_backend, mxfp8_swiglu
    ):
        """moe_ep_invariant_combine: the engine's subtree partials and pairwise RSV combine
        match the training AllToAll combine tree bitwise.

        Sums of a few bf16 rows are often exact in fp32 in any order, so the layer-level
        equality alone can pass on the default combine; also require the engine to run the
        tree (bit sensitivity is in test_moe_ep_invariant_combine.py).
        """
        import importlib

        from megatron.core.inference.moe import batch_invariant as inference_bi

        # The package re-exports the function under the module's name.
        vllm_moe = importlib.import_module("megatron.core.inference.moe.vllm_fused_moe")

        calls = []
        for module, name in (
            (inference_bi, "tree_combine_forward"),
            (vllm_moe, "tree_combine_topk_forward"),
        ):
            real = getattr(module, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                calls.append(_name)
                return _real(*args, **kwargs)

            monkeypatch.setattr(module, name, spy)
        self.test_batch_invariant_moe_matches_training(
            grouped_gemm_backend,
            None,
            mxfp8_swiglu,
            False,
            shared_expert_overlap=False,
            config_overrides={"moe_ep_invariant_combine": True},
        )
        expected = {"torch": "tree_combine_forward", "vllm": "tree_combine_topk_forward"}[
            grouped_gemm_backend
        ]
        assert expected in calls, calls

    @staticmethod
    def _make_nvfp4_inference_layer(**overrides):
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        _skip_unless_flashinfer_nvfp4()
        if Utils.world_size < 2:
            pytest.skip("NVLS batch-invariant MoE requires expert parallelism.")
        if Utils.world_size & (Utils.world_size - 1):
            pytest.skip("NVLS Triton symmetric-memory barrier requires power-of-two EP size.")
        config = _make_base_config(
            expert_model_parallel_size=Utils.world_size,
            inference_grouped_gemm_backend="flashinfer",
            inference_moe_nvfp4_recipe="per_token",
            inference_moe_token_dispatcher_type="nvls",
            batch_invariant_mode=True,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
            moe_shared_expert_intermediate_size=None,
            **overrides,
        )
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_NVLS_ENGINE_MAX_TOKENS,
            topk=config.moe_router_topk,
            hidden_size=config.hidden_size,
            tp_ep_group=get_expert_model_parallel_group(),
        )
        return get_inference_optimized_moe_spec()(config=config).cuda().eval()

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("activation", _NVFP4_ACTIVATIONS)
    def test_cuda_graph_batch_invariant_nvfp4_moe_layer_uses_ordered_rsv(
        self, monkeypatch, activation
    ):
        """A captured per-token NVFP4 MoE layer replays like eager in batch-invariant mode.

        The FlashInfer kernel writes local partials into the symmetric RSV buffer and the
        combine reduces them in rank order, as for the torch MXFP8 path.
        """
        from megatron.core.inference.moe import batch_invariant
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        torch.manual_seed(2027)
        torch.cuda.manual_seed(2027)
        layer = self._make_nvfp4_inference_layer(**_NVFP4_ACTIVATIONS[activation])
        assert isinstance(layer._inference_token_dispatcher, NVLSAllGatherVDispatcher)

        used_rsv = {"value": False}
        orig_get_rsv_tensor = NVLSAllGatherVDispatcher._get_rsv_tensor.__func__

        def _tracked_get_rsv_tensor(cls):
            tensor = orig_get_rsv_tensor(cls)
            used_rsv["value"] = used_rsv["value"] or tensor is not None
            return tensor

        monkeypatch.setattr(
            NVLSAllGatherVDispatcher, "_get_rsv_tensor", classmethod(_tracked_get_rsv_tensor)
        )
        ordered_calls = {"value": 0}
        orig_ordered_reduce_scatter_v = batch_invariant.ordered_reduce_scatter_v

        def _tracked_ordered_reduce_scatter_v(*args, **kwargs):
            ordered_calls["value"] += 1
            return orig_ordered_reduce_scatter_v(*args, **kwargs)

        monkeypatch.setattr(
            batch_invariant, "ordered_reduce_scatter_v", _tracked_ordered_reduce_scatter_v
        )

        local_tokens = 16 + torch.distributed.get_rank()
        static_hidden = torch.randn(
            local_tokens, 1, layer.config.hidden_size, device="cuda", dtype=torch.bfloat16
        )

        def _eager(hidden):
            output, _ = layer(hidden.clone())
            return output

        with torch.no_grad(), InferenceMode.active(), set_batch_invariant_mode(True):
            # The first forward builds the NVFP4 weights and kernel wrappers eagerly.
            _eager(static_hidden)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    layer(static_hidden)
            torch.cuda.current_stream().wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output, _ = layer(static_hidden)

            static_hidden.copy_(torch.randn_like(static_hidden))
            graph.replay()
            eager_output = _eager(static_hidden)

        assert used_rsv["value"]
        assert ordered_calls["value"] > 0
        torch.testing.assert_close(graph_output, eager_output, atol=0, rtol=0)

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("activation", _NVFP4_ACTIVATIONS)
    def test_batch_invariant_nvfp4_moe_matches_training(self, monkeypatch, activation):
        """Per-token NVFP4 generation against TE row-scaled NVFP4 training.

        TE's NVFP4 recipe with row-scaled activations, 1D weight blocks and no random
        Hadamard transform or stochastic rounding is the training-side form of this recipe,
        as TE MXFP8 is for the MXFP8 inference path. Generation must be much closer to it
        than to BF16 training. Bitwise parity is not reached yet: training applies routing
        probabilities before the FC2-input quantization (generation applies them in the
        finalize), the fused FC2-input quantization uses approximate reciprocals regardless
        of FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH, and the GEMMs differ in rounding of the
        FC1 output and accumulation order.
        Until those are aligned the exact comparison is an expected failure.
        """
        from megatron.core import fp4_utils
        from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        recipe_module = pytest.importorskip("transformer_engine.common.recipe")
        if "row_scaled_activation" not in getattr(
            recipe_module.NVFP4BlockScaling, "__dataclass_fields__", {}
        ):
            pytest.skip("Requires Transformer Engine with row-scaled NVFP4 activations.")
        # IEEE scale rounding, which the TE quantizer uses; fast math is approximate.
        monkeypatch.setenv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "1")
        recipe = recipe_module.NVFP4BlockScaling(
            disable_rht=True,
            disable_stochastic_rounding=True,
            disable_2d_quantization=True,
            row_scaled_activation=True,
        )
        monkeypatch.setattr(fp4_utils, "get_fp4_recipe", lambda config: recipe)

        torch.manual_seed(2028)
        torch.cuda.manual_seed(2028)
        activation_overrides = dict(_NVFP4_ACTIVATIONS[activation])
        if activation == "squared_relu":
            activation_overrides["use_fused_weighted_squared_relu"] = True
        layer = self._make_nvfp4_inference_layer(**activation_overrides)
        # Batch-invariant MoE configs reject fp4, so training gets its own config.
        training_config = _make_base_config(
            expert_model_parallel_size=Utils.world_size,
            transformer_impl="transformer_engine",
            moe_token_dispatcher_type="alltoall",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
            moe_shared_expert_intermediate_size=None,
            fp4="e2m1",
            fp4_recipe="nvfp4",
            **activation_overrides,
        )
        training_layer = (
            get_moe_module_spec(
                use_te=True, num_experts=training_config.num_moe_experts, moe_grouped_gemm=True
            )(config=training_config)
            .cuda()
            .eval()
        )
        layer.load_state_dict(training_layer.state_dict())

        local_tokens = 17 + torch.distributed.get_rank()
        hidden_states = torch.randn(
            local_tokens, 1, training_config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        with torch.no_grad():
            bf16_output, _ = training_layer(hidden_states.clone())
            with fp4_utils.get_fp4_context(training_config, 0):
                training_output, _ = training_layer(hidden_states.clone())
            with set_batch_invariant_mode(True), InferenceMode.active():
                inference_output, _ = layer(hidden_states.clone())

        def _relative_error(output, reference):
            diff = (output.float() - reference.float()).norm()
            return (diff / reference.float().norm()).item()

        train_gen_error = _relative_error(inference_output, training_output)
        recipe_error = _relative_error(inference_output, bf16_output)
        assert not torch.equal(training_output, bf16_output), "TE NVFP4 training did not run"
        assert train_gen_error < 0.5 * recipe_error, (train_gen_error, recipe_error)
        if not torch.equal(inference_output, training_output):
            pytest.xfail(
                "per-token NVFP4 generation is not bitwise equal to TE row-scaled NVFP4 "
                f"training: relative error {train_gen_error:.3g} (vs BF16: {recipe_error:.3g}), "
                f"max abs diff {(inference_output - training_output).abs().max().item():.3g}"
            )

    def test_batch_invariant_mxfp8_moe_matches_training_with_outlier_tokens(self):
        """Qwen3-30B-A3B experts and router, fed tokens with outlier scales.

        Gaussian tokens through the default 128-wide layer never reach the case where
        an outlier token's largest outputs differ by one BF16 ULP between training
        and inference.
        """
        self.test_batch_invariant_moe_matches_training(
            "torch",
            None,
            True,
            False,
            shared_expert_overlap=False,
            config_overrides=_QWEN3_30B_A3B_MOE,
            base_local_tokens=500,
            outlier_tokens=True,
        )

    def test_vllm_selected_mxfp8_uses_mcore_scaled_grouped_gemm(self):
        evidence = self.test_batch_invariant_moe_matches_training(
            "vllm",
            None,
            True,
            False,
            shared_expert_overlap=False,
            config_overrides={"inference_moe_disable_fused_quant_kernels": True},
            collect_inference_evidence=True,
        )

        assert evidence["expert_backend"] == ["mcore"]

    @pytest.mark.parametrize(
        ("backend", "dispatcher_type", "base_local_tokens"),
        [("vllm", "nccl", 1)],
        ids=["nccl-positive"],
    )
    def test_moe_with_variable_ep_work(self, backend, dispatcher_type, base_local_tokens):
        if Utils.world_size < 2:
            pytest.skip("Variable-work expert parallelism requires at least two ranks.")

        rank = torch.distributed.get_rank()
        expected_local_rows = base_local_tokens + rank
        expected_total = Utils.world_size * base_local_tokens + sum(range(Utils.world_size))
        evidence = self.test_batch_invariant_moe_matches_training(
            backend,
            None,
            False,
            False,
            shared_expert_overlap=False,
            base_local_tokens=base_local_tokens,
            collect_inference_evidence=True,
            dispatcher_type=dispatcher_type,
        )

        assert expected_total > 0
        assert len(evidence["dispatch"]) == 1
        dispatch = evidence["dispatch"][0]
        assert dispatch["local_rows"] == expected_local_rows
        assert dispatch["local_route_rows"] == expected_local_rows
        assert dispatch["valid_rows"] == expected_total
        assert dispatch["dispatched_rows"] >= dispatch["valid_rows"]
        assert dispatch["dispatched_route_rows"] == dispatch["dispatched_rows"]
        assert len(evidence["expert"]) == 1
        assert evidence["expert_backend"] == ["mcore" if backend == "torch" else "vllm"]
        assert evidence["expert"][0]["input_rows"] >= expected_total
        assert evidence["expert"][0]["route_rows"] >= expected_total
        assert evidence["combine"][0]["local_output_rows"] == expected_local_rows

    def test_nvls_cuda_graph_replay_masks_changed_zero_rank_work(self):
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        if Utils.world_size < 2:
            pytest.skip("Changed-count NVLS replay requires expert parallelism.")
        if Utils.world_size & (Utils.world_size - 1):
            pytest.skip("NVLS metadata barriers require power-of-two EP size.")

        config = _make_base_config(
            expert_model_parallel_size=Utils.world_size,
            inference_grouped_gemm_backend="vllm",
            inference_moe_token_dispatcher_type="nvls",
            batch_invariant_mode=True,
            batch_invariant_backend="te_native",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
            moe_shared_expert_intermediate_size=None,
        )
        NVLSAllGatherVDispatcher._delete_buffers()
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_NVLS_ENGINE_MAX_TOKENS,
            topk=config.moe_router_topk,
            hidden_size=config.hidden_size,
            tp_ep_group=get_expert_model_parallel_group(),
        )

        layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()
        reference = get_inference_optimized_moe_spec()(config=config).cuda().eval()
        reference.load_state_dict(layer.state_dict())
        dispatcher = layer._inference_token_dispatcher
        fixed_rows = 8
        rank = torch.distributed.get_rank()
        live_count = torch.zeros(1, dtype=torch.int32, device="cuda")
        NVLSAllGatherVDispatcher.set_real_token_count_tensor(live_count)
        static_hidden = torch.empty(
            fixed_rows, 1, config.hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        scenario_counts = [
            [0 if peer == 0 else min(fixed_rows, peer + 3) for peer in range(Utils.world_size)],
            [5 if peer == 0 else min(fixed_rows, peer + 1) for peer in range(Utils.world_size)],
        ]
        generator = torch.Generator(device="cuda").manual_seed(9000 + rank)
        scenario_inputs = [
            torch.randn(
                static_hidden.shape, dtype=static_hidden.dtype, device="cuda", generator=generator
            )
            for _ in scenario_counts
        ]

        expert_replays = torch.zeros(1, dtype=torch.int32, device="cuda")
        original_expert_forward = layer.experts.forward

        def counted_expert_forward(*args, **kwargs):
            expert_replays.add_(1)
            return original_expert_forward(*args, **kwargs)

        layer.experts.forward = counted_expert_forward
        static_hidden.copy_(scenario_inputs[0])
        live_count.fill_(scenario_counts[0][rank])
        with (
            torch.no_grad(),
            InferenceMode.active(),
            set_batch_invariant_mode(True, backend="te_native"),
        ):
            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    layer(static_hidden)
                    reference(static_hidden)
            torch.cuda.current_stream().wait_stream(warmup)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output, _ = layer(static_hidden)

            for inputs, counts in zip(scenario_inputs, scenario_counts):
                static_hidden.copy_(inputs)
                live_count.fill_(counts[rank])
                reference_output, _ = reference(static_hidden)
                expert_replays.zero_()
                graph.replay()
                torch.cuda.synchronize()

                assert expert_replays.item() == 1
                torch.testing.assert_close(graph_output, reference_output, atol=0, rtol=0)
                assert torch.count_nonzero(graph_output[counts[rank] :]).item() == 0
                routed = dispatcher.routing_map[: fixed_rows * Utils.world_size]
                for peer, peer_count in enumerate(counts):
                    peer_routes = routed[peer * fixed_rows : (peer + 1) * fixed_rows]
                    assert torch.all(peer_routes[:peer_count] >= 0)
                    assert torch.all(peer_routes[peer_count:] == -1)

        assert scenario_counts[0][0] == 0 and sum(scenario_counts[0]) > 0


# ──────────────────────────────────────────────────────────────────────
# Dispatcher metadata of MTP forwards
# ──────────────────────────────────────────────────────────────────────

_MTP_MOE_HIDDEN = 64
_MTP_MOE_LOCAL_EXPERTS = 4
_MTP_MOE_TOPK = 2
_MTP_MOE_PER_RANK_MAX_TOKENS = 32


def _build_gpt_with_moe_in_decoder_and_mtp(dispatcher_type, ep_size):
    """Smallest GPTModel with inference MoE layers in both its decoder and its MTP block."""
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_inference_spec,
        get_gpt_mtp_block_spec,
    )
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
    num_experts = _MTP_MOE_LOCAL_EXPERTS * ep_size
    config = TransformerConfig(
        num_layers=2,
        hidden_size=_MTP_MOE_HIDDEN,
        num_attention_heads=4,
        use_cpu_initialization=True,
        params_dtype=torch.bfloat16,
        bf16=True,
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        activation_func=squared_relu,
        num_moe_experts=num_experts,
        moe_router_topk=_MTP_MOE_TOPK,
        moe_router_dtype="fp32",
        expert_model_parallel_size=ep_size,
        inference_moe_token_dispatcher_type=dispatcher_type,
        mtp_num_layers=2,
    )
    layer_spec = get_gpt_layer_with_inference_spec(num_experts=num_experts)
    mtp_block_spec = get_gpt_mtp_block_spec(
        config=config, spec=layer_spec, use_transformer_engine=False
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=layer_spec,
        vocab_size=128,
        max_sequence_length=64,
        parallel_output=True,
        pre_process=True,
        post_process=True,
        mtp_block_spec=mtp_block_spec,
        position_embedding_type="none",
    )
    return model.cuda().eval()


def _build_synced_model(dispatcher_type, ep_size):
    """The model above with its metadata-sync flags set, and the NVLS buffers it dispatches into."""
    from megatron.core.inference.utils import set_moe_metadata_sync
    from megatron.core.parallel_state import get_expert_model_parallel_group
    from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher

    if dispatcher_type == "nvls" and ep_size & (ep_size - 1):
        pytest.skip("NVLS Triton symmetric-memory barrier requires power-of-two EP size.")
    model = _build_gpt_with_moe_in_decoder_and_mtp(dispatcher_type, ep_size)
    set_moe_metadata_sync(model)
    if dispatcher_type == "nvls" and ep_size > 1:
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_MTP_MOE_PER_RANK_MAX_TOKENS,
            topk=_MTP_MOE_TOPK,
            hidden_size=_MTP_MOE_HIDDEN,
            tp_ep_group=get_expert_model_parallel_group(),
        )
    return model


def _inference_dispatchers(model):
    """Inference dispatchers of the decoder's MoE layers and of each MTP layer's MoE layers."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    def dispatchers(module):
        return [m._inference_token_dispatcher for m in module.modules() if isinstance(m, MoELayer)]

    return dispatchers(model.decoder), [dispatchers(layer) for layer in model.mtp.layers]


def _forward_rows(seed, counts, ep_rank):
    """Rank-major rows of one forward (identical on every rank) and this rank's own rows."""
    generator = torch.Generator().manual_seed(seed)
    total = sum(counts)
    global_rows = (
        torch.randn(total, _MTP_MOE_HIDDEN, generator=generator).to(torch.bfloat16).cuda(),
        torch.randint(
            0, _MTP_MOE_LOCAL_EXPERTS, (total, _MTP_MOE_TOPK), generator=generator
        ).cuda(),
        torch.rand(total, _MTP_MOE_TOPK, generator=generator).cuda(),
    )
    start = sum(counts[:ep_rank])
    local_rows = tuple(t[start : start + counts[ep_rank]].clone() for t in global_rows)
    return global_rows, local_rows


def _moe_round_trip(dispatcher, hidden, routing_map, probs):
    """One inference MoE layer through `dispatcher`, with identity experts.

    The experts produce rows only inside the valid-token window they read from the shared
    count, as InferenceGroupedMLP does. Rows past it are NaN, so a combine that returns a row
    the experts never produced is caught.
    """
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        InferenceAllGatherDispatcherBase,
        NVLSAllGatherVDispatcher,
    )

    h, p = dispatcher.dispatch_preprocess(hidden.unsqueeze(1), routing_map, probs)
    h, p = dispatcher.token_dispatch(h, p)
    h, _, p = dispatcher.dispatch_postprocess(h, p)
    valid = int(InferenceAllGatherDispatcherBase._valid_tokens().item())
    step_metadata = None
    if isinstance(dispatcher, NVLSAllGatherVDispatcher) and dispatcher.ep_size > 1:
        step_metadata = NVLSAllGatherVDispatcher._step_metadata.tolist()
    gathered = h.clone()
    expert_output = torch.full(h.shape, float("nan"), dtype=torch.float32, device=h.device)
    expert_output[:valid] = h[:valid].float()
    combined = dispatcher.token_combine(dispatcher.combine_preprocess(expert_output))
    return valid, step_metadata, gathered, dispatcher.combine_postprocess(combined)


@pytest.mark.internal
@requires_te
class TestMTPDispatcherMetadata:
    """Each MTP layer's MoE refreshes the dispatcher metadata for its own forward.

    A speculative-decoding step runs the main forward over V tokens per EP rank, then each MTP
    layer as a forward of its own over R <= V request-shaped rows. The MTP layer's MoE must not
    reuse the main forward's metadata: neither the valid-token count that bounds the fused-MoE
    kernels nor, at EP > 1, the per-rank token layout of the all-gather and reduce-scatter.
    """

    @pytest.fixture
    def expert_parallel(self, request, monkeypatch):
        """EP process groups and fresh process-global inference MoE state for one test."""
        from megatron.core.inference import utils as inference_utils
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            InferenceAllGatherDispatcherBase,
            NCCLAllGatherDispatcher,
            NVLSAllGatherVDispatcher,
        )

        # 1, or None for EP = world size (as in the dispatcher tests above).
        param = getattr(request, "param", 1)
        ep_size = param or Utils.world_size
        if param is None and ep_size == 1:
            pytest.skip("Expert parallelism requires world_size > 1.")
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=ep_size)
        # The MoE layer cache and the metadata-sync flags are set once per process, from the
        # first model; every test here builds a new one.
        monkeypatch.setattr(inference_utils, "moe_layer_cache", None)
        monkeypatch.setattr(inference_utils, "_moe_metadata_sync_initialized", False)
        monkeypatch.setattr(InferenceAllGatherDispatcherBase, "_valid_tokens_tensor", None)
        monkeypatch.setattr(InferenceAllGatherDispatcherBase, "_host_valid_tokens_estimate", None)
        # Uneven per-rank counts take the NCCL dispatcher's eager (variable-count) path.
        monkeypatch.setattr(NCCLAllGatherDispatcher, "_use_allgather_v", True)
        monkeypatch.setattr(NCCLAllGatherDispatcher, "_local_tokens_per_rank", None)
        # No inference context binds the routing-mask count, so every row is real.
        monkeypatch.setattr(NVLSAllGatherVDispatcher, "_real_token_count_tensor", None)
        InferenceAllGatherDispatcherBase.allocate_valid_tokens_tensor()
        # The model build pins the NVTE attention backend variables the conftest presets.
        clear_nvte_env_vars()
        SymmetricMemoryManager.destroy()
        try:
            yield ep_size
        finally:
            torch.cuda.synchronize()
            NVLSAllGatherVDispatcher._delete_buffers()
            SymmetricMemoryManager.destroy()
            Utils.destroy_model_parallel()

    def test_first_moe_layer_of_each_forward_syncs_metadata(self, expert_parallel):
        """One dispatcher per forward refreshes: the decoder's first and each MTP layer's."""
        from megatron.core.inference.utils import set_moe_metadata_sync

        model = _build_gpt_with_moe_in_decoder_and_mtp("nvls", expert_parallel)
        set_moe_metadata_sync(model)

        decoder, mtp_layers = _inference_dispatchers(model)
        assert [d._runs_metadata_sync for d in decoder] == [True, False]
        assert [[d._runs_metadata_sync for d in layer] for layer in mtp_layers] == [[True], [True]]

    @pytest.mark.parametrize("expert_parallel", [1, None], indirect=True, ids=["ep1", "ep_world"])
    @pytest.mark.parametrize("dispatcher_type", ["nccl", "nvls"])
    def test_mtp_forwards_see_their_own_metadata(self, dispatcher_type, expert_parallel):
        """Main forward, then two MTP-layer forwards with fewer rows: every MoE layer sees the
        valid-token count and EP layout of its own forward, and gets back exactly its rows."""
        from megatron.core.parallel_state import get_expert_model_parallel_rank

        ep_size = expert_parallel
        ep_rank = get_expert_model_parallel_rank()
        decoder, mtp_layers = _inference_dispatchers(_build_synced_model(dispatcher_type, ep_size))

        # Per-rank token counts (alternating over EP ranks): the main forward, the MTP layer-0
        # forward (e.g. the draft-KV commit pass), and the MTP layer-1 forward (a draft depth).
        forwards = [
            (decoder, [(8, 6)[r % 2] for r in range(ep_size)]),
            (mtp_layers[0], [(5, 4)[r % 2] for r in range(ep_size)]),
            (mtp_layers[1], [(3, 2)[r % 2] for r in range(ep_size)]),
        ]
        observed = []
        for seed, (dispatchers, counts) in enumerate(forwards):
            global_rows, local_rows = _forward_rows(seed, counts, ep_rank)
            for dispatcher in dispatchers:
                round_trip = _moe_round_trip(dispatcher, *local_rows)
                observed.append((counts, global_rows, local_rows, round_trip))
        torch.cuda.synchronize()

        for counts, global_rows, local_rows, round_trip in observed:
            valid, step_metadata, gathered, combined = round_trip
            total = sum(counts)
            assert (
                valid == total
            ), f"MoE layer of a forward with per-rank counts {counts} read valid_tokens={valid}"
            if step_metadata is not None:
                assert step_metadata == [total, sum(counts[:ep_rank]), max(counts)]
            assert torch.equal(gathered[:total], global_rows[0])
            expected = (local_rows[0].float() * ep_size).to(torch.bfloat16).unsqueeze(1)
            assert torch.equal(combined, expected)

    @pytest.mark.parametrize("expert_parallel", [1, None], indirect=True, ids=["ep1", "ep_world"])
    @pytest.mark.parametrize("dispatcher_type", ["nccl", "nvls"])
    def test_mtp_forward_refreshes_metadata_eager_and_graphed(
        self, dispatcher_type, expert_parallel, monkeypatch
    ):
        """Real `compute_mtp_single_step` forwards, eager and replayed from a CUDA graph captured
        like the MTP graphs: each MTP layer's experts read its own forward's valid-token count,
        never the one the main forward left behind."""
        from megatron.core.inference.utils import InferenceMode
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            InferenceAllGatherDispatcherBase,
            NCCLAllGatherDispatcher,
        )

        ep_size = expert_parallel
        model = _build_synced_model(dispatcher_type, ep_size)
        # Equal per-rank counts, so NCCL takes the fixed-count path a CUDA graph captures.
        monkeypatch.setattr(NCCLAllGatherDispatcher, "_use_allgather_v", False)
        main_tokens, mtp_rows = 16, 4

        def moe_layers(module):
            return [m for m in module.modules() if isinstance(m, MoELayer)]

        # Each MoE layer's experts record, on device so that a graph replay records too, the
        # count InferenceGroupedMLP passes to the fused MoE, and return zeros.
        seen = {}

        def record_valid_tokens(moe_layer):
            seen[moe_layer] = torch.zeros(1, dtype=torch.int32, device="cuda")

            def forward(dispatched_input, tokens_per_expert, permuted_probs, routing_map=None):
                seen[moe_layer].copy_(InferenceAllGatherDispatcherBase._valid_tokens())
                return torch.zeros_like(dispatched_input, dtype=torch.float32), None

            monkeypatch.setattr(moe_layer.experts, "forward", forward)

        decoder_moe = moe_layers(model.decoder)
        mtp_moe = [moe_layers(layer) for layer in model.mtp.layers]
        for moe_layer in decoder_moe + [m for layer in mtp_moe for m in layer]:
            record_valid_tokens(moe_layer)

        hidden = torch.randn(mtp_rows, 1, _MTP_MOE_HIDDEN, device="cuda", dtype=torch.bfloat16)
        token_ids = torch.randint(0, 128, (1, mtp_rows), device="cuda")
        position_ids = torch.arange(mtp_rows, device="cuda").unsqueeze(0)

        def main_forward():
            main_hidden = torch.randn(
                main_tokens, 1, _MTP_MOE_HIDDEN, device="cuda", dtype=torch.bfloat16
            )
            for moe_layer in decoder_moe:
                moe_layer(main_hidden)

        def mtp_forward(depth):
            return model.compute_mtp_single_step(
                hidden_states=hidden,
                next_token_ids=token_ids,
                position_ids=position_ids,
                depth=depth,
                eager=True,
            )

        with InferenceMode.active(), torch.inference_mode():
            main_forward()
            eager_counts = []
            for depth, layer_moe in enumerate(mtp_moe):
                mtp_forward(depth)
                eager_counts.append(
                    (
                        [int(seen[m].item()) for m in layer_moe],
                        InferenceAllGatherDispatcherBase._get_host_valid_tokens_estimate(),
                    )
                )
            # Assert on the eager forwards before capturing, and release the graph before
            # asserting on its replay: a failed test's frames outlive it, and a live graph that
            # captured an NCCL collective blocks destroying that communicator at teardown.
            assert [int(seen[m].item()) for m in decoder_moe] == [main_tokens * ep_size] * 2
            assert eager_counts == [([mtp_rows * ep_size], mtp_rows * ep_size)] * 2

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    mtp_forward(0)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    mtp_forward(0)
                # Replay after a main forward, as each step does.
                main_forward()
                seen[mtp_moe[0][0]].fill_(-1)
                graph.replay()
                torch.cuda.synchronize()
            finally:
                graph.reset()

        assert int(seen[mtp_moe[0][0]].item()) == mtp_rows * ep_size


# ──────────────────────────────────────────────────────────────────────
# symmetric-memory collective ordering (explicit barrier-before-reuse)
# ──────────────────────────────────────────────────────────────────────

# Hidden size chosen so each bf16 row is 16-byte aligned (an NVLS requirement).
_ORDERING_HIDDEN = 1024
_ORDERING_LOCAL_ROWS = 4


@pytest.mark.internal
class TestSymmCollectiveOrdering:
    """Explicit ``barrier_before`` buffer-reuse ordering over real NVLS collectives.

    These run the real Triton multimem all-gather / reduce-scatter kernels on
    actual symmetric memory and verify that the callers' explicit
    ``barrier_before`` decision produces correct data:

      - a reduce-scatter already synchronizes ranks, so a following all-gather is
        correct with ``barrier_before=False``;
      - two consecutive all-gathers reuse the buffer, so the second must pass
        ``barrier_before=True`` (the MTP eh_proj / output-projection hazard) and
        still gather correctly.

    The barrier is requested explicitly at the call site — there is no global op
    tracking — so these tests exercise the flag the production layers set.
    """

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(tensor_model_parallel_size=Utils.world_size)

    @classmethod
    def teardown_class(cls):
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _require_nvls_buffer(self):
        """Return (tp_group, buffer) or skip if NVLS symmetric memory is unavailable."""
        from megatron.core import parallel_state
        from megatron.core.inference.communication.torch_symm_triton.utils import (
            is_device_nvls_capable,
        )
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

        device = torch.device("cuda", torch.cuda.current_device())
        if not is_device_nvls_capable(device):
            pytest.skip("NVLS multicast requires a Hopper+ GPU (SM >= 9)")
        tp_group = parallel_state.get_tensor_model_parallel_group()
        if torch.distributed.get_world_size(tp_group) < 2:
            pytest.skip("requires a tensor-model-parallel world size >= 2")
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=tp_group)
        if buf.symm_mem_hdl is None:
            pytest.skip(f"symmetric memory unavailable: {buf.init_failure_reason}")
        return tp_group, buf

    def _run_all_gather(self, buf, tp_group, *, barrier_before=False):
        """Real all-gather of a rank-tagged tensor into the shared 'tp' buffer."""
        from megatron.core.inference.communication.torch_symm_triton.collectives import (
            multimem_all_gather,
        )

        world = torch.distributed.get_world_size(tp_group)
        rank = torch.distributed.get_rank(tp_group)
        # Each rank contributes rows filled with its own (1-based) rank id.
        x = torch.full(
            (_ORDERING_LOCAL_ROWS, _ORDERING_HIDDEN),
            float(rank + 1),
            dtype=torch.bfloat16,
            device="cuda",
        )
        symm = buf.maybe_get_tensor(
            [_ORDERING_LOCAL_ROWS * world, _ORDERING_HIDDEN], torch.bfloat16
        )
        assert symm["handle"] is not None, "expected symmetric buffer to be allocatable"
        out = multimem_all_gather(symm["tensor"], x, symm["handle"], barrier_before=barrier_before)
        return out, world

    def _assert_gather_correct(self, out, world):
        """The gathered buffer must hold each rank's block back-to-back."""
        for i in range(world):
            block = out[i * _ORDERING_LOCAL_ROWS : (i + 1) * _ORDERING_LOCAL_ROWS]
            assert torch.all(block == float(i + 1)), f"rank block {i} corrupted"

    def _run_reduce_scatter(self, buf, tp_group):
        """Real reduce-scatter over the shared 'tp' buffer; every rank contributes ones."""
        from megatron.core.inference.communication.torch_symm_triton.collectives import (
            multimem_reduce_scatter,
        )

        world = torch.distributed.get_world_size(tp_group)
        symm = buf.maybe_get_tensor(
            [_ORDERING_LOCAL_ROWS * world, _ORDERING_HIDDEN], torch.bfloat16
        )
        assert symm["handle"] is not None
        symm["tensor"].fill_(1.0)
        out = torch.empty(
            (_ORDERING_LOCAL_ROWS, _ORDERING_HIDDEN), dtype=torch.bfloat16, device="cuda"
        )
        multimem_reduce_scatter(out, symm["tensor"], symm["handle"])
        return out, world

    def test_all_gather_after_reduce_scatter_no_barrier(self):
        tp_group, buf = self._require_nvls_buffer()

        # A reduce-scatter already synchronizes ranks, so a following all-gather is
        # correct without the extra barrier.
        rs_out, world = self._run_reduce_scatter(buf, tp_group)
        assert torch.all(rs_out == float(world)), "reduce-scatter should sum ones across ranks"

        ag_out, world = self._run_all_gather(buf, tp_group, barrier_before=False)
        self._assert_gather_correct(ag_out, world)

    def test_consecutive_all_gathers_with_barrier_are_correct(self):
        tp_group, buf = self._require_nvls_buffer()

        first_out, world = self._run_all_gather(buf, tp_group, barrier_before=False)
        self._assert_gather_correct(first_out, world)

        # The second all-gather reuses the buffer immediately after the first, so it
        # must barrier before overwriting; it must still gather correct data.
        second_out, world = self._run_all_gather(buf, tp_group, barrier_before=True)
        self._assert_gather_correct(second_out, world)

    def test_explicit_barrier_runs_correctly(self):
        tp_group, buf = self._require_nvls_buffer()

        # An explicit barrier_before=True must always be honored and produce correct
        # output regardless of the preceding op.
        self._run_reduce_scatter(buf, tp_group)
        out, world = self._run_all_gather(buf, tp_group, barrier_before=True)
        self._assert_gather_correct(out, world)


# ──────────────────────────────────────────────────────────────────────
# mask_routing_padding kernel
# ──────────────────────────────────────────────────────────────────────

from megatron.core.transformer.moe.inference_routing_mask_kernel import (  # noqa: E402
    HAVE_TRITON,
    mask_routing_padding,
)

requires_triton_cuda = pytest.mark.skipif(
    not HAVE_TRITON or not torch.cuda.is_available(),
    reason="mask_routing_padding requires triton and CUDA",
)


@pytest.mark.internal
@requires_triton_cuda
class TestMaskRoutingPadding:
    """Unit tests for the CUDA-graph padding-row routing mask.

    ``mask_routing_padding`` fills ``routing_map[real_token_count:, :]`` with -1 so
    the NVLS dispatcher routes padding rows to no expert. ``real_token_count`` is in
    the global (pre-SP-shard) frame; a non-zero ``tp_rank`` shifts local rows into
    that frame before the comparison. Runs standalone — no context or NVLS hardware.
    """

    TOPK = 6

    def _routing_map(self, n_rows, fill=3):
        # All entries non-negative so masked (-1) slots are unambiguous.
        return torch.full((n_rows, self.TOPK), fill, dtype=torch.int64, device="cuda")

    def _real_token_count(self, count):
        return torch.tensor([count], dtype=torch.int32, device="cuda")

    @pytest.mark.single_rank
    @pytest.mark.parametrize("n_rows, real_count", [(16, 10), (128, 1), (7, 7), (64, 0)])
    def test_masks_rows_past_real_count(self, n_rows, real_count):
        """Rows >= real_count become -1; rows < real_count are untouched (tp_rank=0)."""
        routing_map = self._routing_map(n_rows)
        original = routing_map.clone()

        mask_routing_padding(routing_map, self._real_token_count(real_count), tp_rank=0)

        torch.testing.assert_close(routing_map[:real_count], original[:real_count])
        assert torch.all(routing_map[real_count:] == -1)

    def test_real_count_equal_rows_is_noop(self):
        """real_count == n_rows masks nothing (the unpadded decode case)."""
        routing_map = self._routing_map(32)
        original = routing_map.clone()

        mask_routing_padding(routing_map, self._real_token_count(32), tp_rank=0)

        torch.testing.assert_close(routing_map, original)

    def test_sp_rank_offset(self):
        """Local rows are shifted by tp_rank * n_rows into the global frame.

        With 8 local rows on SP rank 1, local row r is global row r + 8. A global
        real_count of 11 keeps global rows [8, 11) real (local [0, 3)) and masks
        global rows [11, 16) (local [3, 8)).
        """
        routing_map = self._routing_map(8)
        original = routing_map.clone()

        mask_routing_padding(routing_map, self._real_token_count(11), tp_rank=1)

        torch.testing.assert_close(routing_map[:3], original[:3])
        assert torch.all(routing_map[3:] == -1)

    @pytest.mark.single_rank
    def test_sp_rank_fully_masked(self):
        """An SP rank entirely beyond real_count is fully masked.

        8 local rows on rank 1 cover global rows [8, 16); real_count=8 masks all.
        """
        routing_map = self._routing_map(8)

        mask_routing_padding(routing_map, self._real_token_count(8), tp_rank=1)

        assert torch.all(routing_map == -1)
