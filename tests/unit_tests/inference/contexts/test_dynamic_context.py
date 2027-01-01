# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import contextlib
import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.inference.batch_dimensions_utils import InferenceBatchDimensions
from megatron.core.inference.config import (
    InferenceConfig,
    KVCacheManagementMode,
    MambaInferenceStateConfig,
)
from megatron.core.inference.contexts import dynamic_context, zero_padding_rows_kernel
from megatron.core.inference.contexts.dynamic_context import (
    DynamicInferenceContext,
    RequestOverflowError,
    TokenOverflowError,
)
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling.flashinfer_sampling import FlashInferSampling
from megatron.core.inference.sampling.torch_sampling import TorchSampling
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NVLSAllGatherVDispatcher,
)
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from tests.unit_tests.inference.paged_attention_test_utils import reference_paged_attention
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(scope="module", autouse=True)
def select_local_cuda_device():
    """Bind each torchrun process before a module-level test initializes CUDA or Triton."""
    if torch.cuda.is_available():
        torch.cuda.set_device(Utils.local_rank % torch.cuda.device_count())


@contextlib.contextmanager
def rounder_override(n):
    original_token_rounder = DynamicInferenceContext.TOKEN_ROUNDER
    original_request_rounder = DynamicInferenceContext.REQUEST_ROUNDER
    try:
        DynamicInferenceContext.TOKEN_ROUNDER = n
        DynamicInferenceContext.REQUEST_ROUNDER = n
        yield
    finally:
        DynamicInferenceContext.TOKEN_ROUNDER = original_token_rounder
        DynamicInferenceContext.REQUEST_ROUNDER = original_request_rounder


@contextlib.contextmanager
def _no_host_sync():
    """Raise on any CUDA call that synchronizes the host with the device."""
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.single_rank
@pytest.mark.parametrize(
    "using_cuda_graph, num_prefill_requests, padded_prefill_requests, expected",
    [(False, 0, 1, True), (False, 1, 0, False), (True, 1, 0, True), (True, 0, 1, False)],
)
def test_is_decode_only_uses_current_execution_snapshot(
    using_cuda_graph, num_prefill_requests, padded_prefill_requests, expected
):
    """Decode-only classification follows the eager or CUDA graph execution state."""
    context = DynamicInferenceContext.__new__(DynamicInferenceContext)
    context._using_cuda_graph_this_step = using_cuda_graph
    context.num_prefill_requests = num_prefill_requests
    context.padded_batch_dimensions = mock.Mock(prefill_req_count=padded_prefill_requests)
    # Must be explicitly falsy: a bare Mock attribute is truthy, which would short-circuit
    # `is_decode_only` to False and make every case below pass for the wrong reason.
    context.mtp_metadata = mock.Mock(is_varlen_forward=False, is_graphed_commit_forward=False)

    assert context.is_decode_only() is expected


@pytest.mark.parametrize("using_cuda_graph", [False, True])
def test_is_decode_only_is_false_during_the_mtp_commit_pass(using_cuda_graph):
    """The commit pass is a varlen forward, so it overrides a decode-only request count."""
    context = DynamicInferenceContext.__new__(DynamicInferenceContext)
    context._using_cuda_graph_this_step = using_cuda_graph
    # Request counts that would otherwise classify this step as decode-only.
    context.num_prefill_requests = 0
    context.padded_batch_dimensions = mock.Mock(prefill_req_count=0)
    context.mtp_metadata = mock.Mock(is_varlen_forward=True, is_graphed_commit_forward=False)

    assert context.is_decode_only() is False


@pytest.mark.parametrize("using_cuda_graph", [False, True])
def test_is_decode_only_is_true_during_the_graphed_mtp_commit_pass(using_cuda_graph):
    """The graphed commit pass is uniform per request, so it takes the decode kernel even when
    the step's request counts include prefills."""
    context = DynamicInferenceContext.__new__(DynamicInferenceContext)
    context._using_cuda_graph_this_step = using_cuda_graph
    context.num_prefill_requests = 1
    context.padded_batch_dimensions = mock.Mock(prefill_req_count=1)
    context.mtp_metadata = mock.Mock(is_varlen_forward=False, is_graphed_commit_forward=True)

    assert context.is_decode_only() is True


def _processed_rows_context(sampling_and_counts, num_sampled=None):
    """Build a sampling context and final-row indices for expected processed log-probs.

    Args:
        sampling_and_counts: Per active request, its sampling kwargs and row count.
        num_sampled: Number of leading requests whose final row is engine-sampled.
            Defaults to every request.

    Returns:
        Tuple of the context namespace and the sampled rows' indices.
    """
    expected_context = SimpleNamespace(
        total_request_count=len(sampling_and_counts),
        paused_request_count=0,
        active_request_metadata={
            name: torch.tensor(
                [{"is_greedy": False, **sp}[name] for sp, _ in sampling_and_counts], dtype=dtype
            )
            for name, dtype in (
                ("temperature", torch.float32),
                ("top_k", torch.long),
                ("top_p", torch.float32),
                ("is_greedy", torch.bool),
            )
        },
    )
    counts = torch.tensor([count for _, count in sampling_and_counts])
    sampled_rows = counts.cumsum(0) - 1
    if num_sampled is not None:
        sampled_rows = sampled_rows[:num_sampled]
    return expected_context, sampled_rows


def _context_with_real_token_count(real_token_count: int) -> DynamicInferenceContext:
    """A bare context whose GPU view only holds the real-token-count scalar."""
    context = DynamicInferenceContext.__new__(DynamicInferenceContext)
    context.gpu_view = SimpleNamespace(
        real_token_count=torch.tensor([real_token_count], dtype=torch.int32, device="cuda")
    )
    return context


def _token_major_activations(num_rows: int, contiguous: bool = True) -> torch.Tensor:
    """Non-zero `[tokens, 1, 8]` activations, so zeroed rows are unambiguous.

    The non-contiguous variant is a strided view, which takes the fallback path.
    """
    step = 1 if contiguous else 2
    values = torch.arange(1, num_rows * 8 * step + 1, dtype=torch.float32, device="cuda")
    return values.view(num_rows, 1, 8 * step)[..., ::step]


CONTIGUITY = pytest.mark.parametrize("contiguous", [True, False], ids=["kernel", "fallback"])


@pytest.mark.single_rank
def test_dynamic_context_rejects_context_parallelism_before_allocating_cache():
    """A model configured for CP=2 is rejected instead of building a CP-unaware KV cache.

    Without an inference pg_collection the context reads the CP size from the model config, so
    the check needs no CP process group: building one cost a whole model-parallel setup and
    teardown at full width.
    """
    model_config = TransformerConfig(
        params_dtype=torch.bfloat16,
        num_layers=1,
        hidden_size=32,
        kv_channels=8,
        num_attention_heads=4,
        context_parallel_size=2,
    )

    allocated = torch.cuda.memory_allocated()
    with pytest.raises(ValueError, match="does not support context parallelism"):
        DynamicInferenceContext(model_config, InferenceConfig(buffer_size_gb=0.01))
    assert torch.cuda.memory_allocated() == allocated


def test_zero_padding_rows_module_supports_missing_triton(monkeypatch):
    """The torch fallback remains importable and functional without Triton installed."""
    module_name = f"{zero_padding_rows_kernel.__name__}_without_triton"
    spec = importlib.util.spec_from_file_location(module_name, zero_padding_rows_kernel.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "triton", None)
    spec.loader.exec_module(module)

    activations = torch.ones((3, 2))
    module.zero_padding_rows(activations, torch.tensor([1], dtype=torch.int32))

    assert module.HAVE_TRITON is False
    assert torch.equal(activations[0], torch.ones(2))
    assert torch.count_nonzero(activations[1:]) == 0


def test_zero_padding_tokens_accepts_empty_activation():
    """An empty token dimension returns before deriving the Triton launch grid."""
    context = _context_with_real_token_count(0)
    activations = torch.empty((0, 1, 8), device="cuda")

    context.zero_padding_tokens(activations)

    assert activations.numel() == 0


@pytest.mark.single_rank
@CONTIGUITY
@pytest.mark.parametrize("num_rows, real_token_count", [(16, 10), (16, 16), (16, 0), (7, 1)])
def test_zero_padding_tokens_zeroes_rows_past_real_token_count(
    num_rows, real_token_count, contiguous
):
    """Rows at or past the real token count are zeroed; real rows are untouched."""
    context = _context_with_real_token_count(real_token_count)
    activations = _token_major_activations(num_rows, contiguous)
    original = activations.clone()

    context.zero_padding_tokens(activations)

    assert torch.equal(activations[:real_token_count], original[:real_token_count])
    assert torch.all(activations[real_token_count:] == 0)


@CONTIGUITY
@pytest.mark.parametrize("real_token_count, num_real_local_rows", [(11, 3), (8, 0), (16, 8)])
def test_zero_padding_tokens_offsets_sequence_parallel_shard(
    real_token_count, num_real_local_rows, contiguous
):
    """On sequence-parallel rank 1, local row r of an 8-row shard is token r + 8."""
    context = _context_with_real_token_count(real_token_count)
    activations = _token_major_activations(8, contiguous)
    original = activations.clone()

    context.zero_padding_tokens(activations, sequence_parallel_rank=1)

    assert torch.equal(activations[:num_real_local_rows], original[:num_real_local_rows])
    assert torch.all(activations[num_real_local_rows:] == 0)


@CONTIGUITY
@pytest.mark.parametrize("capture_count", [16, 0], ids=["capture_all_real", "capture_no_real"])
@pytest.mark.parametrize("stale_value", [1.0e4, float("nan")], ids=["finite", "nan"])
def test_zero_padding_tokens_reads_real_token_count_at_cuda_graph_replay(
    capture_count, stale_value, contiguous
):
    """A captured zeroing follows the count published for each replay, not the one at capture.

    CUDA graphs are captured with dummy requests that fill the graph, so the Python-side
    `padding_slice` is empty at capture, and the context publishes a real token count of 0.
    """
    num_rows = 16
    context = _context_with_real_token_count(capture_count)
    activations = _token_major_activations(num_rows, contiguous)
    original = activations.clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        context.zero_padding_tokens(activations)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        context.zero_padding_tokens(activations)

    for real_token_count in (5, num_rows, 0, 11):
        # Rows past the real tokens hold whatever the kernels left there.
        activations.copy_(original)
        activations[real_token_count:] = stale_value
        context.gpu_view.real_token_count.fill_(real_token_count)
        graph.replay()
        assert torch.equal(activations[:real_token_count], original[:real_token_count])
        assert torch.all(activations[real_token_count:] == 0)


class TestDynamicContext:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)

    def _setup_model_parallel_group(self, tensor_parallel_size, pipeline_parallel_size):
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tensor_parallel_size,
            pipeline_model_parallel_size=pipeline_parallel_size,
        )
        model_parallel_cuda_manual_seed(123)

    def _restore_model_parallel(self):
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)

    def _get_dynamic_context(
        self,
        params_dtype,
        num_layers,
        kv_channels,
        num_attention_heads,
        max_sequence_length,
        buffer_size_gb,
        block_size_tokens,
        max_tokens,
        is_hybrid_model=False,
        layer_type_list=None,
        paused_buffer_size_gb=None,
        num_cuda_graphs=None,
        num_speculative_tokens=0,
        enable_chunked_prefill: bool = False,
        max_requests: int = None,
        expert_model_parallel_size: int = 1,
        expert_tensor_parallel_size: int = None,
        reserve_recurrent_state_dummy_slot: bool = False,
        mamba_memory_ratio: float = None,
        kv_cache_management_mode: KVCacheManagementMode = KVCacheManagementMode.PERSIST,
    ):
        if is_hybrid_model:
            if layer_type_list is None:
                layer_type_list = [Symbols.MAMBA, Symbols.MLP, Symbols.ATTENTION, Symbols.MLP]
            mamba_conv_states_shape = (544, 4)
            mamba_ssm_states_shape = (8, 64, 16)
            mamba_inference_state_config = MambaInferenceStateConfig(
                layer_type_list,
                mamba_conv_states_shape,
                mamba_ssm_states_shape,
                params_dtype,
                params_dtype,
            )
        else:
            mamba_inference_state_config = None

        dynamic_context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=num_layers,
                kv_channels=kv_channels,
                num_attention_heads=num_attention_heads,
                expert_model_parallel_size=expert_model_parallel_size,
                expert_tensor_parallel_size=expert_tensor_parallel_size,
                num_moe_experts=2 if expert_model_parallel_size > 1 else None,
                moe_token_dispatcher_type="alltoall",
            ),
            inference_config=InferenceConfig(
                max_sequence_length=max_sequence_length,
                num_cuda_graphs=num_cuda_graphs,
                use_cuda_graphs_for_non_decode_steps=True,
                buffer_size_gb=buffer_size_gb,
                paused_buffer_size_gb=(
                    0.2 * buffer_size_gb if paused_buffer_size_gb is None else paused_buffer_size_gb
                ),
                block_size_tokens=block_size_tokens,
                max_tokens=max_tokens,
                num_speculative_tokens=num_speculative_tokens,
                mamba_inference_state_config=mamba_inference_state_config,
                use_flashinfer_fused_rope=None,  # default to using flash-infer if available
                # this is for compatibility with the LTS environment
                unified_memory_level=0,  # unit tests currently broken with UVM
                enable_chunked_prefill=enable_chunked_prefill,
                max_requests=max_requests,
                reserve_recurrent_state_dummy_slot=reserve_recurrent_state_dummy_slot,
                mamba_memory_ratio=mamba_memory_ratio,
                kv_cache_management_mode=kv_cache_management_mode,
            ),
        )
        return dynamic_context

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    @pytest.mark.internal
    def test_ep1_nvls_masks_cuda_graph_padding_routes(self, monkeypatch):
        from megatron.core.activations import squared_relu
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        monkeypatch.setattr(
            NVLSAllGatherVDispatcher,
            "_real_token_count_tensor",
            NVLSAllGatherVDispatcher._real_token_count_tensor,
        )
        allocate_buffers = mock.Mock()
        monkeypatch.setattr(NVLSAllGatherVDispatcher, "allocate_buffers", allocate_buffers)
        model_config = TransformerConfig(
            params_dtype=torch.bfloat16,
            num_layers=1,
            hidden_size=32,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            kv_channels=8,
            num_attention_heads=4,
            normalization="RMSNorm",
            add_bias_linear=False,
            num_moe_experts=2,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            activation_func=squared_relu,
            transformer_impl="inference_optimized",
            inference_grouped_gemm_backend="torch",
            inference_moe_token_dispatcher_type="nvls",
        )
        context = DynamicInferenceContext(
            model_config=model_config,
            inference_config=InferenceConfig(
                max_sequence_length=32,
                buffer_size_gb=0.02,
                block_size_tokens=8,
                max_tokens=16,
                max_requests=4,
                unified_memory_level=0,
            ),
        )
        assert context._nvls_dispatcher
        allocate_buffers.assert_not_called()
        assert (
            NVLSAllGatherVDispatcher._real_token_count_tensor.data_ptr()
            == context.gpu_view.real_token_count.data_ptr()
        )

        dispatcher = NVLSAllGatherVDispatcher(
            num_local_experts=2,
            local_expert_indices=[0, 1],
            config=model_config,
            pg_collection=get_default_pg_collection(),
        )
        hidden = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
        probs = torch.ones(8, 1, device="cuda", dtype=torch.float32)
        original_routes = torch.arange(8, device="cuda", dtype=torch.int64).remainder(2)[:, None]
        dispatcher.routing_map = original_routes.clone()
        context.gpu_view.real_token_count.fill_(3)

        dispatched_hidden, dispatched_probs = dispatcher.token_dispatch(hidden, probs)
        torch.cuda.synchronize()

        assert dispatched_hidden is hidden
        assert dispatched_probs is probs
        torch.testing.assert_close(dispatcher.routing_map[:3], original_routes[:3])
        assert torch.all(dispatcher.routing_map[3:] == -1)

    @pytest.mark.internal
    def test_prefill_batch_never_advertises_max_seqlen_q_of_one(self):
        """A batch containing prefill must not publish max_seqlen_q == 1.

        FlashAttention-2 reads max_seqlen_q == 1 as one query token per sequence and, under GQA,
        reshapes q assuming total_q == num_seqs, which a padded prefill batch violates.
        """
        ctx = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=256,
            buffer_size_gb=0.01,
            block_size_tokens=16,
            max_tokens=64,
            max_requests=16,
        )
        ctx.add_request(
            DynamicInferenceRequest(
                request_id=1,
                prompt_tokens=torch.arange(0, 1, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=9),
            )
        )
        assert ctx.num_prefill_requests == 1
        ctx.initialize_attention_state()
        _, max_seqlen_q = ctx.cu_query_lengths()
        assert max_seqlen_q >= 2

    @pytest.mark.single_rank
    @pytest.mark.internal
    @pytest.mark.parametrize("flash_attention_version", [2, 4])
    def test_one_token_prefill_metadata_is_correct_under_flash_attention(
        self, flash_attention_version
    ):
        """Flash attention on the metadata published for padded one-token prefills is correct.

        Eager padding rounds tokens and requests independently, so total_q != num_seqs here,
        which FlashAttention-2's GQA single-query path cannot handle.
        """
        if flash_attention_version == 2:
            varlen = pytest.importorskip("flash_attn").flash_attn_varlen_func
        else:
            varlen = pytest.importorskip("flash_attn.cute").flash_attn_varlen_func
        block_size = 256  # FA2 paged KV requires a multiple of 256.
        ctx = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=1024,
            buffer_size_gb=0.05,
            block_size_tokens=block_size,
            max_tokens=512,
        )
        for request_id in range(3):
            ctx.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.tensor([request_id + 1], device='cpu'),
                    sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
                )
            )
        ctx.initialize_attention_state()
        ctx.transfer_bookkeeping_to_gpu()

        cu_q, max_seqlen_q = ctx.cu_query_lengths()
        cu_k, kv_lengths, max_seqlen_k = ctx.cu_kv_lengths()
        block_table = ctx.active_attn_metadata["mha_metadata"].state_data["block_table"]
        total_q = ctx.padded_active_token_count
        assert total_q != cu_q.numel() - 1, "test needs total_q != num_seqs"

        num_heads, num_kv_heads, head_dim = 8, 2, 128
        num_blocks = int(block_table.max().item()) + 1
        q = torch.randn(total_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(
            num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
        )
        v = torch.randn_like(k)
        if flash_attention_version == 2:
            out = varlen(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_seqlen_q,
                max_seqlen_k,
                causal=True,
                block_table=block_table,
            )
        else:
            out, _ = varlen(
                q,
                k,
                v,
                cu_seqlens_q=cu_q,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                seqused_k=kv_lengths,
                page_table=block_table,
                causal=True,
            )

        expected = reference_paged_attention(q, k, v, cu_q, kv_lengths, block_table)
        real = slice(0, cu_q[-1].item())
        torch.testing.assert_close(out[real].float(), expected[real], atol=2e-2, rtol=2e-2)

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_initialize_dynamic_context(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        if not is_hybrid_model:
            assert dynamic_context.kv_block_allocator.pool_size == 491
            assert dynamic_context.kv_block_allocator.pool_avail == 490
            # We make max_requests divisible by the REQUEST_ROUNDER.
            assert dynamic_context.max_requests == 448
            assert dynamic_context.max_tokens == 16384
            assert dynamic_context.num_mamba_layers == 0
            assert dynamic_context.mamba_metadata is None
        else:
            assert dynamic_context.kv_block_allocator.pool_size == 556
            assert dynamic_context.kv_block_allocator.pool_avail == 555
            assert dynamic_context.max_requests == 512
            assert dynamic_context.max_tokens == 16384
            assert dynamic_context.num_mamba_layers == 1
            assert dynamic_context.mamba_metadata is not None

        # Check initializations to -1
        assert torch.all(dynamic_context.request_ids == -1)

    @pytest.mark.internal
    def test_is_static_batching(self):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=512,
            buffer_size_gb=1.0,
            block_size_tokens=128,
            max_tokens=None,
        )
        assert not dynamic_context.is_static_batching()

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_is_memory_available(self, is_hybrid_model):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=512,
            buffer_size_gb=1.0,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )
        dynamic_context.kv_block_allocator.pool_avail = 10
        assert dynamic_context.kv_block_allocator.is_memory_available(10)
        assert not dynamic_context.kv_block_allocator.is_memory_available(11)

        assert dynamic_context.kv_block_allocator.is_memory_available(1)
        dynamic_context.kv_block_allocator.pool_avail = 0
        assert not dynamic_context.kv_block_allocator.is_memory_available(1)

    @pytest.mark.internal
    @rounder_override(1)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_request_overflow(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=32,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )
        dynamic_context.max_requests //= 2
        with pytest.raises(RequestOverflowError):
            for i in range(dynamic_context.max_requests + 1):
                dynamic_context.add_request(
                    DynamicInferenceRequest(
                        request_id=i,
                        prompt_tokens=torch.zeros(10, device='cpu'),
                        sampling_params=SamplingParams(
                            num_tokens_to_generate=dynamic_context.max_tokens - 10
                        ),
                    )
                )  # Adding more than allowed requests

    @pytest.mark.internal
    @rounder_override(1)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_token_overflow_error(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=128,
            max_tokens=200,  # setting low, but >= context.max_requests.
            is_hybrid_model=is_hybrid_model,
        )

        with pytest.raises(TokenOverflowError):
            dynamic_context.add_request(
                DynamicInferenceRequest(
                    request_id=1,
                    prompt_tokens=torch.arange(0, 225, device='cpu'),
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=dynamic_context.max_tokens - 25
                    ),
                )
            )  # Exceeding max token count

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize(
        "max_tokens,tp_size,batch_invariant,match",
        [(1060, 8, False, "divisible"), (12, 1, True, "batch-invariant")],
    )
    def test_rejects_incompatible_token_capacity(self, max_tokens, tp_size, batch_invariant, match):
        model_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=8,
            tensor_model_parallel_size=tp_size,
            params_dtype=torch.bfloat16,
            batch_invariant_mode=batch_invariant,
            attention_backend=AttnBackend.flash,
            flash_attention_version=3,
            attention_dropout=0.0,
        )
        inference_config = InferenceConfig(max_tokens=max_tokens, max_requests=8)
        with pytest.raises(ValueError, match=match):
            DynamicInferenceContext(model_config, inference_config)

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("max_tokens,mixed", [(12, False), (1064, False), (1064, True)])
    def test_eager_prefill_padding_fits_token_capacity(self, max_tokens, mixed):
        ctx = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=16,
            num_attention_heads=8,
            max_sequence_length=2048,
            buffer_size_gb=0.01,
            block_size_tokens=128,
            max_tokens=max_tokens,
            max_requests=4,
        )
        if mixed:
            ctx.add_request(
                DynamicInferenceRequest(
                    request_id=0,
                    prompt_tokens=torch.tensor([7]),
                    sampling_params=SamplingParams(num_tokens_to_generate=4),
                )
            )
            ctx.initialize_attention_state()
            ctx.update_requests(
                active_requests_mask=torch.ones(1, dtype=torch.int32, device="cuda"),
                new_tokens=torch.tensor([9], device="cuda"),
            )
        prompt_length = max_tokens - 1 - int(mixed)
        prompt = torch.arange(prompt_length)
        ctx.add_request(
            DynamicInferenceRequest(
                request_id=1,
                prompt_tokens=prompt,
                sampling_params=SamplingParams(num_tokens_to_generate=4),
            )
        )
        ctx.initialize_attention_state()
        inputs, positions = ctx.current_input_and_position_ids()

        assert not ctx.using_cuda_graph_this_step()
        assert ctx.max_tokens == max_tokens
        assert ctx.active_token_count == max_tokens - 1
        assert ctx.padded_active_token_count == max_tokens
        assert inputs.shape == positions.shape == (1, max_tokens)
        assert ctx.num_decode_requests == int(mixed)
        assert ctx.num_prefill_requests == 1
        assert torch.equal(inputs[0, int(mixed) : max_tokens - 1].cpu(), prompt)
        assert inputs[0, -1].item() == 0

    @pytest.mark.internal
    @rounder_override(64)
    def test_graph_prefill_padding_keeps_selected_dimensions(self):
        ctx = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=16,
            num_attention_heads=8,
            max_sequence_length=2048,
            buffer_size_gb=0.01,
            block_size_tokens=128,
            max_tokens=1064,
            max_requests=4,
            num_cuda_graphs=4,
        )
        graph = next(
            dims for dims in ctx.cuda_graph_batch_dimensions_list if dims.prefill_req_count > 0
        )
        ctx.initialize_attention_state(construct_graph_dimensions=graph)
        inputs, positions = ctx.current_input_and_position_ids()
        assert ctx.using_cuda_graph_this_step()
        assert ctx.padded_batch_dimensions == graph
        assert inputs.shape == positions.shape == (1, graph.token_count)

    @pytest.mark.internal
    @rounder_override(64)
    def test_current_input_and_position_ids_view_cache(self):
        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=128,
            max_tokens=None,
        )

        num_tokens = 64
        dynamic_context.padded_active_token_count = num_tokens

        # First call: cache miss, populates entry.
        assert num_tokens not in dynamic_context._input_position_views
        input_ids_view, pos_ids_view = dynamic_context.current_input_and_position_ids()
        assert num_tokens in dynamic_context._input_position_views

        # Second call: cache hit returns the same tensor objects.
        cached_input_ids, cached_pos_ids = dynamic_context.current_input_and_position_ids()
        assert cached_input_ids is input_ids_view
        assert cached_pos_ids is pos_ids_view

        # Writing new values into the underlying storage must be reflected by the cached views.
        device = dynamic_context.gpu_view.token_to_input_ids.device
        new_input_ids = torch.arange(num_tokens, dtype=torch.long, device=device)
        new_pos_ids = torch.arange(num_tokens, 2 * num_tokens, dtype=torch.long, device=device)
        dynamic_context.gpu_view.token_to_input_ids[:num_tokens] = new_input_ids
        dynamic_context.gpu_view.token_to_pos_ids[:num_tokens] = new_pos_ids

        refreshed_input_ids, refreshed_pos_ids = dynamic_context.current_input_and_position_ids()
        assert refreshed_input_ids is input_ids_view
        assert refreshed_pos_ids is pos_ids_view
        assert torch.equal(refreshed_input_ids.squeeze(0), new_input_ids)
        assert torch.equal(refreshed_pos_ids.squeeze(0), new_pos_ids)

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize(
        "transfer_bookkeeping,record_done_event,expected_event",
        [(False, False, None), (True, False, None), (True, True, "bookkeeping")],
    )
    def test_initialize_attention_state_bookkeeping_transfer_event(
        self, transfer_bookkeeping, record_done_event, expected_event
    ):
        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=128,
            max_tokens=None,
        )
        dynamic_context.transfer_bookkeeping_to_gpu = mock.Mock(
            side_effect=lambda *, record_done_event=False: (
                "bookkeeping" if record_done_event else None
            )
        )

        done_event = dynamic_context.initialize_attention_state(
            transfer_bookkeeping_to_gpu=transfer_bookkeeping,
            record_bookkeeping_done_event=record_done_event,
        )

        if transfer_bookkeeping:
            dynamic_context.transfer_bookkeeping_to_gpu.assert_called_once_with(
                record_done_event=record_done_event
            )
        else:
            dynamic_context.transfer_bookkeeping_to_gpu.assert_not_called()
        assert done_event == expected_event

    @pytest.mark.internal
    @rounder_override(64)
    def test_transfer_bookkeeping_to_gpu_can_skip_input_token_ids(self):
        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=128,
            max_tokens=None,
        )

        num_tokens = 4
        dynamic_context.total_request_count = 2
        dynamic_context.paused_request_count = 0
        dynamic_context.padded_active_request_count = 2
        dynamic_context.token_to_input_ids[:num_tokens] = torch.tensor(
            [11, 12, 13, 14], dtype=torch.int64
        )
        dynamic_context.token_to_pos_ids[:num_tokens] = torch.tensor(
            [21, 22, 23, 24], dtype=torch.int64
        )
        existing_gpu_tokens = torch.tensor(
            [91, 92, 93, 94],
            dtype=torch.int64,
            device=dynamic_context.gpu_view.token_to_input_ids.device,
        )
        dynamic_context.gpu_view.token_to_input_ids[:num_tokens] = existing_gpu_tokens

        done_event = dynamic_context.transfer_bookkeeping_to_gpu(
            skip_token_input_ids=True, record_done_event=True
        )
        done_event.synchronize()

        assert torch.equal(
            dynamic_context.gpu_view.token_to_input_ids[:num_tokens], existing_gpu_tokens
        )
        assert torch.equal(
            dynamic_context.gpu_view.token_to_pos_ids[:num_tokens].cpu(),
            torch.tensor([21, 22, 23, 24], dtype=torch.int64),
        )

        dynamic_context.token_to_input_ids[:num_tokens] = torch.tensor(
            [31, 32, 33, 34], dtype=torch.int64
        )
        dynamic_context.transfer_bookkeeping_to_gpu()

        assert torch.equal(
            dynamic_context.gpu_view.token_to_input_ids[:num_tokens].cpu(),
            torch.tensor([31, 32, 33, 34], dtype=torch.int64),
        )

    @pytest.mark.internal
    @rounder_override(4)
    def test_real_token_count_for_padding_zeroing(self):
        """The count read by `zero_padding_tokens` is 0 on graph capture, else the active count."""
        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=256,
            buffer_size_gb=0.05,
            block_size_tokens=256,
            max_tokens=None,
            num_cuda_graphs=4,
            max_requests=16,
        )

        # Graph capture fills the graph with dummy requests, none of which is real.
        graph_dimensions = min(
            dims
            for dims in dynamic_context.cuda_graph_batch_dimensions_list
            if dims.prefill_req_count == 0
        )
        dynamic_context.initialize_attention_state(construct_graph_dimensions=graph_dimensions)
        assert dynamic_context.gpu_view.real_token_count.item() == 0
        dynamic_context.reset()

        for request_id, prompt_length in enumerate((5, 9, 13)):
            dynamic_context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.arange(prompt_length, device="cuda"),
                    sampling_params=SamplingParams(num_tokens_to_generate=2, termination_id=-1),
                )
            )
        dynamic_context.initialize_attention_state()
        assert dynamic_context.using_cuda_graph_this_step()
        assert dynamic_context.padded_active_token_count > dynamic_context.active_token_count
        assert dynamic_context.gpu_view.real_token_count.item() == 27

        # Called eagerly, it zeroes exactly the rows `padding_slice` covers.
        activations = torch.randn(dynamic_context.padded_active_token_count, 1, 16, device="cuda")
        expected = activations.clone()
        expected[dynamic_context.padding_slice] = 0.0
        dynamic_context.zero_padding_tokens(activations)
        assert torch.equal(activations, expected)

    @pytest.mark.internal
    def test_nvls_routing_mask_reads_the_token_count_after_a_recompute_resume(self, monkeypatch):
        """A RECOMPUTE resume rebuilds gpu_view; the NVLS dispatcher must read the new one."""
        monkeypatch.setattr(NVLSAllGatherVDispatcher, "_real_token_count_tensor", None)
        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.bfloat16,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=256,
            buffer_size_gb=0.05,
            block_size_tokens=256,
            max_tokens=None,
            max_requests=16,
            kv_cache_management_mode=KVCacheManagementMode.RECOMPUTE,
        )
        # The dispatcher itself needs an EP group; binding its mask only needs this flag.
        dynamic_context._nvls_dispatcher = True
        dynamic_context.deallocate_inference_state_buffers()
        dynamic_context.reinitialize_inference_state_buffers()

        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(5, device="cuda"),
                sampling_params=SamplingParams(num_tokens_to_generate=2, termination_id=-1),
            )
        )
        dynamic_context.initialize_attention_state()
        assert NVLSAllGatherVDispatcher._real_token_count_tensor.item() == 5

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize("num_speculative_tokens", [0, 2])
    def test_copy_async_sched_sample_to_forward_populates_active_and_clears_padding(
        self, num_speculative_tokens
    ):
        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=32,
            buffer_size_gb=0.01,
            block_size_tokens=4,
            max_tokens=32,
            max_requests=8,
            num_speculative_tokens=num_speculative_tokens,
        )

        ctx.total_request_count = 3
        ctx.paused_request_count = 0
        ctx.num_prefill_requests = 0
        token_count = 3 * (num_speculative_tokens + 1)
        ctx.active_token_count = token_count
        ctx.padded_active_token_count = 12
        device = ctx.gpu_view.token_to_input_ids.device
        ctx.gpu_view.token_to_input_ids[:12] = torch.full(
            (12,), 777, dtype=torch.int64, device=device
        )
        sampled_tokens_cuda = torch.tensor([90, 91, 92], dtype=torch.int64, device=device)
        sampled_mtp_tokens_cuda = (
            torch.tensor([[100, 101, 102], [110, 111, 112]], device=device)
            if num_speculative_tokens > 0
            else None
        )

        ctx.copy_async_sched_sample_to_forward(sampled_tokens_cuda, sampled_mtp_tokens_cuda)

        expected_tokens = (
            sampled_tokens_cuda
            if sampled_mtp_tokens_cuda is None
            else torch.tensor([90, 100, 110, 91, 101, 111, 92, 102, 112], device=device)
        )
        assert torch.equal(ctx.gpu_view.token_to_input_ids[:token_count], expected_tokens)
        assert torch.equal(
            ctx.gpu_view.token_to_input_ids[token_count:12].cpu(),
            torch.zeros(12 - token_count, dtype=torch.int64),
        )

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_reset(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            max_sequence_length=128,
            buffer_size_gb=1.0,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        # Initialize all variables
        dynamic_context.total_request_count = 10
        dynamic_context.active_token_count = 10
        dynamic_context.step_count = 4
        dynamic_context.prefix_cache_lru_clock = 5
        dynamic_context.lifetime_prefill_token_count = 6
        dynamic_context.async_sched_step_count = 6
        dynamic_context.async_sched_compaction_step_count = 7
        dynamic_context.paused_request_count = 5
        dynamic_context.padded_active_token_count = 10
        dynamic_context.padded_active_request_count = 5
        dynamic_context.paused_tokens = torch.tensor([1, 2, 3], device='cpu')
        dynamic_context.request_ids.fill_(1)
        dynamic_context.request_query_lengths.fill_(1)
        dynamic_context.request_kv_length_offsets.fill_(1)
        dynamic_context.request_kv_block_counts.fill_(1)
        dynamic_context.request_last_kv_block_id.fill_(1)
        dynamic_context.request_last_kv_block_offset.fill_(1)
        dynamic_context.token_to_input_ids.fill_(1)
        dynamic_context.token_to_pos_ids.fill_(1)
        dynamic_context.token_to_request_idx.fill_(1)
        dynamic_context.token_to_position_in_request.fill_(1)
        dynamic_context.token_to_block_idx.fill_(1)
        dynamic_context.token_to_local_position_within_kv_block.fill_(1)
        dynamic_context.memory_buffer.fill_(1)
        dynamic_context.request_to_kv_block_ids.fill_(1)
        if is_hybrid_model:
            dynamic_context.mamba_conv_states.fill_(1)
            dynamic_context.mamba_ssm_states.fill_(1)

        # Call reset
        dynamic_context.reset()

        # Assert all variables are reset to zero or their default values
        assert dynamic_context.total_request_count == 0
        assert dynamic_context.active_token_count == 0
        assert dynamic_context.step_count == 0
        assert dynamic_context.prefix_cache_lru_clock == 0
        assert dynamic_context.lifetime_prefill_token_count == 0
        assert dynamic_context.async_sched_step_count == 0
        assert dynamic_context.async_sched_compaction_step_count == 0
        assert dynamic_context.paused_request_count == 0
        assert dynamic_context.padded_active_token_count == 0
        assert dynamic_context.padded_active_request_count == 0
        assert dynamic_context.paused_tokens is None
        assert torch.all(dynamic_context.request_ids == -1)
        assert torch.all(dynamic_context.request_query_lengths == 0)
        assert torch.all(dynamic_context.request_kv_length_offsets == 0)
        assert torch.all(dynamic_context.request_kv_block_counts == 0)
        assert torch.all(dynamic_context.request_last_kv_block_id == -1)
        assert torch.all(dynamic_context.request_last_kv_block_offset == 0)
        assert torch.all(dynamic_context.token_to_input_ids == 0)
        assert torch.all(dynamic_context.token_to_pos_ids == 0)
        assert torch.all(dynamic_context.token_to_request_idx == -1)
        assert torch.all(dynamic_context.token_to_position_in_request == 0)
        assert torch.all(dynamic_context.token_to_block_idx == -1)
        assert torch.all(dynamic_context.token_to_local_position_within_kv_block == 0)
        if not is_hybrid_model:
            assert dynamic_context.kv_block_allocator.pool_size == 1024
            assert dynamic_context.kv_block_allocator.pool_avail == 1023
        else:
            assert dynamic_context.kv_block_allocator.pool_size == 1897
            assert dynamic_context.kv_block_allocator.pool_avail == 1896
        assert torch.all(dynamic_context.request_to_kv_block_ids == -1)
        if is_hybrid_model:
            assert torch.all(dynamic_context.mamba_metadata.request_to_mamba_state_idx == -1)

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_allocate_and_release_memory_blocks(self, is_hybrid_model):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        if is_hybrid_model:
            expected_memory_blocks = [551, 552, 553, 554]
        else:
            expected_memory_blocks = [486, 487, 488, 489]
        expected_block_count_avail = expected_memory_blocks[0]

        assert (
            dynamic_context.kv_block_allocator.allocate_memory_blocks(4)
            .cpu()
            .detach()
            .numpy()
            .tolist()
            == expected_memory_blocks
        )
        assert dynamic_context.kv_block_allocator.pool_avail == expected_block_count_avail
        dynamic_context.kv_block_allocator.release_memory_blocks(
            torch.tensor(expected_memory_blocks[-2:], device='cpu')
        )
        assert dynamic_context.kv_block_allocator.pool_avail == expected_block_count_avail + 2
        assert (
            dynamic_context.kv_block_allocator.allocate_memory_blocks(1).item()
            == expected_memory_blocks[-1]
        )
        assert dynamic_context.kv_block_allocator.pool_avail == expected_block_count_avail + 1
        # Should return None since we allocate more blocks than what we have.
        assert (
            dynamic_context.kv_block_allocator.allocate_memory_blocks(
                dynamic_context.kv_block_allocator.get_allocatable_count() + 100
            )
            == None
        )

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_add_request(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )
        assert dynamic_context.block_size_tokens == 128
        context_length = 144
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(0, context_length, dtype=torch.long, device='cpu'),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=dynamic_context.max_tokens - context_length
                ),
            )
        )
        assert dynamic_context.total_request_count == 1
        assert dynamic_context.active_token_count == context_length
        assert dynamic_context.request_ids[0] == 0
        assert torch.all(dynamic_context.request_ids[1:] == -1)
        assert dynamic_context.request_query_lengths[0] == context_length
        assert dynamic_context.request_kv_length_offsets[0] == 0
        assert dynamic_context.request_kv_block_counts[0] == 2
        assert dynamic_context.request_last_kv_block_id[0].item() == (
            554 if is_hybrid_model else 489
        )
        assert dynamic_context.request_last_kv_block_offset[0].item() == 15
        assert torch.all(
            dynamic_context.token_to_pos_ids[0:context_length]
            == torch.arange(0, context_length, dtype=torch.long, device='cpu')
        )
        assert torch.all(
            dynamic_context.token_to_input_ids[0:context_length]
            == torch.arange(0, context_length, dtype=torch.long, device='cpu')
        )
        assert torch.all(
            dynamic_context.token_to_position_in_request[0:context_length]
            == torch.arange(0, context_length, dtype=torch.long, device='cpu')
        )

        # Verify token_to_block_idx and token_to_local_position_within_kv_block based on assigned blocks
        first_block_id = dynamic_context.request_to_kv_block_ids[0, 0]
        second_block_id = dynamic_context.request_to_kv_block_ids[0, 1]

        assert torch.all(
            dynamic_context.token_to_block_idx[0:context_length][
                0 : dynamic_context.block_size_tokens
            ]
            == first_block_id
        )
        assert torch.all(
            dynamic_context.token_to_block_idx[0:context_length][
                dynamic_context.block_size_tokens : context_length
            ]
            == second_block_id
        )
        assert torch.all(
            dynamic_context.token_to_local_position_within_kv_block[0:context_length]
            == torch.arange(0, context_length, dtype=torch.long, device='cpu')
            % dynamic_context.block_size_tokens
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_add_dummy_requests_parallel_populates_state(self):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=16,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.01,
            block_size_tokens=4,
            max_tokens=None,
        )

        requests = [
            DynamicInferenceRequest(
                request_id=100,
                prompt_tokens=torch.arange(0, 3, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=2, termination_id=7),
            ),
            DynamicInferenceRequest(
                request_id=101,
                prompt_tokens=torch.arange(3, 9, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=8),
            ),
        ]

        lengths = [req.remaining_prompt_length for req in requests]
        total_tokens = sum(lengths)
        block_avail_before = dynamic_context.kv_block_allocator.pool_avail

        dynamic_context.add_dummy_requests_parallel(requests, count_as_prefill=False)

        assert dynamic_context.active_token_count == total_tokens
        assert dynamic_context.total_request_count == len(requests)
        assert dynamic_context.num_prefill_requests == 0
        assert dynamic_context.kv_block_allocator.pool_avail == block_avail_before

        expected_tokens = torch.cat(
            [torch.arange(0, 3, device='cpu'), torch.arange(3, 9, device='cpu')]
        )
        assert torch.equal(dynamic_context.token_to_input_ids[:total_tokens], expected_tokens)

        expected_positions = torch.tensor(
            [0, 1, 2, 0, 1, 2, 3, 4, 5], device='cpu', dtype=torch.long
        )
        assert torch.equal(
            dynamic_context.token_to_position_in_request[:total_tokens], expected_positions
        )
        assert torch.equal(dynamic_context.token_to_pos_ids[:total_tokens], expected_positions)

        expected_request_indices = torch.tensor(
            [0, 0, 0, 1, 1, 1, 1, 1, 1], device='cpu', dtype=torch.long
        )
        assert torch.equal(
            dynamic_context.token_to_request_idx[:total_tokens], expected_request_indices
        )

        expected_local = expected_positions % dynamic_context.block_size_tokens
        assert torch.equal(
            dynamic_context.token_to_local_position_within_kv_block[:total_tokens], expected_local
        )

        dummy_block_idx = dynamic_context.kv_block_allocator.dummy_block_idx
        assert torch.all(dynamic_context.token_to_block_idx[:total_tokens] == dummy_block_idx)

        assert torch.equal(
            dynamic_context.request_query_lengths[: len(requests)],
            torch.tensor(lengths, device='cpu', dtype=torch.int32),
        )
        assert torch.equal(
            dynamic_context.request_output_lengths[: len(requests)],
            torch.tensor([5, 7], device='cpu', dtype=torch.int32),
        )
        assert torch.equal(
            dynamic_context.request_kv_block_counts[: len(requests)],
            torch.tensor([1, 2], device='cpu', dtype=torch.int32),
        )
        assert torch.all(
            dynamic_context.request_to_kv_block_ids[0, :1] == dummy_block_idx
        ), "first request should use dummy block"
        assert torch.all(
            dynamic_context.request_to_kv_block_ids[1, :2] == dummy_block_idx
        ), "second request should use dummy blocks"
        assert torch.all(dynamic_context.request_to_kv_block_ids[:2, 2:] == -1)

        assert torch.all(dynamic_context.request_last_kv_block_id[:2] == dummy_block_idx)
        assert torch.equal(
            dynamic_context.request_last_kv_block_offset[:2],
            torch.tensor([2, 1], device='cpu', dtype=torch.int32),
        )

        assert torch.equal(
            dynamic_context.request_metadata["termination_id"][:2],
            torch.tensor([7.0, 8.0], device='cpu'),
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_add_dummy_requests_parallel_hybrid_allocates_mamba(self):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=8,
            max_tokens=None,
            is_hybrid_model=True,
            layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION, Symbols.MLP, Symbols.ATTENTION],
        )

        request = DynamicInferenceRequest(
            request_id=55,
            prompt_tokens=torch.arange(0, 5, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=9),
        )

        dynamic_context.add_dummy_requests_parallel([request])

        mamba_idx = dynamic_context.mamba_metadata.request_to_mamba_state_idx[0].item()
        assert mamba_idx >= 0

        # Mamba state zeroing is deferred until transfer_bookkeeping_to_gpu().
        dynamic_context.initialize_attention_state()
        dynamic_context.transfer_bookkeeping_to_gpu()
        assert torch.all(dynamic_context.mamba_conv_states[:, mamba_idx] == 0)
        assert torch.all(dynamic_context.mamba_ssm_states[:, mamba_idx] == 0)

    @pytest.mark.internal
    @rounder_override(64)
    def test_add_dummy_requests_parallel_decode_does_not_count_as_prefill(self):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=256,
            buffer_size_gb=0.02,
            block_size_tokens=4,
            max_tokens=1_000_000,
        )

        request = DynamicInferenceRequest(
            request_id=5,
            prompt_tokens=torch.arange(0, 1, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=1, termination_id=2),
        )

        dynamic_context.num_prefill_requests = 0
        dynamic_context.add_dummy_requests_parallel([request], count_as_prefill=False)
        assert dynamic_context.num_prefill_requests == 0

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_update_request(self, is_hybrid_model: bool):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        # This case should just reset and return since all requests are finished
        active_requests_mask = torch.Tensor([0, 0, 0])
        dynamic_context.paused_request_count = 0
        dynamic_context.total_request_count = 3
        dynamic_context.request_kv_block_counts[0:3] = 1
        new_block_ids = dynamic_context.kv_block_allocator.allocate_memory_blocks(3)
        dynamic_context.request_to_kv_block_ids[0:3, 0] = new_block_ids

        if is_hybrid_model:
            # Also initialize Mamba states for the dummy requests
            dynamic_context.mamba_conv_states[:, 0:3, :, :].fill_(1.0)
            dynamic_context.mamba_ssm_states[:, 0:3, :, :, :].fill_(1.0)

        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask, new_tokens=torch.tensor([0, 1, 2])
        )
        assert dynamic_context.total_request_count == 0

        # This case would cover all cases
        # 1. Already there will be 2 paused requests
        # 2. Active request mask will have active and finished requests.
        # 3. The active requests will also have some requests that have to be paused because of reaching max token limit within block
        # 4. Some of these requests will be resumed.
        # Setup is as follows :
        # Request ids 0, 1 are paused
        # Request ids 2, 4, 9 are active requests
        # Request ids 3 7 8 have completed
        # Request ids 5 and 6 will require on more block later on because they finished their current block

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        active_requests_mask = torch.Tensor([1, 0, 1, 1, 1, 0, 0, 1]).int()
        next_tokens = torch.arange(2, 10, device='cpu').int()
        dynamic_context.paused_request_count = 2
        dynamic_context.paused_tokens = torch.Tensor([0, 1]).int()
        dynamic_context.total_request_count = 5

        # Total req count should be equal to paused + num elements in active request mask.
        # So here it will raise an assertion error
        with pytest.raises(AssertionError) as error:
            dynamic_context.update_requests(
                active_requests_mask=active_requests_mask, new_tokens=next_tokens
            )

        total_request_count = 10
        dynamic_context.kv_block_allocator.pool_avail -= 11  # We align 11 blocks to the 10 requests we have. 3rd request alone we setup like it requires 2 blocks
        dynamic_context.total_request_count = total_request_count

        dynamic_context.request_to_kv_block_ids[0:total_request_count, 0] = torch.arange(
            dynamic_context.kv_block_allocator.pool_avail,
            dynamic_context.kv_block_allocator.pool_avail + 10,
        )
        dynamic_context.request_to_kv_block_ids[3][
            1
        ] = dynamic_context.kv_block_allocator.pool_avail  # Assign one extra block  to request 3.
        dynamic_context.request_kv_length_offsets[0:total_request_count] = 10
        # For 0, 1, 5, 6, the total number of tokens in last block is block size -1, so that they will all need extra blocks
        dynamic_context.request_kv_length_offsets[0:2] = dynamic_context.block_size_tokens - 1
        dynamic_context.request_kv_length_offsets[5:7] = dynamic_context.block_size_tokens - 1
        # For the 3rd request, its completed and required 2 blocks. So we add more tokens than block size
        dynamic_context.request_kv_length_offsets[3] = dynamic_context.block_size_bytes + 10
        dynamic_context.request_query_lengths[0:total_request_count] = (
            1  # Everything is in decode phase
        )

        dynamic_context.request_ids[0:total_request_count] = torch.arange(0, total_request_count)
        dynamic_context.request_kv_block_counts[0:total_request_count] = 1
        dynamic_context.request_kv_block_counts[3] = 2  # 3rd block alone requies 2 blocks
        dynamic_context.request_last_kv_block_id[0:total_request_count] = torch.arange(
            0, total_request_count
        )
        dynamic_context.request_last_kv_block_id[3] = 11
        dynamic_context.request_last_kv_block_offset[0:total_request_count] = 10
        # For the 3rd request, its completed and required 2 blocks. So we add more tokens than block size
        dynamic_context.request_last_kv_block_offset[0:2] = dynamic_context.block_size_tokens - 1
        dynamic_context.request_last_kv_block_offset[5:7] = dynamic_context.block_size_tokens - 1

        if is_hybrid_model:
            # Dummy fill for states to be non-zero before update
            for i in range(total_request_count):
                dynamic_context.mamba_metadata.request_to_mamba_state_idx[i] = i
            dynamic_context.mamba_metadata.mamba_state_free_slot_count -= total_request_count
            dynamic_context.mamba_conv_states[:, 0:total_request_count, :, :] = 1.0
            dynamic_context.mamba_ssm_states[:, 0:total_request_count, :, :, :] = 1.0

        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask, new_tokens=next_tokens
        )

        # Then set up the test data
        dynamic_context.request_ids[0:10] = torch.tensor(
            [0, 1, 5, 6, 4, 2, 9, 7, 8, 9], device='cpu'
        )

        # Now verify the values
        assert dynamic_context.request_ids[0:10].cpu().numpy().tolist() == [
            0,
            1,
            5,
            6,
            4,
            2,
            9,
            7,
            8,
            9,
        ]

        assert dynamic_context.paused_request_count == 0
        assert dynamic_context.total_request_count == 7
        assert dynamic_context.active_token_count == 7

        # The first four are zero because they have all obtained a new block
        assert dynamic_context.request_last_kv_block_offset[0:10].cpu().numpy().tolist() == [
            0,
            0,
            0,
            0,
            11,
            11,
            11,
            10,
            10,
            10,
        ]
        assert dynamic_context.token_to_input_ids[
            : dynamic_context.active_token_count
        ].cpu().numpy().tolist() == [0, 1, 5, 6, 4, 2, 9]

        assert dynamic_context.token_to_pos_ids[
            : dynamic_context.active_token_count
        ].cpu().numpy().tolist() == [128, 128, 128, 128, 11, 11, 11]

        # The first 4 requests will require an extra block.
        # Since 3 requests have finished, the last 3 rows should be all -1.
        if is_hybrid_model:
            assert torch.all(
                dynamic_context.request_to_kv_block_ids[0:10].cpu()
                == torch.tensor(
                    [
                        [544, 547, -1, -1],
                        [545, 544, -1, -1],
                        [549, 551, -1, -1],
                        [550, 552, -1, -1],
                        [548, -1, -1, -1],
                        [546, -1, -1, -1],
                        [553, -1, -1, -1],
                        [-1, -1, -1, -1],
                        [-1, -1, -1, -1],
                        [-1, -1, -1, -1],
                    ]
                )
            )
        else:
            assert torch.all(
                dynamic_context.request_to_kv_block_ids[0:10].cpu()
                == torch.tensor(
                    [
                        [479, 482, -1, -1],
                        [480, 479, -1, -1],
                        [484, 486, -1, -1],
                        [485, 487, -1, -1],
                        [483, -1, -1, -1],
                        [481, -1, -1, -1],
                        [488, -1, -1, -1],
                        [-1, -1, -1, -1],
                        [-1, -1, -1, -1],
                        [-1, -1, -1, -1],
                    ]
                )
            )

    def _get_async_sched_context(self, num_speculative_tokens=0, is_hybrid_model=False):
        return self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=32,
            buffer_size_gb=0.01,
            block_size_tokens=4,
            max_tokens=32,
            max_requests=8,
            num_speculative_tokens=num_speculative_tokens,
            is_hybrid_model=is_hybrid_model,
            layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION],
        )

    @staticmethod
    def _setup_async_sched_decode_rows(
        ctx, active_request_count=3, request_ids=None, kv_offsets=None, last_block_offsets=None
    ):
        request_ids = request_ids or list(range(10, 10 + active_request_count))
        kv_offsets = kv_offsets or list(range(3, 3 + active_request_count))
        last_block_offsets = last_block_offsets or [1] * active_request_count

        ctx.total_request_count = active_request_count
        ctx.paused_request_count = 0
        ctx.num_prefill_requests = 0
        ctx.active_token_count = active_request_count
        if active_request_count == 0:
            return

        active_slice = slice(0, active_request_count)
        ctx.request_ids[active_slice] = torch.tensor(request_ids, dtype=torch.int32)
        ctx.request_in_prefill_status_tensor[active_slice] = 0
        ctx.request_query_lengths[active_slice] = 1
        ctx.request_output_lengths[active_slice] = 16
        ctx.request_kv_length_offsets[active_slice] = torch.tensor(kv_offsets, dtype=torch.int32)
        ctx.request_last_kv_block_offset[active_slice] = torch.tensor(
            last_block_offsets, dtype=torch.int32
        )

        block_ids = ctx.kv_block_allocator.allocate_memory_blocks(active_request_count)
        ctx.request_to_kv_block_ids[active_slice, 0] = block_ids
        ctx.request_last_kv_block_id[active_slice] = block_ids
        ctx.request_kv_block_counts[active_slice] = 1
        ctx.token_to_input_ids[active_slice] = torch.arange(
            90, 90 + active_request_count, dtype=torch.long
        )
        ctx.token_to_pos_ids[active_slice] = ctx.request_kv_length_offsets[active_slice]
        ctx.token_to_request_idx[active_slice] = torch.arange(
            active_request_count, dtype=torch.int32
        )
        ctx.token_to_position_in_request[active_slice] = ctx.token_to_pos_ids[active_slice]
        ctx.token_to_block_idx[active_slice] = ctx.request_last_kv_block_id[active_slice]
        ctx.token_to_local_position_within_kv_block[active_slice] = (
            ctx.token_to_pos_ids[active_slice] % ctx.block_size_tokens
        )
        if ctx.is_hybrid_model:
            mamba_slots = ctx.mamba_metadata.batch_allocate_slots(active_request_count)
            assert mamba_slots is not None
            ctx.mamba_metadata.request_to_mamba_state_idx[active_slice] = mamba_slots

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize(
        "active_request_count, kv_offsets, last_offsets, expected_kv_offsets, expected_last_offsets",
        [
            (0, [], [], [], []),
            (2, [3, 5], [1, 2], [4, 6], [2, 3]),
            (2, [3, 5], [3, 1], [4, 6], [0, 2]),
        ],
    )
    def test_async_sched_prepare_requests_success(
        self,
        active_request_count,
        kv_offsets,
        last_offsets,
        expected_kv_offsets,
        expected_last_offsets,
    ):
        """Async scheduling prepare advances active decode rows without lifecycle changes."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(
            ctx,
            active_request_count=active_request_count,
            kv_offsets=kv_offsets,
            last_block_offsets=last_offsets,
        )
        original_tokens = ctx.token_to_input_ids[:active_request_count].clone()
        ctx._zero_pending_kv_pages()  # the previous step's publish (the reset queued the dummy)
        ctx.memory_buffer[1].fill_(5)

        # Prepare overlaps the previous forward, so it must not wait on the GPU, even when a
        # row acquires a new KV block.
        with _no_host_sync():
            ctx.prepare_requests()

        assert ctx.active_token_count == active_request_count
        assert torch.equal(
            ctx.request_kv_length_offsets[:active_request_count],
            torch.tensor(expected_kv_offsets, dtype=torch.int32),
        )
        assert torch.equal(
            ctx.request_last_kv_block_offset[:active_request_count],
            torch.tensor(expected_last_offsets, dtype=torch.int32),
        )
        assert torch.equal(ctx.token_to_input_ids[:active_request_count], original_tokens)
        assert torch.equal(
            ctx.token_to_pos_ids[:active_request_count],
            torch.tensor(expected_kv_offsets, dtype=torch.long),
        )
        if last_offsets and last_offsets[0] == ctx.block_size_tokens - 1:
            assert ctx.request_kv_block_counts[0] == 2
            assert ctx.token_to_block_idx[0] == ctx.request_last_kv_block_id[0]
            # The async publish ahead of the forward zeroes the new page, without waiting either.
            with _no_host_sync():
                done_event = ctx.transfer_bookkeeping_to_gpu(
                    skip_token_input_ids=True, record_done_event=True
                )
            done_event.synchronize()
            new_value_page = ctx.memory_buffer[1, :, ctx.request_last_kv_block_id[0].item()]
            assert torch.count_nonzero(new_value_page) == 0
            assert torch.count_nonzero(ctx.memory_buffer[1] != 5) == new_value_page.numel()

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("cache_mla_latents", [False, True], ids=["mha", "mla_latents"])
    def test_new_kv_pages_are_zeroed_for_every_layout(self, cache_mla_latents):
        """Pages handed to a request are zero before the forward that first writes them.

        Paged attention multiplies the masked (zero) probabilities of a request's last page
        by that page's unwritten rows, so a stale NaN there reaches the output. MLA latent
        pages hold the values too and need the same initialization as MHA value pages. The
        dummy block, which padding rows point at, is never acquired and is zeroed after the
        pool is reset.
        """
        model_config_kwargs = dict(params_dtype=torch.float32, num_layers=2)
        if cache_mla_latents:
            model_config = MLATransformerConfig(
                hidden_size=64,
                num_attention_heads=2,
                q_lora_rank=32,
                kv_lora_rank=32,
                qk_head_dim=16,
                qk_pos_emb_head_dim=16,
                v_head_dim=16,
                cache_mla_latents=True,
                **model_config_kwargs,
            )
        else:
            model_config = TransformerConfig(
                kv_channels=8, num_attention_heads=2, **model_config_kwargs
            )
        ctx = DynamicInferenceContext(
            model_config=model_config,
            inference_config=InferenceConfig(
                max_sequence_length=256,
                buffer_size_gb=0.01,
                block_size_tokens=64,  # the latent cache requires 64
                max_tokens=256,
                max_requests=8,
                unified_memory_level=0,
            ),
        )
        assert ctx.cache_mla_latent == cache_mla_latents
        # Pages written by the forward: MHA values, or whole MLA latents.
        pages = ctx.memory_buffer if cache_mla_latents else ctx.memory_buffer[1]
        pages.fill_(float("nan"))

        ctx.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(70, device="cpu"),  # one full page and a partial one
                sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
            )
        )
        ctx.initialize_attention_state()

        block_ids = ctx.request_to_kv_block_ids[0, : ctx.request_kv_block_counts[0]].long()
        assert block_ids.numel() == 2
        new_pages = pages[:, block_ids.to(pages.device)]
        assert torch.count_nonzero(new_pages) == 0
        dummy_page = pages[:, ctx.kv_block_allocator.dummy_block_idx]
        assert torch.count_nonzero(dummy_page) == 0
        # Only these pages are initialized; the rest of the pool is untouched.
        assert torch.count_nonzero(~torch.isnan(pages)) == new_pages.numel() + dummy_page.numel()

    @pytest.mark.internal
    @rounder_override(64)
    def test_kv_page_zeroing_is_dropped_when_its_block_is_released(self):
        """Zeroing queued for a block is dropped if the block returns to the free pool first.

        The block's next owner may write it outside a forward (a disaggregated KV import),
        so the publish must not zero it on the previous owner's behalf. Releasing and
        acquiring a block more times than the pool holds blocks still fits the staging
        buffers.
        """
        ctx = self._get_async_sched_context()
        allocator = ctx.kv_block_allocator
        ctx._zero_pending_kv_pages()  # the previous step's publish (the reset queued the dummy)
        ctx.memory_buffer[1].fill_(float("nan"))
        for _ in range(allocator.pool_size):
            block_ids = allocator.allocate_memory_blocks(1)
            ctx._queue_kv_page_zeroing(block_ids)
            allocator.release_memory_blocks(block_ids)
        # The block's last owner imports its KV; another request's new page is queued.
        imported = allocator.allocate_memory_blocks(1).item()
        ctx.memory_buffer[1, :, imported] = 3.0
        written = allocator.allocate_memory_blocks(1).item()
        ctx._queue_kv_page_zeroing([written])

        ctx.transfer_bookkeeping_to_gpu()

        assert torch.all(ctx.memory_buffer[1, :, imported] == 3.0)
        assert torch.count_nonzero(ctx.memory_buffer[1, :, written]) == 0
        page_numel = ctx.memory_buffer[1, :, written].numel()
        assert torch.count_nonzero(~torch.isnan(ctx.memory_buffer[1])) == 2 * page_numel

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize(
        "num_speculative_tokens, last_block_offsets, allocatable_count, expected",
        [
            (0, [0, 1], 0, True),
            (0, [3, 1], 0, False),
            (0, [3, 1], 1, True),
            (2, [1, 2], 1, False),
            (2, [1, 2], 2, True),
        ],
    )
    def test_async_sched_can_prepare_requests_exact_block_demand(
        self, num_speculative_tokens, last_block_offsets, allocatable_count, expected
    ):
        """Overlap capacity counts only requests crossing a block boundary."""
        ctx = self._get_async_sched_context(num_speculative_tokens=num_speculative_tokens)
        self._setup_async_sched_decode_rows(
            ctx, active_request_count=len(last_block_offsets), last_block_offsets=last_block_offsets
        )
        ctx.kv_block_allocator.get_allocatable_count = mock.Mock(return_value=allocatable_count)

        assert ctx.can_prepare_requests() is expected

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize(
        ("active_length", "expected"),
        [pytest.param(31, True, id="last-position-fits"), pytest.param(32, False, id="overflow")],
    )
    def test_async_sched_can_prepare_requests_respects_sequence_capacity(
        self, active_length, expected
    ):
        """Overlap never prepares beyond the physical speculative capacity."""
        ctx = self._get_async_sched_context(num_speculative_tokens=2)
        self._setup_async_sched_decode_rows(ctx, active_request_count=1)
        tokens_per_request = ctx.num_speculative_tokens + 1
        ctx.request_query_lengths[0] = tokens_per_request
        ctx.request_kv_length_offsets[0] = active_length - tokens_per_request
        ctx.request_last_kv_block_offset[0] = (active_length - 1) % ctx.block_size_tokens
        ctx.request_output_lengths[0] = ctx.max_sequence_length
        ctx.active_token_count = tokens_per_request
        ctx.kv_block_allocator.get_allocatable_count = mock.Mock(return_value=1)

        assert ctx.get_active_sequence_lengths().item() == active_length
        assert ctx.max_sequence_length_for_model == ctx.max_sequence_length + 2
        assert (
            ctx.graph_attn_metadata["mha_metadata"].max_seqlen == ctx.max_sequence_length_for_model
        )
        assert (
            ctx.non_graph_attn_metadata["mha_metadata"].max_seqlen
            == ctx.max_sequence_length_for_model
        )
        assert ctx.can_prepare_requests() is expected

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize("state", ["prefill", "paused"])
    def test_async_sched_cannot_prepare_requests_with_lifecycle_state(self, state):
        """Overlap preparation rejects state requiring lifecycle bookkeeping."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(ctx, active_request_count=2)
        if state == "prefill":
            ctx.num_prefill_requests = 1
        else:
            ctx.paused_request_count = 1

        assert not ctx.can_prepare_requests()

    @pytest.mark.internal
    @rounder_override(8)
    def test_async_sched_prepare_capacity_recovers_after_pause_resume(self):
        """No-overlap bookkeeping restores overlap eligibility after resuming a request."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(
            ctx, active_request_count=2, last_block_offsets=[ctx.block_size_tokens - 1, 0]
        )
        alloc = ctx.kv_block_allocator
        alloc.paused_limit = 1
        filler_blocks = alloc.allocate_memory_blocks(alloc.pool_avail)
        assert filler_blocks is not None
        filler_blocks = filler_blocks.clone()
        assert alloc.get_allocatable_count() == 0

        assert not ctx.can_prepare_requests()

        ctx.update_requests(
            active_requests_mask=torch.tensor([1, 1]), new_tokens=torch.tensor([90, 91])
        )

        assert ctx.paused_request_count == 1
        assert not ctx.can_prepare_requests()

        alloc.release_memory_blocks(filler_blocks[:1])
        assert alloc.get_allocatable_count() == 1
        ctx.update_requests(active_requests_mask=torch.tensor([0]), new_tokens=torch.tensor([92]))

        assert ctx.paused_request_count == 0
        assert ctx.can_prepare_requests()
        alloc.release_memory_blocks(filler_blocks[1:])

    @pytest.mark.internal
    @rounder_override(8)
    def test_async_sched_commit_sampled_tokens(self):
        """Async scheduling commits sampled CPU tokens after prepare."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(ctx, active_request_count=2, kv_offsets=[3, 5])
        original_tokens = ctx.token_to_input_ids[:2].clone()

        ctx.prepare_requests()

        assert torch.equal(ctx.token_to_input_ids[:2], original_tokens)
        assert torch.equal(
            ctx.request_kv_length_offsets[:2], torch.tensor([4, 6], dtype=torch.int32)
        )

        sampled_tokens_cpu = torch.tensor([90, 91], dtype=torch.int64)
        if torch.cuda.is_available():
            with pytest.raises(AssertionError, match="must be on the CPU"):
                ctx.commit_sampled_tokens(sampled_tokens_cpu.cuda())
        ctx.active_token_count = 5
        ctx.commit_sampled_tokens(sampled_tokens_cpu)

        assert ctx.active_token_count == 2
        assert torch.equal(ctx.token_to_input_ids[:2], sampled_tokens_cpu)

        with pytest.raises(RuntimeError, match="Expected 2 new tokens"):
            ctx.commit_sampled_tokens(torch.tensor([90], dtype=torch.int64))

        ctx.total_request_count = 0
        ctx.active_token_count = 2
        ctx.commit_sampled_tokens(torch.empty(0, dtype=torch.int64))
        assert ctx.active_token_count == 0

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize(
        "setup, expected_message",
        [
            (lambda ctx: setattr(ctx, "num_prefill_requests", 1), "decode-only"),
            (lambda ctx: setattr(ctx, "paused_request_count", 1), "paused"),
            (lambda ctx: None, "pause requests"),
            (lambda ctx: None, "evict requests"),
        ],
    )
    def test_async_sched_prepare_requests_errors(self, setup, expected_message):
        """Async scheduling prepare raises instead of performing lifecycle operations."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(
            ctx, active_request_count=2, kv_offsets=[3, 5], last_block_offsets=[3, 1]
        )
        if "pause requests" in expected_message:
            ctx.kv_block_allocator.pool_avail = 0
        elif "evict requests" in expected_message:
            ctx.kv_block_allocator.pool_avail = 1
            ctx.kv_block_allocator.allocate_memory_blocks = mock.Mock(return_value=None)
        else:
            setup(ctx)

        with pytest.raises(RuntimeError, match=expected_message):
            ctx.prepare_requests()

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    @pytest.mark.parametrize(
        "mask, expected_finished_ids, expected_request_ids, expected_survivor_idxs",
        [
            ([1, 1, 1], [], [10, 11, 12], [0, 1, 2]),
            ([1, 0, 1], [11], [10, 12], [0, 2]),
            ([0, 1, 1], [10], [12, 11], [2, 1]),
            ([0, 0, 0], [10, 11, 12], [], []),
        ],
    )
    def test_async_sched_resolve_requests_success(
        self,
        mask,
        expected_finished_ids,
        expected_request_ids,
        expected_survivor_idxs,
        is_hybrid_model,
    ):
        """Async scheduling resolve compacts survivors and releases finished rows."""
        ctx = self._get_async_sched_context(is_hybrid_model=is_hybrid_model)
        self._setup_async_sched_decode_rows(
            ctx,
            active_request_count=len(mask),
            request_ids=[10, 11, 12],
            kv_offsets=[4, 5, 6],
            last_block_offsets=[0, 1, 2],
        )
        original_mamba_slots = (
            ctx.mamba_metadata.request_to_mamba_state_idx[: len(mask)].clone()
            if is_hybrid_model
            else None
        )
        mamba_state_bank_ptrs = (
            (ctx.mamba_conv_states.data_ptr(), ctx.mamba_ssm_states.data_ptr())
            if is_hybrid_model
            else None
        )
        active_mask = torch.tensor(mask, dtype=torch.int32)
        if torch.cuda.is_available():
            active_mask = active_mask.cuda()

        token_tensors = (
            ctx.token_to_input_ids,
            ctx.token_to_pos_ids,
            ctx.token_to_block_idx,
            ctx.token_to_local_position_within_kv_block,
            ctx.token_to_request_idx,
            ctx.token_to_position_in_request,
        )
        active_token_count = ctx.active_token_count
        token_state = tuple(tensor.clone() for tensor in token_tensors)

        finished_request_ids, survivor_idxs = ctx.resolve_requests(active_mask)

        assert torch.equal(
            finished_request_ids, torch.tensor(expected_finished_ids, dtype=torch.int32)
        )
        assert torch.equal(survivor_idxs, torch.tensor(expected_survivor_idxs))
        assert ctx.total_request_count == len(expected_request_ids)
        assert ctx.active_token_count == active_token_count
        assert torch.equal(
            ctx.request_ids[: len(expected_request_ids)],
            torch.tensor(expected_request_ids, dtype=torch.int32),
        )
        for tensor, expected in zip(token_tensors, token_state):
            assert torch.equal(tensor, expected)
        if not expected_request_ids:
            assert torch.all(ctx.request_to_kv_block_ids == -1)
        if is_hybrid_model:
            expected_mamba_slots = original_mamba_slots[survivor_idxs]
            assert torch.equal(
                ctx.mamba_metadata.request_to_mamba_state_idx[: len(expected_request_ids)],
                expected_mamba_slots,
            )
            assert torch.all(
                ctx.mamba_metadata.request_to_mamba_state_idx[len(expected_request_ids) : len(mask)]
                == -1
            )
            assert mamba_state_bank_ptrs == (
                ctx.mamba_conv_states.data_ptr(),
                ctx.mamba_ssm_states.data_ptr(),
            )

    @pytest.mark.internal
    @rounder_override(8)
    def test_async_sched_mtp_prepare_commit_and_resolve(self):
        """MTP survivor tokens are committed after request resolution."""
        ctx = self._get_async_sched_context(num_speculative_tokens=2)
        self._setup_async_sched_decode_rows(
            ctx,
            active_request_count=2,
            request_ids=[10, 11],
            kv_offsets=[3, 5],
            last_block_offsets=[1, 3],
        )

        ctx.prepare_requests()
        prepared_input_ids = ctx.token_to_input_ids.clone()

        assert ctx.active_token_count == 6
        assert torch.equal(ctx.token_to_pos_ids[:6], torch.tensor([4, 5, 6, 6, 7, 8]))

        finished_request_ids, survivor_idxs = ctx.resolve_requests(torch.tensor([0, 1]))

        assert finished_request_ids.tolist() == [10]
        assert survivor_idxs.tolist() == [1]
        assert ctx.request_ids[0] == 11
        assert ctx.active_token_count == 6
        assert torch.equal(ctx.token_to_input_ids, prepared_input_ids)

        sampled_tokens = torch.tensor([100, 200])
        sampled_mtp_tokens = torch.tensor([[101, 201], [102, 202]])
        ctx.commit_sampled_tokens(
            sampled_tokens[survivor_idxs], sampled_mtp_tokens[:, survivor_idxs]
        )

        assert ctx.active_token_count == 3
        assert torch.equal(ctx.token_to_input_ids[:3], torch.tensor([200, 201, 202]))

    @pytest.mark.internal
    @rounder_override(8)
    def test_async_sched_prefill_resolves_before_decode_prepare(self):
        """Resolution converts prefill survivors before prepare rebuilds decode rows."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(
            ctx,
            active_request_count=2,
            request_ids=[10, 11],
            kv_offsets=[4, 6],
            last_block_offsets=[0, 2],
        )
        ctx.num_prefill_requests = 1
        ctx.request_in_prefill_status_tensor[1] = 1
        ctx.request_query_lengths[1] = 4
        ctx.active_token_count = 5

        _, survivor_idxs = ctx.resolve_requests(torch.tensor([1, 1]))
        assert ctx.active_token_count == 5

        ctx.prepare_requests()

        assert survivor_idxs.tolist() == [0, 1]
        assert ctx.num_prefill_requests == 0
        assert ctx.active_token_count == 2
        assert torch.equal(ctx.request_query_lengths[:2], torch.tensor([1, 1]))
        assert torch.equal(ctx.request_kv_length_offsets[:2], torch.tensor([5, 10]))

    @pytest.mark.internal
    @rounder_override(8)
    @pytest.mark.parametrize(
        "setup, mask, expected_message",
        [
            (lambda ctx: setattr(ctx, "paused_request_count", 1), [1, 1], "paused"),
            (lambda ctx: None, [1], "Expected active mask"),
        ],
    )
    def test_async_sched_resolve_requests_errors(self, setup, mask, expected_message):
        """Async scheduling resolve raises for unsupported lifecycle state."""
        ctx = self._get_async_sched_context()
        self._setup_async_sched_decode_rows(ctx, active_request_count=2)
        setup(ctx)

        with pytest.raises(RuntimeError, match=expected_message):
            ctx.resolve_requests(torch.tensor(mask, dtype=torch.int32))

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_release_memory_blocks_for_finished_requests(self, is_hybrid_model):
        """Test that memory blocks are correctly released for finished requests."""

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        # Set up the initial state with 5 requests
        # Allocate 5 blocks for 5 requests
        initial_blocks = dynamic_context.kv_block_allocator.allocate_memory_blocks(5)
        dynamic_context.total_request_count = 5
        dynamic_context.paused_request_count = 0

        # Record the available blocks before releasing memory
        initial_available_blocks = dynamic_context.kv_block_allocator.pool_avail

        # Assign blocks to the requests (one block per request)
        for i in range(5):
            dynamic_context.request_to_kv_block_ids[i, 0] = initial_blocks[i]
            dynamic_context.request_query_lengths[i] = 1
            dynamic_context.request_ids[i] = i
            dynamic_context.request_last_kv_block_id[i] = initial_blocks[i]
            dynamic_context.request_last_kv_block_offset[i] = 0
            dynamic_context.request_kv_block_counts[i] = 1
            dynamic_context.request_in_prefill_status_tensor[i] = 0
            if is_hybrid_model:
                dynamic_context.mamba_conv_states[:, i, :, :].fill_(
                    float(i + 1)
                )  # Fill with distinct values
                dynamic_context.mamba_ssm_states[:, i, :, :, :].fill_(float(i + 1))
                dynamic_context.mamba_metadata.request_to_mamba_state_idx[i] = i
                dynamic_context.mamba_metadata.mamba_state_free_slot_count -= 1

        # Create an active_requests_mask where requests 0, 2, and 4 are finished (0),
        # and requests 1 and 3 are still active (1)
        active_requests_mask = torch.tensor([0, 1, 0, 1, 0], device='cpu')

        # Call update_requests with these parameters
        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=torch.tensor([10, 11, 12, 13, 14], device='cpu'),
        )

        # After the update, we should have released 3 blocks (for requests 0, 2, and 4)
        # and have 2 active requests (1 and 3)
        assert dynamic_context.total_request_count == 2
        assert dynamic_context.active_token_count == 2

        # Verify that 3 blocks were released by checking the available blocks
        assert dynamic_context.kv_block_allocator.pool_avail == initial_available_blocks + 3

        if is_hybrid_model:
            # Request at position 3 now moves into finished request position 0
            # Request at position 1 remains active
            mamba_idx = {
                i: dynamic_context.mamba_metadata.request_to_mamba_state_idx[i] for i in range(5)
            }
            assert torch.all(dynamic_context.mamba_conv_states[:, mamba_idx[0], :, :] == 4.0)
            assert torch.all(dynamic_context.mamba_ssm_states[:, mamba_idx[0], :, :, :] == 4.0)
            assert torch.all(dynamic_context.mamba_conv_states[:, mamba_idx[1], :, :] == 2.0)
            assert torch.all(dynamic_context.mamba_ssm_states[:, mamba_idx[1], :, :, :] == 2.0)
            assert mamba_idx[2] == -1
            assert mamba_idx[3] == -1
            assert mamba_idx[4] == -1

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_finished_requests_with_multiple_blocks(self, is_hybrid_model):
        """Test that all memory blocks are correctly released for finished requests that use multiple blocks."""

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
        )

        # Set up the initial state with 3 requests, where some use multiple blocks
        # Allocate 6 blocks in total for the requests
        initial_blocks = dynamic_context.kv_block_allocator.allocate_memory_blocks(6)
        dynamic_context.total_request_count = 3
        dynamic_context.paused_request_count = 0

        # Record the available blocks before releasing memory
        initial_available_blocks = dynamic_context.kv_block_allocator.pool_avail

        # Assign blocks to the requests:
        # - Request 0: 1 block
        # - Request 1: 2 blocks
        # - Request 2: 3 blocks
        dynamic_context.request_to_kv_block_ids[0, 0] = initial_blocks[0]

        dynamic_context.request_to_kv_block_ids[1, 0] = initial_blocks[1]
        dynamic_context.request_to_kv_block_ids[1, 1] = initial_blocks[2]

        dynamic_context.request_to_kv_block_ids[2, 0] = initial_blocks[3]
        dynamic_context.request_to_kv_block_ids[2, 1] = initial_blocks[4]
        dynamic_context.request_to_kv_block_ids[2, 2] = initial_blocks[5]

        dynamic_context.request_kv_block_counts[0] = 1
        dynamic_context.request_kv_block_counts[1] = 2
        dynamic_context.request_kv_block_counts[2] = 3

        for i in range(3):
            dynamic_context.request_query_lengths[i] = 1
            dynamic_context.request_ids[i] = i
            dynamic_context.request_last_kv_block_id[i] = dynamic_context.request_to_kv_block_ids[
                i, dynamic_context.request_kv_block_counts[i] - 1
            ]
            dynamic_context.request_last_kv_block_offset[i] = 0
            dynamic_context.request_in_prefill_status_tensor[i] = 0
            if is_hybrid_model:
                dynamic_context.mamba_conv_states[:, i, :, :].fill_(float(i + 1))
                dynamic_context.mamba_ssm_states[:, i, :, :, :].fill_(float(i + 1))
                dynamic_context.mamba_metadata.request_to_mamba_state_idx[i] = i
                dynamic_context.mamba_metadata.mamba_state_free_slot_count -= 1

        # Create an active_requests_mask where all requests are finished
        active_requests_mask = torch.tensor([0, 0, 0], device='cpu')

        # Call update_requests with these parameters
        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=torch.tensor([10, 11, 12], device='cpu'),
        )

        # After the update, we should have released all 6 blocks and have 0 active requests
        assert dynamic_context.total_request_count == 0
        assert dynamic_context.active_token_count == 0

        # Verify that all 6 blocks were released by checking the available blocks
        assert dynamic_context.kv_block_allocator.pool_avail == initial_available_blocks + 6

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_mamba_states_cache(self, is_hybrid_model: bool):

        if not is_hybrid_model:
            # If not hybrid, mamba_states_cache should fail
            dynamic_context = self._get_dynamic_context(
                params_dtype=torch.float32,
                num_layers=4,
                kv_channels=8,
                num_attention_heads=2,
                max_sequence_length=512,
                buffer_size_gb=0.03,
                block_size_tokens=128,
                max_tokens=None,
                is_hybrid_model=False,
            )
            with pytest.raises(AssertionError) as error:
                conv_state, ssm_state = dynamic_context.mamba_states_cache(layer_number=1)
            return

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
            layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION, Symbols.MAMBA, Symbols.ATTENTION],
        )

        # Add a request to populate states
        context_length = 10
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(0, context_length, dtype=torch.long, device='cpu'),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=dynamic_context.max_tokens - 10
                ),
            )
        )
        dynamic_context.initialize_attention_state()

        # Manually set some dummy values in mamba_conv_states and mamba_ssm_states
        # Mamba layers are at global indices 0 and 2 (mapped to local 0 and 1 via layer_map)
        # `layer_map` will map global layer index to the corresponding Mamba/Attention index.
        # For layer_type_list ["MAMBA", "ATTENTION", "MAMBA", "ATTENTION"],
        # global layer 1 (index 0) is MAMBA -> local mamba layer 0
        # global layer 3 (index 2) is MAMBA -> local mamba layer 1

        # Test for the first Mamba layer (global layer 1, local mamba layer 0)
        global_layer_1_mamba_local_idx = 0
        dynamic_context.mamba_conv_states[global_layer_1_mamba_local_idx] = 10.0
        dynamic_context.mamba_ssm_states[global_layer_1_mamba_local_idx] = 20.0

        # Test for the second Mamba layer (global layer 3, local mamba layer 1)
        global_layer_3_mamba_local_idx = 1
        dynamic_context.mamba_conv_states[global_layer_3_mamba_local_idx] = 30.0
        dynamic_context.mamba_ssm_states[global_layer_3_mamba_local_idx] = 40.0

        # Retrieve states using mamba_states_cache for global layer 1
        conv_state_layer1, ssm_state_layer1 = dynamic_context.mamba_states_cache(layer_number=1)
        assert torch.all(conv_state_layer1 == 10.0)
        assert torch.all(ssm_state_layer1 == 20.0)

        # Retrieve states using mamba_states_cache for global layer 3
        conv_state_layer3, ssm_state_layer3 = dynamic_context.mamba_states_cache(layer_number=3)
        assert torch.all(conv_state_layer3 == 30.0)
        assert torch.all(ssm_state_layer3 == 40.0)

    @staticmethod
    def _latent_mla_model_config(num_layers):
        """An MLA model config that caches latents of width 32 + 16."""
        return MLATransformerConfig(
            params_dtype=torch.float32,
            num_layers=num_layers,
            hidden_size=64,
            num_attention_heads=4,
            kv_lora_rank=32,
            qk_pos_emb_head_dim=16,
            cache_mla_latents=True,
        )

    @staticmethod
    def _assert_latents_use_one_plane_per_layer(dynamic_context, kv_layer_numbers):
        """The latent KV buffer has one plane per KV-cache layer, in layer order, and each
        layer's latents land in, and are read back from, that layer's plane."""
        assert dynamic_context.memory_buffer.shape == (
            len(kv_layer_numbers),
            dynamic_context.kv_block_allocator.pool_size,
            64,
            32 + 16,
        )

        context_length = 10
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=0,
                prompt_tokens=torch.arange(0, context_length, dtype=torch.long, device="cpu"),
                sampling_params=SamplingParams(num_tokens_to_generate=10),
            )
        )
        dynamic_context.initialize_attention_state()
        block_idx = dynamic_context.gpu_view.token_to_block_idx[:context_length]
        position = dynamic_context.gpu_view.token_to_local_position_within_kv_block[:context_length]

        for fill, layer_number in enumerate(kv_layer_numbers, start=1):
            latents = torch.full(
                (dynamic_context.padded_active_token_count, 1, 32 + 16), float(fill), device="cuda"
            )
            dynamic_context.append_key_value_cache(layer_number, latents, None)
        for fill, layer_number in enumerate(kv_layer_numbers, start=1):
            kv_cache, value_cache, _ = dynamic_context.key_value_cache(layer_number)
            assert value_cache is None
            assert torch.all(kv_cache[block_idx, position] == fill)

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize(
        "layer_type_list, layer_map, kv_layer_numbers",
        [
            ([Symbols.MAMBA, Symbols.MLA, Symbols.MLP] * 2, {0: 0, 1: 0, 3: 1, 4: 1}, (2, 5)),
            # Per-symbol maps would give the DSA and MLA layers the same plane.
            (
                [Symbols.MAMBA, Symbols.DS_ATTENTION, Symbols.MLA, Symbols.MLP],
                {0: 0, 1: 0, 2: 1},
                (2, 3),
            ),
        ],
        ids=["mamba-mla", "mamba-dsa-mla"],
    )
    def test_hybrid_mla_layers_get_their_own_latent_kv_planes(
        self, layer_type_list, layer_map, kv_layer_numbers
    ):
        """Each KV-cache layer of a Mamba hybrid maps to its own plane of the latent KV cache.

        Attention, DSA and MLA layers share one KV plane numbering in layer order, apart from the
        Mamba state slots. `kv_layer_numbers` are the 1-based numbers of the KV-cache layers.
        """
        dynamic_context = DynamicInferenceContext(
            model_config=self._latent_mla_model_config(len(layer_type_list)),
            inference_config=InferenceConfig(
                max_sequence_length=512,
                buffer_size_gb=0.03,
                block_size_tokens=64,  # FlashMLA's block size, required with cached latents
                mamba_inference_state_config=MambaInferenceStateConfig(
                    layer_type_list, (544, 4), (8, 64, 16), torch.float32, torch.float32
                ),
                unified_memory_level=0,
            ),
        )

        assert dynamic_context.layer_map == layer_map
        assert dynamic_context.num_attention_layers == len(kv_layer_numbers)
        assert dynamic_context.num_mamba_layers == layer_type_list.count(Symbols.MAMBA)
        self._assert_latents_use_one_plane_per_layer(dynamic_context, kv_layer_numbers)

    @pytest.mark.internal
    @rounder_override(64)
    def test_hybrid_without_recurrent_layers_gets_kv_planes_for_attention_layers_only(self):
        """A hybrid model without Mamba or GDN layers sizes its KV cache by its attention layers.

        It has no Mamba state config, so its layer types come from `InferenceConfig`. A KV plane
        for every layer would leave half of this buffer to the MoE layers.
        """
        layer_type_list = [Symbols.MLA, Symbols.MOE] * 2
        dynamic_context = DynamicInferenceContext(
            model_config=self._latent_mla_model_config(len(layer_type_list)),
            inference_config=InferenceConfig(
                max_sequence_length=512,
                buffer_size_gb=0.03,
                block_size_tokens=64,  # FlashMLA's block size, required with cached latents
                layer_type_list=layer_type_list,
                unified_memory_level=0,
            ),
        )

        assert dynamic_context.layer_map == {0: 0, 2: 1}
        assert dynamic_context.num_attention_layers == 2
        assert dynamic_context.num_mamba_layers == 0
        self._assert_latents_use_one_plane_per_layer(dynamic_context, kv_layer_numbers=(1, 3))

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "processed_logprobs"])
    @pytest.mark.parametrize("partial_chunk", [False, True])
    def test_calculate_and_store_log_probs(self, logprobs_mode, partial_chunk):

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
        )
        dynamic_context.config.logprobs_mode = logprobs_mode

        # Add a few requests to the context, each with its own sampling parameters.
        request_data = {
            1001: {
                "tokens": torch.randint(0, 100, (10,), device='cpu'),
                "prefill_len": 10,
                "initial_token_offset": 0,
                "sampling": dict(temperature=1.0, top_k=0, top_p=0.0),  # raw-equivalent
            },
            1002: {
                "tokens": torch.randint(0, 100, (5,), device='cpu'),
                "prefill_len": 5,
                "initial_token_offset": 10,
                "sampling": dict(temperature=0.5, top_k=0, top_p=0.0),  # temperature
            },
            1003: {
                "tokens": torch.randint(0, 100, (7,), device='cpu'),
                "prefill_len": 7,
                "initial_token_offset": 15,
                "sampling": dict(temperature=1.0, top_k=8, top_p=0.0),  # top-k
            },
        }

        current_token_idx = 0
        for req_id, data in request_data.items():
            dynamic_context.add_request(
                DynamicInferenceRequest(
                    request_id=req_id,
                    prompt_tokens=data["tokens"],
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=dynamic_context.max_tokens - len(data["tokens"]),
                        **data["sampling"],
                    ),
                )
            )
            # Update the initial_token_offset as requests are added
            request_data[req_id]["initial_token_offset"] = current_token_idx
            current_token_idx += data["prefill_len"]

        # Simulate prefill step
        total_active_tokens = dynamic_context.active_token_count
        vocab_size = 50000

        # Supplies log_probs_kernel for processed mode (unused by raw mode).
        sampling = TorchSampling(rng=torch.Generator(), vocab_size=vocab_size)

        def expected_log_probs(logits, active_id_and_counts, num_sampled=None):
            """Mode-aware expected log-probs over every active-token row.

            Prompt rows are always raw. In processed mode, each request's final
            (engine-sampled) row uses that request's sampling params.

            Args:
                logits (Tensor): Raw logits for the active token rows.
                active_id_and_counts: Request IDs paired with their row counts.
                num_sampled: Number of leading requests whose final row is
                    engine-sampled. Defaults to every request.

            Returns:
                Tensor: Expected log probabilities.
            """
            logits_2d = logits.squeeze(0).float()
            expected = torch.nn.functional.log_softmax(logits_2d, dim=-1)
            if logprobs_mode == "raw_logprobs":
                return expected
            expected_context, sampled_rows = _processed_rows_context(
                [
                    (request_data[active_id]["sampling"], count)
                    for active_id, count in active_id_and_counts
                ],
                num_sampled=num_sampled,
            )
            expected[sampled_rows] = sampling.log_probs_kernel(
                logits_2d[sampled_rows],
                expected_context,
                token_to_request_index=torch.arange(len(sampled_rows)),
            )
            return expected

        def assert_sampled_log_prob(actual, expected_full, logits, row, token, req_sampling):
            """Sampled tokens outside the processed support floor to the tempered
            unfiltered logprob, never -inf."""
            expected = expected_full[row, token].item()
            if logprobs_mode == "raw_logprobs" or expected != float("-inf"):
                assert actual == expected
                return
            scaled = logits.squeeze(0)[row].float() / max(req_sampling["temperature"], 1e-6)
            tempered = (scaled[token] - scaled.logsumexp(0)).item()
            assert actual == pytest.approx(tempered, rel=1e-5, abs=1e-6)

        if partial_chunk:
            # Treat the last active request as a partial chunk. Its final row scores
            # its next prompt token, so it stays raw even in processed mode.
            dynamic_context.chunked_prefill_request_id = 1003

        # Populate gpu_view for calculate_log_probs (which reads from gpu_view).
        dynamic_context.initialize_attention_state()
        dynamic_context.transfer_bookkeeping_to_gpu()

        # logits and new_tokens must be on GPU (calculate_log_probs uses gpu_view).
        prefill_logits = torch.randn(
            1, total_active_tokens, vocab_size, device='cuda', dtype=torch.float32
        )

        # New tokens from prefill (one token per active request)
        num_active_requests = (
            dynamic_context.total_request_count - dynamic_context.paused_request_count
        )
        prefill_new_tokens = torch.randint(0, 100, (num_active_requests,), device='cuda').long()

        # Call the function for prefill
        prefill_log_probs, prefill_log_probs_full = dynamic_context.calculate_log_probs(
            prefill_logits, prefill_new_tokens, sampling=sampling
        )

        # Calculate expected prefill log probs for the selected tokens
        prefill_active = [(req_id, request_data[req_id]["prefill_len"]) for req_id in request_data]
        expected_prefill_full = expected_log_probs(
            prefill_logits,
            prefill_active,
            num_sampled=len(prefill_active) - 1 if partial_chunk else None,
        )
        assert torch.allclose(prefill_log_probs_full, expected_prefill_full, atol=1e-6)
        if partial_chunk:
            # The partial chunk's final row keeps the full raw support despite top-k.
            assert torch.isfinite(prefill_log_probs_full[total_active_tokens - 1]).all()
        expected_prefill_log_probs = expected_prefill_full.to(torch.float32).cpu()

        for i, (req_id, data) in enumerate(request_data.items()):
            req_len = data["tokens"].shape[0]
            initial_token_offset = data["initial_token_offset"]

            assert len(prefill_log_probs[i]) == req_len, len(prefill_log_probs[i])

            # Get the prompt tokens for this request and add the new sampled token
            request_tokens = data["tokens"][1:].tolist()
            request_tokens.append(prefill_new_tokens[i].item())

            for j, token in enumerate(request_tokens):
                if j == req_len - 1:
                    # The final position holds this request's engine-sampled token.
                    assert_sampled_log_prob(
                        prefill_log_probs[i][j],
                        expected_prefill_log_probs,
                        prefill_logits,
                        initial_token_offset + j,
                        token,
                        data["sampling"],
                    )
                else:
                    assert (
                        prefill_log_probs[i][j]
                        == expected_prefill_log_probs[initial_token_offset + j, token].item()
                    )

        if partial_chunk:
            # Complete the chunk so the remaining steps run as ordinary decode.
            dynamic_context.chunked_prefill_request_id = -1

        # Simulate decode step
        # All requests are active, so the mask will be all ones for the current active requests
        active_requests_mask = torch.ones(dynamic_context.total_request_count, device='cpu').int()

        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask, new_tokens=prefill_new_tokens
        )

        # Populate gpu_view again after update_requests modified bookkeeping state.
        dynamic_context.initialize_attention_state()
        dynamic_context.transfer_bookkeeping_to_gpu()

        # Generate a padded decode buffer where each active request contributes 1 token.
        decode_logits = torch.randn(
            1, num_active_requests + 3, vocab_size, device='cuda', dtype=torch.bfloat16
        )
        decode_new_tokens = torch.randint(0, 100, (num_active_requests,), device='cuda').long()
        decode_log_probs, decode_log_probs_full = dynamic_context.calculate_log_probs(
            decode_logits, decode_new_tokens, sampling=sampling
        )

        # Verify the stored decode log probabilities
        decode_active = [(req_id, 1) for req_id in request_data]
        expected_decode_full = expected_log_probs(
            decode_logits[:, :num_active_requests], decode_active
        )
        assert torch.allclose(decode_log_probs_full, expected_decode_full, atol=1e-6)
        expected_decode_log_probs = expected_decode_full.to(torch.float32)

        for i, (req_id, data) in enumerate(request_data.items()):
            assert len(decode_log_probs[i]) == 1, len(decode_log_probs[i])

            token = decode_new_tokens[i].item()
            assert_sampled_log_prob(
                decode_log_probs[i][0],
                expected_decode_log_probs,
                decode_logits[:, :num_active_requests],
                i,
                token,
                data["sampling"],
            )

        # Simulate mixed prefill and decode step (adding a new request to existing context)
        dynamic_context.update_requests(
            active_requests_mask=active_requests_mask, new_tokens=prefill_new_tokens
        )

        # Add a new prefill request to the existing context
        new_request_id = 1004
        new_request_tokens = torch.randint(0, 100, (12,), device='cpu').long()
        new_request_prefill_len = new_request_tokens.shape[0]
        initial_token_offset_new_request = dynamic_context.active_token_count
        new_request_sampling = dict(temperature=1.0, top_k=0, top_p=0.8)  # top-p
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=new_request_id,
                prompt_tokens=new_request_tokens,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=dynamic_context.max_tokens - len(new_request_tokens),
                    **new_request_sampling,
                ),
            )
        )
        request_data[new_request_id] = {
            "tokens": new_request_tokens,
            "prefill_len": new_request_prefill_len,
            "initial_token_offset": initial_token_offset_new_request,
            "sampling": new_request_sampling,
        }

        # Simulate the step after adding the new prefill request.
        # This step will involve both prefill (for the new request) and decode (for existing requests).

        dynamic_context.initialize_attention_state()
        dynamic_context.transfer_bookkeeping_to_gpu()

        total_active_tokens_mixed_step = dynamic_context.active_token_count
        mixed_step_logits = torch.randn(
            1, total_active_tokens_mixed_step, vocab_size, device='cuda', dtype=torch.float32
        )

        num_active_requests_mixed_step = (
            dynamic_context.total_request_count - dynamic_context.paused_request_count
        )
        mixed_step_new_tokens = torch.randint(
            0, 100, (num_active_requests_mixed_step,), device='cuda'
        ).long()

        mixed_step_log_probs, mixed_step_log_probs_full = dynamic_context.calculate_log_probs(
            mixed_step_logits, mixed_step_new_tokens, sampling=sampling
        )

        # Existing requests are in decode (1 token each); the new request is in prefill.
        mixed_active = [
            (req_id, request_data[req_id]["prefill_len"] if req_id == new_request_id else 1)
            for req_id in request_data
        ]
        expected_mixed_full = expected_log_probs(mixed_step_logits, mixed_active)
        assert torch.allclose(mixed_step_log_probs_full, expected_mixed_full, atol=1e-6)
        expected_mixed_step_log_probs = expected_mixed_full.to(torch.float32).cpu()

        # Verify log probs for the mixed step
        current_global_token_offset = 0
        for i, (req_id, data) in enumerate(request_data.items()):

            # This logic needs to consider if the request was new (prefill) or existing (decode)
            if req_id == new_request_id:
                # This is the newly added prefill request
                expected_len = data["prefill_len"]
                assert len(mixed_step_log_probs[i]) == expected_len

                # For prefill, the log probs are for tokens[1:] + new_token
                prompt_tokens = data["tokens"][1:].tolist()
                new_sampled_token = mixed_step_new_tokens[i].item()

                for j in range(expected_len - 1):
                    # For prompt tokens
                    assert (
                        mixed_step_log_probs[i][j]
                        == expected_mixed_step_log_probs[
                            current_global_token_offset + j, prompt_tokens[j]
                        ].item()
                    )

                # For the newly sampled token
                assert_sampled_log_prob(
                    mixed_step_log_probs[i][expected_len - 1],
                    expected_mixed_step_log_probs,
                    mixed_step_logits,
                    current_global_token_offset + expected_len - 1,
                    new_sampled_token,
                    data["sampling"],
                )

                current_global_token_offset += expected_len

            else:
                # These are existing requests, now in decode phase
                expected_len = 1
                assert len(mixed_step_log_probs[i]) == expected_len

                # For decode, the log prob is for the single new token
                new_sampled_token = mixed_step_new_tokens[i].item()
                assert_sampled_log_prob(
                    mixed_step_log_probs[i][0],
                    expected_mixed_step_log_probs,
                    mixed_step_logits,
                    current_global_token_offset,
                    new_sampled_token,
                    data["sampling"],
                )

                current_global_token_offset += expected_len

    @pytest.mark.internal
    @rounder_override(64)
    def test_pipeline_parallel_uneven_layers(self):
        """
        Test that DynamicInferenceContext synchronizes cache capacities across
        pipeline stages when they have unequal layer counts.
        """
        pp_size = 2
        self._setup_model_parallel_group(tensor_parallel_size=1, pipeline_parallel_size=pp_size)

        rank = parallel_state.get_pipeline_model_parallel_rank()

        mamba_conv_states_shape = (544, 4)
        mamba_ssm_states_shape = (8, 64, 16)
        params_dtype = torch.float32

        if rank == 0:
            mamba_inference_state_config = MambaInferenceStateConfig(
                [Symbols.MAMBA] + [Symbols.ATTENTION] * 4,
                mamba_conv_states_shape,
                mamba_ssm_states_shape,
                params_dtype,
                params_dtype,
            )
        else:
            mamba_inference_state_config = MambaInferenceStateConfig(
                [Symbols.MAMBA] * 4 + [Symbols.ATTENTION],
                mamba_conv_states_shape,
                mamba_ssm_states_shape,
                params_dtype,
                params_dtype,
            )

        context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=10,
                kv_channels=64,
                num_attention_heads=8,
                pipeline_model_parallel_size=pp_size,
                tensor_model_parallel_size=1,
                pipeline_dtype=params_dtype,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=128,
                buffer_size_gb=0.1,
                block_size_tokens=16,
                max_tokens=1024,
                unified_memory_level=0,
                enable_prefix_caching=True,
                prefix_caching_mamba_gb=0.05,
                mamba_inference_state_config=mamba_inference_state_config,
            ),
        )

        # Collect cache capacities on each rank (CUDA needed for NCCL all_gather).
        local_capacities = torch.tensor(
            [context.kv_block_allocator.pool_size, context.mamba_slot_allocator.max_slots],
            device='cuda',
            dtype=torch.long,
        )
        gathered_capacities = [torch.zeros_like(local_capacities) for _ in range(pp_size)]
        torch.distributed.all_gather(
            gathered_capacities,
            local_capacities,
            group=parallel_state.get_pipeline_model_parallel_group(),
        )
        all_capacities = [tuple(t.tolist()) for t in gathered_capacities]

        # Both allocators must remain mirrored across pipeline stages.
        unique_capacities = set(all_capacities)
        assert (
            len(unique_capacities) == 1
        ), f"Cache capacities were not synchronized across ranks. Gathered: {all_capacities}"

        self._restore_model_parallel()

    @pytest.mark.internal
    def test_mamba_cache_error_identifies_limiting_pipeline_stage(self):
        context = object.__new__(DynamicInferenceContext)
        context.mamba_conv_states_shape = (1,)
        context.mamba_ssm_states_shape = (1,)
        context.mamba_conv_states_dtype = torch.float32
        context.mamba_ssm_states_dtype = torch.float32
        context.num_mamba_layers = 1
        context.max_mamba_intermediate_states_per_step = 1
        context.pipeline_parallel_group = object()

        def reduce_to_remote_capacity(tensor, **_kwargs):
            tensor.fill_(0)

        get_pg_size = "megatron.core.inference.contexts.dynamic_context.get_pg_size"
        with (
            mock.patch(get_pg_size, return_value=2),
            mock.patch.object(
                torch.distributed, "all_reduce", side_effect=reduce_to_remote_capacity
            ),
            pytest.raises(ValueError, match="another stage has room for fewer than one") as error,
        ):
            context._allocate_mamba_cache(32 / 1024**3)

        assert "room for 3 durable slots on this pipeline stage" in str(error.value)

    def _get_context_with_attention_only_stage(self, **inference_config_kwargs):
        """Build a PP=2 context for layout ``M*|**``; stage 1 holds no recurrent layer."""
        params_dtype = torch.float32
        if parallel_state.get_pipeline_model_parallel_rank() == 0:
            mamba_inference_state_config = MambaInferenceStateConfig(
                [Symbols.MAMBA, Symbols.ATTENTION],
                (544, 4),
                (8, 64, 16),
                params_dtype,
                params_dtype,
            )
        else:
            mamba_inference_state_config = None
        return DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=4,
                kv_channels=64,
                num_attention_heads=8,
                pipeline_model_parallel_size=2,
                tensor_model_parallel_size=1,
                pipeline_dtype=params_dtype,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=128,
                buffer_size_gb=0.1,
                block_size_tokens=16,
                max_tokens=1024,
                unified_memory_level=0,
                mamba_inference_state_config=mamba_inference_state_config,
                **inference_config_kwargs,
            ),
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_mamba_prefix_cache_rejects_pipeline_stage_without_recurrent_layers(self):
        """Every stage raises when a Mamba cache budget meets a stage without recurrent layers.

        The recurrent stage would otherwise wait alone in the Mamba cache-capacity
        collective, and the stages would skip different prompt tokens.
        """
        self._setup_model_parallel_group(tensor_parallel_size=1, pipeline_parallel_size=2)
        try:
            with pytest.raises(ValueError, match="every pipeline stage of a hybrid model"):
                self._get_context_with_attention_only_stage(
                    enable_prefix_caching=True, prefix_caching_mamba_gb=0.05
                )
        finally:
            self._restore_model_parallel()

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("enable_prefix_caching", [False, True])
    def test_pipeline_stage_without_recurrent_layers_initializes(self, enable_prefix_caching):
        """A stage without recurrent layers initializes without a Mamba cache budget.

        Every stage learns that the pipeline holds recurrent layers, so memory-only prefix
        caching skips the same (zero) prompt tokens on every stage.
        """
        self._setup_model_parallel_group(tensor_parallel_size=1, pipeline_parallel_size=2)
        try:
            context = self._get_context_with_attention_only_stage(
                enable_prefix_caching=enable_prefix_caching
            )
            rank = parallel_state.get_pipeline_model_parallel_rank()
            assert context.is_hybrid_model is (rank == 0)
            assert context.pipeline_has_recurrent_layers
            assert context.mamba_slot_allocator is None

            pool_size = torch.tensor(
                [context.kv_block_allocator.pool_size], device="cuda", dtype=torch.long
            )
            gathered = [torch.zeros_like(pool_size) for _ in range(2)]
            torch.distributed.all_gather(
                gathered, pool_size, group=parallel_state.get_pipeline_model_parallel_group()
            )
            assert len({t.item() for t in gathered}) == 1
        finally:
            self._restore_model_parallel()

    @pytest.mark.internal
    @rounder_override(64)
    def test_uneven_decoder_pp_layer_map_matches_get_num_layers_to_build(self):
        """Uneven PP (num_layers_in_first/last): KV layer_map length matches this rank's layer count.

        Using ``num_layers // pipeline_model_parallel_size`` for the identity ``layer_map`` would
        mis-size KV bookkeeping for non-uniform pipeline splits and can surface as ``KeyError`` in
        ``append_key_value_cache``. ``DynamicInferenceContext`` must match
        ``get_num_layers_to_build`` for the current PP rank.
        """
        pp_size = 2
        self._setup_model_parallel_group(tensor_parallel_size=1, pipeline_parallel_size=pp_size)
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()

        num_layers = 10
        num_first = 4
        num_last = 6
        assert (
            num_first + num_last == num_layers
        ), "PP=2 with both ends set: all layers must live on first+last stages (no middle ranks)."

        model_config = TransformerConfig(
            params_dtype=torch.float32,
            num_layers=num_layers,
            kv_channels=64,
            num_attention_heads=8,
            pipeline_model_parallel_size=pp_size,
            tensor_model_parallel_size=1,
            pipeline_dtype=torch.float32,
            num_layers_in_first_pipeline_stage=num_first,
            num_layers_in_last_pipeline_stage=num_last,
        )

        expected_local = num_first if pp_rank == 0 else num_last
        wrong_uniform = num_layers // pp_size  # 5 on each rank; true counts are 4 and 6

        assert get_num_layers_to_build(model_config) == expected_local
        assert wrong_uniform != expected_local

        context = DynamicInferenceContext(
            model_config=model_config,
            inference_config=InferenceConfig(
                max_sequence_length=128,
                buffer_size_gb=0.1,
                block_size_tokens=16,
                max_tokens=1024,
                unified_memory_level=0,
            ),
        )

        assert context.num_attention_layers == expected_local
        assert len(context.layer_map) == expected_local
        assert context.layer_map == {i: i for i in range(expected_local)}

        self._restore_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize("ratio", [0.2, 0.4, 0.6, 0.8])
    @rounder_override(64)
    def test_mamba_memory_ratio_allocation(self, ratio):
        """
        Test that max_requests and block counts are partitioned correctly by mamba_memory_ratio.
        """

        buffer_gb = 0.05
        paused_gb = 0.01
        block_size = 256
        num_attention_heads = 8
        kv_channels = 64
        params_dtype = torch.float32

        layer_type_list = [Symbols.MAMBA, Symbols.ATTENTION]
        mamba_conv_states_shape = (544, 4)
        mamba_ssm_states_shape = (8, 64, 16)
        mamba_config = MambaInferenceStateConfig(
            layer_type_list,
            mamba_conv_states_shape,
            mamba_ssm_states_shape,
            params_dtype,
            params_dtype,
        )

        context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=2,  # 1 Attn, 1 Mamba
                kv_channels=kv_channels,
                num_attention_heads=num_attention_heads,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=512,
                buffer_size_gb=buffer_gb,
                paused_buffer_size_gb=paused_gb,
                block_size_tokens=block_size,
                max_tokens=2048,
                mamba_inference_state_config=mamba_config,
                mamba_memory_ratio=ratio,
                unified_memory_level=0,
            ),
        )

        dtype_size = torch.tensor([], dtype=params_dtype).element_size()

        mamba_mem_per_req = math.prod(mamba_conv_states_shape) + math.prod(mamba_ssm_states_shape)
        mamba_mem_per_req *= dtype_size

        kv_buffer_bytes = int(buffer_gb * 1024**3)
        kv_paused_bytes = int(paused_gb * 1024**3)
        total_mem_bytes = kv_buffer_bytes + kv_paused_bytes
        expected_mamba_mem = total_mem_bytes * ratio
        expected_mamba_max_reqs = int(expected_mamba_mem // mamba_mem_per_req)

        # KV block calculation with buffer size reduced by Mamba memory ratio
        kv_buffer_bytes = int(kv_buffer_bytes * (1.0 - ratio))
        kv_paused_bytes = int(kv_paused_bytes * (1.0 - ratio))

        kv_block_size_bytes = dtype_size * 2 * 1 * block_size * num_attention_heads * kv_channels

        expected_active_blocks = kv_buffer_bytes // kv_block_size_bytes
        expected_paused_blocks = kv_paused_bytes // kv_block_size_bytes
        expected_total_blocks = expected_active_blocks + expected_paused_blocks

        # Check that block allocator received the reduced block counts
        assert context.kv_block_allocator.pool_size == expected_active_blocks
        assert context.kv_block_allocator.paused_limit == expected_paused_blocks

        # max_requests should be limited by the Mamba calculation if mamba_max_requests is smaller
        # or the block count - 1 if that is smaller
        expected_limit = min(expected_total_blocks - 1, expected_mamba_max_reqs)

        # Apply rounding (REQUEST_ROUNDER = 64 in this test)
        expected_max_requests = (expected_limit // 64) * 64

        assert context.max_requests == expected_max_requests
        assert context.is_hybrid_model is True

    @pytest.mark.internal
    @rounder_override(1)
    @pytest.mark.parametrize("max_requests", [1, 4, 64])
    def test_hybrid_max_requests_auto_derives_mamba_split(self, max_requests):
        """
        When max_requests is set on a hybrid model without mamba_memory_ratio,
        mamba memory should be allocated for exactly max_requests slots, with
        the remaining memory going to KV cache blocks.
        """

        buffer_gb = 0.05
        paused_gb = 0.01
        block_size = 256
        num_attention_heads = 8
        kv_channels = 64
        params_dtype = torch.float32

        layer_type_list = [Symbols.MAMBA, Symbols.ATTENTION]
        mamba_conv_states_shape = (544, 4)
        mamba_ssm_states_shape = (8, 64, 16)
        mamba_config = MambaInferenceStateConfig(
            layer_type_list,
            mamba_conv_states_shape,
            mamba_ssm_states_shape,
            params_dtype,
            params_dtype,
        )

        context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=2,
                kv_channels=kv_channels,
                num_attention_heads=num_attention_heads,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=512,
                buffer_size_gb=buffer_gb,
                paused_buffer_size_gb=paused_gb,
                block_size_tokens=block_size,
                max_tokens=2048,
                mamba_inference_state_config=mamba_config,
                max_requests=max_requests,
                unified_memory_level=0,
            ),
        )

        dtype_size = torch.tensor([], dtype=params_dtype).element_size()

        mamba_mem_per_req = math.prod(mamba_conv_states_shape) + math.prod(mamba_ssm_states_shape)
        mamba_mem_per_req *= dtype_size

        kv_buffer_bytes = int(buffer_gb * 1024**3)
        kv_paused_bytes = int(paused_gb * 1024**3)
        total_mem_bytes = kv_buffer_bytes + kv_paused_bytes

        # Auto-derived ratio from max_requests.
        mamba_memory_needed = max_requests * mamba_mem_per_req
        ratio = mamba_memory_needed / total_mem_bytes

        kv_buffer_bytes = int(kv_buffer_bytes * (1.0 - ratio))
        kv_paused_bytes = int(kv_paused_bytes * (1.0 - ratio))

        kv_block_size_bytes = dtype_size * 2 * 1 * block_size * num_attention_heads * kv_channels
        expected_active_blocks = kv_buffer_bytes // kv_block_size_bytes

        assert context.kv_block_allocator.pool_size == expected_active_blocks
        assert context.max_requests == max_requests

        # With max_requests=1, more memory goes to KV blocks than with max_requests=64.
        # Verify we get more blocks with fewer requests.
        if max_requests == 1:
            context_many = DynamicInferenceContext(
                model_config=TransformerConfig(
                    params_dtype=params_dtype,
                    num_layers=2,
                    kv_channels=kv_channels,
                    num_attention_heads=num_attention_heads,
                ),
                inference_config=InferenceConfig(
                    max_sequence_length=512,
                    buffer_size_gb=buffer_gb,
                    paused_buffer_size_gb=paused_gb,
                    block_size_tokens=block_size,
                    max_tokens=2048,
                    mamba_inference_state_config=mamba_config,
                    max_requests=64,
                    unified_memory_level=0,
                ),
            )
            assert context.kv_block_allocator.pool_size > context_many.kv_block_allocator.pool_size

    @pytest.mark.internal
    @rounder_override(64)
    def test_max_requests_less_than_tp_size(self):
        tp_size = 2
        self._setup_model_parallel_group(tensor_parallel_size=tp_size, pipeline_parallel_size=1)

        model_config = TransformerConfig(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=8,
            tensor_model_parallel_size=tp_size,
        )

        inference_config = InferenceConfig(
            max_sequence_length=512, buffer_size_gb=0.1, block_size_tokens=128, max_requests=1
        )

        with pytest.raises(AssertionError):
            DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        self._restore_model_parallel()

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    @pytest.mark.parametrize("num_cuda_graphs", [-1, 16, 32])
    @pytest.mark.parametrize("num_speculative_tokens", [0, 3])
    def test_add_dummy_requests_for_expert_parallel_step_matches_slow_path(
        self, is_hybrid_model: bool, num_cuda_graphs: int, num_speculative_tokens: int
    ):
        """The fast path (add_dummy_requests_for_expert_parallel_step) must leave
        the same observable state as the slow path
        (add_dummy_requests_for_cudagraph_capture(min(cuda_graph_dims))).
        """

        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=is_hybrid_model,
            layer_type_list=(
                [Symbols.MAMBA, Symbols.ATTENTION, Symbols.MLP, Symbols.ATTENTION]
                if is_hybrid_model
                else None
            ),
            num_cuda_graphs=num_cuda_graphs,
            num_speculative_tokens=num_speculative_tokens,
        )

        # The fast path is decode-only by construction, so pick the smallest decode-only batch_dim.
        # With the geometric grid for mixed cudagraphs, the global min may now be a P=1 mixed shape
        # when num_speculative_tokens > 0 makes decode-only token_count > 1)
        smallest = min(
            batchdim
            for batchdim in ctx.cuda_graph_batch_dimensions_list
            if batchdim.prefill_req_count == 0
        )
        N = smallest.decode_req_count
        T = smallest.token_count  # N * (num_speculative_tokens + 1)

        # --- slow path (reference) ---
        ctx.add_dummy_requests_for_cudagraph_capture(smallest)

        slow_total_request_count = ctx.total_request_count
        slow_active_token_count = ctx.active_token_count
        slow_num_prefill_requests = ctx.num_prefill_requests
        slow_request_query_lengths = ctx.request_query_lengths[:N].clone()
        slow_request_kv_length_offsets = ctx.request_kv_length_offsets[:N].clone()
        slow_request_to_kv_block_ids_col0 = ctx.request_to_kv_block_ids[:N, 0].clone()
        slow_token_to_block_idx = ctx.token_to_block_idx[:T].clone()
        slow_token_to_local_pos = ctx.token_to_local_position_within_kv_block[:T].clone()
        if is_hybrid_model:
            slow_token_to_request_idx = ctx.token_to_request_idx[:T].clone()
            slow_mamba = ctx.mamba_metadata.request_to_mamba_state_idx[:N].clone()

        # --- reset and run fast path ---
        ctx.reset()
        ctx.add_dummy_requests_for_expert_parallel_step(smallest)

        # 1. Scalar counts
        assert ctx.total_request_count == slow_total_request_count
        assert ctx.active_token_count == slow_active_token_count
        assert ctx.num_prefill_requests == slow_num_prefill_requests

        # 2. Per-request MHA state
        assert torch.equal(ctx.request_query_lengths[:N], slow_request_query_lengths)
        assert torch.equal(ctx.request_kv_length_offsets[:N], slow_request_kv_length_offsets)
        assert torch.equal(ctx.request_to_kv_block_ids[:N, 0], slow_request_to_kv_block_ids_col0)

        # 3. Token-level state
        dummy_block_idx = ctx.kv_block_allocator.dummy_block_idx
        assert torch.all(ctx.token_to_block_idx[:T] == dummy_block_idx)
        assert torch.equal(ctx.token_to_block_idx[:T], slow_token_to_block_idx)
        assert torch.equal(ctx.token_to_local_position_within_kv_block[:T], slow_token_to_local_pos)

        if is_hybrid_model:
            # 4. token_to_request_idx
            assert torch.equal(ctx.token_to_request_idx[:T], slow_token_to_request_idx)

            # 5. Mamba state slots allocated (indices may differ, but must be valid and unique)
            fast_mamba = ctx.mamba_metadata.request_to_mamba_state_idx[:N]
            assert (fast_mamba >= 0).all(), "fast path should allocate valid mamba slots"
            assert (slow_mamba >= 0).all(), "slow path should allocate valid mamba slots"
            assert fast_mamba.unique().numel() == N, "fast path mamba slots must be unique"

    def _get_hybrid_ep_context(self, **overrides):
        args = dict(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=512,
            buffer_size_gb=0.03,
            block_size_tokens=128,
            max_tokens=None,
            is_hybrid_model=True,
            layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION, Symbols.MLP, Symbols.ATTENTION],
            expert_model_parallel_size=2,
        )
        args.update(overrides)
        return self._get_dynamic_context(**args)

    @pytest.mark.internal
    @rounder_override(64)
    def test_hybrid_ep_dummy_uses_reserved_state_when_request_slots_are_retained(self):
        baseline = self._get_hybrid_ep_context(num_cuda_graphs=16)
        ctx = self._get_hybrid_ep_context(
            num_cuda_graphs=16, reserve_recurrent_state_dummy_slot=True
        )
        assert ctx.kv_block_allocator.pool_size == baseline.kv_block_allocator.pool_size
        assert ctx.max_requests == baseline.max_requests
        metadata = ctx.mamba_metadata
        retained_slots = metadata.batch_allocate_slots(ctx.max_requests)
        assert retained_slots is not None
        assert metadata.mamba_state_free_slot_count == 0

        ctx.initialize_attention_state(
            is_expert_parallel_dummy_cuda_graph_step=True, transfer_bookkeeping_to_gpu=False
        )

        assert torch.all(metadata.request_to_mamba_state_idx == -1)
        assert ctx._cpu_mamba_batch_indices_decode[0] == metadata.dummy_state_idx
        ctx.reset()
        assert metadata.mamba_state_free_slot_count == 0

    @pytest.mark.internal
    @rounder_override(64)
    @pytest.mark.parametrize(
        "expert_model_parallel_size, expert_tensor_parallel_size, expected",
        [(1, 1, False), (2, 1, True), (1, 2, True)],
    )
    def test_hybrid_dummy_slot_reserved_when_tp_ep_group_has_peers(
        self, expert_model_parallel_size, expert_tensor_parallel_size, expected
    ):
        # The work consensus runs over the tp_ep group (ETP x EP), so TP > 1 with EP = 1
        # can also run a dummy forward and needs the reserved recurrent-state slot.
        ctx = self._get_hybrid_ep_context(
            num_cuda_graphs=16,
            expert_model_parallel_size=expert_model_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
            reserve_recurrent_state_dummy_slot=True,
        )
        assert ctx.reserve_recurrent_state_dummy_slot is expected

    @pytest.mark.internal
    @rounder_override(1)
    def test_hybrid_ep_dummy_requires_positive_request_capacity(self):
        with pytest.raises(ValueError, match="leaves no request capacity"):
            self._get_hybrid_ep_context(
                reserve_recurrent_state_dummy_slot=True, mamba_memory_ratio=1e-12
            )

    @pytest.mark.internal
    @rounder_override(64)
    def test_hybrid_ep_dummy_fails_cleanly_without_a_free_state_slot(self):
        ctx = self._get_hybrid_ep_context(num_cuda_graphs=16)
        metadata = ctx.mamba_metadata
        assert metadata.batch_allocate_slots(ctx.max_requests) is not None
        dummy_dimensions = InferenceBatchDimensions(
            token_count=ctx.num_speculative_tokens + 1, prefill_req_count=0, decode_req_count=1
        )

        with pytest.raises(AssertionError, match="No free recurrent-state slots"):
            ctx.add_dummy_requests_for_expert_parallel_step(dummy_dimensions)

    @pytest.mark.internal
    def test_gqa_high_tp_partition_heads(self):
        """Tests that TP > GQA results in 1 attention head per partition."""
        tp_size = 8
        if Utils.world_size < tp_size:
            pytest.skip(f"requires {tp_size} ranks, got {Utils.world_size}")
        self._setup_model_parallel_group(tensor_parallel_size=tp_size, pipeline_parallel_size=1)

        model_config = TransformerConfig(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=64,
            num_attention_heads=16,
            num_query_groups=2,  # GQA = 2
            tensor_model_parallel_size=tp_size,
        )

        # max_requests must be divisible by TP size (8) and REQUEST_ROUNDER
        inference_config = InferenceConfig(
            max_sequence_length=512, buffer_size_gb=0.1, block_size_tokens=128, max_requests=8
        )

        dynamic_context = DynamicInferenceContext(
            model_config=model_config, inference_config=inference_config
        )

        # With TP=8 and GQA=2, num_attention_heads_per_partition should be clamped to 1
        assert dynamic_context.num_attention_heads_per_partition == 1

        self._restore_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize("num_moe_experts", [None, 4])
    def test_nvls_dispatcher_buffers_only_for_moe_models(self, num_moe_experts):
        """At TP > 1 only a model with MoE layers sets up the NVLS dispatcher.

        For a dense model the tp_ep group is the TP group, and the dispatcher buffers would
        need a symmetric-memory rendezvous over it that no layer ever uses.
        """
        tp_size = 2
        if Utils.world_size < tp_size:
            pytest.skip(f"requires {tp_size} ranks, got {Utils.world_size}")
        self._setup_model_parallel_group(tensor_parallel_size=tp_size, pipeline_parallel_size=1)
        try:
            model_config = TransformerConfig(
                params_dtype=torch.bfloat16,
                num_layers=2,
                kv_channels=64,
                num_attention_heads=8,
                tensor_model_parallel_size=tp_size,
                num_moe_experts=num_moe_experts,
                moe_token_dispatcher_type="alltoall",
                # Expert TP defaults to TP, which MoE supports only without linear biases.
                add_bias_linear=False,
            )
            assert model_config.inference_moe_token_dispatcher_type == "nvls"
            inference_config = InferenceConfig(
                max_sequence_length=512, buffer_size_gb=0.1, block_size_tokens=128, max_requests=8
            )
            with (
                mock.patch.object(NVLSAllGatherVDispatcher, "allocate_buffers") as allocate,
                mock.patch.object(SymmetricMemoryManager, "get_buffer") as get_symm_buffer,
                mock.patch.object(InferenceAllGatherDispatcherBase, "_valid_tokens_tensor", None),
            ):
                context = DynamicInferenceContext(
                    model_config=model_config, inference_config=inference_config
                )
                # The fused MoE kernels read this scalar even without dispatcher buffers.
                assert InferenceAllGatherDispatcherBase._valid_tokens() is not None

            if num_moe_experts is None:
                assert not context._nvls_dispatcher
                allocate.assert_not_called()
                get_symm_buffer.assert_not_called()
            else:
                assert context._nvls_dispatcher
                allocate.assert_called_once()
                assert allocate.call_args.kwargs["tp_ep_group"].size() == tp_size
        finally:
            self._restore_model_parallel()

    @pytest.mark.internal
    @rounder_override(64)
    def test_chunked_prefill_state_preserved_across_decode_completions(self):
        """
        Tests that when a chunked prefill request is hidden, and active decode requests
        finish (causing the context boundary to shrink), the hidden chunked request
        is safely pulled to the new boundary so it doesn't lose its KV blocks or Mamba slot.
        """

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.03,
            block_size_tokens=4,
            max_tokens=None,
            is_hybrid_model=True,
            layer_type_list=[Symbols.MAMBA, Symbols.ATTENTION],
            enable_chunked_prefill=True,
        )

        # Add 2 normal decode requests
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=10,
                prompt_tokens=torch.arange(0, 2, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=10),
            )
        )
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=11,
                prompt_tokens=torch.arange(0, 2, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=10),
            )
        )

        # Add Chunk 1 of the chunked prefill request
        req_999 = DynamicInferenceRequest(
            request_id=999,
            prompt_tokens=torch.arange(0, 8, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
        )
        dynamic_context.add_request(req_999, prefill_chunk_length=4)
        dynamic_context.chunked_prefill_request_id = 999

        # Capture the allocated state at index 2
        mamba_slot_before = dynamic_context.mamba_metadata.request_to_mamba_state_idx[2].item()
        kv_block_before = dynamic_context.request_to_kv_block_ids[2, 0].item()

        assert mamba_slot_before != -1
        assert kv_block_before != -1

        # Step 1: Forward pass for all 3 requests
        active_requests_mask = torch.tensor([1, 1, 1], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([100, 101, 102], dtype=torch.int32, device='cpu')
        dynamic_context.update_requests(active_requests_mask, new_tokens)

        # At this point, req 999 is hidden at index 2. total_request_count is 2 (req 10, 11).
        assert dynamic_context.total_request_count == 2
        assert dynamic_context.request_ids[2].item() == 999

        # Step 2: Forward pass where req 10 finishes, req 11 continues. Req 999 is NOT scheduled.
        active_requests_mask = torch.tensor([0, 1], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([103, 104], dtype=torch.int32, device='cpu')
        dynamic_context.update_requests(active_requests_mask, new_tokens)

        # At this point, req 10 is evicted. Req 11 shifts to index 0. total_request_count becomes 1.
        # Req 999 should be pulled from index 2 down to index 1 (the new boundary).
        assert dynamic_context.total_request_count == 1
        assert dynamic_context.request_ids[0].item() == 11

        # Verify that the chunked request was correctly pulled to the boundary (index 1)
        assert dynamic_context.request_ids[1].item() == 999
        assert (
            dynamic_context.mamba_metadata.request_to_mamba_state_idx[1].item() == mamba_slot_before
        )
        assert dynamic_context.request_to_kv_block_ids[1, 0].item() == kv_block_before

        # Ensure the old index 2 was properly swapped during the pull
        assert dynamic_context.request_ids[2].item() == 11
        assert dynamic_context.mamba_metadata.request_to_mamba_state_idx[2].item() == -1
        assert dynamic_context.request_to_kv_block_ids[2, 0].item() == -1

        # Step 3: Add the next chunk. It should sit exactly at the boundary (index 1) and inherit the state.
        req_999.finished_chunk_token_count = 4
        dynamic_context.add_request(req_999, prefill_chunk_length=4)

        # Verify state at index 1 is active and its previous Mamba slot and KV blocks were inherited
        assert dynamic_context.total_request_count == 2
        assert dynamic_context.request_ids[1].item() == 999
        assert (
            dynamic_context.mamba_metadata.request_to_mamba_state_idx[1].item() == mamba_slot_before
        )
        assert dynamic_context.request_to_kv_block_ids[1, 0].item() == kv_block_before

    @pytest.mark.internal
    @rounder_override(4)
    def test_chunked_prefill_all_active_requests_finish_while_hidden(self):
        """
        Tests that update_requests does not crash when ALL active decode requests
        finish while a chunked prefill request is hidden (not scheduled this step).

        This exercises the scenario where:
        1. A chunked prefill completes a chunk and is hidden at total_request_count
        2. The next chunk is not scheduled (e.g., no token budget)
        3. All remaining active decode requests finish in the same step
        4. active_request_count becomes 0 — the code must not assert-fail
        """

        dynamic_context = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.03,
            block_size_tokens=4,
            max_tokens=None,
            enable_chunked_prefill=True,
            max_requests=16,
        )

        # Add 2 normal decode requests
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=10,
                prompt_tokens=torch.arange(0, 2, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=10),
            )
        )
        dynamic_context.add_request(
            DynamicInferenceRequest(
                request_id=11,
                prompt_tokens=torch.arange(0, 2, device='cpu'),
                sampling_params=SamplingParams(num_tokens_to_generate=10),
            )
        )

        # Add Chunk 1 of a chunked prefill request
        req_999 = DynamicInferenceRequest(
            request_id=999,
            prompt_tokens=torch.arange(0, 8, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
        )
        dynamic_context.add_request(req_999, prefill_chunk_length=4)
        dynamic_context.chunked_prefill_request_id = 999

        kv_block_before = dynamic_context.request_to_kv_block_ids[2, 0].item()
        assert kv_block_before != -1

        # Step 1: All 3 requests are active, process forward pass
        active_requests_mask = torch.tensor([1, 1, 1], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([100, 101, 102], dtype=torch.int32, device='cpu')
        dynamic_context.update_requests(active_requests_mask, new_tokens)

        # Chunked prefill is now hidden at position 2, total_request_count = 2
        assert dynamic_context.total_request_count == 2
        assert dynamic_context.request_ids[2].item() == 999

        # Step 2: Both decode requests finish, chunked prefill NOT scheduled this step.
        # This must NOT crash even though active_request_count becomes 0.
        active_requests_mask = torch.tensor([0, 0], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([103, 104], dtype=torch.int32, device='cpu')
        dynamic_context.update_requests(active_requests_mask, new_tokens)

        # total_request_count should be 0 (both finished, chunked prefill hidden)
        assert dynamic_context.total_request_count == 0
        assert dynamic_context.active_token_count == 0

        # The hidden chunked prefill should be pulled to position 0 (the new boundary)
        assert dynamic_context.request_ids[0].item() == 999
        assert dynamic_context.request_to_kv_block_ids[0, 0].item() == kv_block_before

        # Verify we can still add the next chunk at position 0
        req_999.finished_chunk_token_count = 4
        dynamic_context.add_request(req_999, prefill_chunk_length=4)

        assert dynamic_context.total_request_count == 1
        assert dynamic_context.request_ids[0].item() == 999
        assert dynamic_context.request_to_kv_block_ids[0, 0].item() == kv_block_before

    @pytest.mark.internal
    @rounder_override(64)
    def test_update_requests_speculative(self):
        """Test update_requests correctly interleaves sampled and speculative tokens."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=256,
            num_speculative_tokens=2,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        # Setup 2 active decode requests
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.active_token_count = 2
        ctx.request_ids[:2] = torch.tensor([10, 11])
        ctx.request_query_lengths[:2] = 1
        ctx.request_kv_length_offsets[:2] = torch.tensor([5, 8])
        ctx.request_last_kv_block_offset[:2] = torch.tensor([5, 8])
        ctx.request_to_kv_block_ids[:2, 0] = torch.tensor([0, 1])
        ctx.request_last_kv_block_id[:2] = torch.tensor([0, 1])

        active_requests_mask = torch.tensor([1, 1], device='cpu')
        new_tokens = torch.tensor([99, 100], device='cpu')  # Sampled tokens
        new_speculative_tokens = torch.tensor(
            [[991, 1001], [992, 1002]], device='cpu'
        )  # Spec tokens

        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # Each request generates 1 (sampled) + 2 (speculative) = 3 tokens.
        assert ctx.active_token_count == 6
        assert torch.equal(
            ctx.request_query_lengths[:2], torch.tensor([3, 3], dtype=torch.int32, device='cpu')
        )
        assert torch.equal(
            ctx.request_kv_length_offsets[:2], torch.tensor([6, 9], dtype=torch.int32, device='cpu')
        )

        # Check interleaving: [sampled_1, spec1_1, spec2_1, sampled_2, spec1_2, spec2_2]
        expected_tokens = torch.tensor([99, 991, 992, 100, 1001, 1002], device='cpu')
        assert torch.equal(ctx.token_to_input_ids[:6], expected_tokens)

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_boundary_crossing(self):
        """Test token block assignment when speculative tokens cross a KV block boundary."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=1024,
            buffer_size_gb=0.1,
            block_size_tokens=256,  # FA2-compatible block size to force boundary crossing
            num_speculative_tokens=2,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        # Setup 1 active decode request
        ctx.total_request_count = 1
        ctx.paused_request_count = 0
        ctx.active_token_count = 1

        ctx.request_ids[0] = 10
        ctx.request_query_lengths[0] = 1
        ctx.request_kv_block_counts[0] = 1

        # Length is 254, meaning existing tokens are at indices 0..253.
        # The last inserted token was at offset 253.
        # Adding 3 tokens places them at offsets 254, 255, and 256 (crosses block size of 256).
        ctx.request_kv_length_offsets[0] = 254
        ctx.request_last_kv_block_offset[0] = 253

        # Allocate one initial block manually
        blocks = ctx.kv_block_allocator.allocate_memory_blocks(1)
        first_block = blocks[0]
        ctx.request_to_kv_block_ids[0, 0] = first_block
        ctx.request_last_kv_block_id[0] = first_block

        active_requests_mask = torch.tensor([1], device='cpu')
        new_tokens = torch.tensor([50], device='cpu')
        new_speculative_tokens = torch.tensor([[51], [52]], device='cpu')

        # Run update_requests natively. It will automatically:
        # 1. Detect the boundary crossing and pause the request.
        # 2. Clone the prev_last_block_ids internally.
        # 3. Resume the request, allocating the new block.
        # 4. Map the 3 new tokens across the boundary.
        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # Verify a new block was natively allocated by the resume logic
        assert ctx.request_kv_block_counts[0] == 2
        second_block = ctx.request_to_kv_block_ids[0, 1]
        assert second_block != -1
        assert second_block != first_block

        # Expected token mapping for the 3 generated tokens (sampled, spec1, spec2)
        # Token 0 (offset 2) -> first_block
        # Token 1 (offset 3) -> first_block
        # Token 2 (offset 4) -> second_block
        expected_blocks = torch.tensor(
            [first_block, first_block, second_block], dtype=torch.int, device='cpu'
        )

        assert torch.equal(ctx.token_to_block_idx[:3], expected_blocks)

    @pytest.mark.internal
    @rounder_override(64)
    def test_paused_speculative_tokens_tracking(self):
        """
        Test that speculative tokens are correctly saved and concatenated
        when requests are temporarily paused.
        """

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=1024,
            buffer_size_gb=0.1,
            block_size_tokens=256,
            num_speculative_tokens=2,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        # Setup 2 active requests. Request 0 is about to overflow its block.
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.active_token_count = 2
        ctx.request_ids[:2] = torch.tensor([10, 11])
        ctx.request_query_lengths[:2] = 1

        # Request 0 is at offset 254. Adding 1 sampled + 2 spec = 3 tokens will push it to 257,
        # which is >= block_size_tokens (256). It will require a new block.
        # Request 1 is at offset 5. It will not require a new block.
        ctx.request_kv_length_offsets[:2] = torch.tensor([254, 5])
        ctx.request_last_kv_block_offset[:2] = torch.tensor([254, 5])
        ctx.request_kv_block_counts[:2] = 1

        # Allocate blocks
        blocks = ctx.kv_block_allocator.allocate_memory_blocks(2)
        ctx.request_to_kv_block_ids[0, 0] = blocks[0]
        ctx.request_to_kv_block_ids[1, 0] = blocks[1]
        ctx.request_last_kv_block_id[:2] = blocks

        # Force the allocator to have no free blocks.
        # This guarantees request 0 stays paused and cannot immediately resume.
        ctx.kv_block_allocator.pool_avail = 0
        ctx.kv_block_allocator.paused_limit = 100  # Ensure it doesn't get completely evicted either

        active_requests_mask = torch.tensor([1, 1], device='cpu')
        new_tokens = torch.tensor([99, 100], device='cpu')  # Sampled
        new_speculative_tokens = torch.tensor(
            [[991, 1001], [992, 1002]], device='cpu'
        )  # Speculative

        # In update_requests, request 0 will be paused to allocate a new block.
        # Since raw block availability is 0, it will stay paused and cache its tokens.
        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # Verify paused state was populated correctly
        assert ctx.paused_tokens is not None
        assert ctx.paused_speculative_tokens is not None

        # Request 0 was the one paused, so its tokens should be shifted to
        # index 0 of the paused tensors.
        assert ctx.paused_request_count == 1
        assert ctx.total_request_count == 2

        assert ctx.paused_tokens[0].item() == 99
        assert torch.equal(
            ctx.paused_speculative_tokens[:, 0], torch.tensor([991, 992], device='cpu')
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_tokens_less_than_block_size_assert(self):

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=256,
            num_speculative_tokens=256,
            unified_memory_level=0,
        )
        with pytest.raises(
            AssertionError, match="num_speculative_tokens.*must be < block_size_tokens"
        ):
            DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

    @pytest.mark.internal
    @rounder_override(64)
    def test_swap_book_keeping_tensors_with_speculative_tokens(self):

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=256,
            num_speculative_tokens=2,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        ctx.request_ids[:2] = torch.tensor([10, 11])
        next_tokens = torch.tensor([99, 100], device='cpu')
        new_speculative_tokens = torch.tensor([[991, 1001], [992, 1002]], device='cpu')

        ctx._swap_book_keeping_tensors(
            src_idxs=torch.tensor([0]),
            dst_idxs=torch.tensor([1]),
            next_tokens=next_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        assert torch.equal(ctx.request_ids[:2], torch.tensor([11, 10], device='cpu'))
        assert torch.equal(next_tokens[:2], torch.tensor([100, 99], device='cpu'))
        assert torch.equal(
            new_speculative_tokens[:, :2], torch.tensor([[1001, 991], [1002, 992]], device='cpu')
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_update_requests_with_finished_requests_and_speculative_tokens(self):

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=32,
            num_speculative_tokens=2,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        # Setup 3 active requests: req0 (active), req1 (finished), req2 (active)
        ctx.total_request_count = 3
        ctx.paused_request_count = 0
        ctx.active_token_count = 3
        ctx.request_ids[:3] = torch.tensor([10, 11, 12])
        ctx.request_query_lengths[:3] = 1
        ctx.request_kv_length_offsets[:3] = torch.tensor([5, 8, 12])
        ctx.request_last_kv_block_offset[:3] = torch.tensor([5, 8, 12])
        ctx.request_to_kv_block_ids[:3, 0] = torch.tensor([0, 1, 2])
        ctx.request_last_kv_block_id[:3] = torch.tensor([0, 1, 2])
        ctx.request_kv_block_counts[:3] = 1

        active_requests_mask = torch.tensor([1, 0, 1], device='cpu')
        new_tokens = torch.tensor([99, 100, 101], device='cpu')
        new_speculative_tokens = torch.tensor([[991, 1001, 1011], [992, 1002, 1012]], device='cpu')

        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # req1 is finished. req2 moves to req1's position.
        assert ctx.total_request_count == 2
        assert torch.equal(
            ctx.request_ids[:2], torch.tensor([10, 12], device='cpu', dtype=torch.int32)
        )

        # Check interleaving for req0 and req2
        # req0: [99, 991, 992]
        # req2: [101, 1011, 1012]
        expected_tokens = torch.tensor([99, 991, 992, 101, 1011, 1012], device='cpu')
        assert torch.equal(ctx.token_to_input_ids[:6], expected_tokens)

    @pytest.mark.internal
    @rounder_override(64)
    def test_chunked_prefill_hidden_state_prevents_token_bloat(self):
        """
        Test that hiding the chunked prefill request effectively prevents
        'dummy' speculative tokens from bloating the active_token_count, and that the
        next chunk seamlessly appends without needing legacy offset subtractions.
        """

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.05,
            block_size_tokens=128,
            max_requests=256,
            max_tokens=256,
            num_speculative_tokens=3,
            enable_chunked_prefill=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)
        ctx.reset_tensors()

        # 1. Add a standard decode request
        req_decode = DynamicInferenceRequest(
            request_id=10,
            prompt_tokens=torch.arange(0, 10, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
        )
        ctx.add_request(req_decode)

        # 2. Add chunk 1 of a chunked prefill request
        req_chunked = DynamicInferenceRequest(
            request_id=42,
            prompt_tokens=torch.arange(0, 100, device='cpu'),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
        )
        ctx.chunked_prefill_request_id = 42
        ctx.add_request(req_chunked, prefill_chunk_length=50)

        # Verify initial active token count (10 from decode + 50 from prefill)
        assert ctx.active_token_count == 60

        # 3. Call update_requests
        active_requests_mask = torch.tensor([1, 1], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([99, 199], dtype=torch.int32, device='cpu')
        new_spec = torch.tensor(
            [[100, 200], [101, 201], [102, 202]], dtype=torch.int32, device='cpu'
        )

        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_spec,
        )

        # 4. Verify Hiding Invariants:
        # The chunked prefill request should be hidden safely out of bounds.
        # The active_token_count should ONLY contain the decode request's tokens
        # (1 base + 3 speculative = 4 tokens).
        assert ctx.total_request_count == 1
        assert ctx.active_token_count == 4
        assert ctx.request_ids[1].item() == 42

        # 5. Add chunk 2
        req_chunked.finished_chunk_token_count = 50
        ctx.add_request(req_chunked, prefill_chunk_length=50)

        # 6. Verify seamless append (no legacy offset math needed)
        # 4 active decode tokens + 50 new prefill tokens = 54
        assert ctx.active_token_count == 54
        assert ctx.total_request_count == 2

    @pytest.mark.internal
    @rounder_override(64)
    def test_chunked_prefill_swap_with_speculative_tokens(self):
        """Test that swapping a chunked prefill request to the end of the buffer
        correctly brings along the 2D speculative tokens for the other decode requests.
        """

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=32,
            num_speculative_tokens=2,
            enable_chunked_prefill=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        # Setup 2 active requests in the WRONG order (violating the invariant)
        # Index 0: Chunked Prefill Request (ID 42)
        # Index 1: Standard Decode Request (ID 99)
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.active_token_count = 2

        ctx.chunked_prefill_request_id = 42
        ctx.request_ids[:2] = torch.tensor([42, 99])

        # Status: 1 = Prefill, 0 = Decode
        ctx.request_in_prefill_status_tensor[:2] = torch.tensor([1, 0])
        ctx.request_query_lengths[:2] = 1
        ctx.request_kv_length_offsets[:2] = torch.tensor([10, 20])
        ctx.request_last_kv_block_offset[:2] = torch.tensor([10, 20])
        ctx.request_to_kv_block_ids[:2, 0] = torch.tensor([0, 1])
        ctx.request_last_kv_block_id[:2] = torch.tensor([0, 1])
        ctx.request_kv_block_counts[:2] = 1

        active_requests_mask = torch.tensor([1, 1], device='cpu')

        # New base tokens: [100 (for prefill), 200 (for decode)]
        new_tokens = torch.tensor([100, 200], device='cpu')

        # New spec tokens: Col 0 for prefill (dummy), Col 1 for decode (real draft tokens)
        new_speculative_tokens = torch.tensor([[101, 201], [102, 202]], device='cpu')

        # Trigger update_requests.
        # It must detect ID 42 is at index 0, and swap it with index 1.
        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # 1. Verify the IDs were swapped successfully
        assert torch.equal(
            ctx.request_ids[:2], torch.tensor([99, 42], dtype=torch.int32, device='cpu')
        )

        # 2. Verify the Decode request (now at Index 0) correctly flattened its
        #    base token (200) AND its specific speculative tokens (201, 202).
        # 3. Verify the Prefill request (now at Index 1) is hidden and does NOT
        #    flatten its dummy tokens.
        expected_flattened_tokens = torch.tensor(
            [200, 201, 202], device='cpu'  # Decode request (ID 99)
        )

        assert ctx.active_token_count == 3
        assert torch.equal(
            ctx.token_to_input_ids[:3], expected_flattened_tokens
        ), "Speculative tokens were not correctly flattened for the decode request!"

        # 4. Verify that the new_speculative_tokens tensor itself was swapped so that
        # the hidden state perfectly preserves the alignment for subsequent steps.
        expected_swapped_spec_tokens = torch.tensor([[201, 101], [202, 102]], device='cpu')
        assert torch.equal(
            new_speculative_tokens, expected_swapped_spec_tokens
        ), "new_speculative_tokens was not swapped in-place alongside the request metadata!"

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_with_prefix_caching_shared_blocks(self):
        """Test that prefix caching correctly shares blocks when speculative decoding is enabled."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=32,
            num_speculative_tokens=2,
            enable_prefix_caching=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        # Use bs * 3 + 5 tokens so the prompt extends past the last full block.
        # This avoids the single-token-chunk clamp (effective_prefill >= 2) and
        # verifies that the prefix skip actually works.
        tail = 5
        prompt = torch.arange(bs * 3 + tail, device='cpu')

        # First request registers blocks.
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)
        # 3 full blocks are prefix-cacheable; the 4th (partial) block is not.
        first_full_blocks = [ctx.request_to_kv_block_ids[0][i].item() for i in range(3)]
        avail_after_first = ctx.kv_block_allocator.pool_avail

        # Second request with same prefix should share the 3 full blocks.
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)
        second_full_blocks = [ctx.request_to_kv_block_ids[1][i].item() for i in range(3)]

        # The 3 full blocks should be shared (same IDs).
        assert first_full_blocks == second_full_blocks

        # Only 1 new block allocated for the partial tail of the second request.
        assert ctx.kv_block_allocator.pool_avail == avail_after_first - 1

        # Ref counts on the shared full blocks should be 2.
        for bid in first_full_blocks:
            assert ctx.kv_block_allocator.pc_state.block_ref_counts[bid].item() == 2

        # Second request should skip the 3 full cached blocks (96 tokens),
        # leaving only the trailing tokens as the query.
        assert ctx.request_query_lengths[1].item() == tail

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_with_prefix_caching_kv_offset(self):
        """Test that KV offset accounts for prefix skip when spec decoding is enabled."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=32,
            num_speculative_tokens=3,
            enable_prefix_caching=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        # Use bs * 2 + 5 tokens so the prompt extends past the last full block,
        # avoiding the single-token-chunk clamp while still testing the skip.
        tail = 5
        prompt = torch.arange(bs * 2 + tail, device='cpu')

        # First request.
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)

        # Second request with same prefix: should have kv_offset = prefix_skip_tokens.
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)

        # 2 full blocks match → prefix_skip = 2 * bs = 64, query_length = tail.
        expected_skip = 2 * bs
        assert ctx.request_kv_length_offsets[1].item() == expected_skip
        assert ctx.request_query_lengths[1].item() == tail

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_update_then_release_with_prefix_caching(self):
        """Test that update_requests with spec tokens + block release respects ref counts."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=4,
            num_speculative_tokens=2,
            enable_prefix_caching=True,
            unified_memory_level=0,
            max_requests=512,
            max_tokens=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        prompt = torch.arange(bs * 2, device='cpu')

        # Two requests sharing the same prefix.
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)
        shared_blocks = [ctx.request_to_kv_block_ids[0][i].item() for i in range(2)]

        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)

        # Verify initial ref counts are 2.
        for bid in shared_blocks:
            assert ctx.kv_block_allocator.pc_state.block_ref_counts[bid].item() == 2

        # Release one request. Ref counts should decrement to 1.
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        for bid in shared_blocks:
            assert ctx.kv_block_allocator.pc_state.block_ref_counts[bid].item() == 1

        # Blocks should still be discoverable via hash map.
        for bid in shared_blocks:
            h = ctx.kv_block_allocator.pc_state.block_hashes[bid].item()
            assert h in ctx.kv_block_allocator.registry.kv_hash_to_block_id

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_boundary_crossing_with_prefix_caching(self):
        """Test block boundary crossing from speculative tokens does not corrupt shared blocks."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=4,
            num_speculative_tokens=2,
            enable_prefix_caching=True,
            unified_memory_level=0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        prompt = torch.arange(bs * 2, device='cpu')

        # Request 1: adds prefix blocks.
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)
        shared_b0 = ctx.request_to_kv_block_ids[0][0].item()
        shared_b1 = ctx.request_to_kv_block_ids[0][1].item()

        # Request 2: shares prefix, gets its own decode block.
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)

        # Both requests share the same 2 blocks.
        assert ctx.request_to_kv_block_ids[1][0].item() == shared_b0
        assert ctx.request_to_kv_block_ids[1][1].item() == shared_b1

        # Set up request 0 for decode at offset that will cross block boundary.
        # Place at offset (block_size - 1) in last block so adding 3 tokens crosses.
        ctx.request_kv_length_offsets[0] = bs * 2 - 1  # one token from end of block 1
        # The local offset of index 6 is (6 % bs)
        ctx.request_last_kv_block_offset[0] = bs - 2
        ctx.request_query_lengths[0] = 1
        ctx.request_in_prefill_status_tensor[0] = 0
        ctx.active_token_count = 2

        active_mask = torch.tensor([1, 1], device='cpu', dtype=torch.int32)
        new_tokens = torch.tensor([50, 50], device='cpu')
        new_spec = torch.tensor([[51, 51], [52, 52]], device='cpu')

        ctx.update_requests(
            active_requests_mask=active_mask, new_tokens=new_tokens, new_speculative_tokens=new_spec
        )

        # A new block should have been allocated for the boundary crossing.
        assert ctx.request_kv_block_counts[0] == 3
        new_block = ctx.request_to_kv_block_ids[0][2].item()
        assert new_block != -1
        assert new_block != shared_b0
        assert new_block != shared_b1

        # Shared blocks should remain intact with ref count 2.
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b0].item() == 2
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b1].item() == 2

    @pytest.mark.internal
    @rounder_override(64)
    def test_chunked_prefill_prefix_caching_from_hidden_state(self):
        """Test prefix caching matching safely resolves from the hidden boundary state."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=32,
            max_requests=256,
            max_tokens=256,
            num_speculative_tokens=2,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)
        ctx.reset_tensors()

        bs = ctx.block_size_tokens

        # First request: register prefix blocks (bs * 3 tokens = 3 complete blocks).
        first_prompt = torch.arange(bs * 3, device='cpu')
        req_first = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=first_prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req_first)

        # Request 2: Chunked prefill sharing the same prefix
        req2 = DynamicInferenceRequest(
            request_id=42,
            prompt_tokens=first_prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.chunked_prefill_request_id = 42

        # Add chunk 1 (bs tokens)
        req2.finished_chunk_token_count = 0
        ctx.add_request(req2, prefill_chunk_length=bs)

        # Call update_requests to move req2 to the hidden state
        active_requests_mask = torch.tensor([1, 1], dtype=torch.int32, device='cpu')
        new_tokens = torch.tensor([99, 199], dtype=torch.int32, device='cpu')
        new_spec = torch.tensor([[100, 200], [101, 201]], dtype=torch.int32, device='cpu')
        ctx.update_requests(active_requests_mask, new_tokens, new_speculative_tokens=new_spec)

        # Capture active tokens before chunk 2 (which should just be the 3 tokens of req_first)
        tokens_before_chunk_2 = ctx.active_token_count
        assert tokens_before_chunk_2 == 3

        # Add chunk 2 (bs * 2 tokens)
        req2.finished_chunk_token_count = bs
        chunk_length = bs * 2
        ctx.add_request(req2, prefill_chunk_length=chunk_length)

        # Prefix match should find 2 matching blocks (blocks 1 and 2 from req_first).
        # With prefix match: 2 blocks matched -> skip (2*bs - 1) tokens
        # effective_chunk_length = chunk_length - prefix_skip_tokens
        # prefix_skip_tokens = min(2 * bs, chunk_length - 1) = 2 * bs - 1
        prefix_skip = 2 * bs - 1
        eff_chunk = chunk_length - prefix_skip

        _m = ctx._compute_prefix_match(req2, chunk_length)
        prefix_skip = _m.prefix_skip_tokens
        eff_chunk = _m.effective_prefill_chunk_length
        expected_active = tokens_before_chunk_2 + eff_chunk
        assert ctx.active_token_count == expected_active

    @pytest.mark.internal
    @rounder_override(64)
    def test_prefix_caching_check_availability_with_speculative(self):
        """Test check_availability accounts for prefix match when spec decoding is enabled."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.01,
            block_size_tokens=32,
            num_speculative_tokens=3,
            enable_prefix_caching=True,
            unified_memory_level=0,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        prompt = torch.arange(bs * 2, device='cpu')

        # First request registers blocks.
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)

        # Exhaust the remaining pool.
        while ctx.kv_block_allocator.pool_avail > 0:
            ctx.kv_block_allocator.allocate_memory_blocks(1)

        # A new request with the same prefix should still be schedulable
        # because prefix matching means 0 new blocks are needed from pool.
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        _, _, kv_available = ctx.check_availability(req2)
        assert kv_available, "Matched blocks should not require pool allocation"

    @pytest.mark.internal
    @rounder_override(64)
    def test_prefix_match_exact_block_boundary(self):
        """Test prefix matching when the shared prefix is an exact multiple of the block size."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=16,
            enable_prefix_caching=True,
            unified_memory_level=0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens

        # req1: 32 tokens (exactly 2 complete blocks)
        prompt1 = torch.arange(bs * 2, device='cpu')
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt1,
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)

        # req2: 35 tokens (first 32 tokens match req1)
        prompt2 = torch.arange(bs * 2 + 3, device='cpu')
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt2,
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)

        # req2 should have 3 blocks total
        assert ctx.request_kv_block_counts[1].item() == 3

        # The first 2 blocks should be shared
        assert ctx.request_to_kv_block_ids[1, 0].item() == ctx.request_to_kv_block_ids[0, 0].item()
        assert ctx.request_to_kv_block_ids[1, 1].item() == ctx.request_to_kv_block_ids[0, 1].item()

        # The 3rd block should be a newly allocated pool block
        assert ctx.request_to_kv_block_ids[1, 2].item() != ctx.request_to_kv_block_ids[0, 1].item()

        # The offset points to the last token (index 34). In the 3rd block (indices 32-47), 34 is at offset 2.
        assert ctx.request_last_kv_block_offset[1].item() == 2

        # Effective query length should be 3 (35 total - 32 skipped)
        assert ctx.request_query_lengths[1].item() == 3

    @pytest.mark.internal
    @rounder_override(1)
    def test_resume_uses_entire_shared_block_pool(self):
        """Active requests may consume blocks inside the paused retention budget."""
        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=16,
            max_tokens=64,
            paused_buffer_size_gb=0.0,
            max_requests=8,
        )

        # Four usable blocks and a three-block paused budget would have left an
        # active partition of only one block. The shared-pool design has no such
        # active cap, so an active request may already own two blocks and a paused
        # request can still resume into the final free block.
        ctx.kv_block_allocator = type(ctx.kv_block_allocator)(
            context=ctx, pool_size=5, paused_limit=3
        )
        alloc = ctx.kv_block_allocator
        blocks = alloc.allocate_memory_blocks(3)
        assert blocks is not None

        ctx.total_request_count = 2
        ctx.paused_request_count = 1
        ctx.request_ids[:2] = torch.tensor([10, 11], dtype=torch.int64, device='cpu')
        ctx.request_kv_block_counts[:2] = torch.tensor([1, 2], dtype=torch.int32, device='cpu')
        ctx.request_to_kv_block_ids[0, 0] = blocks[0]
        ctx.request_to_kv_block_ids[1, :2] = blocks[1:]
        ctx.request_last_kv_block_id[0] = blocks[0]
        ctx.request_last_kv_block_id[1] = blocks[-1]
        ctx.request_last_kv_block_offset[:2] = torch.tensor(
            [ctx.block_size_tokens - 1, 0], dtype=torch.int32, device='cpu'
        )

        assert alloc.get_active_used() == 2
        assert alloc.pool_avail == 1

        active_request_count, newly_paused_request_ids = ctx.resume_paused_requests(1, None)

        assert active_request_count == 2
        assert newly_paused_request_ids is None
        assert ctx.paused_request_count == 0
        assert ctx.request_kv_block_counts[:2].tolist() == [2, 2]
        assert alloc.get_active_used() == 4
        assert alloc.pool_avail == 0

    @pytest.mark.internal
    @rounder_override(1)
    def test_eviction_balances_released_blocks_with_resume_allocations(self):
        """Evict the smallest right-most suffix that funds overflow resumptions."""
        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=16,
            max_tokens=64,
            paused_buffer_size_gb=0.0,
            max_requests=8,
        )

        # Four paused requests own two blocks each, filling all eight usable
        # blocks. The paused budget retains the oldest request. Evicting the
        # right-most request frees two blocks, exactly enough to reactivate the
        # two remaining overflow requests with one new block apiece.
        ctx.kv_block_allocator = type(ctx.kv_block_allocator)(
            context=ctx, pool_size=9, paused_limit=2
        )
        alloc = ctx.kv_block_allocator
        blocks = alloc.allocate_memory_blocks(8)
        assert blocks is not None and alloc.pool_avail == 0

        ctx.total_request_count = 4
        ctx.paused_request_count = 4
        ctx.request_ids[:4] = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device='cpu')
        ctx.request_kv_block_counts[:4] = 2
        ctx.request_to_kv_block_ids[:4, :2] = blocks.reshape(4, 2)
        ctx.request_last_kv_block_id[:4] = blocks.reshape(4, 2)[:, -1]
        ctx.request_last_kv_block_offset[:4] = ctx.block_size_tokens - 1

        assert ctx._get_releasable_block_counts(1, 4) == [0, 2, 4, 6]

        evicted_request_ids = ctx.evict_overflow_paused_requests(
            active_request_count=0, next_tokens=torch.arange(4, dtype=torch.int64, device='cpu')
        )

        assert evicted_request_ids.tolist() == [13]
        assert ctx.request_ids[:3].tolist() == [10, 11, 12]
        assert ctx.total_request_count == 3
        assert ctx.paused_request_count == 3
        assert alloc.pool_avail == 2

        active_request_count, newly_paused_request_ids = ctx.resume_paused_requests(0, None)

        assert active_request_count == 2
        assert newly_paused_request_ids is None
        assert ctx.paused_request_count == 1
        assert ctx.request_kv_block_counts[:3].tolist() == [2, 3, 3]
        assert alloc.pool_avail == 0

    def _context_with_full_pool_and_paused_requests(self, chunked_prefill_block_count):
        """Two paused requests own two full blocks each and need a third; both fit the
        retention budget. Optionally an active chunked prefill request (row 2) owns the rest of
        the pool; otherwise those blocks are allocated to nothing a test frees. Chunked prefill
        is enabled, as a mid-prompt chunked prefill request requires (and max_sequence_length
        exceeds max_tokens)."""
        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=16,
            max_tokens=64,
            enable_chunked_prefill=True,
            paused_buffer_size_gb=0.0,
            max_requests=8,
        )
        ctx.kv_block_allocator = type(ctx.kv_block_allocator)(
            context=ctx, pool_size=9, paused_limit=7
        )
        alloc = ctx.kv_block_allocator
        blocks = alloc.allocate_memory_blocks(8)
        assert alloc.pool_avail == 0
        ctx.request_ids[:2] = torch.tensor([10, 11], dtype=torch.int64, device="cpu")
        ctx.request_kv_block_counts[:2] = 2
        ctx.request_to_kv_block_ids[:2, :2] = blocks[:4].reshape(2, 2)
        ctx.request_last_kv_block_id[:2] = blocks[:4].reshape(2, 2)[:, -1]
        ctx.request_last_kv_block_offset[:2] = ctx.block_size_tokens - 1
        ctx.paused_request_count = 2
        ctx.total_request_count = 2
        if chunked_prefill_block_count:
            ctx.request_ids[2] = 12
            ctx.request_kv_block_counts[2] = chunked_prefill_block_count
            ctx.request_to_kv_block_ids[2, :chunked_prefill_block_count] = blocks[4:]
            ctx.request_last_kv_block_id[2] = blocks[-1]
            ctx.request_last_kv_block_offset[2] = ctx.block_size_tokens - 1
            ctx.chunked_prefill_request_id = 12
            ctx.total_request_count = 3
        assert ctx._get_paused_request_count_within_block_budget() == 2
        return ctx

    @pytest.mark.internal
    @rounder_override(1)
    def test_eviction_makes_progress_when_no_request_is_active(self):
        """With no active request, paused requests that fit the retention budget but cannot
        resume would wait forever (no block is ever freed); eviction must let one resume."""
        ctx = self._context_with_full_pool_and_paused_requests(chunked_prefill_block_count=0)

        evicted_request_ids = ctx.evict_overflow_paused_requests(
            active_request_count=0, next_tokens=torch.arange(2, dtype=torch.int64, device="cpu")
        )
        # The fewest evictions that let a request resume: the right-most one (retaining both
        # would evict nothing and resume nothing).
        assert evicted_request_ids.tolist() == [11]
        active_request_count, _ = ctx.resume_paused_requests(0, None)
        assert active_request_count == 1
        assert ctx.paused_request_count == 0

    @pytest.mark.internal
    @rounder_override(1)
    def test_eviction_makes_progress_when_only_a_chunked_prefill_is_active(self):
        """A mid-prompt chunked prefill request is active during update_requests but hidden
        right after it, and its next chunk needs a free block. It must not count as a request
        that will free blocks for the paused ones."""
        ctx = self._context_with_full_pool_and_paused_requests(chunked_prefill_block_count=4)

        evicted_request_ids = ctx.evict_overflow_paused_requests(
            active_request_count=1, next_tokens=torch.arange(3, dtype=torch.int64, device="cpu")
        )
        assert evicted_request_ids.tolist() == [11]
        # The chunked prefill request stays active, right of the remaining paused request.
        assert ctx.paused_request_count == 1 and ctx.total_request_count == 2
        assert ctx.request_ids[:2].tolist() == [10, 12]
        active_request_count, _ = ctx.resume_paused_requests(1, None)
        assert active_request_count == 2
        assert ctx.paused_request_count == 0

    @pytest.mark.internal
    @rounder_override(1)
    def test_update_requests_allows_every_request_to_be_evicted(self):
        """An all-overflow batch may become empty and be requeued by the engine."""
        ctx = self._get_dynamic_context(
            params_dtype=torch.float32,
            num_layers=2,
            kv_channels=8,
            num_attention_heads=2,
            max_sequence_length=128,
            buffer_size_gb=0.01,
            block_size_tokens=16,
            max_tokens=64,
            paused_buffer_size_gb=0.0,
            max_requests=8,
        )

        # The sole request owns the only usable block and needs one more. With
        # a zero paused budget it must be evicted; returning an empty context is
        # valid because the engine checkpoints and requeues the evicted request.
        ctx.kv_block_allocator = type(ctx.kv_block_allocator)(
            context=ctx, pool_size=2, paused_limit=0
        )
        alloc = ctx.kv_block_allocator
        blocks = alloc.allocate_memory_blocks(1)
        assert blocks is not None and alloc.pool_avail == 0

        ctx.total_request_count = 1
        ctx.active_token_count = 1
        ctx.request_ids[0] = 10
        ctx.request_query_lengths[0] = 1
        ctx.request_kv_block_counts[0] = 1
        ctx.request_to_kv_block_ids[0, 0] = blocks[0]
        ctx.request_last_kv_block_id[0] = blocks[0]
        ctx.request_last_kv_block_offset[0] = ctx.block_size_tokens - 1

        result = ctx.update_requests(
            active_requests_mask=torch.ones(1, dtype=torch.int32, device='cpu'),
            new_tokens=torch.tensor([99], dtype=torch.int64, device='cpu'),
        )

        assert result["evict_request_ids"].tolist() == [10]
        assert ctx.total_request_count == 0
        assert ctx.paused_request_count == 0
        assert ctx.active_token_count == 0
        assert alloc.pool_avail == 1

    @pytest.mark.internal
    @rounder_override(64)
    def test_releasable_block_counts_with_staggered_shared_prefixes(self):
        """Count blocks at the first right-most suffix that releases every reference."""
        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=16,
            enable_prefix_caching=True,
            unified_memory_level=0,
            paused_buffer_size_gb=0.0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)
        blocks = ctx.kv_block_allocator.allocate_memory_blocks(4)
        assert blocks is not None
        block_a, block_b, block_c, block_d = blocks.tolist()

        # A is released by the one-request suffix, B by two requests, and C by
        # three. D also has a reference outside the selected request range.
        ctx.request_to_kv_block_ids[0, 0] = block_c
        ctx.request_to_kv_block_ids[1, 0] = block_b
        ctx.request_to_kv_block_ids[2, :4] = torch.tensor(
            [block_a, block_b, block_c, block_d], dtype=torch.int32, device='cpu'
        )
        ctx.request_to_kv_block_ids[3, 0] = block_d
        ctx.kv_block_allocator.pc_state.block_ref_counts[blocks] = torch.tensor(
            [1, 2, 2, 2], dtype=torch.int32, device='cpu'
        )

        assert ctx._get_releasable_block_counts(0, 3) == [0, 1, 2, 3]

    @pytest.mark.internal
    @rounder_override(64)
    def test_eviction_with_shared_prefix_blocks(self):
        """Test that evicting a request drops ref counts correctly without destroying shared blocks."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=16,
            enable_prefix_caching=True,
            unified_memory_level=0,
            paused_buffer_size_gb=0.0,  # 0 paused capacity to force immediate eviction
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        prompt = torch.arange(bs * 2, device='cpu')

        # Add req1 and req2 with identical prompts
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)

        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req2)

        shared_b0 = ctx.request_to_kv_block_ids[0, 0].item()
        shared_b1 = ctx.request_to_kv_block_ids[0, 1].item()

        # Both blocks should be safely shared with ref count 2
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b0].item() == 2
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b1].item() == 2

        # Evicting only the right-most sharer releases no physical blocks. Both
        # requests must be selected before either shared block reaches ref-zero.
        ctx.paused_request_count = 2
        assert ctx._get_releasable_block_counts(0, 2) == [0, 0, 2]

        # Mock the state to make req1 paused and req2 active
        ctx.paused_request_count = 1
        ctx.total_request_count = 2
        ctx.request_ids[0] = 1
        ctx.request_ids[1] = 2
        ctx.request_kv_block_counts[0] = 2
        ctx.request_kv_block_counts[1] = 2
        assert ctx._get_releasable_block_counts(0, 1) == [0, 0]

        # Exhaust the free block pool.
        ctx.kv_block_allocator.pool_avail = 0

        # Trigger the eviction logic
        # next_tokens must be sized to total_request_count (1 paused + 1 active = 2)
        next_tokens = torch.tensor([50, 51], device='cpu')
        evicted_ids = ctx.evict_overflow_paused_requests(
            active_request_count=1, next_tokens=next_tokens
        )

        # req1 should be successfully evicted
        assert evicted_ids is not None
        assert evicted_ids[0].item() == 1

        # req2 remains active, so the shared blocks should drop to a ref count of 1
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b0].item() == 1
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[shared_b1].item() == 1

    @pytest.mark.internal
    @rounder_override(64)
    def test_oom_during_speculative_boundary_crossing(self):
        """Test boundary crossing with speculative tokens pauses the request gracefully when KV cache is full, keeping other requests active."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=16,
            num_speculative_tokens=2,
            unified_memory_level=0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)
        bs = ctx.block_size_tokens

        # Setup 2 active requests.
        # Request 0 is exactly 1 token away from its boundary (will OOM).
        # Request 1 has plenty of space (will remain active).
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.active_token_count = 2

        ctx.request_ids[:2] = torch.tensor([10, 11], device='cpu')
        ctx.request_query_lengths[:2] = 1
        ctx.request_kv_block_counts[:2] = 1

        # Request 0 offset is 15. Adding 1 sampled + 2 spec = 3 tokens crosses the boundary (16).
        # Request 1 offset is 5. Adding 3 tokens = 8 (does not cross).
        ctx.request_kv_length_offsets[:2] = torch.tensor(
            [bs - 1, 5], device='cpu', dtype=torch.int32
        )
        ctx.request_last_kv_block_offset[:2] = torch.tensor(
            [bs - 1, 5], device='cpu', dtype=torch.int32
        )

        blocks = ctx.kv_block_allocator.allocate_memory_blocks(2)
        ctx.request_to_kv_block_ids[0, 0] = blocks[0]
        ctx.request_to_kv_block_ids[1, 0] = blocks[1]
        ctx.request_last_kv_block_id[:2] = blocks

        # Force OOM condition (no blocks left in the free pool).
        ctx.kv_block_allocator.pool_avail = 0
        ctx.kv_block_allocator.paused_limit = 100  # Prevent immediate eviction out of the system

        active_mask = torch.tensor([1, 1], device='cpu', dtype=torch.int32)
        new_tokens = torch.tensor([99, 88], device='cpu')
        new_spec = torch.tensor([[100, 200], [101, 201]], device='cpu')

        # Run update requests
        ctx.update_requests(
            active_requests_mask=active_mask, new_tokens=new_tokens, new_speculative_tokens=new_spec
        )

        # Request 0 should detect OOM, fail to allocate a new block, and pause.
        # Request 1 remains active, so active_request_count goes 2 -> 1, avoiding the deadlock assert.
        assert ctx.paused_request_count == 1
        assert ctx.total_request_count == 2

        # Request 1 generated 3 tokens (1 sampled + 2 spec)
        assert ctx.active_token_count == 3

        # Tokens must be cached in the paused buffers so Request 0 can resume cleanly later
        assert ctx.paused_tokens is not None
        assert ctx.paused_tokens[0].item() == 99

        assert ctx.paused_speculative_tokens is not None
        assert ctx.paused_speculative_tokens[0, 0].item() == 100
        assert ctx.paused_speculative_tokens[1, 0].item() == 101

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_boundary_crossing_at_max_kv_block_count(self):
        """Test that speculative pre-allocation works when a request has already
        filled all ceil(max_seq_len / block_size) KV blocks.
        """

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=32,
            buffer_size_gb=0.1,
            block_size_tokens=16,
            num_speculative_tokens=2,
            unified_memory_level=0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)
        bs = ctx.block_size_tokens

        # Setup 1 active decode request that has already filled all
        # ceil(32/16) = 2 blocks, with the last block at offset 13.
        # needs_new_block triggers at offset >= block_size - 1 - num_spec = 13.
        ctx.total_request_count = 1
        ctx.paused_request_count = 0
        ctx.active_token_count = 1

        ctx.request_ids[0] = 10
        ctx.request_query_lengths[0] = 1
        ctx.request_kv_block_counts[0] = 2
        ctx.request_kv_length_offsets[0] = bs + 14  # 16 + 14 = 30 tokens total
        ctx.request_last_kv_block_offset[0] = 13  # 0-indexed, 14 tokens in last block

        # Allocate 2 blocks manually.
        blocks = ctx.kv_block_allocator.allocate_memory_blocks(2)
        ctx.request_to_kv_block_ids[0, 0] = blocks[0]
        ctx.request_to_kv_block_ids[0, 1] = blocks[1]
        ctx.request_last_kv_block_id[0] = blocks[1]

        active_requests_mask = torch.tensor([1], device='cpu')
        new_tokens = torch.tensor([50], device='cpu')
        new_speculative_tokens = torch.tensor([[51], [52]], device='cpu')

        # This will pause the request (offset 13 >= 13), then resume it by
        # allocating a 3rd block at col_idx=2. Without the fix, this raises
        # an IndexError because request_to_kv_block_ids only has 2 columns.
        ctx.update_requests(
            active_requests_mask=active_requests_mask,
            new_tokens=new_tokens,
            new_speculative_tokens=new_speculative_tokens,
        )

        # Verify the 3rd block was allocated and assigned.
        assert ctx.request_kv_block_counts[0] == 3
        third_block = ctx.request_to_kv_block_ids[0, 2]
        assert third_block != -1
        assert third_block != blocks[0]
        assert third_block != blocks[1]

    @pytest.mark.internal
    @rounder_override(64)
    def test_chunked_prefill_meets_prefix_caching(self):
        """Test that chunks in a chunked-prefill pipeline properly hit the prefix cache mid-flight."""

        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.1,
            block_size_tokens=32,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            unified_memory_level=0,
            max_tokens=512,
            max_requests=512,
        )
        ctx = DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

        bs = ctx.block_size_tokens
        prompt = torch.arange(128, device='cpu')

        # Cache req1 (fully processed)
        req1 = DynamicInferenceRequest(
            request_id=1,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )
        ctx.add_request(req1)
        req1_blocks = [ctx.request_to_kv_block_ids[0, i].item() for i in range(4)]

        # Start chunked prefill for req2.
        req2 = DynamicInferenceRequest(
            request_id=2,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(num_tokens_to_generate=10),
            block_size_tokens=bs,
            enable_prefix_caching=True,
        )

        # Add the first chunk (64 tokens)
        req2.finished_chunk_token_count = 0
        ctx.chunked_prefill_request_id = 2
        ctx.add_request(req2, prefill_chunk_length=64)

        # Assert the first chunk perfectly matched the first 2 cached blocks
        assert ctx.request_to_kv_block_ids[1, 0].item() == req1_blocks[0]
        assert ctx.request_to_kv_block_ids[1, 1].item() == req1_blocks[1]
        assert ctx.request_kv_block_counts[1].item() == 2

        # Simulate update_requests completing the chunk
        ctx.active_token_count += 1
        ctx.request_in_prefill_status_tensor[1] = 0
        ctx.total_request_count -= 1

        # Add the second chunk (64 tokens)
        req2.finished_chunk_token_count = 64
        ctx.add_request(req2, prefill_chunk_length=64)

        # It should correctly discover the remaining prefix blocks despite being mid-prefill
        assert ctx.request_to_kv_block_ids[1, 2].item() == req1_blocks[2]
        assert ctx.request_to_kv_block_ids[1, 3].item() == req1_blocks[3]
        assert ctx.request_kv_block_counts[1].item() == 4

        # Verify block references updated appropriately
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[req1_blocks[2]].item() == 2
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[req1_blocks[3]].item() == 2

    # ------------------------------------------------------------------ #
    #  Tests for active_logit_idxs / last_token_logits / pad_active_slices
    # ------------------------------------------------------------------ #

    def _build_speculative_ctx(self, num_speculative_tokens=2, block_size=256):
        """Build a context configured for speculative decoding."""
        model_config = TransformerConfig(
            params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.05,
            block_size_tokens=block_size,
            num_speculative_tokens=num_speculative_tokens,
            unified_memory_level=0,
        )
        return DynamicInferenceContext(model_config=model_config, inference_config=inference_config)

    def _add_and_step_decode_requests(self, ctx, num_requests, prompt_length=10):
        """Add prefill requests, then step them into decode state with speculative tokens.

        Returns the context in a state with ``num_requests`` decode requests whose
        query_lengths equal ``num_speculative_tokens + 1``.
        """
        for i in range(num_requests):
            req = DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=torch.arange(0, prompt_length, device='cuda'),
                sampling_params=SamplingParams(num_tokens_to_generate=100),
            )
            ctx.add_request(req)

        ctx.initialize_attention_state()

        active_mask = torch.ones(num_requests, device='cuda', dtype=torch.int32)
        new_tokens = torch.arange(num_requests, device='cuda')
        num_spec = ctx.num_speculative_tokens
        new_spec = torch.arange(num_spec * num_requests, device='cuda').reshape(
            num_spec, num_requests
        )
        ctx.update_requests(
            active_requests_mask=active_mask, new_tokens=new_tokens, new_speculative_tokens=new_spec
        )
        return ctx

    @pytest.mark.internal
    @rounder_override(64)
    def test_pad_active_slices_speculative_decode_only(self):
        """Verify active_logit_idxs for a decode-only batch with speculative tokens."""
        num_decode = 3
        num_spec = 2
        ctx = self._build_speculative_ctx(num_speculative_tokens=num_spec)
        self._add_and_step_decode_requests(ctx, num_decode)

        assert ctx.num_prefill_requests == 0
        assert ctx.num_decode_requests == num_decode
        tokens_per_decode = num_spec + 1

        ctx.initialize_attention_state()

        decode_token_count = num_decode * tokens_per_decode
        expected_decode = torch.arange(decode_token_count, dtype=torch.int32, device='cuda')
        actual = ctx.active_logit_idxs[:decode_token_count]
        assert torch.equal(
            actual, expected_decode
        ), f"decode indices mismatch: {actual.tolist()} vs {expected_decode.tolist()}"

        assert ctx.num_last_token_logits == decode_token_count
        assert ctx.active_logit_idxs[decode_token_count:].sum().item() == 0

    @pytest.mark.internal
    @rounder_override(64)
    def test_pad_active_slices_speculative_mixed_batch(self):
        """Verify active_logit_idxs for a mixed decode+prefill batch with speculative tokens."""
        num_decode = 2
        num_spec = 2
        ctx = self._build_speculative_ctx(num_speculative_tokens=num_spec)
        self._add_and_step_decode_requests(ctx, num_decode)

        prefill_lengths = [15, 20]
        for i, pl in enumerate(prefill_lengths):
            req = DynamicInferenceRequest(
                request_id=100 + i,
                prompt_tokens=torch.arange(0, pl, device='cuda'),
                sampling_params=SamplingParams(num_tokens_to_generate=50),
            )
            ctx.add_request(req)

        assert ctx.num_decode_requests == num_decode
        assert ctx.num_prefill_requests == len(prefill_lengths)
        tokens_per_decode = num_spec + 1

        ctx.initialize_attention_state()

        decode_token_count = num_decode * tokens_per_decode
        expected_decode = torch.arange(decode_token_count, dtype=torch.int32, device='cuda')
        actual_decode = ctx.active_logit_idxs[:decode_token_count]
        assert torch.equal(actual_decode, expected_decode)

        cumulative = 0
        for i, pl in enumerate(prefill_lengths):
            cumulative += pl
            expected_prefill_idx = decode_token_count + cumulative - 1
            actual_prefill_idx = ctx.active_logit_idxs[decode_token_count + i].item()
            assert (
                actual_prefill_idx == expected_prefill_idx
            ), f"prefill request {i}: expected idx {expected_prefill_idx}, got {actual_prefill_idx}"

        expected_num_logits = decode_token_count + len(prefill_lengths)
        assert ctx.num_last_token_logits == expected_num_logits

    @pytest.mark.internal
    @rounder_override(64)
    def test_mixed_cuda_graph_step_keeps_every_speculative_verify_row(self):
        """A graphed mixed step returns a logit row for every position it verifies.

        7 decode requests with 3 speculative tokens and 1 prefill request need
        7 * 4 + 1 = 29 rows. The [128]: 2 P + 6 D graph has enough request slots but
        returns 6 * 4 + 2 = 26 rows, so the step must take the graph with 7 decode slots.
        """
        num_spec, num_decode, prefill_length = 3, 7, 40
        ctx = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=torch.float32, num_layers=2, kv_channels=8, num_attention_heads=2
            ),
            inference_config=InferenceConfig(
                max_sequence_length=512,
                buffer_size_gb=0.05,
                block_size_tokens=256,
                num_speculative_tokens=num_spec,
                max_requests=8,
                num_cuda_graphs=4,
                use_cuda_graphs_for_non_decode_steps=True,
                unified_memory_level=0,
            ),
        )
        self._add_and_step_decode_requests(ctx, num_decode)
        ctx.add_request(
            DynamicInferenceRequest(
                request_id=100,
                prompt_tokens=torch.arange(0, prefill_length, device="cuda"),
                sampling_params=SamplingParams(num_tokens_to_generate=50),
            )
        )
        ctx.cuda_graph_batch_dimensions_list = [
            InferenceBatchDimensions(token_count=128, prefill_req_count=2, decode_req_count=6),
            InferenceBatchDimensions(token_count=256, prefill_req_count=1, decode_req_count=7),
        ]

        ctx.initialize_attention_state()

        assert ctx.using_cuda_graph_this_step()
        decode_rows = num_decode * (num_spec + 1)
        assert ctx.num_last_token_logits == decode_rows + 1
        expected_idxs = list(range(decode_rows)) + [decode_rows + prefill_length - 1]
        assert ctx.speculative_required_logit_indices().tolist() == expected_idxs

    @pytest.mark.internal
    @rounder_override(64)
    def test_pad_active_slices_speculative_all_prefill(self):
        """Verify active_logit_idxs with only prefill requests (no decode) and speculative tokens."""
        num_spec = 2
        ctx = self._build_speculative_ctx(num_speculative_tokens=num_spec)

        prefill_lengths = [12, 8, 25]
        for i, pl in enumerate(prefill_lengths):
            req = DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=torch.arange(0, pl, device='cuda'),
                sampling_params=SamplingParams(num_tokens_to_generate=50),
            )
            ctx.add_request(req)

        assert ctx.num_decode_requests == 0
        assert ctx.num_prefill_requests == len(prefill_lengths)

        ctx.initialize_attention_state()

        cumulative = 0
        for i, pl in enumerate(prefill_lengths):
            cumulative += pl
            expected_idx = cumulative - 1
            actual_idx = ctx.active_logit_idxs[i].item()
            assert (
                actual_idx == expected_idx
            ), f"prefill request {i}: expected idx {expected_idx}, got {actual_idx}"

        expected_num_logits = len(prefill_lengths)
        assert ctx.num_last_token_logits == expected_num_logits

    @pytest.mark.internal
    @rounder_override(64)
    def test_pad_active_slices_no_speculative_tokens(self):
        """Verify active_logit_idxs without speculative tokens matches cumsum - 1."""
        ctx = self._build_speculative_ctx(num_speculative_tokens=0)

        req0 = DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=torch.arange(0, 10, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=50),
        )
        ctx.add_request(req0)
        ctx.initialize_attention_state()
        active_mask = torch.ones(1, device='cuda', dtype=torch.int32)
        new_tokens = torch.tensor([42], device='cuda')
        ctx.update_requests(active_requests_mask=active_mask, new_tokens=new_tokens)

        prefill_lengths = [20, 30]
        for i, pl in enumerate(prefill_lengths):
            req = DynamicInferenceRequest(
                request_id=10 + i,
                prompt_tokens=torch.arange(0, pl, device='cuda'),
                sampling_params=SamplingParams(num_tokens_to_generate=50),
            )
            ctx.add_request(req)

        assert ctx.num_decode_requests == 1
        assert ctx.num_prefill_requests == 2

        ctx.initialize_attention_state()

        all_query_lengths = ctx.request_query_lengths[
            ctx.paused_request_count : ctx.total_request_count
        ]
        expected_idxs = torch.cumsum(all_query_lengths, dim=0) - 1
        num_logits = ctx.num_last_token_logits
        actual_idxs = ctx.active_logit_idxs[:num_logits]
        assert torch.equal(
            actual_idxs, expected_idxs.to(device=actual_idxs.device, dtype=torch.int32)
        ), f"non-speculative mismatch: {actual_idxs.tolist()} vs {expected_idxs.tolist()}"

    @pytest.mark.internal
    @rounder_override(64)
    def test_last_token_logits_selects_correct_values_speculative(self):
        """Verify last_token_logits returns logits at the correct token positions."""
        num_decode = 2
        num_spec = 2
        ctx = self._build_speculative_ctx(num_speculative_tokens=num_spec)
        self._add_and_step_decode_requests(ctx, num_decode)

        prefill_lengths = [10, 15]
        for i, pl in enumerate(prefill_lengths):
            req = DynamicInferenceRequest(
                request_id=100 + i,
                prompt_tokens=torch.arange(0, pl, device='cuda'),
                sampling_params=SamplingParams(num_tokens_to_generate=50),
            )
            ctx.add_request(req)

        ctx.initialize_attention_state()

        vocab_size = 32
        logits = torch.arange(
            ctx.padded_active_token_count * vocab_size, dtype=torch.float32, device='cuda'
        ).reshape(1, ctx.padded_active_token_count, vocab_size)

        result = ctx.last_token_logits(logits)
        expected_num_logits = ctx.num_last_token_logits
        assert result.shape == (expected_num_logits, vocab_size)

        idxs = ctx.active_logit_idxs[:expected_num_logits].long()
        expected = logits.squeeze(0)[idxs, :]
        assert torch.equal(result, expected)

    @pytest.mark.internal
    @rounder_override(64)
    def test_speculative_required_logit_indices_matches_active_logit_idxs(self):
        """speculative_required_logit_indices returns a slice of active_logit_idxs."""
        num_decode = 2
        num_spec = 2
        ctx = self._build_speculative_ctx(num_speculative_tokens=num_spec)
        self._add_and_step_decode_requests(ctx, num_decode)

        req = DynamicInferenceRequest(
            request_id=100,
            prompt_tokens=torch.arange(0, 20, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=50),
        )
        ctx.add_request(req)
        ctx.initialize_attention_state()

        indices = ctx.speculative_required_logit_indices()
        expected_len = ctx.num_last_token_logits
        assert indices.numel() == expected_len
        assert indices.data_ptr() == ctx.active_logit_idxs.data_ptr()


class TestDynamicContextPipelineStages:
    """PP=2 contexts whose stages hold different layer types, under one PP=2 setup."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=2
        )
        model_parallel_cuda_manual_seed(123)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def _get_context_for_stage_layer_types(self, stage_layer_types):
        """Build a PP=2 context for a hybrid model without recurrent layers, whose stage i
        holds the layer types `stage_layer_types[i]`."""
        params_dtype = torch.float32
        layer_type_list = stage_layer_types[parallel_state.get_pipeline_model_parallel_rank()]
        return DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=params_dtype,
                num_layers=sum(len(types) for types in stage_layer_types),
                kv_channels=64,
                num_attention_heads=8,
                pipeline_model_parallel_size=2,
                tensor_model_parallel_size=1,
                pipeline_dtype=params_dtype,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=128,
                buffer_size_gb=0.1,
                block_size_tokens=16,
                max_tokens=1024,
                # One KV plane leaves room for about 1600 blocks; keep the request count, which
                # would follow the block count, within max_tokens.
                max_requests=128,
                unified_memory_level=0,
                layer_type_list=layer_type_list,
            ),
        )

    @pytest.mark.internal
    @rounder_override(64)
    def test_pipeline_stage_without_attention_layers_initializes(self):
        """In the pattern `*|-`, the MLP-only stage 1 initializes alongside the attention stage.

        It has no KV-cache layer to map, so it keeps one placeholder plane and the stages
        agree on the KV block capacity that drives scheduling. The placeholder is not a layer:
        the stages' KV-layer counts, which the disaggregated KV handoff sums, add up to 1.
        """
        context = self._get_context_for_stage_layer_types(([Symbols.ATTENTION], [Symbols.MLP]))
        rank = parallel_state.get_pipeline_model_parallel_rank()
        assert context.layer_map == ({0: 0} if rank == 0 else {})
        assert context.num_attention_layers == (1 if rank == 0 else 0)
        assert context.num_kv_cache_planes == 1
        assert context.memory_buffer.shape[1] == 1

        stage_counts = torch.tensor(
            [context.kv_block_allocator.pool_size, context.num_attention_layers],
            device="cuda",
            dtype=torch.long,
        )
        gathered = [torch.zeros_like(stage_counts) for _ in range(2)]
        torch.distributed.all_gather(
            gathered, stage_counts, group=parallel_state.get_pipeline_model_parallel_group()
        )
        assert len({t[0].item() for t in gathered}) == 1
        assert sum(t[1].item() for t in gathered) == 1

    @pytest.mark.internal
    @rounder_override(64)
    def test_pipeline_without_attention_layers_is_rejected_on_every_stage(self):
        """A model with no KV-cache layer on any stage is still rejected, by every stage."""
        with pytest.raises(NotImplementedError, match="with no attention is not supported"):
            self._get_context_for_stage_layer_types(([Symbols.MLP], [Symbols.MLP]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer log-probs need CUDA")
@pytest.mark.parametrize(
    "top_k,top_p,finite_counts",
    [
        ([0, 0, 0], [0.0, 1.0, 1.0], [None, None, None]),  # all no-op: fast path
        ([4, 0], [0.0, 1.0], [4, None]),  # mixed batch: per-row repair
    ],
)
def test_flashinfer_no_op_filter_rows_get_exact_log_softmax(top_k, top_p, finite_counts):
    """No-op rows bypass the renorm kernels (finite_count None = exact log_softmax row)."""
    pytest.importorskip("flashinfer")
    torch.manual_seed(0)
    n = len(top_k)
    logits = torch.randn(n, 64, device="cuda", dtype=torch.float32)
    temperature = torch.ones(n)
    top_k = torch.tensor(top_k, dtype=torch.int32)
    top_p = torch.tensor(top_p)
    is_greedy = torch.zeros(n, dtype=torch.bool)
    context = SimpleNamespace(
        gpu_view=SimpleNamespace(
            temperature=temperature.cuda(),
            top_k=top_k.cuda(),
            top_p=top_p.cuda(),
            is_greedy=is_greedy.cuda(),
        ),
        active_request_metadata={
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "is_greedy": is_greedy,
        },
        total_request_count=n,
        paused_request_count=0,
    )
    # Bind the real flags so the test exercises the production fast-path gate.
    context.active_sampling_filter_flags = lambda count=None: (
        DynamicInferenceContext.active_sampling_filter_flags(context, count)
    )

    backend = FlashInferSampling(64, torch.Generator(device="cuda"))
    log_probs = backend.log_probs_kernel(logits, context)
    expected = torch.log_softmax(logits, dim=-1)
    for row, finite_count in enumerate(finite_counts):
        if finite_count is None:
            assert torch.equal(log_probs[row], expected[row])
        else:
            assert int(torch.isfinite(log_probs[row]).sum()) == finite_count


@pytest.mark.single_rank
@pytest.mark.parametrize(
    "no_top_k,no_top_p,top_k,top_p,expected_kernel",
    [
        (True, True, [0, 0], [0.0, 0.0], "sampling_from_logits"),
        (True, False, [0, 0], [0.9, 0.0], "top_p_sampling_from_probs"),
        (False, True, [5, 0], [0.0, 0.0], "top_k_sampling_from_probs"),
        (False, False, [5, 0], [0.0, 0.9], "top_k_top_p_sampling_from_logits"),
    ],
)
def test_flashinfer_sample_kernel_dispatch(
    monkeypatch, no_top_k, no_top_p, top_k, top_p, expected_kernel
):
    """Filter flags pick the right kernel; an unfiltered batch avoids the CDF kernels.

    The probability-CDF kernels' fp32 fallback can emit the last positive-probability
    vocab id (~1e-6 of draws), so the unfiltered batch must use `sampling_from_logits`.
    """
    kernels = (
        "sampling_from_logits",
        "sampling_from_probs",
        "top_p_sampling_from_probs",
        "top_k_sampling_from_probs",
        "top_k_top_p_sampling_from_logits",
    )
    vocab_size = 16
    n = len(top_k)
    fake = mock.MagicMock()
    for name in kernels:
        getattr(fake.sampling, name).return_value = torch.zeros(n, dtype=torch.int32)
    monkeypatch.setattr("megatron.core.inference.sampling.flashinfer_sampling.flashinfer", fake)

    metadata = {
        "temperature": torch.ones(n),
        "top_k": torch.tensor(top_k, dtype=torch.int32),
        "top_p": torch.tensor(top_p),
        "is_greedy": torch.zeros(n, dtype=torch.bool),
    }
    context = SimpleNamespace(
        gpu_view=SimpleNamespace(**metadata),
        active_request_metadata=metadata,
        total_request_count=n,
        paused_request_count=0,
    )
    rng = torch.Generator()
    backend = FlashInferSampling(vocab_size, rng)
    logits = torch.randn(n, vocab_size, dtype=torch.float32)
    sampled = backend.sample_kernel(logits, n, context, no_top_k=no_top_k, no_top_p=no_top_p)

    assert sampled.dtype == torch.int64
    for name in kernels:
        assert getattr(fake.sampling, name).call_count == (1 if name == expected_kernel else 0)

    args, kwargs = getattr(fake.sampling, expected_kernel).call_args
    assert kwargs["generator"] is rng
    assert kwargs["deterministic"] is True
    if expected_kernel.endswith("from_logits"):
        # Logits kernels receive the temperature-scaled logits, never a softmax.
        assert torch.equal(args[0], logits)
    else:
        # Probability kernels receive normalized rows.
        assert torch.allclose(args[0].sum(dim=-1), torch.ones(n))

    # Per-row no-op sentinels map to the kernels' keep-everything values.
    expected_safe = {
        "top_p_sampling_from_probs": [torch.tensor([0.9, 1.0])],
        "top_k_sampling_from_probs": [torch.tensor([5, vocab_size], dtype=torch.int32)],
        "top_k_top_p_sampling_from_logits": [
            torch.tensor([5, vocab_size], dtype=torch.int32),
            torch.tensor([1.0, 0.9]),
        ],
    }
    for safe_arg, expected in zip(args[1:], expected_safe.get(expected_kernel, [])):
        assert torch.equal(safe_arg, expected)


# FlashInfer fused RoPE shapes, as (head_dim, rotary_dim, interleaved).
# Rotated exactly by FlashInfer 0.7: whole vectors in the NeoX half / interleaved span.
_FUSED_ROPE_KERNEL_SHAPES = [
    (32, 32, False),
    (96, 96, False),
    (64, 64, False),
    (64, 16, False),
    (128, 48, False),
    (32, 16, True),
]
# Generic-kernel NeoX with rotary_dim % 32 == 16: FlashInfer silently mis-rotates lanes R/2..R/2+7.
_FUSED_ROPE_SILENT_SHAPES = [
    (32, 16, False),
    (48, 48, False),
    (80, 80, False),
    (96, 48, False),
    (112, 112, False),
]
# Generic-kernel interleaved with rotary_dim % 16 == 8: the last vector races with other stores.
_FUSED_ROPE_RACY_SHAPES = [(16, 8, True), (96, 24, True)]
# NeoX with rotary_dim % 16 != 0 (misaligned partner load), and interleaved with rotary_dim ==
# head_dim == 8 (mod 16) (16-byte store past the output) can leave a sticky CUDA error.
_FUSED_ROPE_FAULT_SHAPES = [(72, 72, False), (96, 24, False), (128, 40, False), (72, 72, True)]


def _rope_id(shape):
    head_dim, rotary_dim, interleaved = shape
    return f"D{head_dim}-R{rotary_dim}-{'interleaved' if interleaved else 'neox'}"


def _fused_rope_error(head_dim, rotary_dim, interleaved):
    """Run `apply_fused_qk_rotary_emb` on one shape; None if it matches an fp64 rotation.

    Three query and two key heads are views of one buffer, with 4 of 6 token rows active.
    """
    dtype = torch.bfloat16
    positions = torch.tensor([3, 0, 3, 1], device="cuda")
    angles = torch.arange(2 * rotary_dim, device="cuda", dtype=torch.float64).view(4, -1) / 7
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float()
    generator = torch.Generator(device="cuda").manual_seed(0)
    storage = torch.rand(6, 1, 5, head_dim, generator=generator, device="cuda") * 2 - 1
    storage = storage.to(dtype)
    query, key = storage[:, :, :3], storage[:, :, 3:]
    context = SimpleNamespace(
        use_flashinfer_fused_rope=True,
        padded_active_token_count=4,
        gpu_view=SimpleNamespace(token_to_pos_ids=positions),
    )
    config = SimpleNamespace(rotary_interleaved=interleaved)
    outputs = DynamicInferenceContext.apply_fused_qk_rotary_emb(
        context, query, key, cos_sin, config
    )

    phase = torch.polar(torch.ones_like(angles), angles)[positions, None, None]
    lane_error = torch.zeros(head_dim, dtype=torch.float64, device="cuda")
    for original, actual in zip((query, key), outputs):
        rotary, tail = original[:4, ..., :rotary_dim].double(), original[:4, ..., rotary_dim:]
        if interleaved:
            pairs = rotary.unflatten(-1, (-1, 2))
        else:
            pairs = torch.stack(rotary.chunk(2, dim=-1), dim=-1)
        expected = torch.view_as_real(torch.view_as_complex(pairs.contiguous()) * phase)
        expected = expected.flatten(-2) if interleaved else expected.transpose(-1, -2).flatten(-2)
        expected = torch.cat((expected, tail.double()), dim=-1)
        lane_error = torch.maximum(lane_error, (actual.double() - expected).abs().amax((0, 1, 2)))
    wrong = torch.nonzero(lane_error > 2 * torch.finfo(dtype).eps).flatten().tolist()
    if not wrong:
        return None
    shape = _rope_id((head_dim, rotary_dim, interleaved))
    return f"{shape}: lanes {wrong} off by up to {lane_error.max():.3f}"


def test_flashinfer_fused_rope_supports():
    """The shape predicate admits the shapes FlashInfer rotates exactly and nothing else."""
    supported = _FUSED_ROPE_KERNEL_SHAPES + [(160, 160, False), (80, 32, False), (256, 64, False)]
    unsupported = (
        _FUSED_ROPE_SILENT_SHAPES
        + _FUSED_ROPE_RACY_SHAPES
        + _FUSED_ROPE_FAULT_SHAPES
        + [(16, 16, False), (16, 8, False), (40, 40, False), (80, 40, True), (20, 20, False)]
    )
    for shape in supported:
        assert dynamic_context.flashinfer_fused_rope_supports(*shape), _rope_id(shape)
    for shape in unsupported:
        assert not dynamic_context.flashinfer_fused_rope_supports(*shape), _rope_id(shape)


def _flashinfer_rope_shapes():
    """Every shape the predicate sends to FlashInfer: head dims up to 256 in steps of 8 and
    512, at rotary_percent 1, 0.5 and 0.25, in both layouts."""
    shapes = []
    for head_dim in [*range(8, 257, 8), 512]:
        for rotary_dim in sorted({head_dim, head_dim // 2, head_dim // 4}):
            for interleaved in (False, True):
                shape = (head_dim, rotary_dim, interleaved)
                if rotary_dim % 2 == 0 and dynamic_context.flashinfer_fused_rope_supports(*shape):
                    shapes.append(shape)
    return shapes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer fused RoPE needs CUDA")
@pytest.mark.parametrize(
    "shape",
    _FUSED_ROPE_KERNEL_SHAPES + _FUSED_ROPE_SILENT_SHAPES + _FUSED_ROPE_RACY_SHAPES,
    ids=_rope_id,
)
def test_flashinfer_fused_rope_matches_fp64_rotation(shape):
    """Every head shape is rotated exactly: by FlashInfer where it can, in fp32 otherwise."""
    assert dynamic_context.HAVE_FLASHINFER, "FlashInfer is not installed"
    kernel = dynamic_context.flashinfer.rope.apply_rope_with_cos_sin_cache
    with mock.patch.object(
        dynamic_context.flashinfer.rope, "apply_rope_with_cos_sin_cache", wraps=kernel
    ) as spy:
        error = _fused_rope_error(*shape)
    assert error is None, error
    assert spy.call_count == int(shape in _FUSED_ROPE_KERNEL_SHAPES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer fused RoPE needs CUDA")
def test_flashinfer_fused_rope_kernel_shapes_match_fp64_rotation():
    """FlashInfer rotates every shape the predicate sends it exactly.

    The predicate encodes one FlashInfer release's vector widths and kernel dispatch; a release
    that changes either breaks some of these shapes.
    """
    assert dynamic_context.HAVE_FLASHINFER, "FlashInfer is not installed"
    shapes = _flashinfer_rope_shapes()
    kernel = dynamic_context.flashinfer.rope.apply_rope_with_cos_sin_cache
    with mock.patch.object(
        dynamic_context.flashinfer.rope, "apply_rope_with_cos_sin_cache", wraps=kernel
    ) as spy:
        errors = [error for shape in shapes if (error := _fused_rope_error(*shape))]
    assert not errors, f"FlashInfer {dynamic_context.flashinfer.__version__}:\n" + "\n".join(errors)
    assert spy.call_count == len(shapes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer fused RoPE needs CUDA")
def test_flashinfer_fused_rope_fault_shapes_run():
    """Shapes FlashInfer would fault on run and rotate exactly.

    A misaligned access leaves a sticky CUDA error, so the shapes run in a child process.
    """
    assert dynamic_context.HAVE_FLASHINFER, "FlashInfer is not installed"
    script = (
        "import sys\n"
        "from tests.unit_tests.inference.contexts.test_dynamic_context import (\n"
        "    _FUSED_ROPE_FAULT_SHAPES,\n"
        "    _fused_rope_error,\n"
        ")\n"
        "errors = [_fused_rope_error(*shape) for shape in _FUSED_ROPE_FAULT_SHAPES]\n"
        "sys.exit('\\n'.join(error for error in errors if error) or None)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
