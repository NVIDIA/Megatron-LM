# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for Generalized Tensor Parallelism (GTP).

Scope: sharding math, module wiring, and behavior/regression guards. End-to-end fwd/bwd/loss/grad,
fp8, and checkpoint correctness live in the integration tests (test_gtp_loss_correctness,
test_gtp_grad_correctness, test_attention_gtp, test_mamba_gtp, test_moe_egtp,
test_gtp_fp8_param_gather, test_gtp_dcp), so low-level plumbing smoke tests are not duplicated here.

Test groups
-----------
- TestGTPSharding            - wrap_module_params_gtp: shard content + padding
- TestWrapModuleParams       - wrap_module_params_gtp: param replacement + weight_list
- TestLinearGTP / TestLayerNormLinearGTP / TestGroupedLinearGTP - single-layer fwd/bwd
- TestGTPPrefetchChain       - linked-list next_w/prev_w wiring
- TestGTPWgradRS             - wgrad reduce-scatter shape + multi-layer deferred path
- TestGTPMicrobatches        - output consistency across microbatches
- TestMXFP8LinearGTP         - Linear + MXFP8 recipe: quantized shard setup, fwd/bwd, padding
- TestGTPGroupSizeOne        - wrap_module_params_gtp no-op when gtp_remat_group.size()==1
- TestGTPPrefetchDisabled    - weight_prefetch=False single-pass forward
- TestFuseWgradAccumulation  - fuse_wgrad_accumulation=True: wgrad -> main_grad
- TestGTPGradAccumHook       - main_grad updated after reduce-scatter backward
- TestWaitAsyncCommsFallback - inline-accumulation fallback when _wgrad_rs_handle is None
- TestGTPDDPBucketAlignment  - GTP/regular DDP bucket ends padded for dist-opt alignment
- TestGTPDDPGradReadyWiring  - GTP params drive DDP grad-ready via the manual hook, not autograd
- TestGTPWeightCacheSchedulingDomain - cache reuse stays within one chain/process-group domain
- TestGTPBufferReuse         - weight readiness and persistent eager wgrad ring reuse
- TestGTPGraphWgradRing       - partial-CG wgrad ring ownership and RS-input correctness
- TestGTPCountZerosExcludesPadding - real distributed optimizer: count_zeros_fp32 must not
                                count structural alignment-padding rows as zero gradient

Multi-GPU tests skip when ``torch.distributed.get_world_size()`` != the required world size (4).
"""

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import transformer_engine.pytorch as te
from transformer_engine.pytorch import fp8_autocast
from transformer_engine.pytorch.quantized_tensor import QuantizedTensor

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp_module
import megatron.core.tensor_parallel.gtp_cuda_graphs as gtp_cuda_graphs
import megatron.core.tensor_parallel.gtp_eager_wgrad as gtp_eager_wgrad
import megatron.core.transformer.cuda_graphs as cuda_graphs_module
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTPChain,
    GTPShardedParam,
    GTPWeightCache,
    wrap_module_params_gtp,
)
from megatron.core.tensor_parallel.gtp_cuda_graphs import preserve_gtp_prefetch_state
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _make_gtp_linear,
    _make_gtp_remat_grouped_linear,
    _requires_multi_gpu,
    _requires_mxfp8,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)


class _FakeGroup:
    """Minimal mock for a dist process group — used in single-process unit tests."""

    def __init__(self, size=1, rank=0):
        self._size = size
        self._rank = rank
        self.group_name = f"fake_group_{id(self)}"

    def size(self):
        return self._size

    def rank(self):
        return self._rank


class TestGTPWeightCacheSchedulingDomain:
    @staticmethod
    def _make_param(group, chain_id):
        param = GTPShardedParam(torch.zeros(4, 4, device="cuda"))
        param.group = group
        param.chain_id = chain_id
        return param

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event test")
    def test_cache_reuse_isolated_by_chain_and_process_group(self):
        cache = GTPWeightCache()
        group = _FakeGroup(size=2)
        other_group = _FakeGroup(size=2)

        first = self._make_param(group, GTPChain.UNGRAPHED.value)
        second = self._make_param(group, GTPChain.UNGRAPHED.value)
        first_ticket = cache.reserve(first, torch.bfloat16, fwd=True)
        first_buffer = cache.get(first_ticket)
        cache.release(first_ticket)
        second_ticket = cache.reserve(second, torch.bfloat16, fwd=True)
        assert cache.get(second_ticket) is first_buffer
        cache.release(second_ticket)

        graphed = self._make_param(group, GTPChain.GRAPHED.value)
        graphed_ticket = cache.reserve(graphed, torch.bfloat16, fwd=True)
        assert cache.get(graphed_ticket) is not first_buffer

        other = self._make_param(other_group, GTPChain.UNGRAPHED.value)
        other_ticket = cache.reserve(other, torch.bfloat16, fwd=True)
        assert cache.get(other_ticket) is not first_buffer

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event test")
    def test_released_rs_output_is_not_reused_by_its_previous_owner(self):
        """Releasing an eager RS output gives up the ticket's ownership: once another ticket
        has acquired the buffer, the first ticket's next get() returns a different buffer.
        """
        cache = GTPWeightCache()
        group = _FakeGroup(size=2)
        a = self._make_param(group, GTPChain.UNGRAPHED.value)
        b = self._make_param(group, GTPChain.UNGRAPHED.value)
        a_ticket = cache.reserve(a, torch.float32, fwd=False, reduce_scatter=True)
        b_ticket = cache.reserve(b, torch.float32, fwd=False, reduce_scatter=True)
        a_buffer = cache.get(a_ticket)
        cache.release(a_ticket)
        assert cache.get(b_ticket) is a_buffer, "B should acquire the buffer A released"
        assert cache.get(a_ticket) is not a_buffer, "A reused the buffer B now owns"
        assert cache.get(b_ticket) is a_buffer, "B lost the buffer it owns"


def _worker_sharding_aligned(rank, world_size, port):
    K, M = world_size * 32, 16  # K divisible by 16*world_size → no padding
    full_weight = torch.arange(K * M, dtype=torch.float32).reshape(K, M).cuda()
    dist.broadcast(full_weight, src=0)

    gtp_remat_group = dist.new_group(list(range(world_size)))
    mod = nn.Module()
    mod.weight = nn.Parameter(full_weight.clone(), requires_grad=False)
    wrap_module_params_gtp(mod, ["weight"], gtp_remat_group)
    shard = mod.weight

    rows_per_rank = K // world_size
    assert shard.shape == (rows_per_rank, M), f"rank {rank}: unexpected shape {shard.shape}"
    assert shard.pad_length == 0
    expected = full_weight[rank * rows_per_rank : (rank + 1) * rows_per_rank]
    assert torch.allclose(shard.data, expected), f"rank {rank}: shard content mismatch"


def _worker_sharding_padding(rank, world_size, port):
    alignment = 16 * world_size
    K = alignment - 1  # deliberately unaligned
    M = 16
    full_weight = torch.ones(K, M, dtype=torch.float32).cuda()
    dist.broadcast(full_weight, src=0)

    gtp_remat_group = dist.new_group(list(range(world_size)))
    mod = nn.Module()
    mod.weight = nn.Parameter(full_weight.clone(), requires_grad=False)
    wrap_module_params_gtp(mod, ["weight"], gtp_remat_group)
    shard = mod.weight

    padded_K = alignment
    rows_per_rank = padded_K // world_size

    if rank == world_size - 1:
        assert shard.pad_length > 0
        # The shard tensor holds only the real rows; get_padded_shard() appends zero rows.
        padded = shard.get_padded_shard()
        assert (
            padded.shape[0] == rows_per_rank
        ), f"rank {rank}: expected padded shard {rows_per_rank} rows, got {padded.shape[0]}"
        n_real = K - rank * rows_per_rank
        assert torch.all(padded[n_real:] == 0), "Padding rows must be zero"
    else:
        # pad_length is set globally on every rank's shard (slicer attaches the
        # global padding amount), so we don't assert anything about it here —
        # only the last rank's shard contains the actual padding rows.
        assert (
            shard.shape[0] == rows_per_rank
        ), f"rank {rank}: expected {rows_per_rank} rows, got {shard.shape[0]}"


class TestGTPSharding:
    def test_aligned_shard_content(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_sharding_aligned, 4)

    def test_unaligned_shard_padding(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_sharding_padding, 4)


# ---------------------------------------------------------------------------
# wrap_module_params_gtp: param replacement and GroupedLinear weight_list
# ---------------------------------------------------------------------------


def _worker_linear_param_replaced(rank, world_size, port):
    in_f, out_f = 64, 128
    gtp_remat_group = dist.new_group(list(range(world_size)))
    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group)
    w = layer.weight
    assert isinstance(w, GTPShardedParam), "weight must be GTPShardedParam"
    assert w.shape == (out_f // world_size, in_f), f"unexpected shard shape {w.shape}"
    assert w.group is gtp_remat_group


def _worker_grouped_weight_list(rank, world_size, port):
    num_gemms, in_f, out_f = 3, 32, 64
    gtp_remat_group = dist.new_group(list(range(world_size)))
    layer = _make_gtp_remat_grouped_linear(num_gemms, in_f, out_f, gtp_remat_group)
    w0 = layer.weight0
    assert isinstance(w0, GTPShardedParam)
    assert w0.weight_list is not None
    assert len(w0.weight_list) == num_gemms
    assert [w.expert_idx for w in w0.weight_list] == list(range(num_gemms))


class TestWrapModuleParams:
    def test_linear_weight_replaced(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_linear_param_replaced, 4)

    def test_grouped_linear_weight_list(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_grouped_weight_list, 4)


# ---------------------------------------------------------------------------
# Linear forward/backward numerical correctness
# ---------------------------------------------------------------------------


def _worker_linear_correctness(rank, world_size, port):
    """GTP output == (all-gathered weight) @ input, and dX matches."""
    torch.manual_seed(0)
    batch, in_f, out_f = 16, 64, 128  # out_f % (16*world_size)==0 → no padding
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

    # Reconstruct full weight from shards (all-gather)
    shard = layer.weight.data.clone()
    all_shards = [torch.zeros_like(shard) for _ in range(world_size)]
    dist.all_gather(all_shards, shard, group=gtp_remat_group)
    full_weight = torch.cat(all_shards, dim=0).float()[:out_f]  # strip any padding

    # Shared input across ranks
    inp = torch.randn(batch, in_f, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)

    inp_gtp = inp.clone().requires_grad_(True)
    inp_ref = inp.clone().requires_grad_(True)

    # GTP_remat forward
    out_gtp = layer(inp_gtp, is_first_microbatch=True)

    # Reference forward
    out_ref = inp_ref.float() @ full_weight.T
    out_ref = out_ref.to(dtype)

    assert out_gtp.shape == out_ref.shape, f"Shape mismatch {out_gtp.shape} vs {out_ref.shape}"
    assert torch.allclose(
        out_gtp.float(), out_ref.float(), atol=1e-5, rtol=1e-5
    ), f"Output mismatch max_diff={(out_gtp.float()-out_ref.float()).abs().max():.4f}"

    # wgrad RS path always accumulates into main_grad; allocate before backward.
    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=dtype, device="cuda")

    # Backward: compare input gradient
    grad_out = torch.randn_like(out_gtp)
    dist.broadcast(grad_out, src=0)
    out_gtp.backward(grad_out)
    out_ref.backward(grad_out.float())

    assert inp_gtp.grad is not None
    assert torch.allclose(
        inp_gtp.grad.float(), inp_ref.grad.float(), atol=1e-5, rtol=1e-5
    ), f"dX mismatch max_diff={(inp_gtp.grad.float()-inp_ref.grad.float()).abs().max():.4f}"


class TestLinearGTP:
    def test_forward_backward_correctness(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_linear_correctness, 4)


# ---------------------------------------------------------------------------
# LayerNormLinear forward/backward smoke test
# ---------------------------------------------------------------------------


def _worker_layernorm_linear(rank, world_size, port):
    torch.manual_seed(0)
    seq, batch, in_f, out_f = 4, 2, 64, 128
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = te.LayerNormLinear(
        in_features=in_f, out_features=out_f, bias=False, params_dtype=dtype, device="cuda"
    )
    # TE construction is GTP-agnostic: gtp_remat_size (forward-gather gate) is stamped and the
    # BF16 weight is sliced post-init (Megatron side).
    layer.gtp_remat_size = gtp_remat_group.size()
    wrap_module_params_gtp(layer, layer.weight_names, gtp_remat_group)
    assert isinstance(layer.weight, GTPShardedParam)

    inp = torch.randn(seq, batch, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    out = layer(inp, is_first_microbatch=True)
    assert out.shape == (seq, batch, out_f), f"unexpected output shape {out.shape}"

    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=dtype, device="cuda")
    out.sum().backward()
    assert inp.grad is not None and inp.grad.shape == inp.shape


class TestLayerNormLinearGTP:
    def test_forward_backward(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_layernorm_linear, 4)


# ---------------------------------------------------------------------------
# Megatron linear: the wgrad handed to the reduce-scatter carries main_grad's dtype
# ---------------------------------------------------------------------------


def _worker_wgrad_rs_dtype(rank, world_size, port):
    """With an FP32 main_grad, the gtp_remat reduce-scatter must run in FP32, not the compute dtype.

    Guards a SILENT failure: a bf16 wgrad makes the RS round at every rank, which leaves gradients
    finite and merely less precise, so the value-based tests here pass either way.

    Covers Megatron's linear (layers.py); TE types its wgrad from main_grad via grad_buffer().
    """
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTPShardedParam
    from megatron.core.tensor_parallel.gtp_api import wrap_module_params_gtp
    from megatron.core.tensor_parallel.layers import (
        linear_with_grad_accumulation_and_async_allreduce,
    )

    torch.manual_seed(0)
    batch, in_f, out_f = 16, 64, 128  # out_f % (16*world_size)==0 -> no padding
    layer = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16, device="cuda")
    wrap_module_params_gtp(layer, ["weight"], dist.new_group(list(range(world_size))))
    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=torch.float32, device="cuda")

    seen = []
    captured = []
    original = GTPShardedParam.wgrad_reduce_scatter

    def recording_rs(self, wgrad, nvtx_label=None):
        seen.append(wgrad.dtype)
        captured.append(wgrad.detach().float().clone())
        return original(self, wgrad, nvtx_label=nvtx_label)

    try:
        GTPShardedParam.wgrad_reduce_scatter = recording_rs
        inp = torch.randn(batch, in_f, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        linear_with_grad_accumulation_and_async_allreduce(
            input=inp,
            weight=layer.weight,
            bias=None,
            gradient_accumulation_fusion=True,
            allreduce_dgrad=False,
            sequence_parallel=False,
            gtp_remat_size=world_size,
        ).sum().backward()
    finally:
        GTPShardedParam.wgrad_reduce_scatter = original

    # Every rank asserts: the tally is rank-local.
    assert seen, "wgrad_reduce_scatter was never reached -- the weight is not GTP-sharded"
    assert set(seen) == {torch.float32}, (
        f"gtp_remat reduce-scatter ran in {set(seen)} with an FP32 main_grad. The wgrad must carry "
        f"main_grad's dtype, or the cross-rank sum rounds before main_grad ever sees it."
    )
    # The widened branch is the only caller of _wgrad_gemm here, so pin the VALUE too: a wrong
    # layout/operand order would still be FP32 and still reduce-scatter cleanly. grad_output is
    # all ones (loss = .sum()), so every wgrad row is just the input column sum -- computed in
    # FP32 without a GEMM, the reference carries no BF16 rounding and the tolerance stays tight.
    expected = inp.detach().float().sum(dim=0).expand(out_f, in_f)
    torch.testing.assert_close(captured[0], expected, rtol=1e-5, atol=1e-4)


class TestGTPWgradRSDtype:
    def test_wgrad_rs_follows_main_grad_dtype(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_wgrad_rs_dtype, 4)


# ---------------------------------------------------------------------------
# GroupedLinear forward/backward smoke test
# ---------------------------------------------------------------------------


def _worker_grouped_linear(rank, world_size, port, num_gemms):
    torch.manual_seed(0)
    in_f, out_f, total_tokens = 32, 64, num_gemms * 4
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_remat_grouped_linear(num_gemms, in_f, out_f, gtp_remat_group, dtype)
    assert isinstance(layer.weight0, GTPShardedParam)

    m_splits = [total_tokens // num_gemms] * num_gemms
    m_splits[-1] += total_tokens - sum(m_splits)

    inp = torch.randn(total_tokens, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    out = layer(inp, m_splits=m_splits, is_first_microbatch=True)
    assert out.shape == (total_tokens, out_f), f"unexpected output shape {out.shape}"

    for i in range(num_gemms):
        w = getattr(layer, f"weight{i}")
        w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")
    out.sum().backward()
    assert inp.grad is not None and inp.grad.shape == inp.shape


class TestGroupedLinearGTP:
    @pytest.mark.parametrize("num_gemms", [2, 4])
    def test_forward_backward(self, num_gemms):
        _requires_multi_gpu(4)
        _run_distributed(_worker_grouped_linear, 4, num_gemms)


def _worker_ops_grouped_linear(rank, world_size, port, num_gemms):
    """GTP on the fusible-op ``te.ops.GroupedLinear`` -- the unfused fallback path (run standalone,
    so no op fusion). Exercises materialize (fwd/bwd all-gather) + wgrad reduce-scatter wiring in
    transformer_engine/pytorch/ops/basic/grouped_linear.py."""
    torch.manual_seed(0)
    in_f, out_f, total_tokens = 32, 64, num_gemms * 4
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    op = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device="cuda", dtype=dtype)
    op.gtp_remat_size = gtp_remat_group.size()
    wrap_module_params_gtp(
        op, [f"weight{i}" for i in range(num_gemms)], gtp_remat_group, is_grouped=True
    )
    assert isinstance(op.weight0, GTPShardedParam)

    m_splits = [total_tokens // num_gemms] * num_gemms
    m_splits[-1] += total_tokens - sum(m_splits)
    split_sizes = torch.tensor(m_splits, dtype=torch.int64, device="cuda")

    inp = torch.randn(total_tokens, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    out = op(inp, split_sizes)
    assert out.shape == (total_tokens, out_f), f"unexpected output shape {out.shape}"

    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")
        # DDP initializes this on every param; the backward wgrad-fusion path sets it True and
        # returns None to autograd (real grad is reduce-scattered into main_grad).
        w.grad_added_to_main_grad = False
    out.sum().backward()
    assert inp.grad is not None and inp.grad.shape == inp.shape
    # The wgrad reduce-scatter wrote each per-expert shard's gradient into main_grad (the gradient
    # of record for GTP), and flagged it as accumulated for DDP readiness.
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        assert w.grad_added_to_main_grad is True
        assert w.main_grad.shape == w.shape
        assert torch.count_nonzero(w.main_grad) > 0, f"weight{i} main_grad not populated by RS"


class TestOpsGroupedLinearGTP:
    """GTP on the fusible-op ``te.ops.GroupedLinear`` (the unfused fallback for grouped-MLP)."""

    @pytest.mark.parametrize("num_gemms", [2, 4])
    def test_forward_backward(self, num_gemms):
        _requires_multi_gpu(4)
        _run_distributed(_worker_ops_grouped_linear, 4, num_gemms)


# ---------------------------------------------------------------------------
# Prefetch chain: next_w / prev_w wiring after first forward pass
# ---------------------------------------------------------------------------


def _worker_chain_wired(rank, world_size, port):
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    l0 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    l1 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

    inp = torch.randn(4, in_f, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)

    # First forward pass builds the linked list
    l0(inp, is_first_microbatch=True)
    l1(inp, is_first_microbatch=True)

    w0, w1 = l0.weight, l1.weight
    assert w0.next_w is w1, "w0.next_w should point to w1"
    assert w1.prev_w is w0, "w1.prev_w should point back to w0"
    assert w1.next_w is None
    assert w0.prev_w is None


def _worker_chain_async_prefetch(rank, world_size, port):
    """On the second forward pass, w1 should be in DATA_READY before its forward runs."""
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    l0 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    l1 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

    inp = torch.randn(4, in_f, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)

    # First pass builds chain, second pass uses async prefetch
    for _ in range(2):
        out = l0(inp, is_first_microbatch=True) + l1(inp, is_first_microbatch=True)
    assert torch.isfinite(out).all(), "Non-finite output on second pass"


class TestGTPPrefetchChain:
    def test_chain_wired_after_first_pass(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_chain_wired, 4)

    def test_async_prefetch_second_pass(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_chain_async_prefetch, 4)


class TestGroupedExpertChainClassification:
    """Routed grouped experts get their own per-role homogeneous prefetch chains
    (one-block-ahead), while sharing a single IB stream. Pure classification logic,
    no GPU/distributed needed."""

    FC1 = "decoder.layers.3.mlp.experts.linear_fc1.weight0"
    FC2 = "decoder.layers.3.mlp.experts.linear_fc2.weight0"
    SHARED = "decoder.layers.3.mlp.shared_experts.linear_fc1.weight"
    MIXER = "decoder.layers.3.mixer.in_proj.weight"

    def teardown_method(self, method):
        # Restore the module default so other tests see a clean CG config.
        gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")

    def test_ungraphed_moe_splits_fc1_fc2_into_own_chains(self):
        gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")
        c1 = gtp_module._classify_param_chain(self.FC1)
        c2 = gtp_module._classify_param_chain(self.FC2)
        assert c1 == "GTP_remat_grouped_fc1_ungraphed", c1
        assert c2 == "GTP_remat_grouped_fc2_ungraphed", c2
        # Separate linked-list chains so next_w links consecutive MoE layers (one-block-ahead).
        assert c1 != c2
        # Removed from the general chain; other layer kinds are unaffected.
        assert gtp_module._classify_param_chain(self.SHARED) == "GTP_ungraphed"
        assert gtp_module._classify_param_chain(self.MIXER) == "GTP_ungraphed"

    def test_fc1_fc2_share_one_ib_stream(self):
        gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")
        group = object()  # same EGTP group for both roles
        c1 = gtp_module._classify_param_chain(self.FC1)
        c2 = gtp_module._classify_param_chain(self.FC2)
        # Distinct chains but ONE shared IB stream (serialize fc1 then fc2).
        assert gtp_module._stream_key(c1, group) == gtp_module._stream_key(c2, group)
        # Distinct from the general ungraphed chain's stream.
        assert gtp_module._stream_key(c1, group) != gtp_module._stream_key("GTP_ungraphed", group)

    @pytest.mark.parametrize(
        "impl,scope", [("local", {"moe"}), ("local", []), ("full_iteration", [])]
    )
    def test_graphed_moe_splits_fc1_fc2_into_own_chains(self, impl, scope):
        gtp_module.set_cuda_graph_modules(scope, cuda_graph_impl=impl)
        c1 = gtp_module._classify_param_chain(self.FC1)
        c2 = gtp_module._classify_param_chain(self.FC2)
        assert c1 == "GTP_remat_grouped_fc1_graphed"
        assert c2 == "GTP_remat_grouped_fc2_graphed"
        assert c1 in gtp_module.get_graphed_chain_ids()
        assert c2 in gtp_module.get_graphed_chain_ids()
        assert gtp_module._stream_key(c1, None) == gtp_module._stream_key(c2, None)
        assert gtp_module._stream_key(c1, None) != gtp_module._stream_key(
            "GTP_remat_grouped_fc1_ungraphed", None
        )

    def test_graphness_helpers(self):
        # Built-in chains have metadata even before model classification.
        assert not gtp_module._chain_is_graphed("GTP_remat_grouped_fc1_ungraphed")
        assert not gtp_module._chain_is_graphed("GTP_ungraphed")
        assert gtp_module._chain_is_graphed("GTP_graphed")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GTPShardedParam requires CUDA")
class TestLatentProjectionChainClassification:
    """Classify opted-in latent projections through the public GTP chain API."""

    FC1 = "decoder.layers.3.mlp.fc1_latent_proj.weight"
    FC2 = "decoder.layers.3.mlp.fc2_latent_proj.weight"

    def teardown_method(self, method):
        gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")
        gtp_module.reset_gtp_state()

    def _chains(self, *, cuda_graph_modules=None, cuda_graph_impl="none"):
        params = tuple(GTPShardedParam(torch.zeros(1, device="cuda")) for _ in range(2))
        assert all(isinstance(param, GTPShardedParam) for param in params)

        class _Model:
            def named_parameters(_self):
                return iter(zip((self.FC1, self.FC2), params))

        gtp_module.classify_gtp_remat_chains(
            _Model(), cuda_graph_modules=cuda_graph_modules, cuda_graph_impl=cuda_graph_impl
        )
        assert params[0].chain_id == params[1].chain_id
        return tuple(gtp_module._chain_is_graphed(param.chain_id) for param in params)

    def test_eager_latent_projections_are_ungraphed(self):
        assert self._chains() == (False, False)

    def test_local_router_captures_both_latent_projections(self):
        chains = self._chains(cuda_graph_modules={"moe_router"}, cuda_graph_impl="local")
        assert chains == (True, True)

    def test_unrelated_local_scope_leaves_latent_projections_ungraphed(self):
        chains = self._chains(cuda_graph_modules={"mamba", "attn"}, cuda_graph_impl="local")
        assert chains == (False, False)


class TestGroupedDoubleBuffer:
    """One-block-ahead grouped chains must double-buffer: consecutive MoE layers get distinct
    gather buffers (else prefetching layer N+1 clobbers layer N's in-use weight). Pure cache-key
    logic, no GPU/distributed needed."""

    class _Fake:
        _unsharded_shape_padded = (128, 256)
        expert_idx = 0

        def __init__(self, chain_id):
            self.chain_id = chain_id
            self.group = None

        _double_buffer_parity = gtp_module.GTPShardedParam._double_buffer_parity
        _get_cache_key = gtp_module.GTPShardedParam._get_cache_key

    def setup_method(self, method):
        gtp_module.reset_gtp_state()

    def teardown_method(self, method):
        gtp_module.reset_gtp_state()

    def _key(self, chain_id):
        return self._Fake(chain_id)._get_cache_key(torch.bfloat16, fwd=True, reduce_scatter=False)

    def test_consecutive_layers_use_two_alternating_buffers(self):
        keys = [self._key("GTP_remat_grouped_fc1_ungraphed") for _ in range(4)]
        # Consecutive layers differ (no clobber); alternating layers share; exactly two buffers.
        assert keys[0] != keys[1]
        assert keys[1] != keys[2]
        assert keys[0] == keys[2]
        assert keys[1] == keys[3]
        assert len(set(keys)) == 2

    def test_fc1_fc2_never_share_a_buffer(self):
        # Both can be in-flight at once on the shared IB stream; role folded into key keeps
        # them distinct even when gathered shapes match (as in this fake).
        assert self._key("GTP_remat_grouped_fc1_ungraphed") != self._key(
            "GTP_remat_grouped_fc2_ungraphed"
        )

    def test_non_grouped_key_includes_scheduling_domain(self):
        assert self._key("GTP_ungraphed") == (
            (("GTP_ungraphed", 0), "GTP_ungraphed"),
            (128, 256),
            torch.bfloat16,
            0,
            False,
        )

    def test_parity_cached_and_stable(self):
        f = self._Fake("GTP_remat_grouped_fc1_ungraphed")
        fwd = f._get_cache_key(torch.bfloat16, fwd=True, reduce_scatter=False)
        bwd = f._get_cache_key(torch.bfloat16, fwd=False, reduce_scatter=False)
        rs = f._get_cache_key(torch.bfloat16, fwd=False, reduce_scatter=True)
        # Same parity for all of this weight's buffers (distinct from neighbours, consistent here).
        assert f._buf_parity == 0
        assert fwd[-1] == 0 and bwd[-1] == 0 and rs[-1] == 0


def _worker_same_key_neighbours_dont_share_a_buffer(rank, world_size, port):
    """Two same-shaped weights adjacent in a plain (non-grouped) chain need two buffers.

    This is the GTP_ungraphed chain under CUDA graphs: every layer weight is captured, leaving
    only embedding + output_layer behind — same shape, same dtype, same cache key. One-step-ahead
    prefetch keeps both live (w0's consume issues w1's gather), so one buffer means w1's gather
    lands on the weight w0's GEMM is still reading.
    """
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    l0 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    l1 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    # Distinct values so a clobber shows up in the gathered data, not just in the address.
    with torch.no_grad():
        l0.weight.fill_(1.0)
        l1.weight.fill_(-1.0)

    inp = torch.randn(4, in_f, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)

    # First pass wires the chain; the second is the one that prefetches.
    for _ in range(2):
        l0(inp, is_first_microbatch=True)
        l1(inp, is_first_microbatch=True)

    w0, w1 = l0.weight, l1.weight
    assert w0.next_w is w1 and w1.prev_w is w0, "w0 and w1 must be adjacent in one chain"
    assert w0._gather_buffer_identity(dtype) == w1._gather_buffer_identity(
        dtype
    ), "nothing is being tested unless both weights want the same buffer"

    cache = gtp_module.get_global_GTP_cache()
    b0, b1 = cache.get(w0._ag_ticket_fwd), cache.get(w1._ag_ticket_fwd)
    torch.cuda.synchronize()
    assert b0.data_ptr() != b1.data_ptr(), (
        "same-key chain neighbours share one gather buffer — w1's prefetch can clobber "
        "the weight w0's GEMM is still reading"
    )
    assert (b0 == 1).all(), "w0's gathered weight was clobbered by w1's prefetch"
    assert (b1 == -1).all(), "w1's buffer does not hold w1's weight"


class TestSameKeyNeighbourTiebreak:
    """A non-grouped chain buys a second buffer only where two adjacent weights would actually
    share one — unlike the grouped chains above, which alternate unconditionally."""

    _Fake = TestGroupedDoubleBuffer._Fake

    def _key(self, parity=None):
        f = self._Fake("GTP_ungraphed")
        if parity is not None:
            f._buf_parity = parity
        return f._get_cache_key(torch.bfloat16, fwd=True, reduce_scatter=False)

    def test_parity_zero_keeps_the_shared_buffer(self):
        # Unset and 0 must give the same key: only the second weight of a pair pays.
        assert (
            self._key(0)
            == self._key()
            == ((("GTP_ungraphed", 0), "GTP_ungraphed"), (128, 256), torch.bfloat16, 0, False)
        )

    def test_parity_one_gets_its_own_buffer(self):
        assert self._key(1) != self._key()

    def test_adjacent_same_shape_weights_get_distinct_buffers(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_same_key_neighbours_dont_share_a_buffer, 4)


# ---------------------------------------------------------------------------
# Wgrad reduce-scatter: shape and deferred async path
# ---------------------------------------------------------------------------


def _worker_wgrad_shape(rank, world_size, port):
    """After backward, weight.grad shape must match the local shard shape."""
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype, fuse_wgrad_accumulation=False)
    inp = torch.randn(8, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=dtype, device="cuda")
    layer(inp, is_first_microbatch=True).sum().backward()

    w = layer.weight
    if w.grad is not None:
        assert w.grad.shape == w.shape, f"wgrad shape {w.grad.shape} != shard shape {w.shape}"


def _worker_multilayer_deferred_rs(rank, world_size, port):
    """Two-layer GTP: async RS deferred for layer0 (non-last), sync for layer1 (last in bwd).
    Then every deferred RS must land in main_grad exactly once (_check_inflight_rs_added_once).
    """
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    l0 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    l1 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

    inp = torch.randn(8, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    # wgrad RS path always accumulates into main_grad; allocate before backward.
    l0.weight.main_grad = torch.zeros(l0.weight.shape, dtype=dtype, device="cuda")
    l1.weight.main_grad = torch.zeros(l1.weight.shape, dtype=dtype, device="cuda")

    out = l0(inp, is_first_microbatch=True) + l1(inp, is_first_microbatch=True)
    out.sum().backward()

    # Both weights' main_grad should have been updated
    for lyr in [l0, l1]:
        w = lyr.weight
        assert w.main_grad is not None, f"No main_grad on {lyr.__class__.__name__}.weight"
    gtp_module.wait_for_gtp_grad_reduction_on_current_stream()

    _check_inflight_rs_added_once(rank, world_size)


def _check_inflight_rs_added_once(rank, world_size):
    """Every async wgrad RS lands in main_grad exactly once: drained by its chain's next RS, by
    the same weight's next RS, or collected at the fence.

    Three same-shape weights on one chain share an RS cache key. Round 1 leaves W in flight at
    the fence. Round 2 re-issues W, then U while W is still in flight: U must get a buffer of its
    own, not W's. Values are exact, so a lost, doubled or overwritten contribution changes the
    result.
    """
    from collections import Counter

    group = dist.new_group(list(range(world_size)))
    v, w, u = (_make_gtp_linear(32, 16 * world_size, group).weight for _ in range(3))
    fired = Counter()
    for k, p in enumerate((v, w, u)):
        assert p.pad_length == 0 and p.chain_id == v.chain_id
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device="cuda")
        p.register_grad_accum_hook(None, lambda k=k: fired.update([k]))

    def issue(k, p):
        # Rank r sends (k + 1) * (r + 1); the mean reduce-scatter yields (k + 1) * mean.
        wgrad = torch.full(p._unsharded_shape, (k + 1) * (rank + 1.0), device="cuda")
        p.wgrad_reduce_scatter(wgrad, async_op=True)

    issue(0, v)
    issue(1, w)  # drains v (lag 1)
    issue(1, w)  # drains its own first RS
    assert w._wgrad_rs_handle is not None, "test is vacuous: nothing in flight at the fence"
    gtp_module.wait_for_gtp_grad_reduction_on_current_stream()
    issue(1, w)
    cache = gtp_module.get_global_GTP_cache()
    in_flight = cache.get(w._rs_ticket).data_ptr()
    issue(2, u)
    assert cache.get(u._rs_ticket).data_ptr() != in_flight, "U was given W's in-flight RS buffer"
    gtp_module.wait_for_gtp_grad_reduction_on_current_stream()
    gtp_module.wait_for_gtp_grad_reduction_on_current_stream()  # a second fence adds nothing
    torch.cuda.synchronize()

    mean = (world_size + 1) / 2
    for k, p, uses in ((0, v, 1), (1, w, 3), (2, u, 1)):
        expected = torch.full_like(p.main_grad, (k + 1) * mean * uses)
        torch.testing.assert_close(p.main_grad, expected, rtol=0, atol=0)
        assert fired[k] == uses, f"weight {k}: grad-ready fired {fired[k]}x, not {uses}x"


class TestGTPWgradRS:
    def test_wgrad_shape_matches_shard(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_wgrad_shape, 4)

    def test_multilayer_deferred_rs(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_multilayer_deferred_rs, 4)


# ---------------------------------------------------------------------------
# Multiple microbatches: output must be consistent when weight unchanged
# ---------------------------------------------------------------------------


def _worker_microbatches(rank, world_size, port):
    torch.manual_seed(0)
    batch, in_f, out_f = 8, 64, 128
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
    inp = torch.randn(batch, in_f, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)

    # First microbatch
    out1 = layer(inp, is_first_microbatch=True).detach().clone()

    # Second microbatch with same weight (skip_weight_cast=True path)
    out2 = layer(inp, is_first_microbatch=False).detach()

    assert torch.allclose(
        out1, out2
    ), f"Microbatch outputs differ; max_diff={(out1-out2).abs().max():.6f}"


class TestGTPMicrobatches:
    def test_consistent_across_microbatches(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_microbatches, 4)


# ---------------------------------------------------------------------------
# Residency: a consume reads the gather still in its buffer instead of gathering again
# ---------------------------------------------------------------------------


def _full_weight(weight):
    shard = weight.detach().contiguous()
    full = shard.new_empty((shard.shape[0] * weight.group.size(), *shard.shape[1:]))
    dist.all_gather_into_tensor(full, shard, group=weight.group)
    return full[: weight._unsharded_shape[0]]


def _consume(model, order, x):
    """Consume the layers in ``order``; each output must match its CURRENT full weight."""
    for name in order:
        layer = model[name]
        expected = torch.nn.functional.linear(x, _full_weight(layer.weight))
        torch.testing.assert_close(layer(x), expected)


class TestGTPResidency:
    """Each gather stamps its buffer with the weight it holds; the fence clears the stamps before
    the optimizer changes the shards. A gather is reused only while its buffer holds it, and a
    changed shard is never read from a stale buffer -- also in a loop that never calls the fence,
    where nothing is reused.
    """

    @pytest.fixture
    def layers(self, monkeypatch):
        """Eager GTP linears a (64x64), b (128x64), c (64x64), consumed in that order: a and c
        share one gather buffer (same shape, not neighbours), b has its own. Counts gathers per
        layer. Prefetch is off, so every gather is a consume's own and residency alone decides
        reuse.
        """
        _requires_multi_gpu(4)
        gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")
        rows = {"a": 64, "b": 128, "c": 64}
        model = nn.ModuleDict(
            {n: _make_gtp_linear(64, r, dist.group.WORLD) for n, r in rows.items()}
        )
        for layer in model.values():
            layer.weight._need_weight_prefetch = False
        gtp_module.classify_gtp_remat_chains(model)
        names = {id(layer.weight): name for name, layer in model.items()}
        gathers = []
        original = GTPShardedParam._all_gather_weight

        def counted(self, *args, **kwargs):
            gathers.append(names.get(id(self)))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(GTPShardedParam, "_all_gather_weight", counted)
        return model, gathers

    @pytest.mark.parametrize("debug", [False, True], ids=["plain", "check_param_states"])
    def test_reused_until_overwritten_and_cleared_at_fence(self, layers, monkeypatch, debug):
        model, gathers = layers
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "check_param_states", debug)
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        _consume(model, "abc", x)
        gtp_module.wait_for_gtp_grad_reduction_on_current_stream()  # residency starts here
        # Iterations: recording, planned (the second fence plans), planned.
        for step in range(3):
            _consume(model, "abc", x)
            gathers.clear()
            # b still holds its gather; a's buffer now holds c, so a gathers again, then c does.
            _consume(model, "bac", x)
            assert gathers == ["a", "c"], gathers
            gtp_module.wait_for_gtp_grad_reduction_on_current_stream()
            assert not any(model[n].weight._prefetch_available(True) for n in "abc")
            with torch.no_grad():  # the optimizer step, after the fence
                for n in "abc":
                    model[n].weight.add_(1.0 + step)
        chain = GTPShardedParam._chain_state[model["a"].weight.chain_id]
        assert chain["fwd"].prefetches is not None, "the second fence did not plan the recording"

    def test_without_the_fence_nothing_is_reused_or_recorded(self, layers):
        """A loop that never calls the fence (inference, a bare SGD loop) re-gathers at every
        consume, so it reads every shard update, and keeps no prefetch plans.
        """
        model, gathers = layers
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        for step in range(3):
            _consume(model, "abc", x)
            with torch.no_grad():  # an optimizer step, no fence
                for n in "abc":
                    model[n].weight.add_(1.0 + step)
        assert gathers.count("b") == 3, gathers
        for chain in GTPShardedParam._chain_state.values():
            assert chain["fwd"].consumes is None and chain["bwd"].consumes is None

    @pytest.mark.parametrize("clear", ["cache", "reset"])
    def test_cache_clear_and_reset_clear_stamps(self, layers, clear):
        model, _ = layers
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        _consume(model, "b", x)
        gtp_module.wait_for_gtp_grad_reduction_on_current_stream()
        _consume(model, "b", x)
        assert model["b"].weight._prefetch_available(True)
        if clear == "cache":
            gtp_module.get_global_GTP_cache().clear()
        else:
            gtp_module.reset_gtp_state()
            gtp_module.classify_gtp_remat_chains(model)  # a reset is always followed by this
        assert not model["b"].weight._prefetch_available(True)
        with torch.no_grad():
            model["b"].weight.add_(1.0)
        _consume(model, "b", x)


# ---------------------------------------------------------------------------
# MXFP8 + GTP_remat: Linear forward/backward, quantized shard setup
# ---------------------------------------------------------------------------


def _make_native_fp8_gtp_linear(in_f, out_f, gtp_remat_group, dtype, recipe):
    """Build a native-FP8 GTP te.Linear the gtp-agnostic way.

    Mirrors megatron/core/extensions/transformer_engine.py: pass the pre-sharded
    out_features to a STOCK te.Linear under fp8_model_init (TE inits+quantizes a native
    MXFP8 shard with no GTP awareness), then attach the GTP wiring post-init.
    """
    from transformer_engine.pytorch import fp8_model_init

    from megatron.core.tensor_parallel.gtp_api import (
        attach_gtp_to_presharded_module,
        gtp_remat_shard_dim0,
    )

    shard_out, pad_length = gtp_remat_shard_dim0(out_f, gtp_remat_group)
    with fp8_model_init(enabled=True, recipe=recipe):
        layer = te.Linear(
            in_features=in_f, out_features=shard_out, bias=False, params_dtype=dtype, device="cuda"
        )
    layer.gtp_remat_size = gtp_remat_group.size()
    attach_gtp_to_presharded_module(layer, gtp_remat_group, pad_length)
    return layer


def _worker_mxfp8_linear(rank, world_size, port):
    """Verify GTP Linear with a native MXFP8 param: all-gather + GEMM + backward.

    mxfp8 always implies --fp8-param-gather: the weight is built as a native FP8 shard at
    construction (no BF16 source, no per-forward cast).
    """
    from transformer_engine.common.recipe import MXFP8BlockScaling

    from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

    torch.manual_seed(0)
    # batch=32: MXFP8 wgrad GEMM (K=batch) requires K divisible by MXFP8_BLOCK_SCALING_SIZE=32
    batch, in_f, out_f = 32, 64, 128  # out_f % (16*world_size)==0 → no padding
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))
    recipe = MXFP8BlockScaling()
    layer = _make_native_fp8_gtp_linear(in_f, out_f, gtp_remat_group, dtype, recipe)

    # The weight IS the native FP8 shard: a QuantizedTensor with the GTP surface attached.
    w = layer.weight
    assert isinstance(w, QuantizedTensor), f"weight should be QuantizedTensor, got {type(w)}"
    assert w.quantized is w, "native-FP8 GTP: self.quantized must be the param itself"
    assert getattr(w, "is_gtp_weight_remat", False), "GTP surface missing on native param"
    assert w.shape[0] * world_size == out_f, "weight must be dim-0 sharded"

    inp = torch.randn(batch, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    with fp8_autocast(enabled=True, fp8_recipe=recipe):
        out = layer(inp, is_first_microbatch=True)

    assert out.shape == (batch, out_f), f"unexpected output shape {out.shape}"
    assert torch.isfinite(out).all(), "MXFP8 GTP output has non-finite values"

    # Backward should complete without error
    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=dtype, device="cuda")
    out.sum().backward()
    assert inp.grad is not None
    assert inp.grad.shape == inp.shape

    # Second microbatch reuses the same native FP8 weight
    with fp8_autocast(enabled=True, fp8_recipe=recipe):
        out2 = layer(inp.detach(), is_first_microbatch=False)
    assert torch.isfinite(out2).all(), "MXFP8 GTP second-microbatch output has non-finite"


def _worker_mxfp8_linear_unaligned(rank, world_size, port):
    """Verify native-FP8 MXFP8 GTP when out_features needs padding.

    MXFP8 requires tensor dims divisible by 32, so shard_size (= M_padded / world_size)
    must be a multiple of 32. With world_size=4 this requires M_padded % 128 == 0.
    out_f=120 gives M_padded=128, shard_size=32 (32 % 32 == 0). The last rank's shard
    holds 24 real rows zero-padded to 32. After all-gather, _strip_padding removes the
    padded rows before the GEMM, so the output has the original out_f columns.
    """
    from transformer_engine.common.recipe import MXFP8BlockScaling

    from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

    torch.manual_seed(0)
    # out_f=120: M_padded=128, shard_size=32, last rank has 24 rows padded to 32.
    out_f = 120
    in_f = 64
    batch = 32
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))
    recipe = MXFP8BlockScaling()
    layer = _make_native_fp8_gtp_linear(in_f, out_f, gtp_remat_group, dtype, recipe)
    assert layer.weight.pad_length == 8, f"expected pad 8, got {layer.weight.pad_length}"

    inp = torch.randn(batch, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    with fp8_autocast(enabled=True, fp8_recipe=recipe):
        out = layer(inp, is_first_microbatch=True)

    # After _strip_padding removes the padded rows, output has out_f (not padded) cols.
    assert out.shape == (batch, out_f), f"unexpected output shape {out.shape}"
    assert torch.isfinite(out).all(), "MXFP8 GTP (unaligned) output has non-finite values"


class TestMXFP8LinearGTP:
    def test_forward_backward(self):
        _requires_mxfp8()
        _requires_multi_gpu(4)
        _run_distributed(_worker_mxfp8_linear, 4)

    def test_forward_unaligned_padding(self):
        _requires_mxfp8()
        _requires_multi_gpu(4)
        _run_distributed(_worker_mxfp8_linear_unaligned, 4)


# ---------------------------------------------------------------------------
# wrap_module_params_gtp is a no-op when gtp_remat_group.size() == 1
# ---------------------------------------------------------------------------


class TestGTPGroupSizeOne:

    def test_no_sharding_when_gtp_remat_size_one(self):
        """wrap_module_params_gtp must be a no-op for a singleton GTP group."""
        mod = nn.Linear(32, 64, bias=False)
        original_weight = mod.weight
        wrap_module_params_gtp(mod, ["weight"], _FakeGroup())
        assert (
            mod.weight is original_weight
        ), "gtp_remat_group.size()==1 should leave parameters unchanged"
        assert not isinstance(mod.weight, GTPShardedParam)


class TestGTPRematPgCollectionWithoutParallelState:
    """Resolving the GTP shard group with GTP off must return None, not assert.

    TE linear ``__init__`` calls ``use_mpu_process_groups(["gtp_remat", "expt_gtp_remat"])``; both
    getters use ``check_initialized=False``, so an uninitialized GTP axis must yield None groups
    rather than break construction of every non-GTP module.
    """

    def test_gtp_remat_pgs_are_none_and_do_not_raise(self, mocker):
        """The exact call in the TE extension returns None groups, no assert, when GTP is off."""
        # Force the uninitialized GTP state deterministically (independent of suite ordering).
        mocker.patch.object(parallel_state, "_GTP_WEIGHT_REMAT_GROUP", None)
        mocker.patch.object(parallel_state, "_EXPERT_GTP_WEIGHT_REMAT_GROUP", None)

        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["gtp_remat", "expt_gtp_remat"]
        )

        # Mirror the downstream selection in the TE extension; both branches are None, so
        # _init_gtp_remat_context takes the no-op (GTP-inactive) path.
        assert pg_collection.gtp_remat is None
        assert pg_collection.expt_gtp_remat is None
        for is_expert in (False, True):
            gtp_remat_group = pg_collection.expt_gtp_remat if is_expert else pg_collection.gtp_remat
            assert gtp_remat_group is None


@pytest.mark.parametrize(
    "flag", ["delay_wgrad_compute", "overlap_dispatch_backward_with_experts_wgrad"]
)
def test_te_grouped_linear_rejects_delayed_wgrad_with_gtp_sharding(flag):
    """TE cannot defer the weight-gradient GEMM of GTP-sharded grouped expert weights."""
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.utils import init_method_normal
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    config = TransformerConfig(
        num_attention_heads=1, num_layers=1, hidden_size=4, tensor_model_parallel_size=1
    )
    setattr(config, flag, True)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    pg_collection.expt_gtp_remat = _FakeGroup(size=2)

    with pytest.raises(ValueError, match="GTP-sharded grouped expert weights"):
        TEGroupedLinear(
            2,
            4,
            4,
            parallel_mode=None,
            config=config,
            init_method=init_method_normal(0.02),
            bias=False,
            skip_bias_add=False,
            is_expert=True,
            pg_collection=pg_collection,
        )


# ---------------------------------------------------------------------------
# weight_prefetch=False: forward still produces correct output
# ---------------------------------------------------------------------------


def _worker_prefetch_disabled(rank, world_size, port):
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    gtp_module.update_gtp_config(weight_prefetch=False)
    try:
        l0 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)
        l1 = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

        inp = torch.randn(4, in_f, dtype=dtype, device="cuda")
        dist.broadcast(inp, src=0)

        # Single forward pass: builds chain and verifies output is correct
        out = l0(inp, is_first_microbatch=True) + l1(inp, is_first_microbatch=True)

        # Chain should still be wired even with prefetch disabled
        assert l0.weight.next_w is l1.weight
        assert torch.isfinite(out).all(), "Non-finite output with prefetch disabled"
    finally:
        gtp_module.update_gtp_config(weight_prefetch=True)


class TestGTPPrefetchDisabled:
    def test_forward_works_without_prefetch(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_prefetch_disabled, 4)


# ---------------------------------------------------------------------------
# fuse_wgrad_accumulation=True: wgrad is accumulated into main_grad
# ---------------------------------------------------------------------------


def _worker_fuse_wgrad(rank, world_size, port):
    torch.manual_seed(0)
    in_f, out_f = 32, 128  # out_f % (16*world_size)==0, no padding
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype, fuse_wgrad_accumulation=True)

    # Allocate main_grad on the local shard shape
    w = layer.weight
    w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")

    inp = torch.randn(8, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)

    layer(inp, is_first_microbatch=True).sum().backward()

    # With fused accumulation, wgrad was added into main_grad
    assert torch.any(
        w.main_grad != 0
    ), "main_grad should have been updated by fused wgrad accumulation"


class TestFuseWgradAccumulation:
    def test_wgrad_accumulated_into_main_grad(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_fuse_wgrad, 4)


# ---------------------------------------------------------------------------
# _grad_accum_hook is called after reduce-scatter
# ---------------------------------------------------------------------------


def _worker_main_grad_updated_after_bwd(rank, world_size, port):
    """After backward, the wgrad RS path must have accumulated wgrad into main_grad."""
    torch.manual_seed(0)
    in_f, out_f = 32, 64
    dtype = torch.bfloat16
    gtp_remat_group = dist.new_group(list(range(world_size)))

    layer = _make_gtp_linear(in_f, out_f, gtp_remat_group, dtype)

    # wgrad RS path always accumulates into main_grad; allocate before backward.
    layer.weight.main_grad = torch.zeros(layer.weight.shape, dtype=dtype, device="cuda")

    inp = torch.randn(8, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)
    layer(inp, is_first_microbatch=True).sum().backward()

    assert torch.any(
        layer.weight.main_grad != 0
    ), "main_grad should have been updated after the reduce-scatter accumulation"


class TestGTPGradAccumHook:
    def test_main_grad_updated_after_backward(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_main_grad_updated_after_bwd, 4)


# ---------------------------------------------------------------------------
# wait_async_comms(finalize_after_drain=True) inline-accumulation fallback
# ---------------------------------------------------------------------------


class TestWaitAsyncCommsFallback:
    """Exercises the inline-accumulation fallback inside
    ``wait_async_comms(finalize_after_drain=True)``: when a param is in
    ``_inflight_comm_params`` (async AG was issued) but its ``_wgrad_rs_handle``
    is ``None`` (no async RS handle to drain), the inner
    ``_wait_reduce_scatter`` call no-ops and the outer loop must inline the
    accumulation itself (main_grad.add_ + ticket release + flag set).

    Production flows rarely hit this combination — chain-interior params have
    both async AG and async RS, and chain-head sync RS doesn't enter
    ``_inflight_comm_params`` via bwd AG. We construct the state by hand to
    pin down the fallback's contract.
    """

    @staticmethod
    def _make_inflight_param(main_grad_fill=0.0, already_finalized=False):
        """Build a minimal GTPShardedParam wired for wait_async_comms testing."""
        dtype = torch.bfloat16
        p = GTPShardedParam(torch.zeros(8, 4, dtype=dtype, device="cuda"))
        p.group = _FakeGroup()
        p.expert_idx = None
        p.pad_length = 0
        p.chain_id = gtp_module.GTPChain.UNGRAPHED.value
        p._quantizer = None
        p.is_routed_expert = False  # ⇒ self._weights property returns [self]
        p.main_grad = torch.full((8, 4), main_grad_fill, dtype=dtype, device="cuda")
        p._prefetch_handle = None  # _wait_param_gather is no-op
        p._wgrad_rs_handle = None  # _wait_reduce_scatter is no-op → fallback fires
        p._cached_rs_stream = None
        p.ag_event = torch.cuda.Event(external=True)
        p.rs_event = torch.cuda.Event(external=True)
        p.rs_event.record()  # so rs_event.wait() in fallback doesn't block
        p._already_finalized = already_finalized
        p.grad_added_to_main_grad = False
        return p

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_fallback_accumulates_when_no_rs_handle(self):
        dtype = torch.bfloat16
        p = self._make_inflight_param(main_grad_fill=0.0)

        # Place a known wgrad in the cache for the fallback to read.
        cache = gtp_module.get_global_GTP_cache()
        p._rs_ticket = cache.reserve(p, dtype, fwd=False, reduce_scatter=True)
        cache.get(p._rs_ticket).fill_(2.0)

        # Save + replace _inflight_comm_params so we don't trip over leftover
        # params from earlier tests in the loop.
        saved = set(gtp_module._inflight_comm_params)
        gtp_module._inflight_comm_params.clear()
        gtp_module._inflight_comm_params.add(p)
        try:
            gtp_module.wait_async_comms(
                chain_id=p.chain_id, skip_rs=False, finalize_after_drain=True
            )
        finally:
            gtp_module._inflight_comm_params.clear()
            gtp_module._inflight_comm_params.update(saved)

        torch.cuda.synchronize()
        assert torch.all(
            p.main_grad == 2.0
        ), f"main_grad should be 2.0 after fallback accumulation; got {p.main_grad}"
        assert p._already_finalized is True, "_already_finalized must be set"
        assert p.grad_added_to_main_grad is True, "grad_added_to_main_grad must be set"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_fallback_skipped_when_already_finalized(self):
        """When _already_finalized=True, the fallback must NOT re-accumulate."""
        p = self._make_inflight_param(main_grad_fill=5.0, already_finalized=True)
        # No _rs_ticket: if the fallback ran it would AttributeError on cache.get(None).
        p._rs_ticket = None

        saved = set(gtp_module._inflight_comm_params)
        gtp_module._inflight_comm_params.clear()
        gtp_module._inflight_comm_params.add(p)
        try:
            gtp_module.wait_async_comms(
                chain_id=p.chain_id, skip_rs=False, finalize_after_drain=True
            )
        finally:
            gtp_module._inflight_comm_params.clear()
            gtp_module._inflight_comm_params.update(saved)

        torch.cuda.synchronize()
        assert torch.all(
            p.main_grad == 5.0
        ), "main_grad must be untouched when _already_finalized=True"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_fallback_skipped_for_pure_ag_param(self):
        """Regression: cross-graph fwd-AG prefetch in flight + finalize_after_drain=True.

        A param can be in _inflight_comm_params because of an outstanding async
        all-gather (e.g. a cross-graph forward prefetch reaching the
        bwd→optimizer boundary).  No reduce-scatter was ever issued for that
        param, so _rs_ticket is None on every weight.  Previously the fallback
        called cache.get(None) and crashed with KeyError; the guard now skips
        the inline accumulation entirely when no weight has an RS ticket.
        """
        p = self._make_inflight_param(main_grad_fill=7.0)
        # Critical: simulates a pure-AG prefetch — no RS ever issued, ticket is None.
        p._rs_ticket = None

        saved = set(gtp_module._inflight_comm_params)
        gtp_module._inflight_comm_params.clear()
        gtp_module._inflight_comm_params.add(p)
        try:
            # Must NOT raise KeyError(None) from cache.get(None).
            gtp_module.wait_async_comms(
                chain_id=p.chain_id, skip_rs=False, finalize_after_drain=True
            )
        finally:
            gtp_module._inflight_comm_params.clear()
            gtp_module._inflight_comm_params.update(saved)

        torch.cuda.synchronize()
        assert torch.all(
            p.main_grad == 7.0
        ), "main_grad must be untouched for a pure-AG param (no wgrad to accumulate)"
        assert (
            p._already_finalized is False
        ), "_already_finalized must stay False — no finalize happened for a pure-AG param"


def _worker_finalize_depth_invariance(rank, world_size, port):
    """Verify wgrad_finalize_depth accumulates once per backward and is bitwise invariant."""
    torch.manual_seed(0)
    in_f, out_f, dtype = 32, 64, torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    layers = [_make_gtp_linear(in_f, out_f, group, dtype) for _ in range(6)]
    inp = torch.randn(8, in_f, dtype=dtype, device="cuda", requires_grad=True)
    dist.broadcast(inp, src=0)
    for lyr in layers:
        lyr.weight.main_grad = torch.zeros(lyr.weight.shape, dtype=dtype, device="cuda")

    def _run_bwd(is_first=True):
        out = sum(
            (lyr(inp, is_first_microbatch=is_first) for lyr in layers[1:]),
            layers[0](inp, is_first_microbatch=is_first),
        )
        out.sum().backward()
        gtp_module.wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()
        assert all(not q for q in gtp_module._INFLIGHT_WGRAD_RS.values())
        return [lyr.weight.main_grad.detach().clone() for lyr in layers]

    # Two identical backwards at default depth must double main_grad (no dropped/double adds).
    g1 = _run_bwd(True)
    g2 = _run_bwd(False)
    for idx, (a, b) in enumerate(zip(g1, g2)):
        assert torch.isfinite(a).all() and a.abs().max() > 0, f"layer{idx} invalid grad"
        torch.testing.assert_close(b.float(), 2.0 * a.float(), rtol=2e-2, atol=1e-3)

    # Bitwise invariance across depths 1, 2, 4.
    saved = gtp_module.GTP_CONFIG.wgrad_finalize_depth
    try:

        def _at_depth(d):
            gtp_module.GTP_CONFIG.wgrad_finalize_depth = d
            for lyr in layers:
                lyr.weight.main_grad.zero_()
            return _run_bwd(True)

        ref = _at_depth(1)
        for depth in (2, 4):
            for idx, (r, cur) in enumerate(zip(ref, _at_depth(depth))):
                assert torch.equal(r, cur), f"depth={depth} diverged on layer{idx}"
    finally:
        gtp_module.GTP_CONFIG.wgrad_finalize_depth = saved


class TestGTPWgradFinalizeDepth:
    def test_finalize_depth_invariance(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_finalize_depth_invariance, 4)


# ---------------------------------------------------------------------------
# GTP_remat DDP bucket alignment: distributed optimizer bucket-end assertion
# ---------------------------------------------------------------------------


def _worker_gtp_ddp_bucket_alignment(rank, world_size, port):
    """GTP param buffers in DDP must use padded bucket layout with use_distributed_optimizer=True.

    Bug: DDP used param_layout=None for GTP buffers, falling through to
    _compute_default_per_buffer_param_layout, which packs params without padding bucket ends.
    The distributed optimizer requires every bucket end to be divisible by
    intra_dp_cp_group.size() (asserted at param_and_grad_buffer.py:1427).

    Trigger:
      GTP_remat_size=2, DP=4  →  intra_dp_cp_group.size()=2
      pad_for_alignment=0, weight [out=2,in=3]  →  GTP shard=[1,3]=3 elements (odd)
      Two GTP params: total=6, 6%2==0 (total check passes); bucket_size=3 forces
      bucket-0 to contain only the first param, end=3, 3%2≠0  →  AssertionError
    """
    from megatron.core import parallel_state as ps
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    # The module fixture initialized model_parallel without GTP_remat; re-init with GTP_remat=2.
    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=2
    )

    orig_pad = gtp_module.GTP_CONFIG.pad_for_alignment
    gtp_module.GTP_CONFIG.pad_for_alignment = 0
    try:
        gtp_remat_group = ps.get_gtp_weight_remat_group()

        class _TwoLayerModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc0 = te.Linear(3, 2, bias=False, device="cuda")
                self.fc1 = te.Linear(3, 2, bias=False, device="cuda")

        model = _TwoLayerModel()
        wrap_module_params_gtp(model.fc0, ["weight"], gtp_remat_group)
        wrap_module_params_gtp(model.fc1, ["weight"], gtp_remat_group)

        config = TransformerConfig(
            num_attention_heads=1, num_layers=1, hidden_size=4, tensor_model_parallel_size=1
        )
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True, bucket_size=3
        )

        # Without the fix this raises AssertionError at param_and_grad_buffer.py:1427:
        #   assert end_index % self.data_parallel_world_size == 0
        DistributedDataParallel(config, ddp_config, model)
    finally:
        gtp_module.GTP_CONFIG.pad_for_alignment = orig_pad
        ps.destroy_model_parallel()
        ps.initialize_model_parallel()  # restore default for remaining tests


def _worker_regular_buffer_padded_when_gtp_params_present(rank, world_size, port):
    """Regular (non-GTP) param buffers in DDP must also use padded layout when GTP is active.

    Bug: when gtp_params is non-empty, full_param_layout.layouts contains stale GTP entries
    that don't belong to the regular buffer, causing KeyErrors in DistOpt's param map.
    DDP avoided this by forcing param_layout=None for regular buffers, but that falls through
    to _compute_default_per_buffer_param_layout, which produces unpadded bucket ends, again
    violating param_and_grad_buffer.py:1427 (end_index % data_parallel_world_size == 0).

    Trigger:
      GTP_remat_size=2, DP=4  →  intra_dp_cp_group.size()=4
      (regular params reduce over the full DP group)
      bias=True  →  each bias has 2 elements (not divisible by 4)
      Two layers: total regular numel=4, 4%4==0 (total check passes); bucket_size=2 forces
      bucket-0 to contain only the first bias, end=2, 2%4≠0  →  AssertionError
    """
    from megatron.core import parallel_state as ps
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=2
    )

    orig_pad = gtp_module.GTP_CONFIG.pad_for_alignment
    gtp_module.GTP_CONFIG.pad_for_alignment = 0
    try:
        gtp_remat_group = ps.get_gtp_weight_remat_group()

        class _TwoLayerModelWithBias(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # bias=True: weight → GTPShardedParam (gtp_buffer), bias → regular param
                self.fc0 = te.Linear(3, 2, bias=True, device="cuda")
                self.fc1 = te.Linear(3, 2, bias=True, device="cuda")

        model = _TwoLayerModelWithBias()
        wrap_module_params_gtp(model.fc0, ["weight"], gtp_remat_group)
        wrap_module_params_gtp(model.fc1, ["weight"], gtp_remat_group)

        config = TransformerConfig(
            num_attention_heads=1, num_layers=1, hidden_size=4, tensor_model_parallel_size=1
        )
        # bucket_size=2: each 2-element bias fills one bucket in the regular buffer.
        # Without the fix: regular buffer uses param_layout=None → bucket-0 ends at 2,
        # 2 % intra_dp_cp_group.size()(=4) != 0 → AssertionError at line 1427.
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True, bucket_size=2
        )

        DistributedDataParallel(config, ddp_config, model)
    finally:
        gtp_module.GTP_CONFIG.pad_for_alignment = orig_pad
        ps.destroy_model_parallel()
        ps.initialize_model_parallel()


class TestGTPDDPBucketAlignment:
    def test_gtp_buffers_use_padded_layout_with_distributed_optimizer(self):
        """GTP buffer bucket ends must be padded to intra_dp_cp_group.size()."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_gtp_ddp_bucket_alignment, 4)

    def test_regular_buffers_use_padded_layout_when_gtp_params_present(self):
        """Regular buf bucket ends must be padded even when gtp_params forces layoutrecompute."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_regular_buffer_padded_when_gtp_params_present, 4)


# ---------------------------------------------------------------------------
# GTP_remat DDP grad-ready wiring: register_grad_ready must fire AFTER the wgrad add
# ---------------------------------------------------------------------------


def _worker_gtp_ddp_grad_ready_wiring(rank, world_size, port):
    """GTP params must drive DDP grad-ready from GTP's manual hook, not autograd.

    GTP defers the main_grad accumulation to a later backward node, so autograd's AccumulateGrad can
    fire register_grad_ready before the grad lands and dispatch the bucket reduce-scatter on stale
    grad_data (corrupts reduce_scatter_with_fp32_accumulation). The fix routes grad-ready through
    register_grad_accum_hook (fired after the add) and skips the autograd hook. This pins that
    wiring: every GTP weight has _grad_accum_hook set and none falls through to the autograd list.

    It also checks that the AccumulateGrad node is materialized and stored on the param. Holding
    that reference is what keeps the leaf on the capture stream for full-iteration CUDA-graph
    capture.
    """
    from megatron.core import parallel_state as ps
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    # The module fixture initialized model_parallel without GTP_remat; re-init with GTP_remat=2.
    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=2
    )
    try:
        gtp_remat_group = ps.get_gtp_weight_remat_group()

        class _TwoLayerModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # bias=False -> all params are GTP_remat weights, so grad_accs must end up empty.
                self.fc0 = te.Linear(64, 128, bias=False, device="cuda")
                self.fc1 = te.Linear(64, 128, bias=False, device="cuda")

        model = _TwoLayerModel()
        wrap_module_params_gtp(model.fc0, ["weight"], gtp_remat_group)
        wrap_module_params_gtp(model.fc1, ["weight"], gtp_remat_group)

        config = TransformerConfig(
            num_attention_heads=1, num_layers=1, hidden_size=4, tensor_model_parallel_size=1
        )
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True
        )
        ddp_model = DistributedDataParallel(config, ddp_config, model)

        for name, w in [("fc0", model.fc0.weight), ("fc1", model.fc1.weight)]:
            assert isinstance(w, GTPShardedParam), f"{name}.weight should be a GTP param"
            # Manual hook set -> grad-ready fires after the add; None -> early autograd path (bug).
            assert (
                getattr(w, "_grad_accum_hook", None) is not None
            ), f"{name}.weight must have _grad_accum_hook set (manual grad-ready, not autograd)"
            # The node must also be RETAINED: a live strong reference across the
            # warmup->capture boundary is what keeps the leaf on the capture stream.
            # Identity (not just non-None): a dropped node would be recreated by expand_as here.
            assert (
                getattr(w, "_grad_accum_node", None) is w.expand_as(w).grad_fn.next_functions[0][0]
            ), f"{name}.weight must retain its AccumulateGrad node (full-iteration CG capture)"

        # bias=False -> all params are GTP_remat -> none took the autograd path.
        assert len(ddp_model.grad_accs) == 0, (
            "GTP params must not register an autograd AccumulateGrad hook "
            f"(grad_accs has {len(ddp_model.grad_accs)} entries)"
        )
    finally:
        ps.destroy_model_parallel()
        ps.initialize_model_parallel()  # restore default for remaining tests


class TestGTPDDPGradReadyWiring:
    def test_gtp_params_use_manual_grad_ready_hook(self):
        """GTP params route DDP grad-ready through register_grad_accum_hook, not autograd."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_gtp_ddp_grad_ready_wiring, 4)


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestGTPBufferReuse:
    """Weight readiness and persistent wgrad reuse across eager and graph scheduling."""

    @pytest.fixture(scope="class")
    def four_rank_gtp_group(self):
        """Keep the exact four-shard oracle on both four- and eight-GPU nodes."""
        if dist.get_world_size() not in (4, 8):
            pytest.skip("buffer-reuse regressions require four or eight ranks")
        groups = [
            dist.new_group(list(range(start, start + 4)))
            for start in range(0, dist.get_world_size(), 4)
        ]
        group = groups[dist.get_rank() // 4]
        try:
            yield group
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            dist.destroy_process_group(group)

    @pytest.mark.parametrize("fwd", [True, False], ids=["forward", "backward"])
    @pytest.mark.parametrize("readiness", ["missing", "in_flight", "ready"])
    def test_peek_returns_ready_current_data(
        self, monkeypatch, four_rank_gtp_group, fwd, readiness
    ):
        """Every readiness path exposes current bytes before consume, with exactly one gather.

        Two same-key cache buffers prevent a key-only lookup from identifying the actual AG output.
        The first consume can replace its ticket; subsequent peeks must follow the actual gather.
        """
        check_states = True
        cache = gtp_module.GTPWeightCache()
        monkeypatch.setattr(gtp_module, "_GTP_CACHE", cache)
        monkeypatch.setattr(gtp_module, "_GTP_GROUPED_BUF_PARITY_COUNTER", {})
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "check_param_states", check_states)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "weight_prefetch", True)
        p = GTPShardedParam(torch.zeros(8, 16, dtype=torch.bfloat16, device="cuda"))
        p.group = four_rank_gtp_group
        p.chain_id = "GTP_remat_grouped_fc1_ungraphed"
        held = [cache.reserve(p, p.dtype, fwd=fwd) for _ in range(2)]
        buffers = [cache.get(ticket) for ticket in held]
        for ticket in held:
            cache.release(ticket)
        assert buffers[0].data_ptr() != buffers[1].data_ptr()

        calls = []
        gather = p._all_gather_weight

        def counted_gather(*args, **kwargs):
            calls.append(kwargs["fwd"])
            return gather(*args, **kwargs)

        monkeypatch.setattr(p, "_all_gather_weight", counted_gather)
        peek = p.peek_group_for_forward if fwd else p.peek_group_for_backward
        consume = p.materialize_group_for_forward if fwd else p.materialize_group_for_backward
        pointers = []
        for step in range(3):
            p.data.fill_(16 * step + dist.get_rank())
            shards = [torch.empty_like(p.data) for _ in range(p.group.size())]
            dist.all_gather(shards, p.data, group=p.group)
            full = torch.cat(shards, dim=0)
            expected = full[: full.shape[0] - p.pad_length] if p.pad_length else full
            if readiness != "missing":
                _, p._prefetch_handle = p._all_gather_weight(async_op=True, fwd=fwd)
                assert p._prefetch_handle is not None
                if check_states:
                    assert p.state == gtp_module.GTPWeightState.ASYNC_WAIT
            if readiness == "ready":
                # An external drain (or another peek) has finished the gather's host-side work.
                p._wait_param_gather()
                p._already_ag_drained = True
            initialized, previous, following = p.prefetch_initialized, p.prev_w, p.next_w
            peeked = peek()
            # Read immediately: a later consume must not supply the missing completion wait.
            torch.testing.assert_close(peeked, expected, rtol=0, atol=0)
            assert p._prefetch_handle is None and p._already_ag_drained
            if check_states:
                assert p.state == gtp_module.GTPWeightState.DATA_READY
            assert (p.prefetch_initialized, p.prev_w, p.next_w) == (
                initialized,
                previous,
                following,
            )
            # A second peek on a different stream still observes completion and issues no gather.
            with torch.cuda.stream(torch.cuda.Stream()):
                again = peek()
                torch.testing.assert_close(again, expected, rtol=0, atol=0)
            assert again.data_ptr() == peeked.data_ptr()
            gathered = consume()
            assert gathered.data_ptr() == peeked.data_ptr()
            torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
            assert len(calls) == step + 1
            assert p._prefetch_handle is None
            assert not getattr(p, "_already_ag_drained", False)
            pointers.append(peeked.data_ptr())
        assert (
            pointers[1] == pointers[2]
        ), "the established deterministic schedule must reuse storage"

    @pytest.mark.parametrize("eager_first", [True, False], ids=["eager-first", "graph-first"])
    def test_eager_wgrad_preserves_graph_rings(self, monkeypatch, four_rank_gtp_group, eager_first):
        """Eager allocation cannot suppress or rebuild graph rings, even after a reset."""
        monkeypatch.setattr(gtp_eager_wgrad, "_EAGER_WGRAD_RINGS", {})
        monkeypatch.setattr(gtp_cuda_graphs, "_GRAPH_WGRAD_RINGS", {})
        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", False)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "graph_wgrad_ring_size", 2)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "eager_wgrad_ring_size", 4)
        weights = [gtp_module.GTPShardedParam(torch.zeros(3, 4, device="cuda")) for _ in range(5)]
        for weight in weights:
            weight.group = four_rank_gtp_group
            weight.chain_id = gtp_module.GTPChain.GRAPHED.value
            weight.pad_length = 2
            weight.main_grad = torch.zeros_like(weight)
        graphed, eager = weights[:4], weights[-1]
        eager.chain_id = gtp_module.GTPChain.UNGRAPHED.value
        # Frozen weights are registered too, but DDP does not create their main_grad.
        frozen = gtp_module.GTPShardedParam(torch.zeros_like(eager), requires_grad=False)
        frozen.group = eager.group
        frozen.chain_id = eager.chain_id
        for previous, current in zip(graphed, graphed[1:]):
            previous.next_w, current.prev_w = current, previous
        monkeypatch.setattr(gtp_module, "_GTP_PARAMS", [*weights, frozen])

        old_slots = []
        for _ in range(2):
            if eager_first:
                eager_view = eager.get_wgrad_tensor(persistent=True)
            gtp_module.initialize_graph_wgrad_rings()
            if not eager_first:
                eager_view = eager.get_wgrad_tensor(persistent=True)
            assert len(gtp_cuda_graphs._GRAPH_WGRAD_RINGS) == 1
            key, slots = next(iter(gtp_cuda_graphs._GRAPH_WGRAD_RINGS.items()))
            assert len(slots) == 2
            assert [slot.index for slot in slots] == [0, 1]
            assert all(slot.key == key for slot in slots)
            assert graphed[1]._gtp_graph_wgrad_ring_slot is slots[0]
            assert graphed[2]._gtp_graph_wgrad_ring_slot is slots[1]
            assert graphed[3]._gtp_graph_wgrad_ring_slot is slots[0]
            assert len(gtp_eager_wgrad._EAGER_WGRAD_RINGS) == 1
            assert not hasattr(frozen, "_gtp_eager_wgrad_ring_slot")
            assert eager_view.shape == (10, 4)
            eager_view.fill_(7)
            for slot in slots:
                slot.tensor.fill_(3)
            torch.testing.assert_close(eager_view, torch.full_like(eager_view, 7))
            assert len({slot.tensor.data_ptr() for slot in slots} | {eager_view.data_ptr()}) == 3
            assert all(slot is not old for slot in slots for old in old_slots)
            gtp_module.initialize_graph_wgrad_rings()
            assert next(iter(gtp_cuda_graphs._GRAPH_WGRAD_RINGS.values())) is slots
            assert eager.get_wgrad_tensor().data_ptr() == eager_view.data_ptr()
            old_slots = [*slots, eager._gtp_eager_wgrad_ring_slot]
            torch.cuda.synchronize()
            gtp_module.reset_gtp_state()
            assert not gtp_cuda_graphs._GRAPH_WGRAD_RINGS
            assert not gtp_eager_wgrad._EAGER_WGRAD_RINGS
            for weight in weights:
                assert not hasattr(weight, "_gtp_graph_wgrad_ring_slot")
                assert not hasattr(weight, "_gtp_eager_wgrad_ring_slot")

    @pytest.mark.parametrize(
        "async_reduction,ring_size",
        [(False, 1), (True, 1), (True, 2), (True, 8)],
        ids=["sync", "async-single-slot", "async-double-buffer", "async-excess-capacity"],
    )
    def test_persistent_wgrad_reuse_preserves_every_reduction(
        self, monkeypatch, four_rank_gtp_group, async_reduction, ring_size
    ):
        """Full gradients, padding and exactly-once completion survive shared/repeated writers."""
        group = four_rank_gtp_group
        rank = dist.get_rank(group)
        monkeypatch.setattr(gtp_eager_wgrad, "_EAGER_WGRAD_RINGS", {})
        monkeypatch.setattr(gtp_module, "_GTP_GROUPED_BUF_PARITY_COUNTER", {})
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "eager_wgrad_ring_size", ring_size)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", async_reduction)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "calculate_per_token_loss", False)
        # Both FC roles deliberately have the same shape; each has two independent experts.
        layers = []
        expected, completions = {}, {}
        for layer in range(5):
            roles = []
            for role in ("fc1", "fc2"):
                weights = [
                    gtp_module.GTPShardedParam(
                        torch.zeros(33, 16, dtype=torch.bfloat16, device="cuda")
                    )
                    for _ in range(2)
                ]
                for expert, weight in enumerate(weights):
                    weight.group, weight.pad_length, weight.expert_idx = group, 2, expert
                    weight.chain_id = f"GTP_remat_grouped_{role}_ungraphed"
                    weight.is_routed_expert = True
                    weight._debug_name = f"layers.{layer}.{role}.weight{expert}"
                    weight.main_grad = torch.full_like(weight, 0.5)
                    weight._double_buffer_parity()  # Normally assigned by the forward gathers.
                    expected[id(weight)] = weight.main_grad.clone()
                    completions[id(weight)] = 0

                    def completed(weight=weight):
                        completions[id(weight)] += 1

                    weight.register_grad_accum_hook(None, completed)
                weights[0].weight_list = weights
                roles.append(weights)
            layers.append(roles)
        for previous, current in zip(layers, layers[1:]):
            for prev_weights, weights in zip(previous, current):
                prev_weights[0].next_w, weights[0].prev_w = weights[0], prev_weights[0]
        monkeypatch.setattr(
            gtp_module,
            "_GTP_PARAMS",
            [weight for layer in layers for weights in layer for weight in weights],
        )

        # Invalid depths must fail before binding storage; the same writers then recover.
        for invalid_size in (0, -1):
            monkeypatch.setattr(gtp_module.GTP_CONFIG, "eager_wgrad_ring_size", invalid_size)
            with pytest.raises(ValueError, match="eager_wgrad_ring_size must be at least 1"):
                layers[0][0][0].get_wgrad_tensor(persistent=True)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "eager_wgrad_ring_size", ring_size)

        pointers = {}
        try:
            # Repeating the tail before the cascade drains its first RS exercises early reuse.
            for step in range(3):
                for layer_index in (4, 4, 3, 2, 1, 0):
                    for role_index in (1, 0):
                        weights = layers[layer_index][role_index]
                        if async_reduction:
                            with torch.cuda.stream(
                                gtp_module.get_rs_stream(weights[0].chain_id, group)
                            ):
                                torch.cuda._sleep(1_000_000)
                        grads = []
                        for weight in weights:
                            if step == 1:
                                # Skip acquisition so input preparation must finalize the old
                                # reader before copying a foreign gradient into the shared slot.
                                grad = torch.empty(
                                    weight._unsharded_shape,
                                    dtype=weight.main_grad.dtype,
                                    device=weight.device,
                                )
                            else:
                                grad = weight.get_wgrad_tensor(persistent=True)
                                prior = pointers.setdefault(id(weight), grad.data_ptr())
                                assert grad.data_ptr() == prior
                            base = (
                                torch.arange(130 * 16, device="cuda").view(130, 16) % 11 - 5
                            ).float() / 4 + (step + layer_index + weight.expert_idx) / 8
                            grad.copy_(base + rank / 4)
                            mean = torch.nn.functional.pad(base + 3 / 8, (0, 0, 0, 2))
                            expected[id(weight)].add_(mean.chunk(4)[rank])
                            grads.append(grad)
                        weights[0].finalize_group_grads(grads)
                torch.cuda.synchronize()
                for layer in layers:
                    for weights in layer:
                        for weight in weights:
                            torch.testing.assert_close(
                                weight.main_grad, expected[id(weight)], rtol=0, atol=0
                            )
                            assert not torch.count_nonzero(
                                weight._gtp_eager_wgrad_ring_slot.tensor[130:]
                            )
                            calls_per_step = 2 if layer is layers[-1] else 1
                            assert completions[id(weight)] == (step + 1) * calls_per_step
                # Allocate only the configured depth (or the number of writers if smaller).
                expected_slots = min(ring_size, len(layers)) * 2 * 2
                assert len(set(pointers.values())) == expected_slots
        finally:
            torch.cuda.synchronize()
            for layer in layers:
                for weights in layer:
                    weights[0]._wait_reduce_scatter(finalize_grad=True)


class TestGTPGraphWgradRing:
    @staticmethod
    def _make_padded_chain(count=4):
        group = _FakeGroup(size=2)
        weights = [GTPShardedParam(torch.randn(3, 4, device="cuda")) for _ in range(count)]
        for weight in weights:
            weight.group = group
            weight.chain_id = GTPChain.GRAPHED.value
            weight.pad_length = 2
            weight.main_grad = torch.empty_like(weight)
        for previous, current in zip(weights, weights[1:]):
            previous.next_w = current
            current.prev_w = previous
        return weights

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event test")
    def test_partial_cg_wgrad_ring_ownership(self, monkeypatch):
        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", False)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "graph_wgrad_ring_size", 2)
        monkeypatch.setattr(gtp_cuda_graphs, "_GRAPH_WGRAD_RINGS", {})

        weights = self._make_padded_chain()
        monkeypatch.setattr(gtp_module, "_GTP_PARAMS", weights)
        gtp_module.initialize_graph_wgrad_rings()

        slot_1 = weights[1]._gtp_graph_wgrad_ring_slot
        slot_2 = weights[2]._gtp_graph_wgrad_ring_slot
        slot_3 = weights[3]._gtp_graph_wgrad_ring_slot
        assert slot_1 is not slot_2
        assert slot_1 is slot_3
        assert len(gtp_cuda_graphs._GRAPH_WGRAD_RINGS) == 1
        assert slot_1.ready_event.query()

        capture_state = gtp_cuda_graphs.GTPCaptureCommState()
        monkeypatch.setattr(gtp_cuda_graphs, "_ACTIVE_CAPTURE_COMM_STATE", capture_state)
        logical_view = weights[1].get_wgrad_tensor()
        assert not capture_state.wgrad_ring_slots
        assert slot_1.tensor.shape == (6, 4)
        assert logical_view.shape == (4, 4)
        assert logical_view.data_ptr() == slot_1.tensor.data_ptr()

        logical_view.fill_(7)
        send_bufs, release_bufs = weights[1]._prepare_wgrad_reduce_scatter_inputs([logical_view])
        assert capture_state.wgrad_ring_slots == [slot_1]
        assert send_bufs[0] is slot_1.tensor
        # The ring slot is sent but never released; the feeding wgrad is released instead.
        assert release_bufs[0] is logical_view
        assert torch.count_nonzero(slot_1.tensor[4:]) == 0

        with pytest.raises(RuntimeError, match="increase GTP_CONFIG.graph_wgrad_ring_size"):
            weights[3]._prepare_wgrad_reduce_scatter_inputs([logical_view])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event test")
    def test_native_fp8_style_param_uses_wgrad_ring(self, monkeypatch):
        """GTP-tagged native-FP8 params are not GTPShardedParam instances."""

        class NativeFP8StyleParam:
            def __init__(self, group):
                self.is_gtp_weight_remat = True
                self.group = group
                self.chain_id = GTPChain.GRAPHED.value
                self.pad_length = 2
                self.expert_idx = 0
                self.device = torch.device("cuda")
                self.main_grad = torch.empty(3, 4, device=self.device)
                self._unsharded_shape = (4, 4)
                self._unsharded_shape_padded = (6, 4)
                self.prev_w = None
                self.next_w = None
                self._weights = [self]

        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", False)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "graph_wgrad_ring_size", 2)
        monkeypatch.setattr(gtp_cuda_graphs, "_GRAPH_WGRAD_RINGS", {})

        group = _FakeGroup(size=2)
        first = NativeFP8StyleParam(group)
        second = NativeFP8StyleParam(group)
        first.next_w = second
        second.prev_w = first
        monkeypatch.setattr(gtp_module, "_GTP_PARAMS", [first, second])

        gtp_module.initialize_graph_wgrad_rings()

        assert second._gtp_graph_wgrad_ring_slot.tensor.shape == (6, 4)
        assert len(gtp_cuda_graphs._GRAPH_WGRAD_RINGS) == 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event test")
    def test_rs_input_copies_into_ring(self, monkeypatch):
        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", False)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "graph_wgrad_ring_size", 2)
        monkeypatch.setattr(gtp_cuda_graphs, "_GRAPH_WGRAD_RINGS", {})

        weights = self._make_padded_chain(count=2)
        monkeypatch.setattr(gtp_module, "_GTP_PARAMS", weights)
        gtp_module.initialize_graph_wgrad_rings()

        wgrad = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
        send_bufs, release_bufs = weights[1]._prepare_wgrad_reduce_scatter_inputs([wgrad])
        rs_input = send_bufs[0]

        assert rs_input is weights[1]._gtp_graph_wgrad_ring_slot.tensor
        assert release_bufs[0] is wgrad
        torch.testing.assert_close(rs_input[:4], wgrad)
        assert torch.count_nonzero(rs_input[4:]) == 0


class TestActivationRecomputePhaseFlag:
    """Both MCore and TE checkpoint paths must report replay under BF16."""

    @pytest.mark.parametrize(
        "checkpoint_kind,nested",
        [
            ("native", False),
            ("cwo", False),
            ("cwo_no_te", False),
            ("te", False),
            ("te_raw", False),
            ("te", True),
        ],
    )
    def test_recompute_phase_flag_is_set_under_bf16(self, checkpoint_kind, nested):
        """Replay must skip forward-only DDP publication and ordinary forward prefetch."""
        _requires_multi_gpu(1)
        import transformer_engine.pytorch as te
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        from megatron.core.extensions.transformer_engine import te_checkpoint
        from megatron.core.tensor_parallel.random import CheckpointWithoutOutput, checkpoint

        assert not FP8GlobalStateManager.is_fp8_enabled(), "must run outside fp8_autocast"

        hidden, dtype = 128, torch.bfloat16
        observed = []

        class _Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = te.Linear(hidden, hidden, bias=False, params_dtype=dtype, device="cuda")

            def forward(self, x):
                observed.append(gtp_module.in_activation_recompute_phase())
                if nested:
                    # The inner checkpoint exits TE's forward context during outer replay.
                    inner = CheckpointWithoutOutput()
                    out = torch.nn.functional.gelu(inner.checkpoint(self.lin, x))
                    inner.discard_output_and_register_recompute(out)
                else:
                    out = self.lin(x)
                observed.append(gtp_module.in_activation_recompute_phase())
                return out

        x = torch.randn(8, hidden, dtype=dtype, device="cuda", requires_grad=True)
        probe = _Probe()
        if checkpoint_kind == "native":
            out = checkpoint(probe, False, x)
        elif checkpoint_kind in ("cwo", "cwo_no_te"):
            ckpt = CheckpointWithoutOutput(fp8=None if checkpoint_kind == "cwo_no_te" else False)
            out = torch.nn.functional.gelu(ckpt.checkpoint(probe, x))
            ckpt.discard_output_and_register_recompute(out)
        elif checkpoint_kind == "te":
            out = te_checkpoint(probe, False, None, None, x)
        else:
            out = te.checkpoint(
                probe,
                x,
                distribute_saved_activations=False,
                get_rng_state_tracker=None,
                tp_group=None,
            )
        out.sum().backward()  # Replays the forward for the second pair of observations.

        assert observed == [False, False, True, True], (
            f"expected False throughout original forward and True throughout replay, got {observed}: "
            "in_activation_recompute_phase no longer tracks BF16 activation recompute"
        )
        assert not gtp_module.in_activation_recompute_phase()


class TestGTPCaptureParamReadiness:
    def test_wgrad_finalization_registration_matches_hook_calls(self, monkeypatch):
        hook_calls = []

        class Param:
            main_grad = torch.empty(2, 3)
            dtype = torch.float32
            zero_out_wgrad = False

            def __init__(self):
                self.chain_id = GTPChain.GRAPHED.value
                self._grad_accum_hook = lambda: hook_calls.append(self)
                self.rs_states = []

            def _set_rs_state(self, state):
                self.rs_states.append(state)

        param = Param()

        with gtp_cuda_graphs.track_gtp_capture_comms() as capture:
            assert GTPShardedParam._handle_megatron_grad_accum(param) is None
            assert GTPShardedParam._handle_megatron_grad_accum(param) is None
            param.chain_id = GTPChain.UNGRAPHED.value
            assert GTPShardedParam._handle_megatron_grad_accum(param) is None
            param._grad_accum_hook = None
            assert GTPShardedParam._handle_megatron_grad_accum(param) is None

        assert capture.finalized_params == [param, param]
        assert hook_calls == [param, param, param]
        assert param.rs_states == [gtp_module.GTPWeightState.NONE] * 4

    def test_finalize_hook_plan_groups_streams_and_preserves_occurrences(self, monkeypatch):
        dense_group = object()
        expert_group = object()
        monkeypatch.setattr(
            cuda_graphs_module, "get_rs_stream", lambda chain_id, group: (chain_id, group)
        )

        class Param:
            def __init__(self, chain_id, group):
                self.chain_id = chain_id
                self.group = group

        dense = Param(GTPChain.GRAPHED.value, dense_group)
        fc1_chain = "GTP_remat_grouped_fc1_graphed"
        fc2_chain = "GTP_remat_grouped_fc2_graphed"
        expert = Param(fc1_chain, expert_group)
        expert_fc2 = Param(fc2_chain, expert_group)
        runner = type("Runner", (), {"gtp_remat": True})()

        cuda_graphs_module._CudaGraphRunner._set_gtp_finalize_hook_plan(
            runner, [dense, expert, dense, expert_fc2]
        )

        assert runner.finalized_during_bwd_capture == [dense, expert, dense, expert_fc2]
        assert runner._gtp_finalize_hook_plan == [
            ((GTPChain.GRAPHED.value, dense_group), [dense, dense]),
            ((fc1_chain, expert_group), [expert]),
            ((fc2_chain, expert_group), [expert_fc2]),
        ]

    def test_forward_gather_registers_params_before_ensuring_readiness(self, monkeypatch):
        class StopAfterReadiness(Exception):
            pass

        first = object()
        second = object()
        param = type("Param", (), {"_debug_name": "weight", "_weights": (first, second)})()
        readiness_calls = []

        monkeypatch.setattr(gtp_module, "nvtx_range_push", lambda _: None)
        monkeypatch.setattr(gtp_module, "in_activation_recompute_phase", lambda: False)

        def stop_after_readiness(params):
            readiness_calls.append(tuple(params))
            raise StopAfterReadiness

        monkeypatch.setattr(gtp_module, "ensure_params_ready", stop_after_readiness)

        with gtp_cuda_graphs.track_gtp_capture_comms() as capture:
            with pytest.raises(StopAfterReadiness):
                GTPShardedParam._all_gather_weight(param, async_op=False, fwd=True)

        assert readiness_calls == [(first, second)]
        assert capture.params_to_ensure_ready == [first, second]

    def test_param_readiness_records_unique_parameters(self):
        first = object()
        second = object()

        with gtp_cuda_graphs.track_gtp_capture_comms() as capture:
            gtp_cuda_graphs.register_capture_params_to_ensure_ready((first, second, first))
            gtp_cuda_graphs.register_capture_params_to_ensure_ready((second,))

        assert capture.params_to_ensure_ready == [first, second]

    def test_warmup_preserves_cross_graph_prefetch_state(self):
        class FakeParam:
            is_gtp_weight_remat = True
            _prefetch_handle = None
            _recompute_prefetch_handle = None

            def __init__(self, already_drained, recompute_already_drained):
                self._already_ag_drained = already_drained
                self._recompute_already_drained = recompute_already_drained

        incoming = FakeParam(already_drained=True, recompute_already_drained=True)
        ordinary = FakeParam(already_drained=False, recompute_already_drained=False)

        observed = []
        for _ in range(2):
            with preserve_gtp_prefetch_state(iter((incoming, ordinary))):
                observed.append((incoming._already_ag_drained, incoming._recompute_already_drained))
                # Each warmup consumes the incoming handoff and creates outgoing readiness.
                incoming._already_ag_drained = False
                incoming._recompute_already_drained = False
                ordinary._already_ag_drained = True
                ordinary._recompute_already_drained = True

        assert observed == [(True, True), (True, True)]
        assert incoming._already_ag_drained is True
        assert incoming._recompute_already_drained is True
        assert ordinary._already_ag_drained is False
        assert ordinary._recompute_already_drained is False
        assert incoming._prefetch_handle is None

    def test_drained_cross_graph_prefetch_still_waits_on_ag_event(self, monkeypatch):
        class ExpectedEventWait(Exception):
            pass

        calls = []

        class FakeEvent:
            def wait(self):
                calls.append("event_wait")
                raise ExpectedEventWait

        param = type(
            "Param",
            (),
            {
                "_already_ag_drained": True,
                "_weights": (),
                "ag_event": FakeEvent(),
                "_wait_param_gather": lambda self: calls.append("handle_wait"),
                "_residency_enabled": lambda self: False,
            },
        )()
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "check_param_states", False)

        with pytest.raises(ExpectedEventWait):
            GTPShardedParam._get_prefetched_weight(param, fwd=True)

        assert calls == ["event_wait"]
        assert param._already_ag_drained is False

    @pytest.mark.parametrize("is_async", [False, True])
    def test_synchronous_resident_gather_skips_ag_event_wait(self, monkeypatch, is_async):
        calls = []
        cached = torch.ones(4, 2)

        class FakeEvent:
            def wait(self):
                calls.append("event_wait")

        class FakeCache:
            def stamp_of(self, param, fwd):
                return gtp_module._GatherStamp(param, fwd, is_async=is_async)

            def get(self, ticket):
                return cached

        param = type(
            "Param",
            (),
            {
                "_already_ag_drained": False,
                "is_routed_expert": False,
                "requires_grad": False,
                "_ag_ticket_fwd": 0,
                "ag_event": FakeEvent(),
                "_wait_param_gather": lambda self: calls.append("handle_wait"),
                "_residency_enabled": lambda self: True,
                "_strip_padding": lambda self, tensor: tensor,
            },
        )()
        param._weights = (param,)
        monkeypatch.setattr(gtp_module.GTP_CONFIG, "check_param_states", False)
        monkeypatch.setattr(gtp_module, "get_global_GTP_cache", lambda: FakeCache())

        out = GTPShardedParam._get_prefetched_weight(param, fwd=True)

        assert torch.equal(out, cached)
        assert calls == (["handle_wait", "event_wait"] if is_async else ["handle_wait"])

    def test_drained_recompute_prefetch_still_waits_on_ag_event(self):
        class ExpectedEventWait(Exception):
            pass

        calls = []

        class FakeEvent:
            def wait(self):
                calls.append("event_wait")
                raise ExpectedEventWait

        param = type(
            "Param",
            (),
            {
                "_recompute_already_drained": True,
                "_weights": (),
                "_recompute_ag_event": FakeEvent(),
                "_wait_recompute_param_gather": lambda self: calls.append("handle_wait"),
            },
        )()

        with pytest.raises(ExpectedEventWait):
            GTPShardedParam._get_recompute_prefetched_weight(param)

        assert calls == ["event_wait"]
        assert param._recompute_already_drained is False

    def test_warmup_exception_is_not_masked_by_leaked_handle(self):
        class WarmupError(Exception):
            pass

        param = type(
            "Param",
            (),
            {
                "is_gtp_weight_remat": True,
                "_already_ag_drained": True,
                "_recompute_already_drained": True,
                "_prefetch_handle": None,
                "_recompute_prefetch_handle": None,
            },
        )()

        with pytest.raises(WarmupError):
            with preserve_gtp_prefetch_state((param,)):
                param._already_ag_drained = False
                param._prefetch_handle = object()
                raise WarmupError

        assert param._already_ag_drained is True
        assert param._recompute_already_drained is True

    def test_successful_warmup_rejects_leaked_handle_after_restoring_state(self):
        param = type(
            "Param",
            (),
            {
                "is_gtp_weight_remat": True,
                "_already_ag_drained": True,
                "_recompute_already_drained": False,
                "_prefetch_handle": None,
                "_recompute_prefetch_handle": None,
            },
        )()

        with pytest.raises(RuntimeError, match="undrained AG work"):
            with preserve_gtp_prefetch_state((param,)):
                param._already_ag_drained = False
                param._prefetch_handle = object()

        assert param._already_ag_drained is True
        assert param._recompute_already_drained is False

    def test_capture_comm_selection_keeps_chain_and_ownership_scoped(self):
        state = gtp_cuda_graphs.GTPCaptureCommState()
        graphed_param = type("Param", (), {"chain_id": GTPChain.GRAPHED.value})()
        ungraphed_param = type("Param", (), {"chain_id": GTPChain.UNGRAPHED.value})()
        graphed_ag_stream = object()
        graphed_rs_stream = object()
        ungraphed_ag_stream = object()

        state.register_comm(graphed_param, graphed_ag_stream, reduce_scatter=False)
        state.register_comm(graphed_param, graphed_ag_stream, reduce_scatter=False)
        state.register_comm(graphed_param, graphed_rs_stream, reduce_scatter=True)
        state.register_comm(ungraphed_param, ungraphed_ag_stream, reduce_scatter=False)

        params, ag_streams, rs_streams = state.get_comms_for_chain(GTPChain.GRAPHED.value)

        assert params == [graphed_param]
        assert ag_streams == [graphed_ag_stream]
        assert rs_streams == [graphed_rs_stream]

        # Both expert roles share streams but retain separate parameter ownership.
        expert_params = [
            type("Param", (), {"chain_id": chain})()
            for chain in gtp_module.get_graphed_chain_ids()
            if chain != GTPChain.GRAPHED.value
        ]
        for param in expert_params:
            state.register_comm(param, graphed_ag_stream, reduce_scatter=False)
            state.register_comm(param, graphed_rs_stream, reduce_scatter=True)
        params, ag_streams, rs_streams = state.get_comms_for_chains(
            gtp_module.get_graphed_chain_ids()
        )
        assert params == [graphed_param, *expert_params]
        assert ag_streams == [graphed_ag_stream]
        assert rs_streams == [graphed_rs_stream]

    def test_capture_comm_predicate_includes_future_graphed_chains(self, monkeypatch):
        state = gtp_cuda_graphs.GTPCaptureCommState()
        future = type("Param", (), {"chain_id": "future_captured"})()
        eager = type("Param", (), {"chain_id": "future_eager"})()
        for param, graphed in ((future, True), (eager, False)):
            monkeypatch.setitem(
                gtp_module._PREFETCH_CHAIN_METADATA,
                param.chain_id,
                gtp_module._PrefetchChainMetadata(grouped=True, graphed=graphed),
            )
        ag_stream, rs_stream = object(), object()
        for param in (future, eager, object()):
            state.register_comm(param, ag_stream, reduce_scatter=False)
            state.register_comm(param, rs_stream, reduce_scatter=True)
        params, ag_streams, rs_streams = state.get_comms_for_chains(gtp_module._chain_is_graphed)
        assert params == [future]
        assert ag_streams == [ag_stream]
        assert rs_streams == [rs_stream]

    def test_graphed_drain_ignores_params_without_chain_id(self):
        gtp_module.wait_async_comms(graphed_only=True, params=[object()])


# ---------------------------------------------------------------------------
# count_zeros_fp32 must exclude GTP alignment padding, end-to-end through the
# real distributed optimizer (build_model_and_main_param_groups stamps
# .gtp_pad_zeros; count_zeros_fp32 subtracts it).
# ---------------------------------------------------------------------------


def _worker_count_zeros_excludes_gtp_padding(rank, world_size, port):
    """GTP alignment padding is a permanent structural zero (never written by the wgrad GEMM),
    not a real zero gradient. Left uncorrected, count_zeros_fp32 over-counts by exactly the
    padding-element count on whichever (GTP-rank, DP-sub-shard) fragment physically owns it.

    OUT_F=48 with gtp_remat_size=2 forces real padding (48 is not a multiple of
    pad_for_alignment(16) * gtp_remat_size(2) = 32). With real random bf16 gradients, no element
    is coincidentally exactly zero, so:
      - the FIXED count_zeros() must report 0 (padding correctly excluded)
      - artificially zeroing the .gtp_pad_zeros correction (simulating the pre-fix code) must
        make count_zeros() jump by exactly pad_length * IN_F -- the total padding this weight
        carries, summed over however the distributed optimizer's DP-bucket slicing split it
        across ranks.
    """
    from megatron.core import parallel_state as ps
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.distributed.finalize_model_grads import (
        _allreduce_replicated_grads_over_gtp_remat_group,
    )
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    IN_F, OUT_F = 64, 48  # OUT_F not a multiple of pad_for_alignment * gtp_remat_size(2) -> pads.

    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=2
    )
    try:
        model_parallel_cuda_manual_seed(42)
        gtp_remat_group = ps.get_gtp_weight_remat_group()
        assert gtp_remat_group.size() == 2, f"expected gtp_remat=2, got {gtp_remat_group.size()}"

        layer = _make_gtp_linear(IN_F, OUT_F, gtp_remat_group)
        w = layer.weight
        assert isinstance(w, GTPShardedParam)
        alignment = gtp_module.GTP_CONFIG.pad_for_alignment * gtp_remat_group.size()
        expected_pad_length = (alignment - OUT_F % alignment) % alignment
        assert (
            w.pad_length == expected_pad_length > 0
        ), f"test needs real padding to exercise the fix, got pad_length={w.pad_length}"
        pad_elems = w.pad_length * IN_F

        tconfig = TransformerConfig(
            num_attention_heads=1, num_layers=1, hidden_size=IN_F, tensor_model_parallel_size=1
        )
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=False
        )
        module = torch.nn.Sequential(layer)
        ddp_model = DistributedDataParallel(tconfig, ddp_config, module)

        opt_config = OptimizerConfig(
            optimizer='adam',
            lr=0.01,
            bf16=True,
            use_distributed_optimizer=True,
            use_precision_aware_optimizer=False,
            main_params_dtype=torch.float32,
            main_grads_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            log_num_zeros_in_grad=True,
        )
        optim = get_megatron_optimizer(opt_config, [ddp_model])

        optim.zero_grad()
        ddp_model.zero_grad_buffer()
        torch.manual_seed(1000 + rank)
        x = torch.randn(8, IN_F, dtype=torch.bfloat16, device='cuda')
        out = ddp_model.module(x)
        loss = out.float().mean()
        loss.backward()
        ddp_model.finish_grad_sync()
        _allreduce_replicated_grads_over_gtp_remat_group(
            [ddp_model],
            ps.get_gtp_weight_remat_group(check_initialized=False),
            ps.get_expert_gtp_weight_remat_group(check_initialized=False),
        )
        # count_zeros() reads the master-shard .grad, which optim.step() normally populates as
        # its first internal step. Do that copy explicitly so count_zeros() can be exercised
        # standalone, without running (and being coupled to) the rest of step()'s update logic.
        for sub_optimizer in getattr(optim, 'chained_optimizers', [optim]):
            sub_optimizer._copy_model_grads_to_main_grads()

        num_zeros_fixed = optim.count_zeros()
        assert num_zeros_fixed == 0, (
            f"expected 0 zeros with real random gradients (padding correctly excluded), "
            f"got {num_zeros_fixed}"
        )

        # Simulate the pre-fix code: zero out this rank's own .gtp_pad_zeros correction(s) --
        # whatever fraction of the padding the distributed optimizer's DP-bucket slicing handed
        # to this rank -- then restore it.
        params = optim.get_parameters()
        pad_attrs = [(p, getattr(p, "gtp_pad_zeros", 0)) for p in params]
        for p, saved in pad_attrs:
            if saved:
                p.gtp_pad_zeros = 0
        try:
            num_zeros_unfixed = optim.count_zeros()
        finally:
            for p, saved in pad_attrs:
                if saved:
                    p.gtp_pad_zeros = saved

        assert num_zeros_unfixed - num_zeros_fixed == pad_elems, (
            f"expected the pre-fix simulation to over-count by exactly pad_elems={pad_elems}, "
            f"got delta={num_zeros_unfixed - num_zeros_fixed} "
            f"(fixed={num_zeros_fixed}, unfixed={num_zeros_unfixed})"
        )
    finally:
        ps.destroy_model_parallel()
        GTPShardedParam._chain_state.clear()


class TestGTPCountZerosExcludesPadding:
    def test_count_zeros_excludes_gtp_padding_end_to_end(self):
        """Real DistributedOptimizer + count_zeros_fp32: GTP alignment padding must not be
        counted as zero gradient. Regression test for the count_zeros_fp32 + distrib_optimizer
        .gtp_pad_zeros wiring."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_count_zeros_excludes_gtp_padding, 4)


# ---------------------------------------------------------------------------
# TestGTPReplicatedBias - the linear bias must stay replicated, not follow the weight
# ---------------------------------------------------------------------------


def _worker_bias_is_replicated(rank, world_size, port, gtp_remat_size):
    from megatron.core import parallel_state as ps
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    hidden, out_features, bias_value = 256, 512, 100.0
    ps.destroy_model_parallel()
    ps.initialize_model_parallel(gtp_remat_size=gtp_remat_size)
    try:
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=['tp', 'cp', 'pp', 'ep', 'expt_tp', 'gtp_remat', 'expt_gtp_remat']
        )
        layer = TEColumnParallelLinear(
            hidden,
            out_features,
            config=TransformerConfig(
                num_layers=1,
                hidden_size=hidden,
                num_attention_heads=8,
                add_bias_linear=True,
                params_dtype=torch.bfloat16,
                bf16=True,
            ),
            init_method=lambda w: nn.init.normal_(w, std=0.02),
            gather_output=False,
            bias=True,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name=None,
            pg_collection=pg_collection,
        ).cuda()

        assert layer.bias.shape == (out_features,), (
            f"bias is {tuple(layer.bias.shape)} at GTP_remat={gtp_remat_size}; expected the "
            f"replicated size ({out_features},)"
        )

        # The shape alone is not enough: a sharded bias fails silently, still returning the full
        # out_features but biasing only the first out_features/gtp_remat_size columns.
        with torch.no_grad():
            layer.bias.fill_(bias_value)
        shard = layer.weight.data.contiguous()
        shards = [torch.empty_like(shard) for _ in range(gtp_remat_size)]
        dist.all_gather(shards, shard, group=pg_collection.gtp_remat)
        full_weight = torch.cat(shards, dim=0)[:out_features].float()

        inputs = torch.randn(8, hidden, dtype=torch.bfloat16, device="cuda")
        dist.broadcast(inputs, src=0)
        # GTP writes the reduce-scattered wgrad here; it must exist before backward.
        layer.weight.main_grad = torch.zeros(
            layer.weight.shape, dtype=torch.bfloat16, device="cuda"
        )

        applied = (layer(inputs)[0].float() - inputs.float() @ full_weight.T).mean(dim=0)
        missing = (applied - bias_value).abs() > 1.0
        assert not missing.any(), (
            f"{int(missing.sum())} of {out_features} outputs did not receive the bias at "
            f"GTP_remat={gtp_remat_size}: the bias is still sharded"
        )
    finally:
        ps.destroy_model_parallel()
        GTPShardedParam._chain_state.clear()


class TestGTPReplicatedBias:
    @pytest.mark.parametrize("gtp_remat_size", [2, 4])
    def test_bias_is_replicated(self, gtp_remat_size):
        """``_gtp_pre_init`` gives TE a pre-sharded ``out_features`` and TE sizes the bias from it,
        so without ``_gtp_restore_replicated_bias`` the bias is sharded too (256 of 512 outputs
        biased at GTP_remat=2, with no error)."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_bias_is_replicated, 4, gtp_remat_size)


_NO_CALCULATOR = object()


class TestWgradAccumBatchSchedule:
    """Accumulation requires PP1, regardless of the global batch calculator."""

    def _tag_output_layer(self, monkeypatch, schedule, pipeline_size):
        """Enabled flag for one output_layer param, under the calculator production builds."""
        from types import SimpleNamespace

        from megatron.core import num_microbatches_calculator as nmb

        nmb.destroy_num_microbatches_calculator()
        if schedule is not _NO_CALCULATOR:
            nmb.init_num_microbatches_calculator(
                rank=0,
                global_batch_size=None if schedule else 32,
                micro_batch_size=1,
                data_parallel_size=1,
                step_batch_size_schedule=schedule,
            )
        # Only the parameter name and pipeline size drive eligibility.
        monkeypatch.setattr(gtp_module, "is_gtp_param", lambda p: True)
        param = SimpleNamespace()
        try:
            gtp_module.tag_gtp_params_with_names(
                SimpleNamespace(
                    config=SimpleNamespace(pipeline_model_parallel_size=pipeline_size),
                    named_parameters=lambda: [("module.output_layer.weight", param)],
                )
            )
        finally:
            nmb.destroy_num_microbatches_calculator()
        return param._wgrad_accum_enabled

    @pytest.mark.parametrize(
        "schedule, pipeline_size, enabled",
        [(None, 1, True), ("0:16 1000:32", 1, True), (_NO_CALCULATOR, 1, True), (None, 2, False)],
        ids=["fixed-batch", "step-schedule", "no-calculator", "pipeline"],
    )
    def test_accumulation_enabled(self, monkeypatch, schedule, pipeline_size, enabled):
        assert self._tag_output_layer(monkeypatch, schedule, pipeline_size) is enabled

    def test_deterministic_tied_embedding_preserves_accumulated_output_grad(self, monkeypatch):
        """Deterministic GTPEmbeddingWeight backward must accumulate into a tied weight's
        pending ``_wgrad_accum_buf`` instead of overwriting output-layer gradients."""
        from megatron.core.tensor_parallel.gtp_wgrad_accumulation import WgradAccumulationWindow

        reduced = []
        pool_buf = torch.full((4, 2), -99.0, dtype=torch.float32)

        class FakeTiedParam(torch.nn.Parameter):
            def __new__(cls):
                return super().__new__(cls, torch.zeros(4, 2, dtype=torch.bfloat16))

        weight = FakeTiedParam()
        weight.main_grad = torch.zeros(4, 2, dtype=torch.float32)
        weight._wgrad_accum_enabled = True
        weight._wgrad_accum_buf = None
        weight._wgrad_accum_window = WgradAccumulationWindow()
        weight.chain_id = gtp_module.GTPChain.UNGRAPHED.value
        weight._gtp_graph_wgrad_ring_slot = None
        weight._debug_name = "embedding.word_embeddings.weight"
        weight._weights = (weight,)

        weight._can_accumulate_wgrad = GTPShardedParam._can_accumulate_wgrad.__get__(weight)
        weight.record_wgrad_forward = GTPShardedParam.record_wgrad_forward.__get__(weight)
        weight.record_wgrad_consume = GTPShardedParam.record_wgrad_consume.__get__(weight)
        weight.flush_accumulated_wgrad = GTPShardedParam.flush_accumulated_wgrad.__get__(weight)
        weight.all_gather_and_prefetch = (
            lambda fwd=True: weight.detach().clone().requires_grad_(True)
        )
        weight.get_wgrad_tensor = lambda: (
            weight._wgrad_accum_buf if weight._wgrad_accum_buf is not None else pool_buf
        )

        def fake_rs(wgrad, nvtx_label=None, async_op=None, collect_at_fence=False):
            if weight._wgrad_accum_buf is not None and wgrad is weight._wgrad_accum_buf:
                if weight._wgrad_accum_window.ready_to_reduce:
                    weight.flush_accumulated_wgrad(async_op=None)
                return None
            reduced.append(wgrad.clone())
            weight.main_grad.add_(wgrad)
            return None

        weight.wgrad_reduce_scatter = fake_rs
        monkeypatch.setattr(gtp_module, "_GTP_PENDING_WGRAD_ACCUM", set())
        monkeypatch.setattr(gtp_module, "_chain_is_graphed", lambda chain_id: False)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

        # Two microbatches sharing one tied weight between output_layer and deterministic lookup.
        # Row 3 is never indexed by embedding lookup; output_layer writes 7 then 8 to row 3.
        seen_ids = torch.tensor([0, 1], dtype=torch.long)
        output_grads = [
            torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [7.0, 7.0]], dtype=torch.float32),
            torch.tensor([[3.0, 3.0], [4.0, 4.0], [0.0, 0.0], [8.0, 8.0]], dtype=torch.float32),
        ]
        emb_upstreams = [
            torch.tensor([[10.0, 10.0], [20.0, 20.0]], dtype=torch.bfloat16),
            torch.tensor([[30.0, 30.0], [40.0, 40.0]], dtype=torch.bfloat16),
        ]
        emb_outs = []
        for _ in range(2):
            weight.record_wgrad_forward()
            emb_w = gtp_module.GTPEmbeddingWeight.apply(weight)
            emb_outs.append(emb_w[seen_ids])
            weight.record_wgrad_forward()
        weight._wgrad_accum_window.finish_forward()

        for mb in (1, 0):
            # Output-layer backward writes/adds into the shared accumulation buffer.
            buf = weight.get_wgrad_tensor()
            if weight.record_wgrad_consume(buf):
                buf.add_(output_grads[mb])
            else:
                buf.copy_(output_grads[mb])
            weight.wgrad_reduce_scatter(buf)
            # Deterministic embedding backward follows on the same tied weight.
            emb_outs[mb].backward(emb_upstreams[mb])

        assert len(reduced) == 1
        expected = torch.tensor(
            [[44.0, 44.0], [66.0, 66.0], [0.0, 0.0], [15.0, 15.0]], dtype=torch.float32
        )
        assert torch.equal(weight.main_grad, expected)

    def test_full_iteration_validation_ends_gather_iteration(self, monkeypatch):
        """Forward-only validation under full-iteration capture must clear residency between
        warmup and capture so the validation graph records its own all-gathers."""
        cache = gtp_module.GTPWeightCache()
        buf = torch.zeros(4, 2)
        gather_calls = []

        class FakeParam:
            chain_id = gtp_module.GTPChain.GRAPHED.value
            _ag_ticket_fwd = 0
            _prefetch_handle = None
            _already_ag_drained = False
            _need_weight_prefetch = False
            next_w = None
            is_routed_expert = False
            requires_grad = False

            def _wait_param_gather(self):
                self._prefetch_handle = None

        param = FakeParam()
        param._weights = (param,)
        param._residency_enabled = GTPShardedParam._residency_enabled.__get__(param)
        param._prefetch_available = GTPShardedParam._prefetch_available.__get__(param)

        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", True)
        monkeypatch.setattr(gtp_module, "_AG_STREAMS", {})
        monkeypatch.setattr(gtp_module, "_GTP_PARAMS", [param])
        monkeypatch.setattr(gtp_module, "_inflight_comm_params", set())
        monkeypatch.setattr(gtp_module, "get_global_GTP_cache", lambda: cache)
        monkeypatch.setattr(cache, "_slot", lambda p, fwd: type("Slot", (), {"buf": buf})())
        plan = gtp_module._PrefetchPlan()
        plan.consumes = [param]
        plan.prefetches = {}
        monkeypatch.setattr(
            GTPShardedParam,
            "_chain_state",
            {param.chain_id: {"fwd": plan, "bwd": gtp_module._PrefetchPlan()}},
        )

        def eval_forward_step():
            if not param._prefetch_available(True):
                gather_calls.append("gather")
                cache.stamp(buf, param, None, ordered=False)
            assert param._prefetch_available(True)
            gtp_module.wait_for_gtp_all_gather_on_current_stream()

        # Validation warmup gathers and clears residency at the end of the step.
        eval_forward_step()
        assert len(gather_calls) == 1
        assert cache.stamp_of(param, True) is None
        assert plan.cursor == 0

        # Validation capture must still issue its gather (not reuse warmup's buffer).
        gather_calls.clear()
        eval_forward_step()
        assert len(gather_calls) == 1
        assert cache.stamp_of(param, True) is None


def test_overlapping_backwards_drain_independently_per_chain(monkeypatch):
    """Nested/overlapping eager backwards on different chains drain independently."""
    from collections import defaultdict
    from types import SimpleNamespace

    staged = {}
    monkeypatch.setattr(gtp_module.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp_module.GTP_CONFIG, "wgrad_finalize_depth", 2)
    monkeypatch.setattr(gtp_module, "_INFLIGHT_WGRAD_RS", defaultdict(list))
    monkeypatch.setattr(gtp_module, "_INFLIGHT_WGRAD_RS_AT_FENCE", [])
    monkeypatch.setattr(gtp_module, "_inflight_comm_params", set())
    monkeypatch.setattr(gtp_module, "_chain_is_graphed", lambda _cid: False)
    monkeypatch.setattr(gtp_module, "_chain_is_grouped", lambda _cid: False)
    monkeypatch.setattr(gtp_module, "get_rs_stream", lambda _cid, _g: None)
    monkeypatch.setattr(gtp_module, "register_capture_comm", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        gtp_module,
        "get_global_GTP_cache",
        lambda: SimpleNamespace(get=staged.__getitem__, release=lambda t: staged.pop(t, None)),
    )

    class _Stub(SimpleNamespace):
        __hash__ = object.__hash__

    def _make_stub(name, chain_id):
        s = _Stub(
            _debug_name=name,
            chain_id=chain_id,
            group=None,
            prev_w=object(),
            _wgrad_accum_buf=None,
            _wgrad_input_bufs=None,
            _wgrad_rs_handle=None,
            _rs_ticket=f"t_{name}",
            main_grad=torch.zeros(4),
            rs_event=SimpleNamespace(record=lambda: None, wait=lambda: None),
            _wait_reduce_scatter=lambda: True,
            _handle_megatron_grad_accum=lambda _p: None,
        )
        s._weights = [s]
        for attr in (
            "_drain_own_reduce_scatter",
            "_max_inflight_wgrad_rs",
            "_finalize_pending_wgrad_rs",
        ):
            setattr(s, attr, lambda fn=getattr(gtp_module.GTPShardedParam, attr): fn(s))

        def _fake_rs(grads, **_kw):
            staged[s._rs_ticket] = grads[0].clone()
            return [staged[s._rs_ticket]], object(), None

        s._reduce_scatter = _fake_rs
        return s

    param_a, param_b = _make_stub("w_a", "chain_a"), _make_stub("w_b", "chain_b")
    obs = {}

    class _Inner(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            gtp_module.GTPShardedParam.wgrad_reduce_scatter(param_b, torch.ones(4))
            return g

    class _Outer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            gtp_module.GTPShardedParam.wgrad_reduce_scatter(param_a, torch.full((4,), 2.0))
            with torch.enable_grad():
                _Inner.apply(torch.ones(4, requires_grad=True)).sum().backward()
            obs["b"], obs["a"] = param_b.main_grad.clone(), param_a.main_grad.clone()
            obs["qb"] = list(gtp_module._INFLIGHT_WGRAD_RS["chain_b"])
            obs["qa"] = list(gtp_module._INFLIGHT_WGRAD_RS["chain_a"])
            return g

    _Outer.apply(torch.ones(4, requires_grad=True)).sum().backward()
    torch.testing.assert_close(obs["b"], torch.ones(4))
    torch.testing.assert_close(obs["a"], torch.zeros(4))
    assert obs["qb"] == [] and obs["qa"] == [param_a]
    torch.testing.assert_close(param_a.main_grad, torch.full((4,), 2.0))
    assert gtp_module._INFLIGHT_WGRAD_RS["chain_a"] == []


def test_recycle_inflight_symm_wgrad_buf_order_and_full_iteration_depth(monkeypatch):
    """Verify send-buffer recycling ordering (stops behind larger RS) and chain depth policy."""
    from collections import defaultdict
    from types import SimpleNamespace

    group, chain_id, released = object(), gtp_module.GTPChain.GRAPHED.value, []
    monkeypatch.setattr(gtp_module.GTP_CONFIG, "wgrad_finalize_depth", 3)
    monkeypatch.setattr(gtp_module, "_INFLIGHT_WGRAD_RS", defaultdict(list))

    def _entry(shape):
        e = SimpleNamespace(
            chain_id=chain_id,
            _unsharded_shape_padded=shape,
            main_grad=torch.zeros(1, dtype=torch.bfloat16),
            group=group,
            _rs_completion_recorded=True,
            rs_event=object(),
            _wgrad_input_bufs=[object()],
        )
        e._weights = [e]

        def _release(attrs, ready_event=None):
            released.append((e, attrs, ready_event))
            e._wgrad_input_bufs = None

        e._release_wgrad_scratch = _release
        return e

    big, small = _entry((64, 64)), _entry((16, 16))
    gtp_module._INFLIGHT_WGRAD_RS[chain_id] = [big, small]

    # Smaller shape behind larger unrecycled RS is skipped; larger recycles; then smaller recycles.
    gtp_module.GTPShardedParam._recycle_inflight_symm_wgrad_buf(_entry((16, 16)))
    assert released == []
    gtp_module.GTPShardedParam._recycle_inflight_symm_wgrad_buf(_entry((64, 64)))
    assert released == [(big, ("_wgrad_input_bufs",), big.rs_event)]
    gtp_module.GTPShardedParam._recycle_inflight_symm_wgrad_buf(_entry((16, 16)))
    assert released[-1] == (small, ("_wgrad_input_bufs",), small.rs_event)
    assert gtp_module._INFLIGHT_WGRAD_RS[chain_id] == [big, small]

    # Depth policy: dense eager/full-CG, grouped eager (default 1, opt-in > 1), graphed grouped (1).
    def _depth_of(cid):
        return gtp_module.GTPShardedParam._max_inflight_wgrad_rs(SimpleNamespace(chain_id=cid))

    dense_u, dense_g = gtp_module.GTPChain.UNGRAPHED.value, gtp_module.GTPChain.GRAPHED.value
    grp_u = f"{gtp_module._GTP_REMAT_GROUPED_FC1}_ungraphed"
    grp_g = f"{gtp_module._GTP_REMAT_GROUPED_FC1}_graphed"
    monkeypatch.setattr(gtp_module, "_FULL_ITERATION", False)
    assert (_depth_of(dense_u), _depth_of(grp_u), _depth_of(dense_g), _depth_of(grp_g)) == (
        3,
        1,
        1,
        1,
    )
    monkeypatch.setattr(gtp_module.GTP_CONFIG, "grouped_wgrad_finalize_depth", 2)
    assert (_depth_of(grp_u), _depth_of(grp_g)) == (2, 1)
    monkeypatch.setattr(gtp_module, "_FULL_ITERATION", True)
    assert (_depth_of(dense_g), _depth_of(grp_g)) == (3, 1)
