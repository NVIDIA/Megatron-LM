# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
import torch.nn as nn

from megatron.core import parallel_state
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.mamba_context_parallel import (
    MambaContextParallel,
    _redo_attention_load_balancing,
    _undo_attention_load_balancing,
)
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine_torch as tex
except ImportError:
    tex = None


@pytest.mark.internal
class TestMambaContextParallel:

    @pytest.mark.parametrize(
        "ngroups_local_tp, cp_size, D_has_hdim",
        [
            (16, 4, False),  # ngroups_local_tp > cp_size
            (8, 8, False),  # ngroups_local_tp == cp_size
            (4, 8, False),  # ngroups_local_tp < cp_size
            (1, 4, True),  # ngroups_local_tp < cp_size
        ],
    )
    def test_forward(self, ngroups_local_tp, cp_size, D_has_hdim):
        if Utils.world_size < cp_size:
            pytest.skip(f"requires {cp_size} ranks, got {Utils.world_size}")
        Utils.initialize_model_parallel(context_parallel_size=cp_size)

        dtype = torch.bfloat16
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        headdim = 64
        d_inner_local_tp = cp_size * headdim
        nheads_local_tp = d_inner_local_tp // headdim
        d_state = 128

        conv_dim = d_inner_local_tp + 2 * ngroups_local_tp * d_state
        conv_bias = True
        d_conv = 4
        # weight shape: [conv_dim, 1, d_conv]
        # bias shape: [conv_dim]
        conv1d_cp1 = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            device=device,
            dtype=dtype,
        )

        dt_bias_cp1 = torch.rand(nheads_local_tp, device=device, dtype=dtype)
        A_log_cp1 = torch.rand(nheads_local_tp, device=device, dtype=dtype)
        D_cp1 = torch.rand(
            d_inner_local_tp if D_has_hdim else nheads_local_tp, device=device, dtype=dtype
        )

        cp = MambaContextParallel(
            cp_group=parallel_state.get_context_parallel_group(),
            d_inner_local_tp=d_inner_local_tp,
            nheads_local_tp=nheads_local_tp,
            ngroups_local_tp=ngroups_local_tp,
            d_state=d_state,
            conv1d_weight_cp1=conv1d_cp1.weight,
            conv1d_bias_cp1=conv1d_cp1.bias,
            conv1d_padding=conv1d_cp1.padding[0],
            dt_bias_cp1=dt_bias_cp1,
            A_log_cp1=A_log_cp1,
            D_cp1=D_cp1,
            D_has_hdim=D_has_hdim,
        )

        sequence_length = cp_size * 2
        batch_size = 1

        # pre_conv_ssm
        sequence_length_cp = sequence_length // cp_size
        in_hidden = 2 * d_inner_local_tp + 2 * ngroups_local_tp * d_state + nheads_local_tp
        in_shape = [sequence_length_cp, batch_size, in_hidden]
        in_tensor = torch.rand(in_shape, device=device, dtype=dtype)
        pre_conv_ssm_tensor = cp.pre_conv_ssm(in_tensor)
        if ngroups_local_tp < cp_size:
            repeat_groups = cp_size // ngroups_local_tp
        else:
            repeat_groups = 1
        repeated_groups_size = ngroups_local_tp * d_state * repeat_groups
        expected_hidden = (
            2 * d_inner_local_tp + 2 * repeated_groups_size + nheads_local_tp
        ) // cp_size
        assert list(pre_conv_ssm_tensor.shape) == [sequence_length, batch_size, expected_hidden]

        d_inner_local_tpcp = d_inner_local_tp // cp_size

        # post_conv_ssm
        y_shape = [sequence_length, batch_size, d_inner_local_tpcp]
        y_tensor = torch.rand(y_shape, device=device, dtype=dtype)
        y_tensor = cp.post_conv_ssm(y_tensor)
        assert list(y_tensor.shape) == [sequence_length_cp, batch_size, d_inner_local_tp]

        # conv1d
        conv_dim_cp = (d_inner_local_tp + 2 * repeated_groups_size) // cp_size
        conv_input_shape = [batch_size, conv_dim_cp, sequence_length]
        conv_input = torch.rand(conv_input_shape, device=device, dtype=dtype)
        conv_output = cp.conv1d(conv_input)
        assert list(conv_output.shape) == [batch_size, conv_dim_cp, sequence_length + d_conv - 1]

        # conv1d_channels
        assert cp.conv1d_channels() == conv_dim_cp

        # get_conv1d_weight
        assert list(cp.get_conv1d_weight().shape) == [conv_dim_cp, 1, d_conv]

        # get_conv1d_bias
        assert list(cp.get_conv1d_bias().shape) == [conv_dim_cp]

        nheads_local_tpcp = nheads_local_tp // cp_size

        # get_dt_bias
        assert list(cp.get_dt_bias().shape) == [nheads_local_tpcp]

        # get_A_log
        assert list(cp.get_A_log().shape) == [nheads_local_tpcp]

        # get_D
        assert list(cp.get_D().shape) == [d_inner_local_tpcp if D_has_hdim else nheads_local_tpcp]

        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "nheads_tp, ngroups_tp, cp_size, expected_error_message",
        [
            (3, 2, 2, "TP-local head count 3 must be divisible by runtime CP size 2"),
            (12, 3, 4, "runtime CP size 4 must be divisible by TP-local group count 3"),
            (12, 3, 2, "TP-local group count 3 must be divisible by runtime CP size 2"),
        ],
    )
    def test_error_check(self, nheads_tp, ngroups_tp, cp_size, expected_error_message):
        Utils.initialize_model_parallel(context_parallel_size=cp_size)
        with pytest.raises(AssertionError, match=expected_error_message):
            cp = MambaContextParallel(
                cp_group=parallel_state.get_context_parallel_group(),
                d_inner_local_tp=nheads_tp,
                nheads_local_tp=nheads_tp,
                ngroups_local_tp=ngroups_tp,
                d_state=None,
                conv1d_weight_cp1=None,
                conv1d_bias_cp1=None,
                conv1d_padding=0,
                dt_bias_cp1=None,
                A_log_cp1=None,
                D_cp1=None,
                D_has_hdim=False,
            )
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and tex is not None and is_te_min_version("1.10.0")),
        reason="requires CUDA and Transformer Engine >= 1.10",
    )
    def test_thd_load_balancing_trailing_padding(self):
        Utils.initialize_distributed()
        cu = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu,
            cu_seqlens_kv_padded=cu,
        )
        x = torch.arange(128 * 4, device="cuda", dtype=torch.float32).view(128, 1, 4)
        x.requires_grad_(True)
        prev_fill = torch.utils.deterministic.fill_uninitialized_memory
        torch.utils.deterministic.fill_uninitialized_memory = True
        try:
            redone = _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
            undone = _undo_attention_load_balancing(redone, cp_size=2, packed_seq_params=params)
            grad_out = torch.randn_like(undone)
            undone.backward(grad_out)
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = prev_fill

        assert torch.equal(undone, x)
        assert torch.equal(x.grad, grad_out)
        for rank in range(2):
            expected_idx = tex.thd_get_partitioned_indices(cu, 128, 2, rank)[:16].long()
            rank_slice = redone[rank * 64 : rank * 64 + 16]
            assert torch.equal(rank_slice, x[expected_idx])

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and tex is not None and is_te_min_version("1.10.0")),
        reason="requires CUDA and Transformer Engine >= 1.10",
    )
    def test_thd_load_balancing_reused_params_after_broadcast(self):
        if Utils.world_size < 2:
            pytest.skip(f"requires 2 ranks, got {Utils.world_size}")
        Utils.initialize_model_parallel(context_parallel_size=2)
        try:
            cp_group = parallel_state.get_context_parallel_group()
            src_rank = torch.distributed.get_process_group_ranks(cp_group)[0]
            cu = torch.tensor([0, 4, 16], dtype=torch.int32, device="cuda")
            params = PackedSeqParams(
                qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu
            )
            x = torch.arange(16, device="cuda", dtype=torch.float32).view(16, 1, 1)

            _undo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
            _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)

            if torch.distributed.get_rank() == src_rank:
                cu.copy_(torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda"))
            torch.distributed.broadcast(cu, src=src_rank, group=cp_group)

            actual_undo = _undo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
            actual_redo = _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)

            fresh_cu = torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda")
            fresh_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=fresh_cu,
                cu_seqlens_kv=fresh_cu,
                cu_seqlens_q_padded=fresh_cu,
            )
            expected_undo = _undo_attention_load_balancing(
                x, cp_size=2, packed_seq_params=fresh_params
            )
            expected_redo = _redo_attention_load_balancing(
                x, cp_size=2, packed_seq_params=fresh_params
            )
            assert torch.equal(actual_undo, expected_undo)
            assert torch.equal(actual_redo, expected_redo)
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and tex is not None and is_te_min_version("1.10.0")),
        reason="requires CUDA and Transformer Engine >= 1.10",
    )
    def test_thd_load_balancing_cuda_graph_capture_and_replay(self):
        Utils.initialize_distributed()
        cu = torch.tensor([0, 4, 16], dtype=torch.int32, device="cuda")
        params = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu
        )
        x = torch.arange(16, device="cuda", dtype=torch.float32).view(16, 1, 1)

        # Warmup on the same PackedSeqParams before capture.
        _undo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
        _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_undo = _undo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)
            out_redo = _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=params)

        cu.copy_(torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()

        fresh_cu = torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda")
        fresh_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=fresh_cu,
            cu_seqlens_kv=fresh_cu,
            cu_seqlens_q_padded=fresh_cu,
        )
        expected_undo = _undo_attention_load_balancing(x, cp_size=2, packed_seq_params=fresh_params)
        expected_redo = _redo_attention_load_balancing(x, cp_size=2, packed_seq_params=fresh_params)
        assert torch.equal(out_undo, expected_undo)
        assert torch.equal(out_redo, expected_redo)
