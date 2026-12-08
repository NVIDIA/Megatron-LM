# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""
Context parallel support for Gated Delta Product (GDP) with num_householder > 1.

The key difference from GDNContextParallel (which assumes a single copy of V/K/b)
is that GDP has `num_householder` copies of V, K, and b (beta). The in_proj output
layout is:

    [z(d_inner), V(d_inner*M), K(ngroups*d_state*M), Q(ngroups*d_state), b(nheads*M), a(nheads)]

where M = num_householder. Similarly, the conv1d operates on:

    [V(d_inner*M), K(ngroups*d_state*M), Q(ngroups*d_state)]

The all-to-all communication and parameter slicing must account for this.

Strategy for householder-multiplied tensors (V, K, b):
    We fold the M (householder) dimension into the batch dimension before calling
    the standard all-to-all, then unfold afterward. This ensures each householder
    copy is independently partitioned by heads across CP ranks.
"""

import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.packed_seq_params import PackedSeqParams

# Re-use the load balancing and all-to-all helpers from the existing module.
# The load-balancing helpers already handle packed (THD) input via their
# ``packed_seq_params`` argument, so GDP just threads it through below.
from megatron.core.ssm.mamba_context_parallel import (
    _all_to_all_hp2cp,
    _redo_attention_load_balancing,
    _undo_attention_load_balancing,
)
from megatron.core.tensor_parallel.mappings import all_to_all


class GDPContextParallel:
    """
    Context parallel support for Gated Delta Product (GDP) models with num_householder >= 1.

    Handles the "all-to-all" CP strategy where heads are partitioned across CP ranks
    and each rank processes the full sequence for its head partition. Correctly handles
    the num_householder multiplier on V, K, and beta projections.

    Args:
        cp_group: The process group for context parallel.
        d_inner_local_tp: d_inner on the current TP rank.
        nheads_local_tp: nheads on the current TP rank.
        ngroups_local_tp: ngroups on the current TP rank.
        d_state: SSM state dimension.
        num_householder: Number of householder reflections (M).
        headdim: Dimension per head.
        conv1d_cp1: The conv1d module for cp_size=1.
        dt_bias_cp1: The dt_bias parameter for cp_size=1.
        A_log_cp1: The A_log parameter for cp_size=1.
        D_cp1: The D parameter for cp_size=1 (can be None).
        D_has_hdim: Whether D is sized to the hidden dimension.
        sequence_is_contiguous: Whether CP ranks already hold contiguous causal intervals.
    """

    def __init__(
        self,
        cp_group: torch.distributed.ProcessGroup,
        d_inner_local_tp: int,
        nheads_local_tp: int,
        ngroups_local_tp: int,
        d_state: int,
        num_householder: int,
        headdim: int,
        conv1d_cp1: nn.Conv1d,
        dt_bias_cp1: torch.Tensor,
        A_log_cp1: torch.Tensor,
        D_cp1: torch.Tensor,
        D_has_hdim: bool,
        sequence_is_contiguous: bool = False,
    ) -> None:
        self.cp_group = cp_group
        self.d_inner_local_tp = d_inner_local_tp
        self.nheads_local_tp = nheads_local_tp
        self.ngroups_local_tp = ngroups_local_tp
        self.d_state = d_state
        self.num_householder = num_householder
        self.headdim = headdim
        self.conv1d_cp1 = conv1d_cp1
        self.dt_bias_cp1 = dt_bias_cp1
        self.A_log_cp1 = A_log_cp1
        self.D_cp1 = D_cp1
        self.D_has_hdim = D_has_hdim
        self.sequence_is_contiguous = sequence_is_contiguous

        self._set_cp_params()

    def _set_cp_params(self) -> None:
        """Recompute dimensions derived from the active CP group."""
        self.cp_size = self.cp_group.size() if self.cp_group is not None else 1

        if self.cp_size == 1:
            self.cp_rank = 0
            self.d_inner_local_tpcp = self.d_inner_local_tp
            self.nheads_local_tpcp = self.nheads_local_tp
            self.ngroups_local_tpcp = self.ngroups_local_tp
            self.group_repeat_count = 1
            return

        self.cp_rank = self.cp_group.rank()

        assert self.nheads_local_tp % self.cp_size == 0, (
            f"TP-local head count {self.nheads_local_tp} must be divisible by "
            f"runtime CP size {self.cp_size}"
        )
        self.nheads_local_tpcp = self.nheads_local_tp // self.cp_size

        self.d_inner_local_tpcp = self.d_inner_local_tp // self.cp_size

        # Group repeat logic (same as GDNContextParallel)
        if self.ngroups_local_tp < self.cp_size:
            assert self.cp_size % self.ngroups_local_tp == 0, (
                f"runtime CP size {self.cp_size} must be divisible by "
                f"TP-local group count {self.ngroups_local_tp}"
            )
            self.group_repeat_count = self.cp_size // self.ngroups_local_tp
            self.ngroups_local_tpcp = 1
        else:
            assert self.ngroups_local_tp % self.cp_size == 0, (
                f"TP-local group count {self.ngroups_local_tp} must be divisible by "
                f"runtime CP size {self.cp_size}"
            )
            self.group_repeat_count = 1
            self.ngroups_local_tpcp = self.ngroups_local_tp // self.cp_size

    def _set_context_parallel_group(
        self, cp_group: Optional[torch.distributed.ProcessGroup]
    ) -> None:
        """Set the active context-parallel group."""
        self.cp_group = cp_group
        self._set_cp_params()

    def for_context_parallel_group(
        self, cp_group: Optional[torch.distributed.ProcessGroup]
    ) -> "GDPContextParallel":
        """Return a forward-local view configured for ``cp_group``."""
        if cp_group is self.cp_group:
            return self
        runtime_view = copy.copy(self)
        runtime_view._set_context_parallel_group(cp_group)
        return runtime_view

    def pre_conv_ssm(
        self, input_: torch.Tensor, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> torch.Tensor:
        """
        All-to-all from sequence-partitioned to head-partitioned layout, before conv + SSM.

        Input layout (last dim):
            [z, V, K, Q, b, a] with sizes
            [d_inner, d_inner*M, ngroups*d_state*M, ngroups*d_state, nheads*M, nheads]

        Output layout (last dim, after head partitioning):
            [z, V, K, Q, b, a] with sizes
            [d_inner/cp, d_inner/cp*M, ngroups_cp*d_state*M,
             ngroups_cp*d_state, nheads/cp*M, nheads/cp]

        ``packed_seq_params`` must be passed for THD/SFT input — without it
        the post-all-to-all undo uses the non-packed zigzag pattern, which
        scrambles token order across pack boundaries.
        """
        if self.cp_size == 1:
            return input_

        M = self.num_householder
        cp = self.cp_size
        l, b, _ = input_.shape

        z, V, K, Q, b_proj, a = torch.split(
            input_,
            [
                self.d_inner_local_tp,  # z
                self.d_inner_local_tp * M,  # V (M copies)
                self.ngroups_local_tp * self.d_state * M,  # K (M copies)
                self.ngroups_local_tp * self.d_state,  # Q (single)
                self.nheads_local_tp * M,  # beta (M copies)
                self.nheads_local_tp,  # a (single)
            ],
            dim=-1,
        )

        # Pack all six projection slices into one [cp, l, b, local_proj_dim] buffer
        # so forward and backward each issue a single all-to-all collective.
        z_v = z.view(l, b, cp, self.d_inner_local_tpcp).permute(2, 0, 1, 3)

        V_v = V.view(l, b, M, cp, self.d_inner_local_tpcp).permute(3, 0, 1, 2, 4)
        V_views = [V_v[:, :, :, i, :] for i in range(M)]

        k_dim = self.ngroups_local_tpcp * self.d_state
        if self.group_repeat_count > 1:
            K_v = (
                K.view(l, b, M, self.ngroups_local_tp, 1, self.d_state)
                .expand(-1, -1, -1, -1, self.group_repeat_count, -1)
                .reshape(l, b, M, cp, k_dim)
                .permute(3, 0, 1, 2, 4)
            )
            Q_v = (
                Q.view(l, b, self.ngroups_local_tp, 1, self.d_state)
                .expand(-1, -1, -1, self.group_repeat_count, -1)
                .reshape(l, b, cp, k_dim)
                .permute(2, 0, 1, 3)
            )
        else:
            K_v = K.view(l, b, M, cp, k_dim).permute(3, 0, 1, 2, 4)
            Q_v = Q.view(l, b, cp, k_dim).permute(2, 0, 1, 3)
        K_views = [K_v[:, :, :, i, :] for i in range(M)]

        b_v = b_proj.view(l, b, M, cp, self.nheads_local_tpcp).permute(3, 0, 1, 2, 4)
        b_views = [b_v[:, :, :, i, :] for i in range(M)]

        a_v = a.view(l, b, cp, self.nheads_local_tpcp).permute(2, 0, 1, 3)

        send_buf = torch.cat([z_v, *V_views, *K_views, Q_v, *b_views, a_v], dim=-1)
        local_proj_dim = send_buf.shape[-1]
        output = all_to_all(self.cp_group, send_buf.reshape(cp * l * b, local_proj_dim)).reshape(
            l * cp, b, local_proj_dim
        )
        if not self.sequence_is_contiguous:
            output = _undo_attention_load_balancing(output, cp, packed_seq_params)

        return output

    def post_conv_ssm(
        self, input_: torch.Tensor, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> torch.Tensor:
        """Method to be applied after the conv + SSM (on y and z, which have no M dim)."""
        if self.cp_size == 1:
            return input_
        if not self.sequence_is_contiguous:
            input_ = _redo_attention_load_balancing(input_, self.cp_size, packed_seq_params)
        return _all_to_all_hp2cp(input_, self.cp_group)

    def post_conv_ssm_pair(
        self, y: torch.Tensor, z: torch.Tensor, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Coalesce post_conv_ssm for (y, z) into one load-balancing permute and one all-to-all."""
        if self.cp_size == 1:
            return y, z
        yz = torch.cat([y, z], dim=1)
        if not self.sequence_is_contiguous:
            yz = _redo_attention_load_balancing(yz, self.cp_size, packed_seq_params)
        yz = _all_to_all_hp2cp(yz, self.cp_group)
        y_out, z_out = yz.chunk(2, dim=1)
        return y_out.contiguous(), z_out.contiguous()

    def conv1d(self, input_: torch.Tensor) -> torch.Tensor:
        """Performs conv1d using sliced weights for the current CP rank."""
        if self.cp_size == 1:
            return self.conv1d_cp1(input_)
        else:
            return F.conv1d(
                input=input_,
                weight=self.get_conv1d_weight(),
                bias=self.get_conv1d_bias(),
                stride=self.conv1d_cp1.stride,
                padding=self.conv1d_cp1.padding,
                dilation=self.conv1d_cp1.dilation,
                groups=self.conv1d_channels(),
            )

    def conv1d_channels(self):
        """Number of conv channels on the current CP rank."""
        M = self.num_householder
        return (
            self.d_inner_local_tpcp * M
            + self.ngroups_local_tpcp * self.d_state * M
            + self.ngroups_local_tpcp * self.d_state
        )

    def get_conv1d_weight(self) -> torch.Tensor:
        """Returns sliced conv1d weight for the current CP rank."""
        return self._slice_conv_param(self.conv1d_cp1.weight)

    def get_conv1d_bias(self) -> torch.Tensor:
        """Returns sliced conv1d bias for the current CP rank."""
        return self._slice_conv_param(self.conv1d_cp1.bias)

    def get_dt_bias(self) -> torch.Tensor:
        """Returns sliced dt_bias for the current CP rank."""
        return self._slice_vector_param(self.dt_bias_cp1)

    def get_A_log(self) -> torch.Tensor:
        """Returns sliced A_log for the current CP rank."""
        return self._slice_vector_param(self.A_log_cp1)

    def get_D(self) -> torch.Tensor:
        """Returns sliced D for the current CP rank."""
        return self._slice_vector_param(self.D_cp1, has_hdim=self.D_has_hdim)

    def _slice_conv_param(self, param: torch.Tensor) -> torch.Tensor:
        """
        Slices a cp_size=1 conv1d parameter along the channel dimension,
        returning the channels needed on the current CP rank.

        Conv param layout (dim 0):
            [V(d_inner * M), K(ngroups * d_state * M), Q(ngroups * d_state)]

        For V and K (which have M copies), we reshape to (M, per_copy_channels, ...),
        slice the per-copy channels for this CP rank, then flatten back.
        """
        if self.cp_size == 1 or param is None:
            return param

        M = self.num_householder
        extra_dims = param.shape[1:]  # (1, d_conv) for weight, () for bias

        V, K, Q = torch.split(
            param,
            [
                self.d_inner_local_tp * M,
                self.ngroups_local_tp * self.d_state * M,
                self.ngroups_local_tp * self.d_state,
            ],
            dim=0,
        )

        # V: (M * d_inner_tp, ...) -> slice heads for this CP rank
        V = V.view(M, self.d_inner_local_tp, *extra_dims)
        v_size = self.d_inner_local_tpcp
        v_start = self.cp_rank * v_size
        V_sliced = V[:, v_start : v_start + v_size, ...].reshape(M * v_size, *extra_dims)

        # K: (M * ngroups_tp * d_state, ...) -> slice groups for this CP rank
        K = K.view(M, self.ngroups_local_tp * self.d_state, *extra_dims)
        k_size = self.ngroups_local_tpcp * self.d_state
        k_start = (self.cp_rank // self.group_repeat_count) * k_size
        K_sliced = K[:, k_start : k_start + k_size, ...].reshape(M * k_size, *extra_dims)

        # Q: (ngroups_tp * d_state, ...) -> slice groups (single copy, no M)
        q_size = self.ngroups_local_tpcp * self.d_state
        q_start = (self.cp_rank // self.group_repeat_count) * q_size
        Q_sliced = Q[q_start : q_start + q_size, ...]

        return torch.cat([V_sliced, K_sliced, Q_sliced], dim=0).contiguous()

    def _slice_vector_param(self, param: torch.Tensor, has_hdim: bool = False) -> torch.Tensor:
        """
        Slices a per-head vector parameter (dt_bias, A_log, D) for the current CP rank.
        These are single-copy (no householder dimension).
        """
        if self.cp_size == 1:
            return param

        size = self.d_inner_local_tpcp if has_hdim else self.nheads_local_tpcp
        start = self.cp_rank * size
        return param[start : start + size]
