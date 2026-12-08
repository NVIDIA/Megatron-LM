# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import copy
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import all_to_all_hp2sp, all_to_all_sp2hp
from megatron.core.utils import is_te_min_version

try:
    from einops import repeat

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

try:
    # Register the TE CUDA kernels
    import transformer_engine  # pylint: disable=unused-import

    # Alias the PyTorch wrapper so we can call tex.* APIs
    import transformer_engine_torch as tex
except ImportError:
    # TE isn’t installed or the torch wrapper is missing
    tex = None


class MambaContextParallel:
    """
    This class provides the following functionality related to Mamba "all-to-all" context parallel:
    1. Error checking, and creation of, relevant parameters (e.g. nheads_local_tpcp)
    2. Collective operations on activations, on each context parallel rank, before and after the
       convolution and SSM
    3. A convolution operator that uses the correct slices of trainable variables on the current
       context parallel rank
    4. Sliced views of relevant trainable variables for the current context parallel rank

    This class is intentionally not a sub-class of MegatronModule. This class does not contain any
    trainable variables of its own and should not be involved in any checkpoint loading or saving.

    Args:
        cp_group (torch.distributed.ProcessGroup):
            The process group to use for context parallel.
        d_inner_local_tp (int): d_inner on the current tp rank
        nheads_local_tp (int): nheads on the current tp rank
        ngroups_local_tp (int): ngroups on the current tp rank
        d_state (int): Mamba d_state
        conv1d_weight_cp1 (torch.Tensor):
            The conv1d weight which would be used on this tp rank if cp_size was 1
        conv1d_bias_cp1 (torch.Tensor):
            The conv1d bias which would be used on this tp rank if cp_size was 1
        conv1d_padding (int):
            The conv1d padding which would be used on this tp rank if cp_size was 1
        dt_bias_cp1 (torch.Tensor):
            The dt_bias parameter which would be used on this tp rank if cp_size was 1
        A_log_cp1 (torch.Tensor):
            The A_log parameter which would be used on this tp rank if cp_size was 1
        D_cp1 (torch.Tensor): The D parameter which would be used on this tp rank if cp_size was 1
        D_has_hdim (bool): D parameter is sized to hidden dimension, rather than being per-head
        sequence_is_contiguous (bool): Whether CP ranks already hold contiguous causal intervals.
    """

    def __init__(
        self,
        cp_group: torch.distributed.ProcessGroup,
        d_inner_local_tp: int,
        nheads_local_tp: int,
        ngroups_local_tp: int,
        d_state: int,
        conv1d_weight_cp1: torch.Tensor,
        conv1d_bias_cp1: torch.Tensor,
        conv1d_padding: int,
        dt_bias_cp1: torch.Tensor,
        A_log_cp1: torch.Tensor,
        D_cp1: torch.Tensor,
        D_has_hdim: bool,
        sequence_is_contiguous: bool = False,
    ) -> None:
        if not HAVE_EINOPS:
            raise ImportError("einops is required by the Mamba model but cannot be imported")

        self.cp_group = cp_group
        self.d_inner_local_tp = d_inner_local_tp
        self.nheads_local_tp = nheads_local_tp
        self.ngroups_local_tp = ngroups_local_tp
        self.d_state = d_state
        self.conv1d_weight_cp1 = conv1d_weight_cp1
        self.conv1d_bias_cp1 = conv1d_bias_cp1
        self.conv1d_padding = conv1d_padding
        self.dt_bias_cp1 = dt_bias_cp1
        self.A_log_cp1 = A_log_cp1
        self.D_cp1 = D_cp1
        self.D_has_hdim = D_has_hdim
        self.sequence_is_contiguous = sequence_is_contiguous

        self._set_cp_params()

    def _set_cp_params(self) -> None:
        """Recompute local dimensions after changing the runtime CP group."""
        self.cp_size = self.cp_group.size() if self.cp_group is not None else 1

        if self.cp_size == 1:
            self.cp_rank = 0
            self.d_inner_local_tpcp = self.d_inner_local_tp
            self.nheads_local_tpcp = self.nheads_local_tp
            self.ngroups_local_tpcp = self.ngroups_local_tp
            self.group_repeat_count = 1
            return

        self.cp_rank = self.cp_group.rank()

        # Ensure that each CP rank gets at least one head:
        assert self.nheads_local_tp % self.cp_size == 0, (
            f"TP-local head count {self.nheads_local_tp} must be divisible by "
            f"runtime CP size {self.cp_size}"
        )
        # Note that an upper-bound on cp_size is nheads // tp_size
        self.nheads_local_tpcp = self.nheads_local_tp // self.cp_size

        # Note that we do not need to confirm that `d_inner_local_tp % cp_size == 0` because
        # `d_inner % headdim == 0`, `nheads = self.d_inner // headdim`,
        # `nheads % tp_size == 0`, `nheads_local_tp = nheads // tp_size`, and
        # `nheads_local_tp % cp_size == 0`
        self.d_inner_local_tpcp = self.d_inner_local_tp // self.cp_size

        # Ensure that each CP rank gets a positive integer number of groups:
        if self.ngroups_local_tp < self.cp_size:
            assert self.cp_size % self.ngroups_local_tp == 0, (
                f"runtime CP size {self.cp_size} must be divisible by "
                f"TP-local group count {self.ngroups_local_tp}"
            )
            # Need to replicate the group state (shard the heads of each group) across CP ranks:
            self.group_repeat_count = self.cp_size // self.ngroups_local_tp
            self.ngroups_local_tpcp = 1
        else:
            assert self.ngroups_local_tp % self.cp_size == 0, (
                f"TP-local group count {self.ngroups_local_tp} must be divisible by "
                f"runtime CP size {self.cp_size}"
            )
            # Group state is not replicted across CP ranks. All heads for any group are present on
            # one CP rank
            self.group_repeat_count = 1
            self.ngroups_local_tpcp = self.ngroups_local_tp // self.cp_size

        # Note that we do not need to confirm that `nheads_local_tpcp % ngroups_local_tpcp == 0`
        # because `nheads % ngroups == 0`, and therefore `nheads_local_tp % ngroups_local_tp == 0`,
        # and also `nheads_local_tpcp = nheads_local_tp // cp_size` whilst ngroups_local_tpcp is
        # either 1 or `ngroups_local_tp // cp_size`

    def _set_context_parallel_group(
        self, cp_group: Optional[torch.distributed.ProcessGroup]
    ) -> None:
        """Set the per-microbatch context-parallel group."""
        self.cp_group = cp_group
        self._set_cp_params()

    def for_context_parallel_group(
        self, cp_group: Optional[torch.distributed.ProcessGroup]
    ) -> "MambaContextParallel":
        """Return a forward-local view configured for ``cp_group``.

        Parameters are shared with the build-time helper; only the derived CP
        geometry is copied. This keeps concurrent autograd state independent
        across microbatches that select different runtime CP sizes.
        """
        if cp_group is self.cp_group:
            return self
        runtime_view = copy.copy(self)
        runtime_view._set_context_parallel_group(cp_group)
        return runtime_view

    def pre_conv_ssm(
        self, input_: torch.Tensor, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> torch.Tensor:
        """Method to be applied before the convolution and SSM"""
        if self.cp_size == 1:
            return input_

        z, x, B, C, dt = torch.split(
            input_,
            [
                self.d_inner_local_tp,
                self.d_inner_local_tp,  # z, x: [l_global//cp, b, d_inner]
                self.ngroups_local_tp * self.d_state,  # B: [l_global//cp, b, ngroups * d_state]
                self.ngroups_local_tp * self.d_state,  # C: [l_global//cp, b, ngroups * d_state]
                self.nheads_local_tp,  # dt : [l_global//cp, b, nheads]
            ],
            dim=-1,
        )

        # TODO (duncan): Can the some or all of the all_to_alls be combined?

        # [l_global//cp, b, d_inner] -> [l_global, b, d_inner//cp]
        z = _all_to_all_cp2hp(z, self.cp_group)

        # [l_global//cp, b, d_inner] -> [l_global, b, d_inner//cp]
        x = _all_to_all_cp2hp(x, self.cp_group)

        # Below, each group state will be repeated before moving to the next group state. This
        # causes replicas of the same group state to land on consecutive context parallel ranks,
        # along with their associated heads. This is consistent with consecutive group states being
        # associated with consecutive groups of heads.
        B = repeat(
            B,
            "l b (g n) -> l b (g r n)",
            g=self.ngroups_local_tp,
            n=self.d_state,
            r=self.group_repeat_count,
        )
        C = repeat(
            C,
            "l b (g n) -> l b (g r n)",
            g=self.ngroups_local_tp,
            n=self.d_state,
            r=self.group_repeat_count,
        )

        # [l_global//cp, b, g*r*n] -> [l_global, b, g*r*n//cp]
        B = _all_to_all_cp2hp(B, self.cp_group)

        # [l_global//cp, b, g*r*n] -> [l_global, b, g*r*n//cp]
        C = _all_to_all_cp2hp(C, self.cp_group)

        # [l_global//cp, b, nheads] -> [l_global, b, nheads//cp]
        dt = _all_to_all_cp2hp(dt, self.cp_group)

        output = torch.cat([z, x, B, C, dt], dim=-1)
        if not self.sequence_is_contiguous:
            output = _undo_attention_load_balancing(output, self.cp_size, packed_seq_params)

        return output

    def post_conv_ssm(
        self, input_: torch.Tensor, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> torch.Tensor:
        """Method to be applied after the convolution and SSM"""
        if self.cp_size == 1:
            return input_
        if not self.sequence_is_contiguous:
            input_ = _redo_attention_load_balancing(input_, self.cp_size, packed_seq_params)
        return _all_to_all_hp2cp(input_, self.cp_group)

    def conv1d(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Performs a conv1d on one context parallel rank, using slices of the weight and bias from
        the convolution that would be run when cp_size=1
        """
        return F.conv1d(
            input=input_,
            weight=self.get_conv1d_weight(),
            bias=self.get_conv1d_bias(),
            padding=self.conv1d_padding,
            groups=self.conv1d_channels(),  # in_channels == out_channels == groups
        )

    # TODO(duncan): Make this a class instance variable?
    def conv1d_channels(self):
        """Returns the number of convolution channels on the current context parallel rank"""
        # The number of convolution input (or output) channels, per context parallel rank, is the
        # sum of the hidden (or feature) dimensions of x, B, and C, per context parallel rank
        return self.d_inner_local_tpcp + 2 * self.ngroups_local_tpcp * self.d_state

    def get_conv1d_weight(self) -> torch.Tensor:
        """Returns a slice of the conv1d weight relevant to the current context parallel rank"""
        # weight shape: [conv_dim, 1, d_conv]
        return self._slice_conv_param(self.conv1d_weight_cp1)

    def get_conv1d_bias(self) -> torch.Tensor:
        """Returns a slice of the conv1d bias relevant to the current context parallel rank"""
        # bias shape: [conv_dim]
        return self._slice_conv_param(self.conv1d_bias_cp1)

    def get_dt_bias(self) -> torch.Tensor:
        """Returns a slice of dt_bias relevant to the current context parallel rank"""
        return self._slice_vector_param(self.dt_bias_cp1)

    def get_A_log(self) -> torch.Tensor:
        """Returns a slice of A_log relevant to the current context parallel rank"""
        return self._slice_vector_param(self.A_log_cp1)

    def get_D(self) -> torch.Tensor:
        """Returns a slice of D relevant to the current context parallel rank"""
        return self._slice_vector_param(self.D_cp1, has_hdim=self.D_has_hdim)

    def _slice_conv_param(self, param: torch.Tensor) -> torch.Tensor:
        """
        Slices a cp_size=1 conv1d parameter (either weight or bias) along the first dimension,
        returning the parts of the parameter needed for convolution on the current context parallel
        rank. Parameter slicing is done in the forward path so that gradients will backpropagate to
        the cp_size=1 parameters.
        """
        if self.cp_size == 1:
            return param

        x, B, C = torch.split(
            param,
            [
                self.d_inner_local_tp,
                self.ngroups_local_tp * self.d_state,
                self.ngroups_local_tp * self.d_state,
            ],
            dim=0,
        )

        # Slicing section of parameter associated with x:
        size = self.d_inner_local_tpcp
        start = self.cp_rank * size
        end = start + size
        x_sliced = x[start:end, ...]

        # Slicing section of parameter associated with B and C:
        size = self.ngroups_local_tpcp * self.d_state
        start = (self.cp_rank // self.group_repeat_count) * size
        end = start + size
        B_sliced = B[start:end, ...]
        C_sliced = C[start:end, ...]

        return torch.cat([x_sliced, B_sliced, C_sliced], dim=0).contiguous()

    def _slice_vector_param(self, param: torch.Tensor, has_hdim: bool = False) -> torch.Tensor:
        """
        Slices a cp_size=1 vector parameter along the first dimension, returning the part of the
        parameter needed on the current context parallel rank. Parameter slicing is done in the
        forward path so that gradients will backpropagate to the cp_size=1 parameters.
        """
        if self.cp_size == 1:
            return param

        size = self.d_inner_local_tpcp if has_hdim else self.nheads_local_tpcp
        start = self.cp_rank * size
        end = start + size
        return param[start:end]


def _all_to_all_cp2hp(
    input_: torch.Tensor, cp_group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """
    Perform AlltoAll communication on a context parallel group, transform the
    input tensor from shape
    [global-sequence/context-parallel-size, batch, local-hidden] to
    [global-sequence, batch, local-hidden/context-parallel-size].

    Args:
        input_ (torch.Tensor):
            The input tensor, which is partitioned along the sequence dimension
        cp_group (torch.distributed.ProcessGroup):
            Process group to use for context parallel

    Returns:
        torch.Tensor: The output tensor with shape
            [global-sequence, batch, local-hidden/context-parallel-size].
    """
    assert input_.dim() == 3, "all_to_all_cp2hp assumes 3-d input shape."
    s_in, b_in, h_in = input_.shape
    s_out, h_out = s_in * cp_group.size(), h_in // cp_group.size()
    output = all_to_all_sp2hp(input_, group=cp_group)
    output = output.reshape(s_out, b_in, h_out)
    return output


def _all_to_all_hp2cp(
    input_: torch.Tensor, cp_group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """
    Perform AlltoAll communication on a context parallel group, transform the
    input tensor from shape
    [global-sequence, batch, local-hidden/context-parallel-size] to
    [global-sequence/context-parallel-size, batch, local-hidden].

    Args:
        input_ (torch.Tensor):
            The input tensor, which is partitioned along the hidden dimension
        cp_group (torch.distributed.ProcessGroup):
            Process group to use for context parallel

    Returns:
        torch.Tensor: The output tensor with shape
            [global-sequence/context-parallel-size, batch, local-hidden].
    """
    assert input_.dim() == 3, "all_to_all_hp2cp assumes 3-d input shape."
    s_in, b_in, h_in = input_.shape
    s_out, h_out = s_in // cp_group.size(), h_in * cp_group.size()
    output = all_to_all_hp2sp(input_, group=cp_group)
    output = output.reshape(s_out, b_in, h_out)
    return output


class _SeqPermute(torch.autograd.Function):
    """Differentiable bijective sequence permutation using pure gathers (no atomics)."""

    @staticmethod
    def forward(ctx, input_: torch.Tensor, fwd_index: torch.Tensor, inv_index: torch.Tensor):
        """Gather tokens along dim 0 according to ``fwd_index``."""
        ctx.inv_index = inv_index
        return input_.index_select(0, fwd_index)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Gather gradients back along dim 0 using the inverse permutation."""
        return grad_output.index_select(0, ctx.inv_index), None, None


def _get_thd_load_balance_indices(
    packed_seq_params: PackedSeqParams, total_tokens: int, cp_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (redo_index, undo_index) bijections for THD CP load balancing."""
    assert tex is not None and is_te_min_version("1.10.0"), (
        "Please update Transformer Engine to >= 1.10 to use "
        "Context Parallel with THD format data"
    )
    if packed_seq_params.cu_seqlens_q_padded is not None:
        cu_seqlens = packed_seq_params.cu_seqlens_q_padded
    else:
        cu_seqlens = packed_seq_params.cu_seqlens_q
    try:
        version = cu_seqlens._version
    except RuntimeError:
        version = None
    cached = getattr(packed_seq_params, "_cp_load_balance_cache", None)
    if (
        cached is not None
        and version is not None
        and cached[0] is cu_seqlens
        and cached[1] == version
        and cached[2] == total_tokens
        and cached[3] == cp_size
        and cached[4].device == device
    ):
        return cached[4], cached[5]

    assert total_tokens % cp_size == 0
    seqlen_per_rank = total_tokens // cp_size
    redo_index = torch.empty(total_tokens, device=device, dtype=torch.int32)
    for cp_rank in range(cp_size):
        start = cp_rank * seqlen_per_rank
        end = start + seqlen_per_rank
        redo_index[start:end] = tex.thd_get_partitioned_indices(
            cu_seqlens, total_tokens, cp_size, cp_rank
        )
    undo_index = torch.empty_like(redo_index)
    undo_index[redo_index] = torch.arange(total_tokens, device=device, dtype=redo_index.dtype)
    if version is not None and not (
        device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    ):
        packed_seq_params._cp_load_balance_cache = (
            cu_seqlens,
            version,
            total_tokens,
            cp_size,
            redo_index,
            undo_index,
        )
    return redo_index, undo_index


def _undo_attention_load_balancing(
    input_: torch.Tensor, cp_size: int, packed_seq_params: Optional[PackedSeqParams] = None
) -> torch.Tensor:
    """
    Undoes the context parallel attention load balancing.
    For example (non-packed), for cp_size=3, converts 162534 to 123456 for
    sequential processing by the convolution and SSM.
    """
    if packed_seq_params is None:
        num_chunks_div_2 = cp_size
        num_chunks = num_chunks_div_2 * 2
        chunks = torch.chunk(input_, chunks=num_chunks, dim=0)
        order = [2 * i for i in range(num_chunks_div_2)] + [
            num_chunks - 2 * i - 1 for i in range(num_chunks_div_2)
        ]
        reordered_chunks = [chunks[i] for i in order]
        return torch.cat(reordered_chunks, dim=0)
    else:
        redo_index, undo_index = _get_thd_load_balance_indices(
            packed_seq_params, input_.size(0), cp_size, input_.device
        )
        return _SeqPermute.apply(input_, undo_index, redo_index)


def _redo_attention_load_balancing(
    input_: torch.Tensor, cp_size: int, packed_seq_params: Optional[PackedSeqParams] = None
) -> torch.Tensor:
    """
    Redo the context parallel attention load balancing.
    For example (non-packed), for cp_size=3, converts 123456 to 162534 for
    efficient processing by attention.
    """
    if packed_seq_params is None:
        num_chunks_div_2 = cp_size
        num_chunks = num_chunks_div_2 * 2
        chunks = torch.chunk(input_, chunks=num_chunks, dim=0)
        order = [None] * num_chunks
        order[::2] = range(num_chunks_div_2)  # order[even]
        order[1::2] = reversed(range(num_chunks_div_2, num_chunks))  # order[odd]
        reordered_chunks = [chunks[i] for i in order]
        return torch.cat(reordered_chunks, dim=0)
    else:
        redo_index, undo_index = _get_thd_load_balance_indices(
            packed_seq_params, input_.size(0), cp_size, input_.device
        )
        return _SeqPermute.apply(input_, redo_index, undo_index)
