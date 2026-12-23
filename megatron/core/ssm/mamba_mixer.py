# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2024, Tri Dao, Albert Gu.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import logging
import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.fp8_utils import is_wrapped_for_fp8_inference
from megatron.core.inference.contexts import BaseInferenceContext, DynamicInferenceContext
from megatron.core.inference.contexts.attention_context.triton.tensor_ops import (
    tensor_masked_update,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.packed_seq_params import PackedSeqParams, require_flat, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.shared_prefix import (
    SharedPrefixForks,
    capturing_cuda_graph,
    check_shared_prefix_rows,
    ensure_shared_prefix_support,
    get_shared_prefix_plan,
)
from megatron.core.ssm.causal_conv1d import (
    assert_causal_conv1d_deterministic,
    causal_conv1d_shared_prefix,
)
from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update
from megatron.core.ssm.ops.common.causal_conv1d_varlen import causal_conv1d_varlen_carry_states
from megatron.core.ssm.ops.common.intermediate_extraction import (
    scatter_intermediate_conv,
    scatter_intermediate_ssm,
)
from megatron.core.ssm.ops.mamba2.batch_invariant_decode import MambaBatchInvariantDecode
from megatron.core.ssm.ops.mamba2.cudnn_ssd import (
    cudnn_mamba2_unsupported_reason,
    cudnn_mamba_split_conv1d_scan_combined,
)
from megatron.core.ssm.ops.mamba2.mamba_ssm import selective_state_update
from megatron.core.ssm.ops.mamba2.mamba_ssm_replay import selective_state_update_replayssm_spec
from megatron.core.ssm.packed_seq_helpers import build_packed_seq_idx, get_cu_seqlens
from megatron.core.ssm.ssm_inference import SSMDynamicInferenceMixin
from megatron.core.ssm.utils import _split_tensor_factory, _validate_dynamic_cp_head_geometry
from megatron.core.tensor_parallel import get_cuda_rng_tracker
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import _GatherRows
from megatron.core.transformer.layer_interface import AuxInputs
from megatron.core.transformer.module import MegatronModule, TwoStageAttentionLayer
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
    sharded_state_dict_default,
)
from megatron.core.utils import (
    deprecate_inference_params,
    is_causal_conv1d_min_version,
    is_mamba_min_version,
    log_single_rank,
    make_tp_sharded_tensor_for_checkpoint,
)

if HAVE_GTP:
    from megatron.core.tensor_parallel.gtp_api import is_gtp_param
else:
    is_gtp_param = None

from .mamba_context_parallel import MambaContextParallel

try:
    from causal_conv1d import causal_conv1d_fn
    from causal_conv1d import causal_conv1d_update as causal_conv1d_update_cuda

except ImportError:
    causal_conv1d_fn = None
    causal_conv1d_update_cuda = None

try:
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
    from mamba_ssm.ops.triton.ssd_combined import (
        mamba_chunk_scan_combined,
        mamba_split_conv1d_scan_combined,
    )

    HAVE_MAMBA_SSM = True
except ImportError:
    mamba_chunk_scan_combined = None
    mamba_split_conv1d_scan_combined = None
    HAVE_MAMBA_SSM = False

try:
    from megatron.core.ssm.ops.mamba2.ssd_combined import mamba_chunk_scan_combined_varlen

    HAVE_SSM_OPS_VARLEN = True
except ImportError:
    mamba_chunk_scan_combined_varlen = None
    HAVE_SSM_OPS_VARLEN = False

if not HAVE_MAMBA_SSM:
    from unittest.mock import MagicMock

    RMSNormGated = MagicMock()
    HAVE_MAMBA_SSM = False

MAMBA_HAS_STATE_DTYPE = (
    HAVE_MAMBA_SSM
    and ("state_dtype" in inspect.signature(mamba_split_conv1d_scan_combined).parameters)
    and ("state_dtype" in inspect.signature(mamba_chunk_scan_combined).parameters)
)

try:
    from einops import rearrange, repeat

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

logger = logging.getLogger(__name__)


class ExtendedRMSNorm(RMSNormGated):
    """
    RMSNormGated with sharded state dict.
    """

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias not sharded"""
        if not hasattr(self, 'tp_group'):
            self.tp_group = parallel_state.get_tensor_model_parallel_group()
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 0},
            sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )


@dataclass
class MambaInferenceParamCache:
    """FP32 copies of the mixer parameters that inference reads at every step.

    Allocated in ``MambaMixer.__init__`` (outside any later CUDA-graph capture) so the
    addresses live in the default memory pool and stay valid across every graph capture
    and replay, including across RL train/eval cycles. Never freed: a few KB per layer.
    ``MambaMixer.refresh_cache`` refills them in place from the parameters; ``stale`` marks
    that a refill is due (after training, a refit or a dtype conversion).
    """

    A_neg_exp: torch.Tensor
    """``-exp(A_log.float())``, [nheads]: decode and batch-invariant decode."""
    conv_weight: torch.Tensor
    """The conv1d weight as ``[conv_dim, d_conv]`` in FP32, for FP32 conv states."""
    conv_bias: torch.Tensor
    """The conv1d bias in FP32, for FP32 conv states."""
    dt_bias: Optional[torch.Tensor]
    """``dt_bias.float()``, [nheads]; only allocated in batch-invariant mode."""
    stale: bool = True


class TritonMambaSplitConv1dScan(nn.Module):
    """The fused causal conv1d + SSD scan of the memory-efficient training path, on mamba_ssm's
    Triton kernel `mamba_split_conv1d_scan_combined` (``mamba_kernel_backend='triton'``).

    Takes the batch-first in_proj output ``zxBCdt``, [b, l, d], and the context-parallel-local
    conv and SSM parameters, and returns the gated SSM output, [b, l, d_inner].
    """

    #: Whether the module handles a shared-prefix pack. The mixer refuses the pack otherwise.
    supports_shared_prefix: bool = True

    def __init__(
        self,
        config: TransformerConfig,
        *,
        headdim: int,
        d_state: int,
        D_has_hdim: bool,
        chunk_size: int,
        activation: str,
        norm_before_gate: bool,
    ):
        super().__init__()
        self.headdim = headdim
        self.D_has_hdim = D_has_hdim
        self.chunk_size = chunk_size
        self.activation = activation
        self.norm_before_gate = norm_before_gate
        self.state_dtype_kwarg = (
            {"state_dtype": config.mamba_training_ssm_states_dtype or config.params_dtype}
            if MAMBA_HAS_STATE_DTYPE
            else {}
        )

    def forward(
        self,
        zxBCdt: torch.Tensor,
        conv1d_weight: torch.Tensor,
        conv1d_bias: torch.Tensor,
        dt_bias: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor,
        *,
        ngroups: int,
        seq_idx: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> torch.Tensor:
        """Runs the conv and scan; ``seq_idx`` delimits packed sequences, and a shared-prefix
        pack also gives each dependent segment the conv context and state of its prefix head."""
        if (
            packed_seq_params is not None
            and packed_seq_params.seq_prefix is not None
            and capturing_cuda_graph()
        ):
            raise NotImplementedError("shared-prefix Mamba does not support CUDA graphs")
        forks = (
            get_shared_prefix_plan(packed_seq_params, device=zxBCdt.device).forks
            if packed_seq_params is not None and packed_seq_params.seq_prefix is not None
            else None
        )
        # A pack without a dependent segment has no fork and takes the fused kernel.
        scan = (
            partial(_shared_prefix_scan, forks)
            if forks is not None and forks.by_head
            else mamba_split_conv1d_scan_combined
        )
        return scan(
            zxBCdt,
            conv1d_weight,
            conv1d_bias,
            dt_bias,
            A,
            D=D,
            chunk_size=self.chunk_size,
            activation=self.activation,
            headdim=None if self.D_has_hdim else self.headdim,
            ngroups=ngroups,
            norm_before_gate=self.norm_before_gate,
            seq_idx=seq_idx,
            **self.state_dtype_kwarg,
        )


class CudnnMambaSplitConv1dScan(nn.Module):
    """`TritonMambaSplitConv1dScan` on causal-conv1d plus the cuDNN frontend's CuTe DSL Mamba-2
    kernels (``mamba_kernel_backend='cudnn'``), with the same inputs and output.
    """

    #: The kernels take sequence boundaries only.
    supports_shared_prefix: bool = False

    def __init__(
        self,
        config: TransformerConfig,
        *,
        headdim: int,
        d_state: int,
        D_has_hdim: bool,
        chunk_size: int,
        activation: str,
        norm_before_gate: bool,
    ):
        super().__init__()
        if not config.use_mamba_mem_eff_path:
            raise ValueError(
                "mamba_kernel_backend='cudnn' replaces the memory-efficient training kernel "
                "and cannot be combined with use_mamba_mem_eff_path=False."
            )
        if config.mamba_training_ssm_states_dtype is not None:
            raise ValueError(
                "mamba_kernel_backend='cudnn' does not support mamba_training_ssm_states_dtype."
            )
        reason = cudnn_mamba2_unsupported_reason(headdim, d_state)
        if reason is not None:
            raise ValueError(f"mamba_kernel_backend='cudnn' is unavailable: {reason}.")
        self.config = config
        self.headdim = headdim

    def forward(
        self,
        zxBCdt: torch.Tensor,
        conv1d_weight: torch.Tensor,
        conv1d_bias: torch.Tensor,
        dt_bias: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor,
        *,
        ngroups: int,
        seq_idx: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> torch.Tensor:
        """Runs the conv and scan; the kernels also take the sequence boundaries as cu_seqlens."""
        batch, seqlen, _ = zxBCdt.shape
        if packed_seq_params is not None:
            assert batch == 1, "Packed sequences must be passed with a batch size of 1."
            # Like build_packed_seq_idx, the tokens after cu_seqlens[-1] form one more
            # (possibly empty) sequence. Padded boundaries can run past the packed length,
            # which the kernel would read beyond.
            cu_seqlens = get_cu_seqlens(packed_seq_params)
            cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_full((1,), seqlen)])
            cu_seqlens = cu_seqlens.clamp(max=seqlen)
        else:
            cu_seqlens = torch.arange(
                0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device=zxBCdt.device
            )
        return cudnn_mamba_split_conv1d_scan_combined(
            zxBCdt,
            conv1d_weight,
            conv1d_bias,
            dt_bias,
            A,
            D=D,
            cu_seqlens=cu_seqlens,
            headdim=self.headdim,
            ngroups=ngroups,
            seq_idx=seq_idx,
            batch_invariant=self.config.batch_invariant_mode,
        )


@dataclass
class MambaMixerSubmodules:
    """
    Contains the module specs for the input and output linear layers, and for the training
    path's fused conv1d + SSD scan.
    """

    in_proj: Union[ModuleSpec, type] = None
    out_proj: Union[ModuleSpec, type] = None
    split_conv1d_scan: Union[ModuleSpec, type, None] = None
    """`TritonMambaSplitConv1dScan`, `CudnnMambaSplitConv1dScan` or a module with their
    interface; None picks the one for ``config.mamba_kernel_backend``. The module declares
    ``supports_shared_prefix``: whether it handles shared-prefix packs."""


def _mamba_mixer_flops(
    config: TransformerConfig, tokens: float, *, hidden: int, inner: int, heads: int
) -> float:
    """Estimate projection and scan FLOPs using the existing SSD approximation."""
    return (
        2
        * tokens
        * hidden
        * (2 * inner + 2 * config.mamba_num_groups * config.mamba_state_dim + heads)
        + 7 * tokens * inner * config.mamba_state_dim  # Approximate scan cost.
        + 2 * tokens * inner * hidden
    )


def mamba_mixer_flops(config: TransformerConfig, tokens: float) -> float:
    """Estimate a standard Mamba mixer from its configured dimensions."""
    hidden = config.hidden_size
    head_dim = config.mamba_head_dim
    heads = config.mamba_num_heads or (2 * hidden // head_dim)
    return _mamba_mixer_flops(config, tokens, hidden=hidden, inner=heads * head_dim, heads=heads)


class MambaMixer(SSMDynamicInferenceMixin, MegatronModule, TwoStageAttentionLayer):
    """
    Args:
        config: The config of the model.
        submodules: Contains the module specs for the input and output linear layers, and for
            the training path's fused conv1d + SSD scan.
        d_model: The hidden size of the model.
        d_state: The state size of the SSM.
        d_conv: The number of channels in the causal convolution.
        conv_init: The initialization range for the causal convolution weights.
        expand: The expansion factor for the SSM.
        headdim: The hidden size of each attention head.
        ngroups: The number of attention heads.
        A_init_range: The initialization range for the attention weights.
        D_has_hdim: Whether the D parameter has the same number of dimensions as the hidden
            state.
        rmsnorm: Whether to use root mean square normalization.
        norm_before_gate: Whether to apply normalization before the gating mechanism.
        dt_min: The minimum value of the dt parameter.
        dt_max: The maximum value of the dt parameter.
        dt_init: The initialization value of the dt parameter.
        dt_scale: The scaling factor for the dt parameter.
        dt_init_floor: The minimum value of the dt parameter after initialization.
        bias: Whether to use bias in the linear layers.
        conv_bias: Whether to use bias in the causal convolution.
        chunk_size: The chunk size for the Mamba SSM fused kernel.
        use_mem_eff_path: Whether to use the memory-efficient path for the Mamba model.
        layer_number: The layer number of this Mamba layer.
        pg_collection: The required process groups to use for tensor model parallel and context
            parallel.
    """

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate projection and scan FLOPs using the existing SSD approximation."""
        forward = _mamba_mixer_flops(
            self.config,
            total_real_tokens_in_batch,
            hidden=self.d_model,
            inner=self.d_inner,
            heads=self.nheads,
        )
        return (3 if include_backward else 1) * forward

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaMixerSubmodules,
        d_model,
        d_conv=4,
        conv_init=None,
        expand=2,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        bias=False,
        conv_bias=True,
        # Fused kernel and sharding options
        chunk_size=128,
        layer_number=None,
        pg_collection: ProcessGroupCollection = None,
        pp_layer_offset: int = 0,
        name: str | None = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        if not HAVE_MAMBA_SSM:
            raise ImportError(
                "MambaSSM is not installed. Please install it with `pip install mamba-ssm`."
            )

        if not HAVE_EINOPS:
            raise ImportError("einops is required by the Mamba model but cannot be imported")

        super().__init__(config)
        self.config = config
        self.d_model = d_model
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.chunk_size = chunk_size
        self.layer_number = layer_number
        self.pp_layer_offset = pp_layer_offset
        self.cached_batch_size = None
        assert pg_collection is not None, "pg_collection must be provided for MambaMixer"
        self.pg_collection = pg_collection
        if self.config.linear_cp_mode == "chunkwise" and (
            self.pg_collection.cp.size() > 1 or self.config.dynamic_context_parallel
        ):
            raise NotImplementedError(
                "linear_cp_mode='chunkwise' is supported only by GatedDeltaProductMixer."
            )
        self.use_mem_eff_path = self.config.use_mamba_mem_eff_path
        self.mamba_training_ssm_states_dtype = (
            config.mamba_training_ssm_states_dtype or config.params_dtype
        )
        if config.mamba_training_ssm_states_dtype is not None and not MAMBA_HAS_STATE_DTYPE:
            raise RuntimeError(
                "mamba_training_ssm_states_dtype is set, but the installed mamba_ssm does "
                "not accept the `state_dtype` argument. Upgrade mamba_ssm or unset the option."
            )
        self.d_state = self.config.mamba_state_dim
        self.headdim = self.config.mamba_head_dim
        self.ngroups = self.config.mamba_num_groups

        assert self.d_state is not None and self.d_state > 0
        assert self.headdim is not None and self.headdim > 0
        assert self.ngroups is not None and self.ngroups > 0

        if self.config.mamba_num_heads is not None:
            self.nheads = self.config.mamba_num_heads
            assert self.nheads > 0
            self.d_inner = self.nheads * self.headdim
        else:
            assert self.d_inner % self.headdim == 0, "d_inner must be evenly divisible by headdim"
            self.nheads = self.d_inner // self.headdim

        if self.config.fp8:
            assert (2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads) % 16 == 0, (
                "For FP8, the innermost dimension of the Mamba layer "
                "input projection output tensor must be a multiple of 16."
            )

        tp_size = self.pg_collection.tp.size()

        # Ensure that each TP rank gets at least one head:
        assert self.nheads % tp_size == 0, "nheads must be evenly divisble by tp_size"
        self.nheads_local_tp = self.nheads // tp_size

        # Note that we do not need to confirm that `d_inner % tp_size == 0` because
        # `d_inner % headdim == 0`, `nheads = d_inner // headdim`, and `nheads % tp_size == 0`
        self.d_inner_local_tp = self.d_inner // tp_size

        # Ensure that each TP rank gets at least one group:
        assert self.ngroups % tp_size == 0, "ngroups must be evenly divisible by tp_size"
        self.ngroups_local_tp = self.ngroups // tp_size

        # Ensure that each group has a positive integer number of heads:
        assert self.nheads % self.ngroups == 0, "nheads must be evenly divisible by ngroups"

        _validate_dynamic_cp_head_geometry(
            config,
            self.pg_collection,
            head_counts={"Mamba heads": self.nheads_local_tp},
            group_count=self.ngroups_local_tp,
        )

        assert not bias
        assert conv_bias
        assert not self.norm_before_gate

        # Assume sequence parallelism: input is already partitioned along the sequence dimension
        self.in_proj = build_module(
            submodules.in_proj,
            self.d_model,
            self.d_inner * 2 + 2 * self.ngroups * self.d_state + self.nheads,  # z x B C dt
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="fc1",
            tp_group=self.pg_collection.tp,
            pg_collection=self.pg_collection,
            name=(name + f".in_proj") if name is not None else None,
        )
        # in_proj packs [z, x, B, C, dt] into one ColumnParallelLinear.  Each
        # component is independently TP-sharded but with different sizes.  When
        # resharding across different TP sizes the planner must interleave
        # per-component blocks rather than doing a contiguous concat.
        # partition_sizes lists the per-TP-rank block sizes along partition_dim.
        in_proj_partition_sizes = [
            self.d_inner_local_tp,  # z
            self.d_inner_local_tp,  # x
            self.ngroups_local_tp * self.d_state,  # B
            self.ngroups_local_tp * self.d_state,  # C
            self.nheads_local_tp,  # dt
        ]
        setattr(self.in_proj.weight, "partition_sizes", in_proj_partition_sizes)
        setattr(self.in_proj.weight, "use_muon", False)

        if not self.use_mem_eff_path:
            log_single_rank(
                logger,
                logging.WARNING,
                (
                    "We are not currently using or functionally testing use_mem_eff_path==False "
                    "for training. It may not work as expected."
                ),
            )

        conv_dim = self.d_inner_local_tp + 2 * self.ngroups_local_tp * self.d_state  # x B C
        with get_cuda_rng_tracker().fork():
            # weight shape: [conv_dim, 1, d_conv]
            # bias shape: [conv_dim]
            self.conv1d_weight = nn.Parameter(
                torch.empty(
                    conv_dim,
                    1,
                    d_conv,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
            )
            self.conv1d_bias = nn.Parameter(
                torch.empty(conv_dim, device=torch.cuda.current_device(), dtype=config.params_dtype)
            )
            setattr(self.conv1d_weight, "tensor_model_parallel", True)
            setattr(self.conv1d_weight, "partition_dim", 0)
            setattr(self.conv1d_bias, "tensor_model_parallel", True)
            setattr(self.conv1d_bias, "partition_dim", 0)
            # partition_sizes describes the per-TP-rank block sizes along the
            # partition dim.  conv1d packs [x, B, C] whose local sizes differ,
            # so a plain contiguous concat would produce the wrong layout when
            # resharding across different TP sizes.
            conv_partition_sizes = [
                self.d_inner_local_tp,
                self.ngroups_local_tp * self.d_state,
                self.ngroups_local_tp * self.d_state,
            ]
            setattr(self.conv1d_weight, "partition_sizes", conv_partition_sizes)
            setattr(self.conv1d_bias, "partition_sizes", conv_partition_sizes)
            # Preserve the old nn.Conv1d initialization sequence. The
            # constructor initialized weight and bias once, then Megatron
            # optionally reinitialized only the weight below.
            #
            # The first weight init is not strictly required, but keeping the
            # old RNG consumption reduces this PR's blast radius. The
            # hard-coded hybrid inference token baselines in
            # tests/unit_tests/inference/engines/test_dynamic_engine.py could
            # be relaxed/updated instead if we remove this extra initialization.
            nn.init.kaiming_uniform_(self.conv1d_weight, a=math.sqrt(5))
            fan_in = self.conv1d_weight.size(1) * self.conv1d_weight.size(2)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.conv1d_bias, -bound, bound)
            if self.config.perform_initialization:
                if self.conv_init is not None:
                    nn.init.uniform_(self.conv1d_weight, -self.conv_init, self.conv_init)
                else:
                    nn.init.kaiming_uniform_(self.conv1d_weight, a=math.sqrt(5))

        # Both of this mixer's conv layouts need it; see assert_causal_conv1d_deterministic.
        assert_causal_conv1d_deterministic(config.deterministic_mode)

        self.activation = "silu"
        self.act = nn.SiLU()

        split_conv1d_scan = submodules.split_conv1d_scan
        if split_conv1d_scan is None:
            split_conv1d_scan = (
                CudnnMambaSplitConv1dScan
                if self.config.mamba_kernel_backend == "cudnn"
                else TritonMambaSplitConv1dScan
            )
        self.split_conv1d_scan = build_module(
            split_conv1d_scan,
            config=self.config,
            headdim=self.headdim,
            d_state=self.d_state,
            D_has_hdim=self.D_has_hdim,
            chunk_size=self.chunk_size,
            activation=self.activation,
            norm_before_gate=self.norm_before_gate,
        )

        with get_cuda_rng_tracker().fork():
            # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
            dt = torch.exp(
                torch.rand(
                    self.nheads_local_tp,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            setattr(self.dt_bias, "tensor_model_parallel", True)
            setattr(self.dt_bias, "partition_dim", 0)

            # A parameter
            assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
            A = torch.empty(
                self.nheads_local_tp, dtype=torch.float32, device=torch.cuda.current_device()
            )
            if self.config.perform_initialization:
                A = A.uniform_(*A_init_range)
            A_log = torch.log(A)  # Keep A_log in fp32
            self.A_log = nn.Parameter(A_log)
            setattr(self.A_log, "tensor_model_parallel", True)
            setattr(self.A_log, "partition_dim", 0)
            # Persistent FP32 inference caches (see MambaInferenceParamCache).
            device = torch.cuda.current_device()
            self._inference_cache = MambaInferenceParamCache(
                A_neg_exp=torch.empty_like(A_log, dtype=torch.float32),
                conv_weight=torch.empty(conv_dim, d_conv, dtype=torch.float32, device=device),
                conv_bias=torch.empty(conv_dim, dtype=torch.float32, device=device),
                dt_bias=(
                    torch.empty(self.nheads_local_tp, dtype=torch.float32, device=device)
                    if config.batch_invariant_mode
                    else None
                ),
            )
        # D "skip" parameter
        self.D = nn.Parameter(
            torch.ones(
                self.d_inner_local_tp if self.D_has_hdim else self.nheads_local_tp,
                device=torch.cuda.current_device(),
            )
        )  # Keep in fp32
        setattr(self.D, "tensor_model_parallel", True)
        setattr(self.D, "partition_dim", 0)
        if self.rmsnorm:
            assert RMSNormGated is not None
            self.norm = ExtendedRMSNorm(
                self.d_inner_local_tp,
                eps=1e-5,
                group_size=self.d_inner_local_tp // self.ngroups_local_tp,
                norm_before_gate=self.norm_before_gate,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            self.norm.weight.is_rmsnorm_weight = True
            setattr(self.norm.weight, "tensor_model_parallel", True)
            setattr(self.norm.weight, "partition_dim", 0)
            self.norm.tp_group = self.pg_collection.tp
        # Assume sequence parallelism: input is partitioned along d_inner and
        # output is partitioned along the sequence dimension
        self.out_proj = build_module(
            submodules.out_proj,
            self.d_inner,
            self.d_model,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=bias,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name="fc2",
            tp_group=self.pg_collection.tp,
            pg_collection=self.pg_collection,
            name=(name + f".out_proj") if name is not None else None,
        )

        # Regarding `conv1d`.{`weight`, `bias`}, `dt_bias`, `A_log`, and `D`: these are the
        # trainable variables for the current tensor parallel rank, with each tensor parallel rank
        # having indepdendent trainable variables. All context parallel ranks in a tensor parallel
        # rank store the same trainable variables, but only use and update their unique/independent
        # slice of them.
        self.cp = MambaContextParallel(
            cp_group=self.pg_collection.cp,
            d_inner_local_tp=self.d_inner_local_tp,
            nheads_local_tp=self.nheads_local_tp,
            ngroups_local_tp=self.ngroups_local_tp,
            d_state=self.d_state,
            conv1d_weight_cp1=self.conv1d_weight,
            conv1d_bias_cp1=self.conv1d_bias,
            conv1d_padding=self.d_conv - 1,
            dt_bias_cp1=self.dt_bias,
            A_log_cp1=self.A_log,
            D_cp1=self.D,
            D_has_hdim=self.D_has_hdim,
            sequence_is_contiguous=self.config.linear_attention_cp_layout == "contiguous",
        )
        self.tp_group = pg_collection.tp

    def shared_prefix_unsupported(self) -> list[str]:
        """The scan module, when it does not handle a shared-prefix batch. The cuDNN one does
        not."""
        if self.split_conv1d_scan.supports_shared_prefix:
            return []
        return [f"the scan module {type(self.split_conv1d_scan).__name__}"]

    def _mamba_chunk(
        self,
        hidden_states,
        conv_state=None,
        ssm_state=None,
        packed_seq_params=None,
        inference_mode=False,
    ):
        """Run Mamba through its normalized SSM output, before output projection."""
        # A mixer whose model no producer checked is checked on its first shared-prefix batch.
        ensure_shared_prefix_support(self, packed_seq_params)
        runtime_cp_group = resolve_cp_group(self.cp.cp_group, packed_seq_params)
        runtime_cp = self.cp.for_context_parallel_group(runtime_cp_group)

        batch_first = self._use_batch_first_ssm(inference_mode)
        if batch_first:
            # The gate keeps dynamic CP sequence-first, so no microbatch gets runtime CP here.
            assert runtime_cp.cp_size == 1, "Batch-first Mamba layout requires CP size 1"
            # l b h -> b l h on the d_model-wide input instead of the wider in_proj output.
            hidden_states = hidden_states.transpose(0, 1).contiguous()

        zxBCdt, _ = self.in_proj(hidden_states)
        if packed_seq_params is not None and packed_seq_params.seq_prefix is not None:
            # Before the layout conversion, which is defined only for slots that the zigzag
            # layout can cut. The projection output holds every row of this context-parallel
            # rank, also under sequence parallelism, and a pack has a batch of 1.
            check_shared_prefix_rows(
                get_shared_prefix_plan(packed_seq_params, device=zxBCdt.device),
                zxBCdt.shape[0] * zxBCdt.shape[1] * runtime_cp.cp_size,
                runtime_cp.cp_size,
                consumer="the Mamba mixer",
            )
        zxBCdt = runtime_cp.pre_conv_ssm(zxBCdt, packed_seq_params)

        if inference_mode or not self.use_mem_eff_path:
            # TODO(ksanthanam): Consider deprecating this path for training
            assert packed_seq_params is None, (
                "Training with packed sequences is not supported "
                "in the non-memory-efficient code path."
            )
            y = self._static_prefill(
                zxBCdt, conv_state=conv_state, ssm_state=ssm_state, runtime_cp=runtime_cp
            )
        else:
            assert ssm_state is None
            y = self._ssm_training(
                zxBCdt, packed_seq_params, runtime_cp=runtime_cp, batch_first=batch_first
            )

        return y

    def _use_batch_first_ssm(self, inference_mode: bool) -> bool:
        """Whether the training path keeps in_proj, the SSM and out_proj batch-first.

        The SSM kernel is batch-first, so this moves the two l<->b transposes from the
        in_proj/SSM outputs to the d_model-wide input and output. Sequence parallel and context
        parallel (static, or dynamic CP that can pick CP > 1 per packed microbatch at runtime)
        communicate along the sequence dim, and the FP8 inference padding wrapper pads
        dim 0 as the sequence, so they keep the sequence-first layout. So does residual-stream or
        mHC recompute, which discards the mixer input that in_proj would otherwise save, and any
        config where batch-first could copy more (TP shards the in_proj/SSM outputs only).
        """
        # Copies per token, forward + backward. Sequence-first: the in_proj output and its grad,
        # and the SSM output (the kernel reads its strided grad in place): 2 * in_proj + d_inner.
        # Batch-first: the input, the output and the out_proj grad, plus the input grad, which its
        # producer either copies (a separate norm, the wide-residual read) or adds into the
        # residual grad with a strided, non-vectorized add that costs about as much: ~4 * d_model
        # with TE linears. MCore-local linears copy each strided grad twice, on both sides.
        in_proj_width = (
            2 * self.d_inner_local_tp
            + 2 * self.ngroups_local_tp * self.d_state
            + self.nheads_local_tp
        )
        replays_mixer_input = self.config.recompute_granularity == "selective" and any(
            module in ("residual_stream", "mhc") for module in self.config.recompute_modules or ()
        )
        return (
            self.use_mem_eff_path
            and not inference_mode
            and self.cp.cp_size == 1
            and not self.config.dynamic_context_parallel
            and not self.config.sequence_parallel
            and not replays_mixer_input
            and 4 * self.d_model < 2 * in_proj_width + self.d_inner_local_tp
            and not is_wrapped_for_fp8_inference(self.in_proj)
            and not is_wrapped_for_fp8_inference(self.out_proj)
        )

    def _out_proj(self, y: torch.Tensor, batch_first: bool):
        """Apply out_proj, returning the output in [sequence, batch, hidden] layout."""
        out, out_bias = self.out_proj(y)
        if batch_first:
            out = out.transpose(0, 1).contiguous()
        return out, out_bias

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states,
        inference_context=None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Run the training pre-attention and core-attention stage."""
        inference_context = deprecate_inference_params(inference_context, inference_params)
        assert (
            inference_context is None and not InferenceMode.is_active()
        ), "Two-stage mixer execution does not support inference."
        return self._mamba_chunk(hidden_states, packed_seq_params=packed_seq_params)

    def forward_post_core_attn(self, y):
        """Apply the Mamba output projection to an SSM output tensor."""
        return self._out_proj(y, self._use_batch_first_ssm(inference_mode=False))

    def _call_with_aux_inputs(self, forward, hidden_states: torch.Tensor, aux_inputs: AuxInputs):
        """Pass inference state and packed sequence boundaries to the Mamba mixer."""
        return forward(
            hidden_states,
            inference_context=aux_inputs.inference_context,
            packed_seq_params=aux_inputs.packed_seq_params,
        )

    def forward(
        self,
        hidden_states,
        inference_context=None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Run the input projection/SSM phase followed by the output projection."""
        inference_context = deprecate_inference_params(inference_context, inference_params)
        in_inference_mode = InferenceMode.is_active()
        if inference_context is not None:
            # The decode and dynamic-batching branches below never read the pack.
            require_flat(packed_seq_params, "MambaMixer inference")

        _, batch, _ = hidden_states.shape
        conv_state, ssm_state = None, None
        if in_inference_mode and inference_context is not None:
            if inference_context.is_dynamic_batching():
                return self.ssm_dynamic_inference(hidden_states, inference_context)

            assert inference_context.is_static_batching()
            assert not self.config.batch_invariant_mode, (
                "batch_invariant_mode for Mamba inference is only supported with "
                "DynamicInferenceContext."
            )
            assert not self.config.sequence_parallel
            conv_state, ssm_state = self._get_states_from_cache(inference_context, batch)
            if inference_context.seqlen_offset > 0:
                # The states are updated in place.
                return self._static_decode(hidden_states, conv_state, ssm_state)

        y = self._mamba_chunk(
            hidden_states,
            conv_state=conv_state,
            ssm_state=ssm_state,
            packed_seq_params=packed_seq_params,
            inference_mode=in_inference_mode,
        )
        return self._out_proj(y, self._use_batch_first_ssm(in_inference_mode))

    # ==================================================================
    # Static / eager inference
    #
    # These methods implement legacy static-batching inference (and the
    # non-memory-efficient training prefill fallback). They are deliberately
    # kept separate from the dynamic inference hooks (`ssm_decode` /
    # `ssm_prefill`) so that static-batching bookkeeping does not pollute the
    # dynamic inference interface defined by `SSMDynamicInferenceMixin`.
    # ==================================================================
    def _static_decode(
        self, hidden_states, conv_state, ssm_state
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-token static-batching decode step (updates state in place)."""
        # assert self.ngroups_local_tp == 1, "Only support ngroups=1 for inference for now"
        assert hidden_states.shape[0] == 1, "Only support decoding with 1 token at a time for now"

        # (1, b, d_model) -> (1, b, proj_dim)
        zxBCdt, _ = self.in_proj(hidden_states)

        assert self.cp.cp_size == 1, "Context parallel not supported for Mamba inference decode"

        # Static batching has no slot remapping, so batch_indices is None.
        y = self.ssm_decode(zxBCdt, conv_state=conv_state, ssm_state=ssm_state, batch_indices=None)

        # y has shape (1, b, d_inner), which is what out_proj expects
        out, out_bias = self.out_proj(y)

        return out, out_bias

    def _static_prefill(
        self,
        zxBCdt: torch.Tensor,
        conv_state: Optional[torch.Tensor],
        ssm_state: Optional[torch.Tensor],
        runtime_cp: Optional[MambaContextParallel] = None,
    ) -> torch.Tensor:
        """
        Performs single-sequence SSM prefill for static-batching inference and the
        non-memory-efficient (`use_mem_eff_path=False`) training fallback.

        `conv_state` / `ssm_state` are `None` for the training fallback and
        non-`None` for static-batching inference (updated in place).

        Args:
            zxBCdt: The input tensor of shape (l, b, d), a concatenation of
                z, x, B, C, and dt projections.
            conv_state: The convolution state tensor, or `None` for training.
            ssm_state: The selective scan state tensor, or `None` for training.

        Returns:
            Output tensor of shape (l, b, d).
        """
        runtime_cp = self.cp if runtime_cp is None else runtime_cp

        # transpose: l b pd --> b l pd
        zxBCdt = rearrange(zxBCdt, "l b d -> b l d").contiguous()

        # (nheads_local_tpcp)
        A = -torch.exp(runtime_cp.get_A_log().float())

        z, xBC, dt = torch.split(
            zxBCdt,
            [
                runtime_cp.d_inner_local_tpcp,
                runtime_cp.d_inner_local_tpcp + 2 * runtime_cp.ngroups_local_tpcp * self.d_state,
                runtime_cp.nheads_local_tpcp,
            ],
            dim=-1,
        )

        # Compute short convolution (single-sequence / non-varlen).
        xBC = rearrange(xBC, "b l d -> b d l").contiguous()
        if conv_state is not None:
            # If we just take x[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
            # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
            conv_state.copy_(F.pad(xBC, (self.d_conv - xBC.shape[-1], 0)))  # Update state (B D W)

        seqlen = xBC.size(2)
        if causal_conv1d_fn is None:
            xBC = self.act(runtime_cp.conv1d(xBC)[..., :seqlen])
        else:
            assert self.activation in ["silu", "swish"]
            xBC = causal_conv1d_fn(
                x=xBC,
                weight=rearrange(runtime_cp.get_conv1d_weight(), "d 1 w -> d w"),
                bias=runtime_cp.get_conv1d_bias(),
                activation=self.activation,
            )
        xBC = rearrange(xBC, "b d l -> b l d").contiguous()

        x, B, C = torch.split(
            xBC,
            [
                runtime_cp.d_inner_local_tpcp,
                runtime_cp.ngroups_local_tpcp * self.d_state,
                runtime_cp.ngroups_local_tpcp * self.d_state,
            ],
            dim=-1,
        )

        # TODO Vijay: fuse most of the transposes with the GEMMS
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim).contiguous()
        dt = dt.contiguous()
        B = rearrange(B, "b l (g n) -> b l g n", n=self.d_state).contiguous()
        C = rearrange(C, "b l (g n) -> b l g n", n=self.d_state).contiguous()
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim).contiguous()

        # If `rmsnorm == False`, then the norm inside `mamba_chunk_scan_combined` will be used.
        # In this case, if `cp_size > 1` then that norm could be performed on less heads than if
        # `cp_size == 1` (groups of heads can be sharded across CP ranks), which would be
        # mathematically incorrect, and potentially arithmetically unstable.
        assert (
            runtime_cp.cp_size == 1 or self.rmsnorm
        ), "Context parallel not supported for use_mem_eff_path==False and rmsnorm==False"

        initial_ssm_state = None
        state_dtype_kwarg = (
            {"state_dtype": self.mamba_training_ssm_states_dtype} if MAMBA_HAS_STATE_DTYPE else {}
        )
        y = mamba_chunk_scan_combined(
            x,
            dt,
            A,
            B,
            C,
            self.chunk_size,
            D=(
                rearrange(runtime_cp.get_D().float(), "(h p) -> h p", p=self.headdim)
                if self.D_has_hdim
                else runtime_cp.get_D()
            ),
            # ssm_prefill, MambaBatchInvariantDecode and the fused path this method
            # replaces all gate inside the scan; gating in self.norm afterwards is
            # the same algebra at different precision.
            z=z if (self.config.batch_invariant_mode or not self.rmsnorm) else None,
            dt_bias=runtime_cp.get_dt_bias().float(),
            dt_softplus=True,
            return_final_states=ssm_state is not None,
            initial_states=initial_ssm_state,
            **state_dtype_kwarg,
        )

        if ssm_state is not None:
            y, last_state = y
            ssm_state.copy_(last_state)

        y = rearrange(y, "b l h p -> l b (h p)").contiguous()
        y = runtime_cp.post_conv_ssm(y)

        if self.rmsnorm:
            z = rearrange(z, "b l h p -> l b (h p)").contiguous()
            z = runtime_cp.post_conv_ssm(z)
            # Already consumed by the scan above when batch-invariant.
            y = self.norm(y, None if self.config.batch_invariant_mode else z)

        return y

    def _ssm_training(
        self,
        zxBCdt: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
        runtime_cp: Optional[MambaContextParallel] = None,
        batch_first: bool = False,
    ) -> torch.Tensor:
        """
        Performs SSM computation for training step.

        Runs the conv and scan in `split_conv1d_scan`, by default the memory-efficient kernel
        `mamba_split_conv1d_scan_combined` which reduces the size of forward activations stored
        for backprop and therefore reduces memory pressure during training.
        """

        runtime_cp = self.cp if runtime_cp is None else runtime_cp

        if not batch_first:
            # transpose: l b pd --> b l pd
            zxBCdt = rearrange(zxBCdt, "l b d -> b l d").contiguous()

        # (nheads_local_tpcp)
        A = -torch.exp(runtime_cp.get_A_log().float())

        seq_idx = None
        if packed_seq_params is not None:
            sequence_packing_available, reason_for_no_sequence_packing = (
                _check_mamba_sequence_packing_support(for_inference_not_training=False)
            )
            assert sequence_packing_available, reason_for_no_sequence_packing
            seq_idx = packed_seq_params.seq_idx
            if seq_idx is None:
                seq_idx = build_packed_seq_idx(packed_seq_params, zxBCdt.shape[1])

        y = self.split_conv1d_scan(
            zxBCdt,
            rearrange(runtime_cp.get_conv1d_weight(), "d 1 w -> d w"),
            runtime_cp.get_conv1d_bias(),
            runtime_cp.get_dt_bias().float(),
            A,
            D=(
                rearrange(runtime_cp.get_D().float(), "(h p) -> h p", p=self.headdim)
                if self.D_has_hdim
                else runtime_cp.get_D()
            ),
            ngroups=runtime_cp.ngroups_local_tpcp,
            seq_idx=seq_idx,
            packed_seq_params=packed_seq_params,
        )

        if not batch_first:
            y = rearrange(y, "b l d -> l b d").contiguous()
        y = runtime_cp.post_conv_ssm(y, packed_seq_params)

        if self.rmsnorm:
            y = self.norm(y)

        return y

    def ssm_prefill(
        self,
        zxBCdt: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        context: DynamicInferenceContext,
    ) -> torch.Tensor:
        """
        Performs the variable-length SSM prefill for all dynamic-batching prefill requests.

        All varlen metadata (cu_seqlens, seq_idx, batch_indices, chunk boundaries,
        intermediate extraction buffers, etc.) is read directly from
        `context.mamba_metadata` / `context.mamba_slot_allocator` -- there is no
        intermediate layer that unpacks the metadata into a long argument list. All
        prefill requests (including chunked prefill) are processed together through a
        single varlen kernel call; the precomputed metadata avoids `.item()` calls
        and data-dependent control flow, enabling CUDA graph compatibility.
        Intermediate state extraction (for Mamba prefix caching) is performed via
        pre-allocated output buffers, also CUDA graph compatible.

        When padded_prefill_count > 0 but real_prefill_count == 0 (e.g. a decode-only
        rank in expert parallelism that must match a mixed CUDA graph), the full kernel
        path still runs; the metadata reflects zero-length sequences (cu_seqlens all
        equal, batch_indices all -1) so the kernels produce a correctly-shaped zero
        output tensor, which is required by the merge logic in `ssm_dynamic_inference`.

        Args:
            zxBCdt: The input tensor of shape (l, b, d), which is a concatenation of
                z, x, B, C, and dt projections.
            conv_state: The convolution state tensor for inference.
            ssm_state: The selective scan state tensor for inference.
            context: The dynamic inference context supplying all varlen metadata.

        Returns:
            Output tensor of shape (l, b, d). Intermediate states (if any) are written
            directly into the scratch buffers of `context.mamba_metadata`.
        """
        assert (
            self.cp.cp_size == 1
        ), "Context parallel is not supported for MambaMixer dynamic inference prefill"

        metadata = context.mamba_metadata

        seq_idx = metadata.seq_idx
        cu_seqlens = metadata.cu_seqlens
        batch_indices = metadata.batch_indices_prefill
        intermediate_chunk_indices = metadata.intermediate_chunk_indices
        intermediate_abs_positions = metadata.intermediate_abs_positions
        intermediate_real_count = metadata.intermediate_real_count
        cu_chunk_seqlens = metadata.cu_chunk_seqlens
        last_chunk_indices = metadata.last_chunk_indices
        seq_idx_for_varlen = metadata.seq_idx_for_varlen
        conv_seq_idx = metadata.conv_seq_idx
        conv_seq_start = metadata.conv_seq_start

        # Wire the per-layer intermediate extraction buffers (prefix caching). They live
        # on the metadata and are non-None only for `PrefixCachedMambaMetadata`;
        # otherwise extraction is disabled below.
        intermediate_ssm_out = None
        intermediate_conv_out = None
        if metadata.intermediate_ssm_out is not None:
            mamba_layer_idx = context.layer_map[self.layer_number - self.pp_layer_offset - 1]
            intermediate_ssm_out = metadata.intermediate_ssm_out[mamba_layer_idx]
            intermediate_conv_out = metadata.intermediate_conv_out[mamba_layer_idx]

        # transpose: l b pd --> b l pd
        zxBCdt = rearrange(zxBCdt, "l b d -> b l d").contiguous()

        # (nheads_local_tpcp)
        A = -torch.exp(self.cp.get_A_log().float())

        z, xBC, dt = torch.split(
            zxBCdt,
            [
                self.cp.d_inner_local_tpcp,
                self.cp.d_inner_local_tpcp + 2 * self.cp.ngroups_local_tpcp * self.d_state,
                self.cp.nheads_local_tpcp,
            ],
            dim=-1,
        )

        # Compute short convolution (unified varlen path over all prefill requests).
        assert batch_indices is not None

        # Extract initial conv states BEFORE saving new ones.
        # The state write below overwrites these rows, so reading after it would
        # hand a restored request its own freshly-computed state instead of the
        # cached one it must continue from, corrupting the conv output.
        # A `-1` padding row indexes the last cache slot rather than erroring. The
        # gathered values are never used: a padding request is zero-length, so the
        # carry below reproduces the state it read, `tensor_masked_update` skips the
        # `-1` rows on the write back, and the conv/scan kernels emit zeros for them.
        previous_conv_states = conv_state[batch_indices]
        initial_conv_states = previous_conv_states[:, :, 1:]

        # Fold this step's slice into each request's conv state. `cu_seqlens`
        # describes only the slice scheduled this step, so a request whose slice
        # is shorter than d_conv keeps the columns it arrived with; see
        # `causal_conv1d_varlen_carry_states` for the column-by-column rule.
        conv_varlen_states = causal_conv1d_varlen_carry_states(
            xBC.squeeze(0), cu_seqlens, previous_conv_states
        )
        tensor_masked_update(conv_state, batch_indices, conv_varlen_states)

        # Conv state dtype might differ from params dtype, so cast xBC and weight / bias
        # tensors to the conv state dtype for causal_conv1d_varlen_fn and then cast xBC
        # back to the original dtype
        xBC_dtype = xBC.dtype
        conv_state_dtype = conv_state.dtype

        xBC = xBC.to(conv_state_dtype)
        conv_weight, conv_bias = self._get_conv_params(
            self.cp.get_conv1d_weight(), self.cp.get_conv1d_bias(), conv_state_dtype
        )

        xBC_pre_conv = xBC if intermediate_conv_out is not None else None
        from megatron.core.ssm.ops.common.causal_conv1d_varlen import causal_conv1d_varlen_fn

        xBC_out = causal_conv1d_varlen_fn(
            x=xBC.squeeze(0).contiguous(),
            weight=conv_weight,
            bias=conv_bias,
            cu_seqlens=cu_seqlens,
            initial_states=initial_conv_states,
            activation=self.activation,
            precomputed_seq_idx=conv_seq_idx,
            precomputed_seq_start=conv_seq_start,
        )
        xBC = xBC_out.to(xBC_dtype).unsqueeze(0)

        x, B, C = torch.split(
            xBC,
            [
                self.cp.d_inner_local_tpcp,
                self.cp.ngroups_local_tpcp * self.d_state,
                self.cp.ngroups_local_tpcp * self.d_state,
            ],
            dim=-1,
        )

        # TODO Vijay: fuse most of the transposes with the GEMMS
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim).contiguous()
        dt = dt.contiguous()
        B = rearrange(B, "b l (g n) -> b l g n", n=self.d_state).contiguous()
        C = rearrange(C, "b l (g n) -> b l g n", n=self.d_state).contiguous()
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim).contiguous()

        # If `rmsnorm == False`, then the norm inside `mamba_chunk_scan_combined` will be used.
        # In this case, if `cp_size > 1` then that norm could be performed on less heads than if
        # `cp_size == 1` (groups of heads can be sharded across CP ranks), which would be
        # mathematically incorrect, and potentially arithmetically unstable.
        assert (
            self.cp.cp_size == 1 or self.rmsnorm
        ), "Context parallel not supported for use_mem_eff_path==False and rmsnorm==False"

        # Unified varlen SSM path: all prefill requests through single kernel call
        initial_ssm_state = ssm_state[batch_indices]

        x = x.squeeze(0)
        dt = dt.squeeze(0)
        A = A.squeeze(0)
        B = B.squeeze(0)
        C = C.squeeze(0)
        z = z.squeeze(0)
        # Initialize with zeros so padding positions (beyond cu_chunk_seqlens
        # boundaries) remain zero, which is safe for RMSNorm and downstream ops.
        y = torch.zeros_like(x)

        if cu_chunk_seqlens is not None:
            # Use precomputed chunk metadata (CUDA graph compatible, no .item())
            pass
        else:
            # Fallback: build chunk metadata from cu_seqlens (non-precomputed)
            chunk_boundaries = [0]
            last_chunk_indices_list = []
            num_seqs = cu_seqlens.numel() - 1
            for i in range(num_seqs):
                start = cu_seqlens[i].item()
                end = cu_seqlens[i + 1].item()
                pos = start + self.chunk_size
                while pos < end:
                    chunk_boundaries.append(pos)
                    pos += self.chunk_size
                chunk_boundaries.append(end)
                last_chunk_indices_list.append(len(chunk_boundaries) - 2)

            cu_chunk_seqlens = cu_seqlens.new_tensor(chunk_boundaries)
            last_chunk_indices = cu_seqlens.new_tensor(last_chunk_indices_list)

            seq_idx_for_varlen = None
            if seq_idx is not None:
                chunk_starts = cu_chunk_seqlens[:-1]
                seq_idx_for_varlen = seq_idx[0, chunk_starts].contiguous()

        # Batch-invariant decode replays the partial prefill tail, so keep
        # the cached SSM state at the last complete chunk boundary.
        if self.config.batch_invariant_mode:
            prefill_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
            tail_lens = prefill_lens % self.chunk_size
            has_boundary = prefill_lens >= self.chunk_size
            # A partial tail uses the preceding full chunk's state.
            boundary_chunk_indices = (
                last_chunk_indices.to(torch.long) - (tail_lens > 0).to(torch.long)
            ).clamp(min=0)

        # Extraction is enabled when the slot allocator wired buffers in via
        # the caller. When enabled, the chunk scan returns its raw states so
        # our Triton kernels do a fused gather+conditional-scatter directly,
        # skipping the dense intermediate tensor and the padded-slot writes.
        # Batch-invariant mode also caches these complete-chunk FP32 states.
        # Restoring one does not require the partial-tail decode replay buffers:
        # the suffix prefill seeds those buffers at the same aligned boundary.
        extract_intermediates = (
            intermediate_chunk_indices is not None and intermediate_ssm_out is not None
        )
        ssm_varlen_result = mamba_chunk_scan_combined_varlen(
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            chunk_size=self.chunk_size,
            cu_chunk_seqlens=cu_chunk_seqlens,
            last_chunk_indices=last_chunk_indices,
            seq_idx=seq_idx_for_varlen,
            out=y,
            D=(
                rearrange(self.cp.get_D().float(), "(h p) -> h p", p=self.headdim)
                if self.D_has_hdim
                else self.cp.get_D()
            ),
            z=z if (self.config.batch_invariant_mode or not self.rmsnorm) else None,
            dt_bias=self.cp.get_dt_bias().float(),
            initial_states=initial_ssm_state,
            return_raw_states=self.config.batch_invariant_mode or extract_intermediates,
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
            state_dtype=ssm_state.dtype,
        )

        if self.config.batch_invariant_mode or extract_intermediates:
            ssm_varlen_states, raw_ssm_states = ssm_varlen_result
        else:
            ssm_varlen_states = ssm_varlen_result
            raw_ssm_states = None

        y = y.unsqueeze(0)
        z = z.unsqueeze(0)

        if self.config.batch_invariant_mode:
            boundary_mask = has_boundary.view(-1, 1, 1, 1)
            cache_states = torch.where(
                boundary_mask, raw_ssm_states[boundary_chunk_indices], initial_ssm_state
            )
        else:
            cache_states = ssm_varlen_states

        tensor_masked_update(ssm_state, batch_indices, cache_states)
        if self.config.batch_invariant_mode:
            self._get_batch_invariant_decoder().seed(
                x, dt, B, C, cu_seqlens, batch_indices, max_requests=ssm_state.shape[0]
            )

        if extract_intermediates:
            # Fused gather+conditional-scatter for SSM: read row
            # raw_ssm_states[chunk_indices[i]] into intermediate_ssm_out[i],
            # only for i < real_count.
            scatter_intermediate_ssm(
                raw_ssm_states,
                intermediate_chunk_indices,
                intermediate_real_count,
                intermediate_ssm_out,
            )
            # Same pattern for conv: gather a length-d_conv window ending at
            # abs_positions[i] (clamped into the valid token range) from
            # xBC_pre_conv and scatter (transposed) into intermediate_conv_out[i],
            # only for i < real_count.
            scatter_intermediate_conv(
                xBC_pre_conv,
                intermediate_abs_positions,
                intermediate_real_count,
                intermediate_conv_out,
                d_conv=intermediate_conv_out.shape[-1],
            )

        y = rearrange(y, "b l h p -> l b (h p)").contiguous()
        y = self.cp.post_conv_ssm(y)

        if self.rmsnorm:
            z = rearrange(z, "b l h p -> l b (h p)").contiguous()
            z = self.cp.post_conv_ssm(z)
            y = self.norm(y, None if self.config.batch_invariant_mode else z)

        return y

    @torch.no_grad()
    def refresh_cache(self) -> None:
        """Refresh the inference caches in place from the current parameters."""
        cache = self._inference_cache
        cache.A_neg_exp.copy_(-torch.exp(self.A_log.float()))
        cache.conv_weight.copy_(rearrange(self.conv1d_weight, "d 1 w -> d w").float())
        cache.conv_bias.copy_(self.conv1d_bias.float())
        if cache.dt_bias is not None:
            cache.dt_bias.copy_(self.dt_bias.float())
        cache.stale = False

    def _fresh_inference_cache(self) -> MambaInferenceParamCache:
        """The inference caches, refreshed first if stale."""
        if self._inference_cache.stale:
            self.refresh_cache()
        return self._inference_cache

    def _use_inference_param_caches(self) -> bool:
        """Whether this forward may read the parameter-derived inference caches."""
        return not self.training and not torch.is_grad_enabled() and self.cp.cp_size == 1

    def _get_conv_params(
        self, weight: torch.Tensor, bias: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Conv ``weight`` as ``(d, w)`` and ``bias``, both in ``dtype``, for the conv kernels.

        When FP32 is requested for lower-precision parameters (FP32 conv states), the values
        come from caches refreshed with the A cache, bitwise the per-step casts. Otherwise,
        and in training, grad mode or context parallelism, the given tensors are cast per call.
        """
        if (
            dtype == torch.float32
            and weight.dtype != torch.float32
            and self._use_inference_param_caches()
        ):
            cache = self._fresh_inference_cache()
            return cache.conv_weight, cache.conv_bias
        return rearrange(weight, "d 1 w -> d w").to(dtype), bias.to(dtype)

    def _get_batch_invariant_decode_params(self) -> Optional[MambaInferenceParamCache]:
        """The refreshed inference caches for batch-invariant decode, or None.

        Batch-invariant decode reads ``A_neg_exp`` and ``dt_bias``, exactly
        ``-exp(A_log.float())`` and ``dt_bias.float()``. None where the per-step computation
        must be kept (training, grad mode, context parallelism) or outside batch-invariant
        mode (no ``dt_bias`` cache).
        """
        if self._inference_cache.dt_bias is None or not self._use_inference_param_caches():
            return None
        return self._fresh_inference_cache()

    def _get_decode_A_neg_exp(self) -> torch.Tensor:
        """Cached ``-exp(A_log.float())`` pre-expanded to ``(nheads, headdim, dstate)``.

        A_log is frozen during inference; recomputing it per token otherwise
        launches three small elementwise kernels (float cast, exp, neg) that
        rival ``selective_state_update`` itself in the decode profile. The
        stride-0 expand view also triggers the kernel's TIE_HDIM fast path.
        """
        if self.training or torch.is_grad_enabled():
            base = -torch.exp(self.A_log.float())
            return base.view(-1, 1, 1).expand(-1, self.headdim, self.d_state)
        # Inference path. Refill when stale
        a_neg_exp = self._fresh_inference_cache().A_neg_exp
        return a_neg_exp.view(-1, 1, 1).expand(-1, self.headdim, self.d_state)

    def _get_batch_invariant_decoder(self) -> MambaBatchInvariantDecode:
        """Batch-invariant decode adapter, created on first use."""
        if not hasattr(self, "_batch_invariant_decoder"):
            self._batch_invariant_decoder = MambaBatchInvariantDecode(self)
        return self._batch_invariant_decoder

    def _apply(self, fn, recurse=True):
        """Parameter conversions such as ``bfloat16()`` invalidate the inference caches.

        The caches are plain tensors, so the conversion leaves them as they were. In eval
        mode they are refreshed right away, because CUDA graph replay bypasses the lazy
        refresh; in training mode they are refreshed at the next ``eval()``.
        """
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_inference_cache"):
            self._inference_cache.stale = True
            if not self.training and self.A_log.device.type != "meta":
                self.refresh_cache()
        return result

    def train(self, mode: bool = True):
        """Mark the decode cache stale in training and refresh it for evaluation."""
        if mode:
            self._inference_cache.stale = True
        elif self._inference_cache.stale:
            # CUDA graph replay bypasses the Python lazy-refresh path.
            self.refresh_cache()
        return super().train(mode)

    def ssm_decode(
        self,
        zxBCdt: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        batch_indices: Optional[torch.Tensor] = None,
        intermediate_conv_state: Optional[torch.Tensor] = None,
        intermediate_ssm_state: Optional[torch.Tensor] = None,
        replay_context: Optional[DynamicInferenceContext] = None,
    ) -> torch.Tensor:
        """
        Performs SSM computation for inference decode step.

        Args:
            zxBCdt: The input tensor of shape (b, s, d), which is a concatenation of
                z, x, B, C, and dt projections.
                s is the sequence length (1 + num_speculative_tokens).
            conv_state: The convolution state tensor for inference.
            ssm_state: The selective scan state tensor for inference.
            batch_indices: A map from batch id to position in the Mamba state tensors.
            intermediate_conv_state: Optional buffer for storing conv state at each
                sequence step (for speculative decoding rollback).
            intermediate_ssm_state: Optional buffer for storing SSM state at each
                sequence step (for speculative decoding rollback).
            replay_context: When ReplaySSM is enabled (`context.mamba_replay` is set),
                the dynamic inference context; the SSM step then reads the ring buffers /
                cursors from `context.mamba_replay` and runs the ReplaySSM kernels instead
                of `selective_state_update`.

        Returns:
            The output tensor of shape (b, s, d).
        """
        batch_size, seq_len, _ = zxBCdt.shape
        dtype = zxBCdt.dtype

        z, xBC, dt = torch.split(
            zxBCdt,
            [
                self.d_inner_local_tp,
                self.d_inner_local_tp + 2 * self.ngroups_local_tp * self.d_state,
                self.nheads_local_tp,
            ],
            dim=-1,
        )

        # Conv step
        if self.config.batch_invariant_mode:
            # Match the causal-conv1d arithmetic used by the training forward.
            assert (
                causal_conv1d_update_cuda is not None
            ), "Batch-invariant Mamba decode requires causal-conv1d"
            assert seq_len == 1, "Batch-invariant Mamba decode supports one token per request"
            assert (
                intermediate_conv_state is None
            ), "Batch-invariant Mamba decode does not support speculative decoding"
            assert (
                batch_indices is not None and batch_indices.dtype == torch.int32
            ), "Batch-invariant Mamba decode requires int32 dynamic-batching indices"

            xBC_dtype = xBC.dtype
            conv_weight, conv_bias = self._get_conv_params(
                self.conv1d_weight, self.conv1d_bias, conv_state.dtype
            )
            xBC = causal_conv1d_update_cuda(
                xBC.to(conv_state.dtype).squeeze(1),
                conv_state,
                conv_weight,
                conv_bias,
                self.activation,
                conv_state_indices=batch_indices,
            ).unsqueeze(1)
            xBC = xBC.to(xBC_dtype)
        elif causal_conv1d_update is None:
            # TODO(ksanthanam): Consider deprecating this path
            assert seq_len == 1, "Native PyTorch fallback only supports 1 token at a time"
            xBC_squeeze = xBC.squeeze(1)
            conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))  # Update state (B D W)
            conv_state[:, :, -1] = xBC_squeeze
            xBC_squeeze = torch.sum(
                conv_state * rearrange(self.conv1d_weight, "d 1 w -> d w"), dim=-1
            )  # (B D)
            xBC_squeeze = xBC_squeeze + self.conv1d_bias
            xBC = self.act(xBC_squeeze).to(dtype=xBC.dtype).unsqueeze(1)
        else:
            # Conv state dtype might differ from params dtype, so cast xBC and weight / bias
            # tensors to the conv state dtype for causal_conv1d_update and then cast xBC
            # back to the original dtype
            xBC_dtype = xBC.dtype
            conv_weight, conv_bias = self._get_conv_params(
                self.conv1d_weight, self.conv1d_bias, conv_state.dtype
            )
            xBC = causal_conv1d_update(
                xBC.to(conv_state.dtype),
                conv_state,
                conv_weight,
                conv_bias,
                self.activation,
                conv_state_indices=batch_indices,
                intermediate_conv_states=intermediate_conv_state,
            ).to(xBC_dtype)

        if replay_context is not None:
            # ReplaySSM path: consume the packed post-conv output (x|B|C channel-last)
            # and the raw per-head dt directly — no split, no dt broadcast, no
            # intermediate SSM states. The live ssm_state is the checkpoint: it is
            # only written on (early-)flush steps inside the kernel; rollback is the
            # commit kernel's ring-pointer move in the controller.
            replay = replay_context.mamba_replay
            A = self._get_decode_A_neg_exp()
            assert (
                A.stride(-1) == 0 and A.stride(-2) == 0
            ), "mamba_replay_ssm requires a per-head scalar A (Mamba-2 / TIE_HDIM)"
            assert (
                seq_len == replay.window
            ), f"ReplaySSM decode window mismatch: seq_len={seq_len}, window={replay.window}"
            conv_out = xBC.reshape(batch_size * seq_len, -1)
            dt_raw = dt.reshape(batch_size * seq_len, self.nheads_local_tp)
            z_replay = None
            if not self.rmsnorm:
                z_replay = z.reshape(batch_size * seq_len, self.nheads_local_tp, self.headdim)
            post_conv_cache, dt_cache = replay.layer_caches(
                replay_context.layer_map[self.layer_number - self.pp_layer_offset - 1]
            )
            out = selective_state_update_replayssm_spec(
                state_checkpoint=ssm_state,
                post_conv_cache=post_conv_cache,
                dt_cache=dt_cache,
                conv_out=conv_out,
                dt_spec=dt_raw,
                A=A,
                write_pos=replay.write_pos,
                post_conv_state_pos=replay.origin,
                is_flush=replay.is_flush,
                query_start_loc=replay.qsl[: batch_size + 1],
                state_batch_indices=batch_indices,
                max_cache_len=replay.flush_threshold,
                max_spec_len=replay.window,
                d_inner=self.d_inner_local_tp,
                ngroups=self.ngroups_local_tp,
                dstate=self.d_state,
                D=self.D.unsqueeze(-1).expand(self.nheads_local_tp, self.headdim),
                z=z_replay,
                dt_bias=self.dt_bias,
                dt_softplus=True,
                bc_pre=replay.bc_pre,
            )
            y = out.view(batch_size, seq_len, -1).to(dtype)
            if self.rmsnorm:
                y = self.norm(y, None if self.config.batch_invariant_mode else z)
            return y

        x, B, C = torch.split(
            xBC,
            [
                self.d_inner_local_tp,
                self.ngroups_local_tp * self.d_state,
                self.ngroups_local_tp * self.d_state,
            ],
            dim=-1,
        )
        # SSM step
        if self.config.batch_invariant_mode:
            assert (
                batch_indices is not None
            ), "batch_invariant_mode for Mamba decode requires batch_indices from dynamic batching."
            y = self._get_batch_invariant_decoder().step(x, z, dt, B, C, batch_indices, ssm_state)
        elif selective_state_update is None:
            # Fallback uses 1D A; the decode cache is pre-expanded for Triton.
            A = -torch.exp(self.A_log.float())
            # TODO(ksanthanam): Consider deprecating this path
            assert seq_len == 1, "Native PyTorch fallback only supports 1 token at a time"

            x = x.squeeze(1)
            B = B.squeeze(1)
            C = C.squeeze(1)
            dt = dt.squeeze(1)
            if z is not None:
                z = z.squeeze(1)

            if self.ngroups_local_tp > 1:
                B = rearrange(B, "b (g n) -> b g n", n=self.d_state)
                C = rearrange(C, "b (g n) -> b g n", n=self.d_state)
                B = repeat(
                    B, "b g n -> b (g h) n", h=self.d_inner_local_tp // self.ngroups_local_tp
                )
                C = repeat(
                    C, "b g n -> b (g h) n", h=self.d_inner_local_tp // self.ngroups_local_tp
                )

                dt = repeat(dt, "b h -> b (h p)", p=self.headdim)
                dt_bias = repeat(self.dt_bias, "h -> (h p)", p=self.headdim)
                A = repeat(A, "h -> (h p) n", p=self.headdim, n=self.d_state)
                D = repeat(self.D, "h -> (h p)", p=self.headdim)

                dt = F.softplus(dt + dt_bias.to(dtype=dt.dtype))
                dA = torch.exp(torch.einsum("bd,dn->bdn", dt, A))

                dB_x = torch.einsum("bd,bdn,bd->bdn", dt, B, x)
                ssm_state.copy_(
                    ssm_state * rearrange(dA, "b (h p) n -> b h p n", p=self.headdim)
                    + rearrange(dB_x, "b (h p) n -> b h p n", p=self.headdim)
                )

                y = torch.einsum(
                    "bdn,bdn->bd",
                    rearrange(ssm_state.to(dtype), "b h p n -> b (h p) n", p=self.headdim),
                    C,
                )
                y = y + D.to(dtype) * x
                if not self.rmsnorm:
                    y = y * self.act(z)  # (B D)
            else:
                # Discretize A and B (b (g n))
                dt = F.softplus(dt + self.dt_bias.to(dtype=dt.dtype))  # (batch, nheads)
                dA = torch.exp(dt * A)
                x = rearrange(x, "b (h p) -> b h p", p=self.headdim)
                dBx = torch.einsum("bh,bn,bhp->bhpn", dt, B, x)
                ssm_state.copy_(ssm_state * rearrange(dA, "b h -> b h 1 1") + dBx)
                y = torch.einsum("bhpn,bn->bhp", ssm_state.to(dtype), C)
                y = y + rearrange(self.D.to(dtype), "h -> h 1") * x
                y = rearrange(y, "b h p -> b (h p)")
                if not self.rmsnorm:
                    y = y * self.act(z)  # (B D)

            y = y.unsqueeze(1)  # Restore seq dimension
        else:
            A = self._get_decode_A_neg_exp()

            # Incorporate sequence dimension in einops rearrengements
            dt = repeat(dt, "b s h -> b s h p", p=self.headdim)
            dt_bias = repeat(self.dt_bias, "h -> h p", p=self.headdim)
            D = repeat(self.D, "h -> h p", p=self.headdim)
            B = rearrange(B, "b s (g n) -> b s g n", g=self.ngroups_local_tp)
            C = rearrange(C, "b s (g n) -> b s g n", g=self.ngroups_local_tp)
            x_reshaped = rearrange(x, "b s (h p) -> b s h p", p=self.headdim)
            if not self.rmsnorm:
                z = rearrange(z, "b s (h p) -> b s h p", p=self.headdim)

            y = selective_state_update(
                ssm_state,
                x_reshaped,
                dt,
                A,
                B,
                C,
                D,
                z=z if not self.rmsnorm else None,
                dt_bias=dt_bias,
                dt_softplus=True,
                state_batch_indices=batch_indices,
                intermediate_ssm_states=intermediate_ssm_state,  # SSM only
            )
            y = rearrange(y, "b s h p -> b s (h p)")

        if self.rmsnorm:
            y = self.norm(y, None if self.config.batch_invariant_mode else z)

        return y

    def mamba_state_shapes_per_request(self) -> Tuple[Tuple[int], Tuple[int]]:
        """Returns the Mamba conv and ssm states shapes per request."""
        conv_states_shape = (self.conv1d_weight.shape[0], self.d_conv)
        ssm_states_shape = (self.nheads_local_tp, self.headdim, self.d_state)
        return (conv_states_shape, ssm_states_shape)

    @property
    def ssm_inference_chunk_size(self) -> int:
        """Chunk length the dynamic-inference prefill kernels actually run at.

        The Mamba2 SSD kernels run at the same chunk size for training and
        inference, so this is just `chunk_size`. It exists so callers that need
        a chunk-aligned boundary can ask every SSM mixer the same question --
        Gated Delta Product answers 64 regardless of its `chunk_size`.
        """
        return self.chunk_size

    def backward_dw(self):
        """Compute weight gradients for the linear layers wrapped by this mixer.

        Mirrors ``GatedDeltaNet.backward_dw``. The selective-scan kernel is a
        single autograd function whose wgrad runs in the regular backward pass,
        so only the input/output projections need delayed wgrad here.
        """
        self.in_proj.backward_dw()
        self.out_proj.backward_dw()

    def _get_states_from_cache(self, inference_context, batch_size, *, inference_params=None):
        """Initializes or retrieves the SSM state tensors from the cache.

        At the start of any inference (at the prefill step), if there is no cache or if the
        cached batch size has changed, then new tensors are initialized and stored in the cache.
        Otherwise the existing tensors are retrieved from the cache and zeroed out.
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        assert inference_context is not None
        assert inference_context.is_static_batching()
        assert self.layer_number is not None

        if (
            self.layer_number not in inference_context.key_value_memory_dict
            or batch_size != self.cached_batch_size
        ):
            conv_state_shape, ssm_state_shape = self.mamba_state_shapes_per_request()
            conv_state = torch.zeros(
                batch_size,
                *conv_state_shape,
                device=self.conv1d_weight.device,
                dtype=self.conv1d_weight.dtype,
            )
            ssm_state = torch.zeros(
                batch_size,
                *ssm_state_shape,
                device=self.in_proj.weight.device,
                dtype=self.in_proj.weight.dtype,
            )
            inference_context.key_value_memory_dict[self.layer_number] = (conv_state, ssm_state)
            self.cached_batch_size = batch_size
        else:
            conv_state, ssm_state = inference_context.key_value_memory_dict[self.layer_number]
            if inference_context.sequence_len_offset == 0:
                conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Provide a sharded state dictionary for distributed checkpointing."""
        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        sharded_state_dict = {}
        # Parameters
        self._save_to_state_dict(sharded_state_dict, "", keep_vars=True)
        sharded_state_dict = make_sharded_tensors_for_checkpoint(
            sharded_state_dict,
            prefix,
            tensor_parallel_layers_axis_map={
                "A_log": 0,
                "dt_bias": 0,
                "D": 0,
                "conv1d_weight": 0,
                "conv1d_bias": 0,
            },
            sharded_offsets=sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )
        # Submodules
        for name, module in self.named_children():
            module_sharded_sd = sharded_state_dict_default(
                module, f"{prefix}{name}.", sharded_offsets, metadata, tp_group=self.tp_group
            )
            sharded_state_dict.update(module_sharded_sd)

        # Keep DCP keys stable for checkpoints saved before conv params became
        # direct MambaMixer parameters.
        conv_checkpoint_key_map = {"conv1d_weight": "conv1d.weight", "conv1d_bias": "conv1d.bias"}
        for param_name, checkpoint_name in conv_checkpoint_key_map.items():
            sharded_state_dict[f"{prefix}{param_name}"].key = f"{prefix}{checkpoint_name}"

        # At this point the TP sharding is correctly defined for each tensor, but some of the
        # tensors must be additionally split into separate parts
        in_proj_dim = (
            self.d_inner_local_tp * 2
            + 2 * self.ngroups_local_tp * self.d_state
            + self.nheads_local_tp
        )
        # Under GTP, in_proj.weight is GTP-sliced along axis 0. The [z|x|B|C|dt] split boundaries
        # don't line up with GTP slice boundaries, so gather the shards back to TP-local size
        # (strip the trailing pad rows from the gathered tail) and fall through to the same
        # split path the non-GTP run uses — saved ckpt format matches a non-GTP run.
        in_proj_gtp_remat_size = getattr(self.in_proj.weight, "gtp_remat_size", 1)
        if in_proj_gtp_remat_size > 1 and HAVE_GTP and is_gtp_param(self.in_proj.weight):
            gtp_remat_group = self.in_proj.weight.group
            # in_proj.weight was already built at the sharded size by the submodule
            # sharded_state_dict above — and, for native-FP8 GTP, dequantized to BF16 there
            # (make_tp_sharded_tensor_for_checkpoint). Gather those (BF16) shards back to the
            # full TP-local size so the [z|x|B|C|dt] split below matches a non-GTP run.
            local = sharded_state_dict[f"{prefix}in_proj.weight"].data.contiguous()
            gathered = torch.empty(
                (local.shape[0] * in_proj_gtp_remat_size,) + local.shape[1:],
                dtype=local.dtype,
                device=local.device,
            )
            torch.distributed.all_gather_into_tensor(gathered, local, group=gtp_remat_group)
            if gathered.shape[0] != in_proj_dim:
                gathered = gathered[:in_proj_dim].contiguous()
            # Gathered weight is replicated across full dp_cp; replica_id needs only the DP slot.
            dp_cp_rank = torch.distributed.get_rank(metadata['dp_cp_group'])
            sharded_state_dict[f"{prefix}in_proj.weight"] = make_tp_sharded_tensor_for_checkpoint(
                gathered,
                f"{prefix}in_proj.weight",
                tp_axis=0,
                replica_id=(0, 0, dp_cp_rank),
                prepend_offsets=sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata['dp_cp_group'],
            )

        assert sharded_state_dict[f"{prefix}in_proj.weight"].data.size(0) == in_proj_dim, (
            in_proj_dim,
            sharded_state_dict[f"{prefix}in_proj.weight"],
        )

        sharded_state_dict[f"{prefix}in_proj.weight"] = _split_tensor_factory(
            sharded_state_dict[f"{prefix}in_proj.weight"],
            [
                self.d_inner_local_tp,
                self.d_inner_local_tp,
                self.ngroups_local_tp * self.d_state,
                self.ngroups_local_tp * self.d_state,
                self.nheads_local_tp,
            ],
            ["z", "x", "B", "C", "dt"],
            0,
        )

        # GTP load-side inverse of the save-time all-gather (see
        # docs/api-guide/core/generalized_tensor_parallel.md §3.3, in_proj
        # note): the checkpoint stores the FULL TP-local in_proj.weight (pad stripped) under the
        # 5 split keys [z|x|B|C|dt], so the default merge_fn cats them back to ``in_proj_dim``
        # rows with no padding. To reload into the live GTP param we must mirror init
        # (``_gtp_slice_one_param``): F.pad the merged tensor with zeros up to
        # ``gtp_local_size * gtp_remat_size``, then slice by ``gtp_rank``. GTP_remat_size=1 has no
        # pad/slice.
        if in_proj_gtp_remat_size > 1 and HAVE_GTP and is_gtp_param(self.in_proj.weight):
            factory = sharded_state_dict[f"{prefix}in_proj.weight"]
            gtp_local_rank = torch.distributed.get_rank(self.in_proj.weight.group)
            gtp_local_size = self.in_proj.weight.data.size(0)
            original_merge_fn = factory.merge_fn

            @torch.no_grad()
            def _gtp_slice_after_cat(
                sub_state_dict,
                _orig=original_merge_fn,
                _rank=gtp_local_rank,
                _size=gtp_local_size,
                _gtp_remat_size=in_proj_gtp_remat_size,
            ):
                full = _orig(sub_state_dict)
                aligned_total = _size * _gtp_remat_size
                pad_rows = aligned_total - full.shape[0]
                if pad_rows > 0:
                    full = torch.nn.functional.pad(full, (0, 0, 0, pad_rows))
                start = _rank * _size
                return full[start : start + _size].contiguous()

            sharded_state_dict[f"{prefix}in_proj.weight"] = replace(
                factory, merge_fn=_gtp_slice_after_cat
            )

        conv_dim = self.d_inner_local_tp + 2 * self.ngroups_local_tp * self.d_state
        assert sharded_state_dict[f"{prefix}conv1d_weight"].data.size(0) == conv_dim, (
            conv_dim,
            sharded_state_dict[f"{prefix}conv1d_weight"],
        )
        assert sharded_state_dict[f"{prefix}conv1d_bias"].data.size(0) == conv_dim, (
            conv_dim,
            sharded_state_dict[f"{prefix}conv1d_bias"],
        )

        for conv_layer_name in ["conv1d_weight", "conv1d_bias"]:
            sharded_state_dict[f"{prefix}{conv_layer_name}"] = _split_tensor_factory(
                sharded_state_dict[f"{prefix}{conv_layer_name}"],
                [
                    self.d_inner_local_tp,
                    self.ngroups_local_tp * self.d_state,
                    self.ngroups_local_tp * self.d_state,
                ],
                ["x", "B", "C"],
                0,
            )

        return sharded_state_dict


def _shared_prefix_scan(
    forks: SharedPrefixForks,
    zxbcdt: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    dt_bias: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int,
    activation: str,
    headdim: Optional[int],
    ngroups: int,
    norm_before_gate: bool,
    seq_idx: torch.Tensor,
    **state_dtype: torch.dtype,
) -> torch.Tensor:
    """`mamba_split_conv1d_scan_combined` for a shared-prefix pack: scan every segment from an
    empty state, then give each dependent segment its prefix head's conv context and SSM state.

    The parameters after `forks` are those `TritonMambaSplitConv1dScan.forward` passes to
    `mamba_split_conv1d_scan_combined`.

    Args:
        forks: The forks of the pack, `SharedPrefixPlan.forks`.
        zxbcdt: Output of the input projection, `[1, tokens, d_inner + conv_dim + heads]`,
            with `conv_dim = d_inner + 2 * ngroups * d_state`.
        conv_weight: Weight of the convolution, `[conv_dim, d_conv]`.
        conv_bias: Bias of the convolution, `[conv_dim]`.
        dt_bias: Bias of the step size, `[heads]`.
        A: Decay rate of each head, negative, `[heads]`.
        D: Skip weight, `[heads]` or `[heads, headdim]`.
        chunk_size: Chunk size of the scan.
        activation: Activation of the convolution.
        headdim: Dimension of a head. None when `D` holds it.
        ngroups: Number of groups of the `B` and `C` projections.
        norm_before_gate: Not read. `MambaMixer` asserts that it is False.
        seq_idx: Segment index of each token, `[1, tokens]`.
        **state_dtype: `state_dtype` of `mamba_chunk_scan_combined`, when mamba_ssm takes it.

    Returns:
        The gated output of the scan, `[1, tokens, d_inner]`.
    """
    heads = A.shape[0]
    dim = heads * (D.shape[1] if D.dim() == 2 else headdim)
    states = (conv_weight.shape[0] - dim) // 2
    z, xBC, dt = torch.split(zxbcdt.squeeze(0), [dim, conv_weight.shape[0], heads], dim=-1)
    if xBC.stride(0) % 8 != 0:
        # The channels-last kernel needs a row stride that is a multiple of 8; the fused scan
        # packs the rows of such a projection width too.
        xBC = xBC.clone(memory_format=torch.contiguous_format)
    conv = partial(causal_conv1d_fn, weight=conv_weight, bias=conv_bias, activation=activation)
    # `causal_conv1d_fn` takes `seq_idx` only on a channels-last view, not on a copy.
    xBC_conv = conv(xBC[None].transpose(1, 2), seq_idx=seq_idx)[0].T
    xBC_conv = causal_conv1d_shared_prefix(conv, conv_weight.shape[1], xBC, xBC_conv, forks.by_head)
    x, B, C = torch.split(xBC_conv, [dim, states, states], dim=-1)
    x, z = x.unflatten(-1, (heads, -1)).contiguous(), z.unflatten(-1, (heads, -1)).contiguous()
    B, C = B.unflatten(-1, (ngroups, -1)).contiguous(), C.unflatten(-1, (ngroups, -1)).contiguous()
    y = mamba_chunk_scan_combined(
        x[None],
        dt[None].contiguous(),
        A,
        B[None],
        C[None],
        chunk_size,
        D=D,
        z=z[None],
        dt_bias=dt_bias,
        dt_softplus=True,
        seq_idx=seq_idx,
        **state_dtype,
    ).squeeze(0)
    step = F.softplus(dt.to(dt_bias.dtype) + dt_bias)
    decay = step * A
    # The head rows of `x` and `B`, fork after fork. Heads of several lengths on one independent
    # segment hold the same rows, and `_GatherRows` adds the gradients of such a row in fp32.
    lengths = [fork.head_len for fork in forks.by_head]
    x_heads = _GatherRows.apply(x, forks.head_rows).to(step.dtype).split(lengths)
    B_heads = _GatherRows.apply(B, forks.head_rows).to(step.dtype).split(lengths)
    inherited = []
    for fork, x_head, B_head in zip(forks.by_head, x_heads, B_heads):
        head = slice(fork.head_start, fork.head_start + fork.head_len)
        # State at the head's end: each head token's input, decayed over the tokens after it.
        after = decay[head].flip(0).cumsum(0).flip(0) - decay[head]
        inputs = x_head * (step[head] * after.exp())[..., None]
        state = torch.einsum("lgkp,lgn->gkpn", inputs.unflatten(1, (ngroups, -1)), B_head)
        # Each dependent token reads that state, decayed over the dependent's tokens up to it.
        # Only the stored rows are gathered: an entry past the end of a dependent would add a
        # duplicate of a row to every gather, and the backward of a gather accumulates
        # duplicates one after another.
        # The running decay restarts at each dependent, so it is summed on the padded grid.
        grid = decay.new_zeros(fork.rows.numel(), decay.shape[-1])
        grid = grid.index_copy(0, fork.stored, decay.index_select(0, fork.own))
        reach = grid.unflatten(0, fork.rows.shape).cumsum(1).flatten(0, 1)
        reach = reach.index_select(0, fork.stored).exp()
        read = torch.einsum("lgn,gkpn->lgkp", C.index_select(0, fork.own).to(step.dtype), state)
        read = read.flatten(1, 2) * reach[..., None] * F.silu(z.index_select(0, fork.own))
        inherited.append(read)
    y = y.index_add(0, forks.dependent_rows, torch.cat(inherited).to(y.dtype))
    return y.flatten(1).unsqueeze(0)


def _check_mamba_sequence_packing_support(
    for_inference_not_training: bool = True,
) -> Tuple[bool, Optional[str]]:
    """Checks whether `causal_conv1d` and `mamba_ssm` support sequence packing."""
    if for_inference_not_training:
        # https://github.com/Dao-AILab/causal-conv1d/commit/d87608f78f87d1288a7821d9e6ff4b10a8d5bf07
        conv1d_min = "1.5.3.post1"
        # https://github.com/state-spaces/mamba/commit/4f77d5306e19f5c7ae37665a44c3e61e24cafcb5
        mamba_min = "2.2.6.post3"
    else:
        conv1d_min = "1.4.0"
        mamba_min = "2.0.0"
    if not is_causal_conv1d_min_version(conv1d_min):
        return False, f"causal_conv1d >= {conv1d_min} is required"
    elif not is_mamba_min_version(mamba_min):
        return False, f"mamba_ssm >= {mamba_min} is required"
    return True, None
