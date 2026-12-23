# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.mapping import (
    LocalNonpersistentObject,
    ReplicaId,
    ShardedTensorFactory,
)
from megatron.core.inference.contexts import BaseInferenceContext, DynamicInferenceContext
from megatron.core.inference.contexts.attention_context.triton.tensor_ops import (
    tensor_masked_update,
)
from megatron.core.packed_seq_params import PackedSeqParams, require_flat, resolve_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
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
    causal_conv1d_cp,
    causal_conv1d_shared_prefix,
)
from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
from megatron.core.ssm.context_parallel.gdp_common import gdp_chunkwise_context_parallel
from megatron.core.ssm.gdp_context_parallel import GDPContextParallel
from megatron.core.ssm.ops.gdp import batch_invariant_mixer
from megatron.core.ssm.ops.gdp.batch_invariant import GDPCache
from megatron.core.ssm.packed_seq_helpers import check_fla_sequence_packing_support, get_cu_seqlens
from megatron.core.ssm.ssm_inference import SSMDynamicInferenceMixin
from megatron.core.ssm.utils import _validate_dynamic_cp_head_geometry
from megatron.core.tensor_parallel import get_cuda_rng_tracker
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import _GatherRows
from megatron.core.transformer.layer_interface import AuxInputs
from megatron.core.transformer.module import (
    MegatronModule,
    TwoStageAttentionLayer,
    mark_keep_in_fp32,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
    sharded_state_dict_default,
)
from megatron.core.utils import deprecate_inference_params, get_pg_rank, get_pg_size

if HAVE_GTP:
    from megatron.core.tensor_parallel.gtp_api import is_gtp_param
else:
    is_gtp_param = None

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None

try:
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated

    HAVE_MAMBA_SSM = True
except ImportError:
    from unittest.mock import MagicMock

    RMSNormGated = MagicMock()
    HAVE_MAMBA_SSM = False

try:
    from einops import rearrange

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

try:
    from fla.modules.l2norm import l2_norm
    from fla.ops.gated_delta_product import chunk_gated_delta_product

    HAVE_FLA = True
except ImportError:
    HAVE_FLA = False

try:
    from megatron.core.ssm.context_parallel.gdp import FLAGatedDeltaProductCPBackend

    HAVE_FLA_GDP_CP = True
except ImportError:
    FLAGatedDeltaProductCPBackend = None
    HAVE_FLA_GDP_CP = False

try:
    # Register the GDP custom ops before accessing torch.ops.cudnn.
    import cudnn.linear_attention.ops.gdp  # noqa: F401 # pylint: disable=unused-import

    HAVE_CUDNN_GDP = True
except ImportError:
    HAVE_CUDNN_GDP = False

try:
    from megatron.core.ssm.context_parallel.gdp_cudnn import CuDNNGatedDeltaProductCPBackend

    HAVE_CUDNN_GDP_CP = True
except ImportError:
    CuDNNGatedDeltaProductCPBackend = None
    HAVE_CUDNN_GDP_CP = False

# Dynamic-batching inference runs the in-tree fork of these kernels rather than
# the pip `flash-linear-attention` / `causal_conv1d` ones. The fork is
# forward-only and CUDA-graph safe, so training (which owns the backward pass)
# keeps calling upstream.
from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update
from megatron.core.ssm.ops.common.causal_conv1d_varlen import (
    causal_conv1d_varlen_carry_states,
    causal_conv1d_varlen_fn,
)
from megatron.core.ssm.ops.common.intermediate_extraction import (
    scatter_intermediate_conv,
    scatter_intermediate_ssm,
)
from megatron.core.ssm.ops.gdp import (
    chunk_gated_delta_product_varlen,
    fused_recurrent_gated_delta_rule_update,
    gdp_decode_prepare,
    gdp_prefill_prepare,
)
from megatron.core.ssm.ops.gdp.common import CHUNK_SIZE as GDP_INFERENCE_CHUNK_SIZE

logger = logging.getLogger(__name__)


def _select_gdp_backend(config: TransformerConfig) -> str:
    """Require the configured GDP training backend to be installed."""
    if config.gdp_backend == "cudnn":
        if not HAVE_CUDNN_GDP:
            raise ImportError(
                "cuDNN Frontend GDP is unavailable; install nvidia-cudnn-frontend[cutedsl]>=1.33.0"
            )
        return "cudnn"
    if not HAVE_FLA:
        raise ImportError("FLA is not installed")
    return "fla"


class ExtendedRMSNorm(RMSNormGated):
    """
    RMSNormGated with sharded state dict.
    """

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias not sharded"""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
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
class GatedDeltaProductMixerSubmodules:
    """Contains the module specs for the input and output projections."""

    in_proj: Union[ModuleSpec, type] = None
    out_proj: Union[ModuleSpec, type] = None


@dataclass(frozen=True)
class _GDPRuntimeCP:
    """Forward-local GDP context-parallel geometry."""

    group: torch.distributed.ProcessGroup
    helper: GDPContextParallel | None
    chunkwise: bool
    d_inner: int
    nheads: int
    ngroups: int


def gated_delta_product_flops(
    config: TransformerConfig, total_real_tokens_in_batch: float
) -> float:
    """Estimate FLOPs with the existing recurrent GDP lower bound."""
    tokens = total_real_tokens_in_batch
    hidden = config.hidden_size
    heads = config.mamba_num_heads
    inner = 2 * hidden if heads is None else heads * config.mamba_head_dim
    heads = inner // config.mamba_head_dim if heads is None else heads
    householder = config.gdp_num_householder
    grouped_state = config.mamba_num_groups * config.mamba_state_dim
    in_projection = (inner + grouped_state + heads) * (1 + householder)
    convolution = inner * householder + grouped_state * (1 + householder)
    # The existing estimate uses the mixer's default convolution width of four.
    projections = 2 * tokens * (hidden * in_projection + 4 * convolution + inner * hidden)
    # FLA chunk kernels may additionally perform score/solve/WY work.
    recurrence = (4 * householder + 3) * tokens * inner * config.mamba_state_dim
    return projections + recurrence


class GatedDeltaProductMixer(SSMDynamicInferenceMixin, MegatronModule, TwoStageAttentionLayer):
    """Gated Delta Product (GDP) sequence mixer for hybrid models.

    The mixer accepts hidden states with shape ``[sequence, batch, hidden]`` and returns
    a projected tensor with the same shape plus the optional output-projection bias. It
    serves as the mixer inside ``MambaLayer``, allowing a hybrid stack to select GDP layers
    without changing the surrounding layer interface.

    GDP projects each token into an output gate and the ``V``, ``K``, ``Q``, beta, and decay
    terms used by a sequence of Householder updates. A depthwise causal convolution mixes
    local context in ``V/K/Q``; the selected GDP kernel then updates a matrix-valued state,
    and gated RMS normalization plus the output projection map the result back to the model
    hidden size.

    The module shards projections and recurrent parameters across tensor-parallel ranks,
    redistributes sequence and head dimensions for context parallelism, handles packed
    THD training sequences, manages static and dynamic inference state, and exposes
    semantic sharded-state-dict partitions for checkpoint resharding across TP sizes.

    Args:
        config: The config of the model.
        submodules: Contains the module specs for the input and output linear layers.
        d_model: The hidden size of the model.
        d_conv: The number of channels in the causal convolution.
        conv_init: The initialization range for the causal convolution weights.
        A_init_range: The initialization range for the attention weights.
        D_has_hdim: Whether the D parameter has the same number of dimensions as the hidden
            state.
        rmsnorm: Whether to use root mean square normalization.
        norm_before_gate: Whether to apply normalization before the gating mechanism.
        dt_min: The minimum value of the dt parameter.
        dt_max: The maximum value of the dt parameter.
        dt_init_floor: The minimum value of the dt parameter after initialization.
        bias: Whether to use bias in the linear layers.
        conv_bias: Whether to use bias in the causal convolution.
        chunk_size: The chunk size for the fused kernel.
        layer_number: The layer number of this Mamba layer.
        pg_collection: The required process groups to use for tensor model parallel and context
            parallel.
        name: Module instance name passed top-down from its parent module.
    """

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate FLOPs with the existing recurrent GDP lower bound."""
        forward = gated_delta_product_flops(self.config, total_real_tokens_in_batch)
        return (3 if include_backward else 1) * forward

    def __init__(
        self,
        config: TransformerConfig,
        submodules: GatedDeltaProductMixerSubmodules,
        d_model,
        d_conv=4,
        conv_init=None,
        A_init_range=(0, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        bias=False,
        conv_bias=False,
        # Fused kernel and sharding options
        chunk_size=128,
        layer_number=None,
        pg_collection: ProcessGroupCollection = None,
        pp_layer_offset: int = 0,
        name: str | None = None,
    ):
        if not HAVE_MAMBA_SSM:
            raise ImportError(
                "MambaSSM is not installed. Please install it with `pip install mamba-ssm`."
            )

        super().__init__(config)

        # Training-path chunk size, handed to the pip FLA kernels. The dynamic
        # inference path does NOT run at this size: the forked prefill kernels
        # chunk at a fixed 64, which `ssm_inference_chunk_size` reports.
        self.chunk_size = chunk_size

        # Check that the causal_conv1d version is new enough or fail
        ok, reason = check_fla_sequence_packing_support()
        assert ok, reason

        self.num_householder = config.gdp_num_householder

        self.config = config
        self.d_model = d_model
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        assert pg_collection is not None, "pg_collection must be provided for MambaMixer"
        self.pg_collection = pg_collection
        self.chunkwise_context_parallel = (
            self.config.linear_cp_mode == "chunkwise" and self.pg_collection.cp.size() > 1
        )
        may_use_chunkwise_context_parallel = self.config.linear_cp_mode == "chunkwise" and (
            self.pg_collection.cp.size() > 1 or self.config.dynamic_context_parallel
        )
        self.chunkwise_cp_backend = None
        if may_use_chunkwise_context_parallel:
            if config.linear_attention_cp_layout != "contiguous":
                raise ValueError("GDP chunkwise CP backends require contiguous compute layout")
            if self.gdp_backend == "cudnn":
                if not HAVE_CUDNN_GDP_CP:
                    raise ImportError(
                        "cuDNN GDP chunkwise CP requires cuDNN Frontend GDP summary APIs"
                    )
                self.chunkwise_cp_backend = build_module(
                    CuDNNGatedDeltaProductCPBackend,
                    checkpoint_every_n_tokens=config.gdp_checkpoint_every_n_tokens,
                )
            else:
                if not HAVE_FLA_GDP_CP:
                    raise ImportError(
                        "GDP chunkwise CP requires Triton and an FLA build with "
                        "fla.ops.cp.chunk_delta_h"
                    )
                self.chunkwise_cp_backend = build_module(FLAGatedDeltaProductCPBackend)

        self.d_state = self.config.mamba_state_dim
        self.headdim = self.config.mamba_head_dim
        self.ngroups = self.config.mamba_num_groups
        self.nheads = self.config.mamba_num_heads
        assert self.nheads is not None, "mamba_num_heads must be set for GatedDeltaProductMixer"
        self.d_inner = self.nheads * self.headdim

        self.layer_number = layer_number
        self.pp_layer_offset = pp_layer_offset
        self.cached_batch_size = None

        self.recompute_in_proj = (
            self.config.recompute_granularity == "selective"
            and "gdp_in_proj" in self.config.recompute_modules
        )

        self.recompute_qkv = (
            self.config.recompute_granularity == "selective"
            and "gdp_qkv" in self.config.recompute_modules
        )

        self.offload_gdp_qkv = (
            self.config.fine_grained_activation_offloading
            and "gdp_qkv" in self.config.offload_modules
        )

        tp_size = self.pg_collection.tp.size()

        self.nheads_local_tp = self.nheads // tp_size
        self.d_inner_local_tp = self.d_inner // tp_size
        self.ngroups_local_tp = self.ngroups // tp_size

        if self.config.linear_cp_mode != "chunkwise":
            _validate_dynamic_cp_head_geometry(
                config,
                self.pg_collection,
                head_counts={"GDP heads": self.nheads_local_tp},
                group_count=self.ngroups_local_tp,
            )

        # Assume sequence parallelism: input is already partitioned along the sequence dimension
        self.in_proj = build_module(
            submodules.in_proj,
            self.d_model,
            self.d_inner * (1 + self.num_householder)
            + self.ngroups * self.d_state * (self.num_householder + 1)
            + self.nheads * (self.num_householder + 1),  # zVKQba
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
        setattr(self.in_proj.weight, "use_muon", False)
        if self.in_proj.bias is not None:
            setattr(self.in_proj.bias, "use_muon", False)

        # The fused projection packs independently TP-sharded components. Refit
        # uses their local sizes to preserve semantic order when TP size changes.
        in_proj_partition_sizes, _ = _get_in_proj_checkpoint_split_layout(
            self.d_inner_local_tp,
            self.ngroups_local_tp * self.d_state,
            self.nheads_local_tp,
            self.num_householder,
        )
        setattr(self.in_proj.weight, "partition_sizes", in_proj_partition_sizes)
        if self.in_proj.bias is not None:
            setattr(self.in_proj.bias, "partition_sizes", in_proj_partition_sizes)

        conv_dim = (
            self.d_inner_local_tp * self.num_householder
            + (self.num_householder + 1) * self.ngroups_local_tp * self.d_state
        )  # V K Q
        with get_cuda_rng_tracker().fork():
            # weight shape: [conv_dim, 1, d_conv]
            # bias shape: [conv_dim]
            self.conv1d = nn.Conv1d(
                in_channels=conv_dim,
                out_channels=conv_dim,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=conv_dim,
                padding=d_conv - 1,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            setattr(self.conv1d.weight, "tensor_model_parallel", True)
            setattr(self.conv1d.weight, "partition_dim", 0)
            if conv_bias:
                setattr(self.conv1d.bias, "tensor_model_parallel", True)
                setattr(self.conv1d.bias, "partition_dim", 0)

            conv_partition_sizes, _ = _get_conv_checkpoint_split_layout(
                self.d_inner_local_tp, self.ngroups_local_tp * self.d_state, self.num_householder
            )
            setattr(self.conv1d.weight, "partition_sizes", conv_partition_sizes)
            if conv_bias:
                setattr(self.conv1d.bias, "partition_sizes", conv_partition_sizes)

            if self.conv_init is not None:
                nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        # _prepare_qkv feeds the conv channel-last; see assert_causal_conv1d_deterministic.
        assert_causal_conv1d_deterministic(config.deterministic_mode)

        self.activation = "silu"
        self.act = nn.SiLU()

        with get_cuda_rng_tracker().fork():
            # MCore Mamba2 initialization
            # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
            # Compute and retain the decay parameter in FP32.
            dt = torch.exp(
                torch.rand(
                    self.nheads_local_tp, device=torch.cuda.current_device(), dtype=torch.float32
                )
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            # Kept in FP32 for the same reason as A_log below.
            self.dt_bias = mark_keep_in_fp32(nn.Parameter(inv_dt))

            # Our initialization would set all Linear.bias to zero,
            # need to mark this one as _no_reinit
            self.dt_bias._no_reinit = True
            # Just to be explicit. Without this we already don't
            # put wd on dt_bias because of the check
            # name.endswith("bias") in param_grouping.py
            self.dt_bias._no_weight_decay = True
            setattr(self.dt_bias, "tensor_model_parallel", True)

            # A parameter
            assert A_init_range[0] >= 0 and A_init_range[1] >= A_init_range[0]
            A = torch.empty(
                self.nheads_local_tp, dtype=torch.float32, device=torch.cuda.current_device()
            ).uniform_(*A_init_range)
            A_log = torch.log(A)  # Keep A_log in fp32
            # Float16Module casts every floating-point parameter to BF16 unless it is marked.
            # A_log and dt_bias set each head's decay, exp(-exp(A_log) * softplus(x + dt_bias)),
            # and BF16 rounding of these per-head scalars shifts the decay rate of the whole
            # head. Every consumer already upcasts them to FP32, so keeping them in FP32 only
            # removes that rounding.
            self.A_log = mark_keep_in_fp32(nn.Parameter(A_log))
            self.A_log._no_weight_decay = True
            setattr(self.A_log, "tensor_model_parallel", True)

        # D "skip", in Mamba2 but not in GDN or GDP
        self.D = None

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
            self.norm.tp_group = self.pg_collection.tp
            setattr(self.norm.weight, 'tensor_model_parallel', True)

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

        # Chunkwise CP keeps every TP-local head, so headwise divisibility constraints
        # must not be applied. Runtime CP1 helpers can be created lazily when needed.
        self.cp = None
        if not self.chunkwise_context_parallel:
            self.cp = self._make_headwise_cp_helper(self.pg_collection.cp)
            self.d_inner_local_cp = self.cp.d_inner_local_tpcp
            self.nheads_local_cp = self.cp.nheads_local_tpcp
            self.ngroups_local_cp = self.cp.ngroups_local_tpcp
        else:
            self.d_inner_local_cp = self.d_inner_local_tp
            self.nheads_local_cp = self.nheads_local_tp
            self.ngroups_local_cp = self.ngroups_local_tp

        if self.config.batch_invariant_mode:
            batch_invariant_mixer.validate_config(self)

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states,
        inference_context=None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params=None,
        packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None,
    ):
        """Run the training pre-attention and core-attention stage."""
        inference_context = deprecate_inference_params(inference_context, inference_params)
        assert inference_context is None, "Two-stage mixer execution does not support inference."
        return self._gdp_chunk_forward(
            hidden_states,
            packed_seq_params=packed_seq_params,
            packed_sequence_cp_metadata=packed_sequence_cp_metadata,
        )

    def forward_post_core_attn(self, y):
        """Apply GDP's output projection to a recurrence output."""
        return self.out_proj(y)

    def _make_headwise_cp_helper(
        self, cp_group: torch.distributed.ProcessGroup
    ) -> GDPContextParallel:
        """Build headwise geometry sharing this mixer's TP-local parameters."""
        return GDPContextParallel(
            cp_group=cp_group,
            d_inner_local_tp=self.d_inner_local_tp,
            nheads_local_tp=self.nheads_local_tp,
            ngroups_local_tp=self.ngroups_local_tp,
            d_state=self.d_state,
            num_householder=self.num_householder,
            headdim=self.headdim,
            conv1d_cp1=self.conv1d,
            dt_bias_cp1=self.dt_bias,
            A_log_cp1=self.A_log,
            D_cp1=self.D,
            D_has_hdim=self.D_has_hdim,
            sequence_is_contiguous=self.config.linear_attention_cp_layout == "contiguous",
        )

    def _resolve_runtime_cp(self, packed_seq_params: PackedSeqParams | None) -> _GDPRuntimeCP:
        """Resolve the CP mode and dimensions for one microbatch."""
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        assert cp_group is not None, "GDP requires a context-parallel process group"
        chunkwise = self.config.linear_cp_mode == "chunkwise" and cp_group.size() > 1
        if chunkwise:
            if self.chunkwise_cp_backend is None:
                raise RuntimeError("GDP chunkwise CP backend was not initialized")
            d_inner = self.d_inner_local_tp
            nheads = self.nheads_local_tp
            ngroups = self.ngroups_local_tp
            cp_helper = None
        else:
            cp_helper = (
                self.cp.for_context_parallel_group(cp_group)
                if self.cp is not None
                else self._make_headwise_cp_helper(cp_group)
            )
            d_inner = cp_helper.d_inner_local_tpcp
            nheads = cp_helper.nheads_local_tpcp
            ngroups = cp_helper.ngroups_local_tpcp
        return _GDPRuntimeCP(
            group=cp_group,
            helper=cp_helper,
            chunkwise=chunkwise,
            d_inner=d_inner,
            nheads=nheads,
            ngroups=ngroups,
        )

    @cached_property
    def gdp_backend(self) -> str:
        """Resolve the training backend when first used, independently of inference."""
        return _select_gdp_backend(self.config)

    def shared_prefix_unsupported(self) -> list[str]:
        """The cuDNN backend, which is the default: the mixer gives its kernel no initial state.
        The config is read, not `gdp_backend`: that property resolves the kernels when it is
        first used. Batch-invariant mode: the batch-invariant mixer reads a pack by its
        boundaries only."""
        config = self.config
        return [
            reason
            for hit, reason in (
                (config.gdp_backend != "fla", "the cuDNN gated delta product backend"),
                (config.batch_invariant_mode, "batch-invariant mode"),
            )
            if hit
        ]

    def _call_with_aux_inputs(self, forward, hidden_states: torch.Tensor, aux_inputs: AuxInputs):
        """Map AuxInputs to the full or split GDP forward call.

        Both paths use the same packed sequence boundaries, including rank-local
        boundaries for chunkwise CP. Only the full forward supports inference.
        """
        return forward(
            hidden_states,
            inference_context=aux_inputs.inference_context,
            packed_seq_params=aux_inputs.packed_seq_params,
            packed_sequence_cp_metadata=aux_inputs.packed_sequence_cp_metadata,
        )

    def forward(
        self,
        hidden_states,
        inference_context=None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params=None,
        packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None,
    ):
        """Run GDP's recurrence followed by its output projection."""
        inference_context = deprecate_inference_params(inference_context, inference_params)
        if inference_context is not None:
            # The dynamic-batching branch below never reads the pack.
            require_flat(packed_seq_params, "GatedDeltaProduct inference")
        runtime_cp = self._resolve_runtime_cp(packed_seq_params)

        if runtime_cp.chunkwise and inference_context is not None:
            raise NotImplementedError(
                "GDP chunkwise context parallelism does not support inference."
            )

        _, batch_size, _ = hidden_states.shape

        conv_state, ssm_state = None, None
        if inference_context is not None:
            if inference_context.is_dynamic_batching():
                ok, reason = check_fla_sequence_packing_support()
                assert ok, reason
                assert (
                    runtime_cp.group.size() == 1
                ), "Context parallel is not supported for GDP dynamic inference"
                return self.ssm_dynamic_inference(hidden_states, inference_context)
            assert (
                inference_context.is_static_batching()
            ), "GDP inference must be either static or dynamic batching."
            assert not self.config.sequence_parallel
            assert packed_seq_params is None, (
                "GDP does not currently support packed sequences during inference. "
                "Packing is only wired through the training/prefill (chunk) path."
            )
            conv_state, ssm_state = self._get_states_from_cache(inference_context, batch_size)
            if inference_context.sequence_len_offset > 0:
                # The states are updated in place.
                return self._static_decode(hidden_states, conv_state, ssm_state)
            if not HAVE_FLA:
                raise ImportError("Static GDP prefill requires flash-linear-attention.")

        y = self._gdp_chunk_forward(
            hidden_states,
            conv_state=conv_state,
            ssm_state=ssm_state,
            packed_seq_params=packed_seq_params,
            packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            runtime_cp=runtime_cp,
            backend="fla" if inference_context is not None else None,
        )
        return self.out_proj(y)

    def _packed_metadata(
        self, packed_seq_params: PackedSeqParams | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return sequence indices and cumulative lengths for packed input."""
        if packed_seq_params is None:
            return None, None
        return packed_seq_params.seq_idx, get_cu_seqlens(packed_seq_params)

    def _make_uniform_cudnn_cu_seqlens(
        self, VKQ: torch.Tensor, runtime_cp: _GDPRuntimeCP
    ) -> torch.Tensor:
        """Build uniform sequence boundaries for an unpacked cuDNN input.

        Under chunkwise CP, ``sequence_length`` is the rank-local shard length, so these
        boundaries describe only this rank. The CP metadata determines which boundary
        sequence continues on adjacent ranks.
        """
        batch_size, sequence_length = VKQ.shape[:2]
        if runtime_cp.chunkwise and batch_size != 1:
            raise ValueError(
                "cuDNN GDP chunkwise CP requires a single flattened token stream; "
                f"got batch size {batch_size}"
            )
        return torch.arange(
            0,
            (batch_size + 1) * sequence_length,
            sequence_length,
            device=VKQ.device,
            dtype=torch.int32,
        )

    def _gdp_chunk_forward(
        self,
        hidden_states,
        conv_state=None,
        ssm_state=None,
        packed_seq_params=None,
        packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None,
        runtime_cp: _GDPRuntimeCP | None = None,
        backend: str | None = None,
    ):
        """Chunked-kernel forward, shared by training and static-batching prefill: input
        projection, causal conv, QKV preparation, and the chunked gated delta product
        kernel, with optional in_proj/QKV recompute and fine-grained activation
        offloading of the causal conv input.

        Prefill passes conv_state and ssm_state so the trailing conv window and the final
        recurrent state are cached for the decode steps. Static prefill explicitly uses
        FLA; training resolves the configured backend.
        """
        # A mixer whose model no producer checked is checked on its first shared-prefix batch,
        # before the backend is resolved.
        ensure_shared_prefix_support(self, packed_seq_params)
        if runtime_cp is None:
            runtime_cp = self._resolve_runtime_cp(packed_seq_params)
        if self.config.batch_invariant_mode:
            # The batch-invariant mixer reads a pack by its boundaries only. The mode is read on
            # every call, also after the support check passed.
            require_flat(packed_seq_params, "GatedDeltaProduct in batch-invariant mode")
            return batch_invariant_mixer.chunk_forward(
                self, hidden_states, conv_state, ssm_state, packed_seq_params, runtime_cp=runtime_cp
            )

        backend = self.gdp_backend if backend is None else backend
        if packed_seq_params is not None:
            # ``hidden_states`` is [seq_len, batch, dim]; THD requires batch=1.
            _, batch_size, _ = hidden_states.shape
            assert batch_size == 1, "Packed sequences require batch=1 (THD/varlen format)."
        forks = None
        if packed_seq_params is not None and packed_seq_params.seq_prefix is not None:
            if runtime_cp.chunkwise or conv_state is not None:
                raise NotImplementedError(
                    "shared-prefix GDP does not support chunkwise context parallelism or a "
                    "convolution state"
                )
            if capturing_cuda_graph():
                raise NotImplementedError("shared-prefix GDP does not support CUDA graphs")
            forks = get_shared_prefix_plan(packed_seq_params, device=hidden_states.device).forks

        if self.recompute_in_proj:
            # Checkpoint the input projection and its preprocessing, discard the z, VKQ,
            # and ba outputs after the forward pass, and recompute them in the backward
            # pass to save memory. Only the (much smaller) hidden_states input is kept.
            #
            # Quantized replay is safe for the same reason as in MLASelfAttention:
            # CheckpointWithoutOutput records the forward recipe and amax state and
            # replays under the recorded fp8_autocast, and the only quantized op inside
            # _in_proj_preprocess is in_proj itself. Everything downstream of it (causal
            # conv, gated delta product kernel) runs unquantized.
            quantization = self.config.fp8 or self.config.fp4
            in_proj_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            # ``packed_seq_params`` is bound rather than passed through ``checkpoint`` so
            # that only tensors reach ``ctx.save_for_backward``.
            z, VKQ, ba = in_proj_checkpoint.checkpoint(
                partial(
                    self._in_proj_preprocess,
                    packed_seq_params=packed_seq_params,
                    runtime_cp=runtime_cp,
                ),
                hidden_states,
            )
        else:
            z, VKQ, ba = self._in_proj_preprocess(
                hidden_states, packed_seq_params=packed_seq_params, runtime_cp=runtime_cp
            )

        conv_seq_idx, kernel_cu_seqlens = self._packed_metadata(packed_seq_params)
        preceding_rank_start = 0
        following_rank_stop = runtime_cp.group.size()
        if runtime_cp.chunkwise:
            chunkwise_packed_metadata = self._chunkwise_packed_metadata(
                packed_seq_params, VKQ.shape[1], packed_sequence_cp_metadata
            )
            if chunkwise_packed_metadata is not None:
                kernel_cu_seqlens = chunkwise_packed_metadata.local_cu_seqlens
                preceding_rank_start = chunkwise_packed_metadata.preceding_rank_start
                following_rank_stop = chunkwise_packed_metadata.following_rank_stop
        if backend == "cudnn" and kernel_cu_seqlens is None:
            kernel_cu_seqlens = self._make_uniform_cudnn_cu_seqlens(VKQ, runtime_cp)

        # The offload group captures the tensors saved for backward inside the causal
        # conv and QKV preparation: the checkpoint's saved input VKQ when QKV recompute
        # is enabled, or the conv/QKV-prep internal saves otherwise.
        qkv_manager = off_interface(self.offload_gdp_qkv, VKQ, "gdp_qkv")
        with qkv_manager as VKQ:
            if self.recompute_qkv:
                # Checkpoint the causal conv and QKV preparation, discard the
                # query/key/value outputs after the forward pass, and recompute them
                # in the backward pass to save memory.
                qkv_checkpoint = tensor_parallel.CheckpointWithoutOutput()
                query, key, value = qkv_checkpoint.checkpoint(
                    partial(
                        self._prepare_qkv,
                        conv_state=conv_state,
                        seq_idx=conv_seq_idx,
                        l2_norm_in_kernel=backend == "cudnn",
                        backend=backend,
                        runtime_cp=runtime_cp,
                        forks=forks,
                    ),
                    VKQ,
                )
            else:
                # _prepare_qkv also seeds conv_state during prefill
                query, key, value = self._prepare_qkv(
                    VKQ,
                    conv_state=conv_state,
                    seq_idx=conv_seq_idx,
                    l2_norm_in_kernel=backend == "cudnn",
                    backend=backend,
                    runtime_cp=runtime_cp,
                    forks=forks,
                )

        beta, g = self._compute_gating(ba, backend=backend, runtime_cp=runtime_cp)

        core_attn_out, last_recurrent_state = self._run_gdp_kernel(
            query,
            key,
            value,
            g,
            beta,
            VKQ,
            output_final_state=(ssm_state is not None),
            cu_seqlens=kernel_cu_seqlens,
            preceding_rank_start=preceding_rank_start,
            following_rank_stop=following_rank_stop,
            runtime_cp=runtime_cp,
            backend=backend,
            forks=forks,
        )

        if ssm_state is not None:
            ssm_state.copy_(last_recurrent_state)

        if self.recompute_qkv:
            qkv_checkpoint.discard_output_and_register_recompute(core_attn_out)

        y = self._postprocess(
            core_attn_out, z, packed_seq_params=packed_seq_params, runtime_cp=runtime_cp
        )

        # Commit the offload group downstream of core_attn_out: the commit node's
        # backward, which waits on the reload event, then runs before the recompute
        # hook on core_attn_out unpacks the saved conv input.
        y = qkv_manager.group_offload(y, forced_released_tensors=[])

        if self.recompute_in_proj:
            # Hook on the mixer output so the recompute runs at the very start of this
            # mixer's backward: z is needed by the output norm, and VKQ is needed by the
            # causal conv backward or by the QKV recompute hook on core_attn_out, all of
            # which come later in the backward pass.
            in_proj_checkpoint.discard_output_and_register_recompute(y)

        return y

    def _run_gdp_kernel(
        self,
        query,
        key,
        value,
        g,
        beta,
        VKQ,
        output_final_state,
        cu_seqlens=None,
        preceding_rank_start=0,
        following_rank_stop=None,
        backend: str | None = None,
        *,
        runtime_cp: _GDPRuntimeCP,
        forks: SharedPrefixForks | None = None,
    ):
        """Run the selected chunked gated delta product kernel and return
        (core_attn_out, final_state).

        cuDNN FE consumes Q [T, H, K] and token-major K/V [T, R, H, D],
        and applies the query/key L2 norm itself. Its output is restored to ``(b, l, h, p)``
        here. FLA uses the batched layout and receives query/key tensors already
        normalized by ``_prepare_qkv``. Unpacked FLA leaves ``cu_seqlens`` unset."""
        backend = self.gdp_backend if backend is None else backend
        if runtime_cp.chunkwise:
            assert self.chunkwise_cp_backend is not None
            core_attn_out = gdp_chunkwise_context_parallel(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                cu_seqlens=cu_seqlens,
                num_householder=self.num_householder,
                scale=self.d_state**-0.5,
                cp_group=runtime_cp.group,
                backend=self.chunkwise_cp_backend,
                preceding_rank_start=preceding_rank_start,
                following_rank_stop=following_rank_stop,
            )
            final_state = None
        elif backend == "cudnn":
            core_attn_out, final_state, _, _, _ = torch.ops.cudnn.gated_delta_product_fwd(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                num_householder=self.num_householder,
                cu_seqlens=cu_seqlens,
                scale=self.d_state**-0.5,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=True,
                checkpoint_every_n_tokens=self.config.gdp_checkpoint_every_n_tokens,
                checkpoint_dtype=torch.float32,
                plan_name="gdp_frost",
            )
        else:
            core_attn_out, final_state = chunk_gated_delta_product(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                num_householder=self.num_householder,
                initial_state=(
                    _shared_prefix_states(
                        chunk_gated_delta_product, query, key, value, g, beta, cu_seqlens, forks
                    )
                    if forks is not None and forks.by_head
                    else None
                ),
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=False,
                cu_seqlens=cu_seqlens,
            )
        if backend == "cudnn":
            core_attn_out = rearrange(core_attn_out, "(b l) h p -> b l h p", b=VKQ.shape[0])
        return core_attn_out, final_state

    def _chunkwise_packed_metadata(
        self,
        packed_seq_params: PackedSeqParams | None,
        local_sequence_length: int,
        metadata: PackedSequenceCPMetadata | None,
    ) -> PackedSequenceCPMetadata | None:
        """Validate and return cached rank-local packed-sequence metadata."""
        if packed_seq_params is None:
            return None

        if packed_seq_params.seq_idx is None:
            raise ValueError("Packed GDP chunkwise CP requires packed_seq_params.seq_idx")
        if metadata is None:
            raise ValueError(
                "Packed GDP chunkwise CP requires cached PackedSequenceCPMetadata from "
                "HybridStack"
            )
        expected_shape = (1, local_sequence_length)
        if metadata.local_seq_idx.shape != expected_shape:
            raise ValueError(
                "Packed sequence CP metadata has local_seq_idx shape "
                f"{tuple(metadata.local_seq_idx.shape)}, expected {expected_shape}"
            )

        return metadata

    def _in_proj_preprocess(
        self, hidden_states, packed_seq_params=None, *, runtime_cp: _GDPRuntimeCP
    ):
        """Run the input projection, gather its output across CP ranks, switch to
        (b, l, d) layout, and split it into the z, VKQ, and ba groups.

        Kept as a single function so that it can be checkpointed as one unit: the in_proj
        output and the intermediate CP-gathered/transposed copies of it are then freed
        inside the checkpoint, leaving only hidden_states saved for the backward pass.
        """

        zVKQba, _ = self.in_proj(hidden_states)

        if not runtime_cp.chunkwise:
            assert runtime_cp.helper is not None
            if packed_seq_params is not None and packed_seq_params.seq_prefix is not None:
                # Before the layout conversion, which is defined only for slots that the zigzag
                # layout can cut. The projection output holds every row of this
                # context-parallel rank, also under sequence parallelism.
                cp_size = runtime_cp.group.size()
                check_shared_prefix_rows(
                    get_shared_prefix_plan(packed_seq_params, device=zVKQba.device),
                    zVKQba.shape[0] * cp_size,
                    cp_size,
                    consumer="the gated delta product mixer",
                )
            zVKQba = runtime_cp.helper.pre_conv_ssm(zVKQba, packed_seq_params=packed_seq_params)

        return self._preprocess(zVKQba, runtime_cp=runtime_cp)

    def _preprocess(self, zVKQba, *, runtime_cp: _GDPRuntimeCP):
        """Switch the (l, b, proj_dim) input projection to the batch-first layout the
        causal conv and the kernels expect, and split it into the z, VKQ, and ba groups.
        """

        zVKQba = rearrange(zVKQba, "l b d -> b l d").contiguous()

        return torch.split(
            zVKQba,
            [
                runtime_cp.d_inner,
                runtime_cp.d_inner * self.num_householder
                + (self.num_householder + 1) * runtime_cp.ngroups * self.d_state,
                runtime_cp.nheads * (self.num_householder + 1),
            ],
            dim=-1,
        )

    def _prepare_qkv(
        self,
        x,
        conv_state=None,
        seq_idx=None,
        l2_norm_in_kernel=False,
        backend: str | None = None,
        *,
        runtime_cp: _GDPRuntimeCP,
        forks: SharedPrefixForks | None = None,
    ):
        """Run the causal conv on the VKQ slice and split/reshape it into query, key,
        and value.

        x: (b, l, d). Keep the transposes to the conv layout inside this function so that
        the checkpointed subgraph takes the (b, l, d) slice as input and hands back a
        gradient that is already contiguous in (b, l, d) for the split backward's concat.

        Dynamic batching does not come through here: decode runs ``_decode_conv`` and
        prefill runs ``_prefill_conv``, each followed by a fused kernel
        (``gdp_decode_prepare`` / ``gdp_prefill_prepare``) that produces the same query,
        key, and value -- plus the ``_compute_gating`` outputs -- in one launch.

        ``l2_norm_in_kernel`` leaves the query/key L2 norm to the caller's kernel, which
        every caller whose kernel normalizes internally must set, such as the cuDNN
        path (``use_qk_l2norm_in_kernel``).

        Static-batching prefill explicitly requests the FLA layout, independently of
        the training backend.
        """
        backend = self.gdp_backend if backend is None else backend
        if runtime_cp.chunkwise:
            assert (
                conv_state is None
            ), "GDP chunkwise context parallelism does not support inference."
            x = causal_conv1d_cp(
                x=x,
                weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                bias=self.conv1d.bias,
                activation=self.activation,
                cp_group=runtime_cp.group,
                global_seq_idx=seq_idx,
            )
        else:
            assert runtime_cp.helper is not None
            # ``causal_conv1d_fn`` expects a ``[B, D, L]`` tensor in channels-last memory,
            # which is also what it requires when ``seq_idx`` is set. ``x`` is a view into
            # the channels-last ``zVKQba``, so the transpose alone already gives
            # stride(1) == 1 and no copy is needed on either path.
            x = rearrange(x, "b l d -> b d l")
            if conv_state is not None:
                # Static-batching prefill: seed the conv state from the prompt's tail.
                # If we just take x[:, :, -self.d_conv :], it errors if seqlen < d_conv.
                # Instead F.pad pads with zeros if seqlen < d_conv, and truncates otherwise.
                conv_state.copy_(F.pad(x, (self.d_conv - x.shape[-1], 0)))  # state (B D W)
            if causal_conv1d_fn is None:
                seqlen = x.size(2)
                x = self.act(runtime_cp.helper.conv1d(x)[..., :seqlen])
            else:
                # causal_conv1d uses seq_idx to reset the convolution boundaries
                conv = partial(
                    causal_conv1d_fn,
                    weight=rearrange(runtime_cp.helper.get_conv1d_weight(), "d 1 w -> d w"),
                    bias=runtime_cp.helper.get_conv1d_bias(),
                    activation=self.activation,
                )
                inputs, x = x, conv(x=x, seq_idx=seq_idx)
                if forks is not None and forks.by_head:
                    x = causal_conv1d_shared_prefix(
                        conv, self.d_conv, inputs[0].T, x[0].T, forks.by_head
                    ).T[None]
            x = rearrange(x, "b d l ->  b l d")

        value, key, query = torch.split(
            x,
            [
                runtime_cp.d_inner * self.num_householder,
                runtime_cp.ngroups * self.d_state * self.num_householder,
                runtime_cp.ngroups * self.d_state,
            ],
            dim=-1,
        )

        if backend == "cudnn":
            # FE keeps token and reflection strides separate, so the fused V/K
            # slices remain views. Expand Q/K groups before flattening batch/sequence.
            value = rearrange(
                value, "b l (m h p) -> (b l) m h p", m=self.num_householder, p=self.headdim
            )
            key = rearrange(key, "b l (m g n) -> b l m g n", m=self.num_householder, n=self.d_state)
            query = rearrange(query, "b l (g n) -> b l g n", n=self.d_state)
        else:
            value = rearrange(
                value, "b l (m h p) -> b (l m) h p", m=self.num_householder, p=self.headdim
            ).contiguous()
            key = rearrange(
                key, "b l (m g n) -> b (l m) g n", m=self.num_householder, n=self.d_state
            ).contiguous()
            query = rearrange(query, "b l (g n) -> b l g n", n=self.d_state).contiguous()

        if not l2_norm_in_kernel:
            # Apply the L2 norm here so that it falls inside the QKV recompute boundary.
            query = l2_norm(query)
            key = l2_norm(key)

        if runtime_cp.nheads // runtime_cp.ngroups > 1:
            query = query.repeat_interleave(runtime_cp.nheads // runtime_cp.ngroups, dim=-2)
            key = key.repeat_interleave(runtime_cp.nheads // runtime_cp.ngroups, dim=-2)

        if backend == "cudnn":
            key = rearrange(key, "b l m g n -> (b l) m g n")
            query = rearrange(query, "b l g n -> (b l) g n")

        return query, key, value

    def _decode_conv(self, x, conv_state, conv_state_indices, intermediate_conv_state=None):
        """Step the cached short conv over this step's tokens per request, in place.

        Indexed conv update: reads/writes the per-request conv state rows selected by
        ``conv_state_indices``. Unlike ``causal_conv1d_fn``, the Triton
        ``causal_conv1d_update`` takes ``x`` as (batch, seq_len, dim) -- a 2-D
        (batch, dim) input is unsqueezed at dim 1 -- so decode keeps the (b, l, d)
        layout rather than transposing to [B, D, L]. Here l is 1 plus the number of
        speculative draft tokens, and the kernel walks them in one launch.

        ``intermediate_conv_state`` is the speculative-decoding snapshot buffer: the
        kernel writes the conv state after each of those tokens so that verification
        can roll back to an accepted prefix.
        """
        assert self.cp is not None
        return causal_conv1d_update(
            x,
            conv_state,
            rearrange(self.cp.get_conv1d_weight(), "d 1 w -> d w"),
            self.cp.get_conv1d_bias(),
            self.activation,
            conv_state_indices=conv_state_indices,
            intermediate_conv_states=intermediate_conv_state,
        )

    def _prefill_conv(self, x, cu_seqlens, seq_idx, seq_start, initial_states):
        """Run the short conv over a dynamic-batching prefill step's packed requests.

        Forked varlen conv: it reads the precomputed per-token request ids
        (``seq_idx``) and start offsets (``seq_start``) rather than deriving them,
        which is what makes the step replayable from a CUDA graph. Stays in the
        (b, l, d) layout like ``_decode_conv``: the kernel takes a packed ``(T, d)``
        sequence, so squeeze the batch dim rather than transposing to [B, D, L].
        ``initial_states`` carries each request's left boundary: zeros for a fresh
        prefill, the previous chunk's tail under chunked prefill.
        """
        assert self.cp is not None
        return causal_conv1d_varlen_fn(
            x=x.squeeze(0).contiguous(),
            weight=rearrange(self.cp.get_conv1d_weight(), "d 1 w -> d w"),
            bias=self.cp.get_conv1d_bias(),
            cu_seqlens=cu_seqlens,
            initial_states=initial_states,
            activation=self.activation,
            precomputed_seq_idx=seq_idx,
            precomputed_seq_start=seq_start,
        ).unsqueeze(0)

    def _clamp_g(self, g: torch.Tensor) -> torch.Tensor:
        """Optionally bound per-token log decay before any kernel prefix sums."""
        if self.config.gdp_g_clamp_value is None:
            return g
        return g.clamp_min(-self.config.gdp_g_clamp_value)

    def _compute_gating(
        self, ba: torch.Tensor, backend: str | None = None, *, runtime_cp: _GDPRuntimeCP
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the beta and g gating tensors from the ba slice."""
        backend = self.gdp_backend if backend is None else backend
        b, a = torch.split(
            ba, [runtime_cp.nheads * self.num_householder, runtime_cp.nheads], dim=-1
        )

        b, a = b.contiguous(), a.contiguous()
        # Save FP32 sigmoid values for backward, retaining the kernel's input dtype.
        beta = b.float().sigmoid().to(b.dtype)

        # If the model is loaded in fp16, without the .float() here, A might be -inf
        if runtime_cp.chunkwise:
            A_log = self.A_log
            dt_bias = self.dt_bias
        else:
            assert runtime_cp.helper is not None
            A_log = runtime_cp.helper.get_A_log()
            dt_bias = runtime_cp.helper.get_dt_bias()
        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

        # Clamp out of place, so the caller's g and the zero-decay Householder copies
        # stay unchanged.
        g = self._clamp_g(g)

        if backend == "cudnn":
            beta = rearrange(beta, "b l (m h) -> (b l) m h", m=self.num_householder)
            g = rearrange(g, "b l h -> (b l) h")
        else:
            beta = rearrange(beta, "b l (m h) -> b (l m) h", m=self.num_householder).contiguous()

        return beta, g

    def _postprocess(self, core_attn_out, z, packed_seq_params=None, *, runtime_cp: _GDPRuntimeCP):
        """Switch back to (l, b, d) layout, scatter across CP ranks, and apply the
        gated output norm."""
        y = rearrange(core_attn_out, "b l h p -> l b (h p)").contiguous()
        if not runtime_cp.chunkwise:
            assert runtime_cp.helper is not None
            y = runtime_cp.helper.post_conv_ssm(y, packed_seq_params=packed_seq_params)
        if self.rmsnorm:
            z = rearrange(z, "b l d -> l b d")
            # CP1 and chunkwise CP leave z in projection storage. At batch size one,
            # the gated norm's flattening preserves this unit-column-stride view,
            # so in_proj recompute can discard and restore the norm's saved gate.
            # Headwise CP and larger batches keep their existing materialization.
            keep_gate_view = (
                self.recompute_in_proj
                and (runtime_cp.group.size() == 1 or runtime_cp.chunkwise)
                and z.shape[1] == 1
            )
            if not keep_gate_view:
                z = z.contiguous()
            if not runtime_cp.chunkwise:
                assert runtime_cp.helper is not None
                z = runtime_cp.helper.post_conv_ssm(z, packed_seq_params=packed_seq_params)
            y = self.norm(y, z)
        return y

    # ==================================================================
    # Static / eager inference
    #
    # ``_static_decode`` implements legacy static-batching decode. It is
    # deliberately kept separate from the dynamic inference hooks below so that
    # static-batching bookkeeping does not pollute the interface defined by
    # ``SSMDynamicInferenceMixin``. Static-batching prefill instead shares
    # ``_gdp_chunk_forward`` with training, seeding the conv/SSM state when the
    # caches are present. Mirrors ``MambaMixer._static_decode``.
    # ==================================================================
    def _static_decode(
        self, hidden_states: torch.Tensor, conv_state: torch.Tensor, ssm_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-token static-batching decode step (updates state in place)."""
        assert hidden_states.shape[0] == 1, "Only support decoding with 1 token at a time for now"
        assert (
            self.cp is not None and self.cp.cp_size == 1
        ), "Context parallel not supported for GDP inference decode"

        # (1, b, d_model) -> (1, b, proj_dim)
        zVKQba, _ = self.in_proj(hidden_states)

        # The decode kernels are batch-first: (1, b, proj_dim) -> (b, 1, proj_dim).
        # Static batching has no slot remapping, so batch_indices is None.
        y = self.ssm_decode(
            zVKQba.transpose(0, 1), conv_state=conv_state, ssm_state=ssm_state, batch_indices=None
        )

        # (b, 1, d_inner) -> (1, b, d_inner), which is what out_proj expects.
        return self.out_proj(y.transpose(0, 1))

    # ------------------------------------------------------------------
    # Dynamic-batching inference.
    #
    # These are the two hooks required by ``SSMDynamicInferenceMixin``; the
    # mixin owns the surrounding decode/prefill partitioning and merge. They run
    # the Gated Delta Product kernels instead of the Mamba2 scan. The
    # per-request recurrent state (short-conv state + matrix-valued SSM state)
    # is read/written through the slot-indexed caches owned by
    # ``DynamicInferenceContext``.
    #
    # Both hooks are CUDA-graph capturable. They run the forked Triton kernels
    # under `megatron/core/ssm/ops/gdp` (plus the forked conv kernels in
    # `ops/common`), which take precomputed metadata instead of deriving it with
    # a device-to-host sync, and which treat a `-1` entry in `batch_indices` as
    # a padding request: zero output, no state access. A graph captured at a
    # rounded-up batch shape therefore replays correctly for any smaller real
    # batch, for decode-only and mixed steps alike.
    #
    # Remaining unsupported: context parallelism (cp_size > 1). The reshapes
    # mirror the static ``forward`` math with batch/seq repurposed for the
    # packed dynamic layout.
    # ------------------------------------------------------------------
    def ssm_decode(
        self,
        zVKQba: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        batch_indices: Optional[torch.Tensor] = None,
        intermediate_conv_state: Optional[torch.Tensor] = None,
        intermediate_ssm_state: Optional[torch.Tensor] = None,
        replay_context: Optional[DynamicInferenceContext] = None,
    ) -> torch.Tensor:
        """Decode step of ``seq_len`` tokens per request. ``zVKQba`` is ``[n,
        seq_len, proj_dim]``; returns ``[n, seq_len, d_inner]``. ``seq_len`` is
        1 plus the number of speculative draft tokens. The conv and SSM states
        are read/written in place at the slots named by ``batch_indices``
        (``-1`` marks padding slots, whose outputs are zeroed);
        ``batch_indices=None`` means static batching, where the caches are
        already in request order.

        Under speculative decoding the two ``intermediate_*`` buffers receive
        the conv and SSM state after each draft token, so that verification can
        roll each request's recurrence back to its accepted prefix. Both come
        from the inference context and are slot-indexed like the caches they
        shadow; they are passed as a pair or not at all. ``replay_context`` must
        be None: ReplaySSM supports only Mamba-2 mixers.

        Every op here is CUDA-graph safe: no host synchronization, no
        data-dependent shapes, and the state caches are addressed by device-side
        indices rather than gathered and scattered."""
        if self.config.batch_invariant_mode:
            return batch_invariant_mixer.decode(
                self,
                zVKQba,
                conv_state,
                ssm_state,
                batch_indices,
                intermediate_conv_state,
                intermediate_ssm_state,
            )

        assert (intermediate_conv_state is None) == (intermediate_ssm_state is None), (
            "the speculative-decoding conv and SSM snapshot buffers must be passed together; "
            "a rollback needs both halves of the recurrent state"
        )
        assert replay_context is None, "ReplaySSM supports only Mamba-2 mixers."
        assert self.cp is not None, "Headwise geometry is required for GDP inference"

        # Keep the sequence dimension so the shared helpers apply: their (b, l, ...)
        # reshapes give exactly the layouts the fla recurrent kernel wants here, i.e.
        # "b (l m) h p" is "n (s m) h p". ``_preprocess`` takes the sequence-first
        # layout that in_proj produces, so hand it back the (seq_len, n, proj_dim)
        # view.
        runtime_cp = self._resolve_runtime_cp(None)
        z, VKQ, ba = self._preprocess(zVKQba.transpose(0, 1), runtime_cp=runtime_cp)

        # Decode runs the forked Triton `causal_conv1d_update` (not the pip
        # `causal_conv1d` used by the training path): it treats a `-1` index as
        # padding, zeroing that row's output without touching the cache, which is
        # what makes a replayed CUDA graph with a partially filled batch match an
        # eager run. `batch_indices=None` is static batching, where the cache is
        # already in request order.
        x_conv = self._decode_conv(VKQ, conv_state, batch_indices, intermediate_conv_state)

        # Everything between the conv and the recurrence is one kernel: the
        # value/key/query split, the GQA expansion, the householder interleave
        # (query on the last copy, decay on the first, matching static decode),
        # and the beta/g gating. Each of those is a separate elementwise or copy
        # kernel in PyTorch, and at one token per request their launch overhead
        # outweighs the work they do.
        query, key, value, beta, g = gdp_decode_prepare(
            x_conv,
            ba,
            A_log=self.cp.get_A_log(),
            dt_bias=self.cp.get_dt_bias(),
            num_householder=self.num_householder,
            num_heads=self.nheads_local_cp,
            num_groups=self.ngroups_local_cp,
            head_dim=self.headdim,
            state_dim=self.d_state,
        )
        # Match training/prefill. Zero-decay Householder copies remain zero.
        g = self._clamp_g(g)

        # Forked recurrent kernel: reads and writes `ssm_state` in place at the
        # slots named by `batch_indices`, so there is no gather of the initial
        # state and no scatter of the final state. Padding slots (-1) produce
        # zero output and leave the cache untouched. `batch_indices=None` maps
        # batch position `i` to slot `i`, which is the static-batching layout.
        # `ssm_state` is updated in place, so the returned final state is that
        # same tensor and is discarded here.
        #
        # The Householder copies are folded into the sequence dimension, so the
        # kernel takes `num_householder` steps per draft token; it snapshots the
        # state into `intermediate_ssm_state` on the last of each group, which
        # is the per-draft-token state a rollback restores.
        core_attn_out, _ = fused_recurrent_gated_delta_rule_update(
            query,
            key,
            value,
            state=ssm_state,
            g=g,
            beta=beta,
            state_indices=batch_indices,
            use_qk_l2norm_in_kernel=True,
            intermediate_states=intermediate_ssm_state,
            steps_per_token=self.num_householder,
            compact_output=True,
        )
        # The recurrent kernel stores just the final Householder result per token,
        # directly in the contiguous [request, token, head, dim] decode layout.

        # No scatter: the kernel above already wrote each request's final state into
        # its cache slot in place.
        #
        # Decode has no CP exchange. Keep speculative output batch-first so the
        # shared dynamic path can flatten it without copying a transposed result.
        if zVKQba.shape[1] > 1:
            y = rearrange(core_attn_out, "n t h d -> n t (h d)")
            return self.norm(y, z.contiguous()) if self.rmsnorm else y

        # ``_postprocess`` returns sequence-first; the transpose is free at l == 1.
        return self._postprocess(core_attn_out, z, runtime_cp=runtime_cp).transpose(0, 1)

    def ssm_prefill(
        self,
        zVKQba: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        context: DynamicInferenceContext,
    ) -> torch.Tensor:
        """Variable-length prefill over all prefill requests in one varlen call.
        ``zVKQba`` is ``[l, 1, proj_dim]``; returns ``[l, 1, d_inner]``.

        Each request enters carrying whatever conv/SSM state its cache slot
        holds and leaves having written the slot back, which is the whole of
        the chunked-prefill contract: ``cu_seqlens`` describes only the slice of
        the prompt scheduled this step, and the state cache is the only thing
        that carries across steps. A fresh request's slot was zeroed at
        allocation, so the same code path serves first and continuation chunks.

        The whole step is CUDA-graph capturable: it runs on the in-tree kernels,
        which take precomputed chunk descriptors and per-token conv metadata and
        so need neither a host synchronization nor a data-dependent shape.
        Padding requests are zero-length sequences with a `-1` state slot; they
        produce zero output and touch no state."""
        if self.config.batch_invariant_mode:
            return batch_invariant_mixer.packed_prefill(
                self, zVKQba, conv_state, ssm_state, context
            )

        assert self.cp is not None, "Headwise geometry is required for GDP inference"
        metadata = context.mamba_metadata
        cu_seqlens = metadata.cu_seqlens
        batch_indices = metadata.batch_indices_prefill

        # Per-layer intermediate extraction buffers. Present only when prefix caching is enabled.
        intermediate_ssm_out = None
        intermediate_conv_out = None
        if metadata.intermediate_ssm_out is not None:
            gdp_layer_idx = context.layer_map[self.layer_number - self.pp_layer_offset - 1]
            intermediate_ssm_out = metadata.intermediate_ssm_out[gdp_layer_idx]
            intermediate_conv_out = metadata.intermediate_conv_out[gdp_layer_idx]

        # The batch-invariant path above captures its complete cache directly;
        # this extraction indexes the native GDP chunk-state layout.
        extract_intermediates = (
            intermediate_ssm_out is not None and metadata.gdp_intermediate_chunk_indices is not None
        )

        runtime_cp = self._resolve_runtime_cp(None)
        z, VKQ, ba = self._preprocess(zVKQba, runtime_cp=runtime_cp)

        # Read the incoming conv history BEFORE overwriting the cache rows below.
        # On a continuation chunk these are the tail tokens of the previous chunk;
        # on a first chunk the slot is zeroed, which is the correct left boundary.
        # Reading after the write would feed a request its own freshly-computed
        # state and corrupt the convolution.
        #
        # A `-1` padding row indexes the last cache slot rather than erroring. The
        # gathered values are never used: a padding request is zero-length, so the
        # carry below reproduces the state it read, `tensor_masked_update` skips the
        # `-1` rows on the write back, and the forked kernels emit zeros for them.
        previous_conv_states = conv_state[batch_indices]
        initial_conv_states = previous_conv_states[:, :, 1:]

        # Fold this step's slice into each request's conv state, before the conv
        # consumes the inputs, and write the result into the prefill cache rows.
        # Done here rather than via _prepare_qkv's conv_state argument, which
        # seeds a single static-batching window with F.pad instead of one row per
        # request. `cu_seqlens` describes only the slice scheduled this step, so a
        # request whose slice is shorter than d_conv keeps the columns it arrived
        # with; see `causal_conv1d_varlen_carry_states` for the column-by-column
        # rule.
        conv_varlen_states = causal_conv1d_varlen_carry_states(
            VKQ.squeeze(0), cu_seqlens, previous_conv_states
        )
        tensor_masked_update(conv_state, batch_indices, conv_varlen_states)

        # The conv snapshot is a window of the pre-convolution inputs, so hold on
        # to them before the convolution consumes them.
        VKQ_pre_conv = VKQ if extract_intermediates else None

        # The precomputed conv metadata makes the forked varlen conv replayable from a
        # graph.
        x_conv = self._prefill_conv(
            VKQ,
            cu_seqlens=cu_seqlens,
            seq_idx=metadata.conv_seq_idx,
            seq_start=metadata.conv_seq_start,
            initial_states=initial_conv_states,
        )

        # Everything between the conv and the chunked recurrence is one kernel: the
        # value/key/query split, the Householder interleave of value/key, the GQA
        # expansion and the beta/g gating -- otherwise ~14 copy and elementwise kernels,
        # three of them strided copies of most of the post-conv tensor. It produces
        # bitwise the tensors `_prepare_qkv` (L2 norm left to the kernel) and
        # `_compute_gating` would with backend="fla", independently of the training
        # backend.
        query, key, value, beta, g = gdp_prefill_prepare(
            x_conv,
            ba,
            A_log=self.cp.get_A_log(),
            dt_bias=self.cp.get_dt_bias(),
            num_householder=self.num_householder,
            num_heads=self.nheads_local_cp,
            num_groups=self.ngroups_local_cp,
            head_dim=self.headdim,
            state_dim=self.d_state,
        )
        # Match training/decode. Zero-decay Householder copies remain zero.
        g = self._clamp_g(g)

        # batch = 1 packed sequence of length T; householder folded into seq. The shapes
        # and the GQA expansion come from gdp_prefill_prepare above, which emits exactly
        # the layout this kernel wants. The query/key L2 norm is left to the kernel
        # (use_qk_l2norm_in_kernel below), so it is applied exactly once. This
        # calls the in-tree fork rather than _run_gdp_kernel because dynamic batching is
        # forward-only, and the fork resumes each request's recurrence from its cached
        # state and writes the final state straight back into the cache at
        # `batch_indices` (skipping -1 padding slots), so no scatter follows.
        # `initial_state` is passed unconditionally -- it selects a `tl.constexpr`
        # branch in the state kernel, so making it depend on the batch content would
        # respecialize the kernel underneath a captured graph.
        initial_ssm_state = ssm_state[batch_indices]

        chunk_scan_result = chunk_gated_delta_product_varlen(
            query,
            key,
            value,
            g=g,
            beta=beta,
            num_householder=self.num_householder,
            cu_seqlens=cu_seqlens,
            chunk_indices=metadata.gdp_chunk_indices,
            chunk_indices_dp=metadata.gdp_chunk_indices_dp,
            chunk_offsets=metadata.gdp_chunk_offsets,
            state=ssm_state,
            state_indices=batch_indices,
            initial_state=initial_ssm_state,
            use_qk_l2norm_in_kernel=True,
            return_chunk_states=extract_intermediates,
        )
        if extract_intermediates:
            core_attn_out, _, chunk_states = chunk_scan_result
        else:
            core_attn_out, _ = chunk_scan_result

        if extract_intermediates:
            # Fused gather+conditional-scatter, the same kernels MambaMixer uses:
            # row `gdp_intermediate_chunk_indices[i]` of the per-chunk states into
            # `intermediate_ssm_out[i]`, and a length-d_conv window ending at
            # `intermediate_abs_positions[i]` into `intermediate_conv_out[i]`,
            # both only for i < real_count.
            scatter_intermediate_ssm(
                chunk_states,
                metadata.gdp_intermediate_chunk_indices,
                metadata.intermediate_real_count,
                intermediate_ssm_out,
            )
            scatter_intermediate_conv(
                VKQ_pre_conv,
                metadata.intermediate_abs_positions,
                metadata.intermediate_real_count,
                intermediate_conv_out,
                d_conv=intermediate_conv_out.shape[-1],
            )

        # post_conv_ssm inside _postprocess is a no-op here: dynamic inference asserts
        # cp_size == 1.
        return self._postprocess(core_attn_out, z, runtime_cp=runtime_cp)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        """
        allocate inference cache
        """
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.conv1d.weight.shape[0], self.d_conv, device=device, dtype=conv_dtype
        )
        if self.config.batch_invariant_mode:
            ssm_state = torch.zeros(
                batch_size,
                GDPCache.storage_size(
                    self.nheads_local_tp,
                    self.d_state,
                    self.headdim,
                    self.config.gdp_batch_invariant_block_size,
                ),
                device=device,
                dtype=torch.float32,
            )
            return conv_state, ssm_state
        ssm_dtype = self.in_proj.weight.dtype if dtype is None else dtype
        # ssm_dtype = torch.float32
        ssm_state = torch.zeros(
            batch_size,
            self.nheads_local_tp,
            self.d_state,
            self.headdim,
            device=device,
            dtype=ssm_dtype,
        )
        return conv_state, ssm_state

    def mamba_state_shapes_per_request(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Returns the Mamba conv and SSM state shapes per request."""
        conv_states_shape = (self.conv1d.weight.shape[0], self.d_conv)
        if self.config.batch_invariant_mode:
            return conv_states_shape, (
                GDPCache.storage_size(
                    self.nheads_local_tp,
                    self.d_state,
                    self.headdim,
                    self.config.gdp_batch_invariant_block_size,
                ),
            )
        ssm_states_shape = (self.nheads_local_tp, self.d_state, self.headdim)
        return (conv_states_shape, ssm_states_shape)

    @property
    def ssm_inference_chunk_size(self) -> int:
        """Chunk length the dynamic-inference prefill kernels actually run at.

        The forked GDP kernels chunk at a fixed 64, independent of the
        training-path `chunk_size`. Scheduling decisions that must land on a
        chunk boundary (batch-invariant chunked prefill, recurrent-state
        extraction for prefix caching) align to this, not to `chunk_size`.
        """
        return GDP_INFERENCE_CHUNK_SIZE

    def _get_states_from_cache(self, inference_context, batch_size, *, inference_params=None):
        """Initializes or retrieves the SSM state tensors from the cache.

        At the start of any inference (at the prefill step), if there is no cache or if the
        cached batch size has changed, then new tensors are initialized and stored in the cache.
        Otherwise the existing tensors are retrieved from the cache and zeroed out.
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        assert inference_context is not None
        assert self.layer_number is not None
        if (
            self.layer_number not in inference_context.key_value_memory_dict
            or batch_size != self.cached_batch_size
        ):
            conv_state, ssm_state = self.allocate_inference_cache(batch_size, 0)
            inference_context.key_value_memory_dict[self.layer_number] = (conv_state, ssm_state)
            self.cached_batch_size = batch_size
        else:
            conv_state, ssm_state = inference_context.key_value_memory_dict[self.layer_number]
            # TODO: Remove reference to `inference_context.sequence_len_offset` for dynamic batching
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
            },  # parameters sharded across TP
            sharded_offsets=sharded_offsets,
            tp_group=self.pg_collection.tp,
            dp_cp_group=metadata["dp_cp_group"],
        )
        # Submodules
        for name, module in self.named_children():
            if name == "conv1d":
                # Add TP sharding for Conv1d
                module_sd = module.state_dict(prefix="", keep_vars=True)
                module_sharded_sd = make_sharded_tensors_for_checkpoint(
                    module_sd,
                    f"{prefix}{name}.",
                    {"weight": 0, "bias": 0},
                    sharded_offsets,
                    tp_group=self.pg_collection.tp,
                    dp_cp_group=metadata["dp_cp_group"],
                )

            else:
                module_sharded_sd = sharded_state_dict_default(
                    module,
                    f"{prefix}{name}.",
                    sharded_offsets,
                    metadata,
                    tp_group=self.pg_collection.tp,
                )

            sharded_state_dict.update(module_sharded_sd)

        # At this point the TP sharding is correctly defined for each tensor, but some of the
        # tensors must be additionally split into separate parts
        in_proj_dim = (
            self.d_inner_local_tp * (1 + self.num_householder)
            + (1 + self.num_householder) * self.ngroups_local_tp * self.d_state
            + self.nheads_local_tp * (1 + self.num_householder)
        )
        # Under GTP, in_proj.weight is GTP-sliced along axis 0 and padded at the tail, so its
        # shard boundaries don't line up with the [z|V*|K*|Q|b*|a] split boundaries. Each rank
        # saves the pieces of the split sections that its own rows cover (see
        # _gtp_split_tensor_factory), so the checkpoint matches a non-GTP run without gathering.
        in_proj_gtp_remat_size = getattr(self.in_proj.weight, "gtp_remat_size", 1)
        in_proj_is_gtp = (
            in_proj_gtp_remat_size > 1 and HAVE_GTP and is_gtp_param(self.in_proj.weight)
        )
        if not in_proj_is_gtp:
            assert sharded_state_dict[f"{prefix}in_proj.weight"].data.size(0) == in_proj_dim, (
                in_proj_dim,
                sharded_state_dict[f"{prefix}in_proj.weight"],
            )

        # V, K, and b are laid out householder-major on every TP rank:
        #
        #   rank r: [M0-local-r, M1-local-r, ..., M(M-1)-local-r]
        #
        # Treating the entire M-expanded block as one TP shard would make a
        # resharded TP=1 tensor rank-major instead:
        #
        #   [rank0-all-M, rank1-all-M, ...]
        #
        # That ordering is incompatible with the forward rearranges, which
        # expect [M0-all-ranks, M1-all-ranks, ...].  Give every householder
        # copy its own checkpoint key so DCP concatenates TP shards within a
        # copy before the copies are concatenated by the factory merge.
        in_proj_split_sections, in_proj_split_names = _get_in_proj_checkpoint_split_layout(
            self.d_inner_local_tp,
            self.ngroups_local_tp * self.d_state,
            self.nheads_local_tp,
            self.num_householder,
        )
        for in_proj_param in ["in_proj.weight", "in_proj.bias"]:
            key = f"{prefix}{in_proj_param}"
            if key not in sharded_state_dict:
                continue
            if in_proj_is_gtp and in_proj_param == "in_proj.weight":
                sharded_state_dict[key] = _gtp_split_tensor_factory(
                    sharded_state_dict[key],
                    in_proj_split_sections,
                    in_proj_split_names,
                    gtp_remat_rank=torch.distributed.get_rank(self.in_proj.weight.group),
                    tp_rank=get_pg_rank(self.pg_collection.tp),
                    tp_size=get_pg_size(self.pg_collection.tp),
                )
            else:
                sharded_state_dict[key] = _split_tensor_factory(
                    sharded_state_dict[key], in_proj_split_sections, in_proj_split_names, 0
                )

        conv_dim = (
            self.d_inner_local_tp * self.num_householder
            + (1 + self.num_householder) * self.ngroups_local_tp * self.d_state
        )
        assert sharded_state_dict[f"{prefix}conv1d.weight"].data.size(0) == conv_dim, (
            conv_dim,
            sharded_state_dict[f"{prefix}conv1d.weight"],
        )

        conv_split_sections, conv_split_names = _get_conv_checkpoint_split_layout(
            self.d_inner_local_tp, self.ngroups_local_tp * self.d_state, self.num_householder
        )
        for conv_param in ["conv1d.weight", "conv1d.bias"]:
            key = f"{prefix}{conv_param}"
            if key in sharded_state_dict:
                sharded_state_dict[key] = _split_tensor_factory(
                    sharded_state_dict[key], conv_split_sections, conv_split_names, 0
                )

        return sharded_state_dict


def _shared_prefix_states(
    kernel: Callable[..., tuple[Optional[torch.Tensor], torch.Tensor]],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    forks: SharedPrefixForks,
) -> torch.Tensor:
    """Starting state of every sequence of a shared-prefix pack: the end state of the prefix head
    it continues, from a scan of the heads alone, or zeros.

    Args:
        kernel: The chunked gated delta product kernel.
        query: `[1, tokens, heads, d_state]`.
        key: `[1, tokens * householders, heads, d_state]`.
        value: `[1, tokens * householders, heads, headdim]`.
        g: `[1, tokens, heads]`.
        beta: `[1, tokens * householders, heads]`.
        cu_seqlens: Boundaries of the sequences of the pack.
        forks: The forks of the pack, `SharedPrefixPlan.forks`.

    Returns:
        One state per sequence, `[sequences, heads, d_state, headdim]`.
    """
    householders = key.shape[1] // query.shape[1]

    def of_heads(tensor: torch.Tensor) -> torch.Tensor:
        """The rows of the head tokens in a tensor with 1 or `householders` rows per token."""
        # Heads of several lengths on one independent segment hold the same rows. `_GatherRows`
        # adds the gradients of such a row in fp32 and rounds once.
        rows = tensor.squeeze(0).unflatten(0, (query.shape[1], -1))
        return _GatherRows.apply(rows, forks.head_rows).flatten(0, 1)[None]

    _, states = kernel(
        q=of_heads(query),
        k=of_heads(key),
        v=of_heads(value),
        g=of_heads(g),
        beta=of_heads(beta),
        num_householder=householders,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=forks.head_cu_seqlens,
    )
    # All dependents of one fork share a state.
    zeros = states.new_zeros((cu_seqlens.numel() - 1, *states.shape[1:]))
    return zeros.index_copy(0, forks.dependent_segments, states[forks.dependent_forks])


def _get_in_proj_checkpoint_split_layout(
    d_inner_local_tp: int, group_state_local_tp: int, nheads_local_tp: int, num_householder: int
) -> Tuple[List[int], List[str]]:
    """Return TP-reshardable splits for the packed ``[z,V,K,Q,b,a]`` projection."""
    sections = (
        [d_inner_local_tp]
        + [d_inner_local_tp] * num_householder
        + [group_state_local_tp] * num_householder
        + [group_state_local_tp]
        + [nheads_local_tp] * num_householder
        + [nheads_local_tp]
    )
    names = (
        ["z"]
        + [f"V{i}" for i in range(num_householder)]
        + [f"K{i}" for i in range(num_householder)]
        + ["Q"]
        + [f"b{i}" for i in range(num_householder)]
        + ["a"]
    )
    return sections, names


def _get_conv_checkpoint_split_layout(
    d_inner_local_tp: int, group_state_local_tp: int, num_householder: int
) -> Tuple[List[int], List[str]]:
    """Return TP-reshardable splits for the packed ``[V,K,Q]`` convolution."""
    sections = (
        [d_inner_local_tp] * num_householder
        + [group_state_local_tp] * num_householder
        + [group_state_local_tp]
    )
    names = (
        [f"V{i}" for i in range(num_householder)]
        + [f"K{i}" for i in range(num_householder)]
        + ["Q"]
    )
    return sections, names


def _split_tensor_factory(
    orig_sh_ten: ShardedTensor, split_sections: List[int], split_names: List[str], split_dim: int
) -> ShardedTensorFactory:
    """Builds a factory that splits a given ShardedTensor into several independent chunks."""
    assert isinstance(orig_sh_ten, ShardedTensor), type(orig_sh_ten)
    orig_sh_ten_no_data = orig_sh_ten.without_data()  # remove `data` reference

    if sum(split_sections) != orig_sh_ten_no_data.local_shape[split_dim]:
        raise ValueError(
            f"Split sections must cover the whole dimension size, "
            f"got {split_sections=} vs dimensions size "
            f"{orig_sh_ten_no_data.local_shape[split_dim]}"
        )

    assert not isinstance(
        split_sections, int
    ), "Splitting into predefined section sizes is supported (`split_sections` must be a list)"
    assert len(split_sections) == len(split_names), (len(split_sections), len(split_names))

    @torch.no_grad()
    def sh_ten_build_fn(
        key: str, t: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
    ):
        factory_sh_ten = replace(
            orig_sh_ten_no_data,
            key=key,
            data=t,
            dtype=t.dtype,
            replica_id=replica_id,
            flattened_range=flattened_range,
        )

        chunk_sh_tens = []
        split_start = 0
        for split_size, split_name in zip(split_sections, split_names):
            split_chunks = factory_sh_ten.narrow(split_dim, split_start, split_size)
            for sh_ten in split_chunks:
                sh_ten.key = f"{sh_ten.key}.{split_name}"
            chunk_sh_tens.extend(split_chunks)
            split_start += split_size

        assert split_start == orig_sh_ten_no_data.local_shape[split_dim], (
            split_start,
            orig_sh_ten_no_data.local_shape[split_dim],
        )
        assert sum(sh_ten.data.numel() for sh_ten in chunk_sh_tens) == t.numel(), (
            chunk_sh_tens,
            t.shape,
        )
        return chunk_sh_tens

    @torch.no_grad()
    def sh_ten_merge_fn(sub_state_dict):
        return torch.cat(sub_state_dict)

    return ShardedTensorFactory(
        orig_sh_ten.key, orig_sh_ten.data, sh_ten_build_fn, sh_ten_merge_fn, orig_sh_ten.replica_id
    )


def _gtp_split_tensor_factory(
    orig_sh_ten: ShardedTensor,
    split_sections: List[int],
    split_names: List[str],
    gtp_remat_rank: int,
    tp_rank: int,
    tp_size: int,
) -> ShardedTensorFactory:
    """Split a GTP shard of a TP-local tensor along dim 0 without gathering it.

    ``orig_sh_ten.data`` holds rows ``[gtp_remat_rank * R, (gtp_remat_rank + 1) * R)`` of the
    TP-local tensor (R = local rows), zero-padded past ``sum(split_sections)``. Each split section
    is a contiguous block of TP-local rows, so this rank saves, as views of its shard, the parts of
    every section its rows cover, at their offsets within the section. The keys and global shapes
    match ``_split_tensor_factory`` in a non-GTP run, so the checkpoint is the same either way;
    shard boundaries are uneven, which DCP stores as-is. Pad rows are not saved.
    """
    assert isinstance(orig_sh_ten, ShardedTensor), type(orig_sh_ten)
    orig_sh_ten_no_data = orig_sh_ten.without_data()  # remove `data` reference
    prepend_axis_num = orig_sh_ten_no_data.prepend_axis_num
    prepend_shape = orig_sh_ten_no_data.global_shape[:prepend_axis_num]
    prepend_offset = orig_sh_ten_no_data.global_offset[:prepend_axis_num]
    local_rows, *trailing_shape = orig_sh_ten_no_data.local_shape
    trailing_shape = tuple(trailing_shape)
    shard_start = gtp_remat_rank * local_rows
    shard_end = min(shard_start + local_rows, sum(split_sections))
    valid_rows = max(0, shard_end - shard_start)
    assert len(split_sections) == len(split_names), (len(split_sections), len(split_names))

    # (name, rows of this shard, offset in the section's global dim 0, section's global dim 0).
    pieces = []
    section_start = 0
    for section_size, section_name in zip(split_sections, split_names):
        piece_start = max(section_start, shard_start)
        piece_end = min(section_start + section_size, shard_end)
        if piece_start < piece_end:
            pieces.append(
                (
                    section_name,
                    slice(piece_start - shard_start, piece_end - shard_start),
                    tp_rank * section_size + piece_start - section_start,
                    tp_size * section_size,
                )
            )
        section_start += section_size

    @torch.no_grad()
    def sh_ten_build_fn(
        key: str, t: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
    ):
        assert flattened_range is None, "flattened_range is not supported"
        if not pieces:
            # An empty list is dropped by checkpoint preprocessing, leaving the factory
            # without a value to merge on load. Keep a local-only, zero-element tensor
            # so the key and device survive without saving padding or retaining shard data.
            return [LocalNonpersistentObject(t.new_empty((0,) + trailing_shape))]
        chunk_sh_tens = []
        for section_name, rows, section_offset, section_global_rows in pieces:
            chunk = t[rows]
            chunk_sh_tens.append(
                ShardedTensor(
                    key=f"{key}.{section_name}",
                    data=chunk,
                    dtype=chunk.dtype,
                    local_shape=tuple(chunk.shape),
                    global_shape=prepend_shape + (section_global_rows,) + trailing_shape,
                    global_offset=prepend_offset + (section_offset,) + (0,) * len(trailing_shape),
                    axis_fragmentations=None,
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                )
            )
        return chunk_sh_tens

    @torch.no_grad()
    def sh_ten_merge_fn(sub_state_dict):
        # Rebuild the live shard: the loaded pieces, then zeros for the pad rows, as at init.
        # Pad rows share MXFP8 scaling blocks with real rows, so they must not hold garbage.
        merged = torch.empty(
            (local_rows,) + trailing_shape,
            dtype=orig_sh_ten_no_data.dtype,
            device=sub_state_dict[0].device,
        )
        if valid_rows:
            torch.cat(sub_state_dict, out=merged[:valid_rows])
        merged[valid_rows:].zero_()
        return merged

    # A fresh view, so the optimizer's identity match against the live param (or against the
    # ``_gtp_dequant_src`` backlink of a dequantized copy) does not pick up this factory; the
    # optimizer keeps saving its per-shard GTP state (see _backfill_gtp_sharded_param_map).
    data = orig_sh_ten.data.view_as(orig_sh_ten.data)
    return ShardedTensorFactory(
        orig_sh_ten.key, data, sh_ten_build_fn, sh_ten_merge_fn, orig_sh_ten.replica_id
    )
