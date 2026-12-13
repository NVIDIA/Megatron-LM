# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge under Apache-2.0.
# Source revision: 6c0946590e375b3ee207ca26352d768fd7479e14
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/6c0946590e375b3ee207ca26352d768fd7479e14/src/megatron/bridge/training/comm_overlap.py

import copy
import logging
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer.transformer_config import repeated_mtp_overlap_conflicts
from megatron.core.utils import get_te_version, is_te_min_version, is_torch_min_version
from megatron.training.utils.cuda_graph import has_cuda_graph_module

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.models import (
        BertModelConfig,
        GPTModelConfig,
        HybridModelConfig,
        LLaVAModelConfig,
        MimoBuildConfig,
        T5ModelConfig,
    )

logger = logging.getLogger(__name__)

try:
    import transformer_engine  # type: ignore  # noqa: F401

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    HAVE_TE = False


@dataclass
class TPOverlapCfg:
    """Base type for Transformer Engine userbuffer tuning of one TP overlap operation."""

    pass


@dataclass
class PipelineOverlapCfg(TPOverlapCfg):
    """Transformer Engine tuning for chunked TP communication/GEMM overlap.

    Controls chunk splitting and communication resources within a linear operation.
    Here, pipeline refers to overlapping chunks, not model pipeline parallelism.
    """

    num_sm: int
    cga_size: int
    num_splits: int
    set_sm_margin: bool
    fp8_buf: bool = False
    atomic_gemm: bool = False
    method: str = "pipeline"


@dataclass
class RingExchangeOverlapCfg(TPOverlapCfg):
    """Transformer Engine tuning for ring-exchange TP communication/GEMM overlap."""

    aggregate: bool = False
    method: str = "ring_exchange"
    num_sm: int = 1
    cga_size: int = 1
    set_sm_margin: bool = False
    fp8_buf: bool = False
    atomic_gemm: bool = False


@dataclass
class BulkOverlapCfg(TPOverlapCfg):
    """Transformer Engine resource tuning for overlapping a bulk TP collective with compute."""

    num_sm: int
    cga_size: int
    set_sm_margin: bool
    method: str = "bulk"


@dataclass
class TransformerLayerTPOverlapCfg:
    """Per-operation Transformer Engine userbuffer tuning for a transformer layer.

    Assigns an overlap strategy to attention and MLP linear operations. Suffixes
    ``fprop``, ``dgrad``, and ``wgrad`` denote forward, input-gradient, and
    weight-gradient computation. ``CommOverlapConfig.setup()`` converts this
    structure to a dictionary for Transformer Engine, omitting ``None`` entries.
    """

    qkv_dgrad: TPOverlapCfg
    qkv_wgrad: TPOverlapCfg | None
    fc1_dgrad: TPOverlapCfg
    fc1_wgrad: TPOverlapCfg | None
    qkv_fprop: TPOverlapCfg
    proj_dgrad: TPOverlapCfg
    fc1_fprop: TPOverlapCfg
    fc2_dgrad: TPOverlapCfg
    proj_fprop: TPOverlapCfg
    fc2_fprop: TPOverlapCfg


userbuffers_bf16_h100_h8192_tp4_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_h100_h8192_tp4_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

userbuffers_bf16_b200_h8192_tp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=32, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_b200_h8192_tp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

# llama3.1 405b
userbuffers_bf16_h100_h16384_tp8_cp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=8, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_h100_h16384_tp8_cp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

userbuffers_bf16_b200_h16384_tp4_cp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=24, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=32, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=8, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_b200_h16384_tp4_cp2_mbs1_seqlen8192 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=32, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

# llama3 70b LoRA
userbuffers_fp8_h100_h8192_tp2_mbs1_seqlen4096_lora = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_wgrad=None,
    fc1_dgrad=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
    fc1_wgrad=None,
    qkv_fprop=RingExchangeOverlapCfg(set_sm_margin=True),
    proj_dgrad=RingExchangeOverlapCfg(set_sm_margin=True),
    fc1_fprop=RingExchangeOverlapCfg(set_sm_margin=True),
    fc2_dgrad=RingExchangeOverlapCfg(set_sm_margin=True),
    proj_fprop=RingExchangeOverlapCfg(cga_size=2, set_sm_margin=True, fp8_buf=True),
    fc2_fprop=RingExchangeOverlapCfg(cga_size=2, set_sm_margin=True, fp8_buf=True),
)

# llama3.1 405b LoRA
userbuffers_fp8_h100_h16384_tp4_mbs1_seqlen2048_lora = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    qkv_wgrad=None,
    fc1_dgrad=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
    fc1_wgrad=None,
    qkv_fprop=RingExchangeOverlapCfg(aggregate=True),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=True),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=True),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=True),
    proj_fprop=PipelineOverlapCfg(num_sm=32, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
)

# GPT3 20b
userbuffers_bf16_h100_h6144_tp2_mbs2_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_h100_h6144_tp2_mbs2_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=16, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True, fp8_buf=True),
)

# GPT3 175b
userbuffers_bf16_h100_h12288_tp4_mbs1_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

userbuffers_fp8_h100_h12288_tp4_mbs1_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

userbuffers_bf16_b200_h12288_tp4_mbs1_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

userbuffers_fp8_b200_h12288_tp4_mbs1_seqlen2048 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=4, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=16, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

# Nemotron 15B
userbuffers_bf16_b200_h6144_tp2_mbs1_seqlen4096 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=32, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)

# Nemotron 340B
userbuffers_bf16_b200_h18432_tp8_mbs1_seqlen4096 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=32, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=PipelineOverlapCfg(num_sm=24, cga_size=2, num_splits=4, set_sm_margin=True),
)

userbuffers_fp8_b200_h18432_tp8_mbs1_seqlen4096 = TransformerLayerTPOverlapCfg(
    qkv_dgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_wgrad=BulkOverlapCfg(num_sm=32, cga_size=2, set_sm_margin=False),
    fc1_dgrad=BulkOverlapCfg(num_sm=2, cga_size=2, set_sm_margin=False),
    fc1_wgrad=BulkOverlapCfg(num_sm=8, cga_size=2, set_sm_margin=False),
    qkv_fprop=RingExchangeOverlapCfg(aggregate=False),
    proj_dgrad=RingExchangeOverlapCfg(aggregate=False),
    fc1_fprop=RingExchangeOverlapCfg(aggregate=False),
    fc2_dgrad=RingExchangeOverlapCfg(aggregate=False),
    proj_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
    fc2_fprop=RingExchangeOverlapCfg(num_sm=1, set_sm_margin=True),
)


@dataclass
class _CommOverlapConfig:
    """Internal holder for user overrides and derived overlap settings.

    Separate instances capture user settings and hold model or optimizer/DDP
    defaults. Non-``None`` user values override the derived defaults before the
    settings are copied to destination configs.
    """

    # Tensor parallel communication overlap
    tp_comm_overlap: bool | None = None
    tp_comm_overlap_cfg: TransformerLayerTPOverlapCfg | dict | None = None
    tp_comm_bootstrap_backend: str | None = None
    # Pipeline parallel communication overlap
    overlap_p2p_comm: bool | None = None
    batch_p2p_comm: bool | None = None
    # Data parallel communication overlap
    overlap_grad_reduce: bool | None = None
    overlap_param_gather: bool | None = None
    overlap_param_gather_with_optimizer_step: bool | None = None
    align_param_gather: bool | None = None
    bucket_size: int | None = None
    # Pipeline bubble overlap
    defer_embedding_wgrad_compute: bool | None = None
    wgrad_deferral_limit: int | None = None
    # MOE expert parallel comm
    overlap_moe_expert_parallel_comm: bool | None = None
    delay_wgrad_compute: bool | None = None


@dataclass(kw_only=True)
class CommOverlapConfig:
    """Convenience layer coordinating overlap across model, optimizer, and DDP configs.

    Derives defaults from the parallelism layout, checks compatibility, and applies
    explicit user overrides. ``None`` leaves a setting to the derived policy;
    it does not guarantee that the destination config's existing value is preserved.

    Call ``finalize()`` to capture user overrides before ``setup()`` applies them.
    Supply ``data_parallel_size`` before resolving optimizer/DDP overlap. Nested TP
    tuning configs are converted to Transformer Engine userbuffer dictionaries;
    the runtime components implement the communication and compute overlap.
    """

    tp_comm_overlap: bool
    tp_comm_overlap_cfg: TransformerLayerTPOverlapCfg | None = None
    tp_comm_bootstrap_backend: str | None = "nccl"
    overlap_p2p_comm: bool | None = None
    batch_p2p_comm: bool | None = None
    overlap_grad_reduce: bool | None = None
    overlap_param_gather: bool | None = None
    overlap_param_gather_with_optimizer_step: bool | None = None
    align_param_gather: bool | None = None
    bucket_size: int | None = None
    defer_embedding_wgrad_compute: bool | None = None
    wgrad_deferral_limit: int | None = None
    overlap_moe_expert_parallel_comm: bool | None = None
    delay_wgrad_compute: bool | None = None
    data_parallel_size: int | None = None

    def finalize(self):
        # Don't recreate the user_comm_overlap_cfg if the post init is re-run
        if hasattr(self, "user_comm_overlap_cfg") and self.user_comm_overlap_cfg is not None:
            return

        self.user_comm_overlap_cfg = _CommOverlapConfig(
            tp_comm_overlap=self.tp_comm_overlap,
            tp_comm_overlap_cfg=self.tp_comm_overlap_cfg,
            tp_comm_bootstrap_backend=self.tp_comm_bootstrap_backend,
            overlap_p2p_comm=self.overlap_p2p_comm,
            batch_p2p_comm=self.batch_p2p_comm,
            overlap_grad_reduce=self.overlap_grad_reduce,
            overlap_param_gather=self.overlap_param_gather,
            overlap_param_gather_with_optimizer_step=self.overlap_param_gather_with_optimizer_step,
            align_param_gather=self.align_param_gather,
            bucket_size=self.bucket_size,
            defer_embedding_wgrad_compute=self.defer_embedding_wgrad_compute,
            wgrad_deferral_limit=self.wgrad_deferral_limit,
            overlap_moe_expert_parallel_comm=self.overlap_moe_expert_parallel_comm,
            delay_wgrad_compute=self.delay_wgrad_compute,
        )

    def _get_model_comm_overlap_cfgs(
        self,
        transformer_config: "TransformerConfig",
        ddp_config: DistributedDataParallelConfig,
    ) -> _CommOverlapConfig:
        comm_overlap_cfg = _CommOverlapConfig()

        vp_size = transformer_config.virtual_pipeline_model_parallel_size
        if vp_size is None:
            vp_size = 1

        # Optimizations disabled by default, can be overriden by user
        comm_overlap_cfg.tp_comm_overlap = False
        comm_overlap_cfg.tp_comm_overlap_cfg = None
        comm_overlap_cfg.defer_embedding_wgrad_compute = False
        comm_overlap_cfg.wgrad_deferral_limit = 0
        comm_overlap_cfg.overlap_moe_expert_parallel_comm = False
        comm_overlap_cfg.delay_wgrad_compute = False

        # Check if TP overlap can be safely enabled
        if self.user_comm_overlap_cfg.tp_comm_overlap is True:
            if transformer_config.tensor_model_parallel_size < 2:
                logger.warning("Disabling tensor parallel communication overlap due to TP size < 2.")
                self.user_comm_overlap_cfg.tp_comm_overlap = False
            elif not transformer_config.sequence_parallel:
                logger.warning("Disabling tensor parallel communication overlap due to sequence_parallel=False.")
                self.user_comm_overlap_cfg.tp_comm_overlap = False
            elif not HAVE_TE:
                logger.warning("Disabling tensor parallel communication overlap due to TE not detected.")
                self.user_comm_overlap_cfg.tp_comm_overlap = False

        # PP overlap
        if transformer_config.pipeline_model_parallel_size > 1:
            if vp_size > 1:
                comm_overlap_cfg.overlap_p2p_comm = True
                comm_overlap_cfg.batch_p2p_comm = False
            else:
                comm_overlap_cfg.overlap_p2p_comm = False
                comm_overlap_cfg.batch_p2p_comm = True
        else:
            comm_overlap_cfg.overlap_p2p_comm = False
            comm_overlap_cfg.batch_p2p_comm = False

        # MOE expert parallel comm overlap
        assert hasattr(transformer_config, "overlap_moe_expert_parallel_comm"), (
            f"transformer_config: {transformer_config} does not have overlap_moe_expert_parallel_comm"
        )

        # NOTE: The checks below intentionally mirror the
        # ``overlap_moe_expert_parallel_comm`` validation in Megatron-Core's
        # ``TransformerConfig.__post_init__`` (megatron/core/transformer/transformer_config.py).
        # Setup can enable overlap after Core construction, so these checks must stay
        # aligned with Core. Ordinary Core configs do not rerun post-init at finalization.
        # TODO: Extract shared EP-overlap validation into Core and call it from both paths.
        if self.user_comm_overlap_cfg.overlap_moe_expert_parallel_comm is True:
            assert transformer_config.expert_model_parallel_size > 1, (
                "overlap_moe_expert_parallel_comm is only supported when expert_model_parallel_size > 1"
            )
            assert transformer_config.num_moe_experts > 1, (
                f"overlap_moe_expert_parallel_comm is only supported when num_moe_experts > 1, \
                    but got {transformer_config.num_moe_experts}"
            )
            assert transformer_config.moe_token_dispatcher_type in ["alltoall", "flex"], (
                f"overlap_moe_expert_parallel_comm is only supported when moe_token_dispatcher_type == 'alltoall' or 'flex',\
                      but got {transformer_config.moe_token_dispatcher_type}"
            )
            assert transformer_config.bf16 or transformer_config.fp16, (
                "overlap_moe_expert_parallel_comm is only supported when using bf16 or fp16 models"
            )
            assert is_torch_min_version("2.6.0"), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if transformer_config.pipeline_model_parallel_size > 1:
                assert transformer_config.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            if transformer_config.recompute_granularity == "full":
                assert transformer_config.cuda_graph_impl == "none", (
                    "EP overlap full recompute does not support CUDA graphs"
                )
                assert not transformer_config.distribute_saved_activations, (
                    "EP overlap full recompute does not support distribute_saved_activations"
                )
                if transformer_config.mtp_num_layers and transformer_config.recompute_method == "uniform":
                    assert transformer_config.recompute_num_layers == 1, (
                        "recompute_num_layers must be 1 for MTP recompute"
                    )
                assert transformer_config.attention_dropout == 0.0 and transformer_config.hidden_dropout == 0.0, (
                    "EP overlap full recompute requires zero attention and hidden dropout"
                )
                # Recipes may supply strings before Core normalizes enum-valued fields.
                fp8_recipe = getattr(transformer_config.fp8_recipe, "name", transformer_config.fp8_recipe)
                assert not (transformer_config.fp8 and fp8_recipe == "delayed"), (
                    "EP overlap full recompute does not support delayed-scaling FP8"
                )
                assert not transformer_config.fine_grained_activation_offloading, (
                    "EP overlap full recompute does not support fine_grained_activation_offloading"
                )
                assert not transformer_config.moe_paged_stash, (
                    "EP overlap full recompute does not support moe_paged_stash"
                )
            else:
                assert transformer_config.recompute_method is None, (
                    "disable recomputation method when enabling overlap_moe_expert_parallel_comm"
                )
                assert transformer_config.recompute_num_layers is None, (
                    "recompute_num_layers must be None when enabling overlap_moe_expert_parallel_comm"
                )
            # Accept unset modules as well as Core's normalized list.
            assert "moe" not in (transformer_config.recompute_modules or []), (
                "disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm"
            )
            assert not transformer_config.moe_shared_expert_overlap, (
                "disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm"
            )
            assert transformer_config.mtp_num_layers is None or transformer_config.mtp_num_layers >= 0, (
                "mtp_num_layers must be non-negative when enabling overlap_moe_expert_parallel_comm"
            )
            # A repeated MTP layer is checked in setup, once delay_wgrad_compute is applied.
            if transformer_config.mtp_num_layers is not None and transformer_config.mtp_num_layers > 1:
                assert not transformer_config.mtp_hsm, (
                    "EP overlap with multiple MTP layers does not support mtp_hsm"
                )
                assert not transformer_config.enable_mhc_connections, (
                    "EP overlap with multiple MTP layers does not support enable_mhc_connections"
                )
                assert transformer_config.recompute_granularity != "full", (
                    "EP overlap with multiple MTP layers does not support full recompute"
                )
            if (
                transformer_config.moe_token_dispatcher_type == "flex"
                and transformer_config.moe_flex_dispatcher_backend == "ncclep"
            ):
                assert not (
                    transformer_config.fine_grained_activation_offloading
                    and "expert_fc1" in (transformer_config.offload_modules or [])
                ), "EP overlap with ncclep does not support offloading expert_fc1"
            if transformer_config.cuda_graph_impl == "transformer_engine":
                assert not (
                    has_cuda_graph_module(transformer_config, "moe")
                    or has_cuda_graph_module(transformer_config, "mlp")
                ), "CUDA graph scope on moe and mlp is not supported with EP overlap"

        comm_overlap_cfg = self._override_user_cfgs(comm_overlap_cfg)
        if comm_overlap_cfg.delay_wgrad_compute:
            # setup supplies DDP settings after resolving defaults and user overrides.
            if ddp_config.overlap_grad_reduce:
                assert is_te_min_version("2.7.0"), (
                    f"TE version >= 2.7.0 is required for overlap_grad_reduce when using"
                    f"delay_wgrad_compute. Current TE version: {get_te_version()}"
                )
            if transformer_config.gradient_accumulation_fusion is True:
                assert is_te_min_version("2.7.0"), (
                    f"TE version >= 2.7.0 is required for gradient_accumulation_fusion when using"
                    f"delay_wgrad_compute. Current TE version: {get_te_version()}"
                )

            assert (
                comm_overlap_cfg.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm is required for delay_wgrad_compute"

            # CUDA graph module-specific validations for delayed wgrad.
            attn_scope_enabled = has_cuda_graph_module(transformer_config, "attn")
            moe_router_scope_enabled = has_cuda_graph_module(transformer_config, "moe_router")
            wgrad_in_graph_scope = attn_scope_enabled or (
                moe_router_scope_enabled
                and getattr(transformer_config, "moe_shared_expert_intermediate_size", None) is not None
                and not getattr(transformer_config, "moe_shared_expert_overlap", False)
            )
            if wgrad_in_graph_scope:
                assert is_te_min_version("2.12.0"), (
                    "CUDA graph with delay_wgrad_compute requires TE version >= 2.12.0."
                )
                assert transformer_config.gradient_accumulation_fusion, (
                    "CUDA graph with delay_wgrad_compute requires gradient_accumulation_fusion "
                    "to be enabled. This is because default gradient accumulation does not use "
                    "static memory addresses, which breaks CUDA graph requirements."
                )
                if attn_scope_enabled:
                    assert not transformer_config.add_bias_linear and not transformer_config.add_qkv_bias, (
                        "CUDA graph with delay_wgrad_compute does not support attention bias for now."
                    )

        if comm_overlap_cfg.defer_embedding_wgrad_compute:
            if comm_overlap_cfg.wgrad_deferral_limit < 0:
                raise ValueError("wgrad_deferral_limit must be non-negative when deferral is enabled")
        return comm_overlap_cfg

    def _get_optimizer_overlap_cfgs(
        self, transformer_config: "TransformerConfig"
    ) -> _CommOverlapConfig:
        vp_size = transformer_config.virtual_pipeline_model_parallel_size
        if vp_size is None:
            vp_size = 1

        comm_overlap_cfg = _CommOverlapConfig()
        comm_overlap_cfg.bucket_size = None
        comm_overlap_cfg.overlap_grad_reduce = False
        comm_overlap_cfg.overlap_param_gather = False
        comm_overlap_cfg.overlap_param_gather_with_optimizer_step = False
        comm_overlap_cfg.align_param_gather = False

        if self.data_parallel_size > 1:
            comm_overlap_cfg.bucket_size = 128 * 1024 * 1024
            comm_overlap_cfg.overlap_grad_reduce = True
            comm_overlap_cfg.overlap_param_gather = True
            if transformer_config.pipeline_model_parallel_size > 1 and vp_size > 1:
                # Currently disabled due to an issue with checkpointing
                # comm_overlap_cfg.overlap_param_gather_with_optimizer_step = True
                comm_overlap_cfg.align_param_gather = True

        comm_overlap_cfg = self._override_user_cfgs(comm_overlap_cfg)
        return comm_overlap_cfg

    def _apply_cfgs(self, src_cfg, dest_cfg, *, skip_none=False):
        # apply optimizations into dest_cfg
        for field in fields(src_cfg):
            value = getattr(src_cfg, field.name)
            if skip_none and value is None:
                continue
            if hasattr(dest_cfg, field.name):
                setattr(dest_cfg, field.name, value)

    def _override_user_cfgs(self, comm_overlap_cfg):
        # override default configs with any user provided configs
        if isinstance(self.user_comm_overlap_cfg, _CommOverlapConfig):
            for field in fields(self.user_comm_overlap_cfg):
                user_value = getattr(self.user_comm_overlap_cfg, field.name)
                if user_value is not None:
                    setattr(comm_overlap_cfg, field.name, user_value)

        return comm_overlap_cfg

    def setup(
        self,
        model_config: "GPTModelConfig | HybridModelConfig | BertModelConfig | T5ModelConfig | LLaVAModelConfig | MimoBuildConfig",
        optimizer_config: OptimizerConfig,
        ddp_config: DistributedDataParallelConfig,
    ) -> None:
        """Set up communication overlap configurations for the model, optimizer, and DDP.

        Args:
            model_config: Model configuration with a nested transformer and TP tuning settings.
                Overlap settings apply to that transformer; other model towers are unchanged.
            optimizer_config: Optimizer configuration for gradient overlap settings
            ddp_config: Distributed data parallel configuration
        """
        transformer_config = model_config.transformer
        optimizer_overlap_cfg = self._resolve_optimizer_overlap_cfgs(
            transformer_config, optimizer_config, ddp_config
        )
        skip_none = self.data_parallel_size is None
        effective_ddp = copy.copy(ddp_config)
        if optimizer_overlap_cfg is not None:
            self._apply_cfgs(optimizer_overlap_cfg, effective_ddp, skip_none=skip_none)
        comm_overlap_cfg = self._get_model_comm_overlap_cfgs(transformer_config, effective_ddp)
        self._apply_cfgs(comm_overlap_cfg, transformer_config)
        # Checked after applying: delay_wgrad_compute comes from this config.
        if (
            transformer_config.overlap_moe_expert_parallel_comm
            and transformer_config.mtp_use_repeated_layer
            and (transformer_config.mtp_num_layers or 0) > 1
        ):
            conflicts = repeated_mtp_overlap_conflicts(transformer_config)
            assert not conflicts, (
                f"EP overlap with a repeated MTP layer does not support {', '.join(conflicts)}"
            )
        # TP tuning belongs to the outer model config, not TransformerConfig.
        model_config.tp_comm_overlap_cfg = comm_overlap_cfg.tp_comm_overlap_cfg
        if transformer_config.tp_comm_overlap:
            if comm_overlap_cfg.tp_comm_overlap_cfg is None:
                logger.warning(
                    "Tensor parallel overlap: No overlap config provided. "
                    "Initializing TP comm overlap with the default config."
                )
                model_config.tp_comm_overlap_cfg = None
            else:
                # ub_cfgs is a dataclass, however TE needs a dict, so convert here
                model_config.tp_comm_overlap_cfg = asdict(comm_overlap_cfg.tp_comm_overlap_cfg)
                # remove keys with None values from dictionary to match TE's expectations
                model_config.tp_comm_overlap_cfg = {
                    key: value for key, value in model_config.tp_comm_overlap_cfg.items() if value is not None
                }

        if optimizer_overlap_cfg is not None:
            self._apply_cfgs(optimizer_overlap_cfg, optimizer_config, skip_none=skip_none)
            self._apply_cfgs(optimizer_overlap_cfg, ddp_config, skip_none=skip_none)

    def _resolve_optimizer_overlap_cfgs(
        self,
        transformer_config: "TransformerConfig",
        optimizer_config: OptimizerConfig,
        ddp_config: DistributedDataParallelConfig,
    ) -> _CommOverlapConfig | None:
        """Resolve optimizer/DDP settings without modifying destination configs."""
        # Data parallel overlap is only available with the Megatron DDP and Distributed optimizer
        if (
            isinstance(optimizer_config, OptimizerConfig)
            and isinstance(ddp_config, DistributedDataParallelConfig)
            and (
                ddp_config.use_distributed_optimizer or 
                (optimizer_config.use_distributed_optimizer or optimizer_config.use_layer_wise_distributed_optimizer or optimizer_config.optimizer.startswith("dist_"))
            )
        ):
            if (
                ddp_config.num_buckets is not None
                and self.user_comm_overlap_cfg.bucket_size is not None
            ):
                raise ValueError(
                    "Cannot specify both ddp.num_buckets and comm_overlap.bucket_size"
                )
            # Apply explicit overrides offline; DP-dependent defaults wait until DP size is available.
            if self.data_parallel_size is None:
                return self.user_comm_overlap_cfg
            comm_overlap_cfg = self._get_optimizer_overlap_cfgs(transformer_config)
            if optimizer_config.optimizer not in ("adam", "sgd"):
                # Emerging optimizers use LayerWise distribution, including raw
                # aliases/DDP-only requests before ConfigContainer normalization.
                if self.user_comm_overlap_cfg.bucket_size is None:
                    # Preserve their existing Core/DDP bucket policy unless explicitly overridden.
                    comm_overlap_cfg.bucket_size = ddp_config.bucket_size
                if self.user_comm_overlap_cfg.overlap_grad_reduce is None:
                    # DP1 can still reduce gradients across CP ranks. Retain the
                    # existing setting instead of adopting the ordinary DistOpt preset.
                    comm_overlap_cfg.overlap_grad_reduce = ddp_config.overlap_grad_reduce
                if self.user_comm_overlap_cfg.overlap_param_gather is None:
                    # Derived gather overlap requires gradient overlap; explicit
                    # incompatible requests remain visible to optimizer validation.
                    comm_overlap_cfg.overlap_param_gather = (
                        comm_overlap_cfg.overlap_param_gather
                        and comm_overlap_cfg.overlap_grad_reduce
                    )
            if ddp_config.num_buckets is not None:
                # DDP owns count-based resolution; retain any previously resolved size.
                comm_overlap_cfg.bucket_size = ddp_config.bucket_size
            return comm_overlap_cfg
        return None
