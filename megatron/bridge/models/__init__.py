# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Register the supported conversion families."""

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    MegatronParamMapping,
    QKVMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.bailing.bailing_moe_v2.bailing_moe2_bridge import BailingMoeV2Bridge
from megatron.bridge.models.beam.beam_bridge import BeamBridge
from megatron.bridge.models.deepseek.deepseek_v3.deepseek_v3_bridge import DeepSeekV3Bridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import DeepSeekV4Bridge
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_bridge import DeepSeekV41Bridge
from megatron.bridge.models.exaone.exaone45.exaone45_bridge import Exaone45Bridge
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_bridge import ExaoneMoeBridge
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_bridge import DiffusionGemmaBridge
from megatron.bridge.models.gemma.gemma4_bridge import Gemma4Bridge
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge
from megatron.bridge.models.glm.glm5.glm5_bridge import GLM5Bridge
from megatron.bridge.models.glm.glm53flash.glm53flash_bridge import GLM53FlashBridge
from megatron.bridge.models.gpt_oss.gpt_oss_bridge import GPTOSSBridge
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge
from megatron.bridge.models.kimi.kimi_linear.kimi_linear_bridge import KimiLinearBridge
from megatron.bridge.models.llama.llama_bridge import LlamaBridge
from megatron.bridge.models.minicpmo.minicpmo_bridge import MiniCPMOBridge
from megatron.bridge.models.minimax.minimax_m3.minimax_m3_bridge import MiniMaxM3Bridge
from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_bridge import MuseGlimmerBridge
from megatron.bridge.models.muse.muse_spark_open.muse_spark_open_bridge import (
    MuseSparkBridge,
    MuseSparkTextBridge,
)
from megatron.bridge.models.nemotron.nemotron_3.nemotron_3_bridge import Nemotron3Bridge
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_bridge import (
    Nemotron35SuperVLBridge,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_bridge import NemotronOmniBridge
from megatron.bridge.models.qwen.qwen3.qwen3_bridge import Qwen3Bridge
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import (
    Qwen4ExpBridge,
    Qwen4ExpTextBridge,
)
from megatron.bridge.models.qwen.qwen4_moe.qwen4_moe_bridge import (
    Qwen4MoeBridge,
    Qwen4MoeTextBridge,
)
from megatron.bridge.models.qwen.qwen35.qwen35_bridge import Qwen35Bridge, Qwen35MoEBridge
from megatron.bridge.models.qwen.qwen35.qwen35_vl_bridge import Qwen35VLBridge, Qwen35VLMoEBridge
from megatron.bridge.models.sarvam import SarvamMLABridge, SarvamMoEBridge
from megatron.bridge.models.xiaomi_mimo.xiaomi_mimo_bridge import XiaomiMiMoBridge

# isort: split
from packaging.version import Version as _Version
from transformers import __version__ as _transformers_version

# Inkling 2's configuration classes ship with Transformers 5.23.
if _Version(_transformers_version) >= _Version("5.23"):
    from megatron.bridge.models.inkling.inkling2.inkling2_bridge import Inkling2Bridge

# Ergo's configuration and modeling classes ship with Transformers 5.25.
if _Version(_transformers_version) >= _Version("5.25"):
    from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge
