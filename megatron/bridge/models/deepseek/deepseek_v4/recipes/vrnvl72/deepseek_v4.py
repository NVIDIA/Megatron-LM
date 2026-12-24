# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/vrnvl72/deepseek_v4.py

"""DeepSeek-V4-Pro pretraining on 256 VRNVL72 GPUs with MLM config types and training loop.

The recipe carries the settings of the Megatron Bridge performance recipe of the same name at
0ccde23a411049f90314d24d2ebb05a0b1cb753c (``perf_recipes/deepseek/vrnvl72/deepseek_v4.py``):
the GB300 recipe with more SMs for the MoK megakernel's communication. See the GB300 module
(../gb300/deepseek_v4.py) for the two modes of the recipe, how it differs from Bridge's
benchmark, and how to launch it.
"""

from megatron.bridge.models.common.recipes.common import with_launch_env
from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb300.deepseek_v4 import (
    DEEPSEEK_V4_PRO_ENV,
    deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config,
)
from megatron.training.config import PretrainConfigContainer


@with_launch_env(DEEPSEEK_V4_PRO_ENV)
def deepseek_v4_pro_pretrain_256gpu_vrnvl72_fp8mx_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Pro MXFP8 recipe for 256 VRNVL72 GPUs (PP4, VPP4, CP16, EP64).

    Megatron Core has a Rubin reference run only for a 16-block proxy of the model. The
    megakernel's SM counts come from that run; the pipeline split is the GB300 recipe's.
    """
    cfg = deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config(benchmark_mode)
    cfg.model.transformer.moe_megakernel_backend_config.update(
        fwd_num_comm_sms=40, bwd_num_comm_sms=40
    )
    return cfg


__all__ = ["deepseek_v4_pro_pretrain_256gpu_vrnvl72_fp8mx_config"]
