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

"""vLLM fake-quant export (quantizer sidecars) of MoE experts."""

import pytest
import torch
import yaml

mtq = pytest.importorskip("modelopt.torch.quantization")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Collectives run over the NCCL test world."
)

from safetensors.torch import load_file

from megatron.bridge.conversion.utils import extract_sort_key
from megatron.bridge.models import AutoBridge
from megatron.bridge.utils.common import extract_expert_number_from_param
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.utils import unwrap_model
from tests.unit_tests.bridge.test_modelopt_export_parity import save_toy_checkpoint
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

_FP8 = {"num_bits": (4, 3), "axis": None}
_EXPERTS_FP8 = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*mlp.experts*weight_quantizer", "cfg": _FP8},
        {"quantizer_name": "*mlp.experts*input_quantizer", "cfg": _FP8},
    ],
    "algorithm": "max",
}
# The toy DeepSeek-V3's MoE layer and routed experts.
_LAYER, _EXPERTS = 1, 4


def test_grouped_expert_quantizers_pair_up_across_ep_ranks():
    """Each EP rank sorts its i-th local expert's tensors to the same position for the EP gather."""

    def local_experts(ep_rank: int, per_rank: int = 8) -> list[int]:
        names = [
            f"decoder.layers.0.mlp.experts.linear_fc{fc}.{kind}{per_rank * ep_rank + local}{suffix}"
            for fc in (1, 2)
            for local in range(per_rank)
            for kind, suffix in (("weight", ""), ("weight_quantizer.", "._amax"))
        ]
        return [
            extract_expert_number_from_param(name) % per_rank
            for name in sorted(names, key=extract_sort_key)
        ]

    assert local_experts(1) == local_experts(0)


@pytest.mark.parametrize("grouped_gemm", [True, False], ids=["grouped", "sequential"])
@pytest.mark.parametrize("ep", [1, 2], ids=["ep1", "ep2"])
def test_expert_quantizers_export_under_hf_expert_names(tmp_path_dist_ckpt, ep, grouped_gemm):
    """Each expert's weight and input quantizer is written under its global HF expert name."""
    Utils.initialize_distributed()
    if torch.distributed.get_world_size() % ep:
        pytest.skip(f"EP={ep} needs a world size divisible by {ep}")
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=ep)
    model_parallel_cuda_manual_seed(0)
    try:
        with TempNamedDir(tmp_path_dist_ckpt / "modelopt_fake_quant_experts") as root:
            if torch.distributed.get_rank() == 0:
                save_toy_checkpoint("deepseek_v3", root / "hf")
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(root / "hf", torch_dtype=torch.bfloat16)
            model_config = bridge.get_model_config()
            transformer = model_config.transformer
            transformer.expert_model_parallel_size = ep
            transformer.moe_grouped_gemm = grouped_gemm
            transformer.pipeline_dtype = torch.bfloat16
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            ep_rank = torch.distributed.get_rank() % ep
            for chunk in models:
                # Without a forward loop, "max" calibrates the weights only; pin the input ranges.
                mtq.quantize(unwrap_model(chunk), _EXPERTS_FP8)
                for name, module in unwrap_model(chunk).named_modules():
                    if name.endswith("input_quantizer") and module.is_enabled:
                        module.amax = torch.tensor(1.0 + ep_rank, device="cuda")
            bridge.save_hf_pretrained(models, root / "out", show_progress=False)

            if torch.distributed.get_rank() == 0:
                recipe = yaml.safe_load((root / "out" / "quant_recipe.yaml").read_text())
                state = torch.load(root / "out" / "quantizer_state.pth")
                hf = {}
                for shard in (root / "hf").glob("*.safetensors"):
                    hf.update(load_file(shard))
                prefix = f"model.layers.{_LAYER}.mlp.experts"
                projections = ("gate_proj", "up_proj", "down_proj")
                expected = {
                    f"{prefix}.{expert}.{projection}.{kind}_quantizer"
                    for expert in range(_EXPERTS)
                    for projection in projections
                    for kind in ("weight", "input")
                }
                assert set(recipe["quantizers"]) == expected
                assert {name.removesuffix("._amax") for name in state} == expected
                for expert in range(_EXPERTS):
                    weights = {p: hf[f"{prefix}.{expert}.{p}.weight"].float() for p in projections}
                    # gate_proj and up_proj share linear_fc1's range.
                    fc1 = max(weights["gate_proj"].abs().max(), weights["up_proj"].abs().max())
                    ranges = {"gate_proj": fc1, "up_proj": fc1}
                    ranges["down_proj"] = weights["down_proj"].abs().max()
                    for projection, amax in ranges.items():
                        name = f"{prefix}.{expert}.{projection}"
                        torch.testing.assert_close(
                            state[f"{name}.weight_quantizer._amax"].float().cpu(), amax
                        )
                        torch.testing.assert_close(
                            state[f"{name}.input_quantizer._amax"].float().cpu(),
                            torch.tensor(1.0 + expert // (_EXPERTS // ep)),
                        )
            torch.distributed.barrier()
    finally:
        Utils.destroy_model_parallel()
