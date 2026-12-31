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

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer
from safetensors.torch import load_file

from megatron.bridge.models import AutoBridge
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.utils import unwrap_model
from tests.unit_tests.bridge.test_modelopt_export_parity import save_toy_checkpoint
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

_FP8 = {"num_bits": (4, 3), "axis": None}
_EXPERTS_FP8 = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        # Routed and shared experts.
        {"quantizer_name": "*mlp.*experts*weight_quantizer", "cfg": _FP8},
        {"quantizer_name": "*mlp.experts*input_quantizer", "cfg": _FP8},
    ],
    "algorithm": "max",
}
# The toy DeepSeek-V3's MoE layer and routed experts.
_LAYER, _EXPERTS = 1, 4


def _load(path) -> dict[str, torch.Tensor]:
    tensors = {}
    for shard in path.glob("*.safetensors"):
        tensors.update(load_file(shard))
    return tensors


def _fake_quant(weight: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    quantizer = TensorQuantizer(QuantizerAttributeConfig(**_FP8)).cuda()
    quantizer.amax = amax
    return quantizer(weight.cuda().float()).to(weight.dtype).cpu()


@pytest.mark.parametrize("grouped_gemm", [True, False], ids=["grouped", "sequential"])
@pytest.mark.parametrize("ep", [1, 2], ids=["ep1", "ep2"])
def test_expert_weights_must_be_folded(tmp_path_dist_ckpt, ep, grouped_gemm):
    """Unfolded expert weights are refused; folded ones export their own fake-quantized weights."""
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

            with pytest.raises(
                ValueError, match=r"fold the weights first \(mtq\.fold_weight\)"
            ) as error:
                bridge.save_hf_pretrained(models, root / "unfolded", show_progress=False)
            # One entry per MoE layer; the shared experts are a dense MLP and export as before.
            assert f"['decoder.layers.{_LAYER}.mlp.experts (unfolded" in str(error.value)
            assert "shared_experts" not in str(error.value)

            for chunk in models:
                mtq.fold_weight(unwrap_model(chunk))
            bridge.save_hf_pretrained(models, root / "out", show_progress=False)

            if torch.distributed.get_rank() == 0:
                recipe = yaml.safe_load((root / "out" / "quant_recipe.yaml").read_text())
                state = torch.load(root / "out" / "quantizer_state.pth")
                hf, out = _load(root / "hf"), _load(root / "out")
                prefix = f"model.layers.{_LAYER}.mlp.experts"
                expected = {
                    f"{prefix}.{expert}.{projection}.input_quantizer"
                    for expert in range(_EXPERTS)
                    for projection in ("gate_proj", "up_proj", "down_proj")
                }
                assert set(recipe["quantizers"]) == expected
                assert set(state) == {f"{name}._amax" for name in expected}
                for expert in range(_EXPERTS):
                    name = f"{prefix}.{expert}"
                    weights = {
                        p: hf[f"{name}.{p}.weight"] for p in ("gate_proj", "up_proj", "down_proj")
                    }
                    # Each expert's own range; gate_proj and up_proj share linear_fc1's.
                    fc1 = torch.cat([weights["gate_proj"], weights["up_proj"]]).float().abs().max()
                    amaxes = {"gate_proj": fc1, "up_proj": fc1}
                    amaxes["down_proj"] = weights["down_proj"].float().abs().max()
                    for projection, amax in amaxes.items():
                        torch.testing.assert_close(
                            out[f"{name}.{projection}.weight"],
                            _fake_quant(weights[projection], amax),
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(
                            state[f"{name}.{projection}.input_quantizer._amax"].float().cpu(),
                            torch.tensor(1.0 + expert // (_EXPERTS // ep)),
                        )
            torch.distributed.barrier()
    finally:
        Utils.destroy_model_parallel()
