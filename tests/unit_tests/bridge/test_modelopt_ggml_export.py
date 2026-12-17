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

"""GGML / IQ weights in ModelOpt quantized HF export."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import pytest
import torch

mtq = pytest.importorskip("modelopt.torch.quantization")
weight_export = pytest.importorskip("modelopt.torch.export.quantized_weight_export")
pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="Collectives run over the NCCL test world."
    ),
    pytest.mark.skipif(
        not hasattr(weight_export, "GGML_FORMATS"),
        reason="Needs a ModelOpt whose functional export packs GGML / IQ formats (0.50+).",
    ),
]

from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from megatron.bridge.models import AutoBridge
from megatron.core.utils import unwrap_model
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _ggml(num_bits: str, block_size: int) -> dict:
    return {"num_bits": num_bits, "block_sizes": {-1: block_size}, "backend": "ggml"}


# Q8_0 (32-weight blocks) attention and IQ2_S (256-weight blocks) MLP, named for both models.
_GGML_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*self_attn*weight_quantizer", "cfg": _ggml("q8_0", 32)},
        {"quantizer_name": "*self_attention*weight_quantizer", "cfg": _ggml("q8_0", 32)},
        {"quantizer_name": "*mlp*weight_quantizer", "cfg": _ggml("iq2_s", 256)},
    ],
    "algorithm": "max",
}

# ModelOpt's HF-side export of the toy, run alone: its exporter would treat the test world's ranks
# as holders of one distributed model.
_HF_SIDE_EXPORT = """
import sys
from copy import deepcopy

import modelopt.torch.quantization as mtq
import torch
from modelopt.torch.export import export_hf_checkpoint
from transformers import LlamaForCausalLM

from tests.unit_tests.bridge.test_modelopt_ggml_export import _GGML_CFG

model = LlamaForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda()
mtq.quantize(model, deepcopy(_GGML_CFG))
export_hf_checkpoint(model, export_dir=sys.argv[2])
"""


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    weights = {}
    for shard in sorted(path.glob("*.safetensors")):
        weights.update(load_file(shard))
    return weights, json.loads((path / "config.json").read_text())


@pytest.fixture(scope="class")
def llama_with_hf_side_export(tmp_path_dist_ckpt) -> Iterator[tuple[Path, Path]]:
    """A tiny Llama checkpoint, and ModelOpt's HF-side GGML export of it."""
    Utils.initialize_distributed()
    with TempNamedDir(tmp_path_dist_ckpt / "modelopt_ggml_export") as root:
        hf_path, baseline = root / "hf", root / "baseline"
        if torch.distributed.get_rank() == 0:
            # TP=2 shards of the row-parallel o_proj / down_proj inputs hold whole blocks.
            config = LlamaConfig(
                architectures=["LlamaForCausalLM"],
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                vocab_size=128,
            )
            torch.manual_seed(1234)
            LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(hf_path)
            vocab = {f"token{i}": i for i in range(config.vocab_size)}
            PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="token0")), unk_token="token0"
            ).save_pretrained(hf_path)
            env = {
                name: value
                for name, value in os.environ.items()
                if name not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
                and not name.startswith(("TORCHELASTIC_", "GROUP_", "ROLE_", "LOCAL_WORLD"))
            }
            subprocess.run(
                [sys.executable, "-c", _HF_SIDE_EXPORT, str(hf_path), str(baseline)],
                cwd=Path(__file__).parents[3],
                env=env,
                check=True,
                timeout=600,
            )
        torch.distributed.barrier()
        yield hf_path, baseline


class TestGGMLCheckpointExport:
    """GGML / IQ weights are saved as ModelOpt's HF-side export of the same model saves them."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tp", [1, 2])
    def test_ggml_payloads_match_modelopt_hf_export(self, llama_with_hf_side_export, tmp_path, tp):
        if torch.distributed.get_world_size() % tp:
            pytest.skip(f"TP={tp} needs a world size divisible by {tp}")
        Utils.initialize_model_parallel(tp, 1)
        hf_path, baseline = llama_with_hf_side_export

        bridge = AutoBridge.from_hf_pretrained(hf_path)
        model_config = bridge.get_model_config()
        model_config.transformer.tensor_model_parallel_size = tp
        models = bridge.get_model(model_config, wrap_with_ddp=False)
        for chunk in models:
            mtq.quantize(unwrap_model(chunk), deepcopy(_GGML_CFG))
        # Only rank 0 writes, so every rank reads its own export.
        bridge.save_hf_pretrained_modelopt(models, tmp_path / "megatron", show_progress=False)
        if torch.distributed.get_rank() != 0:
            return
        weights, hf_config = _load(tmp_path / "megatron")
        expected, _ = _load(baseline)

        assert sorted(weights) == sorted(expected)
        payloads = [name for name, tensor in weights.items() if tensor.dtype == torch.uint8]
        # Q, K, V, O, gate, up and down of both layers.
        assert len(payloads) == 14
        for name, tensor in weights.items():
            assert torch.equal(tensor, expected[name]), name
        quantization = hf_config["quantization_config"]
        assert quantization["quant_algo"] == "MIXED_PRECISION"
        assert quantization["quantized_layers"]["model.layers.0.mlp.down_proj"]["quant_algo"] == (
            "IQ2_S"
        )
