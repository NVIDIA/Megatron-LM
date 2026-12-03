# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for the exporter routing and BF16 export of examples/post_training/modelopt/export.py."""

import json
from types import SimpleNamespace

import torch

from examples.post_training.modelopt import export as export_example
from tests.unit_tests.test_utilities import Utils


class TestModelOptExportExample:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_speculative_module_on_last_rank_routes_every_rank(self):
        # Only the last pipeline stage holds the EAGLE module; every rank must pick ModelOpt.
        chunk = torch.nn.Linear(4, 4)
        if Utils.rank == Utils.world_size - 1:
            chunk.eagle_module = torch.nn.Linear(4, 4)
        args = SimpleNamespace(
            modelopt_megatron_exporter=False,
            export_extra_modules=False,
            export_vllm_fq=False,
            pretrained_model_name="unused",
        )

        route = export_example.export_route([chunk], args, trust_remote_code=False)

        assert route.reason == "the checkpoint has a speculative-decoding module"
        assert route.speculative
        assert not route.quantized

    def test_bf16_export_drops_quant_config_and_keeps_quantizer_files(self, tmp_path):
        class FakeBridge:
            """Writes what Megatron-Bridge's save_hf_pretrained writes for a pre-quantized source."""

            def save_hf_pretrained(self, model, path):
                config = {"architectures": ["LlamaForCausalLM"], "quantization_config": {}}
                (path / "config.json").write_text(json.dumps(config))
                (path / "hf_quant_config.json").write_text("{}")
                torch.save({"input_quantizer._amax": torch.ones(())}, path / "quantizer_state.pth")
                (path / "quant_recipe.yaml").write_text("format: modelopt_quantizer_recipe\n")

        export_example.export_bf16(FakeBridge(), [torch.nn.Linear(4, 4)], tmp_path, vllm_fq=True)

        if Utils.rank == 0:
            config = json.loads((tmp_path / "config.json").read_text())
            assert config == {"architectures": ["LlamaForCausalLM"]}
            assert not (tmp_path / "hf_quant_config.json").exists()
            assert (tmp_path / "quantizer_state.pth").exists()
            assert (tmp_path / "quant_recipe.yaml").exists()
