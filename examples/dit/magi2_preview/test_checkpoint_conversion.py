# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bounded CPU checks for MAGI-2 Preview checkpoint layout and lazy DCP writing.

These tests do not construct a transformer or allocate full model tensors.
Run explicitly with unittest; their presence does not imply they were executed.
"""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .checkpoint_mapping import (
    build_conversion_plan,
    read_architecture,
    read_headers,
    source_tensor_specs,
)


def official_architecture():
    """Independent transcription of released MAGI-2 Preview JSON values."""
    return {
        "num_layers": 40,
        "hidden_size": 3072,
        "head_dim": 128,
        "num_query_groups": 24,
        "video_in_channels": 48,
        "audio_in_channels": 64,
        "text_in_channels": 5120,
        "params_dtype": "bfloat16",
        "mm_layers": [0, 1, 38, 39],
        "activation_type": "swiglu7",
        "intermediate_factor": 4,
        "attn_softcap": -1.0,
        "attn_gating": {"enable": True},
        "attn_sinks": {"enable": True, "sink_token_num": 1},
        "mhc_config": {"enable": True, "num_stream": 4, "alpha_init": 0.01},
        "moe_config": {
            "num_experts": 256,
            "top_k": 6,
            "score_func": "sigmoid",
            "route_norm": True,
            "route_scale": 4.9,
            "moe_layers": list(range(2, 38)),
            "expert_intermediate_size": 1280,
            "shared_expert_intermediate_size": 1280,
            "modality_specific_expert_intermediate_size": 1280,
            "num_heads": 12,
        },
    }


class CheckpointLayoutTest(unittest.TestCase):
    def test_released_header_shapes(self):
        """Compare independent real MAGI-2 Preview header facts."""
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "preview.json"
            config.write_text(json.dumps({"arch_config": official_architecture()}))
            architecture = read_architecture(config)["architecture"]
            self.assertEqual(architecture["ffn_hidden_size"], 8192)
            tensors = source_tensor_specs(architecture)
            self.assertEqual(len(tensors), 1371)
            self.assertEqual(tensors["pre_adapter.rope.bands"]["shape"], [16])
            self.assertEqual(
                tensors["block.layers.2.mlp.moe_mlp.W_gate"]["shape"], [3072, 256, 1280]
            )
            self.assertEqual(tensors["block.layers.2.mlp.pre_norm.weight"]["shape"], [9216])
            self.assertEqual(
                tensors["block.layers.0.mlp.up_gate_proj.weight"]["shape"], [49152, 3072]
            )
            self.assertEqual(
                tensors["post_adapter.final_linear_video.weight"]["shape"], [48, 12288]
            )

    def test_preview_expert_projection_fqns_preserve_source_layout(self):
        """Source W_gate/up/down map to native child weights without transposition."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"arch_config": official_architecture()}))
            architecture = read_architecture(path)["architecture"]
            tensors = source_tensor_specs(architecture)
            with patch(
                "examples.dit.magi2_preview.checkpoint_mapping.read_headers",
                return_value={"tensors": tensors},
            ):
                plan = build_conversion_plan(directory, path)
            self.assertEqual(plan["version"], 2)
            self.assertEqual(plan["native_parameter_layout"], "expert_projection_units_v2")
            self.assertEqual(len(plan["mapping"]), 1370)
            self.assertEqual(plan["parameter_count"], 113_934_732_336)
            for layer in range(2, 38):
                prefix = f"block.layers.{layer}.mlp.moe_mlp."
                for old, new, shape in (
                    ("W_gate", "gate_proj.weight", [3072, 256, 1280]),
                    ("W_up", "up_proj.weight", [3072, 256, 1280]),
                    ("W_down", "down_proj.weight", [3072, 1280, 256]),
                ):
                    self.assertNotIn(prefix + old, plan["mapping"])
                    info = plan["mapping"][prefix + new]
                    self.assertEqual(info["source_key"], prefix + old)
                    self.assertEqual(info["shape"], shape)
                    self.assertEqual(info["dtype"], "BF16")
                    self.assertEqual(info["transform"], "identity")

    def test_rejects_unsupported_router_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = official_architecture()
            config["moe_config"]["num_heads"] = 6
            path.write_text(json.dumps({"arch_config": config}))
            with self.assertRaisesRegex(ValueError, "num_heads"):
                read_architecture(path)

    def test_rejects_incomplete_checkpoint(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file({"unrelated.weight": torch.zeros(2, 2)}, root / "model.safetensors")
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 16},
                        "weight_map": {"unrelated.weight": "model.safetensors"},
                    }
                )
            )
            config = root / "config.json"
            config.write_text(json.dumps({"arch_config": official_architecture()}))
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                build_conversion_plan(root, config)


class StreamingDCPTest(unittest.TestCase):
    def test_chunked_payload_roundtrip_and_effective_router_bias(self):
        """Use real DCP save/load for lazy slices, sink reshape, buffers and nested FQNs."""
        import torch
        import torch.distributed.checkpoint as dcp
        from safetensors.torch import save_file

        from .convert_checkpoint import make_streaming_planner

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = {
                "matrix": torch.arange(56, dtype=torch.float32).reshape(7, 8),
                "attention.sinks": torch.tensor([[0.2, -0.3, 0.4]], dtype=torch.float32),
                "router.expert_bias": torch.tensor([-1.0, -2.0, -3.0]),
                "router.expert_bias_ema": torch.tensor([1.0, 2.0, 3.0]),
            }
            for index, name in enumerate(("gate", "up", "down")):
                source[f"moe.W_{name}"] = (
                    torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) + index
                ).bfloat16()
            save_file(source, root / "model.safetensors")
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {
                            "total_size": sum(x.numel() * x.element_size() for x in source.values())
                        },
                        "weight_map": {key: "model.safetensors" for key in source},
                    }
                )
            )
            mapping = {
                "matrix": {
                    "shape": [7, 8],
                    "dtype": "F32",
                    "kind": "parameter",
                    "source_key": "matrix",
                    "transform": "identity",
                },
                "attention.core_attention.softmax_offset": {
                    "shape": [3],
                    "dtype": "F32",
                    "kind": "parameter",
                    "source_key": "attention.sinks",
                    "transform": "squeeze_sink",
                },
                "router.expert_bias": {
                    "shape": [3],
                    "dtype": "F32",
                    "kind": "buffer",
                    "source_key": "router.expert_bias_ema",
                    "transform": "ema_router_bias",
                },
                "router.expert_bias_ema": {
                    "shape": [3],
                    "dtype": "F32",
                    "kind": "buffer",
                    "source_key": "router.expert_bias_ema",
                    "transform": "identity",
                },
            }
            for name in ("gate", "up", "down"):
                mapping[f"moe.{name}_proj.weight"] = {
                    "shape": [2, 3, 4],
                    "dtype": "BF16",
                    "kind": "parameter",
                    "source_key": f"moe.W_{name}",
                    "transform": "identity",
                }
            planner = make_streaming_planner(
                {"source": read_headers(root), "mapping": mapping}, 0, 1, 64
            )
            destination = root / "dcp"
            metadata = dcp.save(
                {"args": argparse.Namespace(tag="streaming-test"), "iteration": 0},
                storage_writer=dcp.FileSystemWriter(
                    destination, single_file_per_rank=False, thread_count=1, per_thread_copy_ahead=0
                ),
                planner=planner,
            )
            expected = {
                "matrix": source["matrix"],
                "attention.core_attention.softmax_offset": source["attention.sinks"].flatten(),
                "router.expert_bias": source["router.expert_bias_ema"],
                "router.expert_bias_ema": source["router.expert_bias_ema"],
            }
            for name in ("gate", "up", "down"):
                expected[f"moe.{name}_proj.weight"] = source[f"moe.W_{name}"]
            restored = {
                "model": {key: torch.empty_like(value) for key, value in expected.items()},
                "iteration": -1,
            }
            dcp.load(restored, checkpoint_id=destination)
            self.assertEqual(restored["iteration"], 0)
            for key, value in expected.items():
                self.assertTrue(torch.equal(restored["model"][key], value), key)
            self.assertEqual(len(metadata.state_dict_metadata["model.matrix"].chunks), 4)
            self.assertEqual(metadata.planner_data["model.matrix"], ("model", "matrix"))
            self.assertNotIn("model", metadata.state_dict_metadata)


if __name__ == "__main__":
    unittest.main()
