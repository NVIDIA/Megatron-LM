# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bounded H3 conversion tests using real safetensors and native torch DCP."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from examples.dit.minimax_h3.checkpoint_mapping import (
    FP32_PREFIXES,
    ORIGINAL_CONFIG_FIELDS,
    build_h3_plan,
    original_mapping,
    parameter_shapes,
)
from examples.dit.minimax_h3.convert_checkpoint import (
    convert_h3_checkpoint,
    dim0_slice,
    transformed_upstream_slice,
    validate_native_model,
)

CONFIG = {
    "_class_name": "MiniMaxH3Transformer3DModel",
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 16,
    "num_layers": 1,
    "num_refiner_layers": 1,
    "ffn_dim": 24,
    "in_channels": 2,
    "audio_in_channels": 2,
    "patch_size": [1, 2, 2],
    "text_dim": 8,
    "freq_dim": 4,
    "time_embed_hidden_dim": 16,
    "time_embed_dim": 8,
    "rope_freq_dim": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
}


def write_fixture(root):
    root.mkdir()
    (root / "config.json").write_text(json.dumps(CONFIG))
    state = {}
    for index, (key, shape) in enumerate(parameter_shapes(CONFIG).items()):
        dtype = torch.float32 if key.startswith(FP32_PREFIXES) else torch.bfloat16
        state[key] = (torch.arange(torch.Size(shape).numel()).reshape(shape) / 128 + index).to(
            dtype
        )
    save_file(state, str(root / "diffusion_pytorch_model.safetensors"))
    return state


def write_original_fixture(root, source_state):
    root.mkdir()
    config = {
        ORIGINAL_CONFIG_FIELDS.get(k, k): v for k, v in CONFIG.items() if not k.startswith("_")
    }
    config["_class_name"] = "MiniMaxH3DiTModel"
    config.pop("rope_theta")
    (root / "config.json").write_text(json.dumps(config))
    state = {}
    for target, tensor in source_state.items():
        name, transform = original_mapping(target)
        if transform == "identity":
            state[name] = tensor
        elif transform == "swap_gate_value_halves":
            up, gate = tensor.chunk(2, dim=0)
            state[name] = torch.cat((gate, up), dim=0)
        elif transform.endswith("_0"):
            prefix = target.removesuffix("to_q.weight")
            qkv = [
                source_state[prefix + item + ".weight"].reshape(2, 8, -1)
                for item in ("to_q", "to_k", "to_v")
            ]
            state[name] = torch.stack(qkv, dim=1).reshape(48, -1)
    state["rope.inv_freq"] = torch.ones(1)
    save_file(state, str(root / "model.safetensors"))
    return state


def distributed_convert_worker(rank, root):
    import torch.distributed as dist

    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(root / "gloo_init").as_uri()
    )
    try:
        convert_h3_checkpoint(root / "source", root / "sharded")
    finally:
        dist.destroy_process_group()


class H3CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.state = write_fixture(self.source)

    def test_native_model_and_header_coverage(self):
        plan = build_h3_plan(self.source)
        native = validate_native_model(plan)
        self.assertEqual(native["parameters"], len(self.state))
        self.assertEqual(native["numel"], sum(t.numel() for t in self.state.values()))
        self.assertEqual(plan["mapping"], {key: key for key in self.state})
        self.assertTrue(
            plan["source"]["shards"]["diffusion_pytorch_model.safetensors"]["header_sha256"]
        )

    def test_rejects_wrong_key_shape_and_precision(self):
        for mutation in ("missing", "unexpected", "shape", "dtype"):
            state = self.state.copy()
            key = "proj_in.weight"
            if mutation == "missing":
                del state[key]
            elif mutation == "unexpected":
                state["unrecognized.weight"] = torch.ones(1)
            elif mutation == "shape":
                state[key] = state[key][:1]
            else:
                state[key] = state[key].bfloat16()
            save_file(state, str(self.source / "diffusion_pytorch_model.safetensors"))
            with self.assertRaises(ValueError):
                build_h3_plan(self.source)

    def test_official_row_transforms_include_partial_heads_and_halves(self):
        original = self.root / "original"
        write_original_fixture(original, self.state)
        plan = build_h3_plan(self.source, original)
        self.assertFalse(plan["upstream_payload_verified"])
        with safe_open(str(original / "model.safetensors"), framework="pt") as handle:
            for target, reference in self.state.items():
                key, transform = original_mapping(target)
                for rank in range(3):
                    start, end = dim0_slice(reference.shape[0], rank, 3)
                    if start == end:
                        continue
                    actual = transformed_upstream_slice(handle, key, transform, start, end, CONFIG)
                    self.assertTrue(torch.equal(actual, reference[start:end]), (target, rank))
        self.assertEqual([dim0_slice(2, r, 4) for r in range(4)], [(0, 1), (1, 2), (2, 2), (2, 2)])

    def test_native_dcp_roundtrip_and_no_overwrite(self):
        original, output = self.root / "original", self.root / "native"
        write_original_fixture(original, self.state)
        report = convert_h3_checkpoint(self.source, output, original)
        self.assertTrue(report["upstream_payload_verified"])
        self.assertEqual((output / "latest_checkpointed_iteration.txt").read_text(), "0\n")
        loaded = {
            "model": {key: torch.empty_like(value) for key, value in self.state.items()},
            "args": None,
            "iteration": None,
            "checkpoint_version": None,
            "num_floating_point_operations_so_far": None,
        }
        dcp.load(loaded, checkpoint_id=output / "iter_0000000")
        self.assertEqual(loaded["iteration"], 0)
        self.assertEqual(loaded["checkpoint_version"], 3.1)
        for key, tensor in self.state.items():
            self.assertTrue(torch.equal(loaded["model"][key], tensor), key)
            self.assertEqual(loaded["model"][key].dtype, tensor.dtype)
        self.assertFalse(hasattr(loaded["args"], "optimizer"))
        with self.assertRaises(FileExistsError):
            convert_h3_checkpoint(self.source, output)

    def test_two_rank_dim0_checkpoint_reshards_to_single_process(self):
        import torch.multiprocessing as mp

        mp.spawn(distributed_convert_worker, args=(str(self.root),), nprocs=2, join=True)
        loaded = {"model": {key: torch.empty_like(value) for key, value in self.state.items()}}
        dcp.load(loaded, checkpoint_id=self.root / "sharded/iter_0000000")
        for key, tensor in self.state.items():
            self.assertTrue(torch.equal(loaded["model"][key], tensor), key)
        report = json.loads((self.root / "sharded/minimax_h3_conversion.json").read_text())
        self.assertEqual(report["conversion_world_size"], 2)
        self.assertEqual(report["native_validation"]["parameters"], len(self.state))

    def test_rejects_changed_upstream_payload_without_tracker(self):
        original, output = self.root / "original", self.root / "native"
        state = write_original_fixture(original, self.state)
        state["condition_proj.weight"] = state["condition_proj.weight"] + 1
        save_file(state, str(original / "model.safetensors"))
        with self.assertRaisesRegex(ValueError, "payload mismatch"):
            convert_h3_checkpoint(self.source, output, original)
        self.assertFalse((output / "latest_checkpointed_iteration.txt").exists())


if __name__ == "__main__":
    unittest.main()
