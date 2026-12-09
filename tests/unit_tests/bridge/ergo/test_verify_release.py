# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Check partitioned hashing against a real Git tree of synthetic LFS pointers."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from examples.bridge.ergo.verify_release import verify


class TestReleaseVerification(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.repo = Path(scratch.name) / "release"
        self.repo.mkdir()
        self.parts = Path(scratch.name) / "parts"
        self.parts.mkdir()
        self.payloads = {
            "s0.safetensors": b"zero" * 32,
            "s1.safetensors": b"one" * 32,
            "tokenizer.model": b"tokens",
        }
        for name, data in self.payloads.items():
            sha = hashlib.sha256(data).hexdigest()
            (self.repo / name).write_text(
                f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {len(data)}\n"
            )
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ):
            (self.repo / name).write_text("{}")
        (self.repo / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "s0.safetensors", "y": "s1.safetensors"}})
        )
        git = [
            "git",
            "-C",
            str(self.repo),
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgSign=false",
        ]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run(
            [
                *git,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "Synthetic manifest",
            ],
            check=True,
        )
        for name, data in self.payloads.items():
            (self.repo / name).write_bytes(data)

    def test_all_files_are_hashed_once_and_merge_is_metadata_only(self):
        read = []
        digest = hashlib.file_digest

        def track(source, algorithm):
            read.append(Path(source.name).name)
            return digest(source, algorithm)

        with patch.object(hashlib, "file_digest", side_effect=track):
            self.assertFalse(verify(self.repo)["sha256_verified"])
            self.assertEqual(read, [])
            # Four workers for three payloads also exercises an empty partition.
            for i in range(4):
                result = verify(self.repo, True, part=i, parts=4)
                (self.parts / f"part-{i}.json").write_text(json.dumps(result))
            result = verify(self.repo, parts=4, merge_parts=self.parts)
        self.assertTrue(result["sha256_verified"])
        self.assertCountEqual(read, self.payloads.keys())
        receipt = self.parts / "part-0.json"
        report = json.loads(receipt.read_text())
        report["verified_files"] = {}
        receipt.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            verify(self.repo, parts=4, merge_parts=self.parts)
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.repo, parts=4, merge_parts=self.parts)

    def test_corrupt_and_incomplete_downloads(self):
        shard = self.repo / "s0.safetensors"
        shard.write_bytes(b"x" * shard.stat().st_size)
        self.assertFalse(verify(self.repo)["sha256_verified"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify(self.repo, True, part=0, parts=3)
        shard.write_bytes(b"x")
        with patch.object(hashlib, "file_digest", side_effect=AssertionError("premature read")):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify(self.repo, True, part=1, parts=3)


class TestScratchPreflight(unittest.TestCase):
    def test_required_space_uses_unpacked_experts_and_excludes_router_bias_moments(self):
        import numpy as np
        from safetensors.numpy import save_file

        from examples.bridge.ergo.verify_export import preflight

        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            name = "layers.1.feed_forward.up_proj"
            weights = {
                name: np.zeros((2, 3, 16), dtype=np.uint8),
                name + "_scale": np.zeros((2, 3, 1), dtype=np.uint8),
                "tok_embeddings.weight": np.zeros((2, 3), dtype=np.float32),
                "layers.1.feed_forward.router_bias": np.zeros(2, dtype=np.float32),
            }
            save_file(weights, directory / "model.safetensors")
            (directory / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {
                            "total_size": sum(weight.nbytes for weight in weights.values())
                        },
                        "weight_map": dict.fromkeys(weights, "model.safetensors"),
                    }
                )
            )
            export_size = 192 * 2 + (6 + 2) * 4
            native_size = (192 + 6) * 12 + 2 * 4
            for mode, required in (
                ("export", export_size),
                ("checkpoint-and-export", native_size + export_size),
                ("checkpoint-then-export", native_size),
            ):
                with self.subTest(mode=mode), patch("shutil.disk_usage") as disk_usage:
                    disk_usage.return_value = SimpleNamespace(free=required)
                    report = preflight(directory, directory, mode)
                    self.assertEqual(report["required_free_bytes"], required)
                    self.assertEqual(report["export_tensor_bytes"], export_size)
                    self.assertEqual(report["checkpoint_tensor_bytes"], native_size)
                    disk_usage.assert_called_once_with(directory)
                    disk_usage.return_value = SimpleNamespace(free=required - 1)
                    with self.assertRaisesRegex(ValueError, "Insufficient scratch space"):
                        preflight(directory, directory, mode)
