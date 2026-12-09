# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify checkpoint cleanup on a synthetic native layout and preserve unrelated files."""

import tempfile
import unittest
from pathlib import Path

from examples.bridge.ergo.checkpoint_retention import (
    mark_checkpoint,
    remove_checkpoint,
    verify_checkpoint,
)


class TestCheckpointRetention(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run = Path(scratch.name) / "full-run"
        self.run.mkdir()
        self.job = "123"
        self.checkpoint = mark_checkpoint(self.run, self.job)
        self.marker = self.run / ".ergo-step1-owner-123.json"
        self.step = self.checkpoint / "iter_0000001"
        self.step.mkdir()
        self.latest = self.checkpoint / "latest_checkpointed_iteration.txt"
        self.latest.write_text("1")
        (self.checkpoint / "latest_train_state.pt").write_bytes(b"native state")
        for name in (
            ".metadata",
            "run_config.yaml",
            "train_state.pt",
            "__0_0.distcp",
            "__1_0.distcp",
        ):
            (self.step / name).write_bytes(b"synthetic")
        self.shard = self.step / "__0_0.distcp"
        self.metrics = self.run / "control" / "metrics.json"
        self.metrics.parent.mkdir()
        self.metrics.write_text("metrics")

    def test_removes_only_verified_step_and_preserves_receipt_and_metrics(self):
        self.assertEqual(verify_checkpoint(self.run, self.job), self.checkpoint)
        self.assertEqual(remove_checkpoint(self.run, self.job), self.checkpoint)
        self.assertFalse(self.checkpoint.exists())
        self.assertTrue(self.marker.is_file())
        self.assertEqual(self.metrics.read_text(), "metrics")

    def assert_refused(self):
        with self.assertRaises((OSError, ValueError)):
            remove_checkpoint(self.run, self.job)
        self.assertEqual(self.shard.read_bytes(), b"synthetic")
        self.assertEqual(self.metrics.read_text(), "metrics")

    def test_missing_marker(self):
        self.marker.unlink()
        self.assert_refused()

    def test_other_job_cannot_remove_or_adopt_existing_checkpoint(self):
        self.job = "124"
        with self.assertRaises(FileExistsError):
            mark_checkpoint(self.run, self.job)
        self.assert_refused()

    def test_copied_marker_cannot_authorize_replacement_directory(self):
        self.checkpoint.rename(self.run / "original")
        self.checkpoint.mkdir()
        self.step.mkdir()
        self.shard.write_bytes(b"synthetic")
        self.assert_refused()
        self.assertTrue((self.run / "original" / "iter_0000001" / self.shard.name).is_file())

    def test_wrong_latest_iteration(self):
        self.latest.write_text("2\n")
        self.assert_refused()

    def test_additional_iteration(self):
        (self.checkpoint / "iter_0000002").mkdir()
        self.assert_refused()

    def test_unexpected_file_in_step(self):
        note = self.step / "user-note"
        note.write_text("retain")
        self.assert_refused()
        self.assertEqual(note.read_text(), "retain")

    def test_symlinks_at_any_checked_boundary(self):
        for path in (self.run, self.marker, self.checkpoint, self.step, self.latest, self.shard):
            with self.subTest(path=path):
                target = self.run.parent / "retained"
                path.rename(target)
                path.symlink_to(target, target_is_directory=target.is_dir())
                try:
                    self.assert_refused()
                finally:
                    path.unlink()
                    target.rename(path)


if __name__ == "__main__":
    unittest.main()
