# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Path-rebound shell fixtures, not image installation or source-verifier verdicts."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "common/print_sha.sh"
REPOSITORIES = ("Megatron-Bridge", "Megatron-LM", "NeMo", "DeepEP", "Run")
GIT_SHIM = r'''import hashlib
import sys
from pathlib import Path

root, command = sys.argv[2:4]
name = Path(root).name
if command == "rev-parse":
    print("true")
elif command == "log":
    print(hashlib.sha256(name.encode()).hexdigest()[:40] + "|2026-12-08|Fixture revision")
elif command == "config":
    print("https://github.com/example/" + name + ".git")
else:
    sys.exit(2)
'''
VERIFIER = r'''import json
import os
import sys
from pathlib import Path

if os.environ.get("FAIL_VERIFIER"):
    sys.exit(42)
Path(sys.argv[2]).write_text(json.dumps({"verified": True}))
'''


class RevisionReportTests(unittest.TestCase):
    """Execute the report script with isolated paths and deterministic Git metadata."""

    def run_report(self, *, failure="", missing="", rank="0"):
        """Return the exit, reports and file-move log from one isolated shell run."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            opt = root / "opt"
            for name in (*REPOSITORIES, "NeMo-FW"):
                if name != missing:
                    (opt / name).mkdir(parents=True)
            (opt / "NeMo-FW/bridge_source.py").write_text(VERIFIER)
            binary = root / "bin"
            binary.mkdir()
            (binary / "python").symlink_to(sys.executable)
            self.write_command(binary / "git", GIT_SHIM)
            real_jq = shutil.which("jq")
            real_mv = shutil.which("mv")
            self.assertIsNotNone(real_jq, "The shell report requires jq")
            self.assertIsNotNone(real_mv, "The shell report requires mv")
            for name, executable in (("jq", real_jq), ("mv", real_mv)):
                self.write_command(
                    binary / name,
                    "import os, sys\nfrom pathlib import Path\n"
                    + ("Path(os.environ['MOVE_LOG']).write_text('moved')\n" if name == "mv" else "")
                    + f"if os.environ.get('FAIL_COMMAND') == {name!r}: sys.exit(4)\n"
                    + f"os.execv({executable!r}, [{executable!r}, *sys.argv[1:]])\n",
                )
            # Rebind fixed container paths only; all shell control flow is unchanged.
            script = root / "print_sha.sh"
            script.write_text(SCRIPT.read_text().replace("/opt/", str(opt) + "/"))
            output = root / "revisions.json"
            move_log = root / "move.log"
            environment = {
                **os.environ,
                "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                "SLURM_PROCID": rank,
                "FAIL_COMMAND": failure,
                "FAIL_VERIFIER": "1" if failure == "verifier" else "",
                "MOVE_LOG": str(move_log),
            }
            result = subprocess.run(
                ["bash", str(script), str(output)], env=environment, text=True, capture_output=True
            )
            rows = json.loads(output.read_text()) if output.exists() else None
            provenance = output.with_suffix(".bridge_source.json")
            return result, rows, provenance.exists(), move_log.exists()

    @staticmethod
    def write_command(path, content):
        """Write a command shim using this test's Python interpreter."""
        path.write_text(f"#!{sys.executable}\n" + content)
        path.chmod(0o755)

    def test_all_documented_repositories_have_full_revisions(self):
        """Every shipped checkout, including NeMo and Run, has a full revision row."""
        result, rows, provenance, _ = self.run_report()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({row["repo_name"] for row in rows}, set(REPOSITORIES))
        self.assertEqual(len(rows), len(REPOSITORIES))
        for row in rows:
            with self.subTest(repository=row["repo_name"]):
                self.assertEqual(
                    row["commit_sha"], hashlib.sha256(row["repo_name"].encode()).hexdigest()[:40]
                )
                self.assertEqual(row["error"], "")
                self.assertTrue(row["commit_url"].endswith("/commit/" + row["commit_sha"]))
        self.assertTrue(provenance)
        self.assertIn("JSON report saved", result.stdout)

    def test_missing_repository_has_an_explicit_error(self):
        """An absent checkout stays distinguishable from a resolved revision."""
        result, rows, _, _ = self.run_report(missing="DeepEP")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = next(row for row in rows if row["repo_name"] == "DeepEP")
        self.assertEqual(row["commit_sha"], "")
        self.assertEqual(row["error"], "Path not found or not a git repo")

    def test_failed_json_append_does_not_move_or_report_success(self):
        """A jq error must fail the script before publication of a partial report."""
        result, rows, _, moved = self.run_report(failure="jq")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(rows, [])
        self.assertFalse(moved)
        self.assertNotIn("JSON report saved", result.stdout)

    def test_failed_report_move_does_not_report_success(self):
        """Failure to replace the report is not a successful JSON write."""
        result, _, _, _ = self.run_report(failure="mv")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("JSON report saved", result.stdout)

    def test_source_verifier_failure_preserves_revision_report(self):
        """Write repository rows while preserving the source-verification failure."""
        result, rows, provenance, moved = self.run_report(failure="verifier")
        self.assertEqual(result.returncode, 42)
        self.assertEqual({row["repo_name"] for row in rows}, set(REPOSITORIES))
        self.assertFalse(provenance)
        self.assertTrue(moved)

    def test_nonzero_rank_does_not_write_reports(self):
        """Only the reporting rank writes provenance or repository rows."""
        result, rows, provenance, moved = self.run_report(rank="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(rows)
        self.assertFalse(provenance)
        self.assertFalse(moved)


if __name__ == "__main__":
    unittest.main()
