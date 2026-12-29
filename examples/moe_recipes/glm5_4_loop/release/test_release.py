# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only command and layout regression checks. Run with python3 test_release.py."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import run
else:
    import run


def _worker(arguments, env=None):
    opts = run.parser().parse_args(shlex.split(arguments))
    return run.worker(opts, env or {})


def _flags(arguments):
    command, _, _ = _worker(arguments + " --dry-run")
    flags = {}
    for value in command[command.index("pretrain_hybrid.py") + 1 :]:
        if value.startswith("--"):
            name = value[2:]
            if name in flags:
                raise AssertionError(f"Duplicate option {value}")
            flags[name] = []
        else:
            flags[name].append(value)
    return flags


class TestReleaseRecipes(unittest.TestCase):
    """Check resolved native flags independently of how the recipes are composed."""

    def test_pp7_geometry(self):
        flags = _flags("pp7 128k epco --profile")
        self.assertEqual(flags["pipeline-model-parallel-size"], ["7"])
        self.assertEqual(flags["profile-ranks"], [str(r) for r in range(0, 224, 32)])
        self.assertEqual(flags["expert-model-parallel-size"], ["32"])
        self.assertEqual(flags["context-parallel-size"], ["32"])
        self.assertEqual(flags["global-batch-size"], ["64"])
        self.assertEqual(flags["loop-ring-mtp-split-depth"], ["3"])
        self.assertEqual(flags["microbatch-group-size-per-virtual-pipeline-stage"], ["8"])
        self.assertEqual(flags["loop-ring-recompute-plan"], ["/".join(["nnnn"] * 7)])
        self.assertEqual(flags["recompute-modules"], ["layernorm"])
        self.assertEqual(flags["offload-modules"], ["fused_moe_op"])
        self.assertIn("accumulate-allreduce-grads-in-fp32", flags)
        self.assertNotIn("grad-reduce-in-bf16", flags)
        self.assertNotIn("loop-recompute", flags)
        trunk = flags["hybrid-layer-pattern"][0].split("/")[0].split("|")
        self.assertEqual(len(trunk), 21)
        self.assertEqual([sum(map(len, trunk[i : i + 7])) for i in (0, 7, 14)], [52, 56, 48])
        self.assertEqual(trunk[-1], "")
        even = _flags("pp7 128k epco --layout even --selective")
        chunks = even["hybrid-layer-pattern"][0].split("/")[0].split("|")
        self.assertEqual(chunks[7:14], ["DE" * 4] * 7)
        self.assertEqual([len(c) // 2 for c in chunks[14:]], [4, 3, 4, 4, 6, 3, 0])
        self.assertEqual(even["loop-ring-mtp-split-depth"], ["6"])
        self.assertEqual(even["recompute-modules"], ["layernorm", "mla_up_proj"])
        self.assertEqual(flags["loop-ring-recompute-plan"], even["loop-ring-recompute-plan"])
        for args in ("pp7 4k epco", "pp7 128k mok", "pp7 128k epco --rank 224"):
            with self.assertRaises(ValueError):
                _worker(args + " --dry-run")

    def test_tracking(self):
        opts = "pp7 128k epco --wandb-project p --wandb-entity e --wandb-exp-name name-1"
        flags = _flags(opts)
        self.assertEqual(flags["wandb-run-id"], ["name-1"])
        self.assertEqual(flags["wandb-exp-name"], flags["wandb-run-id"])
        _, env, _ = _worker(opts + " --dry-run")
        self.assertEqual(env["WANDB_MODE"], "offline")
        self.assertEqual([env["WANDB_DIR"]], flags["wandb-save-dir"])
        with self.assertRaises(ValueError):
            _worker(opts + " --dry-run", {"WANDB_MODE": "disabled"})
        with self.assertRaises(ValueError):
            _worker("pp7 128k epco --dry-run --wandb-project p")

    def test_contexts(self):
        contexts = [
            ("4k", 4096, 3969, 2048, 4096, 2),
            ("128k", 131072, 126977, 64, 4096, 4),
            ("1m", 1048576, 1015809, 8, 16384, 2),
        ]
        for sequence, length, valid, batch, rows, pp1_cp in contexts:
            for schedule in ("pp1", "pp4"):
                for backend in ("mok", "epco"):
                    cli = f"{schedule} {sequence} {backend}"
                    with self.subTest(cli=cli):
                        flags = _flags(cli)
                        for key in (
                            "glm54-release-gate",
                            "accumulate-allreduce-grads-in-fp32",
                            (
                                "mtp-loss-early-backward"
                                if schedule == "pp1"
                                else "no-deallocate-pipeline-outputs"
                            ),
                        ):
                            self.assertEqual(flags[key], [])
                        for key in (
                            "glm54-release-accuracy",
                            "grad-reduce-in-bf16",
                            "profile",
                            "nvtx-ranges",
                        ):
                            self.assertNotIn(key, flags)
                        self.assertEqual(flags["main-grads-dtype"], ["fp32"])
                        self.assertEqual(flags["dsa-kernel-backend"], ["cudnn"])
                        self.assertNotIn("loop-dsa-backward", flags)
                        self.assertEqual(flags["train-iters"], ["32"])
                        self.assertEqual(flags["optimizer"], ["muon"])
                        self.assertEqual(flags["fp8-recipe"], ["mxfp8"])
                        self.assertEqual(flags["expert-model-parallel-size"], ["64"])
                        self.assertEqual(flags["expert-tensor-parallel-num-weight-shards"], ["1"])
                        self.assertEqual(flags["seq-length"], [str(length)])
                        self.assertEqual(flags["global-batch-size"], [str(batch)])
                        self.assertEqual(flags["max-seqlen-per-dp-cp-rank"], [str(rows)])
                        doc = json.loads(flags["varlen-mock-dataset-config-json"][0])
                        self.assertEqual((doc["min_seq_len"], doc["max_seq_len"]), (valid, valid))
                        self.assertEqual(
                            flags["context-parallel-size"],
                            [str(pp1_cp) if schedule == "pp1" else "64"],
                        )
                        self.assertEqual("gtp-visit-prefetch" in flags, schedule == "pp1")
                        self.assertEqual(
                            flags["cuda-graph-impl"],
                            ["none" if cli.startswith("pp1 1m") else "full_iteration"],
                        )
                        self.assertEqual(
                            "expert-only-grad-reduce-overlap" in flags,
                            schedule == "pp1" and sequence != "1m",
                        )
                        self.assertNotIn("overlap-param-gather", flags)
                        self.assertEqual("moe-single-grouped-weight" in flags, backend == "epco")
                        config = json.loads(flags["moe-megakernel-backend-config"][0])
                        if backend == "epco":
                            self.assertEqual(config, {"max_tokens_per_rank": rows})
                            self.assertEqual(flags["moe-flex-dispatcher-backend"], ["ncclep"])
                            self.assertNotIn("moe-router-padding-for-quantization", flags)
                        else:
                            macro = (
                                40960
                                if sequence != "1m"
                                else (131072 if schedule == "pp1" else 16384)
                            )
                            self.assertEqual(config["macrobatch_size"], macro)
                            self.assertEqual(flags["moe-hybridep-routing-map-mode"], ["bool"])

    def test_pp1_offload_and_reservation(self):
        base = _flags("pp1 1m epco")
        self.assertNotIn("fine-grained-activation-offloading", base)
        self.assertEqual(base["tensor-parallel-num-sequence-shards"], ["32"])
        for n in (16, 17):
            flags = _flags(f"pp1 1m epco --r2-live {n}")
            self.assertEqual(flags["loop-dp-live-tail-blocks"], ["0", "0", str(n), "0"])
            self.assertEqual(flags["offload-modules"], ["fused_moe_op"])
            self.assertEqual(flags["loop-kv-rebuild-mode"], ["prefetch"])
            self.assertEqual(flags["fine-grained-offloading-buffer-size-gib"], ["96"])
            self.assertTrue(base.items() <= flags.items())
        for n in (0, 8, 16, 32):
            flags = _flags(f"pp1 1m epco --reserved-sms {n}")
            conf = json.loads(flags["moe-megakernel-backend-config"][0])
            self.assertEqual(conf, {"max_tokens_per_rank": 16384, "reserved_sms": n})

    def test_ring_layouts(self):
        for layout, coda in [("balance", [9, 12, 3, 0]), ("margin", [8, 12, 4, 0])]:
            f = _flags(f"pp4 128k mok --layout {layout}")
            trunk, *drafts = f["hybrid-layer-pattern"][0].split("/")
            self.assertEqual([len(s) // 2 for s in trunk.split("|")], [6, 4, 8, 8] + [7] * 4 + coda)
            self.assertEqual(trunk.replace("|", ""), "D-" * 3 + "DE" * 75)
            self.assertEqual(drafts, ["DE"] * 7)
            self.assertEqual(f["loop-ring-mtp-split-depth"], ["5"])
            self.assertEqual(f["recompute-modules"], ["layernorm"])
        presets = [
            (1, "mok", 11, "", [3, 3, 3, 2]),
            (4, "mok", 12, "--macrobatch-size 131072", [3, 3, 4, 2]),
            (8, "epco", 16, "--selective", [4, 4, 5, 3]),
            (8, "epco", 20, "--kv-prefetch", [5, 5, 6, 4]),
            (8, "epco", 21, "--kv-prefetch", [6, 5, 6, 4]),
            (8, "epco", 24, "--kv-prefetch", [6, 5, 6, 7]),
            (8, "mok", 49, "--kv-prefetch", [13, 13, 13, 10]),
        ]
        for gtp, backend, n, switch, expected in presets:
            command = f"pp4 1m {backend} --gtp {gtp} {switch}"
            f = _flags(f"{command} --live {n}")
            matrix = f["loop-ring-live-tail-blocks"][0]
            self.assertEqual(_flags(f"{command} --live {matrix}"), f)
            self.assertEqual([sum(map(int, row.split(","))) for row in matrix.split("/")], expected)
            self.assertEqual(int(f["context-parallel-size"][0]) * gtp, 64)
            self.assertEqual("fine-grained-activation-offloading" in f, gtp > 1)
            self.assertEqual("loop-kv-rebuild-mode" in f, switch == "--kv-prefetch")
            if switch in ("--selective", "--kv-prefetch"):
                self.assertEqual(
                    f["loop-ring-live-recompute-modules"], ["layernorm", "mla_up_proj"]
                )
            if n == 12:
                config = json.loads(f["moe-megakernel-backend-config"][0])
                self.assertEqual(config["macrobatch_size"], 131072)
                self.assertEqual(config["minibatch_size"], 4096)
                self.assertEqual((config["fwd_num_comm_sms"], config["bwd_num_comm_sms"]), (48, 36))

    def test_gbs_sweep_changes_only_batch_size(self):
        for cli in (
            "pp1 1m epco --r2-live 16",
            "pp4 1m epco --gtp 8 --live 21 --kv-prefetch",
            "pp4 1m epco --gtp 8 --live 20 --kv-prefetch",
        ):
            control = _flags(cli + " --profile")
            for gbs in (8, 16, 32):
                variant = _flags(f"{cli} --gbs {gbs} --profile")
                self.assertEqual(variant, {**control, "global-batch-size": [str(gbs)]})
        with self.assertRaises(ValueError):
            _flags("pp1 4k epco --gbs 8")

    def test_terminal_capture(self):
        for cli, ranks in [
            ("pp1 4k mok", [0, 64]),
            ("pp1 128k epco", [0, 31, 64, 95]),
            ("pp1 1m epco", [0, 63, 64, 127]),
            ("pp4 1m mok", [0, 64, 128, 192]),
        ]:
            flags = _flags(cli + " --profile")
            self.assertEqual(flags["train-iters"], ["33"])
            self.assertEqual(flags["profile-step-start"], ["32"])
            self.assertEqual(flags["profile-step-end"], ["33"])
            self.assertEqual(flags["profile-ranks"], list(map(str, ranks)))
            self.assertEqual(flags["nvtx-ranges"], [])
            for rank in (1, ranks[-1]):
                command, env, unset = _worker(f"{cli} --profile --dry-run --rank {rank}")
                self.assertEqual(command[0] == "nsys", rank in ranks)
                self.assertEqual(env["NVTE_CPU_OFFLOAD_V1"], "1")
                self.assertEqual("NCCL_BUFFSIZE" in unset, cli.startswith("pp1"))

    def test_real_worker_environment(self):
        env = dict(
            RANK="64",
            LOCAL_RANK="0",
            LOCAL_WORLD_SIZE="4",
            WORLD_SIZE="256",
            MASTER_ADDR="localhost",
            MASTER_PORT="29500",
        )
        cli = "pp4 1m mok --profile --profile-ranks 63 64"
        command, exports, _ = _worker(cli, env)
        self.assertEqual(command[:2], ["nsys", "profile"])
        self.assertEqual(exports["NCCL_BUFFSIZE"], "1048576")
        self.assertIn("--capture-range=cudaProfilerApi", command)
        self.assertTrue(any(s.endswith("/nsys/rank64") for s in command))
        for invalid in (dict(WORLD_SIZE="16"), dict(LOCAL_RANK="1"), dict(MASTER_ADDR="")):
            with self.assertRaises(ValueError):
                _worker(cli, {**env, **invalid})

    def test_dry_run_has_no_filesystem_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "path with spaces"
            with patch.dict(os.environ, {"GLM_RUN_DIR": str(output)}):
                text = subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        run.__file__,
                        "pp1",
                        "1m",
                        "epco",
                        "--dry-run",
                        "--rank",
                        "0",
                        "--r2-live",
                        "16",
                        "--profile",
                    ],
                    text=True,
                    cwd=tmp,
                )
            self.assertIn(f"--output={output.resolve()}/nsys/rank0", shlex.split(text))
            self.assertFalse(output.exists())

    def test_reject_incompatible_settings(self):
        for bad in (
            "pp1 1m mok --r2-live 16",
            "pp1 1m epco --r2-live 29",
            "pp1 4k epco --reserved-sms 8",
            "pp4 1m epco --gtp 4 --macrobatch-size 16384",
            "pp4 128k epco --gtp 4",
            "pp1 1m mok --profile-ranks 4",
            "pp4 1m mok --live 0,0,0,1/0,0,0,1/0,0,0,1/0,0,0,1",
            "pp4 1m mok --live 999",
            "pp1 128k mok --profile --profile-ranks 0 0",
            "pp1 1m epco --profile --profile-ranks 256",
        ):
            with self.subTest(cli=bad), self.assertRaises(ValueError):
                _flags(bad)


if __name__ == "__main__":
    unittest.main()
