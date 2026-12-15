# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Step 4: launch a model-owned native recipe, then check all ranks and artifacts.

Use run under torchrun, followed by check after every launcher exits successfully.
The recipe supplies the real model config, tokenizer and BSHD data. No proxy is
created. A fresh optimizer/iteration counter is used with the checkpoint weights.
"""

import argparse
import contextlib
import json
import math
import os
import re
import runpy
import shutil
from pathlib import Path

from support_common import REPO_ROOT, positive, runtime_record, write_json


def run(args: argparse.Namespace) -> None:
    if not (args.checkpoint / "latest_checkpointed_iteration.txt").is_file():
        raise ValueError("--checkpoint must be a converted Megatron checkpoint root")
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 2 * args.checkpoint_budget_gb * 1_000_000_000:
        raise ValueError("Need twice the declared checkpoint budget free at --output")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    record = runtime_record(args)
    record["rank"] = rank
    record["world_size"] = world
    record["gradient_norm_source"] = "tensorboard"
    # Exclusive files prevent stale results from being accepted as a new run.
    with (args.output / f"rank-{rank}.log").open("x") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            if rank == 0:
                write_json(args.output / "run.json", record)
            runner = runpy.run_path(str(REPO_ROOT / "examples/bridge/recipes/run_recipe.py"))
            overrides = [
                *args.overrides,
                f"checkpoint.load={json.dumps(str(args.checkpoint.resolve()))}",
                "checkpoint.pretrained_checkpoint=null",
                "checkpoint.finetune=true",
                "checkpoint.exit_on_missing_checkpoint=true",
                f"checkpoint.save={json.dumps(str((args.output / 'checkpoints').resolve()))}",
                "checkpoint.ckpt_format=torch_dist",
                "checkpoint.async_save=false",
                f"checkpoint.save_interval={args.steps}",
                f"train.train_iters={args.steps}",
                f"train.global_batch_size={args.global_batch_size}",
                "train.rampup_batch_size=null",
                "logger.log_interval=1",
                "logger.tensorboard_log_interval=1",
                f"logger.tensorboard_dir={json.dumps(str((args.output / 'tensorboard').resolve()))}",
                "validation.eval_iters=0",
            ]
            runner["main"](["--recipe", args.recipe, *overrides])
    # The native runner returns only after process-group teardown.
    write_json(args.output / f"rank-{rank}-complete.json", record)


def check(args: argparse.Namespace) -> None:
    record = json.loads((args.output / "run.json").read_text())
    options = record["arguments"]
    steps, batch = options["steps"], options["global_batch_size"]
    # Native stdout rounds gradient norms to three decimals. Read the optimizer's
    # scalar before applying the nonzero check, including when stdout says 0.000.
    event_dir = args.output / "tensorboard"
    grad_norms = {}
    require_scalars = record.get("gradient_norm_source") == "tensorboard"
    if any(event_dir.glob("events.out.tfevents.*")):
        from tensorboard.backend.event_processing.event_accumulator import SCALARS, EventAccumulator

        events = EventAccumulator(str(event_dir), size_guidance={SCALARS: 0}).Reload()
        if "grad-norm" in events.Tags()["scalars"]:
            for event in events.Scalars("grad-norm"):
                if event.step in grad_norms and grad_norms[event.step] != event.value:
                    raise ValueError(f"Conflicting TensorBoard gradient norms at step {event.step}")
                grad_norms[event.step] = event.value
    texts, rows = [], {}
    for rank in range(record["world_size"]):
        done = json.loads((args.output / f"rank-{rank}-complete.json").read_text())
        if done["rank"] != rank or done["arguments"] != options:
            raise ValueError("Mismatched rank completion record")
        text = (args.output / f"rank-{rank}.log").read_text()
        texts.append(text)
        for line in text.splitlines():
            match = re.search(r"\biteration\s+(\d+)/\s*(\d+)\s*\|", line)
            if not match:
                continue
            iteration, total = map(int, match.groups())
            if total != steps:
                raise ValueError("Unexpected training horizon")
            fields = {}
            for key in (
                "lm loss",
                "grad norm",
                "consumed samples",
                "number of skipped iterations",
                "number of nan iterations",
            ):
                field = re.search(rf"\b{re.escape(key)}:\s*([^|]+)", line)
                if not field:
                    raise ValueError(f"Missing {key} at iteration {iteration}")
                fields[key] = float(field.group(1).strip())
            if iteration in grad_norms:
                fields["grad norm"] = grad_norms[iteration]
            elif require_scalars or fields["grad norm"] == 0:
                raise ValueError(f"Missing TensorBoard grad-norm at iteration {iteration}")
            if not all(math.isfinite(v) for v in fields.values()):
                raise ValueError(f"Nonfinite training metrics: {fields}")
            if fields["grad norm"] <= 0 or fields["lm loss"] <= 0:
                raise ValueError(f"Nonpositive loss or gradient norm: {fields}")
            if fields["number of skipped iterations"] or fields["number of nan iterations"]:
                raise ValueError(f"Skipped or NaN steps: {fields}")
            if fields["consumed samples"] != iteration * batch:
                raise ValueError("Unexpected consumed samples")
            if iteration in rows and rows[iteration] != fields:
                raise ValueError("Conflicting iteration records")
            rows[iteration] = fields
    if sorted(rows) != list(range(1, steps + 1)):
        raise ValueError("Missing optimizer iterations")
    text = "\n".join(texts)
    if "successfully loaded checkpoint from " not in text or not re.search(
        rf"successfully saved checkpoint from iteration\s+{steps}\b", text
    ):
        raise ValueError("Missing checkpoint load/save evidence")
    checkpoint = args.output / "checkpoints" / f"iter_{steps:07d}"
    tracker = args.output / "checkpoints/latest_checkpointed_iteration.txt"
    shards = list(checkpoint.glob("*.distcp"))
    if int(tracker.read_text()) != steps or not (checkpoint / ".metadata").is_file():
        raise ValueError("Invalid final checkpoint metadata")
    if not shards or any(p.stat().st_size == 0 for p in shards):
        raise ValueError("Missing or empty checkpoint shards")
    losses = [rows[i]["lm loss"] for i in sorted(rows)]
    lo, hi, ratio = (options[k] for k in ("initial_loss_min", "initial_loss_max", "max_loss_ratio"))
    passed = lo <= losses[0] <= hi and max(losses) <= losses[0] * ratio
    result = {
        "passed": passed,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_range": [min(losses), max(losses)],
        "gradient_norm_range": [
            min(r["grad norm"] for r in rows.values()),
            max(r["grad norm"] for r in rows.values()),
        ],
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": sum(p.stat().st_size for p in checkpoint.iterdir() if p.is_file()),
        "run": record,
        "iterations": rows,
    }
    write_json(args.output / "training-verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "iterations"}, indent=2))
    if not passed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    launch = subs.add_parser("run")
    launch.add_argument("--recipe", required=True, help="Trusted module:function config factory")
    launch.add_argument("--checkpoint", type=Path, required=True)
    launch.add_argument(
        "--output", type=Path, required=True, help="Fresh directory shared by ranks"
    )
    launch.add_argument("--steps", type=positive, default=20)
    launch.add_argument("--global-batch-size", type=positive, required=True)
    launch.add_argument(
        "--checkpoint-budget-gb",
        type=positive,
        required=True,
        help="Estimated complete saved checkpoint, including optimizer, in GB",
    )
    launch.add_argument("--initial-loss-min", type=float, required=True)
    launch.add_argument("--initial-loss-max", type=float, required=True)
    launch.add_argument("--max-loss-ratio", type=float, default=1.2)
    launch.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    subs.add_parser("check").add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if not all(
            math.isfinite(v)
            for v in (args.initial_loss_min, args.initial_loss_max, args.max_loss_ratio)
        ):
            parser.error("Loss bounds must be finite")
        if not 0 <= args.initial_loss_min < args.initial_loss_max or args.max_loss_ratio < 1:
            parser.error("Require 0 <= initial loss min < max and max loss ratio >= 1")
        run(args)
    else:
        check(args)


if __name__ == "__main__":
    main()
