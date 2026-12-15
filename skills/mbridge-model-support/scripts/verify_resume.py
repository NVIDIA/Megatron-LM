# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Run native training with batch identity records; compare a resumed continuation.

Keep the same final horizon and scheduler in control, interrupted, and resumed
runs. Stop the interrupted run with train.exit_interval; do not reduce train_iters.
This runner preserves the recipe's checkpoint loading and optimizer semantics.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path

from support_common import positive, runtime_record, teardown, write_json


def config_record(value):
    """Keep config infinity sentinels readable without permitting nonfinite metrics."""
    if isinstance(value, dict):
        return {key: config_record(item) for key, item in value.items()}
    if isinstance(value, list):
        return [config_record(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def run(args):
    import torch
    import yaml

    from megatron.training.api import pretrain
    from megatron.training.callbacks import Callback
    from megatron.training.config.utils import apply_config_overrides
    from megatron.training.global_vars import get_train_state

    def resolve(reference):
        module, name = reference.split(":", 1)
        return getattr(importlib.import_module(module), name)

    cfg = resolve(args.recipe)()
    apply_config_overrides(cfg, args.overrides)
    original_step = resolve(cfg.forward_step)
    rank = int(os.environ["RANK"])
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / f"config-rank-{rank}.yaml"
    cfg.to_yaml(str(config_path))
    write_json(
        args.output / f"run-rank-{rank}.json",
        {**runtime_record(args), "config": config_record(yaml.safe_load(config_path.read_text()))},
    )
    counters = {}
    recording_training = False
    stream = (args.output / f"batches-rank-{rank}.jsonl").open("x")

    class RecordingIterator:
        def __init__(self, iterator):
            self.iterator = iterator

        def __iter__(self):
            return self

        def __next__(self):
            sample = next(self.iterator)
            iteration = int(get_train_state().iteration)
            microbatch = counters.get(iteration, 0)
            counters[iteration] = microbatch + 1
            if sample.get("loss_mask") is not None and not sample["loss_mask"].sum().item():
                raise ValueError("A training batch contains no supervised tokens")
            fields = {}
            for key in ("tokens", "labels", "loss_mask", "position_ids", "cu_seqlens"):
                value = sample.get(key)
                if value is not None:
                    value = value.detach().cpu().contiguous()
                    fields[key] = {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                    }
            stream.write(
                json.dumps(
                    {"iteration_before_step": iteration, "microbatch": microbatch, "fields": fields}
                )
                + "\n"
            )
            stream.flush()
            return sample

    def forward_step(data_iterator, model, *positional, **kwargs):
        iterator = (
            RecordingIterator(data_iterator)
            if recording_training and data_iterator is not None
            else data_iterator
        )
        return original_step(iterator, model, *positional, **kwargs)

    events = (args.output / f"events-rank-{rank}.jsonl").open("x")

    class Recorder(Callback):
        def emit(self, event, context, **values):
            row = {
                "event": event,
                "iteration": int(context.train_state.iteration),
                "consumed_samples": int(context.train_state.consumed_train_samples),
                **values,
            }
            events.write(json.dumps(row, allow_nan=False) + "\n")
            events.flush()

        def optimizer_steps(self, context):
            return [int(group.get("step", 0)) for group in context.optimizer.param_groups]

        def on_train_start(self, context):
            if context.train_state.iteration != args.expected_start_step:
                raise ValueError("Unexpected restored training iteration")
            steps = self.optimizer_steps(context)
            if any(step != args.expected_start_step for step in steps):
                raise ValueError(f"Unexpected restored optimizer steps: {steps}")
            self.emit(
                "start",
                context,
                optimizer_steps=steps,
                scheduler_steps=context.scheduler.num_steps,
                load_optimizer=cfg.checkpoint.load_optim,
                load_rng=cfg.checkpoint.load_rng,
                finetune=cfg.checkpoint.finetune,
            )

        def on_train_step_start(self, context):
            nonlocal recording_training
            recording_training = True

        def on_train_step_end(self, context):
            nonlocal recording_training
            recording_training = False
            losses = {key: float(value) for key, value in context.loss_dict.items()}
            self.emit(
                "step",
                context,
                losses=losses,
                grad_norm=float(context.grad_norm),
                optimizer_steps=self.optimizer_steps(context),
                skipped=bool(context.skipped_iter),
                scheduler_steps=context.scheduler.num_steps,
                learning_rates=[float(group["lr"]) for group in context.optimizer.param_groups],
            )

        def on_checkpoint_saved(self, context):
            self.emit("checkpoint", context, durable_iteration=context.durable_iteration)

    try:
        pretrain(cfg, forward_step, callbacks=[Recorder()])
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    stream.close()
    events.close()
    teardown()
    write_json(args.output / f"complete-rank-{rank}.json", {"rank": rank, "completed": True})


def compare_checkpoint_tensors(control, resumed):
    """Compare logical tensors from two trusted native torch_dist proxy checkpoints."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    if control.samefile(resumed):
        raise ValueError("Control and resumed checkpoints must be independent")
    readers = [dcp.FileSystemReader(path) for path in (control, resumed)]
    metadata = [reader.read_metadata().state_dict_metadata for reader in readers]
    keys = [
        {k for k, v in items.items() if isinstance(v, TensorStorageMetadata)} for items in metadata
    ]
    if any(
        "optimizer.distributed.dp_group_idx_" in key and ".bucket_idx_" in key
        for checkpoint_keys in keys
        for key in checkpoint_keys
    ):
        raise ValueError(
            "dp_reshardable optimizer buckets can contain uninitialized padding. "
            "Use checkpoint.dist_ckpt_optim_fully_reshardable=true in all comparison arms."
        )
    if keys[0] != keys[1]:
        raise ValueError(f"Checkpoint tensor keys differ: {sorted(keys[0] ^ keys[1])}")
    optimizer_count = sum(k.startswith("optimizer.") for k in keys[0])
    if optimizer_count == 0 or optimizer_count == len(keys[0]):
        raise ValueError("Expected both model and named optimizer tensors in torch_dist metadata")

    differences = {}
    for key in sorted(keys[0]):
        a, b = (items[key] for items in metadata)
        dtype = a.properties.dtype
        if a.size != b.size or dtype != b.properties.dtype:
            raise ValueError(f"Checkpoint tensor shape or dtype differs: {key}")
        tensors = []
        for reader in readers:
            entry = {key: torch.empty(a.size, dtype=dtype, device="cpu")}
            dcp.load(entry, storage_reader=reader, no_dist=True)
            tensors.append(entry[key])
        left, right = tensors
        if dtype.is_floating_point and not (left.isfinite().all() and right.isfinite().all()):
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
        if not torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)):
            delta = (left.double() - right.double()).abs()
            differences[key] = {"max_absolute": delta.max().item()}
    return {
        "tensor_count": len(keys[0]),
        "optimizer_tensor_count": optimizer_count,
        "exact": not differences,
        "differences": differences,
    }


def compare(args):
    def scalars(directory):
        values = {}
        for path in sorted(directory.glob("events-rank-*.jsonl")):
            rank = int(path.stem.split("-")[-1])
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["event"] != "step":
                    continue
                if row["skipped"]:
                    raise ValueError("Training skipped an optimizer step")
                step = row["iteration"] + 1
                fields = {
                    **row["losses"],
                    "grad_norm": row["grad_norm"],
                    "scheduler_steps": row["scheduler_steps"],
                    "consumed_samples": row["consumed_samples"],
                }
                fields.update(
                    {f"optimizer_step_{i}": step for i, step in enumerate(row["optimizer_steps"])}
                )
                fields.update({f"lr_{i}": lr for i, lr in enumerate(row["learning_rates"])})
                for name, value in fields.items():
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite {name}")
                    key = f"rank{rank}/{name}"
                    rows = values.setdefault(key, {})
                    if step in rows:
                        raise ValueError(f"Repeated metric at {step}: {key}")
                    rows[step] = value
        if not any(key.endswith("/lm loss") for key in values):
            raise ValueError("No recorded language-model loss")
        return values

    def batches(directory):
        run = json.loads((directory / "run-rank-0.json").read_text())
        for rank in range(run["world_size"]):
            for filename in (
                f"complete-rank-{rank}.json",
                f"batches-rank-{rank}.jsonl",
                f"events-rank-{rank}.jsonl",
            ):
                if not (directory / filename).is_file():
                    raise ValueError(f"Missing rank result: {filename}")
        checkpoint = Path(run["config"]["checkpoint"]["save"])
        if int((checkpoint / "latest_checkpointed_iteration.txt").read_text()) != args.final_step:
            raise ValueError("Unexpected final checkpoint iteration")
        saved = checkpoint / f"iter_{args.final_step:07d}"
        shards = list(saved.glob("*.distcp"))
        if (
            not (saved / ".metadata").is_file()
            or not shards
            or any(p.stat().st_size == 0 for p in shards)
        ):
            raise ValueError("Incomplete final checkpoint")
        records = {}
        for path in sorted(directory.glob("batches-rank-*.jsonl")):
            rank = int(path.stem.split("-")[-1])
            if not (directory / f"complete-rank-{rank}.json").is_file():
                raise ValueError(f"Rank {rank} did not complete")
            for line in path.read_text().splitlines():
                row = json.loads(line)
                key = (rank, row["iteration_before_step"] + 1, row["microbatch"])
                if key in records:
                    raise ValueError(f"Repeated batch key: {key}")
                records[key] = row["fields"]
        if not records:
            raise ValueError("No recorded training batches")
        return records

    control_run = json.loads((args.control / "run-rank-0.json").read_text())
    resumed_run = json.loads((args.resumed / "run-rank-0.json").read_text())
    if control_run["world_size"] != resumed_run["world_size"]:
        raise ValueError("Resume verification requires the same world size")
    for run_record in (control_run, resumed_run):
        if run_record["config"]["train"]["train_iters"] != args.final_step:
            raise ValueError("The final training horizon changed")
    if control_run["config"]["scheduler"] != resumed_run["config"]["scheduler"]:
        raise ValueError("The scheduler configuration changed")
    control = scalars(args.control)
    resumed = scalars(args.resumed)
    expected = set(range(args.resume_step + 1, args.final_step + 1))
    if len(expected) < 2:
        raise ValueError("Compare at least two steps after resume")
    report = {
        "steps": sorted(expected),
        "metrics": {},
        "acceptance": "metrics only; investigate before choosing tolerances",
    }
    if control.keys() != resumed.keys():
        raise ValueError("Metric/rank coverage differs")
    for name, continuation in resumed.items():
        if not expected.issubset(continuation) or not expected.issubset(control[name]):
            raise ValueError(f"Missing continuation steps for {name}")
        differences = [abs(continuation[i] - control[name][i]) for i in sorted(expected)]
        if any(
            field in name
            for field in ("/lr_", "/optimizer_step_", "/scheduler_steps", "/consumed_samples")
        ) and any(differences):
            raise ValueError(f"Resume changed {name}")
        report["metrics"][name] = {
            "exact": not any(differences),
            "max_absolute": max(differences),
            "control": {i: control[name][i] for i in sorted(expected)},
            "resumed": {i: continuation[i] for i in sorted(expected)},
        }
    a, b = batches(args.control), batches(args.resumed)
    a = {k: v for k, v in a.items() if k[1] in expected}
    b = {k: v for k, v in b.items() if k[1] in expected}
    if not a or a != b:
        raise ValueError("Resumed batch identities or rank/microbatch coverage differ")
    report["batch_records_identical"] = len(a)
    if args.compare_checkpoint_tensors or args.require_exact:
        checkpoints = [
            Path(run["config"]["checkpoint"]["save"]) / f"iter_{args.final_step:07d}"
            for run in (control_run, resumed_run)
        ]
        report["checkpoint_tensors"] = compare_checkpoint_tensors(*checkpoints)
    if args.require_exact:
        report["acceptance"] = "exact continuation metrics, batches, and checkpoint tensors"
        report["passed"] = report["checkpoint_tensors"]["exact"] and all(
            row["exact"] for row in report["metrics"].values()
        )
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if args.require_exact and not report["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    sub = subs.add_parser("run")
    sub.add_argument("--recipe", required=True)
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--expected-start-step", type=int, default=0)
    sub.add_argument("overrides", nargs="*")
    sub = subs.add_parser("compare")
    for name in ("control", "resumed", "output"):
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.add_argument(
        "--compare-checkpoint-tensors",
        action="store_true",
        help="Compare final native model and optimizer tensors on CPU (proxy-sized runs)",
    )
    sub.add_argument(
        "--require-exact",
        action="store_true",
        help="Require exact continuation metrics and final checkpoint tensors",
    )
    sub.add_argument("--resume-step", type=positive, required=True)
    sub.add_argument("--final-step", type=positive, required=True)
    args = parser.parse_args()
    {"run": run, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
