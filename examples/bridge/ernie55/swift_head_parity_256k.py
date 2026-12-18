# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/examples/models/ernie55/swift_head_parity_256k.py
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Measure original ERNIE 5.5 Swift training steps or capture a first microbatch for head parity."""

import argparse
import functools
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def prepare(
    jsonl: Path,
    directory: Path,
    *,
    cp_size: int = 16,
    sequence_length: int = 262144,
    num_rows: int = 32,
) -> None:
    """Build the original Swift trainer's cached, padding-free row from the Bridge fixture."""
    from datasets import Dataset

    if directory.exists():
        raise FileExistsError(directory)
    if cp_size < 1 or 64 % cp_size or sequence_length <= 0 or num_rows <= 0:
        raise ValueError(
            "Expected a CP size dividing 64 and a positive sequence length and number of rows."
        )
    alignment = 2 * cp_size
    tokens, labels, positions = [], [], []
    with jsonl.open() as stream:
        for line in stream:
            doc = json.loads(line)
            ids, targets = doc["input_ids"], doc["labels"]
            if not ids or len(ids) != len(targets):
                raise ValueError(
                    "Each document needs equal nonzero lengths for input_ids and labels."
                )
            padded = (len(ids) + alignment - 1) // alignment * alignment
            tokens.extend([*ids, *([0] * (padded - len(ids)))])
            labels.extend([*targets, *([-100] * (padded - len(ids)))])
            positions.extend(range(padded))
    if len(tokens) != sequence_length:
        raise ValueError(
            f"Expected exactly {sequence_length} positions after aligning each document to 2 * CP."
        )

    # A prepared row preserves document order and resets positions at each document's first token.
    def rows():
        for _ in range(num_rows):
            yield {
                "input_ids": tokens,
                "labels": labels,
                "position_ids": positions,
                "length": len(tokens),
                "lengths": [len(tokens)],
            }

    Dataset.from_generator(rows).save_to_disk(str(directory))


def physical_rows(
    bounds: np.ndarray, positions: np.ndarray, cp: int, cp_size: int = 16
) -> np.ndarray:
    """Join the active contiguous CP partition to padded global token positions."""
    if len(bounds) < 2 or bounds[0] != 0 or np.any(np.diff(bounds) <= 0):
        raise ValueError("Invalid global padded document boundaries.")
    if bounds[-1] != positions.size * cp_size or not 0 <= cp < cp_size:
        raise ValueError(
            f"Local positions do not match the packed length on CP{cp_size} rank {cp}."
        )
    whole = np.arange(cp * positions.size, (cp + 1) * positions.size)
    spans = np.diff(bounds)
    choices = [whole]
    if np.all(spans % cp_size == 0):
        choices.append(
            np.concatenate(
                [
                    np.arange(lo + cp * (n // cp_size), lo + (cp + 1) * (n // cp_size))
                    for lo, n in zip(bounds, spans)
                ]
            )
        )
    matches = [
        g
        for g in choices
        if np.array_equal(positions, g - bounds[np.searchsorted(bounds[1:], g, "right")])
    ]
    if not matches or any(not np.array_equal(g, matches[0]) for g in matches[1:]):
        raise ValueError(
            f"Observed position_ids do not uniquely identify the contiguous partition on CP{cp}."
        )
    return matches[0]


class CaptureComplete(BaseException):
    """End a diagnostic before the next microbatch and the first parameter update."""


class HeadCapture:
    """Observe main and MTP values on the original Swift autograd graph."""

    def __init__(self, directory):
        self.directory = directory
        self.data = {}
        self.heads = []
        self.rolls = []
        self.active = False
        self.saved = False
        self.restore = []

    def install(self):
        import torch
        import torch.distributed as dist
        from mcore_bridge.model import gpt_model
        from mcore_bridge.model.gpts.ernie5_5 import Ernie5_5GPTModel as Ernie

        from megatron.core import parallel_state as ps

        def wrap(owner, attr, observe):
            original = getattr(owner, attr)
            self.restore.append((owner, attr, owner.__dict__.get(attr), attr in owner.__dict__))
            setattr(owner, attr, observe(original))

        def cpu(t):
            return t.detach().cpu().numpy().copy()

        def forward(original):
            signature = inspect.signature(original)

            def record(model, *args, **kwargs):
                if self.active:
                    self.save()
                    raise CaptureComplete()
                if not self.saved:
                    params = signature.bind(model, *args, **kwargs).arguments
                    packed = params["packed_seq_params"]
                    cp_size = ps.get_context_parallel_world_size()
                    if dist.get_world_size() != 64 or cp_size != model.config.context_parallel_size:
                        raise ValueError("Expected 64 ranks and the configured CP group.")
                    if (
                        ps.get_tensor_model_parallel_world_size(),
                        ps.get_pipeline_model_parallel_world_size(),
                        ps.get_expert_model_parallel_world_size(),
                    ) != (1, 1, 64):
                        raise ValueError("Expected TP1, PP1 and EP64.")
                    if packed.cp_partition_mode != "contiguous" or model.config.mtp_num_layers != 1:
                        raise ValueError("Expected contiguous CP and one active MTP head.")
                    boundaries = getattr(packed, "cu_seqlens_q_padded", None)
                    if boundaries is None:
                        boundaries = packed.cu_seqlens_q
                    bounds = cpu(boundaries).ravel().astype(np.int64)
                    pos = physical_rows(
                        bounds,
                        cpu(params["position_ids"]).ravel(),
                        ps.get_context_parallel_rank(),
                        cp_size,
                    )
                    select = np.flatnonzero(
                        np.isin(pos % 2048, (15, 1023)) | np.isin(pos, bounds[1:] - 2)
                    )
                    ids = params["input_ids"]
                    self.index = torch.as_tensor(select, device=ids.device)
                    self.main_mask = params.get("loss_mask")
                    self.data.update(
                        dp=np.asarray(ps.get_data_parallel_rank(with_context_parallel=False)),
                        bounds=bounds,
                        pos=pos,
                        sample=pos[select],
                        tokens=cpu(ids).ravel(),
                    )
                    self.active = True
                return original(model, *args, **kwargs)

            return record

        def raw(original):
            def record(model, hidden, *args, **kwargs):
                logits = original(model, hidden, *args, **kwargs)
                if self.active:
                    if len(self.heads) >= 2:
                        raise ValueError(
                            "Unexpected extra output projection during the first microbatch."
                        )
                    tag = ("mtp", "main")[len(self.heads)]
                    self.heads.append(tag)
                    if logits.shape != (len(self.data["pos"]), 1, 201216) or hidden.shape != (
                        len(self.data["pos"]),
                        1,
                        4096,
                    ):
                        raise ValueError(
                            f"Unexpected Swift head shapes {logits.shape}, {hidden.shape}"
                        )
                    self.data[tag + "_logits"] = cpu(
                        logits[:, 0, ::1237].index_select(0, self.index).float()
                    )

                    def gradient(g):
                        if tag + "_dh" in self.data:
                            raise ValueError(f"Duplicate {tag} head-input gradient.")
                        self.data[tag + "_dh"] = cpu(
                            g.index_select(0, self.index).flatten(1).float()
                        )

                    hidden.register_hook(gradient)
                return logits

            return record

        def rolling(original):
            def record(*args, **kwargs):
                out = original(*args, **kwargs)
                if self.active and self.heads == ["mtp"] and "mtp_ce" not in self.data:
                    self.rolls.append(out[0])
                return out

            return record

        def loss(original):
            def record(model, labels, logits, *args, **kwargs):
                values = original(model, labels, logits, *args, **kwargs)
                if self.active:
                    tag = self.heads[-1]
                    if tag + "_ce" in self.data:
                        raise ValueError(f"Duplicate {tag} loss.")
                    actual = cpu(labels).ravel()
                    mask = self.main_mask
                    if tag == "mtp":
                        if len(self.rolls) != 2 or not torch.equal(self.rolls[0], labels):
                            raise ValueError(
                                "Expected the MTP label roll and mask roll before its CE."
                            )
                        mask = self.rolls[1]
                    if mask is not None:
                        m = cpu(mask).ravel()
                        if m.shape != actual.shape or not np.isin(m, (0, 1)).all():
                            raise ValueError(
                                "Swift loss mask shape/values disagree with the head targets."
                            )
                        actual = np.where(m != 0, actual, -100)
                    self.data[tag + "_labels"] = actual
                    self.data[tag + "_ce"] = cpu(values.float()).ravel()
                    self.rolls.clear()
                return values

            return record

        wrap(Ernie, "forward", forward)
        wrap(gpt_model.GPTModel, "_forward_output_layer", raw)
        wrap(gpt_model, "roll_tensor", rolling)
        wrap(Ernie, "compute_language_model_loss", loss)

    def save(self):
        if self.saved:
            return
        required = {"dp", "bounds", "pos", "sample", "tokens"}
        required.update(
            f"{h}_{k}" for h in ("main", "mtp") for k in ("labels", "ce", "logits", "dh")
        )
        if required != self.data.keys() or self.heads != ["mtp", "main"]:
            raise RuntimeError(
                f"Incomplete first-microbatch capture. Missing {sorted(required - self.data.keys())}."
            )
        rank = int(os.environ["RANK"])
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / f"rank{rank:02}.npz"
        with tempfile.NamedTemporaryFile(
            dir=self.directory, prefix=f".rank{rank:02}-", delete=False
        ) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, **self.data)
                stream.flush()
                os.link(
                    tmp, final
                )  # Atomic publish; an existing capture must never be overwritten.
            finally:
                tmp.unlink(missing_ok=True)
        self.saved = True
        self.active = False
        self.rolls.clear()
        self.data.clear()
        self.main_mask = None

    def uninstall(self):
        for owner, attr, value, existed in reversed(self.restore):
            if existed:
                setattr(owner, attr, value)
            else:
                delattr(owner, attr)


def time_training(directory, train):
    """Measure native optimizer steps on each rank, including all gradient accumulation."""
    import torch
    from swift.megatron.trainers.base import BaseMegatronTrainer

    from megatron.core.distributed import DistributedDataParallel

    rank = int(os.environ["RANK"])
    directory.mkdir(parents=True, exist_ok=True)
    synchronize = DistributedDataParallel.finish_grad_sync
    step = BaseMegatronTrainer.run_train_step

    @functools.wraps(synchronize)
    def first_sync(model, *args, **kwargs):
        # Return unused PyTorch cache to the driver before NCCL allocates its first gradient buffer.
        DistributedDataParallel.finish_grad_sync = synchronize
        torch.cuda.empty_cache()
        return synchronize(model, *args, **kwargs)

    with (directory / f"steps-{rank:02}.jsonl").open("x") as stream:

        @functools.wraps(step)
        def timed(trainer, *args, **kwargs):
            iteration = int(trainer.state.iteration) + 1
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = step(trainer, *args, **kwargs)
            torch.cuda.synchronize()
            row = dict(
                iteration=iteration,
                rank=rank,
                elapsed_s=time.perf_counter() - start,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            return result

        try:
            DistributedDataParallel.finish_grad_sync = first_sync
            BaseMegatronTrainer.run_train_step = timed
            train()
        finally:
            DistributedDataParallel.finish_grad_sync = synchronize
            BaseMegatronTrainer.run_train_step = step


def main():
    """Prepare the reference input or run its trainer with the capture hooks."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    cache = commands.add_parser("prepare", help="Prepare one public JSONL fixture for Swift.")
    cache.add_argument("jsonl", type=Path)
    cache.add_argument("directory", type=Path)
    cache.add_argument("--cp-size", type=int, default=16)
    cache.add_argument("--sequence-length", type=int, default=262144)
    cache.add_argument("--num-rows", type=int, default=32)
    for action, help_text in (
        ("record", "Capture one pre-update microbatch."),
        ("time", "Time full optimizer steps."),
    ):
        run = commands.add_parser(action, help=help_text)
        run.add_argument("directory", type=Path)
        run.add_argument("--deterministic", action="store_true")
    own, sep, swift_args = sys.argv[1:], False, []
    if "--" in own:
        i = own.index("--")
        own, sep, swift_args = own[:i], True, own[i + 1 :]
    args = parser.parse_args(own)
    if args.action == "prepare":
        if sep:
            parser.error("prepare does not take trainer options.")
        prepare(
            args.jsonl,
            args.directory,
            cp_size=args.cp_size,
            sequence_length=args.sequence_length,
            num_rows=args.num_rows,
        )
        return
    if not sep or not swift_args:
        parser.error("Pass the original Swift training arguments after --.")
    import torch

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from swift.megatron import megatron_sft_main

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    sys.argv[1:] = swift_args
    if args.action == "time":
        time_training(args.directory, megatron_sft_main)
        return
    cap = HeadCapture(args.directory)
    cap.install()
    try:
        megatron_sft_main()
        raise RuntimeError("Trainer returned before the first complete pre-update capture.")
    except CaptureComplete:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
    finally:
        cap.uninstall()


if __name__ == "__main__":
    main()
