# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Step 3: capture HF/Megatron logits in separate processes, then compare in FP64.

Defaults support one unpadded causal text sequence, BF16, non-interleaved PP,
static zigzag CP, TP/EP, and optional M-FSDP v2. No proxy generation or downloads.
"""

import argparse
import json
import math
import os
from pathlib import Path

from support_common import (
    adapter,
    add_model_args,
    add_parallel_args,
    model_config,
    positive,
    runtime_record,
    teardown,
    token_error_summary,
    write_json,
)


def read_tokens(path: Path):
    import torch

    raw = json.loads(path.read_text())["input_ids"]
    if not isinstance(raw, list) or len(raw) != 1 or not raw[0]:
        raise ValueError("tokens.json must contain input_ids: [[...]] for one nonempty sequence")
    if any(type(token) is not int or token < 0 for token in raw[0]):
        raise ValueError("Token IDs must be nonnegative integers")
    return torch.tensor(raw, dtype=torch.long)


def reference(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    if not (args.hf_path / "config.json").is_file():
        raise ValueError("Stage the HF checkpoint first")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)
    tokens = read_tokens(args.tokens)
    kwargs = dict(
        dtype=torch.bfloat16,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
        attn_implementation=args.hf_attention,
    )
    if args.device_map:
        kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.hf_path, **kwargs).eval()
    if not args.device_map:
        model = model.cuda()
    device = model.get_input_embeddings().weight.device
    extension = adapter(args)
    with torch.no_grad():
        if extension and hasattr(extension, "hf_logits"):
            logits = extension.hf_logits(model, tokens.to(device))
        else:
            logits = model(input_ids=tokens.to(device), use_cache=False).logits
    if logits.shape[:2] != tokens.shape or not torch.isfinite(logits).all():
        raise ValueError("HF output must be finite [batch, sequence, vocabulary] logits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"tokens": tokens, "logits": logits.cpu(), "record": runtime_record(args)}, args.output
    )


def megatron(args: argparse.Namespace) -> None:
    import torch

    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    from megatron.core.process_groups_config import ProcessGroupCollection

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(args.seed)
    tokens = read_tokens(args.tokens).cuda()
    seq_length = tokens.shape[1]
    bridge, cfg = model_config(args, seq_length)
    t = cfg.transformer
    if t.linear_cp_layout != "zigzag" or t.attention_cp_layout != "zigzag":
        raise ValueError("This capture runner currently supports static zigzag CP only")
    if seq_length % (2 * args.cp) or (t.sequence_parallel and seq_length % (args.cp * args.tp)):
        raise ValueError("Sequence must divide evenly across 2*CP and CP*TP")
    t.hidden_dropout = t.attention_dropout = 0.0
    ddp = DistributedDataParallelConfig(
        overlap_grad_reduce=False,
        use_megatron_fsdp=args.mfsdp_v2,
        megatron_fsdp_version=2,
        data_parallel_sharding_strategy="optim_grads_params" if args.mfsdp_v2 else "no_shard",
    )
    models = bridge.get_model(
        cfg, wrap_with_ddp=args.mfsdp_v2, ddp_config=ddp, use_megatron_fsdp=args.mfsdp_v2
    )
    groups = ProcessGroupCollection.use_mpu_process_groups()
    if torch.distributed.get_rank() == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "run.json", runtime_record(args))
    torch.distributed.barrier()
    for model in models:
        model.eval()
    positions = torch.arange(seq_length, device="cuda")
    chunks = positions.chunk(2 * args.cp)
    cp_rank = groups.cp.rank()
    selected = torch.cat((chunks[cp_rank], chunks[-cp_rank - 1]))
    extension = adapter(args)
    captured = False

    def forward_step(iterator, stage):
        if extension and hasattr(extension, "megatron_logits"):
            output = extension.megatron_logits(stage, tokens[:, selected], selected[None])
        else:
            output = stage(tokens[:, selected], selected[None], None, runtime_gather_output=True)

        def collect(logits):
            nonlocal captured
            if groups.tp.rank() == 0 and groups.dp.rank() == 0:
                if logits.shape[:2] != (1, selected.numel()) or not torch.isfinite(logits).all():
                    raise ValueError(
                        "Megatron output must be finite [batch, local sequence, vocab]"
                    )
                torch.save(
                    {"tokens": tokens.cpu(), "positions": selected.cpu(), "logits": logits.cpu()},
                    args.output / f"cp-{cp_rank}.pt",
                )
                captured = True
            return logits.float().sum() * 0, {}

        return output, collect

    with torch.no_grad():
        get_forward_backward_func()(
            forward_step_func=forward_step,
            data_iterator=None,
            model=models,
            num_microbatches=1,
            seq_length=seq_length,
            micro_batch_size=1,
            forward_only=True,
        )
    torch.distributed.barrier()
    if groups.pp.rank() == groups.pp.size() - 1 and groups.tp.rank() == groups.dp.rank() == 0:
        if not captured:
            raise RuntimeError("Final pipeline stage did not capture logits")
    teardown()


def compare(args: argparse.Namespace) -> None:
    import torch

    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    run = json.loads((args.megatron / "run.json").read_text())
    cp_size = run["arguments"]["cp"]
    expected = ref["logits"]
    if expected.ndim != 3 or expected.shape[:2] != ref["tokens"].shape:
        raise ValueError("Invalid reference shape")
    counts = torch.zeros(expected.shape[1], dtype=torch.int)
    diff_sq = ref_sq = actual_sq = dot = maximum = 0.0
    error_norms = torch.empty_like(counts, dtype=torch.float64)
    reference_norms = torch.empty_like(error_norms)
    top1 = total = 0
    for cp_rank in range(cp_size):
        part = torch.load(args.megatron / f"cp-{cp_rank}.pt", map_location="cpu", weights_only=True)
        if not torch.equal(part["tokens"], ref["tokens"]):
            raise ValueError("Reference and Megatron tokens differ")
        positions, actual = part["positions"], part["logits"]
        if positions.ndim != 1 or positions.unique().numel() != positions.numel():
            raise ValueError("Invalid or repeated CP positions")
        if positions.min() < 0 or positions.max() >= expected.shape[1]:
            raise ValueError("CP positions outside reference sequence")
        if actual.shape[:2] != (1, positions.numel()) or actual.shape[2] < expected.shape[2]:
            raise ValueError("Invalid Megatron shape or missing vocabulary entries")
        counts[positions] += 1
        # Compare slices instead of allocating an assembled FP64 full-vocabulary tensor.
        for start in range(0, positions.numel(), args.chunk_tokens):
            index = positions[start : start + args.chunk_tokens]
            a = actual[:, start : start + args.chunk_tokens, : expected.shape[2]].double()
            b = expected[:, index].double()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("Nonfinite logits")
            delta = a - b
            error_norms[index] = delta.norm(dim=-1)[0]
            reference_norms[index] = b.norm(dim=-1)[0]
            diff_sq += delta.square().sum().item()
            ref_sq += b.square().sum().item()
            actual_sq += a.square().sum().item()
            dot += (a * b).sum().item()
            maximum = max(maximum, delta.abs().max().item())
            top1 += (a.argmax(-1) == b.argmax(-1)).sum().item()
            total += b.shape[0] * b.shape[1]
    if not torch.all(counts == 1) or ref_sq <= 0 or actual_sq <= 0:
        raise ValueError("Incomplete/duplicate CP coverage or zero logit norm")
    relative_l2 = math.sqrt(diff_sq / ref_sq)
    result = {
        "passed": relative_l2 <= args.threshold,
        "threshold": args.threshold,
        "relative_l2": relative_l2,
        "max_absolute_error": maximum,
        "cosine_similarity": dot / math.sqrt(ref_sq * actual_sq),
        "top1_agreement": top1 / total,
        "tokens_checked": total,
        **token_error_summary(error_norms, reference_norms, torch.arange(counts.numel())),
        "reference": ref["record"],
        "megatron": run,
        "scope": "ordinary forward logits; router replay and backward are separate checks",
    }
    write_json(args.megatron / "comparison.json", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("reference", "megatron"):
        sub = subs.add_parser(name)
        add_model_args(sub)
        sub.add_argument("--tokens", type=Path, required=True, help="JSON with input_ids: [[...]]")
        sub.add_argument("--output", type=Path, required=True)
        if name == "reference":
            sub.add_argument("--device-map", choices=("auto", "balanced"))
            sub.add_argument("--hf-attention", default="eager")
        else:
            add_parallel_args(sub)
    sub = subs.add_parser("compare")
    sub.add_argument("--reference", type=Path, required=True)
    sub.add_argument("--megatron", type=Path, required=True)
    sub.add_argument("--threshold", type=float, default=0.01)
    sub.add_argument("--chunk-tokens", type=positive, default=16)
    args = parser.parse_args()
    if args.command == "compare" and (not math.isfinite(args.threshold) or args.threshold <= 0):
        parser.error("--threshold must be finite and positive")
    {"reference": reference, "megatron": megatron, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
