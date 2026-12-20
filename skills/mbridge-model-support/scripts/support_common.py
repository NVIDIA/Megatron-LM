# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Shared CLI and runtime helpers for model-support validation."""

import argparse
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hf-path", type=Path, required=True, help="Existing local HF checkpoint")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--text-only", action="store_true", help="Bridge language-only extraction")
    parser.add_argument("--adapter", help="Optional trusted validation adapter module")
    parser.add_argument("--source-revision", help="Source revision for the run record")
    parser.add_argument("--seed", type=int, default=1234)


def add_parallel_args(parser: argparse.ArgumentParser) -> None:
    for name in ("tp", "pp", "cp", "ep", "etp"):
        parser.add_argument(f"--{name}", type=positive, default=1)
    parser.add_argument("--mfsdp-v2", action="store_true")


def adapter(args: argparse.Namespace):
    return importlib.import_module(args.adapter) if args.adapter else None


def model_config(args: argparse.Namespace, seq_length: int):
    import torch

    from megatron.bridge import AutoBridge

    if not (args.hf_path / "config.json").is_file():
        raise ValueError("--hf-path must be a staged local HF directory containing config.json")
    bridge = AutoBridge.from_hf_pretrained(
        args.hf_path,
        text_only=args.text_only,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    cfg = bridge.get_model_config()
    t = cfg.transformer
    t.tensor_model_parallel_size, t.pipeline_model_parallel_size = args.tp, args.pp
    t.context_parallel_size, t.expert_model_parallel_size = args.cp, args.ep
    t.expert_tensor_parallel_size = args.etp
    t.sequence_parallel = args.tp > 1
    t.params_dtype = t.pipeline_dtype = torch.bfloat16
    t.bf16, t.fp16 = True, False
    t.gradient_accumulation_fusion = False
    cfg.seq_length = seq_length
    extension = adapter(args)
    if extension and hasattr(extension, "configure_model"):
        extension.configure_model(cfg, args)
    if t.virtual_pipeline_model_parallel_size or t.mtp_num_layers:
        raise ValueError("These runners support non-interleaved PP without MTP")
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world % (args.tp * args.pp * args.cp):
        raise ValueError("WORLD_SIZE must be divisible by TP*PP*CP")
    if world % (args.etp * args.ep * args.pp):
        raise ValueError("Expert parallel layout does not divide WORLD_SIZE")
    return bridge, cfg


def runtime_record(args: argparse.Namespace) -> dict:
    versions = {}
    for package in ("torch", "transformer_engine", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "versions": versions,
        "repository_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "dtype": "bfloat16" if hasattr(args, "hf_path") else "recipe-defined",
    }


def token_error_summary(error_norms, reference_norms, positions) -> dict:
    """Summarize per-token vocabulary L2 errors in original sequence order."""
    defined = reference_norms > 0
    worst = None
    if defined.any():
        ratios = error_norms[defined] / reference_norms[defined]
        i = ratios.argmax()
        worst = {"relative_l2": ratios[i].item(), "position": int(positions[defined][i])}
    undefined = ~defined & (error_norms > 0)
    return {
        "worst_token": worst,
        "nonzero_error_at_zero_reference_positions": positions[undefined].tolist(),
    }


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def teardown() -> None:
    import torch

    from megatron.core.parallel_state import destroy_model_parallel

    if torch.distributed.is_initialized():
        destroy_model_parallel()
        torch.distributed.destroy_process_group()
