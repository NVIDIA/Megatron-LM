# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Full-checkpoint validation after the proxy passes; run on cluster storage."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path

from megatron.bridge.models.xiaomi_mimo.validate import REVISION, SOURCE


def stage(path):
    """Download the pinned release after checking aggregate transfer and export space."""
    from huggingface_hub import HfApi, snapshot_download

    path.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(SOURCE, revision=REVISION, files_metadata=True)
    expected = sum(file.size for file in info.siblings if file.rfilename.endswith(".safetensors"))
    # Leave room for a full BF16 export and runtime intermediates alongside source.
    required = max(1_500_000_000_000, expected * 6)
    free = shutil.disk_usage(path).free
    if free < required:
        raise ValueError(f"Need {required} free bytes at {path.resolve()}, found {free}.")
    print(
        json.dumps(
            {
                "source": SOURCE,
                "revision": REVISION,
                "expected_checkpoint_bytes": expected,
                "destination": str(path.resolve()),
                "free_bytes": free,
            }
        ),
        flush=True,
    )
    snapshot_download(
        SOURCE,
        revision=REVISION,
        local_dir=path,
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "*.py",
            "*.tiktoken",
            "tokenizer.*",
            "LICENSE",
            "README.md",
        ],
        max_workers=4,
    )
    actual = sum(
        (path / file.rfilename).stat().st_size
        for file in info.siblings
        if file.rfilename.endswith(".safetensors")
    )
    assert actual == expected, (actual, expected)
    print("STAGED", actual, flush=True)


def megatron(args):
    """Import source weights, capture full-model logits, and export plain BF16 HF."""
    import torch
    from transformers import AutoTokenizer

    from megatron.bridge import AutoBridge
    from megatron.core.parallel_state import destroy_model_parallel
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    from megatron.core.process_groups_config import ProcessGroupCollection

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if int(os.environ["RANK"]) == 0 and not args.skip_export:
        from safetensors import safe_open

        from megatron.bridge.models.xiaomi_mimo.text_only import XiaomiMiMoTextStateSource

        source = XiaomiMiMoTextStateSource(args.path)
        index = source.key_to_filename_map
        expected = 0
        for filename in sorted(set(index.values())):
            with safe_open(str(args.path / filename), framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if name not in index or name.endswith(("_scale", "_scale_inv")):
                        continue
                    tensor = shard.get_slice(name)
                    count = math.prod(tensor.get_shape())
                    # Packed MXFP4 stores two expert weights per byte.
                    if tensor.get_dtype() in ("U8", "I8"):
                        count *= 2
                    expected += count * (4 if name.endswith("e_score_correction_bias") else 2)
        args.output.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(args.output).free
        if free < expected * 2:
            raise ValueError(
                f"BF16 export needs {expected} bytes plus temporary headroom; free={free}"
            )
        record = {
            "expected_bf16_checkpoint_bytes": expected,
            "free_bytes": free,
            "destination": str((args.output / "hf").resolve()),
        }
        (args.output / "export-size.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    bridge = AutoBridge.from_hf_pretrained(args.path, text_only=True, trust_remote_code=True)
    config = bridge.get_model_config()
    t = config.transformer
    t.tensor_model_parallel_size, t.pipeline_model_parallel_size = args.tp, args.pp
    t.context_parallel_size, t.expert_model_parallel_size = args.cp, args.ep
    t.sequence_parallel = args.tp > 1
    t.pipeline_dtype = torch.bfloat16
    t.gradient_accumulation_fusion = False
    config.seq_length = args.seq_length
    models = bridge.get_model(config, wrap_with_ddp=False)
    for model in models:
        model.eval()
    groups = ProcessGroupCollection.use_mpu_process_groups()
    if args.router_reference:
        tokens = torch.load(args.router_reference / "tokens.pt", weights_only=True).cuda()
        assert tokens.shape == (1, args.seq_length)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.path, trust_remote_code=True)
        prompt = "Explain why the sky appears blue during the day, and describe how sunlight interacts with the atmosphere.\n"
        ids = tokenizer.encode(prompt * args.seq_length, add_special_tokens=False)[
            : args.seq_length
        ]
        tokens = torch.tensor([ids], dtype=torch.long, device="cuda")
    positions = torch.arange(args.seq_length, device="cuda")
    chunks = positions.chunk(2 * args.cp)
    rank = groups.cp.rank()
    selected = torch.cat((chunks[rank], chunks[-rank - 1]))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    token_file = output / "tokens.pt"
    if torch.distributed.get_rank() == 0 and (
        not args.router_reference
        or (args.router_reference / "tokens.pt").resolve() != token_file.resolve()
    ):
        torch.save(tokens.cpu(), token_file)

    if args.capture_layers:
        from megatron.bridge.models.xiaomi_mimo.diagnose import capture_megatron

        capture_megatron(models, groups, selected, output, args.tp)

    replay = None
    mode = "megatron"
    if args.router_reference:
        from megatron.bridge.models.xiaomi_mimo.router_validate import RouterReplay

        replay = RouterReplay(models, groups, selected, args.router_reference, tokens)

    def forward_step(iterator, model):
        logits = model(tokens[:, selected], selected[None], None, runtime_gather_output=True)

        def collect(value):
            if groups.tp.rank() == 0 and groups.dp.rank() == 0:
                assert torch.isfinite(value).all()
                torch.save(
                    {"positions": selected.cpu(), "logits": value.cpu()},
                    output / f"{mode}-cp{rank}.pt",
                )
            return value.float().mean() * 0, {}

        return logits, collect

    for mode in (("normal", "replay") if replay else ("megatron",)):
        if replay:
            replay.enabled = mode == "replay"
        with torch.no_grad():
            get_forward_backward_func()(
                forward_step_func=forward_step,
                data_iterator=None,
                model=models,
                num_microbatches=1,
                seq_length=args.seq_length,
                micro_batch_size=1,
                forward_only=True,
            )
    if replay:
        replay.finish(output)
    torch.distributed.barrier()
    print("FULL_FORWARD_FINITE", torch.distributed.get_rank(), flush=True)
    if not args.skip_export:
        bridge.save_hf_pretrained(
            models, output / "hf", show_progress=False, weight_dtype=torch.bfloat16
        )
        print("FULL_EXPORT_COMPLETE", torch.distributed.get_rank(), flush=True)
    torch.cuda.synchronize()
    torch.distributed.barrier()
    destroy_model_parallel()
    torch.distributed.destroy_process_group()


def reference(args):
    """Compare exported full weights with native HF distributed over this node's GPUs."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    output = args.output
    config = AutoConfig.from_pretrained(args.path, trust_remote_code=True)
    count = torch.cuda.device_count()
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.swa_rotary_emb": 0,
        "model.norm": count - 1,
        "lm_head": count - 1,
    }
    device_map.update(
        {
            f"model.layers.{i}": i * count // config.num_hidden_layers
            for i in range(config.num_hidden_layers)
        }
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map=device_map,
    ).eval()
    for name, parameter in model.named_parameters():
        if name.endswith("e_score_correction_bias"):
            assert parameter.dtype == torch.float32, (name, parameter.dtype)
    tokens = torch.load(output / "tokens.pt", weights_only=True).to("cuda:0")
    index = torch.arange(tokens.shape[1], device="cuda:0")
    distance = index[:, None] - index[None, :]
    masks = {}
    for kind, allowed in (
        ("full_attention", distance >= 0),
        ("sliding_window_attention", (distance >= 0) & (distance < config.sliding_window)),
    ):
        masks[kind] = torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill(
            ~allowed, torch.finfo(torch.bfloat16).min
        )[None, None]
    if args.capture_layers:
        from megatron.bridge.models.xiaomi_mimo.diagnose import diagnose_reference

        return diagnose_reference(model, tokens, masks, output, args.cp)
    with torch.no_grad():
        expected = (
            model(input_ids=tokens, attention_mask=masks, use_cache=False).logits.double().cpu()
        )
    actual = torch.empty_like(expected)
    for rank in range(args.cp):
        part = torch.load(output / f"megatron-cp{rank}.pt", weights_only=True)
        actual[:, part["positions"]] = part["logits"].double()
    diff = actual - expected
    metrics = {
        "relative_l2": (diff.norm() / expected.norm()).item(),
        "max_abs": diff.abs().max().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0
        ).item(),
        "top1_agreement": (actual.argmax(-1) == expected.argmax(-1)).float().mean().item(),
    }
    (output / "comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
    assert torch.isfinite(expected).all() and metrics["relative_l2"] < 0.01, metrics


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["stage", "megatron", "reference"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--cp", type=int, default=2)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=256)
    parser.add_argument("--capture-layers", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--router-reference", type=Path)
    args = parser.parse_args()
    if args.action != "stage" and args.output is None:
        parser.error("--output is required for full-model validation")
    {
        "stage": lambda: stage(args.path),
        "megatron": lambda: megatron(args),
        "reference": lambda: reference(args),
    }[args.action]()


if __name__ == "__main__":
    main()
