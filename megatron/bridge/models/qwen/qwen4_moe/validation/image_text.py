# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Image + text reference-logit validation for Qwen4-MoE (Qwen4-35B-A3B).

The shared model-support runner, ``skills/mbridge-model-support/scripts/validate_logits.py``,
compares one unpadded text sequence. This module extends that input contract to one
image + text sequence and keeps the shared comparison:

* ``prepare`` inserts an image block into a tokenized text prompt and writes the tokens
  and the visual tensors that both captures read;
* ``reference`` captures Hugging Face logits in the shared runner's reference format;
* as the runner's ``--adapter``, this module feeds the same visual tensors to Megatron.

Two diagnoses for a failed comparison are built in, because rounding flips this model's
expert routes and two runs of one implementation can differ by more than the runner's 1%
gate: both captures can run in FP32, and the Megatron capture can replay the expert IDs
Hugging Face chose (``reference --routes-output``, then ``QWEN4_MOE_HF_ROUTES``).

Run from the repository root, with ``RUN`` a fresh directory every rank can read::

    MODULE=megatron.bridge.models.qwen.qwen4_moe.validation.image_text
    SCRIPT=megatron/bridge/models/qwen/qwen4_moe/validation/image_text.py
    RUNNER=skills/mbridge-model-support/scripts/validate_logits.py

    python $SCRIPT prepare --hf-path $HF --text-tokens $TEXT_TOKENS_JSON \\
        --output-dir $RUN/inputs
    python $SCRIPT reference --hf-path $HF --inputs-dir $RUN/inputs \\
        --output $RUN/hf.pt --device-map auto
    QWEN4_MOE_VISUAL_INPUTS=$RUN/inputs/visual.pt \\
        python -m torch.distributed.run --standalone --nproc-per-node=8 \\
        $RUNNER megatron --hf-path $HF --tokens $RUN/inputs/tokens.json \\
        --adapter $MODULE --output $RUN/megatron --tp 2 --ep 4
    python $RUNNER compare --reference $RUN/hf.pt --megatron $RUN/megatron

``reference`` needs a Transformers release that implements Qwen4-MoE (>= 5.26), which may
be a different environment from the Megatron capture: run as a script, ``prepare`` and
``reference`` import only ``torch`` and ``transformers``. The image is synthetic and
deterministic, so no image processor or remote tokenizer code is involved; any
``visual.pt`` holding processor outputs under the same two keys works as well.

Text-only validation uses the shared runner's own ``reference`` command. Its
``megatron`` capture takes this module as ``--adapter`` too, without
``QWEN4_MOE_VISUAL_INPUTS``: the runner requires explicit context-parallel layouts,
which :func:`configure_model` sets. For FP32, ``reference --dtype float32`` takes either
``--inputs-dir`` or, for text, ``--text-tokens``, and the capture sets ``QWEN4_MOE_PRECISION``.
The FP32 n-gram table is one 76 GiB tensor: ``--device-map cpu`` keeps the reference off
80 GB GPUs, and the capture needs ``QWEN4_MOE_PLE_SHARDING=ep``.

Every Megatron capture writes ``adapter.json`` beside its logits with the settings below.

Environment controls, read by the adapter hooks:

* ``QWEN4_MOE_VISUAL_INPUTS``: ``visual.pt`` to feed the vision tower. Unset for text.
* ``QWEN4_MOE_PLE_SHARDING``: ``tp`` (default) keeps the n-gram table tensor-parallel;
  ``ep`` freezes it and shards it across expert-parallel ranks, which lowers per-rank
  memory from the full 41 GB BF16 table at TP1 to one EP share. Values are unchanged.
* ``QWEN4_MOE_PRECISION``: ``bf16`` (default, the runner's precision) or ``fp32``. An FP32
  capture, and ``reference --dtype float32``, must be launched with
  ``NVIDIA_TF32_OVERRIDE=0`` and without ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1``, which the
  NGC PyTorch container exports (``env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE ...``): torch's
  TF32 switches, which FP32 mode turns off, do not reach Transformer Engine's GEMM.
  Triton's ``tl.dot`` in the Gated DeltaNet kernels also defaults to TF32 for FP32 inputs;
  ``TRITON_F32_DEFAULT=ieee`` (with its own ``TRITON_CACHE_DIR``) makes those IEEE too.
  Both captures record the settings. The runner's ``run.json`` always reports ``bfloat16``.
* ``QWEN4_MOE_HF_ROUTES``: ``routes.pt`` of ``reference --routes-output`` for the same
  tokens. Every MoE router then takes Hugging Face's expert IDs through Megatron Core's
  router replay and computes its own mixing weights for them. ``adapter.json`` counts the
  tokens Megatron would have routed differently before the replacement. Needs TP1, where
  every router sees the whole sequence. A replayed capture is an intervention: report it
  apart from the ordinary one.
* ``QWEN4_MOE_HF_ROUTE_WEIGHTS``: ``1`` makes the replay also take Hugging Face's FP32
  mixing weights, which isolates the expert computation from the router's.
"""

import argparse
import importlib.metadata
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

VISUAL_INPUTS_ENV = "QWEN4_MOE_VISUAL_INPUTS"
PLE_SHARDING_ENV = "QWEN4_MOE_PLE_SHARDING"
PRECISION_ENV = "QWEN4_MOE_PRECISION"
ROUTES_ENV = "QWEN4_MOE_HF_ROUTES"
ROUTE_WEIGHTS_ENV = "QWEN4_MOE_HF_ROUTE_WEIGHTS"
# Normalization of the released preprocessor_config.json.
_IMAGE_MEAN = _IMAGE_STD = 0.5
# Where megatron_logits() writes adapter.json: the runner passes its arguments only to
# configure_model().
_capture_dir: Path | None = None


def configure_model(cfg: Any, args: argparse.Namespace) -> None:
    """Runner hook: make the capture layout explicit before the config is finalized."""
    transformer = cfg.transformer
    # Bridge configs resolve "auto" layouts at finalize(); the runner checks them earlier.
    transformer.linear_cp_layout = "zigzag"
    transformer.attention_cp_layout = "zigzag"
    sharding = os.environ.get(PLE_SHARDING_ENV, "tp")
    if sharding not in ("tp", "ep"):
        raise ValueError(f"{PLE_SHARDING_ENV} must be 'tp' or 'ep', got {sharding!r}")
    if sharding == "ep":
        transformer.ple_freeze_ngram_embeddings = True
        transformer.ple_embedding_sharding = "ep"
    precision = os.environ.get(PRECISION_ENV, "bf16")
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"{PRECISION_ENV} must be 'bf16' or 'fp32', got {precision!r}")
    if precision == "fp32":
        # cuDNN indexed QSA only supports BF16/FP16. The FP32 reference uses
        # the same selection with an explicit attention mask.
        transformer.qsa_sparse_backend = "dense_masked"
        transformer.params_dtype = transformer.pipeline_dtype = torch.float32
        transformer.bf16 = False
        _require_fp32_arithmetic()
    if os.environ.get(ROUTES_ENV):
        transformer.moe_enable_routing_replay = True
        if _replays_weights() and transformer.moe_router_pre_softmax:
            # _recording_topk() relies on the router's softmax over the selected logits.
            raise ValueError(f"{ROUTE_WEIGHTS_ENV} needs a router that selects before softmax")
    if os.environ.get(VISUAL_INPUTS_ENV) and getattr(args, "text_only", False):
        raise ValueError("Image + text validation needs the full model, not --text-only.")
    global _capture_dir
    _capture_dir = getattr(args, "output", None)


def _require_fp32_arithmetic() -> None:
    """Refuse an FP32 capture that would compute its matrix products in TF32.

    FP32 is the accuracy comparison here. torch's switches, turned off below, do not reach
    Transformer Engine's GEMM: it uses TF32 for FP32 inputs unless the launch environment
    tells the NVIDIA libraries not to.
    """
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise ValueError("FP32 validation needs NVIDIA_TF32_OVERRIDE=0 in the launch environment")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise ValueError(
            "FP32 validation inherited TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1; launch it with "
            "env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
        )
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


def _tf32_record() -> dict[str, Any]:
    """The TF32 switches in force, for the record of a capture."""
    return {
        "matmul": torch.backends.cuda.matmul.allow_tf32,
        "cudnn": torch.backends.cudnn.allow_tf32,
        **{
            name: os.environ.get(name)
            for name in (
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "TRITON_F32_DEFAULT",
            )
        },
    }


def megatron_logits(
    stage: torch.nn.Module, tokens: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Runner hook: forward one sequence, with the prepared image when one is configured.

    The vision-language model derives its three-axis rotary positions from the token IDs
    and image grid, so the runner's one-dimensional positions are only a placeholder.
    """
    visual = {}
    path = os.environ.get(VISUAL_INPUTS_ENV)
    if path:
        visual = {
            name: value.to(tokens.device)
            for name, value in _read_visual(Path(path)).items()
            if name in ("pixel_values", "image_grid_thw")
        }
    replay = _replay_hf_routes(tokens, positions) if os.environ.get(ROUTES_ENV) else None
    logits = stage(tokens, positions, None, runtime_gather_output=True, **visual)
    record = {
        "precision": os.environ.get(PRECISION_ENV, "bf16"),
        "tf32": _tf32_record(),
        "ple_sharding": os.environ.get(PLE_SHARDING_ENV, "tp"),
        "visual_inputs": path,
        "hf_route_replay": _finish_replay(replay) if replay is not None else None,
    }
    if _capture_dir is not None and torch.distributed.get_rank() == 0:
        (_capture_dir / "adapter.json").write_text(json.dumps(record, indent=2) + "\n")
    return logits


def _replays_weights() -> bool:
    return os.environ.get(ROUTE_WEIGHTS_ENV, "0") == "1"


def _replay_hf_routes(tokens: torch.Tensor, positions: torch.Tensor) -> list[dict[str, Any]]:
    """Make every router take the expert IDs Hugging Face chose for these tokens.

    Returns the per-layer records that the forward fills, see :func:`_recording_topk`.
    """
    from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction

    routes = torch.load(os.environ[ROUTES_ENV], map_location="cpu", weights_only=True)
    order = positions.flatten().cpu()
    if not torch.equal(routes["tokens"][0, order], tokens.flatten().cpu()):
        raise ValueError(f"{ROUTES_ENV} was captured for other tokens")
    expert_ids = routes["expert_ids"][:, order].to(tokens.device)  # [layer, token, top-k]
    ranked = expert_ids.sort(-1).values
    if (ranked[..., 1:] == ranked[..., :-1]).any():
        raise ValueError("Each token's replayed expert IDs must be distinct")
    replays = RouterReplay.get_instances()
    if len(replays) != expert_ids.shape[0]:
        raise ValueError(f"Routes for {expert_ids.shape[0]} layers, {len(replays)} routers")
    weights = [None] * len(replays)
    if _replays_weights():
        weights = routes["weights"][:, order].to(tokens.device)
        if weights.dtype != torch.float32 or (weights.sum(-1) - 1).abs().max() > 1e-5:
            raise ValueError("Replayed mixing weights must be FP32 and sum to one per token")
    records: list[dict[str, Any]] = []
    for replay, target, weight in zip(replays, expert_ids, weights):
        replay.set_target_indices(target)
        replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        replay.get_replay_topk = _recording_topk(replay, target, weight, order, records)
    return records


def _recording_topk(
    replay: Any,
    target: torch.Tensor,
    weights: torch.Tensor | None,
    order: torch.Tensor,
    records: list,
):
    """Wrap one router's replayed top-k to record the choice it would have made itself.

    With ``weights``, the router also gets selected logits whose softmax is those weights.
    """

    def get_replay_topk(scores: torch.Tensor, topk: int, *args: Any, **kwargs: Any):
        if scores.shape[0] != target.shape[0] or topk != target.shape[1]:
            raise ValueError("Route replay needs every router to see the whole sequence (TP1)")
        if int(target.max()) >= scores.shape[1]:
            raise ValueError("Replayed expert ID outside this router's experts")
        values, native = scores.float().topk(topk + 1, dim=1)
        differs = (native[:, :topk].sort(1).values != target.sort(1).values).any(1)
        # Router-logit gap between the last expert chosen and the first one left out.
        margin = values[:, topk - 1] - values[:, topk]
        records.append(
            {
                "layer": replay.layer_number,
                "tokens": scores.shape[0],
                "native_choice_differs": int(differs.sum()),
                "first_differing_position": (
                    int(order[differs.cpu()].min()) if differs.any() else None
                ),
                "largest_margin_where_differs": (
                    float(margin[differs].max()) if differs.any() else None
                ),
                "median_margin": float(margin.median()),
            }
        )
        selected, indices = type(replay).get_replay_topk(replay, scores, topk, *args, **kwargs)
        if weights is not None:
            selected = weights.log().to(selected.dtype)
        return selected, indices

    return get_replay_topk


def _finish_replay(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Restore the routers and summarize the replay for ``adapter.json``."""
    from megatron.core.transformer.moe.router_replay import RouterReplay

    replays = RouterReplay.get_instances()
    for replay in replays:
        del replay.get_replay_topk
    RouterReplay.clear_global_router_replay_action()
    RouterReplay.clear_global_indices()
    if len(records) != len(replays):
        raise RuntimeError(f"{len(records)} router calls for {len(replays)} routers")
    return {
        "routes": os.environ[ROUTES_ENV],
        "replaced": (
            "expert IDs and FP32 mixing weights"
            if _replays_weights()
            else "expert IDs; Megatron computes the mixing weights for them"
        ),
        "native_choice_differs": (
            "tokens whose expert set Megatron would have chosen differently before the "
            "replacement, on the replayed trajectory"
        ),
        "tokens_routed": sum(record["tokens"] for record in records),
        "tokens_native_choice_differs": sum(r["native_choice_differs"] for r in records),
        "layers": records,
    }


def _read_visual(path: Path) -> dict[str, torch.Tensor]:
    visual = torch.load(path, map_location="cpu", weights_only=True)
    pixel_values, grid = visual.get("pixel_values"), visual.get("image_grid_thw")
    if pixel_values is None or grid is None:
        raise ValueError(f"{path} must hold 'pixel_values' and 'image_grid_thw'")
    if grid.ndim != 2 or grid.shape[1] != 3 or pixel_values.shape[0] != int(grid.prod(1).sum()):
        raise ValueError("pixel_values rows must equal the patches described by image_grid_thw")
    return visual


def _read_tokens(path: Path) -> list[int]:
    raw = json.loads(path.read_text())["input_ids"]
    if not isinstance(raw, list) or len(raw) != 1 or not raw[0]:
        raise ValueError(f"{path} must contain input_ids: [[...]] for one nonempty sequence")
    if any(type(token) is not int or token < 0 for token in raw[0]):
        raise ValueError("Token IDs must be nonnegative integers")
    return raw[0]


def synthetic_image(height: int, width: int, channels: int, seed: int) -> torch.Tensor:
    """A deterministic ``[channels, height, width]`` image in ``[0, 1]`` with spatial structure."""
    generator = torch.Generator().manual_seed(seed)
    y = torch.linspace(0, 1, height).view(1, height, 1)
    x = torch.linspace(0, 1, width).view(1, 1, width)
    phase = torch.arange(channels, dtype=torch.float32).view(channels, 1, 1) / channels
    waves = torch.sin(2 * math.pi * (3 * x + phase)) * torch.cos(2 * math.pi * (2 * y - phase))
    noise = torch.randn(channels, height, width, generator=generator)
    return (0.5 + 0.25 * waves + 0.2 * (x * y - 0.25) + 0.05 * noise).clamp(0, 1)


def image_to_patches(
    image: torch.Tensor, patch_size: int, temporal_patch_size: int, merge_size: int
) -> torch.Tensor:
    """Flatten a normalized image into the vision tower's patch rows.

    Rows follow the Qwen image processors: the patches of one ``merge_size`` x
    ``merge_size`` block are adjacent, and each row holds ``(channel, frame, y, x)``.
    A still image repeats across the temporal patch.
    """
    channels, height, width = image.shape
    blocks_h = height // (patch_size * merge_size)
    blocks_w = width // (patch_size * merge_size)
    frames = image.unsqueeze(0).expand(temporal_patch_size, -1, -1, -1)
    patches = frames.reshape(
        temporal_patch_size,
        channels,
        blocks_h,
        merge_size,
        patch_size,
        blocks_w,
        merge_size,
        patch_size,
    )
    patches = patches.permute(2, 5, 3, 6, 1, 0, 4, 7)
    return patches.reshape(-1, channels * temporal_patch_size * patch_size * patch_size)


def synthetic_pixel_values(
    vision: Mapping[str, Any], image_size: Sequence[int], seed: int
) -> tuple[torch.Tensor, list[int]]:
    """Patch rows and the ``[frames, rows, columns]`` patch grid of one synthetic image.

    ``vision`` is the checkpoint's vision config. The image is normalized as the Qwen image
    processors do, so the rows are what a processor would return as ``pixel_values``.
    """
    patch, merge = vision["patch_size"], vision["spatial_merge_size"]
    height, width = image_size
    if height % (patch * merge) or width % (patch * merge) or min(height, width) <= 0:
        raise ValueError(f"Image sides must be positive multiples of {patch * merge}")
    image = synthetic_image(height, width, vision.get("in_channels", 3), seed)
    rows = image_to_patches(
        (image - _IMAGE_MEAN) / _IMAGE_STD, patch, vision["temporal_patch_size"], merge
    )
    return rows, [1, height // patch, width // patch]


def _versions() -> dict[str, str]:
    versions = {}
    for package in ("torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def prepare(args: argparse.Namespace) -> None:
    """Write ``tokens.json``, ``visual.pt`` and ``inputs.json`` for both captures."""
    config = json.loads((args.hf_path / "config.json").read_text())
    vision = config["vision_config"]
    height, width = args.image_size
    pixel_values, grid = synthetic_pixel_values(vision, args.image_size, args.seed)
    image_tokens = grid[1] * grid[2] // vision["spatial_merge_size"] ** 2

    text = _read_tokens(args.text_tokens)
    reserved = {
        config[name]
        for name in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        )
    }
    if reserved.intersection(text):
        raise ValueError("--text-tokens must not already contain vision tokens")
    if not 0 <= args.insert_at <= len(text):
        raise ValueError(f"--insert-at must be in [0, {len(text)}]")
    block = [config["vision_start_token_id"]]
    block += [config["image_token_id"]] * image_tokens
    block += [config["vision_end_token_id"]]
    tokens = text[: args.insert_at] + block + text[args.insert_at :]
    if len(tokens) % args.length_multiple:
        raise ValueError(
            f"The sequence has {len(tokens)} tokens ({len(text)} text, {len(block)} image block), "
            f"which is not a multiple of {args.length_multiple}. Adjust the text length: the "
            "runner needs 2*CP, and CP*TP with sequence parallelism, to divide it."
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "tokens.json").write_text(json.dumps({"input_ids": [tokens]}) + "\n")
    torch.save(
        {"pixel_values": pixel_values, "image_grid_thw": torch.tensor([grid])},
        args.output_dir / "visual.pt",
    )
    record = {
        "image": "synthetic",
        "image_size": [height, width],
        "image_grid_thw": grid,
        "image_tokens": image_tokens,
        "insert_at": args.insert_at,
        "seed": args.seed,
        "sequence_length": len(tokens),
        "text_tokens": len(text),
    }
    (args.output_dir / "inputs.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def reference(args: argparse.Namespace) -> None:
    """Capture Hugging Face logits in the shared runner's reference format.

    ``--inputs-dir`` captures image + text logits. ``--text-tokens`` captures text logits as
    the shared runner does, for the precision that runner does not offer. ``--routes-output``
    also saves every decoder layer's expert IDs and FP32 mixing weights, for a route replay.
    """
    import transformers

    for output in (args.output, args.routes_output):
        if output is not None and output.exists():
            raise FileExistsError(output)
    if (args.inputs_dir is None) == (args.text_tokens is None):
        raise ValueError("Pass exactly one of --inputs-dir and --text-tokens")
    architecture = json.loads((args.hf_path / "config.json").read_text())["architectures"][0]
    if not hasattr(transformers, architecture):
        raise RuntimeError(
            f"transformers {transformers.__version__} does not implement {architecture}; "
            "capture the reference with transformers >= 5.26."
        )
    text_only = args.inputs_dir is None
    token_file = args.text_tokens if text_only else args.inputs_dir / "tokens.json"
    tokens = torch.tensor([_read_tokens(token_file)], dtype=torch.long)
    if args.dtype == "float32":
        _require_fp32_arithmetic()

    torch.manual_seed(args.seed)
    kwargs = dict(
        dtype=getattr(torch, args.dtype),
        local_files_only=True,
        attn_implementation=args.hf_attention,
    )
    if args.device_map:
        kwargs["device_map"] = args.device_map
    auto_class = "AutoModelForCausalLM" if text_only else "AutoModelForImageTextToText"
    model = getattr(transformers, auto_class).from_pretrained(args.hf_path, **kwargs).eval()
    if not args.device_map:
        model = model.cuda()
    routes: list[tuple[torch.Tensor, torch.Tensor]] = []
    routers = [m for name, m in model.named_modules() if name.endswith(".mlp.gate")]

    def save_route(_module: Any, _inputs: Any, output: tuple[torch.Tensor, ...]) -> None:
        # The router returns (logits, top-k mixing weights, top-k expert IDs). Its weights are
        # the FP32 ones below, cast to the model dtype.
        logits, cast_weights, expert_ids = output
        weights = torch.softmax(logits.float(), dim=-1).gather(1, expert_ids)
        weights = weights / weights.sum(-1, keepdim=True)
        if not torch.allclose(weights, cast_weights.float(), rtol=1e-2, atol=1e-4):
            raise ValueError("The router's mixing weights are not its normalized top-k softmax")
        routes.append((expert_ids.cpu(), weights.cpu()))

    if args.routes_output:
        for router in routers:
            router.register_forward_hook(save_route)
    device = model.get_input_embeddings().weight.device
    input_ids = tokens.to(device)
    with torch.no_grad():
        if text_only:
            logits = model(input_ids=input_ids, use_cache=False).logits
        else:
            visual = _read_visual(args.inputs_dir / "visual.pt")
            logits = model(
                input_ids=input_ids,
                pixel_values=visual["pixel_values"].to(device),
                image_grid_thw=visual["image_grid_thw"].to(device),
                # Transformers derives the multimodal rotary positions from modality types.
                mm_token_type_ids=(input_ids == model.config.image_token_id).int(),
            ).logits
    if logits.shape[:2] != tokens.shape or not torch.isfinite(logits).all():
        raise ValueError("HF output must be finite [batch, sequence, vocabulary] logits")
    record = {
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "versions": _versions(),
        "architecture": type(model).__name__,
        "dtype": args.dtype,
        "tf32": _tf32_record(),
        "inputs": (
            {"text_tokens": tokens.shape[1]}
            if text_only
            else json.loads((args.inputs_dir / "inputs.json").read_text())
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": tokens, "logits": logits.cpu(), "record": record}, args.output)
    if args.routes_output:
        if len(routes) != len(routers) or not routers:
            raise ValueError("Expected one call of every decoder layer's router")
        if any(ids.shape[0] != tokens.shape[1] for ids, _ in routes):
            raise ValueError("Expected every router to see the whole sequence")
        expert_ids = torch.stack([ids for ids, _ in routes])
        weights = torch.stack([weights for _, weights in routes])
        torch.save(
            {"tokens": tokens, "expert_ids": expert_ids, "weights": weights}, args.routes_output
        )


def main() -> None:
    """Run the ``prepare`` or ``reference`` command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("prepare", help="Write the shared image + text inputs")
    sub.add_argument("--hf-path", type=Path, required=True, help="Local HF checkpoint or config")
    sub.add_argument("--text-tokens", type=Path, required=True, help="JSON with input_ids: [[...]]")
    sub.add_argument("--output-dir", type=Path, required=True)
    sub.add_argument("--image-size", type=int, nargs=2, default=(448, 448), metavar=("H", "W"))
    sub.add_argument("--insert-at", type=int, default=0, help="Text index of the image block")
    sub.add_argument("--length-multiple", type=int, default=2)
    sub.add_argument("--seed", type=int, default=1234)

    sub = commands.add_parser("reference", help="Capture Hugging Face logits")
    sub.add_argument("--hf-path", type=Path, required=True, help="Existing local HF checkpoint")
    sub.add_argument("--inputs-dir", type=Path, help="Output of prepare, for image + text")
    sub.add_argument("--text-tokens", type=Path, help="JSON with input_ids: [[...]], for text")
    sub.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--routes-output", type=Path, help="Also save the routers' choices here")
    sub.add_argument("--source-revision", help="Source revision for the run record")
    sub.add_argument("--device-map", choices=("auto", "balanced", "cpu"))
    sub.add_argument("--hf-attention", default="eager")
    sub.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()
    {"prepare": prepare, "reference": reference}[args.command](args)


if __name__ == "__main__":
    main()
