# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.

"""General-use Post-Training Quantization (PTQ) CLI for Megatron-LM using ModelOpt.

Supports two input modes:
  1. Hugging Face checkpoint via in-tree Megatron-Bridge AutoBridge (`--hf-model`), using the
     native ModelConfig / ConfigContainer stack with no `conf/*.sh` boilerplate.
  2. Existing Megatron-Core `torch_dist` checkpoint (`--load`), reading `run_config.yaml` when
     present or accepting `--config` (`InferenceConfigContainer` YAML) / legacy CLI model flags
     for internal checkpoints without a Hugging Face source.

Supports saving a quantized Megatron `torch_dist` checkpoint (`--save`), optional direct
Hugging Face deployment / vLLM fake-quant export (`--export-hf-dir`), ModelOpt YAML PTQ
recipes (`--recipe`), mixed-precision `mtq.auto_quantize` (`--auto-quantize-bits`), and an
optional in-process MMLU gate (`--eval-mmlu-fraction`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import sys
import warnings
from typing import Any

import torch
import torch.distributed as dist
from tqdm import tqdm

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modelopt.torch.quantization as mtq
from modelopt.recipe import ModelOptPTQRecipe, load_recipe
from modelopt.torch.quantization.config import _default_disabled_quantizer_cfg
from modelopt.torch.utils.plugins import megatron_generate, megatron_prefill
from modelopt.torch.utils.plugins.megatron_generate import cp_split_sequence

try:
    from modelopt.recipe.presets import KV_QUANT_CFG_CHOICES as PRESET_KV_QUANT_CFG_CHOICES
    from modelopt.recipe.presets import QUANT_CFG_CHOICES as PRESET_QUANT_CFG_CHOICES
except ImportError:
    PRESET_QUANT_CFG_CHOICES = {}
    PRESET_KV_QUANT_CFG_CHOICES = {}

# Optional internal quantization plugins (live in modelopt_internal, which registers choices on mtq).
for _plugin_mod in (
    "modelopt_internal.torch.quantization.plugins.psx_formats",
    "modelopt_internal.torch.quantization.plugins.luts",
    "modelopt.torch.quantization.plugins.psx_formats",
    "modelopt.torch.quantization.plugins.luts",
):
    try:
        __import__(_plugin_mod)
    except ImportError:
        pass

from megatron.bridge import AutoBridge
from megatron.core import parallel_state
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.utils import get_batch_on_this_cp_rank, unwrap_model
from megatron.post_training.arguments import add_modelopt_args
from megatron.post_training.model_config import (
    build_inference_models,
    modelopt_inference_config_from_args,
)
from megatron.post_training.utils import print_distributed_quant_summary, report_current_memory_info
from megatron.training import get_args, initialize_megatron
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.config import InferenceConfigContainer
from megatron.training.global_vars import set_run_config
from megatron.training.models.transforms import ModelTransformConfig
from megatron.training.utils import print_rank_0
from tools.post_training.dataset_utils import build_calibration_dataloader

warnings.filterwarnings("ignore")

KV_QUANT_CFG_CHOICES: dict[str, str] = {
    "none": "none",
    "fp8": "FP8_KV_CFG",
    "fp8_affine": "FP8_AFFINE_KV_CFG",
    "nvfp4": "NVFP4_KV_CFG",
    "nvfp4_affine": "NVFP4_AFFINE_KV_CFG",
    "nvfp4_rotate": "NVFP4_KV_ROTATE_CFG",
}


def get_quant_cfg_choices() -> dict[str, dict[str, Any]]:
    """Build the full dictionary of supported quantization configs (presets + mtq choices)."""
    choices: dict[str, dict[str, Any]] = {}
    for name in mtq.config.choices:
        choices[name] = getattr(mtq, name)
    for preset_name, cfg in PRESET_QUANT_CFG_CHOICES.items():
        choices.setdefault(preset_name, cfg)
    return choices


def _add_quantize_options(group: argparse._ArgumentGroup) -> None:
    """Register shared PTQ, calibration, export, and validation flags on an argument group."""
    # Source & export options (HF AutoBridge mode)
    group.add_argument(
        "--hf-model",
        type=str,
        default=None,
        help=(
            "Hugging Face model ID or local path to load via Megatron-Bridge AutoBridge. "
            "When set, model architecture and weights come from HF with no legacy model flags."
        ),
    )
    group.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional InferenceConfigContainer YAML to load a native Megatron checkpoint.",
    )
    group.add_argument(
        "--export-hf-dir",
        type=str,
        default=None,
        help="Optional directory to export the quantized checkpoint directly to Hugging Face format.",
    )
    group.add_argument(
        "--export-vllm-fq",
        action="store_true",
        default=False,
        help="With --export-hf-dir, fold weights into BF16 with quantizer sidecars for vLLM fake-quant.",
    )
    group.add_argument(
        "--no-clamp-kv-scales",
        action="store_false",
        dest="clamp_kv_scales",
        default=True,
        help="Preserve learned FP8 KV-cache scales instead of clamping to >= 1.0 during HF export.",
    )
    group.add_argument(
        "--no-moe-grouped-gemm",
        action="store_true",
        default=False,
        help="Force SequentialMLP instead of TEGroupedMLP for MoE experts.",
    )

    # Quantization config options
    group.add_argument(
        "--recipe",
        type=str,
        default=None,
        help=(
            "ModelOpt PTQ recipe YAML path or builtin name (e.g. 'general/ptq/nvfp4_default-kv_fp8'). "
            "Authoritative for quant_cfg, algorithm, and KV-cache config."
        ),
    )
    group.add_argument(
        "--quant-cfg",
        type=str,
        default=None,
        help="Alias for --export-quant-cfg (preset name like 'nvfp4'/'fp8' or full mtq config name).",
    )
    group.add_argument("--compress", action="store_true", help="Compress weights to real low-bit format.")
    group.add_argument(
        "--disable-qkv-quant",
        action="store_true",
        help="Disable quantization on self-attention Q/K/V linear projections (*linear_qkv*).",
    )
    group.add_argument("--weight-only", action="store_true", help="Disable activation quantization.")

    # AutoQuantize options
    group.add_argument(
        "--auto-quantize-bits",
        type=float,
        default=None,
        help="Target effective bits for mtq.auto_quantize per-layer mixed-precision search.",
    )
    group.add_argument(
        "--auto-quantize-formats",
        type=str,
        nargs="+",
        default=["NVFP4_DEFAULT_CFG", "FP8_DEFAULT_CFG"],
        help="Quantization format names to search over in auto_quantize.",
    )
    group.add_argument(
        "--auto-quantize-method",
        type=str,
        default="gradient",
        choices=["gradient", "kl_div"],
        help="Sensitivity scoring method for auto_quantize.",
    )
    group.add_argument(
        "--auto-quantize-score-size",
        type=int,
        default=128,
        help="Number of calibration samples for auto_quantize sensitivity scoring.",
    )
    group.add_argument(
        "--auto-quantize-checkpoint",
        type=str,
        default=None,
        help="Optional path to save/restore auto_quantize search state across runs.",
    )

    # Calibration dataset options
    group.add_argument(
        "--calib-size",
        type=int,
        default=1024,
        help="Number of samples to use for PTQ calibration.",
    )
    group.add_argument(
        "--calib-dataset-path-or-name",
        type=str,
        default="nemotron-post-training-dataset-v2",
        help=(
            "Calibration dataset: local file (.jsonl/.json/.parquet/.arrow), local directory "
            "(Arrow save_to_disk, HF mirror, or shard folder), registered name, or HF Hub ID."
        ),
    )
    group.add_argument(
        "--calib-dataset-config",
        type=str,
        default=None,
        help="Optional HuggingFace dataset config/subset name override for calibration.",
    )
    group.add_argument(
        "--calib-dataset-split",
        type=str,
        default=None,
        help="Optional split override for calibration dataset.",
    )
    group.add_argument(
        "--calib-local-root",
        type=str,
        default=None,
        help="Optional local HF dataset root (e.g. /hf-local) for offline combo resolution.",
    )
    group.add_argument(
        "--calib-max-sequence-length",
        type=int,
        default=4096,
        help="Maximum sequence length for calibration.",
    )
    group.add_argument(
        "--calib-batch-size",
        type=int,
        default=1,
        help="Batch size for calibration.",
    )
    group.add_argument(
        "--calib-use-random-offset",
        action="store_true",
        help="Slice long calibration documents from deterministic random offsets.",
    )
    group.add_argument(
        "--no-calib-pack",
        action="store_false",
        dest="calib_pack",
        default=True,
        help="Disable EOS-separated global-stream document packing during calibration.",
    )

    # Post-quantization sanity generation & optional backup MMLU gate (Option A)
    group.add_argument(
        "--prompts",
        type=str,
        default="Hello!|Born in California, Soyer trained as a",
        help="Sanity-check prompts separated by '|'.",
    )
    group.add_argument(
        "--references",
        type=str,
        default="",
        help="Optional expected outputs separated by '|' (must match number of prompts if set).",
    )
    group.add_argument(
        "--skip-generate",
        action="store_true",
        default=False,
        help="Skip the post-quantization generation sanity check.",
    )
    group.add_argument(
        "--generate-output-len",
        type=int,
        default=32,
        help="Number of tokens to generate per prompt in the sanity check.",
    )
    group.add_argument(
        "--eval-mmlu-fraction",
        type=float,
        default=None,
        help="Optional backup in-process MMLU evaluation fraction (e.g. 0.05). Disabled when unset.",
    )
    group.add_argument(
        "--eval-mmlu-batch-size",
        type=int,
        default=4,
        help="Batch size for optional in-process MMLU evaluation.",
    )
    group.add_argument(
        "--eval-mmlu-few-shots",
        type=int,
        default=0,
        help="Few-shot count for optional in-process MMLU evaluation.",
    )
    group.add_argument(
        "--eval-mmlu-lower-bound",
        type=float,
        default=None,
        help="Optional minimum MMLU score assertion when --eval-mmlu-fraction is set.",
    )


def build_bridge_arg_parser() -> argparse.ArgumentParser:
    """Clean standalone CLI parser for the primary AutoBridge (--hf-model) path."""
    parser = argparse.ArgumentParser(
        description="Post-training quantization of Hugging Face models in Megatron-LM via AutoBridge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io_group = parser.add_argument_group("Model & Parallelism")
    io_group.add_argument("--trust-remote-code", action="store_true", default=False)
    io_group.add_argument("--tokenizer-model", type=str, default=None)
    io_group.add_argument("--save", type=str, default=None, help="Output Megatron torch_dist checkpoint dir.")
    io_group.add_argument("--load", type=str, default=None, help="Existing Megatron checkpoint dir (optional).")
    io_group.add_argument("--tensor-model-parallel-size", "--tp-size", dest="tensor_model_parallel_size", type=int, default=1)
    io_group.add_argument("--pipeline-model-parallel-size", "--pp-size", dest="pipeline_model_parallel_size", type=int, default=1)
    io_group.add_argument("--expert-model-parallel-size", "--ep-size", dest="expert_model_parallel_size", type=int, default=1)
    io_group.add_argument("--expert-tensor-parallel-size", "--etp-size", dest="expert_tensor_parallel_size", type=int, default=1)
    io_group.add_argument("--context-parallel-size", "--cp-size", dest="context_parallel_size", type=int, default=1)
    io_group.add_argument("--seq-length", type=int, default=None, help="Override model sequence length.")
    io_group.add_argument(
        "--max-position-embeddings",
        type=int,
        default=None,
        help="Optional alias for --seq-length when --seq-length is unset.",
    )
    io_group.add_argument("--export-quant-cfg", type=str, default=None)
    io_group.add_argument(
        "--export-kv-cache-quant",
        type=str,
        default="none",
        choices=list(KV_QUANT_CFG_CHOICES.keys()),
    )
    io_group.add_argument("--export-default-te-spec", action="store_true", default=False)
    io_group.add_argument("--export-force-local-attention", action="store_true", default=False)
    io_group.add_argument("--export-real-quant-cfg", type=str, default="None")

    ptq_group = parser.add_argument_group("ModelOpt PTQ")
    _add_quantize_options(ptq_group)
    return parser


def add_legacy_ptq_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Extra-args provider when running via legacy Megatron CLI (--load without --hf-model)."""
    group = parser.add_argument_group(title="ModelOpt PTQ")
    _add_quantize_options(group)
    add_modelopt_args(parser)
    return parser


def validate_ptq_args(args: argparse.Namespace) -> None:
    """Validate PTQ arguments and normalize aliases."""
    if getattr(args, "quant_cfg", None) is not None and getattr(args, "export_quant_cfg", None) is None:
        args.export_quant_cfg = args.quant_cfg

    if getattr(args, "num_layers_per_virtual_pipeline_stage", None) is not None:
        raise ValueError("Interleaved virtual pipeline schedule is not supported for PTQ.")

    prompts = args.prompts.split("|")
    if args.references:
        refs = args.references.split("|")
        if len(refs) != len(prompts):
            raise ValueError(
                f"--references has {len(refs)} entries but --prompts has {len(prompts)}."
            )

    cp_size = getattr(args, "context_parallel_size", 1) or 1
    pp_size = getattr(args, "pipeline_model_parallel_size", 1) or 1
    uses_calibration = args.auto_quantize_bits is not None or (
        (args.export_quant_cfg is not None or args.recipe is not None) and not args.weight_only
    )
    if uses_calibration and cp_size > 1 and args.calib_max_sequence_length % (2 * cp_size) != 0:
        raise ValueError(
            "--calib-max-sequence-length must be a multiple of 2 * --context-parallel-size "
            "when context parallelism is enabled."
        )

    if args.auto_quantize_bits is not None:
        if args.export_quant_cfg is not None:
            print_rank_0("WARNING: --auto-quantize-bits overrides --export-quant-cfg.")
            args.export_quant_cfg = None
        if args.recipe is not None:
            print_rank_0("WARNING: --auto-quantize-bits overrides --recipe.")
            args.recipe = None
        if pp_size > 1:
            raise ValueError("auto_quantize currently requires pipeline-model-parallel-size=1.")
        choices = get_quant_cfg_choices()
        for fmt in args.auto_quantize_formats:
            if fmt not in choices:
                raise ValueError(
                    f"Unknown auto-quantize format '{fmt}'. Available: {sorted(choices.keys())}"
                )


def build_quantization_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve and deepcopy the ModelOpt quantization configuration dict."""
    if args.recipe is not None:
        print_rank_0(f"Using PTQ recipe: {args.recipe}")
        recipe = load_recipe(args.recipe)
        if not isinstance(recipe, ModelOptPTQRecipe):
            raise TypeError(
                f"Expected ModelOptPTQRecipe from '{args.recipe}', got {type(recipe).__name__}."
            )
        ignored = []
        if getattr(args, "export_kv_cache_quant", "none") != "none":
            ignored.append("--export-kv-cache-quant")
        if args.weight_only:
            ignored.append("--weight-only")
        if args.disable_qkv_quant:
            ignored.append("--disable-qkv-quant")
        if ignored:
            print_rank_0(f"WARNING: Ignoring {', '.join(ignored)} because --recipe is authoritative.")
        mtq_config = recipe.quantize.model_dump()
    else:
        choices = get_quant_cfg_choices()
        if args.export_quant_cfg not in choices:
            raise ValueError(
                f"Unsupported quantization config '{args.export_quant_cfg}'. "
                f"Available: {sorted(choices.keys())}"
            )
        mtq_config = copy.deepcopy(choices[args.export_quant_cfg])
        mtq_config["quant_cfg"] = mtq.normalize_quant_cfg_list(mtq_config["quant_cfg"])

        if "AWQ" in args.export_quant_cfg.upper():
            try:
                wq = mtq.find_quant_cfg_entry_by_path(mtq_config["quant_cfg"], "*weight_quantizer")
                wq["block_sizes"][-1] = 128
            except KeyError:
                pass

        if args.disable_qkv_quant:
            mtq_config["quant_cfg"].append({"quantizer_name": "*linear_qkv*", "enable": False})

        kv_mode = getattr(args, "export_kv_cache_quant", "none")
        if kv_mode != "none":
            kv_cfg_name = KV_QUANT_CFG_CHOICES[kv_mode]
            kv_quant_cfg = (
                PRESET_KV_QUANT_CFG_CHOICES[kv_mode]["quant_cfg"]
                if kv_mode in PRESET_KV_QUANT_CFG_CHOICES
                else getattr(mtq, kv_cfg_name)["quant_cfg"]
            )
            mtq_config = mtq.utils.update_quant_cfg_with_kv_cache_quant(mtq_config, kv_quant_cfg)

        if args.weight_only:
            mtq_config["quant_cfg"].append({"quantizer_name": "*input_quantizer", "enable": False})

    # Validate --compress against any enabled KV-cache quantizers in the resolved config.
    if args.compress and any(
        isinstance(entry, dict)
        and "bmm_quantizer" in str(entry.get("quantizer_name", ""))
        and entry.get("enable", True)
        for entry in mtq.normalize_quant_cfg_list(mtq_config["quant_cfg"])
    ):
        raise ValueError("--compress cannot be combined with KV-cache quantization.")

    return mtq_config


def _build_lm_batch_for_autoquant(input_ids: torch.Tensor, cp_group: Any) -> dict[str, torch.Tensor]:
    """Build tokens/labels/position_ids/loss_mask for auto_quantize gradient scoring."""
    batch_size, total_len = input_ids.shape
    seq_len = total_len - 1
    tokens = input_ids[:, :seq_len].contiguous()
    labels = input_ids[:, 1 : seq_len + 1].contiguous()
    position_ids = (
        torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    loss_mask = torch.ones((batch_size, seq_len), dtype=torch.float, device=input_ids.device)
    batch = {
        "tokens": tokens,
        "labels": labels,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
        "attention_mask": None,
    }
    if cp_group is not None and dist.get_world_size(cp_group) > 1:
        batch = get_batch_on_this_cp_rank(batch, dynamic_cp=False, cp_group=cp_group)
    return batch


def run_auto_quantize(unwrapped_model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace) -> dict:
    """Run mtq.auto_quantize mixed-precision search on the unwrapped Megatron model."""
    cp_size = parallel_state.get_context_parallel_world_size() if parallel_state.is_initialized() else 1
    # Request +1 token so input_ids[:, :-1] has exact length calib_max_sequence_length (divisible by 2*cp).
    loader_seq_len = args.calib_max_sequence_length + 1 if cp_size > 1 else args.calib_max_sequence_length
    calib_dataloader = build_calibration_dataloader(
        args.calib_dataset_path_or_name,
        tokenizer,
        num_samples=args.calib_size,
        seq_length=loader_seq_len,
        batch_size=args.calib_batch_size,
        pack=args.calib_pack,
        use_random_offset=args.calib_use_random_offset,
        dataset_config=args.calib_dataset_config,
        split=args.calib_dataset_split,
        local_root=args.calib_local_root,
    )

    def forward_step(model, batch):
        ids = batch["input_ids"][:, : args.calib_max_sequence_length]
        if cp_size > 1:
            ids, pos = cp_split_sequence(ids, get_context_parallel_group())
            return megatron_prefill(model, ids, position_ids=pos)
        return megatron_prefill(model, ids)

    def forward_backward_step(model, batch):
        lm_batch = _build_lm_batch_for_autoquant(
            batch["input_ids"],
            cp_group=get_context_parallel_group() if cp_size > 1 else None,
        )
        loss = model.forward(
            input_ids=lm_batch["tokens"],
            position_ids=lm_batch["position_ids"],
            attention_mask=lm_batch["attention_mask"],
            labels=lm_batch["labels"],
            loss_mask=lm_batch["loss_mask"],
            runtime_gather_output=True,
        )
        loss.mean().backward()

    choices = get_quant_cfg_choices()
    quantization_formats = [copy.deepcopy(choices[fmt]) for fmt in args.auto_quantize_formats]
    disabled_layers = [
        entry["quantizer_name"]
        for entry in _default_disabled_quantizer_cfg
        if "parent_class" not in entry
    ]

    dp_world_size = parallel_state.get_data_parallel_world_size() if parallel_state.is_initialized() else 1
    num_calib_steps = len(calib_dataloader)
    score_samples_per_step = max(dp_world_size * args.calib_batch_size, 1)
    num_score_steps = min(
        num_calib_steps,
        max(math.ceil(args.auto_quantize_score_size / score_samples_per_step), 1),
    )

    print_rank_0(
        f"Running mtq.auto_quantize: bits={args.auto_quantize_bits}, "
        f"formats={args.auto_quantize_formats}, method={args.auto_quantize_method}, "
        f"num_calib_steps={num_calib_steps}, num_score_steps={num_score_steps}"
    )

    _, search_state = mtq.auto_quantize(
        unwrapped_model,
        constraints={"effective_bits": args.auto_quantize_bits},
        quantization_formats=quantization_formats,
        data_loader=calib_dataloader,
        forward_step=forward_step,
        loss_func=None,
        forward_backward_step=forward_backward_step,
        disabled_layers=disabled_layers,
        num_calib_steps=num_calib_steps,
        num_score_steps=num_score_steps,
        verbose=True,
        method=args.auto_quantize_method,
        checkpoint=args.auto_quantize_checkpoint,
    )

    if args.save is not None and (not dist.is_initialized() or dist.get_rank() == 0):
        os.makedirs(args.save, exist_ok=True)
        torch.save(search_state, os.path.join(args.save, "auto_quantize_search_state_rank_0.pth"))
    return search_state


def _make_calibration_forward_loop(tokenizer: Any, args: argparse.Namespace):
    dataloader = build_calibration_dataloader(
        args.calib_dataset_path_or_name,
        tokenizer,
        num_samples=args.calib_size,
        seq_length=args.calib_max_sequence_length,
        batch_size=args.calib_batch_size,
        pack=args.calib_pack,
        use_random_offset=args.calib_use_random_offset,
        dataset_config=args.calib_dataset_config,
        split=args.calib_dataset_split,
        local_root=args.calib_local_root,
    )

    def _forward_loop(model: torch.nn.Module) -> None:
        cp_size = parallel_state.get_context_parallel_world_size() if parallel_state.is_initialized() else 1
        cp_group = get_context_parallel_group() if cp_size > 1 else None
        is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
        for sample in tqdm(dataloader, disable=not is_rank_0):
            if cp_size > 1:
                input_ids, position_ids = cp_split_sequence(sample["input_ids"], cp_group)
                megatron_prefill(
                    model, input_ids, position_ids=position_ids, skip_return_logits=True
                )
            else:
                megatron_prefill(model, sample["input_ids"], skip_return_logits=True)

    return _forward_loop


def _run_sanity_generate(unwrapped_model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace) -> None:
    prompts = args.prompts.split("|")
    references = args.references.split("|") if args.references else [None] * len(prompts)
    unwrapped_model.eval()
    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    for idx, prompt in tqdm(enumerate(prompts), disable=not is_rank_0):
        tokens = tokenizer(prompt, return_tensors="pt")
        generated_ids = megatron_generate(
            unwrapped_model,
            tokens.input_ids.cuda(),
            osl=args.generate_output_len,
            enable_kv_cache=False,
        )
        generated_texts = tokenizer.batch_decode(generated_ids)
        print_rank_0(f"Prompt {idx + 1}: {prompt}\nGenerated: {generated_texts}")
        if references[idx] is not None:
            assert references[idx] == generated_texts[0], (
                f"Mismatch for prompt {idx}: expected {references[idx]!r}, got {generated_texts[0]!r}"
            )


def _run_optional_mmlu(unwrapped_model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace) -> None:
    from modelopt.torch.utils.plugins import megatron_mmlu

    unwrapped_model.eval()
    with torch.no_grad():
        avg = megatron_mmlu(
            unwrapped_model,
            tokenizer,
            few_shots=args.eval_mmlu_few_shots,
            fraction=args.eval_mmlu_fraction,
            batch_size=args.eval_mmlu_batch_size,
        )
    if (not dist.is_initialized() or dist.get_rank() == 0) and args.eval_mmlu_lower_bound is not None:
        assert avg > args.eval_mmlu_lower_bound, (
            f"MMLU accuracy {avg:.4f} below lower bound {args.eval_mmlu_lower_bound}"
        )


def _load_via_autobridge(args: argparse.Namespace):
    from transformers import AutoTokenizer

    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model, trust_remote_code=args.trust_remote_code
    )
    model_config = bridge.get_model_config()
    model_config.transformer.tensor_model_parallel_size = args.tensor_model_parallel_size
    model_config.transformer.pipeline_model_parallel_size = args.pipeline_model_parallel_size
    model_config.transformer.expert_model_parallel_size = args.expert_model_parallel_size
    model_config.transformer.expert_tensor_parallel_size = args.expert_tensor_parallel_size
    model_config.transformer.context_parallel_size = args.context_parallel_size
    model_config.transformer.pipeline_dtype = torch.bfloat16
    model_config.transformer.gradient_accumulation_fusion = False
    if args.seq_length is not None:
        model_config.seq_length = args.seq_length
    elif getattr(args, "max_position_embeddings", None) is not None:
        model_config.seq_length = args.max_position_embeddings
    if args.no_moe_grouped_gemm:
        model_config.transformer.moe_grouped_gemm = False

    model_config.transformations = ModelTransformConfig(
        default_te_spec=args.export_default_te_spec,
        force_local_attention=args.export_force_local_attention,
        real_quant_cfg=args.export_real_quant_cfg,
        moe_grouped_gemm=not args.no_moe_grouped_gemm,
    )

    if args.load is not None:
        model = bridge.load_megatron_model(
            args.load,
            mp_overrides={
                "tensor_model_parallel_size": args.tensor_model_parallel_size,
                "pipeline_model_parallel_size": args.pipeline_model_parallel_size,
                "expert_model_parallel_size": args.expert_model_parallel_size,
                "expert_tensor_parallel_size": args.expert_tensor_parallel_size,
                "context_parallel_size": args.context_parallel_size,
            },
            wrap_with_ddp=False,
        )
    else:
        model = bridge.get_model(model_config, load_weights=True, wrap_with_ddp=False)

    tokenizer_src = args.tokenizer_model or args.hf_model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_src, trust_remote_code=args.trust_remote_code
    )
    return bridge, model, tokenizer


def _load_via_megatron_checkpoint(args: argparse.Namespace):
    from transformers import AutoTokenizer

    # Only force moe_grouped_gemm=False when explicitly requested or using legacy local spec
    # that cannot run grouped GEMMs; preserve moe_grouped_gemm=True for --export-default-te-spec.
    if (
        args.no_moe_grouped_gemm
        and hasattr(args, "moe_grouped_gemm")
        and args.moe_grouped_gemm is True
    ):
        args.moe_grouped_gemm = False

    if args.config is not None:
        cfg = InferenceConfigContainer.from_yaml(args.config)
        if args.load is not None:
            cfg.checkpoint.load = args.load
        if args.save is not None:
            cfg.checkpoint.save = args.save
    else:
        cfg = modelopt_inference_config_from_args(
            args, disable_moe_grouped_gemm=args.no_moe_grouped_gemm
        )

    set_run_config(cfg)
    initialize_megatron(training=False)
    args = get_args()

    model = build_inference_models(cfg)
    if cfg.checkpoint.load is not None:
        load_checkpoint(model, None, None, strict=not args.untie_embeddings_and_output_weights)
        print_rank_0("Done loading Megatron checkpoint.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_model, trust_remote_code=cfg.tokenizer.trust_remote_code
    )
    return None, model, tokenizer, args


def _has_enabled_quantizer(model: list) -> bool:
    from modelopt.torch.quantization.nn import TensorQuantizer

    local = any(
        isinstance(module, TensorQuantizer) and module.is_enabled
        for chunk in model
        for module in unwrap_model(chunk).modules()
    )
    if dist.is_initialized() and torch.cuda.is_available():
        flag = torch.tensor([int(local)], dtype=torch.int, device=torch.cuda.current_device())
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())
    return local


def _export_to_hf(
    bridge: AutoBridge | None,
    model: list,
    args: argparse.Namespace,
) -> None:
    if bridge is None:
        if not args.tokenizer_model:
            raise ValueError("--export-hf-dir without --hf-model requires --tokenizer-model pointing to an HF config.")
        bridge = AutoBridge.from_hf_pretrained(
            args.tokenizer_model, trust_remote_code=getattr(args, "trust_remote_code", False)
        )
    is_quantized = _has_enabled_quantizer(model)
    if args.export_vllm_fq or not is_quantized:
        for chunk in model:
            mtq.fold_weight(unwrap_model(chunk))
        bridge.save_hf_pretrained(model, args.export_hf_dir)
    else:
        bridge.save_hf_pretrained_modelopt(
            model,
            args.export_hf_dir,
            clamp_kv_cache_scales=args.clamp_kv_scales,
        )
    print_rank_0(f"Exported Hugging Face checkpoint to {args.export_hf_dir}")


def main(argv: list[str] | None = None) -> None:
    raw_argv = sys.argv[1:] if argv is None else argv
    # Route to clean AutoBridge CLI when --hf-model is given; otherwise use Megatron CLI for --load.
    use_autobridge = any(tok == "--hf-model" or tok.startswith("--hf-model=") for tok in raw_argv)

    if use_autobridge:
        args = build_bridge_arg_parser().parse_args(raw_argv)
        validate_ptq_args(args)
        bridge, model, tokenizer = _load_via_autobridge(args)
    else:
        args = parse_and_validate_args(
            extra_args_provider=add_legacy_ptq_args,
            args_defaults={
                "tokenizer_type": "HuggingFaceTokenizer",
                "no_load_rng": True,
                "no_load_optim": True,
            },
        )
        validate_ptq_args(args)
        bridge, model, tokenizer, args = _load_via_megatron_checkpoint(args)

    report_current_memory_info()
    unwrapped_model = unwrap_model(model)[0]

    if args.auto_quantize_bits is not None:
        print_rank_0("Running auto-quantize search...")
        run_auto_quantize(unwrapped_model, tokenizer, args)
        if args.compress:
            mtq.compress(unwrapped_model)
            print_rank_0("Weights compressed to real low-bit format.")
        print_distributed_quant_summary(model, "Auto-Quantized Model:")
    elif args.export_quant_cfg is not None or args.recipe is not None:
        print_rank_0(f"Quantizing model with {args.recipe or args.export_quant_cfg}...")
        mtq_config = build_quantization_config(args)

        if not mtq.need_calibration(mtq_config):
            print_rank_0("Dynamic or weight-only config detected; skipping calibration forward pass.")
            forward_loop = None
        else:
            forward_loop = _make_calibration_forward_loop(tokenizer, args)

        if hasattr(unwrapped_model, "calibration_mode"):
            unwrapped_model.calibration_mode = True
            mtq.quantize(unwrapped_model, mtq_config, forward_loop)
            unwrapped_model.calibration_mode = False
        else:
            mtq.quantize(unwrapped_model, mtq_config, forward_loop)

        if args.compress:
            mtq.compress(unwrapped_model)
            print_rank_0("Weights compressed to real low-bit format.")
        print_distributed_quant_summary(model, "Quantized Model:")

    if args.save is not None:
        if bridge is not None:
            bridge.save_megatron_model(
                model,
                args.save,
                hf_tokenizer_path=args.tokenizer_model or args.hf_model,
                hf_tokenizer_kwargs={"trust_remote_code": args.trust_remote_code},
            )
        else:
            save_checkpoint(1, model, None, None, 0, release=True)
        print_rank_0(f"Saved Megatron checkpoint to {args.save}")

    if args.export_hf_dir is not None:
        _export_to_hf(bridge, model, args)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.eval_mmlu_fraction is not None:
        _run_optional_mmlu(unwrapped_model, tokenizer, args)

    if not args.skip_generate and not args.compress:
        _run_sanity_generate(unwrapped_model, tokenizer, args)
    elif args.compress and not args.skip_generate:
        print_rank_0("Skipping sanity generation because --compress is enabled.")


if __name__ == "__main__":
    main()
