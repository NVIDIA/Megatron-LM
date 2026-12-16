# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Export a (quantized) Megatron-Core checkpoint to a Hugging Face checkpoint.

Megatron-Bridge (``megatron.bridge``) writes the export at any TP / EP / PP, from the reference's
config and tokenizer with the loaded model's dimensions (e.g. after pruning). It writes quantized
weights, or BF16 weights for unquantized checkpoints and ``--export-vllm-fq``. ModelOpt's
deprecated ``export_mcore_gpt_to_hf`` writes it, at TP=1, only for what Megatron-Bridge can't
export yet: Medusa heads, EAGLE drafts with older ModelOpt (see below), GGML / IQ formats (also
PP=1), quantizers or weight formats it can't pack, architectures it has no bridge for, ModelOpt
older than 0.49, unclamped KV-cache scales (``--no-clamp-kv-scales``), and
``--modelopt-megatron-exporter``. With
``--export-vllm-fq``, ModelOpt's ``export_mcore_gpt_to_hf_vllm_fq`` writes it, at TP=1, for
speculative-decoding modules, architectures with no bridge and ``--modelopt-megatron-exporter``.

A checkpoint with an EAGLE draft or Medusa heads exports only that module
(``--export-extra-modules`` is implied). Where the installed ModelOpt has it,
``export_megatron_speculative_draft`` writes an EAGLE-3 draft at any TP / PP, in the Hugging Face
format of drafts trained in Hugging Face.
"""

import inspect
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import modelopt.torch.export as mtex
import modelopt.torch.quantization as mtq
import torch
from modelopt.torch.quantization.nn import TensorQuantizer
from transformers import AutoConfig

try:
    from modelopt.torch.export.plugins.vllm_fakequant_megatron import (
        check_mcore_vllm_fakequant_quantizers,
    )
    from modelopt.torch.export.quant_utils import uses_iq_quantization
    from modelopt.torch.export.quantized_weight_export import get_quantized_weight_export_spec

    # Megatron-Bridge's quantized export needs ModelOpt 0.49+.
    MODELOPT_SUPPORTS_BRIDGE_EXPORT = True
except ImportError:
    MODELOPT_SUPPORTS_BRIDGE_EXPORT = False

# Exports EAGLE-3 drafts at any TP / PP; without it, export_mcore_gpt_to_hf exports them at TP=1.
MODELOPT_SUPPORTS_DRAFT_EXPORT = hasattr(mtex, "export_megatron_speculative_draft")

from megatron.bridge import AutoBridge
from megatron.bridge.conversion.modelopt_utils import check_exportable_quantizers
from megatron.core.utils import unwrap_model
from megatron.post_training.arguments import add_modelopt_args
from megatron.post_training.model_config import (
    build_inference_models,
    modelopt_inference_config_from_args,
)
from megatron.training import get_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.global_vars import set_run_config
from megatron.training.initialize import initialize_megatron
from megatron.training.utils import print_rank_0

warnings.filterwarnings('ignore')


def add_modelopt_export_args(parser):
    """Add additional arguments for ModelOpt hf-like export."""
    group = parser.add_argument_group(title='ModelOpt hf-like export')
    group.add_argument(
        "--export-extra-modules",
        action="store_true",
        help="Export only the speculative-decoding module (EAGLE draft or Medusa heads) with "
        "ModelOpt's exporter. Implied when the checkpoint has one.",
    )
    group.add_argument(
        "--pretrained-model-name",
        type=str,
        help="Hugging Face model name or path that provides the config and tokenizer.",
    )
    group.add_argument(
        "--export-vllm-fq",
        action="store_true",
        default=False,
        help="Fold the weight quantizers into BF16 weights for vLLM fake-quant reload; the "
        "enabled activation and KV-cache quantizers go to quantizer_state.pth and "
        "quant_recipe.yaml.",
    )
    group.add_argument(
        "--modelopt-megatron-exporter",
        action="store_true",
        help="Export with ModelOpt's Megatron exporters (TP=1) instead of Megatron-Bridge.",
    )
    group.add_argument(
        "--no-clamp-kv-scales",
        action="store_false",
        dest="clamp_kv_scales",
        default=True,
        help="Preserve FP8 KV-cache scales learned during QAT instead of clamping them to 1.0. "
        "Megatron-Bridge always clamps them, so such checkpoints export with ModelOpt's "
        "exporter (TP=1).",
    )
    group.add_argument("--export-dir", type=str, help="The target export path.")
    add_modelopt_args(parser)
    return parser


def unpackable_weight(model: list) -> str | None:
    """A quantized weight on this rank that Megatron-Bridge's export can't pack, if any."""
    for chunk in model:
        for name, module in unwrap_model(chunk).named_modules():
            for weight_name, _ in module.named_parameters(recurse=False):
                if not re.fullmatch(r"weight\d*", weight_name):
                    continue
                try:
                    get_quantized_weight_export_spec(module, weight_name)
                except Exception as e:  # no rank raises before the ranks agree
                    return f"{name}.{weight_name}: {e}"
    return None


@dataclass
class ExportRoute:
    """The exporter for this checkpoint, decided alike on every rank."""

    # Why ModelOpt's exporter writes it, or None for Megatron-Bridge.
    reason: str | None
    # GGML / IQ formats, which ModelOpt's unified exporter writes at TP=1 and PP=1 only.
    ggml: bool
    # An EAGLE / Medusa module, which only the last pipeline stage holds.
    speculative: bool
    # Export the EAGLE draft with export_megatron_speculative_draft, at any TP / PP.
    draft: bool
    # Any enabled quantizer; Megatron-Bridge writes BF16 weights for a checkpoint without one.
    quantized: bool


def export_route(model: list, args, trust_remote_code: bool) -> ExportRoute:
    """Choose the exporter from every rank's findings, so all ranks agree."""
    # Pipeline stages hold different layers: agree on every rank's findings first.
    flags = torch.tensor(
        [
            any(hasattr(unwrap_model(chunk), "eagle_module") for chunk in model),
            any(hasattr(unwrap_model(chunk), "medusa_heads") for chunk in model),
            MODELOPT_SUPPORTS_BRIDGE_EXPORT
            and any(uses_iq_quantization(unwrap_model(chunk)) for chunk in model),
            MODELOPT_SUPPORTS_BRIDGE_EXPORT and (weight := unpackable_weight(model)) is not None,
            any(
                isinstance(module, TensorQuantizer) and module.is_enabled
                for chunk in model
                for module in unwrap_model(chunk).modules()
            ),
            any(
                isinstance(module, TensorQuantizer)
                and module.is_enabled
                and re.search(r"(?:^|\.)[kv]_bmm_quantizer$", name)
                for chunk in model
                for name, module in unwrap_model(chunk).named_modules()
            ),
        ],
        dtype=torch.int,
        device=torch.cuda.current_device(),
    )
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
    eagle, medusa, ggml, unpackable, quantized, kv_cache = (bool(f) for f in flags.tolist())
    speculative = eagle or medusa
    # The vLLM fake-quant export of a draft is ModelOpt's TP=1 one.
    draft = eagle and MODELOPT_SUPPORTS_DRAFT_EXPORT and not args.export_vllm_fq
    if args.modelopt_megatron_exporter:
        reason = "--modelopt-megatron-exporter"
    elif speculative:
        reason = "the checkpoint has a speculative-decoding module"
    elif args.export_extra_modules:
        reason = "--export-extra-modules"
    elif not AutoBridge.can_handle(args.pretrained_model_name, trust_remote_code=trust_remote_code):
        reason = f"Megatron-Bridge doesn't support {args.pretrained_model_name}'s architecture"
    elif args.export_vllm_fq or not quantized:
        reason = None  # BF16 weights: Megatron-Bridge folds every weight format.
    elif ggml:
        reason = "the checkpoint has GGML / IQ formats"
    elif not MODELOPT_SUPPORTS_BRIDGE_EXPORT:
        reason = "Megatron-Bridge's quantized export needs ModelOpt 0.49 or newer"
    elif kv_cache and not args.clamp_kv_scales:
        reason = "--no-clamp-kv-scales, while Megatron-Bridge clamps FP8 KV-cache scales to 1.0"
    elif unpackable:
        reason = f"Megatron-Bridge can't pack {weight or 'a weight on another rank'}"
    else:
        try:
            check_exportable_quantizers(model)  # collective: raises on every rank
            reason = None
        except RuntimeError as e:
            reason = str(e)
    return ExportRoute(reason, ggml, speculative, draft, quantized)


def build_bridge(model: list, args, trust_remote_code: bool) -> AutoBridge:
    """A config-only Megatron-Bridge whose config has the loaded model's dimensions.

    It reads only the reference's config and tokenizer, not its weights. Like ModelOpt's exporter,
    it takes the layer count, hidden size, attention heads and FFN size from the Megatron model,
    which differ from the reference's after pruning.
    """
    hf_config = AutoConfig.from_pretrained(
        args.pretrained_model_name, trust_remote_code=trust_remote_code
    )
    config = unwrap_model(model[0]).config
    text_config = getattr(hf_config, "text_config", hf_config)
    text_config.num_hidden_layers = config.num_layers
    text_config.hidden_size = config.hidden_size
    # MLA's kv_channels is the V head dim, not HF's head_dim.
    if not config.multi_latent_attention:
        text_config.head_dim = config.kv_channels
    text_config.num_attention_heads = config.num_attention_heads
    text_config.num_key_value_heads = config.num_query_groups
    text_config.intermediate_size = config.ffn_hidden_size
    bridge = AutoBridge.from_hf_config(hf_config)
    # Save the reference's tokenizer and other artifacts with the config above.
    bridge.hf_model_id = args.pretrained_model_name
    bridge.trust_remote_code = trust_remote_code
    return bridge


def export_bf16(bridge, model: list, export_dir: str, vllm_fq: bool) -> None:
    """Save BF16 weights with Megatron-Bridge, folding in the weight quantizers if any.

    Megatron-Bridge writes the enabled activation and KV-cache quantizers to quantizer_state.pth
    and quant_recipe.yaml, which vLLM fake-quant serving loads.
    """
    for chunk in model:
        if vllm_fq and MODELOPT_SUPPORTS_BRIDGE_EXPORT:
            check_mcore_vllm_fakequant_quantizers(unwrap_model(chunk))
        mtq.fold_weight(unwrap_model(chunk))
    bridge.save_hf_pretrained(model, export_dir)
    if torch.distributed.get_rank() == 0:
        # The weights are BF16: a pre-quantized source's quantization config would misdescribe them.
        config_path = Path(export_dir) / "config.json"
        config = json.loads(config_path.read_text())
        if config.pop("quantization_config", None) is not None:
            config_path.write_text(json.dumps(config, indent=2))
        (Path(export_dir) / "hf_quant_config.json").unlink(missing_ok=True)
    torch.distributed.barrier()


def export_modelopt(model: list, args, trust_remote_code: bool, speculative: bool) -> None:
    """Export with ModelOpt's Megatron exporter (the vLLM fake-quant one for --export-vllm-fq)."""
    unwrapped_model = unwrap_model(model)[0]
    export_fn = (
        mtex.export_mcore_gpt_to_hf_vllm_fq if args.export_vllm_fq else mtex.export_mcore_gpt_to_hf
    )
    export_kwargs = {
        "export_extra_modules": args.export_extra_modules or speculative,
        "dtype": torch.bfloat16,
        "export_dir": args.export_dir,
        "moe_router_dtype": unwrapped_model.config.moe_router_dtype,
    }
    parameters = inspect.signature(export_fn).parameters
    if "trust_remote_code" in parameters:
        export_kwargs["trust_remote_code"] = trust_remote_code
    if "clamp_kv_cache_scales" in parameters:
        export_kwargs["clamp_kv_cache_scales"] = args.clamp_kv_scales
    elif not args.clamp_kv_scales and not args.export_vllm_fq:
        raise RuntimeError(
            "--no-clamp-kv-scales requires a ModelOpt version that supports "
            f"{export_fn.__name__}(..., clamp_kv_cache_scales=False)."
        )
    export_fn(unwrapped_model, args.pretrained_model_name, **export_kwargs)


if __name__ == "__main__":
    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_export_args,
        args_defaults={
            'tokenizer_type': 'HuggingFaceTokenizer',
            'no_load_rng': True,
            'no_load_optim': True,
        },
    )
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    args.use_cpu_initialization = True
    cfg = modelopt_inference_config_from_args(args)
    set_run_config(cfg)
    initialize_megatron(training=False)

    args = get_args()
    trust_remote_code = cfg.tokenizer.trust_remote_code

    # Meta device initialization for ParallelLinear only works if using cpu initialization.
    # Meta device initialization is used such that models can be materialized in low-precision
    # directly when ModelOpt real quant is used. Otherwise, the model is first initialized
    # as BF16 in memory which may result in OOM and defeat the purpose of real quant.
    if not args.init_model_with_meta_device:
        warnings.warn(
            "--init-model-with-meta-device is not set. If you would like to resume the "
            "model in low-bit directly (low-memory initialization and skipping 16-bit), "
            "--init-model-with-meta-device must be set.",
            UserWarning,
        )

    model = build_inference_models(cfg, device="cpu")

    if cfg.checkpoint.load is not None and Path(cfg.checkpoint.load).is_dir():
        load_checkpoint(model, None, None)
    else:
        raise ValueError(f"Invalid load checkpoint directory: {cfg.checkpoint.load}")

    route = export_route(model, args, trust_remote_code)
    if route.draft:
        # The draft's tensor-parallel shards are gathered with NCCL.
        model = [chunk.cuda() for chunk in model]
        print_rank_0("Exporting the EAGLE draft with ModelOpt's export_megatron_speculative_draft.")
        mtex.export_megatron_speculative_draft(
            unwrap_model(model)[0], args.export_dir, dtype=torch.bfloat16
        )
    elif route.reason is None:
        bridge = build_bridge(model, args, trust_remote_code)
        # Megatron-Bridge gathers the weights across ranks with NCCL.
        model = [chunk.cuda() for chunk in model]
        if args.export_vllm_fq or not route.quantized:
            export_bf16(bridge, model, args.export_dir, vllm_fq=args.export_vllm_fq)
        else:
            bridge.save_hf_pretrained_modelopt(model, args.export_dir)
    else:
        exporter = (
            "export_mcore_gpt_to_hf_vllm_fq"
            if args.export_vllm_fq
            else "deprecated export_mcore_gpt_to_hf"
        )
        needs_pp1 = route.ggml and not args.export_vllm_fq
        parallelism = "TP=1 and PP=1" if needs_pp1 else "TP=1"
        if args.tensor_model_parallel_size != 1 or (
            needs_pp1 and args.pipeline_model_parallel_size != 1
        ):
            raise ValueError(
                f"Megatron-Bridge can't export this checkpoint ({route.reason}), and ModelOpt's "
                f"{exporter} needs {parallelism}: export with {parallelism}."
            )
        print_rank_0(f"Exporting with ModelOpt's {exporter} ({route.reason}).")
        export_modelopt(model, args, trust_remote_code, route.speculative)
