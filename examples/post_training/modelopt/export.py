# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Export a (quantized) Megatron-Core checkpoint to a Hugging Face checkpoint.

Megatron-Bridge (``megatron.bridge``) writes the export at any TP / EP / PP. ModelOpt's
deprecated ``export_mcore_gpt_to_hf`` writes it, at TP=1, only for what Megatron-Bridge can't
export yet: EAGLE draft modules, GGML / IQ formats (also PP=1), KV-cache quantizers and other
quantizers or weight formats it can't pack, architectures it has no bridge for, ModelOpt older
than 0.49, and ``--modelopt-megatron-exporter``.
"""

import inspect
import json
import os
import re
import sys
import warnings
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import modelopt.torch.export as mtex
import modelopt.torch.quantization as mtq
import torch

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

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.modelopt_utils import check_exportable_quantizers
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
        help="Export extra modules such as EAGLE with ModelOpt's exporter. Implied when the "
        "checkpoint has an EAGLE module.",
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
        help="Export with ModelOpt's deprecated Megatron exporter (TP=1) instead of "
        "Megatron-Bridge.",
    )
    group.add_argument(
        "--no-clamp-kv-scales",
        action="store_false",
        dest="clamp_kv_scales",
        default=True,
        help="Preserve FP8 KV-cache scales learned during QAT instead of clamping them to 1.0. "
        "KV-cache quantizers are exported by ModelOpt's exporter.",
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


def modelopt_exporter_reason(
    model: list, args, trust_remote_code: bool
) -> tuple[str | None, bool, bool]:
    """Why Megatron-Bridge can't export this checkpoint (None if it can), alike on every rank.

    Also returns whether the checkpoint has GGML / IQ formats, which need TP=1 and PP=1, and
    whether it has an EAGLE module, which only the last pipeline stage holds.
    """
    # Pipeline stages hold different layers: agree on every rank's findings first.
    flags = torch.tensor(
        [
            any(hasattr(unwrap_model(chunk), "eagle_module") for chunk in model),
            MODELOPT_SUPPORTS_BRIDGE_EXPORT
            and any(uses_iq_quantization(unwrap_model(chunk)) for chunk in model),
            MODELOPT_SUPPORTS_BRIDGE_EXPORT and (weight := unpackable_weight(model)) is not None,
        ],
        dtype=torch.int,
        device=torch.cuda.current_device(),
    )
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
    eagle, ggml, unpackable = (bool(flag) for flag in flags.tolist())
    if args.modelopt_megatron_exporter:
        return "--modelopt-megatron-exporter", ggml, eagle
    if eagle:
        return "the checkpoint has an EAGLE draft module", ggml, eagle
    if args.export_extra_modules:
        return "--export-extra-modules", ggml, eagle
    if ggml:
        return "the checkpoint has GGML / IQ formats", ggml, eagle
    if not MODELOPT_SUPPORTS_BRIDGE_EXPORT:
        return "Megatron-Bridge's quantized export needs ModelOpt 0.49 or newer", ggml, eagle
    if not AutoBridge.can_handle(args.pretrained_model_name, trust_remote_code=trust_remote_code):
        reason = f"Megatron-Bridge doesn't support {args.pretrained_model_name}'s architecture"
        return reason, ggml, eagle
    if unpackable:
        return f"Megatron-Bridge can't pack {weight or 'a weight on another rank'}", ggml, eagle
    try:
        check_exportable_quantizers(model)  # collective: raises on every rank
    except RuntimeError as e:
        return str(e), ggml, eagle
    return None, ggml, eagle


def export_vllm_fq(bridge, model: list, export_dir: str) -> None:
    """Fold the weight quantizers into BF16 weights and save them with Megatron-Bridge."""
    for chunk in model:
        if MODELOPT_SUPPORTS_BRIDGE_EXPORT:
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


def export_modelopt(model: list, args, trust_remote_code: bool, eagle: bool) -> None:
    """Export with ModelOpt's deprecated Megatron exporter at TP=1."""
    unwrapped_model = unwrap_model(model)[0]
    export_kwargs = {
        "export_extra_modules": args.export_extra_modules or eagle,
        "dtype": torch.bfloat16,
        "export_dir": args.export_dir,
        "moe_router_dtype": unwrapped_model.config.moe_router_dtype,
    }
    parameters = inspect.signature(mtex.export_mcore_gpt_to_hf).parameters
    if "trust_remote_code" in parameters:
        export_kwargs["trust_remote_code"] = trust_remote_code
    if "clamp_kv_cache_scales" in parameters:
        export_kwargs["clamp_kv_cache_scales"] = args.clamp_kv_scales
    elif not args.clamp_kv_scales:
        raise RuntimeError(
            "--no-clamp-kv-scales requires a ModelOpt version that supports "
            "export_mcore_gpt_to_hf(..., clamp_kv_cache_scales=False)."
        )
    mtex.export_mcore_gpt_to_hf(unwrapped_model, args.pretrained_model_name, **export_kwargs)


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
    if args.export_vllm_fq and args.modelopt_megatron_exporter:
        raise ValueError("--modelopt-megatron-exporter doesn't apply to --export-vllm-fq.")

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

    # The vLLM fake-quant export always goes through Megatron-Bridge.
    reason, ggml, eagle = None, False, False
    if not args.export_vllm_fq:
        reason, ggml, eagle = modelopt_exporter_reason(model, args, trust_remote_code)
    if reason is None:
        if args.export_vllm_fq and not AutoBridge.can_handle(
            args.pretrained_model_name, trust_remote_code=trust_remote_code
        ):
            raise ValueError(
                f"--export-vllm-fq: Megatron-Bridge doesn't support {args.pretrained_model_name}'s "
                "architecture."
            )
        bridge = AutoBridge.from_hf_pretrained(
            args.pretrained_model_name, trust_remote_code=trust_remote_code
        )
        # Megatron-Bridge gathers the weights across ranks with NCCL.
        model = [chunk.cuda() for chunk in model]
        if args.export_vllm_fq:
            export_vllm_fq(bridge, model, args.export_dir)
        else:
            bridge.save_hf_pretrained_modelopt(model, args.export_dir)
    else:
        parallelism = "TP=1 and PP=1" if ggml else "TP=1"
        if args.tensor_model_parallel_size != 1 or (
            ggml and args.pipeline_model_parallel_size != 1
        ):
            raise ValueError(
                f"Megatron-Bridge can't export this checkpoint ({reason}), and ModelOpt's "
                f"Megatron exporter needs {parallelism}: export with {parallelism}."
            )
        print_rank_0(f"Exporting with ModelOpt's deprecated export_mcore_gpt_to_hf ({reason}).")
        export_modelopt(model, args, trust_remote_code, eagle)
