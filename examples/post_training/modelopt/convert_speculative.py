# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Attach a speculative-decoding draft module (EAGLE3) to a Megatron-Core checkpoint."""
import json
import os
import sys
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import modelopt.torch.speculative as mtsp
import torch
from transformers import AutoConfig

from megatron.core.parallel_state import destroy_model_parallel
from megatron.core.utils import unwrap_model
from megatron.post_training.arguments import add_modelopt_args
from megatron.post_training.model_config import (
    build_inference_models,
    modelopt_inference_config_from_args,
)
from megatron.post_training.utils import report_current_memory_info
from megatron.training import get_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.global_vars import set_run_config
from megatron.training.initialize import initialize_megatron
from megatron.training.utils import print_rank_0

ALGO_TO_CONFIG = {
    "eagle3": mtsp.config.EAGLE3_DEFAULT_CFG,
    "eagle-mtp": mtsp.config.EAGLE_MTP_DEFAULT_CFG,
}


def set_draft_max_position_embeddings(arch_config, tokenizer_model, trust_remote_code):
    """Default the draft's max_position_embeddings to the base model's, as in HF conversion.

    Draft export reads it from here. A tokenizer-only --tokenizer-model has no model config, so the
    draft then keeps ModelOpt's default (the Megatron max sequence length).
    """
    if "max_position_embeddings" in arch_config:
        return
    try:
        hf_config = AutoConfig.from_pretrained(tokenizer_model, trust_remote_code=trust_remote_code)
    except (OSError, ValueError) as e:
        warnings.warn(
            f"No model config at --tokenizer-model {tokenizer_model} ({e}); the draft's "
            "max_position_embeddings falls back to the max sequence length. Set it in "
            "--eagle-config to match the base model.",
            UserWarning,
        )
        return
    arch_config["max_position_embeddings"] = getattr(
        hf_config, "text_config", hf_config
    ).max_position_embeddings


def add_convert_args(parser):
    """Add additional arguments for ModelOpt checkpoint convertion."""
    group = parser.add_argument_group(title='ModelOpt MCore checkpoint convertion')
    group.add_argument(
        "--extra-model-path", type=str, default=None, help="Extra module weights to load"
    )
    group.add_argument(
        '--algorithm',
        type=str,
        choices=["eagle3"],
        default="eagle3",
        help='Speculative decoding algorithm of the draft module to attach.',
    )
    group.add_argument(
        "--eagle-config",
        type=str,
        default=None,
        help="EAGLE architecture config. If not given, "
        "a default config will be use. If provided, it will overwrite the default config.",
    )
    group.add_argument(
        "--mix-hidden-states",
        type=bool,
        default=False,
        help="Whether to mix hidden states from previous TTT step.",
    )

    add_modelopt_args(parser)
    return parser


def check_arguments(args=None):
    """Checking user arguments."""
    args = get_args() if args is None else args
    if args.load is None:
        raise ValueError(
            "--load is required. Import Hugging Face checkpoints with Megatron-Bridge first."
        )
    if args.num_layers_per_virtual_pipeline_stage is not None:
        print_rank_0("Interleaved pipeline schedule is not yet supported for text generation.")
        exit()


def configure_moe_grouped_gemm(args, cfg):
    """Disable grouped MoE GEMMs when the selected model spec does not support them."""
    transformations = cfg.model.transformations
    if (
        getattr(args, "moe_grouped_gemm", False)
        and transformations is not None
        and not transformations.default_te_spec
    ):
        print_rank_0("WARNING: Forcing moe_grouped_gemm to False for PTQ and export.")
        args.moe_grouped_gemm = False
        cfg.model.transformer.moe_grouped_gemm = False
        transformations.moe_grouped_gemm = False


if __name__ == "__main__":
    args = parse_and_validate_args(
        extra_args_provider=add_convert_args,
        args_defaults={
            'tokenizer_type': 'HuggingFaceTokenizer',
            'no_load_rng': True,
            'no_load_optim': True,
        },
    )
    # Temporary args/config duplication during the training-loop refactor:
    # migrated settings use config; remaining settings still use legacy args.
    check_arguments(args)
    cfg = modelopt_inference_config_from_args(args)
    configure_moe_grouped_gemm(args, cfg)
    set_run_config(cfg)
    initialize_megatron(training=False)

    args = get_args()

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

    model = build_inference_models(cfg, mixed_precision=False)
    report_current_memory_info()

    unwrapped_model = unwrap_model(model)[0]

    load_checkpoint(model, None, None)

    if args.algorithm == "eagle3":
        mtsp_config = ALGO_TO_CONFIG[args.algorithm]
        if args.eagle_config:
            with open(args.eagle_config) as f:
                eagle_config = json.load(f)
            mtsp_config["config"]["eagle_architecture_config"].update(eagle_config)
        set_draft_max_position_embeddings(
            mtsp_config["config"]["eagle_architecture_config"],
            args.tokenizer_model,
            cfg.tokenizer.trust_remote_code,
        )

        if args.export_offline_model:
            mtsp_config["config"]["eagle_offline"] = True
        if args.mix_hidden_states:
            mtsp_config["config"]["eagle_mix_hidden_states"] = True

        unwrapped_model = mtsp.convert(unwrapped_model, mtsp_config)

        if args.extra_model_path is not None:
            eagle_module = getattr(unwrapped_model, "eagle_module", None)
            if eagle_module is not None:
                mcore_eagle_state_dict = torch.load(args.extra_model_path)
                eagle_module.load_state_dict(mcore_eagle_state_dict, strict=False)

    print_rank_0(f"Converted Model:\n {model}")
    torch.distributed.barrier()

    save_checkpoint(1, model, None, None, 0, release=True)

    destroy_model_parallel()
