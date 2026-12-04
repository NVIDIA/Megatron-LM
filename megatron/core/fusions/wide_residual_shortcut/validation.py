# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Configuration and operand requirements for model-level fused residual handoffs."""

import torch

from megatron.core.transformer.cuda_graph_config import normalize_cuda_graph_modules


def validate_shortcut_fusion_config(config, *, mxfp8_handoff=False):
    """Reject features the fused residual seam kernels do not implement."""
    if not config.moe_shortcut_wide_residual_norm_fusion:
        return
    wr = config.wide_residual
    # Under MXFP8 each fused read hands reader zero to its consumer Linear directly as MXFP8.
    mxfp8 = mxfp8_handoff or (bool(config.fp8) and config.fp8_recipe == "mxfp8")
    # A shortcut block hands its MoE read to the shared expert's first Linear alone; a standalone
    # MoE layer takes its read whole (BF16) for its router, shared expert and dispatcher.
    blocks = config.moe_shortcut_connection
    recompute = set(config.recompute_modules or ()) & {
        "layernorm",
        "shortcut_pre_mlp_layernorm",
    }
    unsupported = {
        "wide_residual=None": wr is None,
        "wide_residual.num_streams outside [2, 6]": wr is not None and not 2 <= wr.num_streams <= 6,
        "hidden_size outside multiples of 32 up to 10240": (
            not 32 <= config.hidden_size <= 10240 or config.hidden_size % 32
        ),
        "non-BF16 params_dtype": config.params_dtype != torch.bfloat16,
        "normalization other than RMSNorm": (
            config.normalization != "RMSNorm" or config.layernorm_zero_centered_gamma
        ),
        "learned retention with retention_max_forget != 0.1": (
            wr is not None and wr.learned_retention and wr.retention_max_forget != 0.1
        ),
        "shortcut blocks without a shared expert": blocks
        and not config.moe_shared_expert_intermediate_size,
        "hidden_dropout": config.hidden_dropout != 0,
        "add_bias_linear": config.add_bias_linear,
        "moe_shortcut_post_norm": config.moe_shortcut_post_norm,
        "moe_shared_expert_overlap": config.moe_shared_expert_overlap,
        "full recompute": config.recompute_granularity not in (None, "selective"),
        # The fused seams own these norms.
        f"{sorted(recompute)} recompute": bool(recompute),
        # Seams pass unwritten writes between layers; graphs must capture whole blocks/stacks.
        "per-layer CUDA graphs (cuda_graph_modules)": (
            config.cuda_graph_impl != "none"
            and bool(normalize_cuda_graph_modules(config.cuda_graph_modules)[0])
        ),
        "cpu_offloading": config.cpu_offloading,
        "fine-grained offloading other than fused_group_mlp": (
            config.fine_grained_activation_offloading
            and set(config.offload_modules or ()) != {"fused_group_mlp"}
        ),
        "context_parallel_size > 1": config.context_parallel_size != 1,
        "MXFP8 at a hidden_size other than a multiple of 1024 from 2048": mxfp8
        and (config.hidden_size < 2048 or config.hidden_size % 1024),
        "MXFP8 with tp_comm_overlap": mxfp8 and config.tp_comm_overlap,
        # An MXFP8 read's consumer takes the whole read once (its columns are shared, not sliced).
        "MXFP8 with mlp_chunks_for_training > 1": mxfp8 and config.mlp_chunks_for_training > 1,
        # A block's MoE read goes straight to the shared expert's first Linear as MXFP8: neither
        # a gate reading it in BF16 nor fused grouped shared experts (which quantize it) can take it.
        "MXFP8 shortcut blocks with moe_shared_expert_gate": mxfp8
        and blocks
        and config.moe_shared_expert_gate,
        "MXFP8 shortcut blocks with use_grouped_gemm_for_shared_expert": mxfp8
        and blocks
        and config.use_grouped_gemm_for_shared_expert,
        # A fused block hands its unwritten MoE output to the next layer on the same stage.
        "pipeline_model_parallel_size > 1": config.pipeline_model_parallel_size != 1,
    }
    invalid = [name for name, enabled in unsupported.items() if enabled]
    if invalid:
        raise ValueError(
            f"moe_shortcut_wide_residual_norm_fusion does not support: {', '.join(invalid)}"
        )


def resolve_handoff_formats(routed, reads):
    """Select each linked read's output format and scale layout for this token count."""
    formats = tuple(read.output_format for read in reads)
    compact = tuple(read.compact_scales_for_tp for read in reads)
    if torch.is_grad_enabled():
        if any("mxfp8" in fmt for fmt in formats):
            hidden = routed.shape[-1]
            rows = routed.numel() // hidden
            max_rows = 65536 if hidden <= 4096 else 16384
            if hidden not in range(2048, 16385, 1024) or rows not in range(
                2048, max_rows + 1, 1024
            ):
                raise ValueError(
                    f"the MXFP8 seam handoff does not support {rows} tokens at hidden size "
                    f"{hidden} in training (widths 2048–16384 and rows 2048–{max_rows}, "
                    "both in steps of 1024)"
                )
    elif any(read.requires_aligned_rows for read in reads) and (
        routed.numel() // routed.shape[-1] % 32
    ):
        # TE requires groups of 32 rows. A local MCore inference GEMM accepts a partial group.
        formats = tuple(
            "bf16" if read.requires_aligned_rows else read.output_format for read in reads
        )
        compact = (False,) * len(reads)
    return formats, compact
