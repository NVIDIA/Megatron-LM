# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Capability checks for the GLM training adapter to TE FusedMoE."""

import math

import torch
import torch.nn.functional as F

from megatron.core.enums import Fp8Recipe


def epco_budgets(config):
    """Return the transport CTA budget and optional reservation for TE bootstrap.

    An omitted reservation preserves TE's legacy max_num_sms interface. Explicit
    zero selects the per-direction API with identical transport budgets.
    """
    options = config.moe_megakernel_backend_config
    if not isinstance(options, dict) or set(options) - {"max_tokens_per_rank", "reserved_sms"}:
        raise ValueError("TE backend options are max_tokens_per_rank and optional reserved_sms")
    rows = options.get("max_tokens_per_rank")
    if type(rows) is not int or rows <= 0 or rows % 64:
        raise ValueError("max_tokens_per_rank must be a positive multiple of 64")
    budget = config.moe_flex_dispatcher_num_sms
    if budget is None:
        budget = 32
    if type(budget) is not int or budget <= 0:
        raise ValueError("TE requires a positive integer moe_flex_dispatcher_num_sms")
    if "reserved_sms" not in options:
        return budget, None
    reservation = options["reserved_sms"]
    if type(reservation) is not int or reservation < 0:
        raise ValueError("reserved_sms must be a nonnegative integer")
    return budget, reservation


def validate_epco(c):
    """Dense sharding is independent of the local, full expert matrices."""
    if c.moe_megakernel_backend != "te":
        if "fused_moe_op" in (c.offload_modules or ()):
            raise ValueError("fused_moe_op requires the TE backend")
        return
    if c.expert_gtp_weight_remat_size != 1 or c.expert_tensor_parallel_size != 1:
        raise ValueError("TE requires unsharded local experts, EGTP1 and ETP1")
    if c.pipeline_model_parallel_size == 7:
        from megatron.core.transformer.loop.guards import fixed_packed_kernel_ring

        if not fixed_packed_kernel_ring(c):
            raise ValueError("TE PP7 requires the split-head CP32/EP32 128K ring")
    elif c.pipeline_model_parallel_size not in (1, 4):
        raise ValueError("The TE Loop backend supports PP1, Ring PP4 and Ring PP7")
    if c.gtp_weight_remat_size > 1 and not (
        c.loop_schedule == "standard"
        and c.tensor_model_parallel_size == 1
        and c.pipeline_model_parallel_size == 1
        and c.expert_model_parallel_size % c.gtp_weight_remat_size == 0
    ):
        from megatron.core.transformer.loop.guards import checkpointed_gtp_ring

        if not checkpointed_gtp_ring(c):
            raise ValueError("Dense GTP requires complete PP1 groups or a checkpointed PP4 ring")
    if not (
        c.num_moe_experts
        and c.expert_model_parallel_size >= 2
        and c.num_moe_experts % c.expert_model_parallel_size == 0
        and c.moe_grouped_gemm
        and c.moe_use_grouped_tensor
        and c.moe_single_grouped_weight
        and c.use_transformer_engine_op_fuser
        and c.transformer_impl == "transformer_engine"
        and c.tensor_model_parallel_size == 1
        and c.gradient_accumulation_fusion
    ):
        raise ValueError("TE requires local grouped parameters, TE fuser and fused accumulation")
    if not (
        c.bf16
        and c.params_dtype == torch.bfloat16
        and not c.fp16
        and not c.fp4
        and c.fp8_recipe == Fp8Recipe.mxfp8
        and c.fp8 == "e4m3"
        and c.fp8_param
        and c.moe_dispatch_fwd_dtype == c.moe_combine_bwd_dtype == "mxfp8"
        and c.hidden_size % 512 == 0
        and c.moe_ffn_hidden_size % 256 == 0
    ):
        raise ValueError(
            "GLM TE MoE requires BF16, MXFP8 E4M3, and compatible transport and shapes"
        )
    if not (
        c.gated_linear_unit
        and c.activation_func is F.silu
        and not c.glu_linear_offset
        and c.moe_mlp_glu_interleave_size in (None, 32)
        and c.moe_router_dtype == "fp32"
        and c.moe_token_dispatcher_type == "flex"
        and c.moe_flex_dispatcher_backend == "ncclep"
    ):
        raise ValueError("TE MoE requires plain SwiGLU, FP32 router and NCCL EP")
    for key in (
        "add_bias_linear",
        "moe_apply_probs_on_input",
        "delay_wgrad_compute",
        "overlap_dispatch_backward_with_experts_wgrad",
        "overlap_moe_expert_parallel_comm",
        "moe_shared_expert_overlap",
        "moe_ncclep_zero_copy",
        "moe_pad_expert_input_to_capacity",
        "moe_router_padding_for_quantization",
        "moe_virtual_expert_load_balance",
        "moe_shortcut_connection",
        "cpu_offloading",
        "moe_paged_stash",
        "use_grouped_gemm_for_shared_expert",
        "moe_shared_expert_gate",
        "first_last_layers_bf16",
        "moe_mok_checkpoint_forward_context",
        "moe_num_hash_layers",
        "fp4_param",
    ):
        if getattr(c, key, False):
            raise ValueError(f"Incompatible TE MoE option {key}")
    for key in (
        "activation_func_clamp_value",
        "activation_func_tanh_clamp_scale",
        "activation_func_tanh_clamp_scale_linear",
        "moe_latent_size",
        "moe_expert_capacity_factor",
    ):
        if getattr(c, key, None) is not None:
            raise ValueError(f"Incompatible TE MoE option {key}")
    if c.moe_router_load_balancing_type not in ("none", ["none"]):
        raise ValueError("Expected GLM expert-bias routing without auxiliary balancing")
    if c.fine_grained_activation_offloading and c.offload_modules != ["fused_moe_op"]:
        raise ValueError("The TE operation owns the entire offload group")
    if c.cuda_graph_impl not in ("none", "full_iteration"):
        raise ValueError("Use eager execution or whole-step graphs")
    capacity = c.moe_expert_rank_capacity_factor
    if capacity is None or not math.isfinite(capacity) or capacity <= 1:
        raise ValueError("Set a fixed rank capacity with headroom for 256-row expert padding")
    epco_budgets(c)
    fixed_receive_capacity(c, c.moe_megakernel_backend_config["max_tokens_per_rank"], 256)


def fixed_receive_capacity(c, rows, alignment):
    """The graph buffer is a storage limit. Overflows must abort, never drop tokens."""
    options = c.moe_megakernel_backend_config
    if (
        rows != options["max_tokens_per_rank"]
        or rows % 64
        or alignment != 256
        or c.moe_expert_capacity_factor is not None
        or c.moe_pad_expert_input_to_capacity
    ):
        raise ValueError("Invalid TE receive geometry or token-dropping policy")
    expected = rows * c.moe_router_topk
    capacity = math.ceil(expected * c.moe_expert_rank_capacity_factor / alignment) * alignment
    experts = c.num_moe_experts // c.expert_model_parallel_size
    if capacity < expected + experts * (alignment - 1):
        raise ValueError("Receive capacity below the mean plus per-expert alignment slack")
    return capacity


def checkpointed_epco_ring(c):
    """Require the CP64 THD ring and its full checkpoint/replay ownership contract."""
    from megatron.core.transformer.loop.guards import (
        checkpointed_gtp_ring,
        fixed_glm_ring,
        is_hybrid_loop_config,
        resolve_loop_ring_recompute_plan,
    )

    sharded = checkpointed_gtp_ring(c)
    return (
        fixed_glm_ring(c)
        and is_hybrid_loop_config(c)
        and c.loop_architecture == "huginn"
        and c.pipeline_model_parallel_size == 4
        and c.virtual_pipeline_model_parallel_size == 3
        and (sharded or c.gtp_weight_remat_size == c.expert_gtp_weight_remat_size == 1)
        and c.loop_ring_split_heads
        and not c.loop_ring_shifted_heads
        and c.loop_ring_mtp_split_depth == 5
        and c.mtp_num_layers == 7
        and c.mtp_use_repeated_layer
        and not c.mtp_recompute_tv_heads
        and c.loop_recompute
        and c.loop_recompute_edges
        and c.loop_recompute_ring_gates
        and tuple(c.loop_ring_recompute_group_sizes or ()) == (8, 4, 4, 4)
        and c.recompute_granularity == "full"
        and c.recompute_method == "uniform"
        and all(code == "CCCC" for code in resolve_loop_ring_recompute_plan(c))
        and c.dynamic_context_parallel
        and c.context_parallel_size == 64
        and c.max_seqlen_per_dp_cp_rank == 16384
        and c.max_seq_length_per_sample == 1048576
        and (sharded or not c.fine_grained_activation_offloading)
        and c.attention_cp_layout == c.cp_partition_mode == "zigzag"
        and c.linear_cp_layout in (None, "zigzag")
        and c.apply_rope_fusion
        and c.bf16
        and c.num_attention_heads == 64
        and c.kv_lora_rank == 512
        and c.qk_pos_emb_head_dim == 64
        and c.v_head_dim == 256
        and c.dsa_indexer_precision == "mxfp8"
        and c.dsa_indexer_use_sparse_loss
        and (c.dsa_indexer_loss_coeff or 0) > 0
        and c.glm54_release_gate
        and c.cuda_graph_static_dynamic_cp
        and c.cuda_graph_warmup_steps > 0
        and c.overlap_p2p_comm
        and not c.overlap_p2p_comm_warmup_flush
        and not c.batch_p2p_comm
        and not c.deallocate_pipeline_outputs
    )


def dropless_epco_ring(c):
    """Require independent TE buffers and hard overflow errors on each pipeline stage."""
    if getattr(c, "moe_megakernel_backend", None) != "te":
        return False
    from megatron.core.transformer.loop.guards import fixed_packed_kernel_ring

    checkpointed = checkpointed_epco_ring(c)
    if not (
        (fixed_packed_kernel_ring(c) or checkpointed)
        and c.loop_exit_criterion == "fixed"
        and c.loop_iterations == 2
        and c.cuda_graph_impl == "full_iteration"
        and (c.pipeline_model_parallel_size, c.expert_model_parallel_size) in ((4, 64), (7, 32))
        and c.moe_router_topk == 8
        and c.num_moe_experts == 256
    ):
        return False
    validate_epco(c)
    rows = c.max_seqlen_per_dp_cp_rank if checkpointed else 4096
    if c.moe_megakernel_backend_config["max_tokens_per_rank"] != rows:
        raise ValueError("TE receive geometry must match the ring's local token count")
    return True
