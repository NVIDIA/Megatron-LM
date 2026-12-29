# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Build GLM-5.4 mock-training arguments for the GB300 release benchmarks."""

import json
from argparse import Namespace
from pathlib import Path

import yaml

WORLD_SIZE = 256
UPDATES = 32
# Each input contains one document and a dummy tail. Order is padded rows,
# valid rows, global batch size, local rows and the PP1 dynamic CP pool.
CONTEXTS = {
    "4k": (4096, 3969, 2048, 4096, 16),
    "128k": (131072, 126977, 64, 4096, 32),
    "1m": (1048576, 1015809, 8, 16384, 64),
}
PP1_RANKS = {"4k": [0, 64], "128k": [0, 31, 64, 95], "1m": [0, 63, 64, 127]}
PP4_RANKS = [0, 64, 128, 192]
PP7_RANKS = list(range(0, 224, 32))
# The core is physically shared between the two rounds. A fourth empty
# Coda partition is intentional, as that stage owns the final draft heads.
PRELUDE = (6, 4, 8, 8)
CORE = (7, 7, 7, 7)
CODA = {"balance": (9, 12, 3, 0), "margin": (8, 12, 4, 0)}
# Rows are physical PP stages. Columns are Prelude, R1, R2, Coda.
LIVE = {
    "11": "0,0,0,3/0,0,0,3/0,1,0,2/0,0,2,0",
    "12": "0,0,0,3/0,0,0,3/0,0,0,4/0,0,2,0",
    "15": "0,0,0,4/0,0,0,4/0,0,0,4/0,0,3,0",
    "16": "0,0,0,4/0,0,0,4/0,1,0,4/0,0,3,0",
    "18": "0,0,1,4/0,0,1,4/0,1,0,4/0,0,3,0",
    "20": "0,0,1,4/0,0,1,4/0,2,0,4/0,0,4,0",
    "21": "0,0,2,4/0,0,1,4/0,2,0,4/0,0,4,0",
    "22": "0,0,2,4/0,0,1,4/0,2,0,4/0,0,5,0",
    "23": "0,0,2,4/0,0,1,4/0,2,0,4/0,0,6,0",
    "24": "0,0,2,4/0,0,1,4/0,2,0,4/0,0,7,0",
    "29": "0,0,0,8/0,0,0,8/0,3,0,4/0,0,6,0",
    "39": "0,0,3,8/0,0,2,9/0,0,5,4/0,1,7,0",
    "44": "0,0,4,8/0,0,4,8/0,0,7,4/0,2,7,0",
    "48": "0,0,5,8/0,0,5,8/0,1,7,4/0,3,7,0",
    "49": "0,0,5,8/0,0,5,8/0,2,7,4/0,3,7,0",
}


def _live_matrix(value: str, layout: str) -> str:
    matrix = LIVE.get(value, value)
    try:
        rows = [list(map(int, stage.split(","))) for stage in matrix.split("/")]
    except ValueError as exc:
        raise ValueError("Use a --live preset or four slash-separated rows of integers") from exc
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ValueError("--live needs a preset or a 4x4 matrix of retained block counts")
    capacities = zip(PRELUDE, CORE, CORE, CODA[layout])
    for stage, (row, limits) in enumerate(zip(rows, capacities)):
        if any(not 0 <= n <= limit for n, limit in zip(row, limits)):
            raise ValueError(f"Stage {stage} live counts {row} must be within {limits}")
    if not any(map(sum, rows)):
        raise ValueError("Use a nonempty --live matrix")
    return "/".join(",".join(map(str, row)) for row in rows)


def world_size(schedule: str) -> int:
    """Each stage occupies one 32-GPU group for PP7 or a 64-GPU domain for PP4."""
    return 224 if schedule == "pp7" else WORLD_SIZE


def _pattern(layout: str | None) -> str:
    trunk = "D-" * 3 + "DE" * 75
    if layout:
        chunks = []
        start = 0
        counts = PP7_SPLIT[layout] if layout in PP7_SPLIT else PRELUDE + CORE + CODA[layout]
        for count in counts:
            end = start + 2 * count
            chunks.append(trunk[start:end])
            start = end
        trunk = "|".join(chunks)
    return trunk + "/DE" * 7


def _offload(args: dict, gib: int) -> None:
    args.update(
        fine_grained_activation_offloading=True,
        offload_modules="moe_act" if args["moe_megakernel_backend"] == "mok" else "fused_moe_op",
        activation_offload_fraction="1.0",
        fine_grained_offloading_max_inflight_offloads=4,
        fine_grained_offloading_buffer_size_gib=gib,
    )


def _experts(args: dict, opts: Namespace, rows: int) -> None:
    if opts.backend == "mok":
        # The common recipe specifies MoK, including its router and HybridEP options.
        conf = json.loads(args["moe_megakernel_backend_config"])
        if opts.sequence != "1m":
            conf["macrobatch_size"] = 40960
        elif opts.schedule == "pp1":
            conf["macrobatch_size"] = 131072
        else:
            conf["macrobatch_size"] = opts.macrobatch_size or 16384
        if opts.schedule == "pp1" or opts.sequence == "1m":
            args["moe_mok_checkpoint_forward_context"] = True
    else:
        conf = {"max_tokens_per_rank": rows}
        if opts.reserved_sms is not None:
            # Explicit zero selects EpSmConfig. Omitting the field uses the legacy transport.
            conf["reserved_sms"] = opts.reserved_sms
        args.pop("moe_router_padding_for_quantization")
        args.pop("moe_hybridep_routing_map_mode")
        args.update(
            moe_megakernel_backend="te",
            moe_flex_dispatcher_backend="ncclep",
            moe_single_grouped_weight=True,
            moe_use_grouped_tensor=True,
            use_transformer_engine_op_fuser=True,
            moe_dispatch_fwd_dtype="mxfp8",
            moe_combine_bwd_dtype="mxfp8",
            moe_expert_rank_capacity_factor="1.125",
        )
    args["moe_megakernel_backend_config"] = json.dumps(conf, separators=(",", ":"))


def _pp1(args: dict, opts: Namespace) -> None:
    long_context = opts.sequence == "1m"
    args.update(
        hybrid_layer_pattern=_pattern(None),
        loop_schedule="standard",
        pipeline_model_parallel_size=1,
        gtp_shard_replicated_optimizer=True,
        gtp_visit_prefetch=True,
        adam_eps="1e-08",
        distributed_timeout_minutes=30,
        recompute_granularity="selective",
        recompute_modules=["layernorm", "mla_up_proj"],
        mtp_loss_early_backward=True,
        mtp_tv_head_chunk_size=512 if long_context else 2048,
    )
    if long_context:
        args.update(dsa_checkpoint_indexer_policy="target", loop_ring_recompute_group_sizes=[4] * 4)
        if opts.r2_live:
            args.update(
                loop_dp_live_tail_blocks=[0, 0, opts.r2_live, 0], loop_kv_rebuild_mode="prefetch"
            )
            _offload(args, 96)
    else:
        args.update(
            mtp_tv_full_graph_early_backward=True,
            overlap_grad_reduce=True,
            expert_only_grad_reduce_overlap=True,
            expert_large_param_gather=True,
        )
        _offload(args, 76)


# Four logical visits share three physical partitions. Leave the final
# stage room for the loss and the last four shared MTP applications.
PP7_PRELUDE = (2, 4, 4, 4, 4, 4, 4)
PP7_SPLIT = {
    "pp7": PP7_PRELUDE + (5, 3, 4, 5, 5, 5, 1) + (4, 6, 5, 4, 4, 1, 0),
    "even": PP7_PRELUDE + (4,) * 7 + (4, 3, 4, 4, 6, 3, 0),
}


def _ring(args: dict, opts: Namespace, gtp: int) -> None:
    pp7 = opts.schedule == "pp7"
    layout = opts.layout or ("pp7" if pp7 else "balance" if opts.sequence == "4k" else "margin")
    args.update(
        hybrid_layer_pattern=_pattern(layout),
        loop_schedule="ring",
        pipeline_model_parallel_size=7 if pp7 else 4,
        loop_ring_separate_edges=True,
        microbatch_group_size_per_virtual_pipeline_stage=8 if pp7 else 4,
        pipeline_model_parallel_prewarm=True,
        loop_ring_split_heads=True,
        loop_ring_mtp_split_depth=6 if layout == "even" else 3 if pp7 else 5,
        no_deallocate_pipeline_outputs=True,
        mtp_tv_head_chunk_size=2048,
    )
    if opts.sequence == "1m":
        live = opts.live or ("11" if gtp == 1 else "12")
        args.update(
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=8,
            loop_ring_recompute_plan="CCCC/CCCC/CCCC/CCCC",
            loop_ring_recompute_group_sizes=[8, 4, 4, 4],
            loop_ring_live_tail_blocks=_live_matrix(live, layout),
            loop_ring_live_coda_prefix=True,
        )
        if gtp > 1:
            _offload(args, 96)
        if opts.selective or opts.kv_prefetch:
            args["loop_ring_live_recompute_modules"] = ["layernorm", "mla_up_proj"]
        if opts.kv_prefetch:
            args["loop_kv_rebuild_mode"] = "prefetch"
    else:
        args.update(
            loop_ring_recompute_plan="/".join(["nnnn"] * (7 if pp7 else 4)),
            recompute_granularity="selective",
            recompute_modules=["layernorm", "mla_up_proj"] if opts.selective else ["layernorm"],
        )
        _offload(args, 96)


def _validate(opts: Namespace, gtp: int) -> None:
    pp1 = opts.schedule == "pp1"
    long_context = opts.sequence == "1m"
    if opts.schedule == "pp7" and (
        opts.sequence != "128k" or opts.backend != "epco" or opts.layout not in (None, "even")
    ):
        raise ValueError("PP7 uses the fixed 128K EPCO layout")
    if pp1 and gtp != (32 if long_context else 8):
        raise ValueError("PP1 requires GTP32 at 1M and GTP8 at 4K or 128K")
    if not pp1 and (gtp not in (1, 4, 8) or (not long_context and gtp != 1)):
        raise ValueError("PP4 supports GTP1 at short contexts and GTP1/4/8 at 1M")
    if opts.layout and (
        pp1
        or (long_context and opts.layout != "margin")
        or (opts.schedule == "pp4" and opts.layout not in CODA)
    ):
        raise ValueError("Unsupported stage layout for this pipeline and context")
    if opts.live is not None or (opts.selective and opts.schedule != "pp7") or opts.kv_prefetch:
        if pp1 or not long_context:
            raise ValueError("--live, --selective and --kv-prefetch are PP4 1M options")
        if gtp == 1 and (opts.selective or opts.kv_prefetch):
            raise ValueError("Selective live recomputation and KV prefetch need PP4 GTP4 or GTP8")
    if opts.r2_live or opts.reserved_sms is not None:
        if not (pp1 and long_context and opts.backend == "epco"):
            raise ValueError("--r2-live and --reserved-sms require PP1 1M EPCO")
    if not 0 <= opts.r2_live <= 28:
        raise ValueError("--r2-live must be between 0 and 28 complete core blocks")
    if opts.macrobatch_size is not None and (pp1 or not long_context or opts.backend != "mok"):
        raise ValueError("--macrobatch-size is a PP4 1M MoK option")


def resolve(opts: Namespace) -> dict:
    """Compose the release command from the shared GLM architecture and benchmark options."""
    pp1 = opts.schedule == "pp1"
    stage_width = 32 if opts.schedule == "pp7" else 64
    long_context = opts.sequence == "1m"
    length, valid, batch, rows, pp1_cp = CONTEXTS[opts.sequence]
    if opts.gbs is not None:
        if not long_context:
            raise ValueError("--gbs is supported only at 1M")
        batch = opts.gbs
    gtp = opts.gtp if opts.gtp is not None else ((32 if long_context else 8) if pp1 else 1)
    _validate(opts, gtp)

    args = yaml.safe_load((Path(__file__).resolve().parents[1] / "gb300/common.yaml").read_text())[
        "ARGS"
    ]
    args.pop("tensorboard_dir")
    args.update(
        glm54_release_gate=True,
        seq_length=length,
        global_batch_size=batch,
        expert_model_parallel_size=stage_width,
        expert_tensor_parallel_num_weight_shards=1,
        tensor_parallel_num_weight_shards=gtp,
        tensor_parallel_num_sequence_shards=gtp,
        context_parallel_size=(pp1_cp if pp1 else stage_width) // gtp,
        dynamic_context_parallel=True,
        sequence_packing_scheduler="default_dynamic_cp",
        min_dynamic_context_parallel_size=1,
        max_seqlen_per_dp_cp_rank=rows,
        varlen_mock_dataset_config_json=json.dumps(
            dict(
                mode="distribution",
                type="lognormal",
                min_seq_len=valid,
                max_seq_len=valid,
                mean_seq_len=valid,
                lognormal_sigma=0.15,
            ),
            separators=(",", ":"),
        ),
        cross_entropy_fusion_impl="linear",
        dsa_cudnn_topk_scratch_gib=2,
        dsa_indexer_reuse_checkpoint_topk=True,
        loop_compact_packed_window=True,
        loop_shard_packed_sparse_kv=True,
        loop_ring_trim_cache_before_first_grad_sync=True,
        main_grads_dtype="fp32",
        accumulate_allreduce_grads_in_fp32=True,
        optimizer="muon",
        muon_momentum="0.95",
        muon_num_ns_steps=5,
        muon_scale_mode="unit_rms_norm",
        muon_extra_scale_factor="0.2",
        muon_split_qkv_per_head=True,
        muon_split_mla_qkv=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        num_workers=0,
        cuda_graph_warmup_steps=3,
        train_iters=UPDATES + int(opts.profile),
    )
    if long_context:
        args.update(loop_recompute_edges=True, loop_recompute_ring_gates=True)
    else:
        args.pop("loop_recompute")
        args.pop("loop_recompute_block_stride")
        args.update(loop_sparse_mask_optimization=True, loop_direct_query_rope=True)

    graph = not (pp1 and long_context)
    args.update(
        cuda_graph_impl="full_iteration" if graph else "none", cuda_graph_static_dynamic_cp=graph
    )
    _experts(args, opts, rows)
    if pp1:
        _pp1(args, opts)
    else:
        _ring(args, opts, gtp)
    if opts.profile_ranks is not None and not opts.profile:
        raise ValueError("--profile-ranks requires --profile")
    if opts.profile:
        default_ranks = {"pp1": PP1_RANKS[opts.sequence], "pp4": PP4_RANKS, "pp7": PP7_RANKS}
        ranks = (
            opts.profile_ranks if opts.profile_ranks is not None else default_ranks[opts.schedule]
        )
        if (
            not ranks
            or len(set(ranks)) != len(ranks)
            or any(r not in range(world_size(opts.schedule)) for r in ranks)
        ):
            raise ValueError("Profile ranks must be distinct ranks in this allocation")
        args.update(
            profile=True,
            nvtx_ranges=True,
            profile_step_start=UPDATES,
            profile_step_end=UPDATES + 1,
            profile_ranks=ranks,
        )
    return args
