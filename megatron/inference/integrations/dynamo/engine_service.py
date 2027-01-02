# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Distributed Megatron engine service for Dynamo."""

from __future__ import annotations

import asyncio

import torch
import torch.distributed as dist

from megatron.core.inference.engine_endpoint import InferenceEngineEndpoint
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.utils import get_pg_size
from megatron.inference.integrations.dynamo.args import add_engine_service_args
from megatron.inference.integrations.dynamo.dynamic_engine import DynamoDynamicInferenceEngine
from megatron.inference.integrations.dynamo.telemetry import EngineEventReporter
from megatron.inference.utils import add_inference_args, get_dynamic_inference_engine

try:
    from megatron.post_training.arguments import add_modelopt_args

    HAVE_POST_TRAINING = True
except ImportError:
    HAVE_POST_TRAINING = False

from megatron.training import get_args
from megatron.training.argument_utils import inference_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import set_run_config
from megatron.training.initialize import initialize_megatron


def _extra_args(parser):
    if not HAVE_POST_TRAINING:
        raise ImportError("megatron.post_training is required for Dynamo engine service.")
    parser = add_inference_args(add_modelopt_args(parser))
    parser.add_argument("--dynamo-parent-event-address", required=True)
    return add_engine_service_args(parser, include_coordinator_host=False)


async def _serve() -> None:
    args = get_args()
    disaggregated = args.role in ("prefill", "decode")
    if disaggregated and args.disagg_kv_transport_backend != "nixl":
        raise ValueError(
            "Dynamo prefill/decode workers require --disagg-kv-transport-backend nixl; "
            "NCCL handoff across independent worker process groups is not supported"
        )
    engine_class = DynamoDynamicInferenceEngine if disaggregated else DynamicInferenceEngine
    engine = get_dynamic_inference_engine(
        engine_class=engine_class, disaggregation_role=args.role if disaggregated else None
    )

    replica_group = (
        engine.pg_collection.expt_dp
        if args.expert_model_parallel_size > 1
        else engine.pg_collection.dp
    )
    replica_count = get_pg_size(replica_group)
    if replica_count != 1:
        raw_dp_size = get_pg_size(engine.pg_collection.dp)
        raise ValueError(
            "Megatron Dynamo service requires one complete model replica; "
            f"got logical DP={replica_count}, regular DP={raw_dp_size}, "
            f"EP={args.expert_model_parallel_size}"
        )

    if disaggregated:
        engine.setup_kv_transfer(role=args.role, require_handoff_claim=True)

    reporter = EngineEventReporter(engine, args.dynamo_parent_event_address)
    if disaggregated:
        engine.set_progress_callback(lambda: reporter.observe("progress", {}))
    reporter.start()

    try:
        address = await engine.start_listening_to_data_parallel_coordinator(
            inference_coordinator_port=args.coordinator_port
        )
        if dist.get_rank() == 0:
            endpoint = InferenceEngineEndpoint.from_engine(
                address, engine, logical_data_parallel_size=replica_count
            )
            reporter.observe("ready", endpoint.to_dict())
        await engine.engine_loop_task
    finally:
        reporter.stop()


@torch.inference_mode()
def main() -> None:
    # Like the other inference entry points, parse and validate args in inference mode too:
    # validate_args() accepts inference-only settings such as --fp8-param-gather without a
    # distributed optimizer only when grad is disabled.
    args = parse_and_validate_args(
        extra_args_provider=_extra_args, args_defaults={"no_load_rng": True, "no_load_optim": True}
    )
    args.return_log_probs = True
    args.skip_prompt_log_probs = True
    set_run_config(inference_cfg_container_from_args(args))
    # initialize_megatron() finalizes the config and then builds the runtime services.
    initialize_megatron()
    try:
        asyncio.run(_serve())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
