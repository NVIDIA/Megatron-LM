# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer SM107 GenPhase decode integration."""

import torch

from megatron.core.inference.moe.flashinfer_mxfp8 import _unshuffle_cublas_scale
from megatron.core.inference.utils import InferenceMode


def _logical_scales(weight):
    return torch.stack(
        [
            _unshuffle_cublas_scale(scale, weight.logical_rows, weight.logical_cols)
            for scale in weight.scale
        ]
    ).view(torch.float8_e8m0fnu)


def _kernel_config(device, intermediate_size, top_k):
    capability = torch.cuda.get_device_capability(device)
    if capability != (10, 7):
        raise ValueError(
            f"FlashInfer MXFP8 MegaMoE supports SM107, got compute capability {capability}."
        )
    from flashinfer.moe_ep import Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig

    return Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=intermediate_size,
        top_k=top_k,
        activation="clamped_relu2",
        kernel_variant="genphase",
        mma_tiler_mnk=(256, 128, 128),
        cluster_shape_mn=(4, 1),
        fc2_use_bulk=True,
        max_sm_count=212,
        schedule_policy=("decode", None),
        work_id_mode="atomic_counter",
        epi_flag_batches=(1, 4),
        apply_routing_weights_before_fc2=False,
    )


def run_megamoe(experts, dispatcher, hidden_states, probs):
    """Prepare the layer during graph warmup and stage the live routes on every call."""
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        PrequantizedMoEWeights,
    )

    if experts._megamoe_plan is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up SM107 MegaMoE before CUDA graph capture.")
        group = dispatcher.ep_group
        fc1, fc2 = experts._fc1_weight, experts._fc2_weight
        config = experts.config
        experts._megamoe_plan = MoEEpLayer(
            bootstrap=BootstrapConfig(
                rank=group.rank(), world_size=group.size(), process_group=group
            ),
            fleet_params=FleetParams(
                num_experts=config.num_moe_experts,
                max_tokens_per_rank=InferenceMode.megamoe_capacity,
                token_hidden_size=hidden_states.shape[-1],
            ),
            weights=PrequantizedMoEWeights(
                fc1.data.view(torch.float8_e4m3fn),
                fc2.data.view(torch.float8_e4m3fn),
                _logical_scales(fc1),
                _logical_scales(fc2),
            ),
            backend=MegaConfig(
                quantize_input=True,
                megakernel=_kernel_config(
                    hidden_states.device, fc1.logical_rows, config.moe_router_topk
                ),
            ),
        )
    return experts._megamoe_plan.forward(
        MoEEpTensors(hidden_states, dispatcher.routing_map.long(), probs.float())
    )
