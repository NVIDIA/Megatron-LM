# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Static receive shapes for the MTP-block to output-head edge of an interleaved ring."""

from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import get_schedule_table


class ShiftedHeadsCommunicator(P2PCommunicator):
    """Use a wide buffer only when a final-visit activation or its gradient arrives.

    Receives in each direction follow that direction's microbatch/chunk table. The
    native scheduler may prefetch either direction or post them together. Counters
    are per direction and advance on a real receive, independently of sends.
    """

    def __init__(self, pp_group, config, num_microbatches):
        super().__init__(pp_group=pp_group, config=config)
        views = config.virtual_pipeline_model_parallel_size
        table = get_schedule_table(
            num_microbatches, views, config.microbatch_group_size_per_vp_stage
        )
        self._wide_fwd = iter(chunk == views - 1 for _, chunk in table)
        # In backward, physical view v is visited at schedule-table index V - 1 - v.
        self._wide_bwd = iter(chunk == 0 for _, chunk in table)
        self._split_depth = getattr(config, "loop_ring_mtp_split_depth", 0)
        self._streams = 1 + (self._split_depth or config.mtp_num_layers)
        self._latent_width = (
            config.kv_lora_rank + config.qk_pos_emb_head_dim if self._split_depth else 0
        )

    def _static_recv_shapes(self, tensor_shape, recv_prev, recv_next):
        prev_shape = next_shape = tensor_shape
        packet_shape = (
            (*tensor_shape[:-1], self._streams * tensor_shape[-1] + self._latent_width)
            if self._split_depth
            else (self._streams * tensor_shape[0], *tensor_shape[1:])
        )
        if recv_prev and self.is_pp_last_stage and next(self._wide_fwd):
            prev_shape = packet_shape
        if recv_next and self.current_stage == self.total_stages - 2 and next(self._wide_bwd):
            next_shape = packet_shape
        return prev_shape, next_shape
