# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One local forward per microbatch on the contiguous GLM PP4 layout."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.models.hybrid.layers.utils import Symbols
from megatron.core.transformer.forward_replay import forward_statistics_round
from megatron.core.transformer.loop import flops
from megatron.core.transformer.loop.glm_dsa import GLMDSALoopStack
from megatron.core.transformer.loop.guards import validate_hybrid_loop_inputs
from megatron.core.transformer.loop.ring_pp import _collective_device


class GLMContiguousStack(GLMDSALoopStack):
    """Runs one core visit per physical copy; the pass gate lives next to its core."""

    @property
    def loop_shared_core_layers(self):
        """Ordered physical sublayers belonging to the PP1/PP2 shared parameter set."""
        return tuple(self.layers[: self.contiguous_stage.core_size])

    def sharded_state_dict(self, prefix="", sharded_offsets=None, metadata=None):
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self.contiguous_stage.core_pass == 1:
            from megatron.core.transformer.loop.mtp_replica import mark_pipeline_checkpoint_replica

            # Outer keys name local layers, while the tensor entries already use serial keys.
            # Keep the gate and every coda tensor as main replicas on this stage.
            prefixes = tuple(f"{prefix}layers.{i}." for i in range(self.contiguous_stage.core_size))
            mark_pipeline_checkpoint_replica(
                {k: v for k, v in state.items() if k.startswith(prefixes)}
            )
        return state

    def _validate_cross_loop_attention_targets(self):
        return {
            index: (1, layer.self_attention.core_attention.indexer is not None)
            for index, layer in enumerate(self.loop_shared_core_layers)
            if self.layer_type_list[index] == Symbols.DS_ATTENTION
        }

    def _checkpoint_end(self):
        counts = self.config.loop_contiguous_recompute_blocks
        if counts is not None:
            return 2 * counts[self.pg_collection.pp.rank()]
        return len(self.layers) if self.config.recompute_granularity == "full" else 0

    def _sections(self):
        stage = self.contiguous_stage
        if stage.core_size:
            yield 0, stage.core_size, stage.core_pass
        if stage.size > stage.core_size:
            yield stage.core_size, stage.size, None

    def _cut(self, first, end):
        return max(first, min(self._checkpoint_end(), end))

    def prepare_contiguous_step(self, seq_length, micro_batch_size):
        """Agree on model FLOPs for this geometry before entering native 1F1B."""
        self._microbatch_id = 0
        sequence = (
            self.config.max_seqlen_per_dp_cp_rank
            if self.config.dynamic_context_parallel
            else seq_length // self.config.context_parallel_size
        )
        key = (sequence, micro_batch_size)
        if getattr(self, "ring_issued_sequence", None) != seq_length:
            self._ring_model_work.clear()
        self.ring_issued_sequence = seq_length
        if key in self._ring_model_work:
            return
        tokens = sequence * micro_batch_size
        local = [0.0, 0.0, 0.0]

        def add(terms):
            for work, backward_factor, recompute in terms:
                local[0] += work
                local[1] += work * backward_factor
                local[2] += work if recompute else 0.0

        for first, end, core_pass in self._sections():
            scope = None if core_pass is None else SimpleNamespace(is_source=core_pass == 0)
            cut = self._cut(first, end)
            for start, stop, replay in ((first, cut, True), (cut, end, False)):
                if start < stop:
                    body = self.range_forward_flops(
                        start, stop, tokens, tokens * sequence, sequence, cross_loop_pass=scope
                    )
                    add(
                        self._dsa_body_terms(
                            body, start, stop, tokens, sequence, replay, core_pass == 1
                        )
                    )
            if core_pass is not None:
                add(
                    [
                        (
                            self.round_extra_forward_flops(tokens),
                            2,
                            self.config.loop_recompute_ring_gates,
                        )
                    ]
                )
        if self.post_process:
            add(flops.head_schedule_work(self, tokens, tokens * sequence, sequence))
        group = self.pg_collection.pp
        total = torch.tensor(local, dtype=torch.float64, device=_collective_device(group))
        torch.distributed.all_reduce(total, group=group)
        self.set_ring_model_work(*key, total.tolist())

    def _layer_loop(self, hidden_states, ctx):
        validate_hybrid_loop_inputs(
            packed_seq_params=ctx.packed_seq_params,
            inference_context=ctx.inference_context,
            attention_mask=ctx.attention_mask,
            allow_packed_documents=True,
        )
        ctx.grouped_tail_to_skip = None
        microbatch = self._microbatch_id
        self._microbatch_id += 1
        for first, end, core_pass in self._sections():
            scope = None
            if core_pass is not None:
                from megatron.core.transformer.loop.contiguous_core_cache import get_core_cache

                scope = get_core_cache(self.pg_collection.pp).for_microbatch(microbatch)
            role = (
                f"core{core_pass + 1}"
                if core_pass is not None
                else ("prelude" if self.pre_process else "coda")
            )
            label = f"loop_contiguous/mb={microbatch}/{role}"
            cut = self._cut(first, end)
            previous = hidden_states
            stats = (
                forward_statistics_round(core_pass + 1, 2) if scope is not None else nullcontext()
            )
            with stats:
                if first < cut and torch.is_grad_enabled():
                    hidden_states = self._checkpointed_blocks(
                        hidden_states,
                        None,
                        first,
                        cut,
                        ctx,
                        label,
                        block_stride=self.config.loop_contiguous_checkpoint_stride,
                        cross_loop_pass=scope,
                    )
                else:
                    cut = first
                if cut < end:
                    with scope.activate() if scope is not None else nullcontext():
                        hidden_states = self._run_range(hidden_states, cut, end, ctx, label)
                if scope is not None:
                    if scope.is_source:
                        scope.finish_source()
                    gate = self.loop_gates[str(core_pass)]
                    if self.config.loop_recompute_ring_gates and torch.is_grad_enabled():
                        hidden_states = checkpoint(
                            gate,
                            previous,
                            hidden_states,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    else:
                        hidden_states = gate(previous, hidden_states)
        if self.post_process:
            self._ring_head_metrics(hidden_states.device, *hidden_states.shape[:2], depth=2)
        return hidden_states
