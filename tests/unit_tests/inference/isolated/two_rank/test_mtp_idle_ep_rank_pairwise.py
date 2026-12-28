# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""An idle expert-parallel rank next to serving ranks, with MTP speculative decoding.

Idle EP ranks run the engine loop's dummy steps while their peers serve, and every EP rank must
issue the same collectives in the same order. A mismatch deadlocks, so a watchdog fails a test
that hangs instead. EP spans every rank: the two-rank profile runs one serving and one idle
rank. Four ranks (two serving, two idle) also run, outside CI.
"""

import faulthandler
import os
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.inference.config import AsyncScheduleMode
from megatron.core.inference.inference_request import Status
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines import (
    test_dynamic_engine_parallel_and_chunked_prefill as parallel_tests,
)
from tests.unit_tests.inference.engines.test_dynamic_engine import (
    DynamicEngineTestConfig,
    DynamicInferenceEngineTestBase,
    skip_if_mamba_sequence_packing_not_available,
)
from tests.unit_tests.test_utilities import Utils

# A test still running after this long has hung: dump every thread's stack and exit the process.
_HANG_TIMEOUT_S = 300
# An idle rank joins with a request after this many consecutive dummy steps.
_JOIN_AFTER_DUMMY_STEPS = 4


def _ep_size():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size in (2, 4), "idle EP rank tests run with EP over two (CI) or four ranks"
    return world_size


class _IdleExpertParallelRankHarness(DynamicInferenceEngineTestBase):
    """Builds an EP-only engine on every rank; the first half of the EP ranks serve."""

    def setup_method(self, method):
        # A collective mismatch blocks inside NCCL or a host sync, where no Python-level timeout
        # can interrupt it; faulthandler's watchdog thread exits the process regardless.
        faulthandler.dump_traceback_later(_HANG_TIMEOUT_S, exit=True)

    def teardown_method(self, method):
        faulthandler.cancel_dump_traceback_later()
        parallel_tests.TestDynamicInferenceEngineParallel._release_ep_resources()
        Utils.destroy_model_parallel()

    @classmethod
    @torch.inference_mode()
    def _build_test_env(cls, test_config):
        Utils.initialize_model_parallel(
            expert_model_parallel_size=test_config.expert_model_parallel_size,
            expert_tensor_parallel_size=1,
        )
        return super()._build_test_env(test_config)

    @staticmethod
    def _run_idle_ep_rank_steps(test_config, engine, context, ep_group):
        """Serving ranks run two requests; the others run the engine loop's dummy steps.

        The last idle rank joins with a request after a run of consecutive dummy steps (its
        first step is then a primer), so with two ranks both orders occur: idle next to
        serving, then serving next to serving. With four ranks, one rank stays idle throughout,
        next to another idle rank.

        Returns:
            int: The longest run of consecutive dummy steps on this rank.
        """
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        ep_size = parallel_state.get_expert_model_parallel_world_size()
        serving = ep_rank < ep_size // 2
        joins = ep_rank == ep_size - 1
        sampling_params = SamplingParams(
            num_tokens_to_generate=test_config.num_tokens_to_generate,
            termination_id=-1,
            top_k=1,
            top_p=0.0,
        )

        def add_request(request_id, prompt_length):
            engine.add_request(
                request_id=request_id,
                prompt=torch.arange(prompt_length, device="cuda") % (test_config.vocab_size - 1),
                sampling_params=sampling_params,
            )

        expected = []
        if serving:
            for i in range(2):
                add_request(100 * ep_rank + i, 9 + 4 * i)
                expected.append(100 * ep_rank + i)

        finished, dummy_steps, run, longest_run = {}, 0, 0, 0
        for _ in range(400):
            if joins and not expected and run == _JOIN_AFTER_DUMMY_STEPS:
                add_request(100 * ep_rank, 7)
                expected.append(100 * ep_rank)
            # The engine loop's EP work consensus, outside any step.
            local_work = context.get_active_request_count() + len(engine.waiting_request_ids)
            work = torch.tensor([local_work], device="cuda")
            torch.distributed.all_reduce(work, group=ep_group)
            if work.item() == 0:
                break
            if local_work:
                run = 0
                for request in engine.step_modern()["finished_requests"]:
                    finished[request.request_id] = request
            else:
                engine.controller.dummy_forward()
                dummy_steps += 1
                run += 1
                longest_run = max(longest_run, run)
        else:
            pytest.fail("requests did not finish")

        assert sorted(finished) == sorted(expected)
        assert all(request.status == Status.COMPLETED for request in finished.values())
        if not serving:
            assert longest_run >= 2, "no consecutive dummy steps ran"
        return longest_run


@pytest.mark.internal
@pytest.mark.skipif(
    not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
)
class TestMTPIdleExpertParallelRank(_IdleExpertParallelRankHarness):

    @pytest.mark.parametrize(
        "num_cuda_graphs, ep_decode_only_sync",
        [
            pytest.param(None, True, id="eager-sync"),
            pytest.param(4, True, id="cuda_graphs-sync"),
            pytest.param(4, False, id="cuda_graphs-no_sync"),
        ],
    )
    @torch.inference_mode()
    def test_nvls_mtp_with_ep_decode_only_sync(self, num_cuda_graphs, ep_decode_only_sync):
        """An idle EP rank's dummy steps and a serving rank's MTP steps must not deadlock.

        `inference_flashinfer_mxfp8_token_capacity` makes every step's context init run a
        blocking host-side EP all-reduce of the decode-only flag. Async-scheduling steps with a
        pending forward run that forward's MTP (with its MoE collectives) BEFORE the init, so a
        dummy or primer step that ran init first blocked in the sync while its peer's MTP
        waited on the dummy's MTP collectives (EP, MTP2 with the draft KV cache, NVLS
        dispatcher, async scheduling).

        The capacity itself needs FlashInfer MXFP8 or NVFP4 experts; the sync it enables is
        forced on here so the scheduling invariant is covered for any MoE backend. As in the
        serving engine, the sync is a host-side ZMQ all-reduce over the EP group: the serving
        rank's eager MTP draft pass syncs the host on its own GPU work (its per-step
        `max_seqlen` read), so it never reaches the sync while its MTP collectives wait for
        the idle rank. Before the ordering fix the sync variants deadlock.
        """
        import zmq

        from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator

        skip_if_mamba_sequence_packing_not_available("hybrid")

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            num_tokens_to_generate=24,
            model_provider="hybrid",
            transformer_impl="inference_optimized",
            # MoE layers in both the decoder and the MTP block, so the MTP passes issue EP
            # collectives.
            use_moe_layer_spec=True,
            mtp_layer_pattern="*E",
            expert_model_parallel_size=_ep_size(),
            inference_moe_token_dispatcher_type="nvls",
            moe_router_dtype="fp32",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )
        env = self._build_test_env(test_config)
        engine, context = env.engine, env.engine.context
        parallel_tests.TestDynamicInferenceEngineParallel._assert_mtp_kv_cache_active(env)
        assert context.config.async_sched_mode == AsyncScheduleMode.ASYNC
        ep_group = parallel_state.get_expert_model_parallel_group()
        if not ep_decode_only_sync:
            self._run_idle_ep_rank_steps(test_config, engine, context, ep_group)
            return
        context._sync_ep_decode_only = True
        zmq_context = zmq.Context()
        communicator = AsyncZMQCommunicator(zmq_context, process_group=ep_group)
        context.set_ep_zmq_communicator(communicator)
        try:
            self._run_idle_ep_rank_steps(test_config, engine, context, ep_group)
        finally:
            context.set_ep_zmq_communicator(None)
            communicator.close()
            zmq_context.term()

    @pytest.mark.parametrize("num_cuda_graphs", [None, 4], ids=["eager", "cuda_graphs"])
    @pytest.mark.parametrize("transformer_impl", ["local", "transformer_engine"])
    @torch.inference_mode()
    def test_alltoall_mtp_expert_padding_on_consecutive_dummy_steps(
        self, num_cuda_graphs, transformer_impl
    ):
        """Every EP rank takes the same padded or dropless MoE dispatch in each MTP pass.

        With CUDA graphs and the training all-to-all dispatcher, graphed steps pad experts
        (`moe_pad_experts_for_cuda_graph_inference`) and eager ones run dropless; only the
        dropless dispatch all-gathers per-expert token counts. An idle rank's async dummy step
        runs its MTP mirror before its context init, standing in for the previous forward's
        MTP, which its serving peer runs with the padding of that forward's graph decision.
        The real context reset after every dummy step clears the context's graph flag, so a
        mirror that read it ran dropless next to a padded peer from the second consecutive
        dummy step on, and the eager MTP commit pass then issued mismatched collectives.

        Every rank runs one MTP pass per step (the real one, or the mirror on an idle or primer
        step) and records the padding it enters it with, and records the choice of every eager
        MoE dispatch. Both per-rank sequences must agree.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")
        test_config = DynamicEngineTestConfig(
            num_requests=0,
            num_tokens_to_generate=24,
            model_provider="hybrid",
            transformer_impl=transformer_impl,
            use_moe_layer_spec=True,
            mtp_layer_pattern="*E",
            expert_model_parallel_size=_ep_size(),
            moe_token_dispatcher_type="alltoall",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            moe_pad_experts_for_cuda_graph_inference=num_cuda_graphs is not None,
            use_cuda_graphs_for_non_decode_steps=False,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )
        env = self._build_test_env(test_config)
        engine, context = env.engine, env.engine.context
        parallel_tests.TestDynamicInferenceEngineParallel._assert_mtp_kv_cache_active(env)
        assert context.config.async_sched_mode == AsyncScheduleMode.ASYNC
        ep_group = parallel_state.get_expert_model_parallel_group()

        controller = engine.controller
        dispatcher = next(
            module.token_dispatcher
            for module in controller._unwrapped_model.modules()
            if isinstance(getattr(module, "token_dispatcher", None), MoEAlltoAllTokenDispatcher)
        )
        # Padded (True) or dropless (False): on entry to each step's MTP pass, and for every
        # eager MoE dispatch in issue order (CUDA graph replays skip the hook on every rank).
        mtp_pass_padding, dispatch_choices = [], []

        def recording(method):
            def record(*args, **kwargs):
                mtp_pass_padding.append(bool(dispatcher.drop_and_pad))
                return method(*args, **kwargs)

            return record

        preprocess = MoEAlltoAllTokenDispatcher.preprocess

        def recording_preprocess(dispatcher, routing_map):
            dispatch_choices.append(bool(dispatcher.drop_and_pad))
            return preprocess(dispatcher, routing_map)

        with (
            mock.patch.object(MoEAlltoAllTokenDispatcher, "preprocess", recording_preprocess),
            mock.patch.object(
                controller,
                "_compute_serial_mtp_and_sample",
                recording(controller._compute_serial_mtp_and_sample),
            ),
            mock.patch.object(
                controller,
                "_run_dummy_serial_mtp_forward",
                recording(controller._run_dummy_serial_mtp_forward),
            ),
        ):
            self._run_idle_ep_rank_steps(test_config, engine, context, ep_group)

        for record in (mtp_pass_padding, dispatch_choices):
            all_records = [None] * torch.distributed.get_world_size(ep_group)
            torch.distributed.all_gather_object(all_records, record, group=ep_group)
            assert all(r == all_records[0] for r in all_records), all_records
        # Eager steps never pad; graphed decode steps do.
        assert any(mtp_pass_padding) == (num_cuda_graphs is not None)
