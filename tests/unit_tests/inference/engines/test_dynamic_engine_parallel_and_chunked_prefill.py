# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import math
import os
import random
import types

import pytest
import torch
from transformer_engine.pytorch.fp8 import check_fp8_support

from megatron.core import parallel_state
from megatron.core.inference.config import (
    AsyncScheduleMode,
    InferenceConfig,
    MambaInferenceStateConfig,
)
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.contexts.mtp_metadata import MTPMetadata
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest, Status
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.moe.vllm_fused_moe import VllmFusedMoeBuffers
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines.ssm_test_helpers import (
    hybrid_mixer_kwargs,
    hybrid_stack_spec_for,
)
from tests.unit_tests.inference.engines.test_dynamic_engine import (
    DynamicInferenceEngineTestBase,
    reset_rounder,
    run_paused_behind_stalled_chunked_prefill,
    set_rounder,
    skip_if_mamba_sequence_packing_not_available,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars


class TestDynamicInferenceEngineParallel(DynamicInferenceEngineTestBase):
    """Tests that require non-default parallel configs (tp>1, pp>1, or ep>1).

    Each test initializes its own parallel state and tears it down afterward,
    so these are separated from TestDynamicInferenceEngine to avoid accumulating
    NCCL communicator memory from repeated init/destroy cycles.
    """

    @staticmethod
    def _release_ep_resources():
        """Drop CUDA graphs and EP-registered buffers before the process group goes away.

        NVLS symmetric-memory handles must never be alive across a destroy/reinit cycle of
        the group they were registered on. All of these are no-ops when unused.
        """
        delete_cuda_graphs()
        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        VllmFusedMoeBuffers._delete_buffers()

    def teardown_method(self, method):
        self._release_ep_resources()
        Utils.destroy_model_parallel()

    @classmethod
    @torch.inference_mode()
    def _build_test_env(cls, test_config):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=test_config.tensor_model_parallel_size,
            pipeline_model_parallel_size=test_config.pipeline_model_parallel_size,
            expert_model_parallel_size=test_config.expert_model_parallel_size,
            expert_tensor_parallel_size=1,
        )
        return super()._build_test_env(test_config)

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed.")
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_gdn_tensor_parallel(self):
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("GDN TP=2 inference requires at least two GPUs.")
        env = self._run_test(
            model_provider="hybrid",
            ssm_mixer="gdn",
            tensor_model_parallel_size=2,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=4,
            num_gap_steps=0,
            top_k=1,
            context_max_requests=16,
        )
        assert all(request.status == Status.COMPLETED for request in env.requests)

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed.")
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_gdn_pipeline_parallel(self):
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("GDN PP=2 inference requires at least two GPUs.")
        env = self._run_test(
            model_provider="hybrid",
            ssm_mixer="gdn",
            pipeline_model_parallel_size=2,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=8,
            num_tokens_to_generate=4,
            num_gap_steps=0,
            top_k=1,
            context_max_requests=16,
        )
        assert all(request.status == Status.COMPLETED for request in env.requests)
        assert all(len(request.generated_tokens) == 4 for request in env.requests)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        ("async_sched_mode", "num_cuda_graphs"),
        [
            pytest.param(AsyncScheduleMode.LEGACY, None, id="legacy-eager"),
            pytest.param(AsyncScheduleMode.ASYNC, None, id="async-eager"),
            pytest.param(AsyncScheduleMode.ASYNC, 1, id="async-cuda-graph"),
        ],
    )
    @torch.inference_mode()
    def test_non_greedy_sampling_with_mamba_mtp_ep(self, async_sched_mode, num_cuda_graphs):
        """Run cumulative Mamba, MTP, EP, and routing capture to completion.

        Args:
            async_sched_mode (AsyncScheduleMode): Scheduling mode under test.
            num_cuda_graphs (Optional[int]): Number of CUDA graph buckets, or
                ``None`` for eager execution.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        env = self._run_test(
            num_requests=2,
            min_prompt_length=4,
            max_prompt_length=4,
            num_tokens_to_generate=4,
            num_gap_steps=0,
            use_fixed_output_lengths=True,
            model_provider="hybrid",
            expert_model_parallel_size=2,
            num_speculative_tokens=1,
            sampling_backend="torch",
            temperature=0.8,
            top_k=8,
            return_log_probs=True,
            skip_prompt_log_probs=True,
            context_max_requests=8,
            async_sched_mode=async_sched_mode,
            moe_enable_routing_replay=True,
            moe_pad_experts_for_cuda_graph_inference=num_cuda_graphs is not None,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            use_cuda_graphs_for_non_decode_steps=False,
        )

        assert all(request.status == Status.COMPLETED for request in env.requests)
        assert all(
            len(request.generated_log_probs) == len(request.generated_tokens)
            for request in env.requests
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_async_chunked_prefix_reuse_executes_routed_mxfp8(self, monkeypatch):
        """Real scheduler features and routed MXFP8 execute on the same engine steps."""
        from megatron.core.inference.moe import flashinfer_mxfp8
        from megatron.core.transformer.moe import experts
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        if int(os.environ.get("WORLD_SIZE", "1")) < 4:
            pytest.skip("The routed MXFP8 scheduler witness requires four EP ranks.")
        if not flashinfer_mxfp8.HAVE_FLASHINFER_ROUTED_MXFP8:
            pytest.skip("FlashInfer routed MXFP8 is unavailable.")
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("FlashInfer routed MXFP8 requires Blackwell.")

        observations = {False: [], True: []}
        state = {"env": None, "event": None, "in_async_forward": False}
        real_async_forward = TextGenerationController._run_async_sched_forward
        real_routed = experts.flashinfer_routed_mxfp8_moe
        real_quantize = flashinfer_mxfp8.quantize_routed_mxfp8_input

        def tracked_async_forward(controller, input_ids, position_ids):
            state["in_async_forward"] = True
            try:
                return real_async_forward(controller, input_ids, position_ids)
            finally:
                state["in_async_forward"] = False

        def tracked_quantize(hidden_states, padded_hidden_size):
            data, scale = real_quantize(hidden_states, padded_hidden_size)
            event = state["event"]
            if event is not None:
                event["quantized_rows"] = hidden_states.shape[0]
                event["payload_dtype"] = data.dtype
                event["scale_dtype"] = scale.dtype
                event["nonzero_payload"] = torch.count_nonzero(data.view(torch.uint8)).item()
                event["nonzero_scale"] = torch.count_nonzero(scale).item()
            return data, scale

        def tracked_routed(*args, **kwargs):
            env = state["env"]
            context = env.engine.context
            active_ids = context.request_ids[
                context.paused_request_count : context.total_request_count
            ].tolist()
            event = {
                "async_forward": state["in_async_forward"],
                "chunked_request": context.chunked_prefill_request_id,
                "active_requests": len(active_ids),
                "matched_prefix_blocks": max(
                    (
                        env.engine.get_request(request_id).num_matched_prefix_blocks
                        for request_id in active_ids
                    ),
                    default=0,
                ),
                "continued_chunk_tokens": max(
                    (
                        env.engine.get_request(request_id).finished_chunk_token_count
                        for request_id in active_ids
                    ),
                    default=0,
                ),
                "num_prefill_requests": context.num_prefill_requests,
                "input_rows": args[0].shape[0],
                "token_capacity": kwargs["token_capacity"],
                "bounded_rows": kwargs["use_bounded_rows"],
                "fc1_payload_nonzero": torch.count_nonzero(args[3].data.view(torch.uint8)).item(),
                "fc1_scale_nonzero": torch.count_nonzero(args[3].scale).item(),
                "fc2_payload_nonzero": torch.count_nonzero(args[4].data.view(torch.uint8)).item(),
                "fc2_scale_nonzero": torch.count_nonzero(args[4].scale).item(),
            }
            state["event"] = event
            try:
                output = real_routed(*args, **kwargs)
            finally:
                state["event"] = None
            event["finite_output"] = torch.isfinite(output).all().item()
            observations[context.enable_prefix_caching].append(event)
            return output

        monkeypatch.setattr(
            TextGenerationController, "_run_async_sched_forward", tracked_async_forward
        )
        monkeypatch.setattr(flashinfer_mxfp8, "quantize_routed_mxfp8_input", tracked_quantize)
        monkeypatch.setattr(experts, "flashinfer_routed_mxfp8_moe", tracked_routed)

        results = {}
        for enable_prefix_caching in (False, True):
            config = DynamicEngineTestConfig(
                num_requests=0,
                model_provider="gpt",
                transformer_impl="inference_optimized",
                expert_model_parallel_size=4,
                use_moe_layer_spec=True,
                moe_ffn_hidden_size=128,
                inference_moe_token_dispatcher_type="nvls",
                moe_router_dtype="fp32",
                mxfp8=True,
                inference_flashinfer_mxfp8_token_capacity=37,
                enable_prefix_caching=enable_prefix_caching,
                enable_chunked_prefill=True,
                async_sched_mode=AsyncScheduleMode.ASYNC,
                num_tokens_to_generate=4,
                max_sequence_length=1280,
                context_block_size_tokens=256,
                context_max_tokens=384,
                context_max_requests=4,
                materialize_only_last_token_logits=False,
                top_k=1,
                top_p=0.0,
            )
            env = self._build_test_env(config)
            state["env"] = env
            prompt = torch.arange(1024, dtype=torch.int64, device="cuda") % (config.vocab_size - 1)

            completed = {}

            def capture_completions(step):
                for request in step["finished_requests"]:
                    assert request.request_id not in completed
                    assert request.status == Status.COMPLETED
                    assert len(request.generated_tokens) == 4
                    completed[request.request_id] = list(request.generated_tokens)

            for request_id in range(2):
                env.engine.add_request(
                    request_id=request_id,
                    prompt=prompt.clone(),
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=4, termination_id=-1, top_k=1, top_p=0.0
                    ),
                )
                step = env.engine.step_modern()
                capture_completions(step)
                if request_id == 0:
                    # Resolve/hash the primer chunk before request 1 is admitted. The
                    # longer prompt leaves request 0 in chunked prefill for coactivation.
                    capture_completions(env.engine.step_modern())

            while env.engine.has_unfinished_requests():
                step = env.engine.step_modern()
                capture_completions(step)
            assert not env.engine.has_unfinished_requests()
            assert env.engine.context.total_request_count == 0
            assert completed.keys() == {0, 1}
            results[enable_prefix_caching] = completed

            if enable_prefix_caching:
                assert env.engine._prefix_cache_hits > 0
                assert env.engine._prefill_tokens_skipped > 0
            self._release_ep_resources()
            Utils.destroy_model_parallel()

        assert results[True].keys() == results[False].keys() == {0, 1}
        assert all(len(tokens) == 4 for tokens in results[True].values())
        assert results[True] == results[False]
        coactive = [
            event
            for event in observations[True]
            if event["async_forward"]
            and event["continued_chunk_tokens"] > 0
            and event["active_requests"] == 2
            and event["matched_prefix_blocks"] > 0
            and event["num_prefill_requests"] > 0
        ]
        assert coactive, observations[True]
        assert all(event["input_rows"] > event["token_capacity"] == 37 for event in coactive)
        assert all(not event["bounded_rows"] for event in coactive)
        assert all(event["quantized_rows"] == event["input_rows"] for event in coactive)
        assert all(event["payload_dtype"] == torch.float8_e4m3fn for event in coactive)
        assert all(event["scale_dtype"] == torch.uint8 for event in coactive)
        assert all(event["nonzero_payload"] > 0 for event in coactive)
        assert all(event["nonzero_scale"] > 0 for event in coactive)
        assert all(event["fc1_payload_nonzero"] > 0 for event in coactive)
        assert all(event["fc1_scale_nonzero"] > 0 for event in coactive)
        assert all(event["fc2_payload_nonzero"] > 0 for event in coactive)
        assert all(event["fc2_scale_nonzero"] > 0 for event in coactive)
        assert all(event["finite_output"] for event in coactive)

        for enable_prefix_caching in (False, True):
            decode = [
                event
                for event in observations[enable_prefix_caching]
                if event["async_forward"]
                and event["bounded_rows"]
                and event["active_requests"] > 0
                and event["num_prefill_requests"] == 0
            ]
            assert decode, observations[enable_prefix_caching]
            assert all(event["input_rows"] > event["token_capacity"] == 37 for event in decode)
            assert all(event["quantized_rows"] == event["token_capacity"] for event in decode)
            assert all(event["payload_dtype"] == torch.float8_e4m3fn for event in decode)
            assert all(event["scale_dtype"] == torch.uint8 for event in decode)
            assert all(event["nonzero_payload"] > 0 for event in decode)
            assert all(event["nonzero_scale"] > 0 for event in decode)
            assert all(event["fc1_payload_nonzero"] > 0 for event in decode)
            assert all(event["fc1_scale_nonzero"] > 0 for event in decode)
            assert all(event["fc2_payload_nonzero"] > 0 for event in decode)
            assert all(event["fc2_scale_nonzero"] > 0 for event in decode)
            assert all(event["finite_output"] for event in decode)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        ("model_provider", "async_sched_mode"),
        [
            pytest.param("gpt", AsyncScheduleMode.ASYNC, id="gpt-async"),
            pytest.param("gpt", AsyncScheduleMode.LEGACY, id="gpt-legacy"),
            pytest.param("hybrid", AsyncScheduleMode.ASYNC, id="hybrid-async"),
        ],
    )
    @torch.inference_mode()
    def test_paused_requests_behind_stalled_chunked_prefill_expert_parallel(
        self, model_provider, async_sched_mode
    ):
        """EP=2 run of `run_paused_behind_stalled_chunked_prefill` on both ranks.

        Both ranks hold the same requests, so they reach the stall on the same step. With
        async scheduling, a rank whose batch has no active request runs the dummy base
        forward to join its peers' MoE collectives; with paused requests resident that dummy
        forward used to fail, and for a hybrid model every recurrent-state slot was held by
        the paused requests and the chunked prefill (max_requests = 3).
        """
        skip_if_mamba_sequence_packing_not_available(model_provider)
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        run_paused_behind_stalled_chunked_prefill(
            self,
            mock_forward=False,
            model_provider=model_provider,
            expert_model_parallel_size=2,
            async_sched_mode=async_sched_mode,
            context_max_requests=3,
            offset_sampling_seed_by_dp_rank=False,
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("materialize_only_last_token_logits", [False, True])
    @pytest.mark.parametrize("sequence_parallel", [False, True])
    @pytest.mark.parametrize("ep_size", [1, 2])
    @pytest.mark.parametrize("pp_size", [1, 2])
    @pytest.mark.parametrize("tp_size", [1, 2])
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    @pytest.mark.parametrize("transformer_impl", ["local", "inference_optimized"])
    @torch.inference_mode()
    def test_parallel_inference(
        self,
        model_provider,
        tp_size,
        pp_size,
        ep_size,
        sequence_parallel,
        materialize_only_last_token_logits,
        transformer_impl,
    ):
        skip_if_mamba_sequence_packing_not_available(model_provider)

        if tp_size == 1 and pp_size == 1 and ep_size == 1:
            pytest.skip(reason="Test requires tp_size > 1 or pp_size > 1 or ep_size > 1")
        Utils.initialize_distributed()
        world_size = torch.distributed.get_world_size()
        min_world_size = tp_size * pp_size * ep_size
        if world_size < min_world_size:
            pytest.skip(f"Test requires at least {min_world_size} GPUs")
        elif tp_size == 1 and sequence_parallel:
            pytest.skip(reason="Sequence parallelism requires tp_size > 1")
        elif tp_size > 1 and ep_size > 1 and not sequence_parallel:
            pytest.skip(reason="Sequence parallelism must be used with tp_size > 1 and ep_size > 1")
        elif transformer_impl == "inference_optimized":
            if ep_size > 1:
                pytest.skip(
                    reason="MoE models are not supported with the inference optimized transformer."
                )
            if tp_size > 1 and not sequence_parallel:
                pytest.skip(
                    reason=(
                        "The inference optimized transformer requires sequence parallelism "
                        "when tp_size > 1."
                    )
                )

        env = self._run_test(
            model_provider=model_provider,
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            expert_model_parallel_size=ep_size,
            sequence_parallel=sequence_parallel,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            transformer_impl=transformer_impl,
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("materialize_only_last_token_logits", [False, True])
    def test_sequence_parallel_fp8_inference(self, materialize_only_last_token_logits: bool):
        fp8_available, reason_for_no_fp8 = check_fp8_support()
        if not fp8_available:
            pytest.skip(reason_for_no_fp8)

        self._run_test(
            min_prompt_length=19,
            max_prompt_length=19,
            tensor_model_parallel_size=4,
            sequence_parallel=True,
            materialize_only_last_token_logits=True,
            fp8=True,
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_speculative_decoding_pipeline_parallel(self):
        """Test speculative decoding with pipeline parallelism (pp_size=2)."""
        Utils.initialize_distributed()
        world_size = torch.distributed.get_world_size()
        pp_size = 2
        if world_size < pp_size:
            pytest.skip(f"Test requires at least {pp_size} GPUs")

        env = self._run_test(
            model_provider="gpt",
            pipeline_model_parallel_size=pp_size,
            num_speculative_tokens=2,
            num_tokens_to_generate=6,
            materialize_only_last_token_logits=False,
        )

        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"
            num_expected = request.sampling_params.num_tokens_to_generate
            assert len(request.generated_tokens) <= num_expected

    # ---- MTP draft-KV cache under expert parallelism ---------------------- #
    #
    # The MTP KV cache changes the per-step MTP forward COUNT: a rank with work runs one
    # commit-pass forward before the D draft forwards (D+1 total),
    # and an idle EP rank must mirror both the count and the graph/eager mode via
    # `_run_dummy_serial_mtp_forward`. A mismatch does not raise -- the MoE all-to-all simply
    # blocks -- so these tests assert by COMPLETING every request.
    #
    # `mtp_use_repeated_layer=True` is the gate that turns `enable_mtp_kv_cache` on; without
    # it the whole path is inert and these tests would pass vacuously, hence the explicit
    # assert on the context flag.

    @staticmethod
    def _assert_mtp_kv_cache_active(env):
        context = env.engine.context
        assert context.enable_mtp_kv_cache, (
            "MTP KV cache is OFF for this config, so this test passes vacuously; check the "
            "mtp_use_repeated_layer / mtp_num_layers / num_speculative_tokens gates"
        )
        assert context.mtp_kv_layer_slot is not None

    @staticmethod
    def _assert_drafts_were_accepted(env):
        """Assert at least one speculative token was accepted over the whole run.

        With zero acceptance the MTP KV cache is only half-exercised: `_mtp_commit_pass`
        returns False on every decode-only step (`total == 0`), so the caller falls back to
        `_mtp_dummy_prefill_forward` and the decode REFRESH branch -- the one that rewrites
        accepted-draft positions from the main hidden states -- never runs. `base_position`
        also advances by exactly 1 each step, so the multi-position advance never happens.
        """
        engine = env.engine
        proposed = int(engine._spec_tokens_proposed_per_pos.sum())
        accepted = int(engine._spec_tokens_accepted_per_pos.sum())
        assert proposed > 0, "no speculative tokens were proposed; MTP drafting never ran"
        assert accepted > 0, (
            f"no speculative token was accepted ({accepted}/{proposed} proposed), so the "
            "decode-refresh branch of _mtp_commit_pass never ran and the MTP KV cache is only "
            "exercised on prefill. Acceptance depends on the (randomly initialised) weights "
            "agreeing between the MTP head and the main model."
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("num_cuda_graphs", [None, 4], ids=["eager", "cuda_graphs"])
    @torch.inference_mode()
    def test_mtp_kv_cache_expert_parallel(self, num_cuda_graphs):
        """MTP draft KV cache with EP=2, in both eager and CUDA-graphed modes.

        All ranks process the same workload. Explicit idle/active rank combinations are
        covered by TestMtpKvCacheIdleExpertParallelRank in test_mtp_cuda_graph_inference.py.
        """
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        skip_if_mamba_sequence_packing_not_available("hybrid")

        env = self._run_test(
            model_provider="hybrid",
            # An attention (not recurrent) MTP head is what enables the draft KV cache.
            mtp_layer_pattern="*-",
            expert_model_parallel_size=2,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=16,
            num_tokens_to_generate=6,
            num_gap_steps=1,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            # Local CUDA graphs + EP > 1 require expert padding: the graphs are captured
            # with it enabled, so the router must not drop it at replay time.
            moe_pad_experts_for_cuda_graph_inference=num_cuda_graphs is not None,
            # Every EP rank must run the SAME NUMBER of engine steps: the graphed path
            # all-reduces the batch dimensions over the EP group once per step
            # (`adjust_batch_dims_for_expert_parallelism`), so a rank that finishes early
            # leaves its peer blocked in that collective. All DP ranks here hold identical
            # requests, but the default per-DP-rank seed offset makes them sample different
            # tokens, hence accept different numbers of drafts, hence need different step
            # counts. Sharing the seed keeps sampling stochastic but rank-identical.
            offset_sampling_seed_by_dp_rank=False,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"

    @staticmethod
    def _force_full_draft_acceptance(env):
        """Pin base and MTP logits to token 0 so every speculative token is accepted.

        Wraps the REAL forwards instead of replacing them, so the entire MTP KV cache path --
        commit pass, per-depth draft appends, and the read-back through
        attention -- still executes for real; only the token choice becomes deterministic.
        Mirrors the `all_accepted` arm of
        `test_dynamic_engine.py::test_speculative_sequence_length_double_counting`.
        """
        controller = env.engine.controller
        unwrapped = controller._unwrapped_model
        real_forward_logits = controller._dynamic_step_forward_logits
        real_mtp = unwrapped.compute_mtp_single_step

        def deterministic_forward_logits(*args, **kwargs):
            # Overwrite the logits the step samples from, after the forward: a graphed forward
            # replays the captured model, so a wrapper on `model.forward` would not see it.
            out = real_forward_logits(*args, **kwargs)
            controller._all_logits_cuda.zero_()
            controller._all_logits_cuda[..., 0] = 100.0
            return out

        def deterministic_mtp(*args, **kwargs):
            # Pass args through rather than naming them: the KV-cache path adds
            # `mtp_inference_context`, which a fixed signature would reject.
            hidden_states, logits = real_mtp(*args, **kwargs)
            if logits is not None:  # the commit pass skips the output layer
                logits.zero_()
                logits[..., 0] = 100.0
            return hidden_states, logits

        controller._dynamic_step_forward_logits = deterministic_forward_logits
        unwrapped.compute_mtp_single_step = deterministic_mtp

    @staticmethod
    def _assert_commit_graphs_share_static_inputs(env):
        """Every captured commit-pass graph reads leading slices of the same three buffers.

        The CUDA graph manager keeps a graph's captured inputs alive, so per-graph input
        tensors would hold memory for the sum of all captured request counts. Each commit
        graph's hidden states, token ids and positions must instead start at offset 0 of the
        controller's shared buffers, which are sized for the largest commit graph. The graphs
        return no tensors, so none keeps an output buffer of its own either.
        """
        controller = env.engine.controller
        manager = controller._language_model._mtp_cudagraph_manager
        runners = {
            key[1]: runner
            for key, runner in manager.custom_cudagraphs_lookup_table.items()
            if isinstance(key, tuple) and key[0] == "mtp_commit" and runner is not None
        }
        assert len(runners) > 1, f"expected several commit graphs, got {sorted(runners)}"
        buffers = {
            "hidden_states": controller._mtp_commit_hidden_buf,
            "next_token_ids": controller._mtp_commit_token_ids_buf,
            "position_ids": controller._mtp_commit_position_ids_buf,
        }
        rows_per_request = controller.num_speculative_tokens
        if controller._sp_enabled:
            assert all(n % controller._tp_size == 0 for n in runners)
        largest_rows = max(runners) * rows_per_request
        hidden_rows = largest_rows // (controller._tp_size if controller._sp_enabled else 1)
        assert buffers["hidden_states"].shape[0] == hidden_rows
        assert buffers["next_token_ids"].shape[-1] == largest_rows
        for padded_count, runner in runners.items():
            for name, buffer in buffers.items():
                captured = runner.fwd_graph_input_kwargs[name]
                assert (
                    captured.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr()
                ), f"commit graph {padded_count}: {name} is not a slice of the shared buffer"
                assert captured.storage_offset() == 0
                assert captured.numel() <= buffer.numel()
                assert captured.is_contiguous()
            assert len(runner.fwd_graph_output_surface) == 0, f"commit graph {padded_count} output"

    @staticmethod
    def _check_commit_graph_replays(env):
        """Check every replay of the fixed-shape commit-pass graph against eager execution.

        Before each replay, every commit row must target the KV slot computed here from the
        commit's inputs, independently of the metadata kernel: request r's slot j < a_r (an
        accepted draft) refreshes position `base_r - 1 - a_r + j` in request r's own KV blocks,
        which are real blocks, and unused slots and padding requests target the dummy block.
        This covers every row selected by `used`, so a replay that sends some or all accepted
        rows to the dummy block fails here even though eager execution, which reads the same
        metadata, would agree with it. Each replay is then repeated eagerly with the same inputs
        and the same live metadata, on the KV cache as it was before the replay, and the MTP KV
        the two write must be bitwise equal. The written blocks must be exactly the accepted
        rows' blocks, plus the dummy block.

        Returns per-run stats: the number of replays with accepted rows, the distinct (request
        ids, positions) layouts they saw, the number of those with padding requests, and the
        number of all replays.
        """
        context = env.engine.context
        controller = env.engine.controller
        unwrapped = controller._unwrapped_model
        real_mtp = unwrapped.compute_mtp_single_step
        mtp = context.mtp_metadata
        real_write_metadata = mtp.write_commit_step_metadata
        dummy = context.kv_block_allocator.dummy_block_idx
        block_size = context.block_size_tokens
        slots = controller.num_speculative_tokens
        published = {}
        stats = {"replays": 0, "layouts": set(), "padded_replays": 0, "all_replays": 0}

        def write_metadata(gpu_view, accepted_counts, base_positions, num_slots):
            # The inputs this commit actually publishes. Dummy and capture commits publish the
            # all-zero capture counts, not the controller's.
            n = mtp.active_request_count
            published["dummy"] = accepted_counts is mtp.capture_accepted_counts
            published["accepted"] = accepted_counts[:n].clone()
            published["base"] = base_positions[:n].clone()
            return real_write_metadata(gpu_view, accepted_counts, base_positions, num_slots)

        def checked_mtp(*args, **kwargs):
            cache_key = kwargs.get("cache_key")
            if not (isinstance(cache_key, tuple) and cache_key[0] == "mtp_commit"):
                return real_mtp(*args, **kwargs)
            num_real, padded = mtp.active_request_count, mtp.padded_count
            targets = context.gpu_view.token_to_block_idx[: padded * slots].view(padded, slots)
            positions = context.gpu_view.token_to_local_position_within_kv_block[
                : padded * slots
            ].view(padded, slots)
            accepted = published["accepted"]
            slot_ids = torch.arange(slots, device=targets.device)
            used = slot_ids[None, :] < accepted[:, None]
            if published["dummy"]:
                assert not used.any(), "a dummy commit refreshes a request's drafts"
            start = context.paused_request_count
            table = context.request_to_kv_block_ids[start : start + num_real].to(targets.device)
            expected_pos = (published["base"] - 1 - accepted)[:, None] + slot_ids[None, :]
            columns = (expected_pos // block_size).clamp(0, table.shape[1] - 1)
            expected_blocks = torch.where(used, table.gather(1, columns), dummy).to(targets.dtype)
            expected_local = torch.where(used, expected_pos % block_size, 0).to(positions.dtype)
            assert (expected_pos[used] >= 0).all(), "an accepted row precedes the request"
            assert (expected_blocks[used] >= 0).all() and (
                expected_blocks[used] != dummy
            ).all(), "an accepted row's position is outside the request's KV blocks"
            assert torch.equal(
                targets[:num_real][used], expected_blocks[used]
            ), "an accepted row targets the wrong KV block"
            assert torch.equal(
                positions[:num_real][used], expected_local[used]
            ), "an accepted row targets the wrong position in its KV block"
            assert (targets[:num_real][~used] == dummy).all(), "an unused slot targets a real block"
            assert (targets[num_real:] == dummy).all(), "a padding request targets a real block"

            kv = context.memory_buffer[:, context.mtp_kv_layer_slot]
            before = kv.clone()
            out = real_mtp(*args, **kwargs)
            graphed = kv.clone()
            kv.copy_(before)
            eager_kwargs = {k: v for k, v in kwargs.items() if k != "cache_key"}
            real_mtp(*args, **{**eager_kwargs, "eager": True})
            assert torch.equal(
                kv, graphed
            ), "commit graph replay and eager commit wrote different KV"
            kv.copy_(graphed)

            written = set(
                (graphed != before).transpose(0, 1).flatten(1).any(1).nonzero().flatten().tolist()
            )
            expected = set(expected_blocks[used].tolist())
            assert expected <= written, "an accepted row's KV block was not written"
            assert written <= expected | {dummy}, "a block of no accepted row was written"

            stats["all_replays"] += 1
            if used.any():
                stats["replays"] += 1
                request_ids = tuple(context.request_ids[start : start + num_real].tolist())
                stats["layouts"].add((request_ids, tuple(expected_pos[used].tolist())))
                stats["padded_replays"] += int(padded > num_real)
            return out

        mtp.write_commit_step_metadata = write_metadata
        unwrapped.compute_mtp_single_step = checked_mtp
        return stats

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "layout,num_cuda_graphs",
        [("ep2", None), ("ep2", 4), ("ep2_mxfp8", 4), ("tp2_sp", 4)],
        ids=["eager", "cuda_graphs", "cuda_graphs_mxfp8", "cuda_graphs_tp2_sp"],
    )
    @torch.inference_mode()
    def test_mtp_kv_cache_decode_refresh_with_forced_acceptance(self, layout, num_cuda_graphs):
        """Exercise the decode-REFRESH branch of `_mtp_commit_pass`, which needs acceptance.

        Every other MTP KV cache test here runs on randomly initialised weights, where the MTP
        head and the main model essentially never agree, so acceptance is ~0. At zero
        acceptance a decode-only step computes `total == 0` in `_mtp_commit_pass`, which
        returns False and hands off to `_mtp_dummy_prefill_forward` -- so the branch that
        rewrites accepted positions' draft KV from the main hidden states never runs, and
        `base_position` only ever advances by 1.

        Forcing acceptance makes that branch run every decode step: `accepted > 0` on one step
        means the next step's commit pass has `total_a > 0` and takes the refresh path.

        With CUDA graphs, graphed decode-only steps replay the fixed-shape commit-pass graph
        instead; `_check_commit_graph_replays` compares each replay's KV writes with an eager
        run of the same commit. Requests arrive and finish at different steps, so replays see
        different batches, positions and padding requests. The graphed layouts are EP=2 (BF16,
        and inference-optimized GPT MoE with MXFP8 experts over the NVLS dispatcher) and TP=2 with
        sequence parallelism, where each rank's commit graph reads its shard of the rows.
        """
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        skip_if_mamba_sequence_packing_not_available("hybrid")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")
        if layout == "ep2_mxfp8" and torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("MXFP8 parameter storage requires Blackwell")
        hybrid = {
            "model_provider": "hybrid",
            # An attention (not recurrent) MTP head is what enables the draft KV cache.
            "mtp_layer_pattern": "*-",
        }
        layout_config = {
            "ep2": {**hybrid, "expert_model_parallel_size": 2},
            # The hybrid test model keeps Transformer Engine layers that cannot hold MCore MXFP8
            # weights; the GPT MoE model quantizes its routed experts.
            "ep2_mxfp8": {
                "model_provider": "gpt",
                "use_moe_layer_spec": True,
                "moe_grouped_gemm": True,
                "hidden_size": 128,
                "expert_model_parallel_size": 2,
                "transformer_impl": "inference_optimized",
                "inference_moe_token_dispatcher_type": "nvls",
                "moe_router_dtype": "fp32",
                "fp8": True,
                "fp8_recipe": "mxfp8",
            },
            # The inference-optimized transformer requires SP when tp_size > 1.
            "tp2_sp": {
                **hybrid,
                "tensor_model_parallel_size": 2,
                "sequence_parallel": True,
                "transformer_impl": "inference_optimized",
            },
        }[layout]

        num_tokens_to_generate = 6
        test_config = DynamicEngineTestConfig(
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=16,
            num_tokens_to_generate=num_tokens_to_generate,
            num_gap_steps=1,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            # Local CUDA graphs + EP > 1 require expert padding with the local MoE (see the test
            # above); the inference-optimized MoE never drops tokens.
            moe_pad_experts_for_cuda_graph_inference=num_cuda_graphs is not None
            and layout == "ep2",
            # EP ranks hold identical requests; a shared seed keeps their step counts equal.
            offset_sampling_seed_by_dp_rank=False,
            **layout_config,
        )
        env = self._build_test_env(test_config)
        self._assert_mtp_kv_cache_active(env)
        replay_stats = None
        if num_cuda_graphs is not None:
            self._assert_commit_graphs_share_static_inputs(env)
            replay_stats = self._check_commit_graph_replays(env)
        self._force_full_draft_acceptance(env)

        # Mirrors `_run_test`'s driver; inlined so the patch lands between build and run.
        for request in env.requests:
            env.engine._add_request(request)
            request.state = "pending"
            for _ in range(test_config.num_gap_steps):
                self._run_step(env)
        while True:
            self._run_step(env)
            if not env.engine.has_unfinished_requests():
                break

        self._assert_drafts_were_accepted(env)
        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"
            assert len(request.output) == num_tokens_to_generate, (
                f"Request {request.request_id} generated {len(request.output)} tokens, expected "
                f"{num_tokens_to_generate}; accepted drafts must not change the emitted count"
            )
        if layout == "ep2_mxfp8":
            experts = [
                module
                for module in env.engine.controller.inference_wrapped_model.model.modules()
                if type(module).__name__ == "InferenceGroupedMLP"
            ]
            assert experts and all(module._uses_mxfp8_weights for module in experts)
        if replay_stats is not None:
            assert (
                replay_stats["replays"] > 0
            ), "the commit-pass graph was never replayed with accepted rows"
            assert len(replay_stats["layouts"]) > 1, "every replay saw the same batch layout"
            assert replay_stats["padded_replays"] > 0, "no replay had a padding request"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "transformer_impl,ep_size,dispatcher",
        [
            ("local", 2, "nccl"),
            ("inference_optimized", 1, "nccl"),
            ("inference_optimized", 2, "nccl"),
            ("inference_optimized", 2, "nvls"),
        ],
        ids=["local-ep", "optimized-dense", "optimized-nccl-ep", "optimized-nvls-ep"],
    )
    @torch.inference_mode()
    def test_mtp_kv_cache_chunked_prefill(self, transformer_impl, ep_size, dispatcher, monkeypatch):
        """Every backend must consume a carried hidden when a prompt spans multiple steps."""
        Utils.initialize_distributed()
        if torch.distributed.get_world_size() < ep_size:
            pytest.skip(f"Test requires at least {ep_size} GPUs")
        skip_if_mamba_sequence_packing_not_available("hybrid")

        carried_requests = set()
        original_take = MTPMetadata.take_chunk_boundary

        def record_take(metadata, req_id, seam_position):
            hidden = original_take(metadata, req_id, seam_position)
            carried_requests.add(req_id)
            return hidden

        monkeypatch.setattr(MTPMetadata, "take_chunk_boundary", record_take)
        env = self._run_test(
            model_provider="hybrid",
            transformer_impl=transformer_impl,
            mtp_layer_pattern="*-",
            expert_model_parallel_size=ep_size,
            inference_moe_token_dispatcher_type=dispatcher,
            moe_router_dtype="fp32" if transformer_impl == "inference_optimized" else None,
            enable_chunked_prefill=True,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=32,
            max_prompt_length=64,
            num_tokens_to_generate=6,
            num_gap_steps=0,
            # Every prompt exceeds the budget, guaranteeing a continuation commit pass.
            context_max_tokens=24,
            context_max_requests=8,
            offset_sampling_seed_by_dp_rank=False,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        assert carried_requests == {request.request_id for request in env.requests}
        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"

    # ---- Shared-prompt driver: the only way to force real prefix-cache HITS ---- #
    #
    # `_run_test` builds every prompt with `torch.randint`, so no two requests ever share a
    # prefix and `enable_prefix_caching=True` alone yields zero cache hits -- the interesting
    # branch of `_mtp_commit_pass` (inherited draft KV, `off > 0` with no prior chunk of our
    # own) would never execute. These tests instead submit the SAME prompt twice and assert
    # `_prefill_tokens_skipped > 0`, which is the engine's own evidence that a hit occurred.

    @classmethod
    def _run_shared_prompt_test(cls, prompt_length, **config_kwargs):
        """Build an env with no auto-generated requests, then submit one prompt twice."""
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        test_config = DynamicEngineTestConfig(num_requests=0, **config_kwargs)
        env = cls._build_test_env(test_config)
        prompt = torch.arange(prompt_length, dtype=torch.int64, device="cuda") % (
            test_config.vocab_size - 1
        )

        def add_request(request_id):
            env.engine.add_request(
                request_id=request_id,
                prompt=prompt.clone(),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=4, termination_id=-1, top_k=1, top_p=0.0
                ),
            )

        outputs = {}
        add_request(0)
        # Step once so request 0's blocks are cached before request 1 arrives.
        env.engine.step_modern()
        add_request(1)
        while env.engine.has_unfinished_requests():
            result = env.engine.step_modern()
            # `DynamicInferenceEngineStepResult` hands back already-merged requests; there is
            # no record to merge.
            for request in result["finished_requests"]:
                outputs[request.request_id] = list(request.generated_tokens)
        return env, outputs

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True])
    @torch.inference_mode()
    def test_mtp_kv_cache_prefix_caching_matches_across_schedulers(self, enable_chunked_prefill):
        """Prefix caching (and optionally chunked prefill) under EP, async vs legacy.

        With BOTH features on, a request reaches the commit pass with `off > 0` for two
        different reasons: it resumed its own previous chunk, or it inherited a cached prefix
        produced by a DIFFERENT request. `take_chunk_boundary` tells them apart on request id
        AND recorded position, and only the first writes the straddling entry at `off-1` from
        the carried hidden. The second needs no write -- `_compute_prefix_match` drops the last
        matched block, so `off-1` is already correct in the inherited one. This combination is
        the only way to exercise that disambiguation end to end.

        The draft KV affects acceptance rate, never verified output, so the two scheduling
        modes must emit identical tokens -- and they derive `base_position` differently
        (async from the GPU pos-ids snapshot, legacy from post-rewind CPU state), which is
        exactly the divergence this compares.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        shared = dict(
            model_provider="hybrid",
            mtp_layer_pattern="*-",
            expert_model_parallel_size=2,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            enable_prefix_caching=True,
            # Required for a hybrid model to actually SKIP prefill on a cache hit. Without a
            # Mamba-state budget the context falls back to memory-only prefix caching, which
            # deduplicates blocks but recomputes every token, leaving the inherited-draft-KV
            # branch of `_mtp_commit_pass` unexercised.
            prefix_caching_mamba_gb=0.2,
            enable_chunked_prefill=enable_chunked_prefill,
            num_tokens_to_generate=4,
            max_sequence_length=768,
            context_block_size_tokens=256,
            # A budget below the prompt length is what forces the prompt to be chunked.
            context_max_tokens=384 if enable_chunked_prefill else 1024,
            context_max_requests=4,
            materialize_only_last_token_logits=False,
        )

        results = {}
        for mode in (AsyncScheduleMode.LEGACY, AsyncScheduleMode.ASYNC):
            env, outputs = self._run_shared_prompt_test(
                prompt_length=512, async_sched_mode=mode, **shared
            )
            self._assert_mtp_kv_cache_active(env)
            assert env.engine._prefill_tokens_skipped > 0, (
                "no prefix-cache hit occurred, so the inherited-draft-KV branch of "
                "_mtp_commit_pass never ran and this test is vacuous"
            )
            assert all(len(tokens) == 4 for tokens in outputs.values())
            results[mode] = outputs
            # Reset between scheduling modes with the same EP-safe ordering as teardown.
            self._release_ep_resources()
            Utils.destroy_model_parallel()

        assert results[AsyncScheduleMode.LEGACY] == results[AsyncScheduleMode.ASYNC], (
            "async and legacy scheduling disagree on verified output; the MTP draft KV must "
            "affect acceptance rate only"
        )

    # ---- Feature-invariance of the MTP draft-KV coverage ------------------- #
    #
    # Guiding invariant: chunked prefill and prefix caching are TRANSPARENT. The draft KV a
    # request ends up with must not depend on whether either feature is enabled.
    #
    # Values cannot be compared across configs -- different varlen packing changes GEMM and
    # attention reduction order, so the last bits legitimately differ. What must be identical
    # is WHICH positions get written, and that is exact.
    #
    # Coverage is observed in the KV memory itself: the MTP plane's keys are poisoned with a
    # sentinel before any request runs, and a committed position is covered iff its key is no
    # longer the sentinel. That holds whichever code path did the write -- the eager varlen
    # commit pass, the Triton draft-step metadata, or the CUDA-graphed commit pass -- and
    # covers graph replays, which no Python hook can observe.
    #
    # Write DESTINATIONS (needed for the shared-block and unallocated-column guards) are
    # recorded by wrapping every MTPMetadata method that builds MTP token write maps. A
    # destination that reached memory but was not recorded means a new write path bypasses
    # the recorder, which would silently weaken those guards, so that is asserted too.

    @staticmethod
    @contextlib.contextmanager
    def _record_mtp_kv_writes(context):
        """Record MTP draft-KV write destinations, and any that land in a SHARED block.

        Yields `(written, shared)`:
          * `written`: every (block, slot) the draft KV was written to, engine-wide. Keyed by
            block rather than by request, so an inherited block carries its producer's coverage.
          * `shared`: the subset whose block had `ref_count > 1` at write time -- i.e. another
            request was reading it. Writing draft KV there corrupts theirs, so this must always
            be empty. `_mtp_setup_prefill_step` redirects such writes to the dummy block via
            `write_token_maps(inherited_blocks=...)`, mirroring the main KV path's
            `overlap_start_token` span; this is the guard on that redirect.

        Every MTPMetadata method that builds MTP token write maps is wrapped: the eager
        `write_token_maps`, and the Triton `write_draft_step_metadata` (each draft depth) and
        `write_commit_step_metadata` (the CUDA-graphed commit pass). Each fills
        `gpu_view.token_to_block_idx` / `token_to_local_position_within_kv_block` with the
        forward's write destinations before the (possibly graphed) forward consumes them, so
        reading them right after the builder returns sees exactly what the forward writes.
        """
        meta = context.mtp_metadata
        alloc = context.kv_block_allocator
        written = set()
        shared = []
        # Per-block ref counts live on the allocator's prefix-cache state, which exists only
        # under prefix caching; without it no block is ever shared, so the shared-write check
        # is vacuous rather than skipped.
        ref_counts = alloc.pc_state.block_ref_counts if alloc.pc_state is not None else None

        def record(gpu_view, token_count):
            # Observe the OUTPUT, not the inputs: the builder decides the final destination
            # (including redirecting inherited, unused and padded rows to the dummy block), so
            # reading the map it produced keeps this in step with the implementation instead of
            # re-deriving it here.
            if not token_count:
                return
            dest = gpu_view.token_to_block_idx[:token_count].tolist()
            slots = gpu_view.token_to_local_position_within_kv_block[:token_count].tolist()
            # Dummy-block rows are deliberately discarded writes, not coverage.
            pairs = [(b, sl) for b, sl in zip(dest, slots) if b != meta.dummy_block_idx]
            written.update(pairs)
            if ref_counts is not None and pairs:
                refs = ref_counts[torch.tensor([b for b, _ in pairs], dtype=torch.long)]
                shared.extend((b, sl, r) for (b, sl), r in zip(pairs, refs.tolist()) if r > 1)

        # Builders a given tree does not have are skipped: the memory-based completeness check
        # still catches any write path the recorder misses.
        originals = {
            name: getattr(meta, name)
            for name in (
                "write_token_maps",
                "write_draft_step_metadata",
                "write_commit_step_metadata",
            )
            if hasattr(meta, name)
        }

        def write_token_maps(
            gpu_view, rows, positions, block_table, padded_token_count, inherited_blocks=None
        ):
            result = originals["write_token_maps"](
                gpu_view=gpu_view,
                rows=rows,
                positions=positions,
                block_table=block_table,
                padded_token_count=padded_token_count,
                inherited_blocks=inherited_blocks,
            )
            record(gpu_view, positions.numel())
            return result

        def write_draft_step_metadata(gpu_view):
            # One token per request slot; padding rows are sent to the dummy block.
            result = originals["write_draft_step_metadata"](gpu_view)
            record(gpu_view, meta.padded_count)
            return result

        def write_commit_step_metadata(gpu_view, accepted_counts, base_positions, num_slots):
            # `num_slots` rows per request slot; unused and padding rows go to the dummy block.
            result = originals["write_commit_step_metadata"](
                gpu_view, accepted_counts, base_positions, num_slots=num_slots
            )
            record(gpu_view, meta.padded_count * num_slots)
            return result

        wrappers = {
            "write_token_maps": write_token_maps,
            "write_draft_step_metadata": write_draft_step_metadata,
            "write_commit_step_metadata": write_commit_step_metadata,
        }
        wrappers = {name: wrapper for name, wrapper in wrappers.items() if name in originals}
        for name, wrapper in wrappers.items():
            setattr(meta, name, wrapper)
        try:
            yield written, shared
        finally:
            for name in wrappers:
                # Drop the instance attribute so the class method is visible again.
                delattr(meta, name)

    @staticmethod
    def _poison_mtp_kv(context):
        """Fill the MTP plane's keys with a sentinel; return the sentinel as a 0-d tensor.

        Only keys: newly acquired value pages are zeroed on allocation
        (`_initialize_mha_value_pages`), while key pages are left as they were, so an unwritten
        key slot keeps the sentinel until an MTP forward writes it. A written key matching the
        sentinel in every head and channel is not a realistic collision.
        """
        assert not context.cache_mla_latent, "sentinel check assumes a separate MHA key plane"
        keys = context.memory_buffer[0, context.mtp_kv_layer_slot]
        keys.fill_(-0.3125)  # Exactly representable in every float dtype the cache uses.
        return keys.flatten()[0].clone()

    @staticmethod
    def _unwritten_mtp_kv_positions(context, sentinel, row, committed_len):
        """MTP positions in `0 .. committed_len-2` whose key still holds the sentinel.

        Entry p pairs h_p with t_{p+1}, so it only becomes writable once position p+1 is itself
        committed -- hence the -1. Inherited positions count as covered: the producing request
        wrote the very block this one reads. Returns `(missing, written_pairs)`, the latter the
        (block, slot) of every covered position, for the recorder-completeness check.

        A block released and reacquired keeps its previous owner's keys, so a gap there is masked;
        within this test's two-request run that can only under-report, never false-alarm.
        """
        n = committed_len - 1
        if n <= 0:
            return [], []
        bs = context.block_size_tokens
        device = context.memory_buffer.device
        positions = torch.arange(n, device=device)
        blocks = context.request_to_kv_block_ids[row].to(device)[positions // bs].long()
        slots = positions % bs
        keys = context.memory_buffer[0, context.mtp_kv_layer_slot]
        # [n, heads, head_dim] -> [n]: still the sentinel in every element.
        untouched = (keys[blocks.clamp(min=0), slots] == sentinel).flatten(1).all(dim=1)
        unwritten = untouched | (blocks < 0)
        missing = positions[unwritten].tolist()
        covered = ~unwritten
        written_pairs = list(zip(blocks[covered].tolist(), slots[covered].tolist()))
        return missing, written_pairs

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("enable_prefix_caching", [False, True])
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True])
    @torch.inference_mode()
    def test_mtp_kv_coverage_is_feature_invariant(
        self, enable_chunked_prefill, enable_prefix_caching
    ):
        """Every committed MTP position must be written, in all four feature combinations.

        A gap is a real bug, not a tolerable cost: the draft attention then reads whatever was
        in that KV slot beforehand. It cannot corrupt verified output -- drafts are checked by
        the main model -- so it surfaces only as an unexplained acceptance-rate regression,
        which is exactly the kind of thing that needs a mechanical guard rather than review.

        The two features are checked together because the known gaps live at their interaction,
        not in either alone.
        """
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        skip_if_mamba_sequence_packing_not_available("hybrid")

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            model_provider="hybrid",
            # An attention (not recurrent) MTP head is what enables the draft KV cache.
            mtp_layer_pattern="*-",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            enable_prefix_caching=enable_prefix_caching,
            # Without a Mamba-state budget a hybrid model falls back to memory-only prefix
            # caching, which dedupes blocks but recomputes every token -- no real skip, so the
            # inherited-coverage path would go unexercised.
            prefix_caching_mamba_gb=0.2 if enable_prefix_caching else None,
            enable_chunked_prefill=enable_chunked_prefill,
            num_tokens_to_generate=4,
            max_sequence_length=768,
            # Geometry copied from test_mtp_kv_cache_prefix_caching_matches_across_schedulers:
            # Mamba state is cached only at coarse boundaries, so a small block size makes
            # `_find_mamba_match_count` return 0 and the hybrid branch zeroes the skip entirely.
            context_block_size_tokens=256,
            # A token budget below the prompt length is what forces chunking.
            context_max_tokens=384 if enable_chunked_prefill else 1024,
            context_max_requests=4,
            materialize_only_last_token_logits=False,
        )
        env = self._build_test_env(test_config)
        context = env.engine.context
        self._assert_mtp_kv_cache_active(env)

        prompt = torch.arange(512, dtype=torch.int64, device="cuda") % (test_config.vocab_size - 1)

        def add_request(request_id):
            env.engine.add_request(
                request_id=request_id,
                prompt=prompt.clone(),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=4, termination_id=-1, top_k=1, top_p=0.0
                ),
            )

        saw_chunking = False
        sentinel = self._poison_mtp_kv(context)
        with self._record_mtp_kv_writes(context) as (written, shared_writes):

            def step_and_check():
                """Step once, then assert coverage for every active request."""
                nonlocal saw_chunking
                env.engine.step_modern()
                saw_chunking |= context.chunked_prefill_request_id != -1
                for row in range(context.paused_request_count, context.total_request_count):
                    committed = int(context.request_kv_length_offsets[row].item())
                    missing, in_memory = self._unwritten_mtp_kv_positions(
                        context, sentinel, row, committed
                    )
                    assert not missing, (
                        f"MTP draft KV is unwritten at positions {missing[:8]} "
                        f"(of {committed} committed) for active row {row}; "
                        f"chunked_prefill={enable_chunked_prefill}, "
                        f"prefix_caching={enable_prefix_caching}"
                    )
                    unrecorded = [pair for pair in in_memory if pair not in written]
                    assert not unrecorded, (
                        f"MTP draft KV reached (block, slot) {unrecorded[:8]} for active row "
                        f"{row} through a path the destination recorder does not wrap; add its "
                        f"builder to _record_mtp_kv_writes so the shared-block guard sees it"
                    )

            add_request(0)
            # Sampled like every other step: request 0 does its chunking here, and with prefix
            # caching on request 1 inherits and never chunks, so this is the only observation.
            step_and_check()
            # An identical second prompt is what produces the prefix-cache hit.
            add_request(1)
            while env.engine.has_unfinished_requests():
                step_and_check()

        # Guard against the config silently not exercising the feature under test.
        if enable_prefix_caching:
            assert (
                env.engine._prefill_tokens_skipped > 0
            ), "no prefix-cache hit occurred, so the inherited-coverage path never ran"
        if enable_chunked_prefill:
            assert saw_chunking, "no request was ever chunked, so the seam path never ran"

        # No MTP write -- commit pass or draft loop -- may target an unallocated block table
        # column. `-1` is the table's empty fill, so it means the request reached past what the
        # main path allocated for it. The draft loop reaches beyond the committed range,
        # which the coverage check above does not reach, so check that tail separately.
        unallocated = sorted({(b, sl) for b, sl in written if b < 0})
        assert not unallocated, (
            f"MTP draft KV written to unallocated block column(s) {unallocated[:8]}; the draft "
            f"loop outran the main path's block pre-allocation. "
            f"chunked_prefill={enable_chunked_prefill}, prefix_caching={enable_prefix_caching}"
        )

        # No MTP draft-KV write may land in a block another request is reading. The main KV
        # path redirects such writes to the dummy block; if this fires, the MTP path needs the
        # same redirect in `_mtp_setup_prefill_step`.
        assert not shared_writes, (
            f"MTP draft KV written into {len(shared_writes)} slot(s) of ref-counted SHARED "
            f"blocks (first few, as (block, slot, ref_count)): {shared_writes[:8]}; "
            f"chunked_prefill={enable_chunked_prefill}, prefix_caching={enable_prefix_caching}"
        )

    @staticmethod
    def _draft_kv_at(context, row, position):
        """The MTP draft key/value this request reads at `position`, as a flat CPU tensor."""
        bs = context.block_size_tokens
        block = int(context.request_to_kv_block_ids[row][position // bs].item())
        assert block >= 0, f"row {row} has no block for position {position}"
        slot = context.mtp_kv_layer_slot
        # [2 (k/v), layer, block, slot_in_block, heads, head_dim]
        return context.memory_buffer[:, slot, block, position % bs].detach().float().cpu()

    @staticmethod
    def _branching_prompts(block_size, vocab_size):
        """Three prompts that require successor-token checks and a private suffix.

        A and B share block 0 exactly but diverge at the FIRST token of block 1, so B matches
        A's block 0 by hash. C repeats B. All three are two full blocks, so every block is
        complete and hashable. The caller also replays A itself as a fourth request, which
        SHOULD inherit.
        """
        shared = torch.arange(block_size, dtype=torch.int64) % (vocab_size - 1)
        tail_a = torch.full((block_size,), 11, dtype=torch.int64)
        tail_b = torch.full((block_size,), 22, dtype=torch.int64)
        prompt_a = torch.cat([shared, tail_a])
        prompt_b = torch.cat([shared, tail_b])
        return prompt_a, prompt_b, prompt_b.clone()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True])
    @torch.inference_mode()
    def test_branching_prefix_does_not_inherit_a_foreign_lookahead_entry(
        self, enable_chunked_prefill
    ):
        """A block's final draft entry is only reusable by a consumer with the same next token.

        Dropping only the LAST matched block, while registering private descendants, used to
        permit this incorrect inheritance across branching prompts:

          A = [shared | tail_a]  registers A0, A1.
          B = [shared | tail_b]  matches [A0]; the back-off drops it, so B recomputes block 0
                                 privately and registers B1 (whose parent hash is A0's).
          C = B                  matches [A0, B1]; the back-off drops only B1, so C INHERITS
                                 A0 -- whose final draft slot paired A's tail token, not B's.

        Prefix caching may not change the draft KV, so running the same three prompts with it
        disabled is an exact oracle. Only the block-0 boundary position is compared: that is
        the one entry whose value depends on a token outside its own block.

        Chunked prefill is parametrized because a continuation chunk matches from
        `already_allocated_blocks` rather than block 0, so the comparison must convert its
        offset into the match back into an absolute block index before indexing the prompt.
        """
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        skip_if_mamba_sequence_packing_not_available("hybrid")

        block_size = 256
        # Every earlier request must still be generating when the last one arrives: a finished
        # request's blocks are released, recycled and deregistered, leaving nothing to match.
        # Chunked prefill spends several steps per arrival, so it needs the longer budget.
        tokens_to_generate = 24 if enable_chunked_prefill else 4

        def run(enable_prefix_caching):
            test_config = DynamicEngineTestConfig(
                num_requests=0,
                model_provider="hybrid",
                mtp_layer_pattern="*-",
                num_speculative_tokens=2,
                mtp_use_repeated_layer=True,
                enable_prefix_caching=enable_prefix_caching,
                prefix_caching_mamba_gb=0.2 if enable_prefix_caching else None,
                enable_chunked_prefill=enable_chunked_prefill,
                num_tokens_to_generate=tokens_to_generate,
                max_sequence_length=1024,
                context_block_size_tokens=block_size,
                # A token budget below the 2-block prompt is what forces chunking.
                context_max_tokens=384 if enable_chunked_prefill else 1024,
                context_max_requests=4,
                materialize_only_last_token_logits=False,
            )
            env = self._build_test_env(test_config)
            context = env.engine.context
            self._assert_mtp_kv_cache_active(env)
            prompts = self._branching_prompts(block_size, test_config.vocab_size)

            # Diagnostics: every prefix-match decision, so a vacuous run says which invariant
            # broke (nothing registered / nothing matched / match truncated / skip zeroed)
            # instead of only that no hit occurred.
            trace = []
            _orig_match = context._compute_prefix_match

            def _traced_match(req, *args, **kwargs):
                # Force the Mamba count to be recorded: on a hybrid model it, not the KV match,
                # decides the skip, so a trace without it cannot tell "matched nothing" from
                # "matched but the Mamba state was not cached".
                kwargs["record_mamba_match"] = True
                m = _orig_match(req, *args, **kwargs)
                trace.append(
                    f"req={req.request_id} finished={req.finished_chunk_token_count} "
                    f"chunk={args[0] if args else kwargs.get('prefill_chunk_length')} "
                    f"matched={len(m.matched_block_ids)} backed_off={m.backed_off_blocks} "
                    f"skip={m.prefix_skip_tokens} "
                    f"mamba={getattr(req, '_mamba_num_matched_blocks', 'n/a')} "
                    # The registry is filled only when prefix caching is on; the oracle run
                    # registers nothing.
                    f"registry={len(context.prefix_cache_registry.kv_hash_to_block_id)}"
                )
                return m

            context._compute_prefix_match = _traced_match

            def add(request_id, prompt):
                env.engine.add_request(
                    request_id=request_id,
                    prompt=prompt.to("cuda"),
                    sampling_params=SamplingParams(
                        num_tokens_to_generate=tokens_to_generate,
                        termination_id=-1,
                        top_k=1,
                        top_p=0.0,
                    ),
                )

            boundary = None
            saw_chunking = False

            def step():
                nonlocal saw_chunking
                env.engine.step_modern()
                saw_chunking |= context.chunked_prefill_request_id != -1

            def sample_c():
                """Record C's block-0 boundary entry while its row is live."""
                nonlocal boundary
                for r in range(context.paused_request_count, context.total_request_count):
                    if int(context.request_ids[r].item()) != 2:
                        continue
                    # Only once C has prefilled past the boundary is the entry meaningful.
                    if int(context.request_kv_length_offsets[r].item()) > block_size:
                        boundary = self._draft_kv_at(context, r, block_size - 1)

            # Requests must overlap: a drained request's blocks are free, so the pool hands
            # them to the next request and deregisters them, and no match ever happens. One
            # step between arrivals is enough for the previous request to prefill and register.
            def settle():
                """Step until the newest request has finished prefilling.

                One step is enough only when a prompt prefills in a single forward. Under
                chunked prefill it does not, and the engine tracks a single in-flight chunked
                request, so the next arrival must wait for the current one to register its
                blocks or it matches against nothing. The requests stay alive either way --
                they still have tokens to generate -- which is what keeps their blocks
                ref-counted and registered for the following match.
                """
                step()
                for _ in range(16):
                    if context.chunked_prefill_request_id == -1:
                        return
                    step()
                raise AssertionError("prefill never settled; the chunk budget is too small")

            add(0, prompts[0])
            settle()
            add(1, prompts[1])
            settle()
            add(2, prompts[2])
            settle()
            sample_c()
            # D repeats A exactly, so A's recorded lookahead token agrees with D's and the
            # match survives truncation. Without it the run would legitimately skip nothing
            # (C must not inherit), and the non-vacuity guard could not tell a working cache
            # from a dead one.
            add(3, prompts[0])
            while env.engine.has_unfinished_requests():
                step()
                sample_c()
            assert boundary is not None, "request C never held a live row past the boundary"
            return boundary, env, saw_chunking, trace

        with_caching, env_on, saw_chunking, trace = run(enable_prefix_caching=True)
        without_caching, _, _, _ = run(enable_prefix_caching=False)

        if enable_chunked_prefill:
            assert saw_chunking, "no request was ever chunked, so continuation matches never ran"

        # D's hit proves the truncation did not simply disable the cache; C's oracle below
        # proves it fired where it had to.
        assert env_on.engine._prefill_tokens_skipped > 0, (
            "no prefix-cache hit occurred at all, so the truncation has disabled prefix "
            "caching. Prefix-match trace:\n  " + "\n  ".join(trace)
        )

        # An inherited foreign entry differs by an embedded token, not by reduction order, so
        # the gap is large. The tolerance only absorbs genuine FP noise between the two runs.
        max_diff = (with_caching - without_caching).abs().max().item()
        assert max_diff < 1e-2, (
            f"C's draft KV at the block-0 boundary differs by {max_diff:.4f} between "
            f"prefix-caching on and off; it inherited a final draft slot computed against "
            f"another request's next token."
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_mtp_kv_never_writes_into_an_inherited_block(self):
        """Memory-only hybrid prefix caching: blocks ARE shared but NO tokens are skipped.

        Without a Mamba-state budget, `_compute_prefix_match` leaves `prefix_skip_tokens = 0`
        while still matching blocks, so `effective_kv_offset` stays at 0 and the request
        recomputes tokens that live inside blocks it inherited. That is the widest possible
        overlap between "blocks I share" and "positions I write".

        Both the main KV path and the MTP commit pass must redirect these writes to the
        dummy block. MTP builds a separate write map, so its inherited-block guard needs its
        own coverage.

        `test_mtp_kv_coverage_is_feature_invariant` cannot reach this: it sets a Mamba budget,
        which makes the skip cover the matched blocks and leaves the overlap empty.
        """
        from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig

        skip_if_mamba_sequence_packing_not_available("hybrid")

        test_config = DynamicEngineTestConfig(
            num_requests=0,
            model_provider="hybrid",
            mtp_layer_pattern="*-",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            enable_prefix_caching=True,
            # Deliberately omitted: no Mamba-state budget means memory-only prefix caching,
            # which dedupes blocks but recomputes every token. That is the whole point here.
            prefix_caching_mamba_gb=None,
            enable_chunked_prefill=False,
            num_tokens_to_generate=4,
            max_sequence_length=768,
            context_block_size_tokens=256,
            context_max_tokens=1024,
            context_max_requests=4,
            materialize_only_last_token_logits=False,
        )
        env = self._build_test_env(test_config)
        context = env.engine.context
        self._assert_mtp_kv_cache_active(env)

        prompt = torch.arange(512, dtype=torch.int64, device="cuda") % (test_config.vocab_size - 1)

        def add_request(request_id):
            env.engine.add_request(
                request_id=request_id,
                prompt=prompt.clone(),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=4, termination_id=-1, top_k=1, top_p=0.0
                ),
            )

        # Ground truth for "blocks were shared": a live block with ref_count > 1. Sampled each
        # step rather than read off a counter, so the guard cannot be fooled by counter
        # semantics I have already misread once.
        max_ref_seen = 0

        def step_and_sample():
            nonlocal max_ref_seen
            env.engine.step_modern()
            max_ref_seen = max(
                max_ref_seen, int(context.kv_block_allocator.pc_state.block_ref_counts.max())
            )

        with self._record_mtp_kv_writes(context) as (_written, shared_writes):
            add_request(0)
            step_and_sample()
            # An identical prompt inherits request 0's blocks without skipping any tokens.
            add_request(1)
            while env.engine.has_unfinished_requests():
                step_and_sample()

        # Non-vacuity: blocks must have been shared, and nothing skipped. Together these are
        # exactly the condition that makes the main path's redirect span non-empty.
        assert max_ref_seen > 1, (
            f"no block was ever shared (max ref_count seen = {max_ref_seen}), so the overlap is "
            f"empty and this test is vacuous. Diagnostics: "
            f"prefix_cache_hits={context.prefix_cache_hits}, "
            f"blocks_matched={context.prefix_cache_blocks_matched}, "
            f"tokens_skipped={env.engine._prefill_tokens_skipped}, "
            f"enable_prefix_caching={context.enable_prefix_caching}, "
            f"has_mamba_slot_allocator={context.mamba_slot_allocator is not None}"
        )
        assert env.engine._prefill_tokens_skipped == 0, (
            "tokens were skipped, so this is not memory-only mode and the overlap may be empty; "
            "check that prefix_caching_mamba_gb is really unset"
        )

        assert not shared_writes, (
            f"MTP draft KV written into {len(shared_writes)} slot(s) of ref-counted SHARED "
            f"blocks (first few, as (block, slot, ref_count)): {shared_writes[:8]}. The "
            f"`inherited_blocks` redirect in `_mtp_setup_prefill_step` should have sent these to "
            f"the dummy block -- check `mtp_metadata.request_matched_prefix_blocks` for these rows."
        )

    # ---- MTP draft-KV cache on inference-optimized layers ------------------ #
    #
    # The inference-optimized transformer is a different attention implementation (NVLS
    # symmetric-memory linears, RMSNorm, no bias, flash attention) from the local spec the
    # tests above use. The MTP draft KV is appended and read back through that same attention
    # path, so it needs its own coverage.
    #
    # TP > 1 requires sequence parallelism. Dense cases below cover TP=1 and TP=2/SP;
    # the subsequent EP matrix covers the NCCL and NVLS dispatchers.

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("num_cuda_graphs", [None, 4], ids=["eager", "cuda_graphs"])
    @torch.inference_mode()
    def test_mtp_kv_cache_inference_optimized(self, num_cuda_graphs):
        """MTP draft KV cache on the inference-optimized transformer (TP=1, dense)."""
        Utils.initialize_distributed()

        skip_if_mamba_sequence_packing_not_available("hybrid")

        env = self._run_test(
            model_provider="hybrid",
            # An attention (not recurrent) MTP head is what enables the draft KV cache.
            mtp_layer_pattern="*-",
            transformer_impl="inference_optimized",
            tensor_model_parallel_size=1,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=16,
            num_tokens_to_generate=6,
            num_gap_steps=1,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_mtp_kv_cache_inference_optimized_sequence_parallel(self):
        """Same, with TP=2 + SP: the commit pass pads to a TP multiple and scatters."""
        Utils.initialize_distributed()
        if torch.distributed.get_world_size() < 2:
            pytest.skip("Test requires at least 2 GPUs")

        skip_if_mamba_sequence_packing_not_available("hybrid")

        env = self._run_test(
            model_provider="hybrid",
            # An attention (not recurrent) MTP head is what enables the draft KV cache.
            mtp_layer_pattern="*-",
            transformer_impl="inference_optimized",
            tensor_model_parallel_size=2,
            # The inference-optimized transformer requires SP when tp_size > 1.
            sequence_parallel=True,
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=16,
            num_tokens_to_generate=6,
            num_gap_steps=1,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"

    # ---- Inference-optimized MoE + expert parallelism + CUDA graphs -------- #
    #
    # `test_parallel_inference` skips inference_optimized whenever ep_size > 1 ("MoE models are
    # not supported"), but transformer_config validation actually PERMITS the combination --
    # it just imposes requirements the harness never set. For EP (not expert TP) they are:
    #
    #   expert_tensor_parallel_size == 1   -- already passed by _build_test_env
    #   moe_expert_capacity_factor is None -- dropless; the default
    #   moe_router_padding_for_quantization is False -- the default
    #   moe_router_dtype == "fp32"         -- NOT the default; supplied below
    #   gated_linear_unit implies a torch/vllm grouped-GEMM backend -- GLU is off by default
    #
    # The dispatcher choice decides how much CUDA-graph coverage is even reachable:
    # DynamicInferenceContext force-disables NON-decode graphs for the nccl and training EP
    # dispatchers ("We only allow non-decode cuda graphs for the nvls dispatcher"). So nccl
    # exercises decode graphs only, and nvls is the one that also captures prefill/mixed
    # graphs. Both are covered, and the test asserts which regime it actually got rather than
    # trusting the config -- otherwise a silently-downgraded run would look like a pass.

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("dispatcher", ["nccl", "nvls"])
    @pytest.mark.parametrize("num_cuda_graphs", [None, 4], ids=["eager", "cuda_graphs"])
    @torch.inference_mode()
    def test_mtp_kv_cache_inference_optimized_expert_parallel(self, num_cuda_graphs, dispatcher):
        """Inference-optimized MoE layers with EP=2, across both EP dispatchers.

        This is the combination the MTP KV cache is most exposed in: the MTP head's MLP is a
        MoE layer, so every draft forward carries an EP all-to-all, and the commit pass has to
        repoint the NVLS routing mask at its own token count
        (`NVLSAllGatherVDispatcher.modify_real_token_count_for_mtp`).
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        env = self._run_test(
            model_provider="hybrid",
            transformer_impl="inference_optimized",
            # An attention (not recurrent) MTP head is what enables the draft KV cache; its
            # MLP becomes a MoE layer, which is what puts EP on the MTP forward path.
            mtp_layer_pattern="*-",
            expert_model_parallel_size=2,
            # EP, explicitly not expert tensor parallelism (which inference_optimized rejects).
            inference_moe_token_dispatcher_type=dispatcher,
            moe_router_dtype="fp32",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            num_requests=4,
            min_prompt_length=8,
            max_prompt_length=16,
            num_tokens_to_generate=6,
            num_gap_steps=1,
            num_cuda_graphs=num_cuda_graphs,
            force_build_cuda_graphs=num_cuda_graphs is not None,
            # Keep every EP rank on the same step count -- see the note in
            # `test_mtp_kv_cache_expert_parallel`.
            offset_sampling_seed_by_dp_rank=False,
            context_max_requests=8,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        context = env.engine.context

        # Assert the graph regime we actually ran in, so a silent downgrade is not a pass.
        if num_cuda_graphs is None:
            # `use_cuda_graphs_for_non_decode_steps` records whether non-decode graphs are
            # PERMITTED (config flag minus the nccl/training-dispatcher force-disable), not
            # whether any graph was built -- so it stays True for the nvls dispatcher even
            # here. Assert on the graphs themselves instead.
            assert not context.cuda_graph_batch_dimensions_list, (
                "expected no CUDA graphs to be captured with num_cuda_graphs=None, got "
                f"{len(context.cuda_graph_batch_dimensions_list)}"
            )
        elif dispatcher == "nvls":
            assert (
                context.use_cuda_graphs_for_non_decode_steps
            ), "expected full (decode + non-decode) graph coverage with the nvls dispatcher"
        else:
            assert (
                not context.use_cuda_graphs_for_non_decode_steps
            ), "nccl EP dispatcher is expected to force-disable non-decode graphs"

        for request in env.requests:
            assert (
                request.status == Status.COMPLETED
            ), f"Request {request.request_id}: status={request.status}"

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True])
    @torch.inference_mode()
    def test_mtp_kv_cache_inference_optimized_ep_prefix_caching(self, enable_chunked_prefill):
        """Prefix caching (+ optional chunked prefill) on inference-optimized MoE with EP.

        The richest configuration: inherited draft KV, NVLS EP dispatch (so non-decode CUDA
        graphs are captured too), and MoE all-to-alls on every MTP draft forward.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("Test requires at least 2 GPUs")

        env, outputs = self._run_shared_prompt_test(
            prompt_length=512,
            model_provider="hybrid",
            transformer_impl="inference_optimized",
            mtp_layer_pattern="*-",
            expert_model_parallel_size=2,
            inference_moe_token_dispatcher_type="nvls",
            moe_router_dtype="fp32",
            num_speculative_tokens=2,
            mtp_use_repeated_layer=True,
            enable_prefix_caching=True,
            # Hybrid models need a Mamba-state budget before prefix caching skips any prefill
            # -- see the note in `test_mtp_kv_cache_prefix_caching_matches_across_schedulers`.
            prefix_caching_mamba_gb=0.2,
            enable_chunked_prefill=enable_chunked_prefill,
            async_sched_mode=AsyncScheduleMode.ASYNC,
            num_tokens_to_generate=4,
            max_sequence_length=768,
            context_block_size_tokens=256,
            context_max_tokens=384 if enable_chunked_prefill else 1024,
            context_max_requests=4,
            num_cuda_graphs=4,
            force_build_cuda_graphs=True,
            materialize_only_last_token_logits=False,
        )

        self._assert_mtp_kv_cache_active(env)
        assert env.engine._prefill_tokens_skipped > 0, "no prefix-cache hit occurred"
        assert all(len(tokens) == 4 for tokens in outputs.values())


CHUNKED_CG_BLOCK_SIZE = 256
CHUNKED_CG_VOCAB_SIZE = 10000
CHUNKED_CG_MAX_SEQ_LEN = 2048


@pytest.mark.internal
@pytest.mark.skipif(not is_fa_min_version("2.7.3"), reason="need flash attn")
class TestChunkedPrefillCudaGraphs:
    """Verify chunked prefill against an unchunked baseline, eagerly and under CUDA graphs.

    Each test runs an unchunked baseline engine and compares a chunked engine's output against it.
    """

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        reset_rounder()
        Utils.destroy_model_parallel()

    def _create_model(
        self,
        model_provider,
        num_cuda_graphs,
        ssm_mixer="mamba",
        hidden_size=32,
        num_query_groups=None,
        flash_attention_version=2,
        init_method_std=0.02,
    ):
        """Create a GPT or hybrid model with optional CUDA graph support.

        `ssm_mixer` selects the hybrid stack's linear-attention mixer ("mamba"
        or "gdp"); it is ignored for GPT. `hidden_size`, `num_query_groups`,
        and `init_method_std` apply to GPT only. `flash_attention_version`
        applies to both model types.
        """
        cuda_graph_impl = "local" if num_cuda_graphs else "none"

        if model_provider == "gpt":
            config = TransformerConfig(
                params_dtype=torch.bfloat16,
                num_layers=4,
                hidden_size=hidden_size,
                num_attention_heads=4,
                num_query_groups=num_query_groups,
                flash_attention_version=flash_attention_version,
                init_method_std=init_method_std,
                use_cpu_initialization=True,
                cuda_graph_impl=cuda_graph_impl,
                inference_rng_tracker=True,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                pipeline_dtype=torch.bfloat16,
                add_bias_linear=True,
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_local_spec(),
                vocab_size=CHUNKED_CG_VOCAB_SIZE,
                max_sequence_length=CHUNKED_CG_MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=parallel_state.is_pipeline_first_stage(),
                post_process=parallel_state.is_pipeline_last_stage(),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
        elif model_provider == "hybrid":
            config = TransformerConfig(
                params_dtype=torch.bfloat16,
                flash_attention_version=flash_attention_version,
                num_layers=3,
                hidden_size=256,
                **hybrid_mixer_kwargs(ssm_mixer),
                num_attention_heads=16,
                use_cpu_initialization=True,
                cuda_graph_impl=cuda_graph_impl,
                inference_rng_tracker=True,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                pipeline_dtype=torch.bfloat16,
                add_bias_linear=True,
                is_hybrid_model=True,
            )
            model = HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec_for(ssm_mixer),
                vocab_size=CHUNKED_CG_VOCAB_SIZE,
                max_sequence_length=CHUNKED_CG_MAX_SEQ_LEN,
                parallel_output=True,
                hybrid_layer_pattern="M*-",
                pre_process=parallel_state.is_pipeline_first_stage(),
                post_process=parallel_state.is_pipeline_last_stage(),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
        else:
            raise ValueError(f"Invalid model_provider {model_provider}")

        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_engine(
        self,
        model,
        enable_chunked_prefill,
        num_cuda_graphs,
        context_max_tokens,
        enable_prefix_caching=False,
    ):
        """Build an engine with the given chunked prefill / CUDA graph config."""
        set_rounder(4)
        # FP32 recurrent state. Chunked prefill hands a request's recurrence
        # through the state cache at every chunk boundary, while the baseline
        # keeps it in the kernel's FP32 accumulator from start to finish. With a
        # BF16 cache that round trip rounds the boundary value, and the two runs
        # genuinely diverge -- the same reason batch-invariant mode forces FP32
        # (see MambaInferenceStateConfig.from_model). Pinning FP32 here makes the
        # comparison test the state plumbing rather than cache precision.
        mamba_config = MambaInferenceStateConfig.from_model(model, ssm_states_dtype=torch.float32)

        inference_config_kwargs = dict(
            max_sequence_length=CHUNKED_CG_MAX_SEQ_LEN,
            buffer_size_gb=0.5,
            block_size_tokens=CHUNKED_CG_BLOCK_SIZE,
            materialize_only_last_token_logits=False,
            unified_memory_level=0,
            num_cuda_graphs=num_cuda_graphs,
            use_cuda_graphs_for_non_decode_steps=True,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_prefix_caching=enable_prefix_caching,
            max_tokens=context_max_tokens,
            max_requests=128,
            sampling_backend='torch',
        )
        if mamba_config is not None:
            inference_config_kwargs.update(mamba_inference_state_config=mamba_config)
        context = DynamicInferenceContext(
            model_config=model.config, inference_config=InferenceConfig(**inference_config_kwargs)
        )
        wrapper = GPTInferenceWrapper(model, context)
        wrapper.model_is_pipeline_parallel = not (
            parallel_state.is_pipeline_first_stage() and parallel_state.is_pipeline_last_stage()
        )
        controller = TextGenerationController(
            inference_wrapped_model=wrapper,
            tokenizer=types.SimpleNamespace(
                vocab_size=CHUNKED_CG_VOCAB_SIZE, detokenize=lambda tokens: "tokenized_prompt"
            ),
        )
        delete_cuda_graphs()
        return DynamicInferenceEngine(controller, context)

    def _run_to_completion(
        self,
        engine,
        prompts,
        num_tokens_to_generate,
        conv_snapshots=None,
        generated_log_probs=None,
        enable_prefix_caching=False,
        ssm_snapshots=None,
        sampled_logits=None,
    ):
        """Add all prompts and run to completion, returning {req_id: generated_tokens}.

        `conv_snapshots` and `ssm_snapshots`, if given, are appended one clone of
        request 0's conv / SSM state per step, so a caller can inspect the state at
        a chosen step instead of only the generated tokens. `generated_log_probs`,
        if given, is filled with {req_id: log probs of the generated tokens}.

        `sampled_logits`, if given, maps each request id to the logit rows the
        controller sampled from, one per step the request was active in. The
        last `num_tokens_to_generate` rows produced its generated tokens.
        """
        if sampled_logits is not None:
            controller = engine.controller
            sample = controller._dynamic_step_sample_logits

            def recording_sample(*args, **kwargs):
                context = controller.inference_wrapped_model.inference_context
                start, end = context.paused_request_count, context.total_request_count
                logits = controller._all_logits_cuda.squeeze(0)
                if not context.config.materialize_only_last_token_logits:
                    last_token_idxs = context.gpu_view.active_request_last_token_idxs[: end - start]
                    logits = logits[last_token_idxs.long().to(logits.device)]
                rows = logits[: end - start].float().cpu()
                for request_id, row in zip(context.request_ids[start:end].tolist(), rows):
                    sampled_logits.setdefault(request_id, []).append(row)
                sample(*args, **kwargs)

            controller._dynamic_step_sample_logits = recording_sample

        for i, prompt in enumerate(prompts):
            request = DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens_to_generate,
                    termination_id=-1,
                    top_k=1,
                    return_log_probs=generated_log_probs is not None,
                    skip_prompt_log_probs=generated_log_probs is not None,
                ),
                block_size_tokens=CHUNKED_CG_BLOCK_SIZE,
                enable_prefix_caching=enable_prefix_caching,
            )
            engine._add_request(request)

        finished = {}
        step_count = 0
        # The slot index is read once and reused: by the final step the request
        # has finished and its entry may already be cleared, but the cache row
        # itself is only overwritten when a later request is allocated into it.
        mamba_idx = None
        while engine.has_unfinished_requests():
            result = engine.step_modern()
            step_count += 1
            if conv_snapshots is not None or ssm_snapshots is not None:
                if mamba_idx is None:
                    mamba_idx = engine.context.mamba_metadata.request_to_mamba_state_idx[0].item()
                    assert mamba_idx >= 0, "request 0 has no mamba slot after its first step"
                if conv_snapshots is not None:
                    conv_snapshots.append(engine.context.mamba_conv_states[:, mamba_idx].clone())
                if ssm_snapshots is not None:
                    ssm_snapshots.append(engine.context.mamba_ssm_states[:, mamba_idx].clone())
            for request in result["finished_requests"]:
                finished[request.request_id] = list(request.generated_tokens)
                if generated_log_probs is not None:
                    generated_log_probs[request.request_id] = list(request.generated_log_probs)

        return finished, step_count

    @staticmethod
    def _assert_tokens_match_up_to_ties(
        label, baseline_tokens, baseline_logits, test_tokens, test_logits
    ):
        """Assert two greedy generations agree, allowing a swap of tied tokens.

        Eager and CUDA-graph runs round differently, by about one BF16 ulp per
        logit. These small random models have nearly flat logits, so some steps
        have a top-2 gap of one ulp or zero, and the two runs can pick different
        tokens there. A divergence passes only if each run's logits put the
        other run's token within two ulps of its own. Later tokens condition on
        different prefixes, so the comparison stops at the first divergence.
        """
        assert len(baseline_tokens) == len(test_tokens), (
            f"{label}: baseline generated {len(baseline_tokens)} tokens, "
            f"test generated {len(test_tokens)}"
        )
        num_tokens = len(baseline_tokens)
        rows = {"baseline": baseline_logits[-num_tokens:], "test": test_logits[-num_tokens:]}
        for step, (baseline_token, test_token) in enumerate(zip(baseline_tokens, test_tokens)):
            if baseline_token == test_token:
                continue
            for name, chosen, other in (
                ("baseline", baseline_token, test_token),
                ("test", test_token, baseline_token),
            ):
                row = rows[name][step]
                gap = (row[chosen] - row[other]).item()
                # The logits are BF16 values, so step two representable BF16 values up.
                upper = row[other].to(torch.bfloat16)
                for _ in range(2):
                    upper = torch.nextafter(upper, torch.full_like(upper, float("inf")))
                tolerance = (upper.float() - row[other].float()).item()
                assert gap <= tolerance, (
                    f"{label}: diverged at step {step} beyond a tie; {name} logit of its "
                    f"token {chosen} exceeds token {other} by {gap:.5f} > {tolerance:.5f}; "
                    f"baseline {baseline_tokens} != test {test_tokens}"
                )
            return

    # Each case lists the baseline row and the test row; the baseline picks token 0
    # and the test picks token 1. Gaps count representable BF16 steps.
    @pytest.mark.parametrize(
        "baseline_row,test_row,should_pass",
        [
            ([1.75, 1.75], [1.75, 1.75], True),
            ([1.734375, 1.7265625], [1.7265625, 1.734375], True),
            ([1.7421875, 1.7265625], [1.7265625, 1.7421875], True),
            ([1.75, 1.7265625], [1.7265625, 1.75], False),
            ([1.734375, 1.7265625], [1.7265625, 1.75], False),
            ([-1.7265625, -1.7421875], [-1.7421875, -1.7265625], True),
            ([-1.7265625, -1.75], [-1.75, -1.7265625], False),
            ([2.015625, 1.9921875], [1.9921875, 2.015625], True),
        ],
        ids=[
            "zero_steps",
            "one_step",
            "two_steps",
            "three_steps",
            "three_steps_in_test_only",
            "negative_two_steps",
            "negative_three_steps",
            "binade_crossing_two_steps",
        ],
    )
    def test_tie_tolerance_counts_bf16_steps(self, baseline_row, test_row, should_pass):
        """Ties pass within two representable BF16 steps and fail beyond them."""
        baseline_logits = [torch.tensor(baseline_row, dtype=torch.bfloat16).float()]
        test_logits = [torch.tensor(test_row, dtype=torch.bfloat16).float()]
        arguments = ("tie", [0], baseline_logits, [1], test_logits)
        if should_pass:
            self._assert_tokens_match_up_to_ties(*arguments)
        else:
            with pytest.raises(AssertionError, match="beyond a tie"):
                self._assert_tokens_match_up_to_ties(*arguments)

    # Paired rather than crossed: the mixer only means something for a hybrid
    # stack, so a gpt x gdp cell would just re-run the GPT case.
    @pytest.mark.parametrize(
        "model_provider,ssm_mixer",
        [("gpt", None), ("hybrid", "mamba"), ("hybrid", "gdp")],
        ids=["gpt", "mamba", "gdp"],
    )
    @pytest.mark.parametrize(
        "chunked_prefill,num_cuda_graphs",
        [(False, None), (True, None), (True, 2)],
        ids=["unchunked_eager", "chunked_eager", "chunked_cuda_graphs"],
    )
    @torch.inference_mode()
    def test_chunked_prefill_cuda_graphs(
        self, model_provider, ssm_mixer, chunked_prefill, num_cuda_graphs
    ):
        """Verify generated tokens match across chunked-prefill configs, per CUDA-graph mode."""
        skip_if_mamba_sequence_packing_not_available(model_provider, ssm_mixer or "mamba")

        clear_nvte_env_vars()

        # One model per engine: CUDA-graph runners live on the model's layers,
        # and a second graphed engine on the same model would be handed the first engine's runners.
        # Reseeding before each build gives both models identical weights.
        def build_model():
            random.seed(123)
            torch.manual_seed(123)
            model_parallel_cuda_manual_seed(
                seed=123,
                inference_rng_tracker=True,
                use_cudagraphable_rng=False,
                force_reset_rng=True,
            )
            return self._create_model(model_provider, num_cuda_graphs=2, ssm_mixer=ssm_mixer)

        baseline_model = build_model()
        test_model = build_model()
        for (name, p), (_, q) in zip(
            baseline_model.named_parameters(), test_model.named_parameters()
        ):
            assert torch.equal(p, q), f"reseeded rebuild differs at {name}"

        # 3 prompts of 512 tokens each, disjoint token ranges (no prefix sharing).
        device = torch.cuda.current_device()
        prompts = [
            torch.arange(i * 600, i * 600 + 512, dtype=torch.int64, device=device) for i in range(3)
        ]
        num_tokens_to_generate = 8

        # Token budget: 768 forces chunking when chunked_prefill=True
        # (only ~1.5 of the 512-token prompts fit per step).
        context_max_tokens = 768 if chunked_prefill else None

        # Baseline: no chunked prefill, same CG config (CG padding can flip fp32 near-tie argmax).
        baseline_engine = self._build_engine(
            baseline_model,
            enable_chunked_prefill=False,
            num_cuda_graphs=num_cuda_graphs,
            context_max_tokens=None,
        )
        baseline_logits = {}
        baseline_outputs, baseline_steps = self._run_to_completion(
            baseline_engine, prompts, num_tokens_to_generate, sampled_logits=baseline_logits
        )

        # Test config.
        test_engine = self._build_engine(
            test_model,
            enable_chunked_prefill=chunked_prefill,
            num_cuda_graphs=num_cuda_graphs,
            context_max_tokens=context_max_tokens,
        )
        test_logits = {}
        test_outputs, test_steps = self._run_to_completion(
            test_engine, prompts, num_tokens_to_generate, sampled_logits=test_logits
        )

        # Correctness: generated tokens must match baseline, up to swaps of tied tokens.
        for req_id in range(3):
            self._assert_tokens_match_up_to_ties(
                f"req {req_id} (chunked_prefill={chunked_prefill}, "
                f"num_cuda_graphs={num_cuda_graphs})",
                baseline_outputs[req_id],
                baseline_logits[req_id],
                test_outputs[req_id],
                test_logits[req_id],
            )

        # When chunked prefill is enabled with a constrained token budget, the engine
        # needs more scheduling steps than the non-chunked baseline.
        if chunked_prefill:
            assert test_steps > baseline_steps, (
                f"chunked prefill should need more steps than baseline "
                f"({test_steps} <= {baseline_steps})"
            )

    # d_conv is 4 for both mixers, so a final chunk of 1, 2 or 3 tokens is shorter
    # than the conv window. Deriving the conv state from that slice alone
    # zero-fills the columns that predate it, and the first decode step then
    # convolves against zeros instead of the previous chunk's tail.
    @pytest.mark.internal
    @pytest.mark.parametrize("ssm_mixer", ["mamba", "gdp"])
    @pytest.mark.parametrize("final_chunk_len", [1, 2, 3])
    @pytest.mark.parametrize("num_cuda_graphs", [None, 2])
    @torch.inference_mode()
    def test_short_final_prefill_chunk_carries_conv_state(
        self, ssm_mixer, final_chunk_len, num_cuda_graphs
    ):
        """A final prefill chunk shorter than d_conv must still match the baseline.

        Regression test for the conv-state carry: without
        `causal_conv1d_varlen_carry_states` the saved state loses its leading
        columns here and the generated tokens diverge from the unchunked run.

        Run under capture as well as eagerly. The kernel reads each slice length
        from `cu_seqlens` on the device, so a single captured graph serves both a
        full-length chunk and the short final one: the per-column choice has to
        come out right on replay, from lengths the capture never saw.
        """
        skip_if_mamba_sequence_packing_not_available("hybrid", ssm_mixer)

        clear_nvte_env_vars()

        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )

        # Built with CUDA graph support so the same model serves both the eager
        # baseline and the captured test engine.
        model = self._create_model("hybrid", num_cuda_graphs=2, ssm_mixer=ssm_mixer)

        # Budget the prompt so the last chunk is exactly `final_chunk_len` tokens.
        # Prefix caching is off, so no block-alignment snapping shifts the split.
        context_max_tokens = 128
        prompt_len = 2 * context_max_tokens + final_chunk_len
        device = torch.cuda.current_device()
        prompts = [torch.arange(prompt_len, dtype=torch.int64, device=device)]
        num_tokens_to_generate = 8

        baseline_snapshots = []
        baseline_engine = self._build_engine(
            model, enable_chunked_prefill=False, num_cuda_graphs=None, context_max_tokens=None
        )
        baseline_ssm_snapshots = []
        baseline_logits = {}
        baseline_outputs, _ = self._run_to_completion(
            baseline_engine,
            prompts,
            num_tokens_to_generate,
            conv_snapshots=baseline_snapshots,
            ssm_snapshots=baseline_ssm_snapshots,
            sampled_logits=baseline_logits,
        )

        chunked_snapshots = []
        chunked_engine = self._build_engine(
            model,
            enable_chunked_prefill=True,
            num_cuda_graphs=num_cuda_graphs,
            context_max_tokens=context_max_tokens,
        )
        chunked_ssm_snapshots = []
        chunked_logits = {}
        chunked_outputs, _ = self._run_to_completion(
            chunked_engine,
            prompts,
            num_tokens_to_generate,
            conv_snapshots=chunked_snapshots,
            ssm_snapshots=chunked_ssm_snapshots,
            sampled_logits=chunked_logits,
        )

        self._assert_tokens_match_up_to_ties(
            f"{ssm_mixer}: a {final_chunk_len}-token final prefill chunk against the "
            f"unchunked baseline (num_cuda_graphs={num_cuda_graphs})",
            baseline_outputs[0],
            baseline_logits[0],
            chunked_outputs[0],
            chunked_logits[0],
        )

        # Generated tokens are too blunt on their own: a zero-filled carry
        # perturbs two of the four conv-state columns, and Mamba2 absorbs that
        # without moving a top-k=1 argmax, so assert on the state directly.
        #
        # It has to be the last prefill step. The conv state holds only the last
        # d_conv tokens, so a few decode steps later those columns have been
        # rolled out of it and only their knock-on effect remains.
        baseline_prefill_steps = 1
        chunked_prefill_steps = math.ceil(prompt_len / context_max_tokens)
        for name, snapshots, prefill_steps in (
            ("baseline", baseline_snapshots, baseline_prefill_steps),
            ("chunked", chunked_snapshots, chunked_prefill_steps),
        ):
            # Async scheduling launches the first prefill as a primer-only step,
            # then resolves each generated token in a subsequent step. Checked
            # rather than assumed: a different prompt split would otherwise leave
            # the comparison below on two decode-step snapshots, which match no
            # matter what.
            assert len(snapshots) == prefill_steps + num_tokens_to_generate, (
                f"{name}: expected {prefill_steps} prefill steps and "
                f"{num_tokens_to_generate} sampling steps, got {len(snapshots)} steps"
            )

        baseline_conv = baseline_snapshots[baseline_prefill_steps - 1]
        chunked_conv = chunked_snapshots[chunked_prefill_steps - 1]

        # Both runs end prefill having seen the same prompt tokens, so the states
        # should agree. The only SSM layer sits first in the "M*-" pattern, so its
        # conv input is a projection of the embeddings and accumulates no
        # cross-chunk error; the tolerance covers GEMM tiling differences between
        # a long and a short prefill, while a dropped carry shifts a column by O(1).
        torch.testing.assert_close(
            baseline_conv,
            chunked_conv,
            rtol=2e-2,
            atol=2e-2,
            msg=lambda default: (
                f"{ssm_mixer}: conv state after a {final_chunk_len}-token final prefill "
                f"chunk does not match the unchunked baseline "
                f"(num_cuda_graphs={num_cuda_graphs}). The leading columns are the ones "
                f"the carry restores.\n{default}"
            ),
        )

        # The recurrent state must also match: the final chunk resumes the scan from the
        # state the previous chunk left, however short that final chunk is. The mamba state
        # here peaks around 5e-2, so its tolerance is tighter than the conv state's; losing
        # the carried state moves it by about that much.
        torch.testing.assert_close(
            baseline_ssm_snapshots[baseline_prefill_steps - 1],
            chunked_ssm_snapshots[chunked_prefill_steps - 1],
            rtol=1e-2,
            atol=5e-3,
            msg=lambda default: (
                f"{ssm_mixer}: SSM state after a {final_chunk_len}-token final prefill "
                f"chunk does not match the unchunked baseline "
                f"(num_cuda_graphs={num_cuda_graphs}).\n{default}"
            ),
        )

    @pytest.mark.internal
    @pytest.mark.parametrize("num_cuda_graphs", [None, 2])
    @torch.inference_mode()
    def test_single_token_prefill_chunks_match_unchunked_baseline(
        self, monkeypatch, num_cuda_graphs
    ):
        """One-token prefill chunks produce the same tokens and log probs as an unchunked run.

        A batch whose prefill rows are all one token publishes max_seqlen_q == 1 unless the
        context raises it, and FlashAttention-2 then reshapes q assuming total_q == num_seqs
        under GQA. Tokens and requests are padded independently here, as in production, so
        that assumption fails. The chunked run makes one-token prefill chunks from a prompt
        one token past a multiple of the budget and from a prefix-cache hit covering all but
        the last prompt token.

        FlashAttention-2 computes each query row independently of the rest of the batch, so the
        chunked run matches the baseline to within rounding. The init std makes the logits
        depend strongly enough on attention that a one-token row missing its own key moves the
        first log prob by several times the tolerance. FlashAttention-4's split heuristics
        depend on batch shape, so its chunked and unchunked runs legitimately differ by more
        than that; its one-token rows are checked against a reference in the context tests.
        """
        clear_nvte_env_vars()

        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        model = self._create_model(
            "gpt",
            num_cuda_graphs=2,
            hidden_size=64,
            num_query_groups=1,
            flash_attention_version=2,
            init_method_std=0.3,
        )

        context_max_tokens = 128
        device = torch.cuda.current_device()
        long_prompt = torch.arange(2 * CHUNKED_CG_BLOCK_SIZE + 1, dtype=torch.int64, device=device)
        # The long prompt's last chunk is one token. Its copy is a prefix-cache hit on all but
        # the last token, scheduled once the original has registered its blocks; only decodes
        # share that step, so every prefill row in it is one token.
        prompts = [
            long_prompt,
            torch.arange(1000, 1000 + context_max_tokens - 1, dtype=torch.int64, device=device),
            long_prompt.clone(),
        ]
        num_tokens_to_generate = 8

        baseline_log_probs = {}
        baseline_engine = self._build_engine(
            model, enable_chunked_prefill=False, num_cuda_graphs=None, context_max_tokens=None
        )
        monkeypatch.setattr(DynamicInferenceContext, "TOKEN_ROUNDER", 64)
        baseline_outputs, _ = self._run_to_completion(
            baseline_engine, prompts, num_tokens_to_generate, generated_log_probs=baseline_log_probs
        )

        # Record each prefill step's query lengths and whether it ran under a CUDA graph.
        prefill_steps = []
        initialize_attention_state = DynamicInferenceContext.initialize_attention_state

        def recording_initialize_attention_state(ctx, *args, **kwargs):
            initialize_attention_state(ctx, *args, **kwargs)
            if ctx.num_prefill_requests > 0:
                active = slice(ctx.paused_request_count, ctx.total_request_count)
                prefill_steps.append(
                    (ctx.request_query_lengths[active].tolist(), ctx.using_cuda_graph_this_step())
                )

        chunked_log_probs = {}
        chunked_engine = self._build_engine(
            model,
            enable_chunked_prefill=True,
            num_cuda_graphs=num_cuda_graphs,
            context_max_tokens=context_max_tokens,
            enable_prefix_caching=True,
        )
        monkeypatch.setattr(DynamicInferenceContext, "TOKEN_ROUNDER", 64)
        monkeypatch.setattr(
            DynamicInferenceContext,
            "initialize_attention_state",
            recording_initialize_attention_state,
        )
        chunked_outputs, _ = self._run_to_completion(
            chunked_engine,
            prompts,
            num_tokens_to_generate,
            generated_log_probs=chunked_log_probs,
            enable_prefix_caching=True,
        )

        for req_id, expected_tokens in baseline_outputs.items():
            tokens, log_probs = chunked_outputs[req_id], chunked_log_probs[req_id]
            expected_log_probs = baseline_log_probs[req_id]
            detail = (
                f"request {req_id}\n chunked:  {tokens}\n {log_probs}\n"
                f" baseline: {expected_tokens}\n {expected_log_probs}"
            )
            assert tokens == expected_tokens, detail
            torch.testing.assert_close(
                torch.tensor(log_probs),
                torch.tensor(expected_log_probs),
                atol=1e-3,
                rtol=0,
                msg=lambda default: f"{detail}\n{default}",
            )

        # The shape under test: a prefill step in which every row is one token.
        single_token_steps = [graphed for lengths, graphed in prefill_steps if max(lengths) == 1]
        assert single_token_steps, f"no prefill step had only one-token rows: {prefill_steps}"
        if num_cuda_graphs is None:
            assert not any(single_token_steps), "expected eager one-token prefill steps"
