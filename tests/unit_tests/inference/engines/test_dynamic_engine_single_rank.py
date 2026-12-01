# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dynamic-engine tests that need one rank, run in the engines bucket's one-GPU lane."""

import gc

import pytest
import torch

from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.inference_request import Status
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.transformer.attention import HAVE_FA4, Attention
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines.test_dynamic_engine import (
    DynamicInferenceEngineTestBase as _DynamicEngineTestBase,
)
from tests.unit_tests.inference.engines.test_dynamic_engine import KVHandoffTestMixin, reset_rounder
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank


class TestDynamicInferenceEngineSingleRank(KVHandoffTestMixin, _DynamicEngineTestBase):
    """Dynamic-engine tests at TP=PP=EP=ETP=1 that involve no other rank."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        reset_rounder()
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="paged handoff witness requires latest flash attn"
    )
    @torch.inference_mode()
    def test_moe_decode_after_local_kv_handoff_matches_uninterrupted_request(self):
        config = self._handoff_config(hidden_size=256)

        baseline = self._build_test_env(config)
        baseline_request = baseline.requests[0]
        baseline_request.sampling_params.termination_id = -1
        baseline.engine._add_request(baseline_request)
        expected = self._run_to_completion(baseline).generated_tokens
        prompt = baseline_request.prompt_tokens.tolist()
        del baseline
        gc.collect()
        torch.cuda.empty_cache()

        source = self._build_test_env(config, engine_cls=StateHandoffDynamicInferenceEngine)
        assert source.requests[0].prompt_tokens.tolist() == prompt
        source_request = source.requests[0]
        source_request.sampling_params.termination_id = -1
        source_request.sampling_params.do_kv_handoff = True
        source_request.sampling_params.num_tokens_to_generate = 0
        source.engine.context.kv_block_allocator.enable_handoff_pinning = True
        source.engine._kv_transfer_role = "prefill"
        source.engine._kv_peer_metas = {"transport": "local-copy"}
        source.engine._pp_kv_peer_metas = [source.engine._kv_peer_metas]
        expert_counts = {"prefill": 0, "decode": 0}
        self._count_expert_forwards(source, expert_counts, "prefill")
        source.engine._add_request(source_request)
        prefill_result = self._run_to_completion(source)

        handoff = prefill_result.disaggregated_params
        assert handoff is not None
        src_block_ids = handoff["block_ids"]
        kv_meta = handoff["kv_meta"]
        assert len(src_block_ids) == 2
        assert len(kv_meta["resume_tokens"]) == 1
        assert source.engine.pinned_handoff_block_count == 2

        destination = self._build_test_env(config, engine_cls=StateHandoffDynamicInferenceEngine)
        self._count_expert_forwards(destination, expert_counts, "decode")
        decode_only_steps = []
        original_forward = destination.engine.controller._dynamic_step_forward_logits

        def record_decode_forward(*args, **kwargs):
            decode_only_steps.append(destination.engine.context.is_decode_only())
            return original_forward(*args, **kwargs)

        destination.engine.controller._dynamic_step_forward_logits = record_decode_forward

        class CompletedCopy:
            storage_safe = True

            @staticmethod
            def poll():
                return True

            @staticmethod
            def wait():
                return True

        class LocalCopyAgent:
            is_push = False

            def __init__(self) -> None:
                self.copies = []

            def begin_pull_blocks(self, _meta, source_blocks, destination_blocks):
                src = torch.tensor(source_blocks, dtype=torch.long, device="cuda")
                dst = torch.tensor(destination_blocks, dtype=torch.long, device="cuda")
                payload = source.engine.context.memory_buffer.index_select(2, src)
                destination.engine.context.memory_buffer.index_copy_(2, dst, payload)
                assert torch.equal(
                    destination.engine.context.memory_buffer.index_select(2, dst), payload
                )
                self.copies.append((list(source_blocks), list(destination_blocks)))
                return CompletedCopy()

        transfer = LocalCopyAgent()
        destination.engine._kv_transfer_role = "decode"
        destination.engine._kv_transfer_agent = transfer
        decode_params = SamplingParams(num_tokens_to_generate=4, termination_id=-1, top_k=1)
        future = destination.engine.add_request_with_kv_handoff(
            0, prompt, decode_params, kv_meta, src_block_ids
        )
        assert destination.engine._poll_pending_kv_imports() == 1
        assert destination.engine._admit_pending_kv_imports() == 1
        assert transfer.copies and destination.engine.context.num_prefill_requests == 0

        decoded = self._run_to_completion(destination)
        assert decoded.generated_tokens == expected
        assert future.done() and future.result().generated_tokens == expected
        assert decode_only_steps and all(decode_only_steps)
        assert expert_counts["prefill"] > 0 and expert_counts["decode"] > 0
        assert destination.engine.pending_kv_import_count == 0
        assert destination.engine.context.total_request_count == 0

        source.engine.release_handoff_blocks(prefill_result.request_id)
        assert source.engine.pinned_handoff_block_count == 0

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    def test_long_context_on_hopper_with_fa4_installed(self) -> None:
        """FlashAttention-4 cannot split the KV sequence on Hopper; inference must not ask it to.

        FA4's split heuristic engages once the KV sequence spans more than four 128-token
        tiles. A 1000-token prompt crosses that in prefill and decode, and under CUDA graphs
        decode runs with max_seqlen_k = max_sequence_length. The unpinned run, whose automatic
        selection picks FA4 when it is installed, must complete and match FA2 token for token,
        eagerly and under CUDA graphs. Both modes run in this one test, so one process compiles
        FA4's kernels for them.
        """
        if not HAVE_FA4 or torch.cuda.get_device_capability()[0] != 9:
            pytest.skip("needs FlashAttention-4 on a Hopper (SM90) GPU")
        for num_cuda_graphs in (None, 1):
            test_kwargs = dict(
                hidden_size=512,  # head_dim 128
                num_requests=1,
                min_prompt_length=1000,
                max_prompt_length=1000,
                num_tokens_to_generate=4,
                num_gap_steps=0,
                num_cuda_graphs=num_cuda_graphs,
                force_build_cuda_graphs=num_cuda_graphs is not None,
                use_cuda_graphs_for_non_decode_steps=False,
            )
            env = self._run_test(flash_attention_version=None, **test_kwargs)
            attentions = [
                module
                for module in env.engine.controller.inference_wrapped_model.model.modules()
                if isinstance(module, Attention)
            ]
            assert attentions
            # Unpinned attention resolves to FA4 (use_fa4, not use_fa3) when it is installed.
            assert all(
                attention._resolve_flash_version() == (True, False) for attention in attentions
            )
            reference = self._run_test(flash_attention_version=2, **test_kwargs)
            assert all(request.status == Status.COMPLETED for request in env.requests)
            assert [request.generated_tokens for request in env.requests] == [
                request.generated_tokens for request in reference.requests
            ], f"num_cuda_graphs={num_cuda_graphs}"
