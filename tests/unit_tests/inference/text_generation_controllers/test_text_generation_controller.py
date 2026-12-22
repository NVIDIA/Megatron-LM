# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import copy
import os
import random
import string
import time
from collections import OrderedDict, defaultdict
from types import SimpleNamespace
from typing import Dict, List
from unittest import mock

import numpy as np
import pytest
import torch
from transformer_engine.pytorch.fp8 import check_fp8_support

from megatron.core import parallel_state
from megatron.core.inference.config import (
    AsyncScheduleMode,
    InferenceConfig,
    MambaInferenceStateConfig,
)
from megatron.core.inference.contexts import DynamicInferenceContext, StaticInferenceContext
from megatron.core.inference.contexts.dynamic_context import MaxSequenceLengthOverflowError
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    InferenceRequest,
    Status,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.moe.vllm_fused_moe import VllmFusedMoeBuffers
from megatron.core.inference.sampling.torch_sampling import TorchSampling
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    AsyncScheduleForwardState,
    DecodeOnly,
    DynamicBatchControllerStepResult,
    TextGenerationController,
    _AsyncScheduleRoutingBufferSlot,
    _AsyncScheduleRoutingRecord,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_inference_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_inference_stack_spec,
    hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend, InferenceCudaGraphScope
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_fa_min_version, is_te_min_version
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars


def teardown_module(module):
    # Some tests build inference_optimized MoE models with the default 'vllm'
    # grouped-GEMM backend, which allocates class-level persistent intermediate
    # buffers at context init. Release them so no GPU memory or state leaks
    # across modules.
    VllmFusedMoeBuffers._delete_buffers()


class TextGenerationControllerTestBase:

    def setup_model(
        self,
        dtype,
        symmetric_ar_type=None,
        fp8: bool = False,
        tensor_model_parallel_size: int = 2,
        pipeline_model_parallel_size: int = 1,
        batch_size: int = 4,
        static: bool = True,
        use_training_random_init: bool = False,
        materialize_only_last_token_logits: bool = False,
        num_speculative_tokens: int = 0,
        block_size_tokens: int = 256,
        enable_prefix_caching: bool = False,
        max_requests: int = None,
        mtp_num_layers: int = 0,
        sequence_parallel: bool = False,
        expert_model_parallel_size: int = 1,
        num_moe_experts: int = None,
        hybrid_layer_pattern: str = None,
        sampling_backend: str = 'torch',
        cuda_graph_impl: str = 'none',
        transformer_impl: str = None,
        position_embedding_type: str = None,
        mtp_use_repeated_layer: bool = False,
    ):
        # When transformer_impl == "inference_optimized" the model is built with the
        # NVLS symmetric-memory inference linears (RMSNorm, no bias, flash attention);
        # every other caller leaves it None and gets the unchanged local-spec build.
        inference_optimized = transformer_impl == "inference_optimized"
        if inference_optimized:
            # The inference-optimized layers use TE attention with the "auto" backend,
            # which conflicts with the NVTE_FLASH_ATTN/NVTE_FUSED_ATTN=0 pinned by the
            # autouse conftest set_env fixture. Clear them so TE can select flash — the
            # same thing the dynamic inference engine test does.
            clear_nvte_env_vars()
        if use_training_random_init:
            # This is necessary to induce the training behavior which permutes the random seed
            # for every rank; otherwise, every rank will have the same seed.
            _set_random_seed(123, inference_rng_tracker=True)
        else:
            model_parallel_cuda_manual_seed(123, inference_rng_tracker=True)
        self.batch_size = batch_size
        self.hidden_size = 32
        self.vocab_size = 100
        self.sequence_length = 60 if fp8 else 64  # Test padding for fp8
        transformer_config = TransformerConfig(
            num_layers=4,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.auto if inference_optimized else AttnBackend.local,
            flash_attention_version=2,
            params_dtype=dtype,
            symmetric_ar_type=symmetric_ar_type,
            fp8="hybrid" if fp8 else None,
            fp8_recipe="tensorwise" if fp8 else None,
            fp8_param=fp8,
            tensor_model_parallel_size=tensor_model_parallel_size,
            pipeline_model_parallel_size=pipeline_model_parallel_size,
            pipeline_dtype=dtype,
            mtp_num_layers=mtp_num_layers if mtp_num_layers > 0 else None,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            sequence_parallel=sequence_parallel,
            expert_model_parallel_size=expert_model_parallel_size,
            num_moe_experts=num_moe_experts,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=num_moe_experts is None and not inference_optimized,
            **(
                dict(transformer_impl="inference_optimized", normalization="RMSNorm")
                if inference_optimized
                else {}
            ),
            **(
                dict(is_hybrid_model=True, mamba_num_heads=2, mamba_head_dim=16, mamba_num_groups=2)
                if hybrid_layer_pattern
                else {}
            ),
            cuda_graph_impl=cuda_graph_impl,
        )
        if dtype == torch.bfloat16:
            transformer_config.bf16 = True

        mamba_inference_state_config = None
        if hybrid_layer_pattern:
            model = HybridModel(
                config=transformer_config,
                hybrid_stack_spec=(
                    hybrid_inference_stack_spec if inference_optimized else hybrid_stack_spec
                ),
                vocab_size=self.vocab_size,
                max_sequence_length=self.sequence_length,
                parallel_output=True,
                hybrid_layer_pattern=hybrid_layer_pattern,
                pre_process=parallel_state.is_pipeline_first_stage(),
                post_process=parallel_state.is_pipeline_last_stage(),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
            mamba_inference_state_config = MambaInferenceStateConfig.from_model(model)
        else:
            layer_spec = (
                get_gpt_layer_with_inference_spec()
                if inference_optimized
                else get_gpt_layer_local_spec()
            )

            mtp_block_spec = None
            if mtp_num_layers > 0:
                mtp_block_spec = get_gpt_mtp_block_spec(
                    config=transformer_config, spec=layer_spec, use_transformer_engine=False
                )

            if position_embedding_type is None:
                position_embedding_type = "none" if num_speculative_tokens else "learned_absolute"
            model = GPTModel(
                config=transformer_config,
                transformer_layer_spec=layer_spec,
                vocab_size=self.vocab_size,
                max_sequence_length=self.sequence_length,
                parallel_output=True,
                pre_process=parallel_state.is_pipeline_first_stage(),
                post_process=parallel_state.is_pipeline_last_stage(),
                mtp_block_spec=mtp_block_spec,
                position_embedding_type=position_embedding_type,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()

        model.eval()
        if dtype == torch.bfloat16:
            model = Float16Module(model.config, model)

        if static:
            inference_context = StaticInferenceContext(
                max_batch_size=16 if fp8 else self.batch_size, max_sequence_length=2048
            )
        else:
            inference_context = DynamicInferenceContext(
                model_config=transformer_config,
                inference_config=InferenceConfig(
                    max_sequence_length=2048,
                    buffer_size_gb=0.2,
                    materialize_only_last_token_logits=materialize_only_last_token_logits,
                    use_flashinfer_fused_rope=None,  # default to using flash-infer if available
                    # this is for compatibility with the LTS environment
                    unified_memory_level=0,  # unit tests currently broken with UVM
                    num_speculative_tokens=num_speculative_tokens,
                    block_size_tokens=block_size_tokens,
                    enable_prefix_caching=enable_prefix_caching,
                    max_requests=max_requests,
                    mamba_inference_state_config=mamba_inference_state_config,
                    sampling_backend=sampling_backend,
                ),
            )

        if not static:
            # Direct controller tests bypass request admission, which normally writes
            # the unseeded sentinel into these otherwise uninitialized buffers.
            inference_context.request_metadata["seed"].fill_(-1)
            inference_context.active_request_metadata["seed"].fill_(-1)

        inference_wrapped_model = GPTInferenceWrapper(model, inference_context)

        inference_wrapped_model.model_is_pipeline_parallel = not (
            parallel_state.is_pipeline_first_stage() and parallel_state.is_pipeline_last_stage()
        )

        # Set before construction: __init__ reads `tokenizer.eod`, an int per the
        # tokenizer interface, and a bare Mock yields a Mock.
        self.mock_tokenizer = mock.Mock()
        self.mock_tokenizer.eod = self.vocab_size - 1

        self.text_generation_controller = TextGenerationController(
            inference_wrapped_model=inference_wrapped_model, tokenizer=self.mock_tokenizer
        )

        # Mirror what StaticInferenceEngine/DynamicInferenceEngine do at engine start:
        # the model is being driven by an inference workload, so InferenceMode is active.
        InferenceMode.set_active()

    def _generate_dynamic(self, num_tokens_to_generate=8, prompt_seed=1234):
        """Run `batch_size` seeded prompts through dynamic generation to completion;
        returns the sampled tokens of every step."""
        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, skip_special_tokens=False: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]
        context = self.text_generation_controller.inference_wrapped_model.inference_context
        for request_id in range(self.batch_size):
            generator = torch.Generator().manual_seed(prompt_seed + request_id)
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.randint(
                        0, self.vocab_size - 1, (7 + request_id,), generator=generator
                    ).to(torch.cuda.current_device()),
                    sampling_params=SamplingParams(
                        top_k=10, num_tokens_to_generate=num_tokens_to_generate
                    ),
                )
            )
        sampled_per_step = []
        while context.has_unfinished_requests():
            result = self.text_generation_controller.generate_output_tokens_dynamic_batch()
            sampled_per_step.append(result["sample"].tolist())
        return sampled_per_step


def _tracked_sampling_columns(params):
    """The sampling metadata columns a dynamic context tracks for requests with these params."""
    rows = []
    for sampling_params in params:
        request = DynamicInferenceRequest(
            request_id=0,
            prompt="",
            prompt_tokens=torch.tensor([1]),
            sampling_params=copy.copy(sampling_params),
        )
        request.sampling_params.termination_id = -1
        names = [name for name, _ in request.get_metadata_types()]
        rows.append(dict(zip(names, request.tracked_metadata)))
    dtypes = dict(DynamicInferenceRequest.get_metadata_types())
    return {
        label: torch.tensor([row[label] for row in rows], dtype=dtypes[label])
        for label in ("temperature", "top_k", "top_p", "is_greedy")
    }


def _make_async_sched_context(total_request_count=2, paused_request_count=0):
    metadata_len = max(total_request_count, 1)
    request_metadata = {
        "temperature": torch.ones(metadata_len),
        "top_k": torch.ones(metadata_len, dtype=torch.int64),
        "top_p": torch.zeros(metadata_len),
        "return_log_probs": torch.zeros(metadata_len, dtype=torch.bool),
        "top_n_logprobs": torch.zeros(metadata_len, dtype=torch.int64),
        "skip_prompt_log_probs": torch.zeros(metadata_len, dtype=torch.bool),
        "termination_id": torch.full((metadata_len,), 99, dtype=torch.int64),
        "is_greedy": torch.ones(metadata_len, dtype=torch.bool),
    }
    context = SimpleNamespace(
        config=SimpleNamespace(
            materialize_only_last_token_logits=True, async_sched_mode=AsyncScheduleMode.ASYNC
        ),
        is_hybrid_model=False,
        enable_prefix_caching=False,
        paused_request_count=paused_request_count,
        total_request_count=total_request_count,
        active_token_count=total_request_count - paused_request_count,
        chunked_prefill_request_id=-1,
        num_prefill_requests=0,
        padded_active_request_count=8,
        step_count=0,
        prefix_cache_lru_clock=0,
        lifetime_prefill_token_count=0,
        request_ids=torch.arange(10, 10 + metadata_len, dtype=torch.int32),
        request_metadata=request_metadata,
        active_request_metadata={
            label: metadata.clone() for label, metadata in request_metadata.items()
        },
        gpu_view=SimpleNamespace(
            temperature=request_metadata["temperature"].clone(),
            top_k=request_metadata["top_k"].to(torch.int32).clone(),
            top_p=request_metadata["top_p"].clone(),
            is_greedy=request_metadata["is_greedy"].to(torch.int32).clone(),
            active_request_last_token_idxs=torch.arange(metadata_len, dtype=torch.int32),
            request_query_lengths=torch.ones(metadata_len, dtype=torch.int32),
            token_to_input_ids=torch.arange(32, dtype=torch.int64),
        ),
        async_sched_step_count=0,
        async_sched_compaction_step_count=0,
        get_active_sequence_lengths=mock.Mock(
            return_value=torch.full((metadata_len,), 3, dtype=torch.int32)
        ),
        get_max_sequence_lengths=mock.Mock(
            return_value=torch.full((metadata_len,), 10, dtype=torch.int32)
        ),
        prepare_requests=mock.Mock(),
        commit_sampled_tokens=mock.Mock(),
        capture_prompt_logprob_writes=mock.Mock(return_value=[]),
        commit_prompt_logprob_writes=mock.Mock(),
        update_requests=mock.Mock(return_value={}),
        resolve_requests=mock.Mock(
            return_value=(torch.empty(0, dtype=torch.int32), torch.arange(metadata_len))
        ),
        copy_async_sched_sample_to_forward=mock.Mock(),
        reset=mock.Mock(),
        transfer_bookkeeping_to_gpu=mock.Mock(return_value="bookkeeping"),
        using_cuda_graph_this_step=mock.Mock(return_value=False),
        moe_routing_metadata=None,
        token_to_block_idx=torch.arange(metadata_len, dtype=torch.int64),
        token_to_local_position_within_kv_block=torch.zeros(metadata_len, dtype=torch.int32),
        request_to_kv_block_ids=torch.arange(metadata_len, dtype=torch.int64).unsqueeze(1),
        max_requests=metadata_len,
        max_tokens=32,
        request_query_lengths=torch.ones(metadata_len, dtype=torch.int32),
        kv_block_allocator=SimpleNamespace(
            enable_handoff_pinning=False,
            routing_replay=SimpleNamespace(
                has_data=mock.Mock(return_value=False), scatter_routing_to_blocks=mock.Mock()
            ),
        ),
        block_size_tokens=2,
        request_kv_length_offsets=torch.full((metadata_len,), 2, dtype=torch.int32),
    )
    context.is_decode_only = mock.Mock(side_effect=lambda: context.num_prefill_requests == 0)
    context.get_committed_kv_block_counts = lambda rows: (
        DynamicInferenceContext.get_committed_kv_block_counts(context, rows)
    )
    context.get_committed_kv_block_ids = lambda row: (
        DynamicInferenceContext.get_committed_kv_block_ids(context, row)
    )
    # Bind the real flags so the fake exercises the production no-op-filter gate.
    context.active_sampling_filter_flags = lambda count=None: (
        DynamicInferenceContext.active_sampling_filter_flags(context, count)
    )
    return context


def _make_async_sched_controller(context=None, model_config=None):
    """Build a controller with isolated async scheduling state.

    Args:
        context: Optional test context replacing the default mock.
        model_config: Optional model configuration replacing the default mock.

    Returns:
        TextGenerationController: Controller configured for focused phase tests.
    """
    context = context or _make_async_sched_context()
    model_config = model_config or SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=1,
        num_moe_experts=None,
        moe_enable_routing_replay=False,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller = TextGenerationController.__new__(TextGenerationController)
    controller.inference_wrapped_model = SimpleNamespace(
        inference_context=context, model=SimpleNamespace(config=model_config)
    )
    controller.model_config = model_config
    controller.num_speculative_tokens = 0
    controller._enable_cuda_graph = False
    controller._sampling_backend = "torch"
    controller._async_sched_forward = AsyncScheduleForwardState(is_valid=True)
    controller._async_sched_mtp_token_row_indices = None
    controller._all_logits_cuda = torch.empty(0)
    controller._sampled_tokens_cuda = torch.empty(context.max_requests, dtype=torch.int64)

    def sample_kernel(logits, n, _context, **kwargs):
        sampled_tokens = torch.argmax(logits[:n], dim=-1)
        output = kwargs.get("output")
        if output is None:
            return sampled_tokens
        output.copy_(sampled_tokens)
        return output

    controller._sampling = SimpleNamespace(sample_kernel=mock.Mock(side_effect=sample_kernel))
    controller._get_stop_word_finished_ids_callback = None
    controller._async_sched_sampled_tokens_cpu_buffer = torch.empty(
        context.max_requests, dtype=torch.int64
    )
    controller._tp_size = 1
    controller._sp_enabled = False
    controller._async_sched_selected_log_probs_cpu_buffer = torch.empty(
        context.max_tokens, dtype=torch.float32
    )
    controller._async_sched_top_n_log_probs_cpu_buffer = None
    controller._async_sched_top_n_token_ids_cpu_buffer = None
    controller._async_sched_top_n_capacity = 0
    controller._async_sched_routing_copy_stream = None
    controller._async_sched_routing_buffer_slots = []
    controller._async_sched_routing_buffer_index = -1
    return controller


@pytest.mark.parametrize("chunk_row", [2, -1], ids=["active", "hidden"])
def test_partial_prefill_selected_token_uses_known_prompt_target(chunk_row):
    """A visible chunk uses its next prompt token; a hidden chunk changes no row."""
    context = _make_async_sched_context(total_request_count=3)
    context.chunked_prefill_request_id = 12
    context.chunked_prefill_next_prompt_token = torch.tensor(42, dtype=torch.int64)
    context.get_index_of_chunked_prefill_request = mock.Mock(return_value=chunk_row)
    controller = _make_async_sched_controller(context)
    controller._sampled_tokens_cuda.copy_(torch.tensor([7, 8, 9], dtype=torch.int64))

    controller._replace_partial_prefill_sample_with_prompt_token()

    expected = [7, 8, 42] if chunk_row == 2 else [7, 8, 9]
    assert controller._sampled_tokens_cuda.tolist() == expected
    context.get_index_of_chunked_prefill_request.assert_called_once_with(safe=True)


@pytest.mark.parametrize(
    "consumed, launched, expected",
    [
        (False, False, False),
        (True, True, True),
        (None, None, ValueError),
        (None, False, ValueError),
        (None, True, ValueError),
        (False, None, ValueError),
        (True, None, ValueError),
        (False, True, ValueError),
        (True, False, ValueError),
    ],
)
def test_decode_only_bool_requires_matching_forwards(consumed, launched, expected):
    """Boolean conversion is valid only for matching consumed and launched forwards."""
    decode_only = DecodeOnly(consumed=consumed, launched=launched)

    if expected is ValueError:
        with pytest.raises(ValueError, match="ambiguous"):
            bool(decode_only)
    else:
        assert bool(decode_only) is expected


@pytest.mark.parametrize("num_prefill_requests, expected", [(1, False), (0, True)])
def test_legacy_step_reports_matching_decode_only_state(num_prefill_requests, expected):
    """Legacy consumes and launches the same computational batch."""
    context = _make_async_sched_context(total_request_count=1)
    context.config.async_sched_mode = AsyncScheduleMode.LEGACY
    context.num_prefill_requests = num_prefill_requests
    context.num_decode_requests = 1 - num_prefill_requests
    context.kv_block_allocator = SimpleNamespace(
        routing_replay=SimpleNamespace(scatter_routing_to_blocks=mock.Mock())
    )
    controller = _make_async_sched_controller(context)
    controller._dynamic_step_context_init = mock.Mock(
        return_value=(torch.tensor([1]), torch.tensor([0]), None)
    )
    controller._dynamic_step_forward_logits = mock.Mock()
    controller._router_record_bookkeeping = mock.Mock(return_value=None)
    controller._dynamic_step_log_probs_bookkeeping = mock.Mock(return_value=(False, False))
    controller._dynamic_step_sample_logits = mock.Mock()
    controller._dynamic_step_context_bookkeeping = mock.Mock(
        return_value={"sample": torch.tensor([2])}
    )

    with mock.patch(
        "megatron.core.inference.text_generation_controllers."
        "text_generation_controller.get_moe_router_tracer",
        return_value=None,
    ):
        result = asyncio.run(controller._run_legacy_step())

    assert result.decode_only == DecodeOnly(consumed=expected, launched=expected)
    assert result.output["sample"].tolist() == [2]


@pytest.mark.parametrize("total_request_count", [0, 2])
def test_validate_async_sched_support_for_step_success(total_request_count):
    context = _make_async_sched_context(total_request_count=total_request_count)
    controller = _make_async_sched_controller(context)
    if total_request_count == 0:
        context.config.materialize_only_last_token_logits = False

    controller._validate_async_sched_support_for_step(run_async_overlap=True)


def test_validate_async_sched_support_for_step_allows_paused_no_overlap():
    """Paused requests are handled by no-overlap lifecycle bookkeeping."""
    context = _make_async_sched_context(total_request_count=2, paused_request_count=1)
    controller = _make_async_sched_controller(context)

    controller._validate_async_sched_support_for_step(run_async_overlap=False)


def test_validate_async_sched_support_for_step_ignores_immutable_restrictions():
    context = _make_async_sched_context(total_request_count=2)
    context.config.materialize_only_last_token_logits = False
    context.is_hybrid_model = True
    context.enable_prefix_caching = True
    context.chunked_prefill_request_id = 10
    context.request_metadata["top_k"] = torch.tensor([0, 0])
    context.request_metadata["top_p"] = torch.tensor([0.5, 0.5])
    context.request_metadata["return_log_probs"] = torch.tensor([True, True])
    context.request_metadata["top_n_logprobs"] = torch.tensor([1, 1])
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=2,
        num_moe_experts=4,
        moe_enable_routing_replay=True,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller.num_speculative_tokens = 1

    controller._validate_async_sched_support_for_step(run_async_overlap=True)


def test_validate_async_sched_support_for_step_errors_on_paused_overlap():
    context = _make_async_sched_context(total_request_count=2)
    controller = _make_async_sched_controller(context)
    context.paused_request_count = 1

    with pytest.raises(RuntimeError, match="Async scheduling"):
        controller._validate_async_sched_support_for_step(run_async_overlap=True)


def test_async_sched_forward_state_rejects_removed_ready_event():
    state = AsyncScheduleForwardState()

    assert not hasattr(state, "ready_event")
    with pytest.raises(TypeError):
        AsyncScheduleForwardState(ready_event=None)


def test_async_sched_forward_state_releases_discarded_routing():
    """Clearing a speculative forward makes its routing slot reusable."""
    slot = _AsyncScheduleRoutingBufferSlot(in_use=True)
    routing_record = _AsyncScheduleRoutingRecord(
        cpu_view=torch.empty(1, 1, 1, dtype=torch.int32),
        block_ids=torch.tensor([0]),
        positions=torch.tensor([0]),
        buffer_slot=slot,
    )
    state = AsyncScheduleForwardState(is_valid=True, routing_record=routing_record)

    state.clear()

    assert not state.is_valid
    assert state.routing_record is None
    assert not slot.in_use


@pytest.mark.parametrize(
    "enable_cuda_graph, survivor_idxs, expected_compaction",
    [
        (False, torch.tensor([0, 2], dtype=torch.int64), True),
        (True, torch.tensor([0, 2], dtype=torch.int64), True),
        (False, torch.tensor([0, 1], dtype=torch.int64), False),
        (False, torch.empty(0, dtype=torch.int64), False),
    ],
)
def test_async_sched_forward_compaction(enable_cuda_graph, survivor_idxs, expected_compaction):
    context = _make_async_sched_context(total_request_count=4)
    context.active_request_metadata["temperature"].copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    context.active_request_metadata["top_k"].copy_(torch.tensor([1, 2, 3, 4]))
    context.active_request_metadata["top_p"].copy_(torch.tensor([0.5, 0.6, 0.7, 0.8]))
    context.active_request_metadata["is_greedy"].copy_(torch.tensor([True, False, False, True]))
    context.gpu_view.temperature.copy_(context.active_request_metadata["temperature"])
    context.gpu_view.top_k.copy_(context.active_request_metadata["top_k"])
    context.gpu_view.top_p.copy_(context.active_request_metadata["top_p"])
    context.gpu_view.is_greedy.copy_(context.active_request_metadata["is_greedy"])
    sampling_labels = ("temperature", "top_k", "top_p", "is_greedy")
    original_cpu_metadata = {
        label: context.active_request_metadata[label].clone() for label in sampling_labels
    }
    gpu_metadata = {label: getattr(context.gpu_view, label) for label in sampling_labels}
    original_gpu_metadata = {label: metadata.clone() for label, metadata in gpu_metadata.items()}
    controller = _make_async_sched_controller(context)
    controller._enable_cuda_graph = enable_cuda_graph
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True, cuda_graph_request_count=8
    )
    logits = torch.arange(12).reshape(1, 4, 3)
    controller._all_logits_cuda = logits.clone()

    result = controller._compact_async_sched_forward(survivor_idxs)

    assert result is None

    if survivor_idxs.numel() == 0:
        assert not controller._async_sched_forward.is_valid
        return

    if not expected_compaction:
        assert torch.equal(controller._all_logits_cuda, logits)
        for label in sampling_labels:
            assert torch.equal(context.active_request_metadata[label], original_cpu_metadata[label])
            assert torch.equal(gpu_metadata[label], original_gpu_metadata[label])
        return

    expected_logits = logits[:, survivor_idxs, :]
    if enable_cuda_graph:
        assert torch.equal(
            controller._all_logits_cuda[:, : survivor_idxs.numel(), :], expected_logits
        )
        assert controller._all_logits_cuda.shape == logits.shape
    else:
        assert torch.equal(controller._all_logits_cuda, expected_logits)
    survivor_count = survivor_idxs.numel()
    for label in sampling_labels:
        assert torch.equal(
            context.active_request_metadata[label][:survivor_count],
            original_cpu_metadata[label][survivor_idxs],
        )
        assert torch.equal(
            gpu_metadata[label][:survivor_count], original_gpu_metadata[label][survivor_idxs]
        )
    assert controller._async_sched_forward.is_valid
    assert controller._async_sched_forward.cuda_graph_request_count == 8


def test_async_sched_mtp_forward_compaction_preserves_input_rows():
    """MTP compaction applies the same survivor rows to logits and routing."""
    controller = _make_async_sched_controller(_make_async_sched_context(total_request_count=3))
    controller.num_speculative_tokens = 1
    controller._all_logits_cuda = torch.arange(18).reshape(1, 6, 3)
    routing_record = _AsyncScheduleRoutingRecord(
        cpu_view=torch.empty(6, 1, 1, dtype=torch.int32),
        block_ids=torch.arange(6),
        positions=torch.arange(6),
    )
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True,
        token_row_indices=torch.tensor([10, 11, 20, 21, 30, 31]),
        routing_record=routing_record,
    )

    controller._compact_async_sched_forward(torch.tensor([2, 1]))

    assert controller._async_sched_forward.token_row_indices.tolist() == [30, 31, 20, 21]
    assert routing_record.row_indices.tolist() == [4, 5, 2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_sched_forward_compaction_copies_only_moved_rows():
    """Compacting the graph-owned logits moves only the rows of relocated survivors, in place."""
    controller = _make_async_sched_controller(_make_async_sched_context(total_request_count=4))
    controller._enable_cuda_graph = True
    controller._all_logits_cuda = torch.randn(1, 4, 4096, device="cuda")
    logits_ptr = controller._all_logits_cuda.data_ptr()
    # Rows 0 and 2 finished; row 3 moves into row 0 and row 1 stays.
    survivor_idxs = torch.tensor([3, 1])
    row_bytes = controller._all_logits_cuda[0, 0].nbytes

    for _ in range(3):
        controller._async_sched_forward = AsyncScheduleForwardState(is_valid=True)
        expected_logits = controller._all_logits_cuda[:, survivor_idxs, :].clone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()

        controller._compact_async_sched_forward(survivor_idxs)

        torch.cuda.synchronize()
        # One moved row is staged; the survivor batch is never copied whole.
        assert torch.cuda.max_memory_allocated() - allocated_before < 2 * row_bytes
        assert controller._all_logits_cuda.data_ptr() == logits_ptr
        assert torch.equal(
            controller._all_logits_cuda[:, : survivor_idxs.numel(), :], expected_logits
        )


def test_publish_async_sched_routing_uses_saved_compacted_layout():
    """Routing publication is independent of the context's current token layout."""
    controller = _make_async_sched_controller()
    slot = _AsyncScheduleRoutingBufferSlot(in_use=True)
    routing_record = _AsyncScheduleRoutingRecord(
        cpu_view=torch.arange(6, dtype=torch.int32).reshape(3, 2, 1),
        block_ids=torch.tensor([4, 5, 6]),
        positions=torch.tensor([0, 1, 2]),
        buffer_slot=slot,
        cpu_ready_event="routing-ready",
        row_indices=torch.tensor([2, 0]),
    )
    controller._synchronize_async_sched_event = mock.Mock()
    controller._publish_router_recording = mock.Mock()

    controller._publish_async_sched_routing(routing_record)

    controller._synchronize_async_sched_event.assert_called_once_with("routing-ready")
    routing_indices, block_ids, positions = controller._publish_router_recording.call_args.args
    assert routing_indices.dtype == np.int16
    assert routing_indices[:, 0, 0].tolist() == [4, 0]
    assert block_ids.tolist() == [6, 4]
    assert positions.tolist() == [2, 0]
    assert not slot.in_use


def test_select_async_sched_routing_buffer_waits_only_for_selected_bank():
    """Each writer waits on its own bank's transfer without synchronizing the host."""
    controller = _make_async_sched_controller()
    selector = mock.Mock()
    controller.inference_wrapped_model.inference_context.moe_routing_metadata = SimpleNamespace(
        buffer_index_cuda=selector
    )
    slots = [_AsyncScheduleRoutingBufferSlot(cpu_ready_event=mock.Mock()) for _ in range(2)]
    controller._async_sched_routing_buffer_slots = slots
    stream = mock.Mock()
    with mock.patch("torch.cuda.current_stream", return_value=stream):
        for bank in [0, 1, 0]:
            stream.reset_mock()
            controller._select_async_sched_routing_buffer()
            stream.wait_event.assert_called_once_with(slots[bank].cpu_ready_event)
            slots[bank].cpu_ready_event.synchronize.assert_not_called()
            selector.fill_.assert_called_with(bank)
        slots[1].in_use = True
        with pytest.raises(AssertionError, match="not been consumed"):
            controller._select_async_sched_routing_buffer()


def test_collect_router_recording_gathers_sequence_parallel_rows():
    """Sequence-parallel routing is restored to the global token order."""
    context = _make_async_sched_context(total_request_count=3)
    context.padded_active_token_count = 4
    local_routing = torch.arange(8).reshape(2, 2, 2)
    context.moe_routing_metadata = SimpleNamespace(
        get_routing_indices=mock.Mock(return_value=torch.cat([local_routing, local_routing]))
    )
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=1,
        num_moe_experts=4,
        moe_enable_routing_replay=True,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller._sp_enabled = True
    controller._tp_size = 2
    controller.inference_wrapped_model.tp_group = "tp-group"
    gathered_routing = torch.arange(16).reshape(4, 2, 2)

    with mock.patch(
        "megatron.core.inference.text_generation_controllers.text_generation_controller."
        "gather_from_sequence_parallel_region",
        return_value=gathered_routing,
    ) as gather:
        result = controller._collect_router_recording()

    gather.assert_called_once()
    assert torch.equal(gather.call_args.args[0], local_routing)
    assert gather.call_args.kwargs["group"] == "tp-group"
    assert torch.equal(result, gathered_routing[:3])


def test_dynamic_step_context_init_returns_bookkeeping_event():
    context = _make_async_sched_context()
    input_ids = torch.tensor([[10, 11]])
    position_ids = torch.tensor([[0, 1]])
    context.initialize_attention_state = mock.Mock(return_value="bookkeeping")
    context.current_input_and_position_ids = mock.Mock(return_value=(input_ids, position_ids))
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        symmetric_ar_type=None,
        nccl_all_reduce_for_prefill=False,
        moe_pad_experts_for_cuda_graph_inference=False,
        transformer_impl="transformer_engine",
    )
    controller = _make_async_sched_controller(context, model_config)

    with (
        mock.patch(
            "megatron.core.inference.text_generation_controllers."
            "text_generation_controller.set_moe_metadata_sync"
        ),
        mock.patch(
            "megatron.core.inference.text_generation_controllers.text_generation_controller.range_push"
        ),
        mock.patch(
            "megatron.core.inference.text_generation_controllers.text_generation_controller.range_pop"
        ),
    ):
        returned_input_ids, returned_position_ids, bookkeeping_done_event = (
            controller._dynamic_step_context_init(record_bookkeeping_done_event=True)
        )

    context.initialize_attention_state.assert_called_once_with(
        construct_graph_dimensions=None,
        is_expert_parallel_dummy_cuda_graph_step=False,
        transfer_bookkeeping_to_gpu=True,
        record_bookkeeping_done_event=True,
    )
    assert torch.equal(returned_input_ids, input_ids)
    assert torch.equal(returned_position_ids, position_ids)
    assert bookkeeping_done_event == "bookkeeping"


def test_run_async_sched_prepare_stops_before_bookkeeping_h2d():
    context = _make_async_sched_context()
    controller = _make_async_sched_controller(context)
    input_ids = torch.tensor([[10, 11]])
    position_ids = torch.tensor([[0, 1]])
    call_order = []

    context.prepare_requests = mock.Mock(side_effect=lambda: call_order.append("prepare"))
    controller._dynamic_step_context_init = mock.Mock(
        side_effect=lambda *, transfer_bookkeeping_to_gpu=True: call_order.append(
            f"context_init:{transfer_bookkeeping_to_gpu}"
        )
        or (input_ids, position_ids, None)
    )

    returned_input_ids, returned_position_ids = controller._run_async_sched_prepare()

    context.prepare_requests.assert_called_once_with()
    controller._dynamic_step_context_init.assert_called_once_with(transfer_bookkeeping_to_gpu=False)
    assert torch.equal(returned_input_ids, input_ids)
    assert torch.equal(returned_position_ids, position_ids)
    assert call_order == ["prepare", "context_init:False"]


def test_run_async_sched_publish_bookkeeping_skips_gpu_input_ids():
    context = _make_async_sched_context()
    controller = _make_async_sched_controller(context)

    done_event = controller._run_async_sched_publish_bookkeeping()

    context.transfer_bookkeeping_to_gpu.assert_called_once_with(
        skip_token_input_ids=True, record_done_event=True
    )
    assert done_event == "bookkeeping"


@pytest.mark.parametrize(
    "using_cuda_graph, expected_cuda_graph_request_count", [(False, None), (True, 8)]
)
def test_run_async_sched_forward_records_pending_logits(
    using_cuda_graph, expected_cuda_graph_request_count
):
    context = _make_async_sched_context()
    context.using_cuda_graph_this_step.return_value = using_cuda_graph
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState()
    controller._all_logits_cuda = torch.empty(0)
    controller._dynamic_step_forward_logits = mock.Mock()
    input_ids = torch.tensor([[10, 11]])
    position_ids = torch.tensor([[0, 1]])

    with (
        mock.patch(
            "megatron.core.inference.text_generation_controllers."
            "text_generation_controller.range_push"
        ),
        mock.patch(
            "megatron.core.inference.text_generation_controllers."
            "text_generation_controller.range_pop"
        ),
    ):
        result = controller._run_async_sched_forward(input_ids, position_ids)

    controller._dynamic_step_forward_logits.assert_called_once_with(input_ids, position_ids)
    assert result is None
    assert controller._async_sched_forward.is_valid
    assert (
        controller._async_sched_forward.cuda_graph_request_count
        == expected_cuda_graph_request_count
    )


def test_run_async_sched_forward_records_pending_routing():
    """A real async forward owns routing captured from that same forward."""
    context = _make_async_sched_context()
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=1,
        num_moe_experts=4,
        moe_enable_routing_replay=True,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller._async_sched_forward = AsyncScheduleForwardState()
    controller._dynamic_step_forward_logits = mock.Mock()
    routing_record = mock.Mock()
    controller._capture_async_sched_routing = mock.Mock(return_value=routing_record)
    input_ids = torch.tensor([[10, 11]])
    position_ids = torch.tensor([[0, 1]])

    with (
        mock.patch.object(RouterReplay, "set_global_router_replay_action") as set_action,
        mock.patch(
            "megatron.core.inference.text_generation_controllers."
            "text_generation_controller.range_push"
        ),
        mock.patch(
            "megatron.core.inference.text_generation_controllers."
            "text_generation_controller.range_pop"
        ),
    ):
        controller._run_async_sched_forward(input_ids, position_ids)

    set_action.assert_called_once_with(RouterReplayAction.RECORD, is_mtp_layer=False)
    controller._capture_async_sched_routing.assert_called_once_with()
    assert controller._async_sched_forward.routing_record is routing_record


@pytest.mark.internal
@pytest.mark.parametrize("discard", [False, True])
def test_capture_async_sched_routing_alternates_banks_with_delayed_copy(discard):
    """A delayed transfer survives bank reuse, including discarded pending output.

    Args:
        discard: Whether pending output is dropped rather than published.
    """
    context = _make_async_sched_context(total_request_count=3)
    routing = torch.zeros(2, 3, 2, 2, dtype=torch.int32, device="cuda")
    context.moe_routing_metadata = SimpleNamespace(
        get_routing_indices=lambda bank: routing[bank],
        buffer_index_cuda=torch.zeros(1, dtype=torch.int64, device="cuda"),
    )
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=1,
        num_moe_experts=4,
        moe_enable_routing_replay=True,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller._all_logits_cuda = torch.empty(1, device="cuda")
    controller._async_sched_routing_copy_stream = torch.cuda.Stream()
    controller._async_sched_routing_buffer_slots = [
        _AsyncScheduleRoutingBufferSlot() for _ in range(2)
    ]
    controller._publish_router_recording = mock.Mock()
    controller._select_async_sched_routing_buffer()
    routing[0].fill_(11)
    with torch.cuda.stream(controller._async_sched_routing_copy_stream):
        torch.cuda._sleep(50_000_000)
    first = controller._capture_async_sched_routing()
    first_slot = first.buffer_slot
    first_view = first.cpu_view
    first_event = first.cpu_ready_event
    assert first.gpu_source.data_ptr() == routing[0].data_ptr()

    controller._select_async_sched_routing_buffer()
    routing[1].fill_(22)
    second = controller._capture_async_sched_routing()
    controller._async_sched_forward.set_pending(None, routing_record=first)
    if discard:
        controller._async_sched_forward.clear()
    else:
        controller._publish_async_sched_routing(
            controller._async_sched_forward.take_routing_record()
        )
    assert not first_slot.in_use
    assert first_slot.cpu_ready_event is first_event

    controller._select_async_sched_routing_buffer()
    routing[0].fill_(33)
    torch.cuda.synchronize()
    assert torch.all(first_view == 11)
    assert torch.all(second.cpu_view == 22)
    third = controller._capture_async_sched_routing()
    third.cpu_ready_event.synchronize()
    assert third.buffer_slot is first_slot
    assert third.cpu_view.data_ptr() == first_view.data_ptr()
    assert torch.all(third.cpu_view == 33)
    second.release()
    third.release()


def test_run_async_sched_forward_commits_mamba_prefix_states():
    """A real async forward commits cacheable Mamba states before row resolution."""
    context = _make_async_sched_context()
    context.is_hybrid_model = True
    context.mamba_slot_allocator = SimpleNamespace(commit_intermediate_states=mock.Mock())
    controller = _make_async_sched_controller(context)
    controller._dynamic_step_forward_logits = mock.Mock()

    controller._run_async_sched_forward(torch.tensor([[10, 11]]), torch.tensor([[0, 1]]))

    context.mamba_slot_allocator.commit_intermediate_states.assert_called_once_with()


def test_run_dummy_async_sched_base_step_resets_without_committing_mamba_state():
    context = _make_async_sched_context()
    context.is_hybrid_model = True
    context.mamba_slot_allocator = SimpleNamespace(commit_intermediate_states=mock.Mock())
    controller = _make_async_sched_controller(context)
    input_ids = torch.tensor([[10]])
    position_ids = torch.tensor([[0]])
    controller._dynamic_step_context_init = mock.Mock(return_value=(input_ids, position_ids, None))
    controller._run_dummy_base_forward = mock.Mock()

    result = controller._run_dummy_async_sched_base_step()

    assert result is None
    controller._run_dummy_base_forward.assert_called_once_with(input_ids, position_ids)
    context.mamba_slot_allocator.commit_intermediate_states.assert_not_called()
    context.reset.assert_called_once_with(preserve_prefix_cache=True, preserve_counters=True)


@pytest.mark.parametrize("is_valid", [False, True])
def test_run_async_sched_forward_primer(is_valid):
    context = _make_async_sched_context(total_request_count=2)
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState(is_valid=is_valid)
    input_ids = torch.tensor([[10, 11]])
    position_ids = torch.tensor([[0, 1]])
    controller._dynamic_step_context_init = mock.Mock(
        return_value=(input_ids, position_ids, "bookkeeping")
    )
    controller._run_async_sched_forward = mock.Mock()

    primer_launched, bookkeeping_done_event = controller._run_async_sched_forward_primer()

    assert primer_launched is (not is_valid)
    assert bookkeeping_done_event == (None if is_valid else "bookkeeping")
    if is_valid:
        controller._dynamic_step_context_init.assert_not_called()
        controller._run_async_sched_forward.assert_not_called()
    else:
        controller._dynamic_step_context_init.assert_called_once_with(
            record_bookkeeping_done_event=True
        )
        controller._run_async_sched_forward.assert_called_once_with(input_ids, position_ids)


@pytest.mark.parametrize(
    "mode, expected_order",
    [
        (AsyncScheduleMode.LEGACY, ["init", "base", "mtp"]),
        (AsyncScheduleMode.ASYNC, ["mtp", "init", "base"]),
    ],
)
def test_dummy_forward_matches_mode_forward_order(mode, expected_order):
    """Real and idle EP ranks issue MTP, init and base collectives in the same order.

    Context init can run blocking host-side EP collectives (the NCCL dispatcher's batch
    sync, the token-capacity decode-only sync), so its position relative to the MTP
    passes' MoE collectives must match the real step's: legacy steps run
    init -> forward -> MTP, async steps run the pending forward's MTP before init.
    """
    context = _make_async_sched_context()
    context.config.async_sched_mode = mode
    controller = _make_async_sched_controller(context)
    input_ids = torch.tensor([[1]])
    position_ids = torch.tensor([[0]])
    order = []

    def init(**_):
        order.append("init")
        return input_ids, position_ids, None

    controller._dynamic_step_context_init = mock.Mock(side_effect=init)
    controller._run_dummy_base_forward = mock.Mock(side_effect=lambda *_: order.append("base"))
    controller._run_dummy_serial_mtp_forward = mock.Mock(side_effect=lambda: order.append("mtp"))

    controller.dummy_forward()

    assert order == expected_order
    context.reset.assert_called_once_with(preserve_prefix_cache=True, preserve_counters=True)


@pytest.mark.parametrize(
    "num_speculative_tokens, ep_size, expected_order",
    [(0, 2, ["init", "base"]), (2, 1, ["init", "base"]), (2, 2, ["mtp", "init", "base"])],
)
def test_async_sched_primer_matches_dummy_mtp_order(
    num_speculative_tokens, ep_size, expected_order
):
    """An EP primer inserts dummy MTP collectives only when its peers do, before init.

    Peers with a pending forward run its MTP before their init, so the primer's mirror
    must also precede its init (and any host-side EP sync the init issues).
    """
    context = _make_async_sched_context(total_request_count=1)
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=ep_size,
        num_moe_experts=4 if ep_size > 1 else None,
        moe_enable_routing_replay=False,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller.num_speculative_tokens = num_speculative_tokens
    controller._async_sched_forward = AsyncScheduleForwardState()
    order = []

    def init(**_):
        order.append("init")
        return torch.tensor([[1]]), torch.tensor([[0]]), "bookkeeping"

    controller._dynamic_step_context_init = mock.Mock(side_effect=init)
    controller._run_dummy_serial_mtp_forward = mock.Mock(side_effect=lambda: order.append("mtp"))
    controller._run_async_sched_forward = mock.Mock(side_effect=lambda *_: order.append("base"))

    controller._run_async_sched_forward_primer()

    assert order == expected_order


@pytest.mark.parametrize("graphed", [True, False], ids=["graphed", "eager"])
def test_async_sched_mtp_mirror_pads_experts_by_previous_graph_decision(graphed):
    """Consecutive dummy steps and a primer pad experts as the previous step's init did.

    The mirror runs before its step's init and stands in for the previous forward's MTP,
    which a serving peer runs with the expert padding of its previous init. Padded and
    dropless MoE dispatch issue different collectives (only dropless gathers token counts),
    so the mirror must follow the saved graph decision, not the context's graph flag, which
    the previous dummy step's reset cleared.
    """
    context = _make_async_sched_context(total_request_count=1)
    graph_flag = [False]
    context.using_cuda_graph_this_step = lambda: graph_flag[0]
    context.reset = mock.Mock(side_effect=lambda **_: graph_flag.__setitem__(0, False))
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_enable_routing_replay=False,
        moe_pad_experts_for_cuda_graph_inference=True,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller._unwrapped_model = SimpleNamespace(config=model_config)
    controller.num_speculative_tokens = 2
    controller._moe_dispatch_spans_ranks = lambda: True
    expert_padding = [not graphed]  # Stale, opposite to the decision.
    mirror_padding = []

    def init(**_):
        # As the real init: an EP-synced graph decision, and padding set from it.
        graph_flag[0] = graphed
        controller._mtp_resolved_padded_count = 8 if graphed else None
        expert_padding[0] = graphed
        return torch.tensor([[1]]), torch.tensor([[0]]), None

    controller._dynamic_step_context_init = mock.Mock(side_effect=init)
    controller._run_dummy_base_forward = mock.Mock()
    controller._run_async_sched_forward = mock.Mock()
    controller._run_dummy_serial_mtp_forward = mock.Mock(
        side_effect=lambda: mirror_padding.append(expert_padding[0])
    )
    controller._mtp_resolved_padded_count = 8 if graphed else None

    def set_padding(model, set_to=False, capacity_factor=None):
        assert model is controller._unwrapped_model
        assert capacity_factor == (2.0 if set_to else None)
        expert_padding[0] = set_to

    with mock.patch(
        "megatron.core.inference.text_generation_controllers.text_generation_controller."
        "set_decode_expert_padding",
        side_effect=set_padding,
    ):
        controller.dummy_forward()
        controller.dummy_forward()
        assert not graph_flag[0]  # The real reset clears the flag after every dummy step.
        controller._async_sched_forward = AsyncScheduleForwardState()
        controller._run_async_sched_forward_primer()

    assert mirror_padding == [graphed] * 3


def test_async_sched_router_returns_empty_result_without_active_requests():
    context = _make_async_sched_context(total_request_count=0)
    context.active_token_count = 0
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True, cuda_graph_request_count=8
    )
    controller._validate_async_sched_support_for_step = mock.Mock()

    result = asyncio.run(controller.async_generate_output_tokens_dynamic_batch())

    assert result == DynamicBatchControllerStepResult(
        decode_only=DecodeOnly(consumed=None, launched=None)
    )
    assert not controller._async_sched_forward.is_valid
    assert controller._async_sched_forward.cuda_graph_request_count is None
    controller._validate_async_sched_support_for_step.assert_called_once_with(True)


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_run_async_sched_sample_reuses_gpu_buffer(logits_dtype):
    context = _make_async_sched_context(total_request_count=3)
    controller = _make_async_sched_controller(context)
    routing_record = mock.Mock()
    controller._async_sched_forward.routing_record = routing_record
    controller._all_logits_cuda = torch.zeros(1, 3, 5, dtype=logits_dtype)
    expected_tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
    for idx, token in enumerate(expected_tokens.tolist()):
        controller._all_logits_cuda[0, idx, token] = 10.0

    result = controller._run_async_sched_sample()

    assert result.sampled_tokens_gpu.data_ptr() == controller._sampled_tokens_cuda.data_ptr()
    assert torch.equal(result.sampled_tokens_gpu, expected_tokens)
    assert torch.equal(result.sampled_tokens_cpu_view, expected_tokens)
    controller._sampling.sample_kernel.assert_called_once()
    logits, n, called_context = controller._sampling.sample_kernel.call_args.args
    assert torch.equal(logits, controller._all_logits_cuda.squeeze(0))
    assert n == 3
    assert called_context is context
    sample_kwargs = controller._sampling.sample_kernel.call_args.kwargs
    assert set(sample_kwargs) == {
        "gather_indices",
        "no_top_k",
        "no_top_p",
        "output",
        "sequence_lengths",
    }
    assert sample_kwargs["sequence_lengths"] is None
    assert sample_kwargs["gather_indices"] is None
    assert not sample_kwargs["no_top_k"]
    assert sample_kwargs["no_top_p"]
    assert sample_kwargs["output"].data_ptr() == controller._sampled_tokens_cuda.data_ptr()
    assert result.routing_record is routing_record
    assert controller._async_sched_forward.routing_record is None


def test_async_sched_log_probs_materializes_decode_top_n_without_padding():
    """Async logprobs exclude padded graph rows from top-n results."""
    context = _make_async_sched_context(total_request_count=3)
    context.num_decode_requests = 3
    context.active_request_metadata["return_log_probs"].fill_(True)
    context.active_request_metadata["top_n_logprobs"].copy_(torch.tensor([0, 2, 1]))
    context.calculate_log_probs_tensors = mock.Mock(
        return_value=(
            torch.tensor([-0.1, -0.2, -0.3]),
            torch.tensor(
                [
                    [-4.0, -1.0, -3.0, -2.0],
                    [-0.4, -0.1, -0.3, -0.2],
                    [-2.0, -4.0, -1.0, -3.0],
                    [10.0, 9.0, 8.0, 7.0],
                ]
            ),
        )
    )
    controller = _make_async_sched_controller(context)
    controller._all_logits_cuda = torch.empty(1, 3, 4)
    sampled_tokens = torch.tensor([1, 1, 2])

    gpu_result = controller._run_async_sched_log_probs(
        SimpleNamespace(sampled_tokens_gpu=sampled_tokens, accepted_counts_gpu=None)
    )
    transfer = controller._copy_async_sched_log_probs_to_cpu(gpu_result)
    log_probs, top_n_logprobs = controller._materialize_async_sched_log_probs(transfer)

    assert [values[0] for values in log_probs] == pytest.approx([-0.1, -0.2, -0.3])
    assert set(top_n_logprobs) == {1, 2}
    assert torch.equal(top_n_logprobs[1][0][1], torch.tensor([1, 3]))
    assert torch.equal(top_n_logprobs[2][0][1], torch.tensor([2]))


def test_async_sched_log_probs_materializes_mtp_and_prefill_rows():
    """Async logprobs preserve variable MTP acceptance and prompt row boundaries."""
    context = _make_async_sched_context(total_request_count=3)
    context.config.materialize_only_last_token_logits = False
    context.num_decode_requests = 2
    context.num_prefill_requests = 1
    context.active_token_count = 9
    context.request_query_lengths.copy_(torch.tensor([3, 3, 3]))
    context.gpu_view.request_query_lengths.copy_(torch.tensor([3, 3, 3]))
    context.gpu_view.token_to_input_ids[:9].copy_(torch.tensor([1, 2, 3, 4, 5, 6, 30, 31, 32]))
    context.active_request_metadata["return_log_probs"].fill_(True)
    context.active_request_metadata["top_n_logprobs"].copy_(torch.tensor([0, 0, 2]))
    context.active_request_metadata["skip_prompt_log_probs"].copy_(
        torch.tensor([False, False, True])
    )
    context.calculate_log_probs_tensors = mock.Mock(
        return_value=(
            -torch.arange(1, 10, dtype=torch.float32) / 10,
            torch.arange(36, dtype=torch.float32).view(9, 4),
        )
    )
    controller = _make_async_sched_controller(context)
    controller.num_speculative_tokens = 2
    controller._all_logits_cuda = torch.empty(1, 9, 4)
    controller._accepted_tokens_per_request = torch.tensor([[10, -1], [11, 12], [-1, -1]])
    sample_result = SimpleNamespace(
        sampled_tokens_gpu=torch.tensor([20, 21, 22]), accepted_counts_gpu=torch.tensor([1, 2, 0])
    )

    gpu_result = controller._run_async_sched_log_probs(sample_result)
    transfer = controller._copy_async_sched_log_probs_to_cpu(gpu_result)
    log_probs, top_n_logprobs = controller._materialize_async_sched_log_probs(
        transfer, torch.tensor([1, 2, 0])
    )

    assert log_probs[0] == pytest.approx([-0.1, -0.2])
    assert log_probs[1] == pytest.approx([-0.4, -0.5, -0.6])
    assert log_probs[2] == pytest.approx([-0.7, -0.8, -0.9])
    assert len(top_n_logprobs[2]) == 1
    assert torch.equal(top_n_logprobs[2][0][1], torch.tensor([3, 2]))
    assert torch.equal(
        context.calculate_log_probs_tensors.call_args.args[1],
        torch.tensor([10, 20, 20, 11, 12, 21, 31, 32, 22]),
    )
    assert torch.equal(
        context.calculate_log_probs_tensors.call_args.kwargs["row_to_request"],
        torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2]),
    )


@pytest.mark.internal
def test_run_async_sched_sample_records_gpu_ready_event():
    context = _make_async_sched_context(total_request_count=3)
    controller = _make_async_sched_controller(context)
    controller._all_logits_cuda = torch.zeros(1, 3, 5, device="cuda")
    controller._sampled_tokens_cuda = torch.empty(3, dtype=torch.int64, device="cuda")
    controller._async_sched_sample_gpu_ready_event = mock.Mock()
    controller._copy_async_sched_sample_to_cpu = mock.Mock(
        return_value=(torch.empty(3), None, None, "sample_cpu")
    )

    controller._run_async_sched_sample()

    controller._async_sched_sample_gpu_ready_event.record.assert_called_once_with(
        torch.cuda.current_stream()
    )


def test_select_async_sched_accepted_routing_rows_keeps_prefill_and_accepted_drafts():
    """MTP rewind drops only rejected decode rows from delayed routing publication."""
    context = _make_async_sched_context(total_request_count=3)
    context.request_query_lengths = torch.tensor([3, 2, 3])
    context.request_in_prefill_status_tensor = torch.tensor([0, 1, 0], dtype=torch.bool)
    controller = _make_async_sched_controller(context)
    routing_record = _AsyncScheduleRoutingRecord(
        cpu_view=torch.empty(8, 1, 1, dtype=torch.int32),
        block_ids=torch.arange(8),
        positions=torch.arange(8),
    )
    sample_result = SimpleNamespace(
        routing_record=routing_record, accepted_counts_cpu_view=torch.tensor([1, 0, 0])
    )

    controller._select_async_sched_accepted_routing_rows(sample_result)

    assert routing_record.row_indices.tolist() == [0, 1, 3, 4, 5]


@pytest.mark.internal
def test_synchronize_async_sched_event_handles_cuda_event_and_none():
    controller = _make_async_sched_controller()
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream())
    controller._synchronize_async_sched_event(event)
    controller._synchronize_async_sched_event(None)

    assert isinstance(event, torch.cuda.Event)


@pytest.mark.internal
def test_copy_async_sched_sample_to_cpu_uses_reusable_buffer_and_copy_stream():
    controller = _make_async_sched_controller(_make_async_sched_context(total_request_count=3))
    sampled_tokens_gpu = torch.tensor([1, 2, 3], dtype=torch.int64, device="cuda")
    controller._async_sched_sampled_tokens_cpu_buffer = torch.empty(
        3, dtype=torch.int64, device="cpu", pin_memory=True
    )
    controller._async_sched_sample_gpu_ready_event = torch.cuda.Event()
    controller._async_sched_sample_cpu_ready_event = torch.cuda.Event()
    controller._async_sched_copy_stream = torch.cuda.Stream()
    controller._async_sched_sample_gpu_ready_event.record(torch.cuda.current_stream())

    sampled_tokens_cpu_view, sampled_mtp_tokens_cpu, accepted_tokens_cpu, sample_cpu_ready_event = (
        controller._copy_async_sched_sample_to_cpu(sampled_tokens_gpu)
    )
    sample_cpu_ready_event.synchronize()

    assert (
        sampled_tokens_cpu_view.data_ptr()
        == controller._async_sched_sampled_tokens_cpu_buffer.data_ptr()
    )
    assert torch.equal(sampled_tokens_cpu_view, sampled_tokens_gpu.cpu())
    assert sampled_mtp_tokens_cpu is None
    assert accepted_tokens_cpu is None


@pytest.mark.internal
def test_copy_async_sched_log_probs_to_cpu_uses_reusable_buffers_and_copy_stream():
    """Async logprob D2H copies reuse pinned storage and report completion."""
    context = _make_async_sched_context(total_request_count=3)
    context.num_decode_requests = 3
    context.active_request_metadata["return_log_probs"].fill_(True)
    context.active_request_metadata["top_n_logprobs"].copy_(torch.tensor([0, 2, 1]))
    context.calculate_log_probs_tensors = mock.Mock(
        return_value=(
            torch.tensor([-0.1, -0.2, -0.3], device="cuda"),
            torch.tensor(
                [[-4.0, -1.0, -3.0, -2.0], [-0.4, -0.1, -0.3, -0.2], [-2.0, -4.0, -1.0, -3.0]],
                device="cuda",
            ),
        )
    )
    controller = _make_async_sched_controller(context)
    controller._all_logits_cuda = torch.empty(1, 3, 4, device="cuda")
    controller._async_sched_selected_log_probs_cpu_buffer = torch.empty(
        3, dtype=torch.float32, device="cpu", pin_memory=True
    )
    controller._async_sched_log_probs_gpu_ready_event = torch.cuda.Event()
    controller._async_sched_log_probs_cpu_ready_event = torch.cuda.Event()
    controller._async_sched_copy_stream = torch.cuda.Stream()

    gpu_result = controller._run_async_sched_log_probs(
        SimpleNamespace(
            sampled_tokens_gpu=torch.tensor([1, 1, 2], device="cuda"), accepted_counts_gpu=None
        )
    )
    transfer = controller._copy_async_sched_log_probs_to_cpu(gpu_result)
    transfer.cpu_ready_event.synchronize()
    log_probs, top_n_logprobs = controller._materialize_async_sched_log_probs(transfer)

    assert [values[0] for values in log_probs] == pytest.approx([-0.1, -0.2, -0.3])
    assert torch.equal(top_n_logprobs[1][0][1], torch.tensor([1, 3]))
    assert torch.equal(top_n_logprobs[2][0][1], torch.tensor([2]))


def test_build_async_sched_request_state_uses_resolved_lengths():
    """Resolution tests the accepted output length, not speculative prepared state."""
    context = _make_async_sched_context(total_request_count=2)
    context.get_max_sequence_lengths.return_value = torch.tensor([4, 4])
    controller = _make_async_sched_controller(context)

    _, finished_request_ids, active_mask = controller._build_async_sched_request_state(
        torch.tensor([1, 2]), torch.tensor([3, 4])
    )

    assert active_mask.tolist() == [1, 0]
    assert finished_request_ids.tolist() == [11]


def test_build_async_sched_request_state_keeps_partial_chunk_active():
    """A partial chunk ignores its provisional sample and remains schedulable."""
    context = _make_async_sched_context(total_request_count=3)
    context.chunked_prefill_request_id = 12
    context.get_max_sequence_lengths.return_value = torch.tensor([4, 4, 4])
    controller = _make_async_sched_controller(context)

    _, finished_request_ids, active_mask = controller._build_async_sched_request_state(
        torch.tensor([1, 2, 3]), torch.tensor([3, 4, 4])
    )

    assert active_mask.tolist() == [1, 0, 1]
    assert finished_request_ids.tolist() == [11]


def test_legacy_bookkeeping_keeps_partial_chunk_active():
    """Legacy bookkeeping must not finish a request midway through its prompt."""
    context = _make_async_sched_context(total_request_count=1)
    context.chunked_prefill_request_id = 10
    context.get_index_of_chunked_prefill_request = mock.Mock(return_value=0)
    context.get_active_sequence_lengths.return_value = torch.tensor([3])
    context.get_max_sequence_lengths.return_value = torch.tensor([4])
    context.kv_block_allocator = SimpleNamespace(
        routing_replay=SimpleNamespace(has_data=mock.Mock(return_value=False)),
        enable_handoff_pinning=True,
    )
    context.request_to_kv_block_ids = torch.tensor([[1, 2, -1]], dtype=torch.int32)
    controller = _make_async_sched_controller(context)
    controller._sampled_tokens_cuda[0] = 7

    result = controller._dynamic_step_context_bookkeeping()

    assert result["finished_request_ids"].numel() == 0
    assert result["finished_handoff_block_ids"] == {}
    context.update_requests.assert_called_once()


def test_async_bookkeeping_retains_finished_handoff_state():
    context = _make_async_sched_context(total_request_count=3, paused_request_count=1)
    context.get_max_sequence_lengths.return_value = torch.tensor([10, 10])
    context.kv_block_allocator = SimpleNamespace(
        enable_handoff_pinning=True,
        retain_memory_blocks=mock.Mock(),
        routing_replay=SimpleNamespace(has_data=mock.Mock(return_value=False)),
    )
    context.request_to_kv_block_ids = torch.tensor(
        [[8, 9, -1], [10, 11, -1], [12, 13, -1]], dtype=torch.int32
    )
    controller = _make_async_sched_controller(context)
    sample_result = SimpleNamespace(
        sampled_tokens_cpu_view=torch.tensor([99, 7]),
        sampled_mtp_tokens_cpu_view=None,
        accepted_tokens_cpu_view=None,
        routing_record=None,
    )

    result = controller._run_async_sched_update_requests(
        sample_result, resolved_sequence_lengths=torch.tensor([3, 3])
    )

    assert result.finished_handoff_block_ids == {11: [10, 11]}
    assert result.finished_handoff_ssm_slots == {}
    assert result.finished_handoff_decode_tokens == {11: [99]}
    context.kv_block_allocator.retain_memory_blocks.assert_called_once_with([10, 11])


def test_finished_hybrid_handoff_detaches_live_ssm_slot():
    context = _make_async_sched_context(total_request_count=2)
    context.is_hybrid_model = True
    context.kv_block_allocator = SimpleNamespace(
        enable_handoff_pinning=True, retain_memory_blocks=mock.Mock()
    )
    context.request_to_kv_block_ids = torch.tensor([[10, 11, -1], [12, 13, -1]], dtype=torch.int32)
    context.mamba_metadata = SimpleNamespace(detach_state_slot=mock.Mock(return_value=7))
    controller = _make_async_sched_controller(context)

    blocks, ssm_slots, decode_tokens = controller._collect_finished_handoff_state(
        torch.tensor([1]), torch.tensor([91, 92]), None
    )

    assert blocks == {11: [12, 13]}
    assert ssm_slots == {11: 7}
    assert decode_tokens == {11: [92]}
    context.mamba_metadata.detach_state_slot.assert_called_once_with(1)


@pytest.mark.parametrize(
    "committed_blocks,reserve_blocks",
    [(2, 0), (1, 1), (1, 2)],
    ids=["no-reserve", "one-reserve", "two-reserves"],
)
def test_finished_handoff_keeps_only_committed_blocks(committed_blocks, reserve_blocks):
    """Handoff pins the committed main KV span, excluding all draft-only lookahead."""
    context = _make_async_sched_context(total_request_count=2)
    context.kv_block_allocator = SimpleNamespace(
        enable_handoff_pinning=True, retain_memory_blocks=mock.Mock()
    )
    context.request_to_kv_block_ids = torch.tensor(
        [
            [10, 11, -1],
            list(range(12, 12 + committed_blocks + reserve_blocks))
            + [-1] * (3 - committed_blocks - reserve_blocks),
        ],
        dtype=torch.int32,
    )
    context.request_kv_length_offsets[1] = (committed_blocks - 1) * context.block_size_tokens
    controller = _make_async_sched_controller(context)

    blocks, _, _ = controller._collect_finished_handoff_state(
        torch.tensor([1]), torch.tensor([91, 92]), None
    )

    expected = list(range(12, 12 + committed_blocks))
    assert blocks == {11: expected}
    context.kv_block_allocator.retain_memory_blocks.assert_called_once_with(expected)


@pytest.mark.parametrize("reserve_blocks", [1, 2])
def test_finished_routing_blocks_drop_the_speculative_reserve(reserve_blocks):
    """Routing reconstruction aborts on any block without stored routing.

    The main model never writes into the reserve, so it has no routing, and
    `reconstruct_routing_from_blocks` tests `routing is None` before its `remaining <= 0`
    break. Shipping the reserve therefore turns the whole reconstruction into None and silently
    drops `moe_topk_indices` from the response.
    """
    context = _make_async_sched_context(total_request_count=2)
    context.kv_block_allocator = SimpleNamespace(
        routing_replay=SimpleNamespace(has_data=mock.Mock(return_value=True)),
        enable_handoff_pinning=False,
    )
    context.request_to_kv_block_ids = torch.tensor(
        [[10, 11] + [-1] * (reserve_blocks - 1), list(range(12, 13 + reserve_blocks))],
        dtype=torch.int32,
    )
    context.request_kv_length_offsets[1] = 0
    context.get_max_sequence_lengths.return_value = torch.tensor([3, 3])
    # No chunked request in flight, so no finished row is filtered back out.
    context.get_index_of_chunked_prefill_request = mock.Mock(return_value=-1)
    controller = _make_async_sched_controller(context)
    controller._sampled_tokens_cuda[:2] = torch.tensor([99, 99])

    result = controller._dynamic_step_context_bookkeeping()

    assert result["finished_routing_block_ids"] == {10: [10, 11], 11: [12]}


@pytest.mark.parametrize(
    "termination_ids, stop_word_finished_ids, expected_finished_routing_block_ids",
    [([99, 99, 99], set(), {}), ([99, 2, 99], set(), {11: [41]}), ([99, 99, 99], {11}, {11: [41]})],
)
def test_run_async_sched_resolve_compacts_without_forward_sync(
    termination_ids, stop_word_finished_ids, expected_finished_routing_block_ids
):
    sample_tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
    context = _make_async_sched_context(total_request_count=3)
    context.request_metadata["termination_id"] = torch.tensor(termination_ids)
    controller = _make_async_sched_controller(context)
    context.kv_block_allocator.routing_replay.has_data.return_value = True
    context.request_to_kv_block_ids = torch.tensor([[40], [41], [42]])
    controller._synchronize_async_sched_event = mock.Mock()
    controller._get_stop_word_finished_ids_callback = mock.Mock(return_value=stop_word_finished_ids)

    expected_mask = (sample_tokens != context.request_metadata["termination_id"]).byte()
    for request_idx, request_id in enumerate(context.request_ids.tolist()):
        if request_id in stop_word_finished_ids:
            expected_mask[request_idx] = 0
    expected_finished_ids = context.request_ids[expected_mask == 0].clone()
    expected_survivor_idxs = torch.nonzero(expected_mask, as_tuple=True)[0]
    context.resolve_requests = mock.Mock(
        return_value=(expected_finished_ids, expected_survivor_idxs)
    )

    controller._compact_async_sched_forward = mock.Mock()

    sample_result = SimpleNamespace(
        sampled_tokens_cpu_view=sample_tokens,
        sampled_mtp_tokens_cpu_view=None,
        accepted_tokens_cpu_view=None,
        routing_record=None,
    )
    result = controller._run_async_sched_resolve(
        sample_result, context.get_active_sequence_lengths() + 1
    )

    assert torch.equal(result.sampled_tokens_cpu, sample_tokens)
    assert not hasattr(result, "compaction_done_event")
    controller._synchronize_async_sched_event.assert_not_called()
    assert torch.equal(result.survivor_idxs, expected_survivor_idxs)
    assert result.finished_routing_block_ids == expected_finished_routing_block_ids
    controller._compact_async_sched_forward.assert_called_once_with(expected_survivor_idxs)
    context.commit_sampled_tokens.assert_not_called()
    context.resolve_requests.assert_called_once()
    assert torch.equal(context.resolve_requests.call_args.args[0], expected_mask)
    controller._get_stop_word_finished_ids_callback.assert_called_once_with([10, 11, 12])


def test_async_sched_step_overlap_order():
    """Logprob transfer overlaps after current-logit GPU work is queued."""
    sample_tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
    sampled_tokens_cpu = sample_tokens.clone()
    input_ids = torch.tensor([[101, 102, 103]])
    position_ids = torch.tensor([[0, 1, 2]])
    context = _make_async_sched_context(total_request_count=3)
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True, cuda_graph_request_count=7
    )
    call_order = []

    controller._synchronize_async_sched_event = mock.Mock(
        side_effect=lambda event: call_order.append(f"wait:{event}")
    )
    controller._run_async_sched_prepare = mock.Mock(
        side_effect=lambda: call_order.append("prepare") or (input_ids, position_ids)
    )
    controller._run_async_sched_sample = mock.Mock(
        side_effect=lambda **_kwargs: call_order.append("sample")
        or SimpleNamespace(
            sampled_tokens_gpu=sample_tokens,
            sampled_tokens_cpu_view=sampled_tokens_cpu,
            sampled_mtp_tokens_gpu=None,
            sampled_mtp_tokens_cpu_view=None,
            accepted_tokens_cpu_view=None,
            sample_cpu_ready_event="sample",
        )
    )
    context.copy_async_sched_sample_to_forward = mock.Mock(
        side_effect=lambda _: call_order.append("copy_input")
    )
    log_probs_gpu_result = object()
    log_probs_transfer = SimpleNamespace(cpu_ready_event="log_probs")
    controller._run_async_sched_log_probs = mock.Mock(
        side_effect=lambda _: call_order.append("log_probs") or log_probs_gpu_result
    )
    controller._copy_async_sched_log_probs_to_cpu = mock.Mock(
        side_effect=lambda _: call_order.append("copy_log_probs") or log_probs_transfer
    )
    controller._materialize_async_sched_log_probs = mock.Mock(
        side_effect=lambda *_: call_order.append("materialize_log_probs")
        or ([[0.1], [0.2], [0.3]], None)
    )
    context.commit_sampled_tokens = mock.Mock(side_effect=lambda *_: call_order.append("commit"))
    controller._run_async_sched_publish_bookkeeping = mock.Mock(
        side_effect=lambda: call_order.append("publish") or "bookkeeping"
    )
    controller._run_async_sched_forward = mock.Mock(
        side_effect=lambda *_: call_order.append("forward")
    )
    controller._run_async_sched_resolve = mock.Mock(
        side_effect=lambda *_, **_kwargs: call_order.append("resolve")
        or SimpleNamespace(
            sampled_tokens_cpu=sampled_tokens_cpu,
            accepted_tokens_cpu=None,
            active_request_ids=context.request_ids.long(),
            finished_request_ids=torch.tensor([11], dtype=torch.int32),
            survivor_idxs=torch.tensor([0, 2]),
            newly_paused_request_ids=None,
            evict_request_ids=None,
            finished_handoff_block_ids={},
            finished_handoff_ssm_slots={},
            finished_handoff_decode_tokens={},
            finished_routing_block_ids={},
            log_probs_result=None,
        )
    )

    async def yield_to_event_loop(_delay):
        call_order.append("yield")

    with mock.patch(
        "megatron.core.inference.text_generation_controllers."
        "text_generation_controller.asyncio.sleep",
        side_effect=yield_to_event_loop,
    ):
        result = asyncio.run(controller._run_async_sched_step_overlap())

    assert result.output["sample"].tolist() == sample_tokens.tolist()
    assert result.decode_only == DecodeOnly(consumed=True, launched=True)
    assert result.output["log_probs"] == [[0.1], [0.2], [0.3]]
    assert result.output["cuda_graph_request_count"] == 7
    assert context.async_sched_step_count == 1
    assert context.async_sched_compaction_step_count == 1
    assert call_order == [
        "prepare",
        "sample",
        "copy_input",
        "log_probs",
        "copy_log_probs",
        "publish",
        "forward",
        "wait:sample",
        "wait:bookkeeping",
        "resolve",
        "commit",
        "wait:log_probs",
        "materialize_log_probs",
        "yield",
    ]
    assert torch.equal(
        context.commit_sampled_tokens.call_args.args[0], sampled_tokens_cpu[torch.tensor([0, 2])]
    )


@pytest.mark.parametrize(
    "termination_ids, expected_mask, expected_finished_ids, expected_survivor_idxs, "
    "expected_compaction_count",
    [
        ([99, 99, 99], [1, 1, 1], [], [0, 1, 2], 0),
        ([99, 2, 99], [1, 0, 1], [11], [0, 2], 1),
        ([1, 99, 99], [0, 1, 1], [10], [2, 1], 1),
        ([1, 2, 3], [0, 0, 0], [10, 11, 12], [], 1),
    ],
)
def test_async_sched_step_wires_sampling_through_resolution(
    termination_ids,
    expected_mask,
    expected_finished_ids,
    expected_survivor_idxs,
    expected_compaction_count,
):
    context = _make_async_sched_context(total_request_count=3)
    context.request_metadata["termination_id"] = torch.tensor(termination_ids)
    context.resolve_requests.side_effect = lambda mask: (
        context.request_ids[mask == 0].clone(),
        torch.tensor(expected_survivor_idxs, dtype=torch.long),
    )
    controller = _make_async_sched_controller(context)
    controller._all_logits_cuda = torch.zeros(1, 3, 5)
    sampled_tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
    for row, token in enumerate(sampled_tokens.tolist()):
        controller._all_logits_cuda[0, row, token] = 10.0

    input_ids_gpu_view = torch.empty(3, dtype=torch.int64)
    position_ids_gpu_view = torch.empty(3, dtype=torch.int64)
    controller._run_async_sched_prepare = mock.Mock(
        return_value=(input_ids_gpu_view, position_ids_gpu_view)
    )
    controller._run_async_sched_publish_bookkeeping = mock.Mock(return_value=None)
    controller._synchronize_async_sched_event = mock.Mock()

    def run_forward(*_args):
        controller._async_sched_forward.set_pending(None)

    controller._run_async_sched_forward = mock.Mock(side_effect=run_forward)

    step_result = asyncio.run(controller._run_async_sched_step_overlap())
    result = step_result.output

    assert torch.equal(result["sample"], sampled_tokens)
    assert result["finished_request_ids"].tolist() == expected_finished_ids
    context.copy_async_sched_sample_to_forward.assert_called_once()
    assert torch.equal(context.copy_async_sched_sample_to_forward.call_args.args[0], sampled_tokens)
    context.commit_sampled_tokens.assert_called_once()
    assert torch.equal(
        context.commit_sampled_tokens.call_args.args[0],
        sampled_tokens[torch.tensor(expected_survivor_idxs, dtype=torch.long)],
    )
    assert context.resolve_requests.call_args.args[0].tolist() == expected_mask
    assert context.async_sched_step_count == 1
    assert context.async_sched_compaction_step_count == expected_compaction_count


@pytest.mark.single_rank
@pytest.mark.internal
def test_async_overlap_seed_uses_pending_logits_positions():
    """Preparing the next forward must not change the pending token's RNG draw."""
    context = _make_async_sched_context(total_request_count=3)
    context.config.num_speculative_tokens = 0
    context.active_request_metadata["seed"] = torch.tensor([91, 92, 93])
    context.active_request_metadata["top_k"].zero_()
    context.active_request_metadata["is_greedy"].zero_()
    context.gpu_view.is_greedy.zero_()
    context.get_active_sequence_lengths = lambda: (
        context.request_kv_length_offsets + context.request_query_lengths
    )
    pending_positions = context.get_active_sequence_lengths().clone()
    controller = _make_async_sched_controller(context)
    controller._all_logits_cuda = torch.randn(
        1, 3, 97, device="cuda", generator=torch.Generator(device="cuda").manual_seed(17)
    )
    controller._sampled_tokens_cuda = torch.empty(3, dtype=torch.int64, device="cuda")
    controller._async_sched_sampled_tokens_cpu_buffer = torch.empty(
        3, dtype=torch.int64, pin_memory=True
    )
    controller._async_sched_sample_gpu_ready_event = torch.cuda.Event()
    controller._async_sched_sample_cpu_ready_event = torch.cuda.Event()
    controller._async_sched_copy_stream = torch.cuda.Stream()
    sampler = TorchSampling.__new__(TorchSampling)
    sampler._rng = torch.Generator(device="cuda").manual_seed(18)
    sampler._vocab_size = 97
    controller._sampling = sampler
    expected = sampler.sample_kernel(
        controller._all_logits_cuda[0], 3, context, no_top_k=True, no_top_p=True
    )
    sampler.sample_kernel = mock.Mock(wraps=sampler.sample_kernel)

    def prepare_successor():
        context.request_kv_length_offsets.add_(context.request_query_lengths)
        return torch.empty(3, dtype=torch.int64), torch.empty(3, dtype=torch.int64)

    controller._run_async_sched_prepare = mock.Mock(side_effect=prepare_successor)
    controller._run_async_sched_publish_bookkeeping = mock.Mock(return_value=None)
    controller._run_async_sched_forward = mock.Mock()

    result = asyncio.run(controller._run_async_sched_step_overlap())

    assert torch.equal(context.get_active_sequence_lengths(), pending_positions + 1)
    assert torch.equal(
        sampler.sample_kernel.call_args.kwargs["sequence_lengths"], pending_positions
    )
    assert torch.equal(result.output["sample"], expected.cpu())


def test_async_sched_step_yields_after_resolution_outside_inference_mode():
    context = _make_async_sched_context(total_request_count=1)
    controller = _make_async_sched_controller(context)
    sampled_tokens = torch.tensor([1], dtype=torch.int64)
    controller._run_async_sched_prepare = mock.Mock(
        return_value=(torch.empty(1, dtype=torch.int64), torch.empty(1, dtype=torch.int64))
    )
    controller._run_async_sched_sample = mock.Mock(
        return_value=SimpleNamespace(
            sampled_tokens_gpu=sampled_tokens,
            sampled_tokens_cpu_view=sampled_tokens,
            sampled_mtp_tokens_gpu=None,
            sampled_mtp_tokens_cpu_view=None,
            accepted_tokens_cpu_view=None,
            sample_cpu_ready_event=None,
        )
    )
    controller._run_async_sched_publish_bookkeeping = mock.Mock(return_value=None)
    controller._run_async_sched_forward = mock.Mock(return_value=None)
    controller._run_async_sched_resolve = mock.Mock(
        return_value=SimpleNamespace(
            sampled_tokens_cpu=sampled_tokens,
            accepted_tokens_cpu=None,
            active_request_ids=context.request_ids.long(),
            finished_request_ids=torch.empty(0, dtype=torch.int32),
            survivor_idxs=torch.tensor([0]),
            newly_paused_request_ids=None,
            evict_request_ids=None,
            finished_handoff_block_ids={},
            finished_handoff_ssm_slots={},
            finished_handoff_decode_tokens={},
            finished_routing_block_ids={},
            log_probs_result=None,
        )
    )
    observed = []

    async def run_step():
        asyncio.get_running_loop().call_soon(
            lambda: observed.append(
                (context.async_sched_step_count, torch.is_inference_mode_enabled())
            )
        )
        return await controller._run_async_sched_step_overlap()

    result = asyncio.run(run_step()).output

    assert result["sample"].tolist() == [1]
    assert observed == [(1, False)]


def test_async_sched_initial_no_overlap_step_launches_primer_only():
    """Initial admission launches one primer and returns across the engine boundary."""
    context = _make_async_sched_context(total_request_count=0)
    context.active_token_count = 0
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState()
    call_order = []

    def admit_request():
        call_order.append("admit")
        context.total_request_count = 1
        context.active_token_count = 4
        context.num_prefill_requests = 1

    controller._run_async_sched_forward_primer = mock.Mock(
        side_effect=lambda: call_order.append("primer") or (True, "bookkeeping")
    )
    controller._synchronize_async_sched_event = mock.Mock(
        side_effect=lambda event: call_order.append(f"wait:{event}")
    )

    result = asyncio.run(
        controller._run_async_sched_step_no_overlap(schedule_waiting_requests=admit_request)
    )

    assert result == DynamicBatchControllerStepResult(
        decode_only=DecodeOnly(consumed=None, launched=False), primer_only=True
    )
    assert call_order == ["admit", "primer", "wait:bookkeeping"]
    assert context.async_sched_step_count == 0


def test_async_sched_no_overlap_admission_can_finish_without_launching_a_primer():
    """An admission callback may resolve its request without adding model work."""

    context = _make_async_sched_context(total_request_count=0)
    context.active_token_count = 0
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState()
    admit_request = mock.Mock()
    controller._run_async_sched_forward_primer = mock.Mock()

    result = asyncio.run(
        controller._run_async_sched_step_no_overlap(schedule_waiting_requests=admit_request)
    )

    assert result == DynamicBatchControllerStepResult(
        decode_only=DecodeOnly(consumed=None, launched=None)
    )
    admit_request.assert_called_once_with()
    controller._run_async_sched_forward_primer.assert_not_called()


def test_run_async_sched_update_requests_preserves_pre_update_output():
    """Legacy bookkeeping may reorder working samples without corrupting step output."""
    context = _make_async_sched_context(total_request_count=3, paused_request_count=1)
    context.request_metadata["termination_id"] = torch.tensor([99, 99, 2])
    context.get_max_sequence_lengths.return_value = torch.tensor([10, 10])
    controller = _make_async_sched_controller(context)
    sampled_tokens = torch.tensor([1, 2])
    sampled_mtp_tokens = torch.tensor([[3, 4], [5, 6]])
    accepted_tokens = torch.tensor([7, 8])
    sample_result = SimpleNamespace(
        sampled_tokens_cpu_view=sampled_tokens,
        sampled_mtp_tokens_cpu_view=sampled_mtp_tokens,
        accepted_tokens_cpu_view=accepted_tokens,
        routing_record=None,
    )

    def update_requests(active_mask, mutable_samples, mutable_mtp_samples):
        assert active_mask.tolist() == [1, 0]
        mutable_samples.fill_(-1)
        mutable_mtp_samples.fill_(-1)
        return {
            "newly_paused_request_ids": torch.tensor([11]),
            "evict_request_ids": torch.tensor([10]),
        }

    context.update_requests.side_effect = update_requests

    result = controller._run_async_sched_update_requests(
        sample_result, resolved_sequence_lengths=torch.tensor([4, 4])
    )

    assert result.active_request_ids.tolist() == [11, 12]
    assert result.finished_request_ids.tolist() == [12]
    assert result.sampled_tokens_cpu.tolist() == [1, 2]
    assert result.accepted_tokens_cpu.tolist() == [7, 8]
    assert result.newly_paused_request_ids.tolist() == [11]
    assert result.evict_request_ids.tolist() == [10]
    assert sampled_tokens.tolist() == [1, 2]
    assert sampled_mtp_tokens.tolist() == [[3, 4], [5, 6]]


@pytest.mark.parametrize(
    "consumed_prefill_requests, launched_prefill_requests", [(1, 0), (1, 1), (0, 0), (0, 1)]
)
def test_async_sched_no_overlap_updates_before_admission(
    consumed_prefill_requests, launched_prefill_requests
):
    """No-overlap classifies consumed and launched work around lifecycle updates."""
    context = _make_async_sched_context(total_request_count=2)
    context.num_prefill_requests = consumed_prefill_requests
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True, cuda_graph_request_count=7
    )
    sampled_tokens = torch.tensor([1, 2])
    sample_result = SimpleNamespace(
        sampled_tokens_gpu=sampled_tokens,
        sampled_tokens_cpu_view=sampled_tokens,
        sampled_mtp_tokens_gpu=None,
        sampled_mtp_tokens_cpu_view=None,
        accepted_tokens_cpu_view=None,
        sample_cpu_ready_event="sample",
    )
    request_result = SimpleNamespace(
        sampled_tokens_cpu=sampled_tokens,
        accepted_tokens_cpu=None,
        active_request_ids=context.request_ids.long(),
        finished_request_ids=torch.tensor([11]),
        survivor_idxs=None,
        newly_paused_request_ids=torch.tensor([10]),
        evict_request_ids=torch.tensor([11]),
        finished_handoff_block_ids={},
        finished_handoff_ssm_slots={},
        finished_handoff_decode_tokens={},
        finished_routing_block_ids={},
        log_probs_result=None,
    )
    input_ids = torch.empty(1, dtype=torch.int64)
    position_ids = torch.empty(1, dtype=torch.int64)
    call_order = []

    controller._synchronize_async_sched_event = mock.Mock(
        side_effect=lambda event: call_order.append(f"wait:{event}")
    )
    controller._run_async_sched_sample = mock.Mock(
        side_effect=lambda: call_order.append("sample") or sample_result
    )

    def update_request_state(*_args, **_kwargs):
        call_order.append("update")
        context.num_prefill_requests = launched_prefill_requests
        return request_result

    controller._run_async_sched_update_requests = mock.Mock(side_effect=update_request_state)
    log_probs_gpu_result = object()
    log_probs_transfer = SimpleNamespace(cpu_ready_event="log_probs")
    controller._run_async_sched_log_probs = mock.Mock(
        side_effect=lambda _: call_order.append("log_probs") or log_probs_gpu_result
    )
    controller._copy_async_sched_log_probs_to_cpu = mock.Mock(
        side_effect=lambda _: call_order.append("copy_log_probs") or log_probs_transfer
    )
    controller._materialize_async_sched_log_probs = mock.Mock(
        side_effect=lambda *_: call_order.append("materialize_log_probs") or ([[0.1], [0.2]], None)
    )
    controller._dynamic_step_context_init = mock.Mock(
        side_effect=lambda: call_order.append("context_init") or (input_ids, position_ids, None)
    )
    controller._run_async_sched_forward = mock.Mock(
        side_effect=lambda *_: call_order.append("forward")
    )

    async def yield_to_event_loop(_delay):
        call_order.append("yield")

    with mock.patch(
        "megatron.core.inference.text_generation_controllers."
        "text_generation_controller.asyncio.sleep",
        side_effect=yield_to_event_loop,
    ):
        result = asyncio.run(
            controller._run_async_sched_step_no_overlap(
                schedule_waiting_requests=lambda: call_order.append("admit")
            )
        )

    assert result.output["sample"].tolist() == [1, 2]
    assert result.output["newly_paused_request_ids"].tolist() == [10]
    assert result.output["evict_request_ids"].tolist() == [11]
    assert result.decode_only == DecodeOnly(
        consumed=consumed_prefill_requests == 0, launched=launched_prefill_requests == 0
    )
    assert result.output["log_probs"] == [[0.1], [0.2]]
    assert call_order == [
        "sample",
        "log_probs",
        "copy_log_probs",
        "wait:sample",
        "update",
        "admit",
        "context_init",
        "forward",
        "wait:log_probs",
        "materialize_log_probs",
        "yield",
    ]
    context.resolve_requests.assert_not_called()
    context.prepare_requests.assert_not_called()
    context.commit_sampled_tokens.assert_not_called()


def test_async_sched_no_overlap_finishes_with_matching_ep_base_forward():
    """A rank that resolves its last request still matches the peer base collective."""
    context = _make_async_sched_context(total_request_count=1)
    context.num_prefill_requests = 1
    model_config = SimpleNamespace(
        params_dtype=torch.float32,
        expert_model_parallel_size=2,
        num_moe_experts=4,
        moe_enable_routing_replay=False,
    )
    controller = _make_async_sched_controller(context, model_config)
    controller._async_sched_forward = AsyncScheduleForwardState(is_valid=True)
    sampled_tokens = torch.tensor([1])
    sample_result = SimpleNamespace(
        sampled_tokens_gpu=sampled_tokens,
        sampled_tokens_cpu_view=sampled_tokens,
        sampled_mtp_tokens_gpu=None,
        sampled_mtp_tokens_cpu_view=None,
        accepted_tokens_cpu_view=None,
        sample_cpu_ready_event=None,
    )
    request_result = SimpleNamespace(
        sampled_tokens_cpu=sampled_tokens,
        accepted_tokens_cpu=None,
        active_request_ids=context.request_ids.long(),
        finished_request_ids=context.request_ids.clone(),
        survivor_idxs=None,
        newly_paused_request_ids=None,
        evict_request_ids=None,
        finished_handoff_block_ids={},
        finished_handoff_ssm_slots={},
        finished_handoff_decode_tokens={},
        finished_routing_block_ids={},
        log_probs_result=None,
    )
    controller._run_async_sched_sample = mock.Mock(return_value=sample_result)
    controller._synchronize_async_sched_event = mock.Mock()

    def update_last_request(*_args, **_kwargs):
        context.total_request_count = 0
        context.active_token_count = 0
        return request_result

    controller._run_async_sched_update_requests = mock.Mock(side_effect=update_last_request)
    controller._run_dummy_async_sched_base_step = mock.Mock()
    controller._run_async_sched_forward = mock.Mock()

    result = asyncio.run(
        controller._run_async_sched_step_no_overlap(schedule_waiting_requests=None)
    )

    assert result.output["finished_request_ids"].tolist() == [10]
    controller._run_dummy_async_sched_base_step.assert_called_once_with()
    controller._run_async_sched_forward.assert_not_called()


def test_async_sched_mtp_overlap_step_order():
    """MTP verification and rewind precede prepare while forward precedes resolve."""
    context = _make_async_sched_context(total_request_count=3)
    controller = _make_async_sched_controller(context)
    controller.num_speculative_tokens = 2
    controller._async_sched_forward = AsyncScheduleForwardState(
        is_valid=True, cuda_graph_request_count=7
    )
    sampled_tokens = torch.tensor([1, 4, 7])
    sampled_mtp_tokens = torch.tensor([[2, 5, 8], [3, 6, 9]])
    accepted_tokens = torch.tensor([9, 10, 11])
    sample_result = SimpleNamespace(
        sampled_tokens_gpu=sampled_tokens,
        sampled_tokens_cpu_view=sampled_tokens,
        sampled_mtp_tokens_gpu=sampled_mtp_tokens,
        sampled_mtp_tokens_cpu_view=sampled_mtp_tokens,
        accepted_tokens_cpu_view=accepted_tokens,
        accepted_counts_cpu_view=torch.tensor([1, 1, 1]),
        sample_cpu_ready_event="sample",
    )
    resolve_result = SimpleNamespace(
        sampled_tokens_cpu=sampled_tokens,
        accepted_tokens_cpu=accepted_tokens,
        active_request_ids=context.request_ids.long(),
        finished_request_ids=torch.empty(0, dtype=torch.int32),
        survivor_idxs=torch.tensor([2, 1]),
        newly_paused_request_ids=None,
        evict_request_ids=None,
        finished_handoff_block_ids={},
        finished_handoff_ssm_slots={},
        finished_handoff_decode_tokens={},
        finished_routing_block_ids={},
        log_probs_result=None,
    )
    input_ids = torch.empty(9, dtype=torch.int64)
    position_ids = torch.empty(9, dtype=torch.int64)
    call_order = []

    controller._run_async_sched_sample_mtp = mock.Mock(
        side_effect=lambda: call_order.append("sample_mtp") or sample_result
    )
    controller._run_async_sched_mtp_rewind = mock.Mock(
        side_effect=lambda *_args, **_kwargs: call_order.append("rewind")
    )
    log_probs_gpu_result = object()
    log_probs_transfer = SimpleNamespace(cpu_ready_event="log_probs")
    controller._run_async_sched_log_probs = mock.Mock(
        side_effect=lambda _: call_order.append("log_probs") or log_probs_gpu_result
    )
    controller._copy_async_sched_log_probs_to_cpu = mock.Mock(
        side_effect=lambda _: call_order.append("copy_log_probs") or log_probs_transfer
    )
    controller._materialize_async_sched_log_probs = mock.Mock(
        side_effect=lambda *_: call_order.append("materialize_log_probs")
        or ([[0.1], [0.2], [0.3]], None)
    )
    controller._run_async_sched_prepare = mock.Mock(
        side_effect=lambda: call_order.append("prepare") or (input_ids, position_ids)
    )
    context.copy_async_sched_sample_to_forward = mock.Mock(
        side_effect=lambda *_: call_order.append("copy_input")
    )
    controller._run_async_sched_publish_bookkeeping = mock.Mock(
        side_effect=lambda: call_order.append("publish") or "bookkeeping"
    )
    controller._run_async_sched_forward = mock.Mock(
        side_effect=lambda *_: call_order.append("forward")
    )
    controller._synchronize_async_sched_event = mock.Mock(
        side_effect=lambda event: call_order.append(f"wait:{event}")
    )
    context.commit_sampled_tokens = mock.Mock(side_effect=lambda *_: call_order.append("commit"))
    controller._run_async_sched_resolve = mock.Mock(
        side_effect=lambda *_, **_kwargs: call_order.append("resolve") or resolve_result
    )

    result = asyncio.run(controller._run_async_sched_step_overlap_mtp())

    assert result.output["accepted_tokens"].tolist() == [9, 10, 11]
    assert result.decode_only == DecodeOnly(consumed=True, launched=True)
    assert result.output["log_probs"] == [[0.1], [0.2], [0.3]]
    assert call_order == [
        "sample_mtp",
        "rewind",
        "log_probs",
        "copy_log_probs",
        "prepare",
        "copy_input",
        "publish",
        "forward",
        "wait:sample",
        "wait:bookkeeping",
        "resolve",
        "commit",
        "wait:log_probs",
        "materialize_log_probs",
    ]
    committed_tokens, committed_mtp_tokens = context.commit_sampled_tokens.call_args.args
    assert torch.equal(committed_tokens, torch.tensor([7, 4]))
    assert torch.equal(committed_mtp_tokens, torch.tensor([[8, 5], [9, 6]]))


@pytest.mark.parametrize(
    "mode, run_async_overlap, has_pending_logits, num_speculative_tokens, "
    "expected_method, expected_output",
    [
        (AsyncScheduleMode.LEGACY, None, True, 0, "legacy", "legacy"),
        (AsyncScheduleMode.ASYNC, False, True, 0, "no_overlap", "no_overlap"),
        (AsyncScheduleMode.ASYNC, True, False, 0, "no_overlap", "no_overlap"),
        (AsyncScheduleMode.ASYNC, True, True, 0, "overlap", "overlap"),
        (AsyncScheduleMode.ASYNC, True, True, 2, "overlap_mtp", "overlap_mtp"),
    ],
)
def test_async_generate_output_tokens_dynamic_batch_routes(
    mode,
    run_async_overlap,
    has_pending_logits,
    num_speculative_tokens,
    expected_method,
    expected_output,
):
    context = _make_async_sched_context()
    context.config.async_sched_mode = mode
    controller = _make_async_sched_controller(context)
    controller._async_sched_forward.is_valid = has_pending_logits
    controller.num_speculative_tokens = num_speculative_tokens
    controller._validate_async_sched_support_for_step = mock.Mock()
    controller._run_legacy_step = mock.AsyncMock(
        return_value=DynamicBatchControllerStepResult(
            decode_only=DecodeOnly(consumed=True, launched=True), output="legacy"
        )
    )
    controller._run_async_sched_step_no_overlap = mock.AsyncMock(
        return_value=DynamicBatchControllerStepResult(
            decode_only=DecodeOnly(consumed=False, launched=True), output="no_overlap"
        )
    )
    controller._run_async_sched_step_overlap = mock.AsyncMock(
        return_value=DynamicBatchControllerStepResult(
            decode_only=DecodeOnly(consumed=True, launched=True), output="overlap"
        )
    )
    controller._run_async_sched_step_overlap_mtp = mock.AsyncMock(
        return_value=DynamicBatchControllerStepResult(
            decode_only=DecodeOnly(consumed=True, launched=True), output="overlap_mtp"
        )
    )
    schedule_waiting_requests = mock.Mock()

    kwargs = (
        {}
        if run_async_overlap is None
        else {
            "run_async_overlap": run_async_overlap,
            "schedule_waiting_requests": schedule_waiting_requests,
        }
    )
    result = asyncio.run(controller.async_generate_output_tokens_dynamic_batch(**kwargs))

    assert result.output == expected_output
    methods = {
        "legacy": controller._run_legacy_step,
        "no_overlap": controller._run_async_sched_step_no_overlap,
        "overlap": controller._run_async_sched_step_overlap,
        "overlap_mtp": controller._run_async_sched_step_overlap_mtp,
    }
    assert methods[expected_method].await_count == 1


@pytest.mark.parametrize(
    "mode, expected_message",
    [
        (AsyncScheduleMode.ASYNC, "request bookkeeping"),
        ("unexpected", "Unexpected async scheduling mode"),
    ],
)
def test_async_generate_output_tokens_dynamic_batch_assertions(mode, expected_message):
    context = _make_async_sched_context()
    context.config.async_sched_mode = mode
    controller = _make_async_sched_controller(context)
    controller._run_legacy_step = mock.AsyncMock()
    controller._run_async_sched_step_no_overlap = mock.AsyncMock()
    controller._run_async_sched_step_overlap = mock.AsyncMock()
    controller._run_async_sched_step_overlap_mtp = mock.AsyncMock()

    with pytest.raises(AssertionError, match=expected_message):
        asyncio.run(controller.async_generate_output_tokens_dynamic_batch(skip_bookkeeping=True))


class _EosStubTokenizer:
    """Minimal stand-in exposing only what `_build_extra_eos_token_id_set` reads."""

    def __init__(self, eod=None, generation_config=None):
        if eod is not None:
            self.eod = eod
        if generation_config is not None:
            self.generation_config = generation_config


def _make_eos_controller(eod=None, generation_config=None):
    """A controller with only its EOS state built (no model, no GPU)."""
    controller = TextGenerationController.__new__(TextGenerationController)
    controller.extra_eos_token_id_set = controller._build_extra_eos_token_id_set(
        _EosStubTokenizer(eod=eod, generation_config=generation_config)
    )
    return controller


def test_terminating_token_ids_honors_multi_eos_generation_config():
    # nanov3p5 declares [2, 11] = [</s>, <|im_end|>]; NeMo-RL sets termination_id to
    # tokenizer.eod (2). vLLM stops on either, so all declared ids must terminate.
    controller = _make_eos_controller(eod=2, generation_config={"eos_token_id": [2, 11]})
    assert controller.extra_eos_token_id_set == frozenset({2, 11})
    assert controller.terminating_token_ids(2) == frozenset({2, 11})
    assert torch.equal(
        controller.extra_eos_token_id_tensor, torch.tensor([2, 11], dtype=torch.long)
    )


def test_terminating_token_ids_leaves_single_eos_termination_id_sole_authority():
    # One declared id means the model file adds nothing, so a client that deliberately
    # narrowed termination_id is not silently widened back to tokenizer.eod.
    controller = _make_eos_controller(eod=2, generation_config={"eos_token_id": 2})
    assert controller.extra_eos_token_id_set == frozenset()
    assert controller.extra_eos_token_id_tensor is None
    assert controller.terminating_token_ids(99) == frozenset({99})


def test_terminating_token_ids_without_generation_config_is_unchanged_behavior():
    controller = _make_eos_controller(eod=2)
    assert controller.extra_eos_token_id_tensor is None
    assert controller.terminating_token_ids(2) == frozenset({2})


@pytest.mark.parametrize("termination_id", [-1, None])
def test_terminating_token_ids_empty_when_ignore_eos(termination_id):
    # termination_id of -1 is how `ignore_eos` is expressed. Multi-EOS must not
    # resurrect termination for those requests.
    controller = _make_eos_controller(eod=2, generation_config={"eos_token_id": [2, 11]})
    assert controller.terminating_token_ids(termination_id) == frozenset()


@pytest.mark.parametrize("termination_id", [2, -1, None])
@pytest.mark.parametrize("stop_token_ids", [None, [], [7, 11, 7]])
def test_terminating_token_ids_combines_request_stops(termination_id, stop_token_ids):
    controller = _make_eos_controller(eod=2, generation_config={"eos_token_id": [2, 11]})
    original_stops = None if stop_token_ids is None else list(stop_token_ids)
    expected = set(stop_token_ids or ())
    if termination_id == 2:
        expected.update([2, 11])

    result = controller.terminating_token_ids(termination_id, stop_token_ids=stop_token_ids)

    assert isinstance(result, frozenset)
    assert result == expected
    assert stop_token_ids == original_stops
    assert controller.extra_eos_token_id_set == frozenset({2, 11})


def test_build_extra_eos_token_id_set_rejects_booleans():
    # bool is an int subclass, so {"eos_token_id": true} must not become id 1.
    controller = _make_eos_controller(eod=2, generation_config={"eos_token_id": [2, True]})
    assert controller.extra_eos_token_id_set == frozenset()


class TestTextGenerationController(TextGenerationControllerTestBase):

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=1
        )

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        InferenceMode.unset_active()

    @pytest.mark.internal
    @pytest.mark.parametrize("position_embedding_type", ["learned_absolute", "rope"])
    def test_mtp_kv_cache_rejects_positional_embeddings(self, position_embedding_type):
        with pytest.raises(
            ValueError, match="MTP KV caching requires position_embedding_type='none'"
        ):
            self.setup_model(
                torch.float32,
                static=False,
                num_speculative_tokens=2,
                mtp_num_layers=1,
                mtp_use_repeated_layer=True,
                position_embedding_type=position_embedding_type,
            )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "position_embedding_type,accepted",
        [("none", True), ("rope", True), ("learned_absolute", False)],
    )
    def test_mtp_kv_cache_position_embeddings_with_mla(self, position_embedding_type, accepted):
        """MLA applies its own RoPE from the token positions the draft KV plane publishes, and
        the model builds no other position embedding for it under 'rope'. Learned positions stay
        unsupported: the commit pass gives the embedding no real positions."""
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=2,
            mtp_num_layers=1,
            mtp_use_repeated_layer=True,
            position_embedding_type="none",
        )
        controller = self.text_generation_controller
        assert controller.inference_wrapped_model.inference_context.enable_mtp_kv_cache
        language_model = controller._language_model
        with (
            mock.patch.object(language_model.config, "multi_latent_attention", True),
            mock.patch.object(language_model, "position_embedding_type", position_embedding_type),
        ):
            if accepted:
                TextGenerationController(
                    inference_wrapped_model=controller.inference_wrapped_model,
                    tokenizer=self.mock_tokenizer,
                )
            else:
                with pytest.raises(
                    ValueError, match="MTP KV caching requires position_embedding_type='none'"
                ):
                    TextGenerationController(
                        inference_wrapped_model=controller.inference_wrapped_model,
                        tokenizer=self.mock_tokenizer,
                    )

    @pytest.mark.internal
    def test_mla_mtp_head_without_draft_kv_cache_is_rejected(self):
        """A head with a layer per depth gets no draft KV plane. Without one an MLA head has no
        cached history to draft from, so the controller refuses it."""
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=2,
            mtp_num_layers=2,
            mtp_use_repeated_layer=False,
            position_embedding_type="none",
        )
        controller = self.text_generation_controller
        assert not controller.inference_wrapped_model.inference_context.enable_mtp_kv_cache
        # Without MLA, such a head drafts without the plane.
        assert controller.num_mtp_depths == 2
        with mock.patch.object(controller._language_model.config, "multi_latent_attention", True):
            with pytest.raises(ValueError, match="MLA MTP heads need the MTP draft KV cache"):
                TextGenerationController(
                    inference_wrapped_model=controller.inference_wrapped_model,
                    tokenizer=self.mock_tokenizer,
                )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "num_speculative_tokens,position_embedding_type",
        [(2, "none"), (0, "none"), (0, "learned_absolute"), (0, "rope")],
    )
    def test_supported_mtp_and_position_embedding_combinations(
        self, num_speculative_tokens, position_embedding_type
    ):
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=num_speculative_tokens,
            mtp_num_layers=1,
            mtp_use_repeated_layer=num_speculative_tokens > 0,
            position_embedding_type=position_embedding_type,
        )
        assert self.text_generation_controller.num_speculative_tokens == num_speculative_tokens
        context = self.text_generation_controller.inference_wrapped_model.inference_context
        assert context.enable_mtp_kv_cache == (num_speculative_tokens > 0)

    @pytest.mark.internal
    def test_async_sched_no_overlap_pauses_boundary_request(self):
        """No-overlap reports the evicted, not resumed, boundary request."""
        self.setup_model(
            torch.float32, batch_size=4, static=False, block_size_tokens=4, max_requests=4
        )
        controller = self.text_generation_controller
        context = controller.inference_wrapped_model.inference_context
        context.reset()

        active_slice = slice(0, 4)
        context.total_request_count = 4
        context.active_token_count = 4
        context.request_ids[active_slice] = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
        context.request_in_prefill_status_tensor[active_slice] = 0
        context.request_query_lengths[active_slice] = 1
        context.request_output_lengths[active_slice] = 16
        context.request_kv_length_offsets[active_slice] = 3
        context.request_last_kv_block_offset[active_slice] = torch.tensor(
            [0, context.block_size_tokens - 1, 0, context.block_size_tokens - 1], dtype=torch.int32
        )
        context.request_metadata["termination_id"][active_slice] = 99
        context.build_active_slices(4)

        block_ids = context.kv_block_allocator.allocate_memory_blocks(4)
        context.request_to_kv_block_ids[active_slice, 0] = block_ids
        context.request_last_kv_block_id[active_slice] = block_ids
        context.request_kv_block_counts[active_slice] = 1
        context.token_to_input_ids[active_slice] = torch.tensor([80, 81, 82, 83])

        # Eviction of one boundary request funds resumption of the other.
        alloc = context.kv_block_allocator
        alloc.paused_limit = 0
        filler_blocks = alloc.allocate_memory_blocks(alloc.pool_avail)
        assert filler_blocks is not None
        filler_blocks = filler_blocks.clone()
        assert alloc.get_allocatable_count() == 0

        sampled_tokens = torch.tensor([90, 91, 92, 93], dtype=torch.int64)
        controller._async_sched_forward = AsyncScheduleForwardState(
            is_valid=True, cuda_graph_request_count=4
        )
        controller._run_async_sched_sample = mock.Mock(
            return_value=SimpleNamespace(
                sampled_tokens_gpu=sampled_tokens,
                sampled_tokens_cpu_view=sampled_tokens,
                sampled_mtp_tokens_gpu=None,
                sampled_mtp_tokens_cpu_view=None,
                accepted_tokens_cpu_view=None,
                sample_cpu_ready_event=None,
                routing_record=None,
            )
        )
        forward_input_ids = torch.tensor([93, 90, 92])
        forward_position_ids = torch.tensor([4, 4, 4])

        def initialize_survivor_forward():
            assert context.paused_request_count == 0
            assert context.request_ids[:4].tolist() == [13, 10, 12, 11]
            assert context.token_to_input_ids[:3].tolist() == [93, 90, 92]
            return forward_input_ids, forward_position_ids, None

        controller._dynamic_step_context_init = mock.Mock(side_effect=initialize_survivor_forward)
        controller._run_async_sched_forward = mock.Mock()

        result = asyncio.run(
            controller._run_async_sched_step_no_overlap(schedule_waiting_requests=None)
        ).output

        assert result["sample"].tolist() == [90, 91, 92, 93]
        assert result["finished_request_ids"].numel() == 0
        assert result["newly_paused_request_ids"].ndim == 1
        assert result["newly_paused_request_ids"].tolist() == [11]
        assert result["evict_request_ids"].tolist() == [11]
        assert context.paused_request_count == 0
        active_request_ids = context.request_ids[
            context.paused_request_count : context.total_request_count
        ]
        assert active_request_ids.tolist() == [13, 10, 12]
        controller._run_async_sched_forward.assert_called_once_with(
            forward_input_ids, forward_position_ids
        )
        alloc.release_memory_blocks(filler_blocks)

    @pytest.mark.internal
    def test_async_sched_overlap_handles_hidden_chunked_prefill(self):
        """Overlap ignores a continuing chunk outside the active request rows."""
        self.setup_model(
            torch.float32, batch_size=3, static=False, block_size_tokens=4, max_requests=4
        )
        controller = self.text_generation_controller
        context = controller.inference_wrapped_model.inference_context
        context.reset()

        active_slice = slice(0, 3)
        context.total_request_count = 3
        context.active_token_count = 3
        context.num_prefill_requests = 1
        context.request_ids[active_slice] = torch.tensor([10, 11, 12], dtype=torch.int32)
        context.request_in_prefill_status_tensor[active_slice] = torch.tensor(
            [0, 0, 1], dtype=torch.int32
        )
        context.request_query_lengths[active_slice] = 1
        context.request_output_lengths[active_slice] = 16
        context.request_kv_length_offsets[active_slice] = 3
        context.request_last_kv_block_offset[active_slice] = torch.tensor(
            [context.block_size_tokens - 1, 0, 0], dtype=torch.int32
        )
        context.request_metadata["termination_id"][active_slice] = 99
        context.chunked_prefill_request_id = 12
        context.build_active_slices(3)

        block_ids = context.kv_block_allocator.allocate_memory_blocks(3)
        context.request_to_kv_block_ids[active_slice, 0] = block_ids
        context.request_last_kv_block_id[active_slice] = block_ids
        context.request_kv_block_counts[active_slice] = 1
        context.token_to_input_ids[active_slice] = torch.tensor([80, 81, 82])

        alloc = context.kv_block_allocator
        alloc.paused_limit = 0
        filler_blocks = alloc.allocate_memory_blocks(alloc.pool_avail)
        assert filler_blocks is not None
        filler_blocks = filler_blocks.clone()
        assert alloc.get_allocatable_count() == 0

        sampled_tokens = torch.tensor([90, 91, 92], dtype=torch.int64)
        request_result = controller._run_async_sched_update_requests(
            SimpleNamespace(
                sampled_tokens_cpu_view=sampled_tokens,
                sampled_mtp_tokens_cpu_view=None,
                accepted_tokens_cpu_view=None,
                routing_record=None,
            ),
            resolved_sequence_lengths=torch.tensor([4, 4, 4]),
        )

        assert request_result.evict_request_ids.tolist() == [10]
        assert context.total_request_count == 1
        assert context.request_ids[:2].tolist() == [11, 12]
        assert context.get_index_of_chunked_prefill_request(safe=True) == -1
        assert context.get_index_of_chunked_prefill_request(safe=False) == 1

        active_request_ids, finished_request_ids, active_request_mask = (
            controller._build_async_sched_request_state(
                torch.tensor([93]), resolved_sequence_lengths=torch.tensor([5])
            )
        )

        assert active_request_ids.tolist() == [11]
        assert finished_request_ids.numel() == 0
        assert active_request_mask.tolist() == [1]
        alloc.release_memory_blocks(filler_blocks)

    def test_sample_from_logits(self):
        self.setup_model(torch.float32)

        # Top-k and top-p together: top-p over the renormalized top-2 set {V-1: 0.73, V-2: 0.27}.
        arange_logits = torch.arange(self.vocab_size).repeat(self.batch_size, 1).float().cuda()
        sampled_logits = self.text_generation_controller.sample_from_logits(
            arange_logits, SamplingParams(top_k=2, top_p=0.4), self.vocab_size
        )
        assert torch.all(sampled_logits == self.vocab_size - 1)

        with pytest.raises(AssertionError) as aerror:
            self.text_generation_controller.sample_from_logits(
                last_token_logits=torch.randn(self.batch_size, 1),
                sampling_params=SamplingParams(top_k=self.vocab_size + 10),
                vocab_size=self.vocab_size,
            )
        assert str(aerror.value) == 'top-k is larger than logit size.'

        # top_p >= 1.0 is a no-op filter: identity on logits, legal alongside top-k.
        cpu_logits = torch.randn(4, 32)
        assert torch.equal(
            TorchSampling.filter_logits(cpu_logits, temperature=1.0, top_k=0, top_p=1.0), cpu_logits
        )
        # Greedy decoding takes no temperature, so none divides by zero: the filter rejects a
        # zero temperature, and a temperature-0 request is greedy and samples the argmax.
        for top_k, top_p in ((4, 0.0), (0, 0.9)):
            with pytest.raises(AssertionError, match="temperature must be positive"):
                TorchSampling.filter_logits(cpu_logits, temperature=0.0, top_k=top_k, top_p=top_p)
            greedy_params = SamplingParams(temperature=0.0, top_k=top_k, top_p=top_p)
            assert greedy_params.is_greedy
            greedy = self.text_generation_controller.sample_from_logits(
                cpu_logits, greedy_params, self.vocab_size
            )
            assert torch.equal(greedy, cpu_logits.argmax(dim=-1))
        sampled = TorchSampling.sample_from_logits(
            cpu_logits, temperature=1.0, top_k=8, top_p=1.0, generator=torch.Generator()
        )
        assert sampled.shape == (4,)

        last_token_logits = (
            torch.arange(0, self.vocab_size).repeat(self.batch_size, 1).float().cuda()
        )
        sampled_logits = self.text_generation_controller.sample_from_logits(
            last_token_logits, SamplingParams(top_k=1), self.vocab_size
        )
        assert torch.all(
            sampled_logits.cpu() == torch.ones(self.batch_size) * self.vocab_size - 1
        ), f"The sampled logits should all be {self.vocab_size} but its {sampled_logits}"

        top_n_logprobs_dict = defaultdict(list)

        class MockTokenizer:
            def detokenize(self, inp, skip_special_tokens=False):
                return inp[0]

        self.text_generation_controller.tokenizer = MockTokenizer()
        last_token_logits_top_n_input = (
            torch.arange(0, self.vocab_size).repeat(self.batch_size, 1).float().cuda() / 10
        )
        sampled_logits = self.text_generation_controller.sample_from_logits(
            last_token_logits_top_n_input,
            SamplingParams(top_k=1, top_n_logprobs=3),
            self.vocab_size,
            generation_started=torch.tensor([True] * self.batch_size),
            top_n_logprobs_dict=top_n_logprobs_dict,
        )

        assert list(top_n_logprobs_dict[0][0].values()) == pytest.approx(
            [-2.3521223068237305, -2.452122688293457, -2.5521230697631836], abs=1e-3
        )

        sampled_logits = self.text_generation_controller.sample_from_logits(
            last_token_logits, SamplingParams(top_k=2), self.vocab_size
        )
        assert torch.all(
            sampled_logits >= self.vocab_size - 2
        ), f"The sampled logits should all be greater than {self.vocab_size-2} but its {sampled_logits}"

        l = last_token_logits[0]
        top_p = 0.3
        expected_min_value = l[l.softmax(dim=-1).cumsum(dim=-1) > top_p][0].item()
        sampled_logits = self.text_generation_controller.sample_from_logits(
            last_token_logits, SamplingParams(top_p=top_p, top_k=0), self.vocab_size
        )
        assert torch.all(
            sampled_logits >= expected_min_value
        ), f"The sampled logits should all be greater than {expected_min_value} but its {sampled_logits}"

        top_p = 0.95
        temperature = 2
        expected_min_value = l[l.div_(temperature).softmax(dim=-1).cumsum(dim=-1) > top_p][0].item()
        sampled_logits = self.text_generation_controller.sample_from_logits(
            last_token_logits,
            SamplingParams(top_p=top_p, temperature=temperature, top_k=0),
            self.vocab_size,
        )
        assert torch.all(
            sampled_logits >= expected_min_value
        ), f"The sampled logits should all be greater than {expected_min_value} but its {sampled_logits}"

    @pytest.mark.parametrize("backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_sample_from_dynamic_logits(
        self, backend: str, materialize_only_last_token_logits: bool
    ):
        if backend == "flashinfer":
            pytest.importorskip("flashinfer")
        batch_size = 18
        self.setup_model(
            torch.float32,
            batch_size=batch_size,
            static=False,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
            sampling_backend=backend,
        )
        self.mock_tokenizer.eod = self.vocab_size

        context = self.text_generation_controller.inference_wrapped_model.inference_context

        # Prepare sampling params in human-readable format, to aid with test maintenance.
        # The temperature=0 / top_k=1 bucket exercises the greedy path: both backends take the
        # lowest-index argmax.
        sampling_test_cases: List[Tuple[SamplingParams, List[int]]] = [
            (SamplingParams(temperature=0.1, top_p=0.01), [9, 6, 10]),
            (SamplingParams(temperature=5.0, top_k=15), [0, 3, 2]),
            (SamplingParams(top_p=0.8), [4, 1, 7]),
            (SamplingParams(temperature=10.0, top_k=5), [11, 5, 8]),
            (SamplingParams(temperature=0.0, top_k=1), [12, 13, 14]),
            (SamplingParams(temperature=1.2), [15, 16, 17]),
        ]
        # Simultaneous top_k and top_p sampling.
        sampling_test_cases[3][0].top_p = 0.8

        # Convert sampling params to non-readable format.
        rev_sampling_dict: List[SamplingParams] = [None] * batch_size
        for sampling_params, indices in sampling_test_cases:
            for idx in indices:
                rev_sampling_dict[idx] = sampling_params

        # Prepare metadata for sample bookkeeping, as the context tracks it: a greedy request's
        # sampling columns are neutral, with `is_greedy` set. FlashInfer reads the GPU view,
        # which an engine step stages from the CPU metadata; this test samples directly.
        for label, values in _tracked_sampling_columns(rev_sampling_dict).items():
            context.active_request_metadata[label][:batch_size].copy_(values)
            getattr(context.gpu_view, label)[:batch_size].copy_(values)
        temp_values = torch.Tensor([s.temperature for s in rev_sampling_dict])
        top_k_values = torch.Tensor([s.top_k for s in rev_sampling_dict]).to(torch.int32)
        top_p_values = torch.Tensor([s.top_p for s in rev_sampling_dict])

        context.padded_active_token_count = batch_size
        context.request_query_lengths = torch.ones(batch_size, dtype=torch.int32, device='cuda')
        context.paused_request_count = 0
        context.total_request_count = batch_size
        context.num_prefill_requests = 0
        context.pad_active_slices()

        # Sampling.
        logits = torch.arange(0, self.vocab_size).repeat(batch_size, 1).unsqueeze(0).float().cuda()
        self.text_generation_controller._all_logits_cuda = logits
        self.text_generation_controller._dynamic_step_sample_logits()
        sampled_logits = self.text_generation_controller._sampled_tokens_cuda[:batch_size]
        vocab_indices = torch.arange(self.vocab_size).cuda()

        # Move tensors to GPU for assertion checks.
        temp_values = temp_values.cuda()
        top_k_values = top_k_values.cuda()
        top_p_values = top_p_values.cuda()

        # Assert correct sampled values.
        top_k_values[top_k_values == 0] = self.vocab_size
        assert torch.all(
            sampled_logits >= self.vocab_size - top_k_values
        ), f"The sampled logits should all be greater than {self.vocab_size - top_k_values} but its {sampled_logits}"
        l = logits.squeeze(0)
        sampled_l = l.div(temp_values.unsqueeze(1)).softmax(dim=-1)
        top_k_mask = vocab_indices.unsqueeze(0) < (self.vocab_size - top_k_values.unsqueeze(1))
        sampled_l.masked_fill_(top_k_mask, 0.0)
        top_p_mask = sampled_l.cumsum(dim=-1) > top_p_values.unsqueeze(1)

        # When `top_p` is enabled, but the cumulative probs don't actually filter anything,
        # our constraint reduces to top_k alone.
        start_idx = torch.clamp(self.vocab_size - top_k_values, min=0).long()
        first_excluded = torch.where(
            top_p_mask.any(dim=-1), top_p_mask.float().argmax(dim=-1), start_idx + 1
        )
        last_included = torch.clamp(first_excluded - 1, min=0)
        last_included = torch.max(last_included, start_idx)
        expected_min_values = l.gather(1, last_included.unsqueeze(1)).squeeze(1)
        assert torch.all(
            sampled_logits >= expected_min_values
        ), f"The sampled logits should all be greater than {expected_min_values} but its {sampled_logits}"

    def test_dynamic_sampling_keeps_sampled_tokens_buffer_full_capacity(self):
        """`_sampled_tokens_cuda` is a single `max_requests` buffer written in place by
        every sampling path. The non-speculative path (`_dynamic_step_sample_logits`)
        writes its `active_request_count` prefix, and the async-scheduling path
        (`_run_async_sched_sample`) writes its own prefix through `sample_kernel`. The buffer
        must retain its full capacity across successive steps regardless of each step's
        active count, so a later step with more active requests than an earlier one still
        has an in-bounds destination.

        Drive a small-batch non-speculative sample followed by a larger-batch async
        sample through the same buffer, and confirm the buffer keeps its capacity and
        identity and the larger async write lands correctly.
        """
        self.setup_model(
            torch.float32, batch_size=8, static=False, materialize_only_last_token_logits=True
        )
        context = self.text_generation_controller.inference_wrapped_model.inference_context
        controller = self.text_generation_controller

        capacity = controller._sampled_tokens_cuda.numel()
        buffer_ptr = controller._sampled_tokens_cuda.data_ptr()
        small_count, large_count = 2, 5
        assert large_count < capacity

        # Non-speculative sample over a small active batch. Greedy requests make the torch
        # backend short-circuit to argmax, so the sampled token is deterministic.
        context.active_request_metadata["temperature"][:small_count].fill_(1.0)
        context.active_request_metadata["top_k"][:small_count].fill_(1)
        context.active_request_metadata["top_p"][:small_count].fill_(0.0)
        context.active_request_metadata["is_greedy"][:small_count].fill_(True)
        context.padded_active_token_count = small_count
        context.request_query_lengths = torch.ones(small_count, dtype=torch.int32, device="cuda")
        context.paused_request_count = 0
        context.total_request_count = small_count
        context.num_prefill_requests = 0
        context.pad_active_slices()

        small_expected = torch.tensor([3, 4], device="cuda")
        small_logits = torch.zeros(1, small_count, self.vocab_size, device="cuda")
        for row, col in enumerate(small_expected.tolist()):
            small_logits[0, row, col] = 10.0
        controller._all_logits_cuda = small_logits
        controller._dynamic_step_sample_logits()

        assert controller._sampled_tokens_cuda.numel() == capacity
        assert controller._sampled_tokens_cuda.data_ptr() == buffer_ptr
        assert torch.equal(controller._sampled_tokens_cuda[:small_count], small_expected)

        # Async-scheduling sample over a larger active batch through the same buffer.
        context.total_request_count = large_count
        context.paused_request_count = 0
        context.active_request_metadata["temperature"][:large_count].fill_(1.0)
        context.active_request_metadata["top_k"][:large_count].fill_(1)
        context.active_request_metadata["top_p"][:large_count].fill_(0.0)
        context.active_request_metadata["is_greedy"][:large_count].fill_(True)
        large_expected = torch.tensor([0, 1, 2, 3, 4], device="cuda")
        large_logits = torch.zeros(1, large_count, self.vocab_size, device="cuda")
        for row, col in enumerate(large_expected.tolist()):
            large_logits[0, row, col] = 10.0
        controller._all_logits_cuda = large_logits

        sampled_tokens_gpu = controller._run_async_sched_sample().sampled_tokens_gpu

        assert sampled_tokens_gpu.data_ptr() == controller._sampled_tokens_cuda.data_ptr()
        assert controller._sampled_tokens_cuda.numel() == capacity
        assert torch.equal(sampled_tokens_gpu, large_expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "symmetric_ar_type",
        [
            None,
            pytest.param(
                "multimem_all_reduce",
                marks=pytest.mark.skipif(
                    not is_te_min_version("2.3"),
                    reason="multimem_all_reduce requires Transformer Engine >= 2.3",
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("fp8", [False, True])
    def test_generate_all_output_tokens_static_batch(self, dtype, symmetric_ar_type, fp8):
        if fp8:
            fp8_available, reason_for_no_fp8 = check_fp8_support()
            if not fp8_available:
                pytest.skip(reason_for_no_fp8)
            elif not is_te_min_version("2.2.0"):
                pytest.skip(reason="TE 2.2.0 is required")
            elif dtype != torch.bfloat16:
                pytest.skip("Only testing fp8 inference with bf16 params")

        self.setup_model(dtype, symmetric_ar_type, fp8)
        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, skip_special_tokens=False: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]

        active_requests: Dict[str, InferenceRequest] = OrderedDict()
        all_prompt_tokens: Dict[str, List[int]] = OrderedDict()
        for i in range(self.batch_size):
            prompt = "sample" * (i + 1)
            self.mock_tokenizer.tokenize.return_value = torch.randn(
                self.batch_size, self.vocab_size
            ).cuda()
            prompt_tokens = torch.randint(
                low=0, high=self.vocab_size - 1, size=(len(prompt),)
            ).tolist()

            request_id = str(i)
            inference_request = InferenceRequest(
                request_id=request_id,
                prompt=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=10, return_log_probs=True, return_segments=True
                ),
                arrival_time=time.time(),
                prompt_tokens=prompt_tokens,
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests[request_id] = inference_request
            all_prompt_tokens[request_id] = copy.deepcopy(prompt_tokens)

        requests = self.text_generation_controller.generate_all_output_tokens_static_batch(
            active_requests
        )

        for request_id, request in requests.items():
            assert (
                request.status == Status.COMPLETED
            ), f"Status should be completed but its {request.status}"
            assert request.generated_length > 0, f"Generated length should be greater than zero"
            assert request.generated_text is not None, "Generated text should not be None"
            assert (
                all_prompt_tokens[request_id] == request.prompt_tokens
            ), "Prompt tokens should not have changed during generation"
            # Log probabilities are calculated based on the likelihood of a token given the
            # preceding context. The first token lacks this dependency and is excluded from
            # the logprobs output, which is why the +1 is necessary
            assert (
                len(request.segments)
                == len(request.prompt_log_probs) + len(request.generated_log_probs) + 1
            ), f"Segments should be returned for both prompt and generated tokens: {request}"
            assert len(request.prompt) + len(request.generated_text) == len(
                request.text
            ), "Output text should include prompts and generations"
            assert (
                request.tpot is not None
                and isinstance(request.tpot, list)
                and len(request.tpot) == request.generated_length
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_output_log_probs(self, dtype):
        self.setup_model(dtype)

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, skip_special_tokens=False: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]

        prompt = ""
        active_requests: Dict[int, InferenceRequest] = OrderedDict()
        for i in range(self.batch_size):
            self.mock_tokenizer.tokenize.return_value = torch.randn(
                self.batch_size, self.vocab_size
            ).cuda()
            inference_request = InferenceRequest(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(num_tokens_to_generate=1, return_log_probs=True),
                arrival_time=time.time(),
                prompt_tokens=[self.mock_tokenizer.bos],
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests[i] = inference_request

        requests = self.text_generation_controller.generate_all_output_tokens_static_batch(
            active_requests
        )

        for request_id, request in requests.items():
            assert (
                request.status == Status.COMPLETED
            ), f"Status should be completed but its {request.status}"
            assert request.generated_length > 0, f"Generated length should be greater than zero"
            assert request.generated_text is not None, "Generated text should not be None"
            assert len(request.generated_log_probs) == request.generated_length

    @pytest.mark.parametrize("num_tokens_to_generate", [0, 4])
    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_logprobs_and_topn_consistency(
        self, num_tokens_to_generate, skip_prompt_log_probs, dtype
    ):
        """
        1.  Ensures that a batch request containing prompts of
            *different* lengths still returns the correct number of log‑probs for
            every request.
        2.  Verifies that, for every token whose log prob is returned, the value
            exactly matches the log prob reported for that same token in the
            `top_n_logprobs` payload.
        """
        self.setup_model(dtype)

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda toks, **_: " ".join(
            f"T{t}" for t in toks
        )  # unique, deterministic
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == " "
        ] + [len(s)]

        prompts = ["a", "foo", "foobar", "lorem ipsum"]
        active_reqs: Dict[str, InferenceRequest] = OrderedDict()

        for rid, p in enumerate(prompts):
            prompt_tokens = torch.randint(1, self.vocab_size - 2, (len(p) + 1,)).tolist()  # +bos
            prompt_tokens[0] = self.mock_tokenizer.bos  # ensure BOS

            self.mock_tokenizer.tokenize.return_value = torch.randn(
                self.batch_size, self.vocab_size
            ).cuda()

            active_reqs[str(rid)] = InferenceRequest(
                request_id=str(rid),
                prompt=p,
                prompt_tokens=prompt_tokens,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens_to_generate,
                    top_k=1,
                    top_p=0.0,
                    temperature=0.0,
                    return_log_probs=True,
                    top_n_logprobs=5,
                    skip_prompt_log_probs=skip_prompt_log_probs,
                ),
                arrival_time=time.time(),
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )

        completed = self.text_generation_controller.generate_all_output_tokens_static_batch(
            active_reqs
        )

        for request_id, request in completed.items():
            prompt_log_probs = request.prompt_log_probs
            generated_log_probs = request.generated_log_probs
            prompt_top_n_logprobs = request.prompt_top_n_logprobs
            generated_top_n_logprobs = request.generated_top_n_logprobs
            generated_tokens = request.generated_tokens

            assert len(prompt_log_probs) == len(request.prompt_tokens) - 1, (
                f"{request_id}: Expected {len(request.prompt_tokens)-1} prompt log probs, "
                f"got {len(prompt_log_probs)}"
            )
            assert len(generated_log_probs) == request.generated_length, (
                f"{request_id}: Expected {request.generated_length} generated log probs, "
                f"got {len(generated_log_probs)}"
            )

            assert (skip_prompt_log_probs and prompt_top_n_logprobs is None) or (
                not skip_prompt_log_probs
                and prompt_top_n_logprobs is not None
                and len(prompt_top_n_logprobs) == len(prompt_log_probs)
            )
            assert len(generated_top_n_logprobs) == request.generated_length, (
                f"{request_id}: Expected {request.generated_length} generated log probs, "
                f"got {len(generated_top_n_logprobs)}"
            )
            assert (
                request.tpot is not None
                and isinstance(request.tpot, list)
                and len(request.tpot) == request.generated_length
            )

            # Verify that the generated log probs match what is returned
            # in the top-N log probs dict
            for k, log_probs in enumerate(generated_log_probs):
                token_id = generated_tokens[k]
                top_n = generated_top_n_logprobs[k]
                token = self.mock_tokenizer.detokenize([token_id])

                assert token in top_n, f"{request_id}: Generated token {token} missing in top‑N"
                assert (
                    pytest.approx(log_probs, rel=1e-6) == top_n[token]
                ), f"{request_id}: mismatch @ generated token {k}: {log_probs} vs {top_n[token]}"

    def test_token_overflow(self):
        self.setup_model(torch.float32)

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]

        prompt = ""
        active_requests: Dict[int, InferenceRequest] = OrderedDict()
        for i in range(self.batch_size):
            self.mock_tokenizer.tokenize.return_value = torch.randn(
                self.batch_size, self.vocab_size
            ).cuda()
            inference_request = InferenceRequest(
                request_id=i,
                prompt=prompt,
                sampling_params=SamplingParams(num_tokens_to_generate=4096, return_log_probs=True),
                arrival_time=time.time(),
                prompt_tokens=[self.mock_tokenizer.bos],
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests[i] = inference_request

        with pytest.raises(MaxSequenceLengthOverflowError):
            requests = self.text_generation_controller.generate_all_output_tokens_static_batch(
                active_requests
            )

    def test_add_bos_token(self):
        self.setup_model(torch.float32)

        prompt = "sample prompt"

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, **_: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(1, len(prompt))))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]
        self.mock_tokenizer.tokenize.return_value = [
            random.randint(0, self.vocab_size - 1) for _ in range(len(prompt))
        ]

        tokenizer = self.mock_tokenizer

        # Test on a tokenizer that does not add BOS by default
        no_bos_to_no_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=False
        )
        assert no_bos_to_no_bos[0] != tokenizer.bos
        no_bos_to_yes_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=True
        )
        assert no_bos_to_yes_bos[0] == tokenizer.bos
        assert no_bos_to_yes_bos[1] != tokenizer.bos

        # Force the first token to be BOS to emulate a tokenizer that does add BOS by default
        tokenizer.tokenize.return_value[0] = tokenizer.bos

        yes_bos_to_no_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=False
        )
        assert yes_bos_to_no_bos[0] != tokenizer.bos
        yes_bos_to_yes_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=True
        )
        assert yes_bos_to_yes_bos[0] == tokenizer.bos
        assert yes_bos_to_yes_bos[1] != tokenizer.bos

        # Test on an input that has had multiple BOS added
        tokenizer.tokenize.return_value[1] = tokenizer.bos

        many_bos_to_no_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=False
        )
        assert many_bos_to_no_bos[0] != tokenizer.bos
        many_bos_to_yes_bos = TextGenerationController.tokenize_prompt(
            tokenizer, prompt, add_BOS=True
        )
        assert many_bos_to_yes_bos[0] == tokenizer.bos
        assert many_bos_to_yes_bos[1] != tokenizer.bos

        # Test the assert triggered when the tokenizer has no bos
        tokenizer.bos = None
        with pytest.raises(AssertionError):
            TextGenerationController.tokenize_prompt(tokenizer, prompt, add_BOS=True)

    @pytest.mark.parametrize("remove_EOD", [True, False])
    def test_remove_eod_token(self, remove_EOD):
        self.setup_model(torch.float32)

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, **_: ' '.join(f"T{t}" for t in x)

        tokenizer = self.mock_tokenizer
        eod = tokenizer.eod
        detok = TextGenerationController.detokenize

        # No trailing EOD.
        assert detok(tokenizer, [1, 2, 3], remove_EOD=remove_EOD) == "T1 T2 T3"
        self.mock_tokenizer.detokenize.assert_called_with([1, 2, 3], skip_special_tokens=True)

        # Single trailing EOD.
        result = detok(tokenizer, [1, 2, eod], remove_EOD=remove_EOD)
        assert result == ("T1 T2" if remove_EOD else f"T1 T2 T{eod}")

        # Multiple trailing EOD.
        result = detok(tokenizer, [1, eod, eod, eod], remove_EOD=remove_EOD)
        assert result == ("T1" if remove_EOD else f"T1 T{eod} T{eod} T{eod}")

    def test_zero_tokens_generated_batch_vs_single(self):
        """
        Verifies that when `num_tokens_to_generate=0`, the outputs from batched inference
        match the outputs from single-request inference for prompt-related fields.
        """
        self.setup_model(dtype=torch.bfloat16)

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.bos = 0
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda toks, **_: " ".join(
            f"T{t}" for t in toks
        )  # unique, deterministic
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == " "
        ] + [len(s)]

        prompts = [
            "a short prompt",
            "a slightly longer prompt that still fits",
            "an even longer prompt to test prompt length variability",
        ]
        batch_size_test = len(prompts)
        active_requests_batched: Dict[str, InferenceRequest] = OrderedDict()
        expected_single_requests: Dict[str, InferenceRequest] = OrderedDict()

        for rid, p in enumerate(prompts):
            prompt_tokens = torch.randint(1, self.vocab_size - 2, (len(p) + 1,)).tolist()
            prompt_tokens[0] = self.mock_tokenizer.bos

            # Mock tokenize for consistency across batch and single
            self.mock_tokenizer.tokenize.return_value = torch.randn(
                batch_size_test, self.vocab_size
            ).cuda()

            sampling_params = SamplingParams(
                num_tokens_to_generate=0,
                temperature=0.0,
                top_k=1,
                return_log_probs=True,
                top_n_logprobs=5,
                skip_prompt_log_probs=False,
            )

            inference_request = InferenceRequest(
                request_id=str(rid),
                prompt=p,
                prompt_tokens=prompt_tokens,
                sampling_params=copy.deepcopy(sampling_params),
                arrival_time=time.time(),
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests_batched[str(rid)] = copy.deepcopy(inference_request)
            expected_single_requests[str(rid)] = copy.deepcopy(inference_request)

        # Perform batched inference
        completed_batched = self.text_generation_controller.generate_all_output_tokens_static_batch(
            active_requests_batched
        )

        # Perform single-request inference for comparison
        completed_single: Dict[str, InferenceRequest] = OrderedDict()
        for request_id, req in expected_single_requests.items():
            single_request_dict = {request_id: req}
            result = self.text_generation_controller.generate_all_output_tokens_static_batch(
                single_request_dict
            )
            completed_single.update(result)

        # Compare results
        for request_id in completed_batched.keys():
            request_batched = completed_batched[request_id]
            request_single = completed_single[request_id]

            assert request_batched.status == Status.COMPLETED
            assert request_single.status == Status.COMPLETED

            assert request_batched.generated_length == 0
            assert request_single.generated_length == 0

            assert request_batched.prompt_tokens == request_single.prompt_tokens
            assert request_batched.prompt_log_probs == pytest.approx(
                request_single.prompt_log_probs
            )

            # Assert prompt_top_n_logprobs for consistency
            assert request_batched.prompt_top_n_logprobs is not None
            assert request_single.prompt_top_n_logprobs is not None
            assert len(request_batched.prompt_top_n_logprobs) == len(
                request_single.prompt_top_n_logprobs
            )
            for i in range(len(request_batched.prompt_top_n_logprobs)):
                assert (
                    request_batched.prompt_top_n_logprobs[i].keys()
                    == request_single.prompt_top_n_logprobs[i].keys()
                )
                for token_str in request_batched.prompt_top_n_logprobs[i]:
                    assert (
                        pytest.approx(request_batched.prompt_top_n_logprobs[i][token_str], rel=1e-6)
                        == request_single.prompt_top_n_logprobs[i][token_str]
                    )

    @pytest.mark.parametrize("skip_prompt_log_probs", [True, False])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_dynamic_top_n_logprobs_calculation(
        self, skip_prompt_log_probs: bool, materialize_only_last_token_logits: bool
    ):
        """
        Test the _dynamic_step_calculate_top_n_logprobs function directly.
        Verifies:
        1. top_n_logprobs are computed for all requests
        2. skip_prompt_log_probs controls computation for prompt tokens
        3. Correct number of tokens are returned for each request
        """
        batch_size = 4
        self.setup_model(
            torch.bfloat16,
            batch_size=batch_size,
            static=False,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
        )
        self.mock_tokenizer.eod = self.vocab_size

        context = self.text_generation_controller.inference_wrapped_model.inference_context

        # Prepare sampling params
        top_n = 5
        context.active_request_metadata["top_n_logprobs"][:batch_size].fill_(top_n)
        context.active_request_metadata["skip_prompt_log_probs"][:batch_size].fill_(
            skip_prompt_log_probs
        )

        if materialize_only_last_token_logits:
            # Decode mode: logits for last tokens only
            logits = torch.randn(1, batch_size, self.vocab_size).cuda()

            # Set up context state for decode mode
            context.paused_request_count = 0
            context.total_request_count = batch_size

            # Compute log probabilities (required by _dynamic_step_calculate_top_n_logprobs)
            # Note: squeeze(0) to match what calculate_log_probs does in dynamic_context.py
            log_probs_tensor = torch.nn.functional.log_softmax(logits.squeeze(0), dim=-1)

            # Calculate top-n logprobs
            top_n_results = self.text_generation_controller._dynamic_step_calculate_top_n_logprobs(
                log_probs_tensor
            )

            # Validate results
            assert top_n_results is not None, "top_n_results should not be None"
            assert (
                len(top_n_results) == batch_size
            ), f"Expected {batch_size} requests, got {len(top_n_results)}"

            for req_idx in range(batch_size):
                assert req_idx in top_n_results, f"Request {req_idx} missing from results"
                top_n_list = top_n_results[req_idx]

                # In decode mode, should have exactly 1 token per request
                assert (
                    len(top_n_list) == 1
                ), f"Request {req_idx}: expected 1 token, got {len(top_n_list)}"

                top_n_values, top_n_indices = top_n_list[0]
                assert top_n_values.shape[0] == top_n, f"Expected {top_n} values"
                assert top_n_indices.shape[0] == top_n, f"Expected {top_n} indices"
        else:
            # Prefill mode: logits for all tokens
            # Simulate different prompt lengths
            query_lengths = [4, 6, 5, 7]  # Different lengths for each request
            total_tokens = sum(query_lengths)

            # Set up context state
            context.paused_request_count = 0
            context.total_request_count = batch_size
            context.active_token_count = total_tokens
            context.num_prefill_requests = batch_size
            context.request_query_lengths = torch.tensor(
                [0] * context.paused_request_count + query_lengths, dtype=torch.int32, device='cuda'
            )

            # Create logits for all tokens
            logits = torch.randn(1, total_tokens, self.vocab_size).cuda()

            # Compute log probabilities (required by _dynamic_step_calculate_top_n_logprobs)
            # Note: squeeze(0) to match what calculate_log_probs does in dynamic_context.py
            log_probs_tensor = torch.nn.functional.log_softmax(logits.squeeze(0), dim=-1)

            # Calculate top-n logprobs
            top_n_results = self.text_generation_controller._dynamic_step_calculate_top_n_logprobs(
                log_probs_tensor
            )

            # Validate results
            assert top_n_results is not None, "top_n_results should not be None"
            assert (
                len(top_n_results) == batch_size
            ), f"Expected {batch_size} requests, got {len(top_n_results)}"

            for req_idx in range(batch_size):
                assert req_idx in top_n_results, f"Request {req_idx} missing from results"
                top_n_list = top_n_results[req_idx]

                if not skip_prompt_log_probs:
                    # Should have top-n for all tokens
                    expected_count = query_lengths[req_idx]
                    assert (
                        len(top_n_list) == expected_count
                    ), f"Request {req_idx}: expected {expected_count} tokens, got {len(top_n_list)}"
                else:
                    # Should have top-n for only the last token (first generated token)
                    assert (
                        len(top_n_list) == 1
                    ), f"Request {req_idx}: expected 1 token when skip_prompt_log_probs=True, got {len(top_n_list)}"

                # Validate each token's top-n
                for token_idx, (top_n_values, top_n_indices) in enumerate(top_n_list):
                    assert (
                        top_n_values.shape[0] == top_n
                    ), f"Request {req_idx}, token {token_idx}: expected {top_n} values"
                    assert (
                        top_n_indices.shape[0] == top_n
                    ), f"Request {req_idx}, token {token_idx}: expected {top_n} indices"

    @pytest.mark.internal
    @pytest.mark.parametrize("backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize("materialize_only_last_token_logits", [True, False])
    def test_speculative_verify_tokens(
        self, backend: str, materialize_only_last_token_logits: bool
    ):
        """Test consecutive token acceptance logic for speculative decoding."""
        if backend == "flashinfer":
            pytest.importorskip("flashinfer")
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=2,
            max_requests=2,
            mtp_num_layers=2,
            sampling_backend=backend,
            materialize_only_last_token_logits=materialize_only_last_token_logits,
        )

        # Enable speculative decoding
        self.text_generation_controller.num_speculative_tokens = 2
        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor = torch.tensor(
            [0, 0], device='cuda'
        )  # Decode requests
        ctx.request_query_lengths = torch.tensor(
            [3, 3], dtype=torch.int32, device='cuda'
        )  # 1 sampled + 2 spec
        ctx.num_prefill_requests = 0
        ctx.pad_active_slices()

        # Init accepted tokens tensors
        self.text_generation_controller._init_mtp_sampling_tensors()

        # Mock inputs: [Req 1 sampled, Req 1 spec1, Req 1 spec2, Req 2 sampled, Req 2 spec1, Req 2 spec2]
        # Target tokens (what the model was fed): [T0, T1, T2, T3, T4, T5]
        input_ids = torch.tensor([[10, 11, 12, 20, 21, 22]], device='cuda')

        # We need the sampling function to return a 1D tensor for base logits,
        # and a 1D tensor for the flattened MTP logits.
        def mock_sampling_func(logits, *args, **kwargs):
            if logits.shape[0] == 6:
                # Base logits -> return 1D tensor of shape [6]
                # Req 1: Predicts [11, 12, 99]. Matches T1, T2. Rejects T3. -> Accepts 2 spec tokens.
                # Req 2: Predicts [99, 22, 23]. Fails at first spec token (99 != 21). -> Accepts 0 spec tokens.
                return torch.tensor([11, 12, 99, 99, 22, 23], dtype=torch.long, device='cuda')
            else:
                # MTP logits -> return 1D tensor of shape [12]
                # The verification logic only uses base tokens, so we can return zeros here.
                return torch.zeros((12,), dtype=torch.long, device='cuda')

        # Override sampling to return our predictable mock outputs.
        self.text_generation_controller._sampling.sample_kernel = mock.MagicMock(
            side_effect=mock_sampling_func
        )

        # Mock logits matching input shape
        logits = torch.randn(1, 6, self.vocab_size, device='cuda')
        self.text_generation_controller._all_logits_cuda = logits

        self.text_generation_controller._dynamic_step_sample_logits_and_verify_tokens(input_ids)

        # Verify acceptance counts
        accepted_counts = self.text_generation_controller._accepted_token_counts_per_request[:2]
        assert torch.equal(accepted_counts, torch.tensor([2, 0], device='cuda'))

        # Verify accepted tokens tensor
        accepted_tokens = self.text_generation_controller._accepted_tokens_per_request[:2]
        # Req 1 accepted 2 tokens: 11, 12
        assert torch.equal(accepted_tokens[0], torch.tensor([11, 12], device='cuda'))
        # Req 2 accepted 0 tokens, should remain -1
        assert torch.equal(accepted_tokens[1], torch.tensor([-1, -1], device='cuda'))

    @pytest.mark.internal
    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    def test_rewind_kv_cache(self, is_hybrid_model):
        """Test KV cache state is properly rewound for rejected speculative tokens."""
        self.setup_model(
            torch.float32,
            static=False,
            mtp_num_layers=3,
            num_speculative_tokens=3,
            block_size_tokens=4,
            max_requests=16,
            hybrid_layer_pattern="***M/*/*/*" if is_hybrid_model else None,
        )
        self.text_generation_controller.num_speculative_tokens = 3
        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        context_device = ctx.request_kv_length_offsets.device
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor[:2] = torch.tensor(
            [0, 0], dtype=torch.int32, device=context_device
        )

        # Initialize allocator and states
        ctx.kv_block_allocator.pool_avail = 100
        ctx.request_kv_length_offsets[:2] = torch.tensor([10, 15], device=context_device)
        ctx.request_kv_block_counts[:2] = torch.tensor([3, 4], device=context_device)

        # Req 0: offset 2. Rewinding 2 tokens -> offset 0. No block released.
        # Req 1: offset 1. Rewinding 3 tokens -> offset 2 (prev block). 1 block released.
        ctx.request_last_kv_block_offset[:2] = torch.tensor([2, 1], device=context_device)
        ctx.request_last_kv_block_id[:2] = torch.tensor([50, 60], device=context_device)
        ctx.request_to_kv_block_ids[:2, :4] = torch.tensor(
            [[48, 49, 50, -1], [57, 58, 59, 60]], dtype=torch.int, device=context_device
        )

        if is_hybrid_model:
            ctx.mamba_metadata.request_to_mamba_state_idx[:2] = torch.tensor(
                [0, 1], dtype=torch.int32, device=context_device
            )
            ctx.mamba_ssm_states.zero_()
            ctx.mamba_intermediate_ssm_states.fill_(99)
            ctx.mamba_conv_states.zero_()
            ctx.mamba_intermediate_conv_states.fill_(77)

        # Mock accepted token counts: Req 0 accepts 1 (rejects 2), Req 1 accepts 0 (rejects 3)
        self.text_generation_controller._init_mtp_sampling_tensors()
        self.text_generation_controller._accepted_token_counts_per_request = torch.tensor(
            [1, 0], device='cuda'
        )

        blocks_to_release, remove_mask = self.text_generation_controller._rewind_kv_cache()
        ctx.kv_block_allocator.release_memory_blocks(blocks_to_release[remove_mask])

        # Assert offsets updated
        assert torch.equal(
            ctx.request_last_kv_block_offset[:2],
            torch.tensor([0, 2], dtype=torch.int, device=context_device),
        )
        assert torch.equal(
            ctx.request_kv_length_offsets[:2],
            torch.tensor([8, 12], dtype=torch.int, device=context_device),
        )

        # Assert block counts and IDs updated for boundary crossing
        assert torch.equal(
            ctx.request_kv_block_counts[:2],
            torch.tensor([3, 3], dtype=torch.int, device=context_device),
        )
        assert torch.equal(
            ctx.request_last_kv_block_id[:2],
            torch.tensor([50, 59], dtype=torch.int, device=context_device),
        )

        # Assert released block is cleared
        assert ctx.request_to_kv_block_ids[1, 3].item() == -1
        assert ctx.kv_block_allocator.pool_avail == 101  # 1 block released

        if is_hybrid_model:
            # Check Mamba state was restored from intermediate cache based on accepted counts
            assert torch.all(ctx.mamba_ssm_states[:, 0] == 99)  # Req 0 accepted 1, loaded index 1
            assert torch.all(ctx.mamba_ssm_states[:, 1] == 99)  # Req 1 accepted 0, loaded index 0
            assert torch.all(ctx.mamba_conv_states[:, 0] == 77)  # Req 0 accepted 1, loaded index 1
            assert torch.all(ctx.mamba_conv_states[:, 1] == 77)  # Req 1 accepted 0, loaded index 0

    @pytest.mark.internal
    def test_rewind_kv_cache_stale_padding_is_safe(self):
        """Padding slots with stale data must not corrupt active requests or
        release junk blocks when the rewind kernel grid is padded beyond the
        active request count.

        Without the num_active_requests guard in the kernel, padding slots
        whose stale request_last_kv_block_offset < num_speculative_tokens
        would produce remove_mask=True, causing the block allocator to free
        block IDs that belong to other active requests.
        """
        from megatron.core.inference.text_generation_controllers.mtp_utils_triton import (
            rewind_kv_cache,
        )

        num_spec = 3
        block_size = 4
        active = 2
        padded = 4
        max_blocks = 10
        dev = 'cuda'

        # --- Active requests (slots 0-1): identical to test_rewind_kv_cache ---
        # Req 0: accepted 1, last_offset 2 → rewind 2 → offset 0, no release
        # Req 1: accepted 0, last_offset 1 → rewind 3 → crosses block, release block 60
        accepted = torch.zeros(padded, device=dev, dtype=torch.int64)
        accepted[0] = 1
        accepted[1] = 0

        prefill = torch.zeros(padded, device=dev, dtype=torch.int64)

        last_offset = torch.zeros(padded, device=dev, dtype=torch.int64)
        last_offset[0] = 2
        last_offset[1] = 1

        kv_length = torch.zeros(padded, device=dev, dtype=torch.int64)
        kv_length[0] = 10
        kv_length[1] = 15

        block_counts = torch.zeros(padded, device=dev, dtype=torch.int64)
        block_counts[0] = 3
        block_counts[1] = 4

        last_block_id = torch.zeros(padded, device=dev, dtype=torch.int64)
        last_block_id[0] = 50
        last_block_id[1] = 60

        block_ids = torch.full((padded, max_blocks), -1, device=dev, dtype=torch.int64)
        block_ids[0, :3] = torch.tensor([48, 49, 50])
        block_ids[1, :4] = torch.tensor([57, 58, 59, 60])

        # --- Padding slots (2-3): stale data from completed requests ---
        # Crucially, last_offset values < num_spec would trigger remove=True
        # without the kernel guard, releasing stale block IDs.
        last_offset[2] = 1
        last_offset[3] = 2
        kv_length[2] = 9999
        kv_length[3] = 9999
        block_counts[2] = 5
        block_counts[3] = 7
        last_block_id[2] = 777
        last_block_id[3] = 888
        block_ids[2, :5] = torch.arange(100, 105, device=dev)
        block_ids[3, :5] = torch.arange(200, 205, device=dev)

        blocks_to_release, remove_mask = rewind_kv_cache(
            accepted_counts=accepted,
            prefill_status=prefill,
            last_kv_block_offset=last_offset,
            kv_length_offsets=kv_length,
            kv_block_counts=block_counts,
            last_kv_block_id=last_block_id,
            kv_block_ids=block_ids,
            num_speculative_tokens=num_spec,
            block_size_tokens=block_size,
            num_active_requests=active,
        )

        # --- Active request 0: rewind 2, no block release ---
        assert remove_mask[0].item() is False
        assert last_offset[0].item() == 0
        assert kv_length[0].item() == 8
        assert block_counts[0].item() == 3
        assert last_block_id[0].item() == 50

        # --- Active request 1: rewind 3, crosses block boundary ---
        assert remove_mask[1].item() is True
        assert last_offset[1].item() == 2  # (1 - 3) % 4 = 2
        assert kv_length[1].item() == 12
        assert block_counts[1].item() == 3
        assert last_block_id[1].item() == 59
        assert blocks_to_release[1].item() == 60

        # --- Padding slots 2-3: must be no-ops, no blocks released ---
        assert remove_mask[2].item() is False
        assert remove_mask[3].item() is False
        # Stale state must be untouched (kernel skipped these programs).
        assert kv_length[2].item() == 9999
        assert kv_length[3].item() == 9999
        assert block_counts[2].item() == 5
        assert block_counts[3].item() == 7

    @pytest.mark.internal
    def test_speculative_multinomial_sampling(self):
        """Test that speculative decoding can successfully use non-greedy sampling
        (top_k > 1, top_p > 0) by flattening 3D MTP logits for torch.multinomial."""
        num_spec = 3
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=num_spec,
            mtp_num_layers=num_spec,
            max_requests=2,
        )

        # Enable speculative decoding
        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor = torch.tensor(
            [0, 0], device='cuda'
        )  # Decode requests
        # query lengths for decode with spec tokens is (1 + num_spec) = 4
        ctx.request_query_lengths = torch.tensor([4, 4], dtype=torch.int32, device='cuda')
        ctx.num_prefill_requests = 0
        ctx.pad_active_slices()

        # Setup inputs
        input_ids = torch.randint(0, self.vocab_size, (1, 8), device='cuda')

        # Create random logits
        # Base logits shape: [1, 8, vocab_size]
        logits = torch.randn(1, 8, self.vocab_size, device='cuda')

        # Drive sampling onto the multinomial path (top_p > 0, top_k == 0) via metadata.
        # We do NOT mock the sampling kernel: we want it to run natively to prove it doesn't crash.
        ctx.active_request_metadata["temperature"][:2] = 1.0
        ctx.active_request_metadata["top_k"][:2] = 0
        ctx.active_request_metadata["top_p"][:2] = 0.9

        self.text_generation_controller._all_logits_cuda = logits
        try:
            self.text_generation_controller._dynamic_step_sample_logits_and_verify_tokens(input_ids)
        except RuntimeError as e:
            if "prob_dist must be 1 or 2 dim" in str(e):
                pytest.fail("MTP logits were not flattened before calling multinomial sampling.")
            else:
                raise e

        # Validate that sampling produced output arrays of the correct sizes
        active_request_count = ctx.total_request_count
        sampled_tokens = self.text_generation_controller._sampled_tokens_cuda[:active_request_count]
        sampled_mtp_tokens = self.text_generation_controller._sampled_mtp_tokens_cuda[
            :, :active_request_count
        ]

        assert sampled_tokens.shape == (2,)
        assert sampled_mtp_tokens.shape == (num_spec, 2)

    @pytest.mark.internal
    @pytest.mark.parametrize("backend", ["torch", "flashinfer"])
    @pytest.mark.parametrize(
        "mtp_verification,draft_method",
        [("exact_match", "probabilistic"), ("rejection", "probabilistic"), ("rejection", "greedy")],
    )
    def test_speculative_rejection_sampling_returns_target_logprobs(
        self, backend: str, mtp_verification: str, draft_method: str
    ):
        """Draft -> verify -> log-probs with MTP rejection sampling on the real controller.

        Emitted tokens (accepted drafts, then the replacement / bonus token) must carry the
        TARGET model's log-probs, and the rejection path must consume the recorded drafts.
        Greedy drafts are the argmax, allocate no q buffer and verify by exact match.
        """
        if backend == "flashinfer":
            pytest.importorskip("flashinfer")
        num_spec, n = 2, 3
        stride = num_spec + 1
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=num_spec,
            max_requests=4,
            mtp_num_layers=num_spec,
            sampling_backend=backend,
            materialize_only_last_token_logits=True,
        )
        ctrl = self.text_generation_controller
        ctrl.mtp_verification = mtp_verification
        ctrl.mtp_draft_sample_method = draft_method
        ctrl._init_mtp_sampling_tensors()
        rejection = mtp_verification == "rejection" and draft_method == "probabilistic"
        assert (ctrl._mtp_draft_probs is not None) == rejection
        assert ctrl._mtp_rejection_enabled() == rejection

        ctx = ctrl.inference_wrapped_model.inference_context
        ctx.total_request_count = n
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor = torch.zeros(n, device='cuda')
        ctx.request_query_lengths = torch.full((n,), stride, dtype=torch.int32, device='cuda')
        ctx.num_prefill_requests = 0
        ctx.pad_active_slices()
        ctx.request_ids[:n] = torch.tensor([7, 3, 11], dtype=torch.int32)
        for label, value in (("temperature", 1.0), ("top_k", 0), ("top_p", 0.0)):
            ctx.active_request_metadata[label][:n] = value
            getattr(ctx.gpu_view, label)[:n] = value
        ctx.gpu_view.request_in_prefill_status[:n] = 0
        ctx.gpu_view.request_query_lengths[:n] = stride

        torch.manual_seed(5)
        for depth in range(num_spec):
            draft_logits = torch.randn(n, self.vocab_size, device='cuda') * 2
            ctrl._sampled_mtp_tokens_cuda[depth, :n] = ctrl._sample_mtp_draft(
                depth, draft_logits, n
            )
            if draft_method == "greedy":
                assert torch.equal(
                    ctrl._sampled_mtp_tokens_cuda[depth, :n], draft_logits.argmax(dim=-1)
                )
        ctrl._record_mtp_draft_rows(ctx, n)
        drafts = ctrl._sampled_mtp_tokens_cuda[:, :n].T.clone()
        base = torch.randint(0, self.vocab_size, (n, 1), device='cuda')
        input_ids = torch.cat([base, drafts], dim=1).reshape(1, -1)
        logits = torch.randn(1, n * stride, self.vocab_size, device='cuda') * 2
        ctrl._all_logits_cuda = logits

        chain_results = []
        real_chain = ctrl._sampling.chain_speculative_sampling

        def chain_spy(draft_probs, draft_token_ids, target_probs):
            result = real_chain(draft_probs, draft_token_ids, target_probs)
            chain_results.append(result)
            return result

        ctrl._sampling.chain_speculative_sampling = chain_spy
        ctrl._dynamic_step_sample_logits_and_verify_tokens(input_ids)
        assert len(chain_results) == (1 if rejection else 0)
        assert ctrl._mtp_draft_request_ids is None

        accepted = ctrl._accepted_token_counts_per_request[:n].tolist()
        sampled = ctrl._sampled_tokens_cuda[:n]
        if rejection:
            chain_tokens, num_accepted = chain_results[0]
            assert num_accepted.tolist() == accepted
            assert torch.equal(sampled, chain_tokens.gather(1, num_accepted[:, None]).squeeze(1))

        log_probs_list, _ = ctrl._dynamic_step_calculate_log_probs_speculative()
        target_log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        for i in range(n):
            a = accepted[i]
            emitted = drafts[i, :a].tolist() + [int(sampled[i])]
            assert ctrl._accepted_tokens_per_request[i, :a].tolist() == emitted[:a]
            expected = [
                target_log_probs[i * stride + j, tok].item() for j, tok in enumerate(emitted)
            ]
            assert log_probs_list[i] == pytest.approx(expected, abs=1e-5)

    @pytest.mark.internal
    def test_rewind_kv_cache_with_prefix_caching_ref_counts(self):
        """Test that _rewind_kv_cache correctly decrements ref counts on shared blocks
        when speculative token rejection causes a block boundary crossing."""
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=2,
            block_size_tokens=4,
            enable_prefix_caching=True,
            max_requests=16,
            mtp_num_layers=2,
        )

        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        context_device = ctx.request_kv_length_offsets.device
        ctx.total_request_count = 2
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor[:2] = torch.tensor(
            [0, 0], dtype=torch.int32, device=context_device
        )

        # Req 0: 3 blocks, offset 1 in last block. Rewinding 1 token -> no block release.
        # Req 1: 3 blocks, offset 0 in last block. Rewinding 2 tokens -> crosses back, release block.
        ctx.request_kv_length_offsets[:2] = torch.tensor([9, 9], device=context_device)
        ctx.request_kv_block_counts[:2] = torch.tensor([3, 3], device=context_device)
        ctx.request_last_kv_block_offset[:2] = torch.tensor([1, 0], device=context_device)
        ctx.request_last_kv_block_id[:2] = torch.tensor([10, 20], device=context_device)
        ctx.request_to_kv_block_ids[:2, :3] = torch.tensor(
            [[8, 9, 10], [18, 19, 20]], dtype=torch.int, device=context_device
        )

        # Set ref counts: block 20 is shared (ref=2), block 10 is exclusive (ref=1).
        ctx.kv_block_allocator.pc_state.block_ref_counts[20] = 2
        ctx.kv_block_allocator.pc_state.block_ref_counts[10] = 1

        initial_avail = ctx.kv_block_allocator.pool_avail

        # Req 0 accepts 1 (rewinds 1), Req 1 accepts 0 (rewinds 2, crosses boundary).
        self.text_generation_controller._init_mtp_sampling_tensors()
        self.text_generation_controller._accepted_token_counts_per_request = torch.tensor(
            [1, 0], device='cuda'
        )

        blocks_to_release, remove_mask = self.text_generation_controller._rewind_kv_cache()
        ctx.kv_block_allocator.release_memory_blocks(blocks_to_release[remove_mask])

        # Req 1 should have released block 20 (ref count decremented).
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[20].item() == 1
        # Block 10 should be untouched.
        assert ctx.kv_block_allocator.pc_state.block_ref_counts[10].item() == 1

    @pytest.mark.internal
    def test_rewind_kv_cache_does_not_release_shared_prefix_blocks(self):
        """Test that rewinding only releases the last block, never shared prefix blocks."""
        self.setup_model(
            torch.float32,
            static=False,
            num_speculative_tokens=3,
            block_size_tokens=4,
            max_requests=16,
            mtp_num_layers=3,
        )

        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        context_device = ctx.request_kv_length_offsets.device
        ctx.total_request_count = 1
        ctx.paused_request_count = 0
        ctx.request_in_prefill_status_tensor[:1] = torch.tensor(
            [0], dtype=torch.int32, device=context_device
        )

        # 4 blocks. Offset 2 in last block. Rewinding 3 crosses into previous block.
        ctx.request_kv_length_offsets[:1] = torch.tensor([14], device=context_device)
        ctx.request_kv_block_counts[:1] = torch.tensor([4], device=context_device)
        ctx.request_last_kv_block_offset[:1] = torch.tensor([2], device=context_device)
        ctx.request_last_kv_block_id[:1] = torch.tensor([40], device=context_device)
        ctx.request_to_kv_block_ids[0, :4] = torch.tensor(
            [10, 20, 30, 40], dtype=torch.int, device=context_device
        )

        # Blocks 10, 20 are shared prefix blocks. Block 30, 40 are exclusive.
        ctx.kv_block_allocator.pool_avail = 50

        self.text_generation_controller._init_mtp_sampling_tensors()
        self.text_generation_controller._accepted_token_counts_per_request = torch.tensor(
            [0], device='cuda'
        )

        blocks_to_release, remove_mask = self.text_generation_controller._rewind_kv_cache()
        ctx.kv_block_allocator.release_memory_blocks(blocks_to_release[remove_mask])

        # Only block 40 should be released, not blocks 10, 20, or 30.
        assert ctx.request_kv_block_counts[0].item() == 3
        assert ctx.request_last_kv_block_id[0].item() == 30
        assert ctx.request_to_kv_block_ids[0, 3].item() == -1
        assert ctx.kv_block_allocator.pool_avail == 51  # exactly 1 block released

        # Prefix blocks remain in request_to_kv_block_ids.
        assert ctx.request_to_kv_block_ids[0, 0].item() == 10
        assert ctx.request_to_kv_block_ids[0, 1].item() == 20
        assert ctx.request_to_kv_block_ids[0, 2].item() == 30

    @pytest.mark.internal
    def test_speculative_mtp_position_ids_with_prefill(self):
        """Test that _compute_serial_mtp_and_sample uses the correct position IDs
        for a mixed batch of prefill and decode requests."""
        self.setup_model(
            torch.float32, static=False, num_speculative_tokens=2, max_requests=2, mtp_num_layers=2
        )

        self.text_generation_controller.num_speculative_tokens = 2
        ctx = self.text_generation_controller.inference_wrapped_model.inference_context
        ctx.total_request_count = 2
        ctx.paused_request_count = 0

        # Req 0: Decode, Req 1: Prefill
        ctx.request_in_prefill_status_tensor = torch.tensor([0, 1], device='cuda')

        # Req 0 has 10 previous tokens, just processed 3 (1 base + 2 spec)
        # Req 1 has 0 previous tokens, just processed 15 (prefill)
        ctx.request_kv_length_offsets[:2] = torch.tensor([10, 0], dtype=torch.int32, device='cuda')
        ctx.request_query_lengths[:2] = torch.tensor([3, 15], dtype=torch.int32, device='cuda')

        self.text_generation_controller._init_mtp_sampling_tensors()
        # Mock base token sampling (the first tokens fed into MTP)
        self.text_generation_controller._sampled_tokens_cuda[:2] = torch.tensor(
            [100, 200], device='cuda'
        )

        # Mock the MTP computation to record the position_ids it receives
        unwrapped_model = self.text_generation_controller.inference_wrapped_model.model
        ctx.mtp_decoder_hidden_states = torch.randn(2, 1, 32, device='cuda')
        self.text_generation_controller._last_accepted_seq_indices = torch.tensor(
            [0, 1], device='cuda'
        )

        captured_position_ids = []

        def mock_compute_mtp_single_step(
            hidden_states, next_token_ids, position_ids, depth=None, eager=False, cache_key=None
        ):
            captured_position_ids.append(position_ids.clone())
            return hidden_states, torch.randn(2, 1, self.vocab_size, device='cuda')

        unwrapped_model.compute_mtp_single_step = mock.MagicMock(
            side_effect=mock_compute_mtp_single_step
        )

        # Mock _sample_from_logits_2d to return arbitrary dummy tokens
        self.text_generation_controller._sample_from_logits_2d = mock.MagicMock(
            return_value=torch.tensor([101, 201], device='cuda')
        )

        self.text_generation_controller._compute_serial_mtp_and_sample()

        # The base_position for Req 0 should be 10 + 3 = 13
        # The base_position for Req 1 should be 0 + 15 = 15
        assert len(captured_position_ids) == 2
        # Depth 0:
        assert torch.equal(
            captured_position_ids[0].squeeze(0), torch.tensor([13, 15], device='cuda')
        )
        # Depth 1:
        assert torch.equal(
            captured_position_ids[1].squeeze(0), torch.tensor([14, 16], device='cuda')
        )

    def test_serial_mtp_slices_block_cuda_graph_buffer_before_sp_gather(self):
        """Only gather the valid local shard of a persistent block-graph buffer."""
        self.setup_model(
            torch.float32,
            static=False,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            num_speculative_tokens=2,
            max_requests=2,
            mtp_num_layers=2,
        )

        controller = self.text_generation_controller
        context = controller.inference_wrapped_model.inference_context
        context.total_request_count = 2
        context.paused_request_count = 0
        context.request_kv_length_offsets[:2] = 0
        context.request_query_lengths[:2] = 1
        context.padded_active_token_count = 2
        context.inference_cuda_graph_scope = InferenceCudaGraphScope.block

        controller._init_mtp_sampling_tensors()
        controller._sampled_tokens_cuda[:2] = torch.tensor([1, 2], device='cuda')
        controller._last_accepted_seq_indices = torch.tensor([0, 1], device='cuda')

        # Each TP rank writes one row, but block graphs retain a max-token-sized
        # allocation. Poisoning the tail mirrors stale data from an earlier replay.
        context.mtp_decoder_hidden_states = torch.full((8, 1, 32), -1.0, device='cuda')
        context.mtp_decoder_hidden_states[0] = parallel_state.get_tensor_model_parallel_rank()

        gathered_inputs = []

        def mock_gather(local_hidden, group=None):
            gathered_inputs.append(local_hidden.clone())
            return torch.cat((local_hidden, local_hidden), dim=0)

        model = controller._unwrapped_model
        model.compute_mtp_single_step = mock.MagicMock(
            side_effect=lambda hidden_states, **kwargs: (
                hidden_states,
                torch.zeros(2, 1, self.vocab_size, device='cuda'),
            )
        )
        controller._sample_from_logits_2d = mock.MagicMock(
            return_value=torch.tensor([3, 4], device='cuda')
        )

        # The serial MTP path lives in the MTP mixin, so patch the SP collectives there.
        mtp_module = "megatron.core.inference.text_generation_controllers.mtp_controller_mixin"
        with (
            mock.patch(f"{mtp_module}.gather_from_sequence_parallel_region", mock_gather),
            mock.patch(
                f"{mtp_module}.scatter_to_sequence_parallel_region",
                side_effect=lambda hidden, group=None: hidden[:1],
            ),
        ):
            controller._compute_serial_mtp_and_sample()

        assert len(gathered_inputs) == 1
        assert gathered_inputs[0].shape == (1, 1, 32)
        assert not torch.any(gathered_inputs[0] == -1)

    @pytest.mark.parametrize("active_request_count", [2, 3, 4, 5])
    def test_mtp_sp_padding_real_ranks(self, active_request_count):
        """Test _compute_serial_mtp_and_sample with real MTP layers and sequence parallelism.

        Creates a GPTModel with actual MTP layers and SP enabled, sets up the
        inference context, and runs the full MTP inference path end-to-end.
        Verifies that padding, SP scatter/gather, MTP forward, and sampling all
        work correctly without mocking.
        """
        tp_size = 2
        num_spec = 2
        self.setup_model(
            torch.float32,
            static=False,
            tensor_model_parallel_size=tp_size,
            num_speculative_tokens=num_spec,
            max_requests=active_request_count // tp_size * (tp_size * 2),
            mtp_num_layers=num_spec,
            sequence_parallel=True,
        )

        ctrl = self.text_generation_controller
        ctx = ctrl.inference_wrapped_model.inference_context
        ctx.total_request_count = active_request_count
        ctx.paused_request_count = 0

        ctx.request_kv_length_offsets[:active_request_count] = torch.arange(
            active_request_count, dtype=torch.int32, device='cuda'
        )
        ctx.request_query_lengths[:active_request_count] = torch.ones(
            active_request_count, dtype=torch.int32, device='cuda'
        )

        ctrl._init_mtp_sampling_tensors()
        ctrl._sampled_tokens_cuda[:active_request_count] = torch.remainder(
            torch.arange(active_request_count, device='cuda'), self.vocab_size
        )

        # Build decoder hidden states cache in proper SP format.
        # Each TP rank holds its slice of the sequence dimension.
        unwrapped_model = ctrl.inference_wrapped_model.model
        # Make S_total divisible by TP so the gather is valid.
        pad = (tp_size - active_request_count % tp_size) % tp_size
        s_total = active_request_count + pad

        torch.manual_seed(42)
        full_hidden = torch.randn(s_total, 1, self.hidden_size, device='cuda', dtype=torch.float32)
        # Broadcast so every rank starts from the same full tensor.
        torch.distributed.broadcast(full_hidden, src=0)

        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        local_hidden = full_hidden.chunk(tp_size)[tp_rank].contiguous()
        ctx.mtp_decoder_hidden_states = local_hidden

        ctrl._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')

        # Greedy sampling: top_k=1 selects the argmax token deterministically.
        ctx.active_request_metadata["temperature"][:active_request_count] = 1.0
        ctx.active_request_metadata["top_k"][:active_request_count] = 1
        ctx.active_request_metadata["top_p"][:active_request_count] = 0.0

        # Run the MTP forward pass
        ctrl._compute_serial_mtp_and_sample()

        # Verify sampled MTP tokens have the right shape and are valid token IDs.
        for depth in range(num_spec):
            sampled = ctrl._sampled_mtp_tokens_cuda[depth, :active_request_count]
            assert sampled.shape == (active_request_count,)
            assert sampled.dtype == torch.int64
            assert torch.all(sampled >= 0) and torch.all(sampled < self.vocab_size)

        # Verify decoder hidden states cache was cleaned up.
        assert ctx.mtp_decoder_hidden_states is None

    def test_mtp_sp_padding_dummy_ranks(self):
        """Test _run_dummy_serial_mtp_forward with real MTP layers and sequence parallelism.

        Creates a GPTModel with real MTP layers and SP, then runs the dummy
        forward path used by EP dummy ranks. Verifies the full MTP forward
        executes without errors and produces valid logits.
        """
        tp_size = 2
        num_spec = 2
        self.setup_model(
            torch.float32,
            static=False,
            tensor_model_parallel_size=tp_size,
            num_speculative_tokens=num_spec,
            max_requests=tp_size,
            mtp_num_layers=num_spec,
            sequence_parallel=True,
            expert_model_parallel_size=2,
            num_moe_experts=2,
        )

        ctrl = self.text_generation_controller
        unwrapped_model = ctrl.inference_wrapped_model.model
        ctx = ctrl.inference_wrapped_model.inference_context
        ctx.mtp_decoder_hidden_states = torch.empty(
            1, 1, self.hidden_size, device='cuda', dtype=torch.float32
        )

        # Run the dummy MTP forward path end-to-end.
        ctrl._run_dummy_serial_mtp_forward()

        # Verify compute_mtp_single_step produces correctly-shaped outputs
        # with the same dummy tensor shapes that _run_dummy_serial_mtp_forward uses.
        # padded_count == tp_size when SP is enabled.
        dummy_hidden = torch.zeros((1, 1, self.hidden_size), device='cuda', dtype=torch.float32)
        dummy_tokens = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)
        dummy_positions = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)

        hidden_out, logits_out = unwrapped_model.compute_mtp_single_step(
            hidden_states=dummy_hidden, next_token_ids=dummy_tokens, position_ids=dummy_positions
        )

        # Hidden output is in SP format: [padded_count/tp_size, 1, H] = [1, 1, H].
        assert hidden_out.shape == (1, 1, self.hidden_size)
        # Logits are gathered: [padded_count, 1, vocab_size] = [tp_size, 1, vocab_size].
        assert logits_out.shape == (tp_size, 1, self.vocab_size)

    # ──────────────────────────────────────────────────────────────────────
    # Symmetric-buffer all-gather barrier invariant (real inference-optimized MTP)
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _assert_no_unbarriered_consecutive_all_gathers(events):
        """Enforce the buffer-reuse invariant over a recorded collective trace.

        ``events`` is an ordered list of ``(multicast_ptr, kind, barrier_before)``,
        where ``kind`` is "AG" (plain multimem all-gather), "RS" (multimem
        reduce-scatter), or "FUSED_RS_AG" (fused reduce-scatter+add+norm+all-gather).

        A plain all-gather overwrites its symmetric buffer. If the previous op on the
        same buffer also left it written by an all-gather (another plain AG, or the
        all-gather tail of a fused RS+AG) with no reduce-scatter in between, the
        all-gather must have requested ``barrier_before`` so peers finish reading the
        previous contents before the overwrite. A reduce-scatter synchronizes ranks
        inside its own kernel, so it clears the hazard for the next all-gather.
        """
        last_write = {}  # multicast_ptr -> "AG" | "RS"
        violations = []
        for idx, (ptr, kind, barrier_before) in enumerate(events):
            if kind == "AG":
                if last_write.get(ptr) == "AG" and not barrier_before:
                    violations.append((idx, ptr))
                last_write[ptr] = "AG"
            elif kind == "RS":
                last_write[ptr] = "RS"
            elif kind == "FUSED_RS_AG":
                # Its own reduce-scatter precedes its all-gather (internally safe), but
                # it leaves the buffer written by an all-gather for whatever runs next.
                last_write[ptr] = "AG"
            else:
                raise AssertionError(f"unexpected collective kind {kind!r}")
        assert not violations, (
            f"{len(violations)} all-gather(s) reused a symmetric buffer immediately after "
            f"another all-gather without barrier_before or an intervening reduce-scatter "
            f"(event indices/ptrs: {violations}).\nFull trace: {events}"
        )

    def _run_serial_mtp_step(self, active_request_count=4):
        """Drive _compute_serial_mtp_and_sample with a valid SP hidden-state cache.

        Mirrors test_mtp_sp_padding_real_ranks but in the model's own param dtype
        (bf16 for the inference-optimized path).
        """
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        ctrl = self.text_generation_controller
        ctx = ctrl.inference_wrapped_model.inference_context
        dtype = next(ctrl.inference_wrapped_model.model.parameters()).dtype

        ctx.total_request_count = active_request_count
        ctx.paused_request_count = 0
        ctx.request_kv_length_offsets[:active_request_count] = torch.arange(
            active_request_count, dtype=torch.int32, device='cuda'
        )
        ctx.request_query_lengths[:active_request_count] = torch.ones(
            active_request_count, dtype=torch.int32, device='cuda'
        )

        ctrl._init_mtp_sampling_tensors()
        ctrl._sampled_tokens_cuda[:active_request_count] = torch.remainder(
            torch.arange(active_request_count, device='cuda'), self.vocab_size
        )

        pad = (tp_size - active_request_count % tp_size) % tp_size
        s_total = active_request_count + pad
        torch.manual_seed(42)
        full_hidden = torch.randn(s_total, 1, self.hidden_size, device='cuda', dtype=dtype)
        torch.distributed.broadcast(full_hidden, src=0)
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        ctx.mtp_decoder_hidden_states = full_hidden.chunk(tp_size)[tp_rank].contiguous()

        ctrl._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')
        ctx.active_request_metadata["temperature"][:active_request_count] = 1.0
        ctx.active_request_metadata["top_k"][:active_request_count] = 1
        ctx.active_request_metadata["top_p"][:active_request_count] = 0.0

        ctrl._compute_serial_mtp_and_sample()

    def _collect_symm_collective_trace(self):
        """Run the serial-MTP inference step and record every symmetric collective.

        The three buffer-writing collectives are instrumented at their call site
        (megatron.core.tensor_parallel.inference_layers) so the real Triton kernels
        still run; returns the ordered ``(ptr, kind, barrier_before)`` trace.
        """
        import megatron.core.tensor_parallel.inference_layers as il

        real_ag = il.multimem_all_gather
        real_rs = il.multimem_reduce_scatter
        real_fused = il.fused_multimem_rs_add_norm_ag
        events = []

        def rec_ag(output_tensor, input_tensor, symm_mem_hdl, *args, **kwargs):
            events.append(
                (symm_mem_hdl.multicast_ptr, "AG", bool(kwargs.get("barrier_before", False)))
            )
            return real_ag(output_tensor, input_tensor, symm_mem_hdl, *args, **kwargs)

        def rec_rs(output_tensor, input_tensor, symm_mem_hdl, *args, **kwargs):
            events.append((symm_mem_hdl.multicast_ptr, "RS", False))
            return real_rs(output_tensor, input_tensor, symm_mem_hdl, *args, **kwargs)

        def rec_fused(residual, symm_buffer_tensor, symm_mem_hdl, *args, **kwargs):
            events.append((symm_mem_hdl.multicast_ptr, "FUSED_RS_AG", False))
            return real_fused(residual, symm_buffer_tensor, symm_mem_hdl, *args, **kwargs)

        with (
            mock.patch.object(il, "multimem_all_gather", rec_ag),
            mock.patch.object(il, "multimem_reduce_scatter", rec_rs),
            mock.patch.object(il, "fused_multimem_rs_add_norm_ag", rec_fused),
        ):
            self._run_serial_mtp_step()

        return events

    def _check_mtp_all_gather_barrier_invariant(self):
        """Skip unless the NVLS path engaged, then enforce the barrier invariant."""
        from megatron.core.inference.communication.torch_symm_triton.utils import (
            is_device_nvls_capable,
        )

        if not is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device())):
            pytest.skip("NVLS multicast requires a Hopper+ GPU (SM >= 9)")
        if parallel_state.get_tensor_model_parallel_world_size() < 2:
            pytest.skip("requires a tensor-model-parallel world size >= 2")

        events = self._collect_symm_collective_trace()

        if not any(kind == "AG" for _, kind, _ in events):
            pytest.skip("NVLS all-gather path did not engage (symmetric memory unavailable)")
        # The MTP path must request at least one buffer-reuse barrier (eh_proj, output
        # projection, or the inner-block qkv) — otherwise the wiring silently regressed.
        assert any(barrier for _, kind, barrier in events if kind == "AG"), (
            "expected the MTP inference path to request barrier_before on at least one "
            f"all-gather, but none did. Trace: {events}"
        )
        self._assert_no_unbarriered_consecutive_all_gathers(events)

    @pytest.mark.internal
    @pytest.mark.skipif(not is_fa_min_version("2.7.3"), reason="needs flash attn for MTP decode")
    @torch.inference_mode()
    def test_mtp_inference_optimized_hybrid_no_unbarriered_consecutive_all_gathers(self):
        """HybridModel + inference-optimized + SP + MTP: no consecutive AG lacks a barrier.

        The main body is a Mamba/attention hybrid ("M*M*"); each of the two MTP depths
        is a single attention section ("*").
        """
        self.setup_model(
            torch.bfloat16,
            static=False,
            tensor_model_parallel_size=2,
            num_speculative_tokens=2,
            max_requests=8,
            mtp_num_layers=2,
            sequence_parallel=True,
            transformer_impl="inference_optimized",
            hybrid_layer_pattern="M*M*/*/*",
        )
        self._check_mtp_all_gather_barrier_invariant()

    def test_mtp_sp_dummy_hidden_uses_full_seq_len(self):
        """Test that chaining MTP depths produces correct SP-format shapes throughout.

        Calls compute_mtp_single_step for multiple depths, feeding each depth's
        hidden output into the next, verifying that hidden states stay in SP
        format [padded_count/tp_size, 1, H] and logits are always gathered to
        [padded_count, 1, vocab_size].
        """
        tp_size = 2
        num_spec = 2
        self.setup_model(
            torch.float32,
            static=False,
            tensor_model_parallel_size=tp_size,
            num_speculative_tokens=num_spec,
            max_requests=tp_size,
            mtp_num_layers=num_spec,
            sequence_parallel=True,
            expert_model_parallel_size=2,
            num_moe_experts=2,
        )

        ctrl = self.text_generation_controller
        unwrapped_model = ctrl.inference_wrapped_model.model

        # Simulate the dummy forward tensor shapes: padded_count == tp_size.
        current_hidden = torch.zeros((1, 1, self.hidden_size), device='cuda', dtype=torch.float32)
        dummy_tokens = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)
        dummy_positions = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)

        for depth in range(num_spec):
            current_hidden, logits = unwrapped_model.compute_mtp_single_step(
                hidden_states=current_hidden,
                next_token_ids=dummy_tokens,
                position_ids=dummy_positions,
            )

            # Hidden stays in SP format across all depths.
            assert current_hidden.shape == (1, 1, self.hidden_size), (
                f"Depth {depth}: expected hidden shape (1, 1, {self.hidden_size}), "
                f"got {current_hidden.shape}"
            )
            # Logits are always gathered to full padded_count.
            assert logits.shape == (tp_size, 1, self.vocab_size), (
                f"Depth {depth}: expected logits shape ({tp_size}, 1, {self.vocab_size}), "
                f"got {logits.shape}"
            )


class TestTextGenerationControllerParallel(TextGenerationControllerTestBase):
    """Tests that require non-default parallel configs (varying tp/pp).

    Each test initializes its own parallel state and tears it down afterward,
    so these are separated from TestTextGenerationController to avoid
    accumulating NCCL communicator memory from repeated init/destroy cycles.
    """

    def teardown_method(self, method):
        InferenceMode.unset_active()
        Utils.destroy_model_parallel()

    def setup_model(self, dtype, **kwargs):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=kwargs.get("tensor_model_parallel_size", 2),
            pipeline_model_parallel_size=kwargs.get("pipeline_model_parallel_size", 1),
            expert_model_parallel_size=kwargs.get("expert_model_parallel_size", 1),
        )
        super().setup_model(dtype, **kwargs)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "tp_size, pp_size", [(1, 1), (1, 2), (2, 1)], ids=["tp1-pp1", "tp1-pp2", "tp2-pp1"]
    )
    def test_logits_are_fp32(self, tp_size, pp_size):
        """Inference holds logits in fp32: the CUDA-graph buffer is allocated in it and at PP 2
        the first stage receives the broadcast in it. The bf16 head emits fp32 directly when TE
        general_gemm is available and upcasts otherwise. With the buffer the model writes each
        step's logits into it inside the forward and the controller asserts the identity every
        step; without it there is none. Generation with and without the buffer samples the same
        tokens (both run the same eager kernels here).
        """
        generated = {}
        for cuda_graph_impl in ("none", "local"):
            if generated:
                self.teardown_method(None)
            self.setup_model(
                torch.bfloat16,
                tensor_model_parallel_size=tp_size,
                pipeline_model_parallel_size=pp_size,
                static=False,
                use_training_random_init=True,
                cuda_graph_impl=cuda_graph_impl,
            )
            controller = self.text_generation_controller
            context = controller.inference_wrapped_model.inference_context
            if cuda_graph_impl == "local":
                assert context.logits_output_buffer is controller._all_logits_cuda
                assert controller._all_logits_cuda.shape[-1] == self.vocab_size
            else:
                assert context.logits_output_buffer is None
                assert controller._all_logits_cuda is None
            generated[cuda_graph_impl] = self._generate_dynamic()
            assert controller._all_logits_cuda.dtype is torch.float32
        assert generated["none"] == generated["local"]

    @pytest.mark.parametrize("static", [True, False])
    @pytest.mark.parametrize("tp_size", [1, 2])
    @pytest.mark.parametrize("pp_size", [1, 2])
    def test_sampled_tokens_match_with_parallelism(self, static, tp_size, pp_size):
        """Verify that sampled tokens match across all parallel ranks."""
        if tp_size == 1 and pp_size == 1:
            pytest.skip(reason="Test requires model parallel size > 1.")

        if not static and not is_fa_min_version("2.7.3"):
            pytest.skip(reason="Need latest flash attn for dynamic batching")

        self.setup_model(
            dtype=torch.bfloat16,
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            static=static,
            use_training_random_init=True,
        )

        self.mock_tokenizer.vocab_size = self.vocab_size
        self.mock_tokenizer.eod = self.vocab_size - 1
        self.mock_tokenizer.detokenize.side_effect = lambda x, skip_special_tokens=False: ' '.join(
            [
                ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                for _ in range(len(x))
            ]
        )
        self.mock_tokenizer.offsets.side_effect = lambda _, s: [
            i for i, c in enumerate(s) if c == ' '
        ] + [len(s)]

        # Prepare requests.
        active_requests: Dict[str, InferenceRequest] = OrderedDict()
        for i in range(self.batch_size):
            prompt = "sample" * (i + 1)
            prompt_tokens = torch.randint(
                low=0, high=self.vocab_size - 1, size=(len(prompt),)
            ).tolist()
            request_id = str(i)
            inference_request = InferenceRequest(
                request_id=request_id,
                prompt=prompt,
                sampling_params=SamplingParams(
                    top_k=10, num_tokens_to_generate=25, return_log_probs=True
                ),
                arrival_time=time.time(),
                prompt_tokens=prompt_tokens,
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests[request_id] = inference_request

        # Generate tokens.
        if static:
            requests = self.text_generation_controller.generate_all_output_tokens_static_batch(
                active_requests
            )
            all_generated_tokens = [req.generated_tokens.tolist() for req in requests.values()]
        else:
            all_generated_tokens = [[] for _ in range(len(active_requests))]
            context = self.text_generation_controller.inference_wrapped_model.inference_context
            for request_id, request in active_requests.items():
                context.add_request(
                    DynamicInferenceRequest(
                        request_id=int(request_id),
                        prompt_tokens=torch.tensor(
                            request.prompt_tokens,
                            dtype=torch.long,
                            device=torch.cuda.current_device(),
                        ),
                        sampling_params=SamplingParams(
                            top_k=10, return_log_probs=True, num_tokens_to_generate=25
                        ),
                    )
                )
            expected_active_requests = set(int(x) for x in active_requests.keys())
            while context.has_unfinished_requests():
                result = self.text_generation_controller.generate_output_tokens_dynamic_batch()
                new_tokens = result["sample"]
                active_ids = result["active_request_ids"].tolist()
                finished_ids = result["finished_request_ids"].tolist()
                assert len(new_tokens) == len(expected_active_requests)
                assert set(active_ids) == expected_active_requests
                expected_active_requests -= set(finished_ids)
                for i, token in enumerate(new_tokens.tolist()):
                    all_generated_tokens[i].append(token)

        # Wait for all communication to complete before proceeding.
        torch.distributed.barrier()

        # Collect all the generated tokens for each request from each rank in the
        # model parallel group.
        mp_group = parallel_state.get_model_parallel_group()
        mp_ranks = torch.distributed.get_process_group_ranks(mp_group)
        local_rank = torch.distributed.get_rank()
        tokens_per_rank = {}
        tokens_per_rank[local_rank] = all_generated_tokens

        for i in mp_ranks:
            if i == local_rank:
                batch_size = torch.tensor(
                    len(tokens_per_rank[local_rank]),
                    dtype=torch.long,
                    device=torch.cuda.current_device(),
                )
            else:
                tokens_per_rank[i] = []
                batch_size = torch.empty(1, dtype=torch.long, device=torch.cuda.current_device())
            torch.distributed.broadcast(batch_size, group=mp_group, src=i)

            for j in range(batch_size.item()):
                if i == local_rank:
                    sequence_length = torch.tensor(
                        len(tokens_per_rank[local_rank][j]),
                        dtype=torch.int32,
                        device=torch.cuda.current_device(),
                    )
                else:
                    sequence_length = torch.empty(
                        1, dtype=torch.int32, device=torch.cuda.current_device()
                    )
                torch.distributed.broadcast(sequence_length, group=mp_group, src=i)

                if i == local_rank:
                    generated_tokens = torch.tensor(
                        tokens_per_rank[local_rank][j],
                        dtype=torch.long,
                        device=torch.cuda.current_device(),
                    )
                else:
                    generated_tokens = torch.empty(
                        sequence_length.item(), dtype=torch.long, device=torch.cuda.current_device()
                    )
                torch.distributed.broadcast(generated_tokens, group=mp_group, src=i)

                if i != local_rank:
                    tokens_per_rank[i].append(generated_tokens.tolist())

        # Ensure that every rank in the model parallel group produced the same tokens.
        for i in mp_ranks:
            if i == local_rank:
                continue
            for j, (expected, actual) in enumerate(
                zip(tokens_per_rank[local_rank], tokens_per_rank[i])
            ):
                assert (
                    expected == actual
                ), f"Rank {i} tokens differ from rank {local_rank} tokens for request {j}"

    @pytest.mark.parametrize("static", [True, False])
    @pytest.mark.parametrize("enable_prefix_caching", [True, False])
    def test_sampled_tokens_dp_mismatch(self, static, enable_prefix_caching):
        """
        TextGenerationController should generate different tokens
        on every DP rank given the same prompt / request.
        """
        if not static and not is_fa_min_version("2.7.3"):
            pytest.skip(reason="Need latest flash attn for dynamic batching")

        self.setup_model(
            dtype=torch.bfloat16,
            # Set all model parallelisms to 1.
            # No rank should shard the model.
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            # Test all batching and balancing strategies.
            static=static,
            enable_prefix_caching=enable_prefix_caching,
            # Set a random seed for generation, so we can
            # verify that different DP ranks produce disparate
            # generations given the DP rank seed offset.
            # Without this, generations will always be random
            # and we don't be able to verify DP disparity.
            use_training_random_init=True,
        )
        # Ensure only data parallelism is used. This is critical since
        # we expect generation parity across model parallel ranks.
        dp_size = parallel_state.get_data_parallel_group().size()
        assert (
            dp_size == torch.distributed.get_world_size()
        ), "[test_sampled_tokens_dp_mismatch] Expected DP size to match WORLD size for this DP disparity test."

        # Prepare requests.
        active_requests: Dict[str, InferenceRequest] = OrderedDict()
        for i in range(self.batch_size):
            # Create a batch of constant prompts to test DP disparity.
            # Same inputs should produce different outputs.
            prompt = "sample" * (i + 1)
            prompt_tokens = [1] * (i + 1)
            request_id = str(i)
            inference_request = InferenceRequest(
                request_id=request_id,
                prompt=prompt,
                sampling_params=SamplingParams(
                    top_k=10, num_tokens_to_generate=25, return_log_probs=True
                ),
                arrival_time=time.time(),
                prompt_tokens=prompt_tokens,
                status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
            )
            active_requests[request_id] = inference_request

        # Generate tokens for each sample of the batch.
        if static:
            # Static batching requires dummy metadata and functions.
            self.mock_tokenizer.vocab_size = self.vocab_size
            self.mock_tokenizer.eod = self.vocab_size - 1
            self.mock_tokenizer.detokenize.side_effect = (
                lambda x, skip_special_tokens=False: ' '.join(
                    [
                        ''.join(random.choices(string.ascii_letters, k=random.randint(4, 10)))
                        for _ in range(len(x))
                    ]
                )
            )
            self.mock_tokenizer.offsets.side_effect = lambda _, s: [
                i for i, c in enumerate(s) if c == ' '
            ] + [len(s)]

            # Generate.
            requests = self.text_generation_controller.generate_all_output_tokens_static_batch(
                active_requests
            )
            all_generated_tokens = [req.generated_tokens.tolist() for req in requests.values()]
        else:
            all_generated_tokens = [[] for _ in range(len(active_requests))]
            context = self.text_generation_controller.inference_wrapped_model.inference_context
            for request_id, request in active_requests.items():
                context.add_request(
                    DynamicInferenceRequest(
                        request_id=int(request_id),
                        prompt_tokens=torch.tensor(
                            request.prompt_tokens,
                            dtype=torch.long,
                            device=torch.cuda.current_device(),
                        ),
                        sampling_params=SamplingParams(
                            top_k=10, return_log_probs=True, num_tokens_to_generate=25
                        ),
                    )
                )
            expected_active_requests = set(int(x) for x in active_requests.keys())
            while context.has_unfinished_requests():
                result = self.text_generation_controller.generate_output_tokens_dynamic_batch()
                new_tokens = result["sample"]
                active_ids = result["active_request_ids"].tolist()
                finished_ids = result["finished_request_ids"].tolist()
                assert len(new_tokens) == len(expected_active_requests)
                assert set(active_ids) == expected_active_requests
                expected_active_requests -= set(finished_ids)
                for i, token in enumerate(new_tokens.tolist()):
                    all_generated_tokens[i].append(token)

            # Wait for all requests on all host ranks to complete before proceeding.
            torch.distributed.barrier()

        # All-gather the generated tokens on every DP rank.
        all_dp_generated_tokens = [None] * dp_size
        torch.distributed.all_gather_object(all_dp_generated_tokens, all_generated_tokens)
        for i in range(self.batch_size):
            # Get the i-th generation for each DP rank.
            dp_batch = [tuple(batch[i]) for batch in all_dp_generated_tokens]
            assert len(set(dp_batch)) == len(
                dp_batch
            ), "Detected duplicate generations across DP ranks."
