# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for CUDA-graphed MTP (Multi-Token Prediction) inference.

Verifies that:
1. CUDA graph replay produces the same output as eager execution (no extra
   padding in the CUDA graphed case).
2. CUDA graphs work correctly with sequence parallelism (padding is applied
   to make batch sizes divisible by TP).
3. CUDA graphs work correctly with expert parallelism and dummy ranks.

Uses DynamicInferenceEngine for CUDA graph warmup so MTP graph capture
logic matches production code exactly.
"""

import functools
import itertools
import subprocess
import sys
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.inference.batch_dimensions_utils import InferenceBatchDimensions
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest, Status
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.backends import LocalSpecProvider, get_backend_from_config
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_inference_spec,
    get_gpt_mtp_block_spec,
    get_gpt_mtp_block_spec_for_backend,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import HAVE_FA3, HAVE_FA4, HAVE_FMLA
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionBlockSubmodules,
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.utils import unwrap_model
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

# --------------------------------------------------------------------------- #
#  HybridModel helpers
#
#  GPTModel is deprecated (it logs a deprecation warning and takes critical bug fixes only),
#  so every model-building test class below is parametrized over `model_type` in
#  ("gpt", "hybrid"). The GPT arm is retained deliberately: `MultiTokenPredictionLayer`
#  forks on `mtp_layer_pattern is not None`, and the GPT arm exercises the single
#  `TransformerLayer` branch plus the `not is_hybrid_model` branch of the
#  `enable_mtp_kv_cache` gate in `DynamicInferenceContext`.
# --------------------------------------------------------------------------- #


def _build_hybrid_stack_spec(num_experts=None):
    """Build a minimal HybridStack spec using local (non-TE) modules."""
    attention_layer_spec = get_gpt_layer_local_spec(num_experts=num_experts)

    backend = LocalSpecProvider()
    norm_impl = backend.layer_norm()
    col_linear_impl = backend.column_parallel_linear()

    mtp_layer_spec = ModuleSpec(
        module=MultiTokenPredictionLayer,
        submodules=MultiTokenPredictionLayerSubmodules(
            enorm=norm_impl,
            hnorm=norm_impl,
            eh_proj=col_linear_impl,
            mtp_model_layer=None,
            layer_norm=norm_impl,
        ),
    )
    mtp_block_spec = ModuleSpec(
        module=MultiTokenPredictionBlock,
        submodules=MultiTokenPredictionBlockSubmodules(layer_specs=[mtp_layer_spec]),
    )

    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            attention_layer=attention_layer_spec, mtp_block_spec=mtp_block_spec
        ),
    )


def _hybrid_pattern(num_layers, mtp_num_layers):
    """Attention-only main pattern plus one single-attention block per MTP depth.

    `*` denotes a whole GPT-equivalent block here rather than the canonical `*-` attention/
    MLP split from `docs/user-guide/hybrid-model-migration.md`, because
    `_build_hybrid_stack_spec` supplies `get_gpt_layer_local_spec` as the attention layer and
    that spec already carries its own MLP/MoE sublayer. So `num_layers` symbols reproduce the
    GPT arm's `num_layers` blocks one-for-one.

    Each `/<block>` is one MTP depth (`parse_hybrid_pattern`), and a single-`*` MTP block keeps
    the head one non-recurrent attention layer, which is what `enable_mtp_kv_cache` requires.
    """
    return "*" * num_layers + "/*" * mtp_num_layers


# --------------------------------------------------------------------------- #
#  TestMTPCudaGraphInference (TP = 2)
# --------------------------------------------------------------------------- #


class TestMTPCudaGraphInference:
    """Tests for MTP CUDA-graphed inference with tensor parallelism.

    All tests require at least 2 GPUs (TP = 2).  Uses DynamicInferenceEngine
    for CUDA graph warmup so MTP graph capture matches production code.
    """

    HIDDEN_SIZE = 32
    VOCAB_SIZE = 100
    MAX_SEQ_LEN = 64
    NUM_LAYERS = 4
    NUM_ATTN_HEADS = 4
    TP_SIZE = 2

    @classmethod
    def setup_class(cls):
        if Utils.world_size < cls.TP_SIZE:
            pytest.skip(f"Need at least {cls.TP_SIZE} GPUs")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=cls.TP_SIZE, pipeline_model_parallel_size=1
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        Utils.destroy_model_parallel()

    def teardown_method(self):
        delete_cuda_graphs()

    # ---- helpers ---------------------------------------------------------- #

    def _build_model(
        self,
        *,
        sequence_parallel=False,
        mtp_num_layers=2,
        mtp_use_repeated_layer=False,
        model_type='gpt',
    ):
        """Build a GPT or Hybrid model with MTP layers and local CUDA graph support."""
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        config = TransformerConfig(
            flash_attention_version=2,
            num_layers=self.NUM_LAYERS,
            hidden_size=self.HIDDEN_SIZE,
            num_attention_heads=self.NUM_ATTN_HEADS,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.local,
            params_dtype=torch.bfloat16,
            tensor_model_parallel_size=self.TP_SIZE,
            pipeline_model_parallel_size=1,
            pipeline_dtype=torch.bfloat16,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            sequence_parallel=sequence_parallel,
            cuda_graph_impl="local",
        )
        if model_type == 'gpt':
            layer_spec = get_gpt_layer_local_spec()
            mtp_block_spec = get_gpt_mtp_block_spec(
                config=config, spec=layer_spec, use_transformer_engine=False
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=layer_spec,
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                mtp_block_spec=mtp_block_spec,
                position_embedding_type="none",
            ).cuda()
        elif model_type == 'hybrid':
            model = HybridModel(
                config=config,
                hybrid_stack_spec=_build_hybrid_stack_spec(),
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                hybrid_layer_pattern=_hybrid_pattern(self.NUM_LAYERS, mtp_num_layers),
                # GPTModel defaults to learned_absolute; HybridModel defaults to 'none'.
                # Pin it so both arms build the same position-embedding stack.
                position_embedding_type='none',
            ).cuda()
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_engine(
        self,
        *,
        sequence_parallel=False,
        mtp_num_layers=2,
        mtp_use_repeated_layer=False,
        num_speculative_tokens=2,
        max_requests=16,
        model_type='gpt',
    ):
        """Build a DynamicInferenceEngine with automatic MTP CUDA graph warmup.

        The engine's `__init__` calls `create_cuda_graphs()` which captures
        both decoder and MTP CUDA graphs, matching production warmup exactly.
        """
        delete_cuda_graphs()
        model = self._build_model(
            sequence_parallel=sequence_parallel,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            model_type=model_type,
        )
        config = model.config
        context = DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                materialize_only_last_token_logits=False,
                num_speculative_tokens=num_speculative_tokens,
                block_size_tokens=256,
                max_requests=max_requests,
                num_cuda_graphs=-1,
                sampling_backend='torch',
            ),
        )
        wrapped = GPTInferenceWrapper(model, context)
        wrapped.model_is_pipeline_parallel = False
        mock_tokenizer = mock.Mock(eod=self.VOCAB_SIZE - 1)
        ctrl = TextGenerationController(inference_wrapped_model=wrapped, tokenizer=mock_tokenizer)
        engine = DynamicInferenceEngine(ctrl, context)
        return engine

    @staticmethod
    def _get_mtp_warmed_batch_sizes(engine):
        """Return the MTP batch sizes (padded req_counts) warmed by the engine.

        These are the `n` values for which MTP CUDA graphs were captured.
        Hidden states shape is `[n // tp, 1, H]` with SP, `[n, 1, H]` without.
        Token/position IDs are always `[1, n]`.
        """
        context = engine.context
        model_config = engine.controller.inference_wrapped_model.model.config
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        sp_enabled = model_config.sequence_parallel and tp_size > 1
        sizes = set()
        for dim in context.cuda_graph_batch_dimensions_list:
            n = dim.req_count
            if sp_enabled:
                n += (tp_size - n % tp_size) % tp_size
            if n > 0:
                sizes.add(n)
        return sorted(sizes)

    @staticmethod
    def _mtp_kwargs(use_graph, batch_size, mtp_depth):
        """Construct call-site kwargs that route `compute_mtp_single_step` to
        either CUDA graph replay or eager execution.

        The wrapped `compute_mtp_single_step` honors `eager=True` to bypass the
        manager and `cache_key=...` for O(1) runner lookup.
        """
        if use_graph:
            return {"cache_key": ("mtp", batch_size, mtp_depth)}
        return {"eager": True}

    @staticmethod
    def _assert_mtp_cuda_graphs_were_replayed(model, expect_replayed):
        """Assert that MTP CUDA graphs were (or were not) replayed.

        MTP runners are stored in the CudaGraphManager's lookup table
        rather than the global inference record.  A runner with
        `fwd_graph_recorded=True` confirms the graph was captured and
        replayed. Both families count: the cache-free ("mtp", ...) graphs, and
        the KV-aware ("mtp_kv", ...) graphs used when the MTP KV cache is on.
        """
        unwrapped = unwrap_model(model)
        manager = getattr(unwrapped, '_mtp_cudagraph_manager', None)
        if manager is None:
            assert not expect_replayed, "No MTP CudaGraphManager found on the model"
            return
        table = manager.custom_cudagraphs_lookup_table
        mtp_runners = [
            v for k, v in table.items() if isinstance(k, tuple) and k[0] in ('mtp', 'mtp_kv')
        ]
        if expect_replayed:
            assert (
                len(mtp_runners) > 0
            ), "Expected MTP CUDA graphs to be replayed, but no MTP runners found"
            for runner in mtp_runners:
                assert runner.fwd_graph_recorded, (
                    "Expected MTP CUDA graph to be recorded and replayed, "
                    f"but runner for {runner.base_module.__class__.__name__} "
                    "has fwd_graph_recorded=False"
                )
        else:
            recorded = [r for r in mtp_runners if r.fwd_graph_recorded]
            assert len(recorded) == 0, (
                f"Expected no MTP CUDA graph replay, but {len(recorded)} "
                "runners have fwd_graph_recorded=True"
            )

    # ---- Test 1: graph output matches eager (no additional padding) ------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_cuda_graph_output_matches_eager(self, mtp_use_repeated_layer, model_type):
        """CUDA graph replay produces the same output as eager execution.

        The batch sizes exactly match warmed-up graphs (from the engine's
        CUDA graph warmup), so there is no additional padding.  Both paths
        must produce identical hidden states and logits.
        """
        engine = self._build_engine(
            mtp_use_repeated_layer=mtp_use_repeated_layer, model_type=model_type
        )
        model = engine.controller.inference_wrapped_model.model
        unwrapped = unwrap_model(model)
        batch_sizes = self._get_mtp_warmed_batch_sizes(engine)
        assert len(batch_sizes) > 0, "Engine did not warm up any MTP CUDA graphs"

        mtp_depth = None if unwrapped.mtp.mtp_use_repeated_layer else 0

        for batch_size in batch_sizes[:3]:
            hidden = torch.randn(
                batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
            )
            dist.broadcast(hidden, src=0)
            token_ids = torch.randint(0, self.VOCAB_SIZE, (1, batch_size), device='cuda')
            dist.broadcast(token_ids, src=0)
            position_ids = torch.arange(batch_size, device='cuda', dtype=torch.int64).unsqueeze(0)

            h_graph, logits_graph = unwrapped.compute_mtp_single_step(
                hidden_states=hidden.clone(),
                next_token_ids=token_ids.clone(),
                position_ids=position_ids.clone(),
                depth=mtp_depth,
                **self._mtp_kwargs(use_graph=True, batch_size=batch_size, mtp_depth=mtp_depth),
            )
            h_graph = h_graph.clone()
            logits_graph = logits_graph.clone()

            h_eager, logits_eager = unwrapped.compute_mtp_single_step(
                hidden_states=hidden.clone(),
                next_token_ids=token_ids.clone(),
                position_ids=position_ids.clone(),
                depth=mtp_depth,
                **self._mtp_kwargs(use_graph=False, batch_size=batch_size, mtp_depth=mtp_depth),
            )

            torch.testing.assert_close(
                h_graph, h_eager, msg=f"Hidden mismatch at batch_size={batch_size}"
            )
            torch.testing.assert_close(
                logits_graph, logits_eager, msg=f"Logits mismatch at batch_size={batch_size}"
            )

        self._assert_mtp_cuda_graphs_were_replayed(model, True)

    # ---- Test 2: graph matches eager with sequence parallelism ------------ #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_cuda_graph_output_matches_eager_with_sp(self, mtp_use_repeated_layer, model_type):
        """CUDA graph replay matches eager with sequence parallelism.

        Hidden states are in scattered SP format `[batch_size/TP, 1, H]`.
        Token/position IDs remain at full `[1, batch_size]`.  Both paths
        must produce identical outputs.
        """
        engine = self._build_engine(
            sequence_parallel=True,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            model_type=model_type,
        )
        model = engine.controller.inference_wrapped_model.model
        unwrapped = unwrap_model(model)
        tp_group = parallel_state.get_tensor_model_parallel_group()
        batch_sizes = self._get_mtp_warmed_batch_sizes(engine)
        assert len(batch_sizes) > 0, "Engine did not warm up any MTP CUDA graphs"

        mtp_depth = None if unwrapped.mtp.mtp_use_repeated_layer else 0

        for batch_size in batch_sizes[:3]:
            hidden = torch.randn(
                batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
            )
            dist.broadcast(hidden, src=0)
            hidden_sp = scatter_to_sequence_parallel_region(hidden, group=tp_group)

            token_ids = torch.randint(0, self.VOCAB_SIZE, (1, batch_size), device='cuda')
            dist.broadcast(token_ids, src=0)
            position_ids = torch.arange(batch_size, device='cuda', dtype=torch.int64).unsqueeze(0)

            h_graph, logits_graph = unwrapped.compute_mtp_single_step(
                hidden_states=hidden_sp.clone(),
                next_token_ids=token_ids.clone(),
                position_ids=position_ids.clone(),
                depth=mtp_depth,
                **self._mtp_kwargs(use_graph=True, batch_size=batch_size, mtp_depth=mtp_depth),
            )
            h_graph = h_graph.clone()
            logits_graph = logits_graph.clone()

            h_eager, logits_eager = unwrapped.compute_mtp_single_step(
                hidden_states=hidden_sp.clone(),
                next_token_ids=token_ids.clone(),
                position_ids=position_ids.clone(),
                depth=mtp_depth,
                **self._mtp_kwargs(use_graph=False, batch_size=batch_size, mtp_depth=mtp_depth),
            )

            torch.testing.assert_close(
                h_graph, h_eager, msg=f"Hidden mismatch at batch_size={batch_size}"
            )
            torch.testing.assert_close(
                logits_graph, logits_eager, msg=f"Logits mismatch at batch_size={batch_size}"
            )

        self._assert_mtp_cuda_graphs_were_replayed(model, True)

    # ---- Test 3: end-to-end _compute_serial_mtp_and_sample with SP ------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_cuda_graph_sp_padding_end_to_end(self, mtp_use_repeated_layer, model_type):
        """Full `_compute_serial_mtp_and_sample` with CUDA graphs and SP.

        Active request counts that are not multiples of TP are padded.
        The engine's CUDA graph warmup pre-captures MTP graphs for the
        padded batch sizes.  Verifies that padding, SP scatter/gather, and
        MTP forward all work correctly through the CUDA graph path.
        """
        tp_size = self.TP_SIZE
        num_spec = 2
        max_requests = 16
        engine = self._build_engine(
            sequence_parallel=True,
            mtp_num_layers=num_spec,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            num_speculative_tokens=num_spec,
            max_requests=max_requests,
            model_type=model_type,
        )
        ctrl = engine.controller
        context = engine.context
        model = ctrl.inference_wrapped_model.model
        unwrapped = unwrap_model(model)

        mtp_sizes = self._get_mtp_warmed_batch_sizes(engine)

        # Find active_request_counts whose TP-padded values match warmed MTP sizes.
        active_counts = []
        for n in mtp_sizes:
            for active in range(n, 0, -1):
                padded = active + (tp_size - active % tp_size) % tp_size
                if padded == n and active <= max_requests:
                    active_counts.append(active)
                    break
        assert len(active_counts) > 0, "No valid active request counts found"

        for active_request_count in active_counts[:4]:
            padded_count = (
                active_request_count + (tp_size - active_request_count % tp_size) % tp_size
            )

            context.reset()
            context.total_request_count = active_request_count
            context.paused_request_count = 0
            context.request_kv_length_offsets[:active_request_count] = torch.arange(
                active_request_count, dtype=torch.int32, device='cuda'
            )
            context.request_query_lengths[:active_request_count] = torch.ones(
                active_request_count, dtype=torch.int32, device='cuda'
            )

            ctrl.num_speculative_tokens = num_spec
            ctrl._init_mtp_sampling_tensors()
            ctrl._mtp_token_ids_buf.zero_()
            ctrl._mtp_position_ids_buf.zero_()
            ctrl._sampled_tokens_cuda[:active_request_count] = torch.remainder(
                torch.arange(active_request_count, device='cuda'), self.VOCAB_SIZE
            )

            tp_rank = parallel_state.get_tensor_model_parallel_rank()

            torch.manual_seed(42)
            full_hidden = torch.randn(
                padded_count, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
            )
            dist.broadcast(full_hidden, src=0)
            local_hidden = full_hidden.chunk(tp_size)[tp_rank].contiguous()
            context.mtp_decoder_hidden_states = local_hidden

            ctrl._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')
            ctrl._mtp_resolved_padded_count = padded_count
            context._using_cuda_graph_this_step = True

            # Greedy sampling for all active requests.
            context.active_request_metadata["temperature"][:active_request_count] = 1.0
            context.active_request_metadata["top_k"][:active_request_count] = 1
            context.active_request_metadata["top_p"][:active_request_count] = 0.0
            context.active_request_metadata["is_greedy"][:active_request_count] = True

            ctrl._compute_serial_mtp_and_sample()

            for depth in range(num_spec):
                sampled = ctrl._sampled_mtp_tokens_cuda[depth, :active_request_count]
                assert sampled.shape == (
                    active_request_count,
                ), f"active={active_request_count}, depth={depth}"
                assert sampled.dtype == torch.int64
                assert torch.all(sampled >= 0) and torch.all(sampled < self.VOCAB_SIZE)

            assert context.mtp_decoder_hidden_states is None

        self._assert_mtp_cuda_graphs_were_replayed(model, True)

    # ---- Test 4: SP padding graph vs eager produces same MTP tokens ------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_cuda_graph_sp_padding_matches_eager(self, mtp_use_repeated_layer, model_type):
        """With SP padding, CUDA graph path produces the same MTP tokens as eager.

        Uses a single engine (shared model weights) and toggles the CUDA
        graph flag between runs.  Both paths receive identical inputs and
        must produce the same sampled MTP tokens.
        """
        tp_size = self.TP_SIZE
        num_spec = 2
        max_requests = 16
        engine = self._build_engine(
            sequence_parallel=True,
            mtp_num_layers=num_spec,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            num_speculative_tokens=num_spec,
            max_requests=max_requests,
            model_type=model_type,
        )
        ctrl = engine.controller
        context = engine.context
        model = ctrl.inference_wrapped_model.model

        mtp_sizes = self._get_mtp_warmed_batch_sizes(engine)

        # Find active counts that require TP padding (active % tp != 0).
        active_counts = []
        for n in mtp_sizes:
            for active in range(n, 0, -1):
                padded = active + (tp_size - active % tp_size) % tp_size
                if padded == n and active % tp_size != 0 and active <= max_requests:
                    active_counts.append(active)
                    break
        assert len(active_counts) > 0, "No active counts with TP padding found"

        for active_request_count in active_counts[:2]:
            padded_count = (
                active_request_count + (tp_size - active_request_count % tp_size) % tp_size
            )

            def _run_mtp(use_cuda_graph):
                """Set up state and run MTP, returning sampled tokens."""
                unwrapped = unwrap_model(model)
                context.reset()
                context.total_request_count = active_request_count
                context.paused_request_count = 0
                context.request_kv_length_offsets[:active_request_count] = torch.arange(
                    active_request_count, dtype=torch.int32, device='cuda'
                )
                context.request_query_lengths[:active_request_count] = torch.ones(
                    active_request_count, dtype=torch.int32, device='cuda'
                )

                ctrl.num_speculative_tokens = num_spec
                ctrl._init_mtp_sampling_tensors()
                ctrl._mtp_token_ids_buf.zero_()
                ctrl._mtp_position_ids_buf.zero_()
                ctrl._sampled_tokens_cuda[:active_request_count] = torch.remainder(
                    torch.arange(active_request_count, device='cuda'), self.VOCAB_SIZE
                )

                if use_cuda_graph:
                    ctrl._mtp_resolved_padded_count = padded_count
                    context._using_cuda_graph_this_step = True
                else:
                    ctrl._mtp_resolved_padded_count = None
                    context._using_cuda_graph_this_step = False

                tp_rank = parallel_state.get_tensor_model_parallel_rank()

                torch.manual_seed(42)
                full_hidden = torch.randn(
                    padded_count, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
                )
                dist.broadcast(full_hidden, src=0)
                local_hidden = full_hidden.chunk(tp_size)[tp_rank].contiguous()
                context.mtp_decoder_hidden_states = local_hidden

                ctrl._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')
                # Greedy sampling for all active requests.
                context.active_request_metadata["temperature"][:active_request_count] = 1.0
                context.active_request_metadata["top_k"][:active_request_count] = 1
                context.active_request_metadata["top_p"][:active_request_count] = 0.0
                context.active_request_metadata["is_greedy"][:active_request_count] = True

                ctrl._compute_serial_mtp_and_sample()
                # CUDA graph replay is asynchronous, and this test reuses the controller's
                # staging buffers immediately for the eager comparison.
                torch.cuda.synchronize()

                return [
                    ctrl._sampled_mtp_tokens_cuda[d, :active_request_count].clone()
                    for d in range(num_spec)
                ]

            graph_tokens = _run_mtp(use_cuda_graph=True)
            self._assert_mtp_cuda_graphs_were_replayed(model, True)
            eager_tokens = _run_mtp(use_cuda_graph=False)

            for depth in range(num_spec):
                assert torch.equal(graph_tokens[depth], eager_tokens[depth]), (
                    f"active={active_request_count}, depth={depth}: "
                    f"graph tokens {graph_tokens[depth].tolist()} != "
                    f"eager tokens {eager_tokens[depth].tolist()}"
                )

    # ---- Test 5: multiple MTP depths with CUDA graphs --------------------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_cuda_graph_multi_depth(self, mtp_use_repeated_layer, model_type):
        """Run multiple MTP depths with CUDA graphs enabled.

        Verifies that the hidden output from one depth feeds correctly into
        the next depth through the same CUDA graph, producing valid outputs
        at every depth.
        """
        num_depths = 2
        engine = self._build_engine(
            mtp_num_layers=num_depths,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            model_type=model_type,
        )
        model = engine.controller.inference_wrapped_model.model
        unwrapped = unwrap_model(model)
        batch_sizes = self._get_mtp_warmed_batch_sizes(engine)
        assert len(batch_sizes) > 0, "Engine did not warm up any MTP CUDA graphs"

        use_repeated = unwrapped.mtp.mtp_use_repeated_layer

        batch_size = batch_sizes[0]

        hidden = torch.randn(batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16)
        dist.broadcast(hidden, src=0)
        token_ids = torch.randint(0, self.VOCAB_SIZE, (1, batch_size), device='cuda')
        dist.broadcast(token_ids, src=0)
        position_ids = torch.arange(batch_size, device='cuda', dtype=torch.int64).unsqueeze(0)

        current_hidden = hidden.clone()
        for depth in range(num_depths):
            mtp_depth = None if use_repeated else depth
            current_hidden, logits = unwrapped.compute_mtp_single_step(
                hidden_states=current_hidden,
                next_token_ids=token_ids.clone(),
                position_ids=position_ids.clone(),
                depth=mtp_depth,
                **self._mtp_kwargs(use_graph=True, batch_size=batch_size, mtp_depth=mtp_depth),
            )
            current_hidden = current_hidden.clone()

            assert current_hidden.shape == (batch_size, 1, self.HIDDEN_SIZE), (
                f"Depth {depth}: expected hidden shape ({batch_size}, 1, {self.HIDDEN_SIZE}), "
                f"got {current_hidden.shape}"
            )
            assert logits.shape == (batch_size, 1, self.VOCAB_SIZE), (
                f"Depth {depth}: expected logits shape ({batch_size}, 1, {self.VOCAB_SIZE}), "
                f"got {logits.shape}"
            )
            assert torch.all(
                torch.isfinite(logits)
            ), f"Depth {depth}: logits contain non-finite values"

        self._assert_mtp_cuda_graphs_were_replayed(model, True)

    # ---- Test 6: caller-driven eager bypass for non-warmed shapes --------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("mtp_use_repeated_layer", [False, True])
    @torch.inference_mode()
    def test_eager_bypass_for_non_warmed_shape(self, mtp_use_repeated_layer, model_type):
        """Passing `eager=True` runs `compute_mtp_single_step` outside the
        CudaGraphManager wrapper. This is the canonical caller-side fallback
        for a shape that warmup did not capture.
        """
        engine = self._build_engine(
            mtp_use_repeated_layer=mtp_use_repeated_layer, model_type=model_type
        )
        model = engine.controller.inference_wrapped_model.model
        unwrapped = unwrap_model(model)
        warmed_sizes = set(self._get_mtp_warmed_batch_sizes(engine))

        # Find a batch size with no matching CUDA graph.
        fallback_size = None
        for candidate in range(1, 32):
            if candidate not in warmed_sizes:
                fallback_size = candidate
                break
        assert fallback_size is not None, "Could not find a non-warmed batch size"

        mtp_depth = None if unwrapped.mtp.mtp_use_repeated_layer else 0

        hidden = torch.randn(
            fallback_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
        )
        dist.broadcast(hidden, src=0)
        token_ids = torch.randint(0, self.VOCAB_SIZE, (1, fallback_size), device='cuda')
        dist.broadcast(token_ids, src=0)
        position_ids = torch.arange(fallback_size, device='cuda', dtype=torch.int64).unsqueeze(0)

        h_out, logits = unwrapped.compute_mtp_single_step(
            hidden_states=hidden.clone(),
            next_token_ids=token_ids.clone(),
            position_ids=position_ids.clone(),
            depth=mtp_depth,
            eager=True,
        )

        assert h_out.shape == (fallback_size, 1, self.HIDDEN_SIZE)
        assert logits.shape == (fallback_size, 1, self.VOCAB_SIZE)
        assert torch.all(torch.isfinite(logits))

    # ---- Test 7: delete_cuda_graphs resets MTP runners -------------------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @torch.inference_mode()
    def test_delete_cuda_graphs_resets_mtp_runners(self, model_type):
        """`delete_cuda_graphs()` resets MTP CUDA graph runners.

        MTP runners join the standard `cudagraph_inference_record`, so the
        standard cleanup loop resets their `fwd_graph_recorded` flag.
        """
        engine = self._build_engine(model_type=model_type)
        model = engine.controller.inference_wrapped_model.model

        self._assert_mtp_cuda_graphs_were_replayed(model, True)

        unwrapped = unwrap_model(model)
        manager = getattr(unwrapped, '_mtp_cudagraph_manager', None)
        assert manager is not None
        assert len(manager.cudagraph_runners) > 0
        assert all(r.fwd_graph_recorded for r in manager.cudagraph_runners)

        delete_cuda_graphs()

        assert all(not r.fwd_graph_recorded for r in manager.cudagraph_runners)
        assert all(r.fwd_graph is None for r in manager.cudagraph_runners)

    # ---- Test 8: last_token_logits under CUDA graph padding ---------------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @torch.inference_mode()
    def test_last_token_logits_cuda_graph_padding(self, model_type):
        """num_last_token_logits returns padded count and last_token_logits
        produces the correct shape under CUDA graph padding.

        Uses add_request + update_requests to build real decode batches, then
        verifies that under CUDA graph matching:
        1. num_last_token_logits uses the padded decode count from the matched graph
        2. last_token_logits returns the padded number of rows
        3. The real (unpadded) index positions are sequential 0..N-1
        """
        num_spec = 2
        max_requests = 16
        engine = self._build_engine(
            num_speculative_tokens=num_spec, max_requests=max_requests, model_type=model_type
        )
        context = engine.context
        tokens_per_decode = num_spec + 1

        # Collect decode-only graph sizes to pick active counts that will match.
        decode_graph_sizes = sorted(
            {
                dim.decode_req_count
                for dim in context.cuda_graph_batch_dimensions_list
                if dim.prefill_req_count == 0 and dim.decode_req_count > 1
            }
        )
        assert len(decode_graph_sizes) > 0, "No decode-only graph dims found"

        # Use active counts 1 less than some graph sizes to guarantee padding.
        active_counts = [s - 1 for s in decode_graph_sizes if s >= 2][:3]
        assert len(active_counts) > 0, "No sub-capacity decode graph dims found"

        for active_decode_count in active_counts:
            context.reset()

            # Add prefill requests, then step them into decode state.
            prompt_length = 10
            for i in range(active_decode_count):
                req = DynamicInferenceRequest(
                    request_id=i,
                    prompt_tokens=torch.arange(prompt_length, device='cuda'),
                    sampling_params=SamplingParams(num_tokens_to_generate=100),
                )
                context.add_request(req)

            context.initialize_attention_state()

            active_mask = torch.ones(active_decode_count, device='cuda', dtype=torch.int32)
            new_tokens = torch.arange(active_decode_count, device='cuda')
            new_spec = torch.arange(num_spec * active_decode_count, device='cuda').reshape(
                num_spec, active_decode_count
            )
            context.update_requests(
                active_requests_mask=active_mask,
                new_tokens=new_tokens,
                new_speculative_tokens=new_spec,
            )

            # Now all requests are decode. initialize_attention_state should match a graph.
            context.initialize_attention_state()

            assert (
                context.using_cuda_graph_this_step()
            ), f"Expected CUDA graph for active={active_decode_count}"

            # Read the actually matched graph dimensions.
            matched = context.padded_batch_dimensions
            padded_decode = matched.decode_req_count
            padded_token_count = matched.token_count
            assert padded_decode >= active_decode_count

            expected_padded_logits = padded_decode * tokens_per_decode
            assert context.num_last_token_logits == expected_padded_logits, (
                f"active={active_decode_count}, padded={padded_decode}: "
                f"num_last_token_logits expected {expected_padded_logits}, "
                f"got {context.num_last_token_logits}"
            )

            # Verify the real decode indices are [0, 1, ..., real_token_count - 1].
            real_token_count = active_decode_count * tokens_per_decode
            real_slice = context.active_logit_idxs[:real_token_count]
            expected_real = torch.arange(real_token_count, dtype=torch.int32, device='cuda')
            assert torch.equal(
                real_slice, expected_real
            ), f"real decode indices: {real_slice.tolist()} vs {expected_real.tolist()}"

            # Padding indices should be zero (indexing into logits[0]).
            padding_count = expected_padded_logits - real_token_count
            if padding_count > 0:
                padding_slice = context.active_logit_idxs[real_token_count:expected_padded_logits]
                assert (
                    padding_slice.sum().item() == 0
                ), f"padding indices should be zero, got {padding_slice.tolist()}"

            # Verify last_token_logits produces a tensor with the padded row count.
            vocab_size = 64
            fake_logits = torch.randn(
                1, padded_token_count, vocab_size, device='cuda', dtype=torch.float32
            )
            result = context.last_token_logits(fake_logits)
            assert result.shape == (expected_padded_logits, vocab_size), (
                f"last_token_logits shape: expected ({expected_padded_logits}, {vocab_size}), "
                f"got {result.shape}"
            )


# --------------------------------------------------------------------------- #
#  TestMTPCudaGraphExpertParallel (EP = 2)
# --------------------------------------------------------------------------- #

_EP_SIZE = 2

# Request state constants for parametrized tests.
NONE = "none"
DECODE = "decode"
PREFILL = "prefill"
MIXED = "mixed"

ALL_STATES = [NONE, DECODE, PREFILL, MIXED]

# Combinatorial sweep: C(4+2-1, 2) = 10 test cases.
_STATE_COMBOS = list(itertools.combinations_with_replacement(ALL_STATES, _EP_SIZE))

# Batch dimensions for each non-dummy state.
_STATE_DIMS = {
    DECODE: InferenceBatchDimensions(token_count=2, prefill_req_count=0, decode_req_count=2),
    PREFILL: InferenceBatchDimensions(token_count=16, prefill_req_count=2, decode_req_count=0),
    MIXED: InferenceBatchDimensions(token_count=32, prefill_req_count=1, decode_req_count=2),
}


def _reset_moe_layer_cache():
    """Drop the process-global MoE layer cache in `megatron.core.inference.utils`.

    That cache is built once from the first model it is handed, which is correct in production
    (one model per process) but wrong here, where every test builds a fresh model. With a stale
    cache, `set_decode_expert_padding` flips `drop_and_pad` on the *previous* model's dispatchers
    while writing `moe_expert_capacity_factor` onto the *current* model's config. The live
    dispatchers then reach `preprocess` with `drop_and_pad=False` under a non-None capacity
    factor, which lowers the sync point to "before_permutation_1" and trips the token
    dispatcher's "cuda_sync_point must be after cuda_dtoh_point" assertion.
    """
    from megatron.core.inference import utils as inference_utils

    inference_utils.moe_layer_cache = None
    inference_utils._moe_metadata_sync_initialized = False


@pytest.mark.internal
class TestMTPCudaGraphExpertParallel:
    """Tests for MTP CUDA-graphed inference with expert parallelism.

    Follows the test pattern from `test_mamba_model_expert_parallel_inference.py`.
    All tests require at least `_EP_SIZE` GPUs.
    """

    HIDDEN_SIZE = 32
    VOCAB_SIZE = 100
    MAX_SEQ_LEN = 128
    NUM_LAYERS = 2
    NUM_ATTN_HEADS = 4
    NUM_MOE_EXPERTS = 2

    @classmethod
    def setup_class(cls):
        if Utils.world_size < _EP_SIZE:
            pytest.skip(f"EP test requires at least {_EP_SIZE} GPUs")
        if Utils.world_size % _EP_SIZE != 0:
            pytest.skip(
                f"world_size ({Utils.world_size}) must be divisible by EP size ({_EP_SIZE})"
            )
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=_EP_SIZE,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        Utils.destroy_model_parallel()

    def teardown_method(self):
        delete_cuda_graphs()

    # ---- helpers ---------------------------------------------------------- #

    def _build_model(self, inference_moe_token_dispatcher_type='nccl', model_type='gpt'):
        """Build a GPT or Hybrid model with MTP + MoE + local CUDA graphs."""
        _reset_moe_layer_cache()
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        mtp_num_layers = 2
        config = TransformerConfig(
            flash_attention_version=2,
            num_layers=self.NUM_LAYERS,
            hidden_size=self.HIDDEN_SIZE,
            num_attention_heads=self.NUM_ATTN_HEADS,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.local,
            params_dtype=torch.bfloat16,
            expert_model_parallel_size=_EP_SIZE,
            num_moe_experts=self.NUM_MOE_EXPERTS,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            mtp_num_layers=mtp_num_layers,
            cuda_graph_impl="local",
            moe_pad_experts_for_cuda_graph_inference=True,
            inference_moe_token_dispatcher_type=inference_moe_token_dispatcher_type,
        )
        if model_type == 'gpt':
            layer_spec = get_gpt_layer_local_spec(num_experts=self.NUM_MOE_EXPERTS)
            mtp_block_spec = get_gpt_mtp_block_spec(
                config=config, spec=layer_spec, use_transformer_engine=False
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=layer_spec,
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                mtp_block_spec=mtp_block_spec,
                position_embedding_type="none",
            ).cuda()
        elif model_type == 'hybrid':
            model = HybridModel(
                config=config,
                hybrid_stack_spec=_build_hybrid_stack_spec(num_experts=self.NUM_MOE_EXPERTS),
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                hybrid_layer_pattern=_hybrid_pattern(self.NUM_LAYERS, mtp_num_layers),
                position_embedding_type='none',
            ).cuda()
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_context(
        self,
        model,
        *,
        num_cuda_graphs=16,
        use_cuda_graphs_for_non_decode_steps=True,
        max_requests=None,
    ):
        """Build a DynamicInferenceContext for the model."""
        return DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                block_size_tokens=256,
                materialize_only_last_token_logits=False,
                num_cuda_graphs=num_cuda_graphs,
                use_cuda_graphs_for_non_decode_steps=use_cuda_graphs_for_non_decode_steps,
                max_requests=max_requests,
                sampling_backend='torch',
            ),
        )

    # ---- Test 1: all EP ranks run MTP eager forward ----------------------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("batch_size", [2, 4, 8])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_ep_mtp_eager_forward(self, batch_size, model_type):
        """All EP ranks can run MTP forward in eager mode.

        The MoE all-to-all collectives must match across EP ranks.  Verifies
        that all ranks complete without hanging and produce valid shapes.
        """
        model = self._build_model(model_type=model_type)
        unwrapped = unwrap_model(model)

        # Broadcast identical inputs so all EP ranks see the same data.
        hidden = torch.randn(batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16)
        dist.broadcast(hidden, src=0)
        token_ids = torch.randint(0, self.VOCAB_SIZE, (1, batch_size), device='cuda')
        dist.broadcast(token_ids, src=0)
        position_ids = torch.arange(batch_size, device='cuda', dtype=torch.int64).unsqueeze(0)

        h_out, logits = unwrapped.compute_mtp_single_step(
            hidden_states=hidden.clone(),
            next_token_ids=token_ids.clone(),
            position_ids=position_ids.clone(),
            depth=0,
            eager=True,
        )

        assert h_out.shape == (batch_size, 1, self.HIDDEN_SIZE)
        assert logits.shape == (batch_size, 1, self.VOCAB_SIZE)
        assert torch.all(torch.isfinite(logits))

    # ---- Test 2: dummy ranks + real ranks in eager mode ------------------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_ep_mtp_eager_dummy_and_real_ranks(self, model_type):
        """Even EP ranks run as dummy (with zeros), odd ranks run with real data.

        Both must issue matching MoE all-to-all collectives via the
        MTP eager forward to avoid hangs.
        """
        batch_size = 4
        model = self._build_model(model_type=model_type)
        unwrapped = unwrap_model(model)

        ep_rank = parallel_state.get_expert_model_parallel_rank()
        is_dummy = ep_rank % 2 == 0

        if is_dummy:
            hidden = torch.zeros(
                batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
            )
            token_ids = torch.zeros(1, batch_size, device='cuda', dtype=torch.long)
        else:
            hidden = torch.randn(
                batch_size, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
            )
            token_ids = torch.randint(0, self.VOCAB_SIZE, (1, batch_size), device='cuda')
        position_ids = torch.arange(batch_size, device='cuda', dtype=torch.int64).unsqueeze(0)

        # All ranks must complete without hanging.
        h_out, logits = unwrapped.compute_mtp_single_step(
            hidden_states=hidden,
            next_token_ids=token_ids,
            position_ids=position_ids,
            depth=0,
            eager=True,
        )

        assert h_out.shape == (batch_size, 1, self.HIDDEN_SIZE)
        assert logits.shape == (batch_size, 1, self.VOCAB_SIZE)

    # ---- Test 3: EP state cross product with DynamicInferenceContext ------- #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("rank_states", _STATE_COMBOS, ids=[",".join(s) for s in _STATE_COMBOS])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_ep_state_cross_product(self, rank_states, model_type):
        """Test combinatorial assignments of request states across EP ranks.

        Verifies that:
        - All EP ranks agree on CUDA graph usage (on or off).
        - When CUDA graphs are used, all ranks agree on the padded batch size
          (which would be used as the MTP batch dimension).
        """
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        my_state = rank_states[ep_rank]
        is_dummy = my_state == NONE

        model = self._build_model(model_type=model_type)
        ctx = self._build_context(model)

        # Phase 1: Set up each rank's request state.
        if not is_dummy:
            ctx.add_dummy_requests_for_cudagraph_capture(_STATE_DIMS[my_state])

        # Phase 2: Initialize attention state (EP collective).
        if is_dummy:
            ctx.initialize_attention_state(is_expert_parallel_dummy_cuda_graph_step=True)
        else:
            ctx.initialize_attention_state()

        # Phase 3: Verify EP agreement on CUDA graph usage.
        uses_graph = ctx.using_cuda_graph_this_step()
        ep_group = parallel_state.get_expert_model_parallel_group()
        uses_graph_t = torch.tensor([int(uses_graph)], device='cuda', dtype=torch.int32)
        graph_min = uses_graph_t.clone()
        graph_max = uses_graph_t.clone()
        dist.all_reduce(graph_min, op=dist.ReduceOp.MIN, group=ep_group)
        dist.all_reduce(graph_max, op=dist.ReduceOp.MAX, group=ep_group)
        assert graph_min.item() == graph_max.item(), (
            f"CUDA graph usage disagrees across EP ranks: "
            f"min={graph_min.item()}, max={graph_max.item()} "
            f"(rank_states={rank_states})"
        )

        if not uses_graph:
            return

        # Phase 4: Derive MTP padded batch size from EP-synced dimensions.
        mtp_padded = ctx.padded_batch_dimensions.req_count

        # Verify MTP padded count agrees across EP ranks.
        padded_t = torch.tensor([mtp_padded], dtype=torch.int32, device='cuda')
        padded_max = padded_t.clone()
        padded_min = padded_t.clone()
        dist.all_reduce(padded_max, op=dist.ReduceOp.MAX, group=ep_group)
        dist.all_reduce(padded_min, op=dist.ReduceOp.MIN, group=ep_group)
        assert padded_max.item() == padded_min.item(), (
            f"MTP padded batch size mismatch across EP ranks: "
            f"min={padded_min.item()}, max={padded_max.item()} "
            f"(rank_states={rank_states})"
        )

    # ---- Test 4: dummy EP rank bail-out with decode-only CUDA graphs ------ #

    @pytest.mark.parametrize(
        "peer_state", [PREFILL, MIXED], ids=[f"peer={s}" for s in [PREFILL, MIXED]]
    )
    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_nccl_ep_dummy_bailout_with_decode_only_cuda_graphs(self, peer_state, model_type):
        """Verify the dummy-rank bail-out path when only decode CUDA graphs
        are available.

        With `use_cuda_graphs_for_non_decode_steps=False`, only decode-only
        graphs exist. When any EP rank has prefill requests, no graph matches
        and all ranks fall back to eager mode.  The MTP forward for the dummy
        rank must use eager execution without hanging.
        """
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        is_even = ep_rank % 2 == 0

        model = self._build_model(inference_moe_token_dispatcher_type='nccl', model_type=model_type)
        ctx = self._build_context(model, use_cuda_graphs_for_non_decode_steps=False)

        # Even ranks are dummy; odd ranks have the peer_state.
        if not is_even:
            ctx.add_dummy_requests_for_cudagraph_capture(_STATE_DIMS[peer_state])

        if is_even:
            ctx.initialize_attention_state(is_expert_parallel_dummy_cuda_graph_step=True)
        else:
            ctx.initialize_attention_state()

        # No rank should match a CUDA graph.
        assert not ctx.using_cuda_graph_this_step(), (
            f"EP rank {ep_rank}: expected no CUDA graph match with "
            f"decode-only graphs and peer_state={peer_state}"
        )

        # MTP eager forward should still work on all ranks.
        unwrapped = unwrap_model(model)

        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        dummy_hidden = torch.zeros(
            (tp_size, 1, self.HIDDEN_SIZE), device='cuda', dtype=torch.bfloat16
        )
        dummy_tokens = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)
        dummy_positions = torch.zeros((1, tp_size), device='cuda', dtype=torch.long)

        h_out, logits = unwrapped.compute_mtp_single_step(
            hidden_states=dummy_hidden,
            next_token_ids=dummy_tokens,
            position_ids=dummy_positions,
            depth=0,
            eager=True,
        )

        assert h_out.shape == (tp_size, 1, self.HIDDEN_SIZE)
        assert logits.shape == (tp_size, 1, self.VOCAB_SIZE)


# --------------------------------------------------------------------------- #
#  TestMtpKvCacheIdleExpertParallelRank (EP = 2, MTP KV cache ON)
# --------------------------------------------------------------------------- #

# The engine-level MTP KV cache tests (tests/unit_tests/inference/engines/) drive requests
# through `_run_test`, which seeds `random.seed(...)` so every EP rank builds an IDENTICAL
# request list. Real MoE all-to-alls happen there, but no rank is ever idle, so
# `_run_dummy_serial_mtp_forward` never executes.
#
# That path is where the KV cache is most fragile. With the cache on, a rank with work issues
# D+1 MTP forwards (commit pass and D depths) while a rank without work must issue
# exactly D+1 matching ones -- and it must replay the CACHE-FREE ("mtp", ...) graphs, never
# the KV-aware ("mtp_kv", ...) ones, whose append would target an idle rank's KV cache with no
# valid block table. A mismatch in count or graph/eager mode does not raise; the MoE
# all-to-all blocks. These tests therefore assert by COMPLETING.
#
# Driving is context + controller directly, matching `TestMTPCudaGraphExpertParallel` above:
# no engine, no ZMQ consensus, no asyncio -- just the two mixin entry points the production
# run loop dispatches between, run concurrently on different ranks.


@pytest.mark.internal
class TestMtpKvCacheIdleExpertParallelRank:
    """Idle vs active EP ranks running the MTP KV cache paths against real collectives."""

    HIDDEN_SIZE = 32
    VOCAB_SIZE = 100
    MAX_SEQ_LEN = 128
    NUM_LAYERS = 2
    NUM_ATTN_HEADS = 4
    NUM_MOE_EXPERTS = 2
    NUM_SPECULATIVE_TOKENS = 2

    @classmethod
    def setup_class(cls):
        if Utils.world_size < _EP_SIZE:
            pytest.skip(f"EP test requires at least {_EP_SIZE} GPUs")
        if Utils.world_size % _EP_SIZE != 0:
            pytest.skip(
                f"world_size ({Utils.world_size}) must be divisible by EP size ({_EP_SIZE})"
            )
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=_EP_SIZE,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        Utils.destroy_model_parallel()

    def teardown_method(self):
        torch.cuda.synchronize()
        dist.barrier()
        delete_cuda_graphs()
        InferenceMode.unset_active()

    # ---- helpers ---------------------------------------------------------- #

    def _build_model(self, model_type='gpt'):
        """MoE + MTP model whose head is a single REPEATED attention layer."""
        _reset_moe_layer_cache()
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        mtp_num_layers = 1
        config = TransformerConfig(
            flash_attention_version=2,
            num_layers=self.NUM_LAYERS,
            hidden_size=self.HIDDEN_SIZE,
            num_attention_heads=self.NUM_ATTN_HEADS,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.local,
            params_dtype=torch.bfloat16,
            expert_model_parallel_size=_EP_SIZE,
            num_moe_experts=self.NUM_MOE_EXPERTS,
            moe_token_dispatcher_type="alltoall",
            add_bias_linear=False,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=True,
            cuda_graph_impl="local",
            # Required by TextGenerationController for local graphs + EP > 1.
            moe_pad_experts_for_cuda_graph_inference=True,
            inference_moe_token_dispatcher_type='nccl',
        )
        if model_type == 'gpt':
            layer_spec = get_gpt_layer_local_spec(num_experts=self.NUM_MOE_EXPERTS)
            mtp_block_spec = get_gpt_mtp_block_spec(
                config=config, spec=layer_spec, use_transformer_engine=False
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=layer_spec,
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                mtp_block_spec=mtp_block_spec,
                position_embedding_type="none",
            ).cuda()
        elif model_type == 'hybrid':
            # A single-`*` MTP block keeps the head one non-recurrent attention layer, which
            # `_build_controller` asserts is enough to turn `enable_mtp_kv_cache` on.
            model = HybridModel(
                config=config,
                hybrid_stack_spec=_build_hybrid_stack_spec(num_experts=self.NUM_MOE_EXPERTS),
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                hybrid_layer_pattern=_hybrid_pattern(self.NUM_LAYERS, mtp_num_layers),
                position_embedding_type='none',
            ).cuda()
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_controller(self, model, *, num_cuda_graphs=None):
        context = DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                block_size_tokens=256,
                materialize_only_last_token_logits=False,
                num_speculative_tokens=self.NUM_SPECULATIVE_TOKENS,
                num_cuda_graphs=num_cuda_graphs,
                max_requests=16,
                sampling_backend='torch',
            ),
        )
        assert context.enable_mtp_kv_cache, (
            "MTP KV cache is OFF for this config, so these tests would pass vacuously; check "
            "the mtp_use_repeated_layer / mtp_num_layers / num_speculative_tokens gates"
        )
        wrapped = GPTInferenceWrapper(model, context)
        wrapped.model_is_pipeline_parallel = False
        InferenceMode.set_active()
        controller = TextGenerationController(
            inference_wrapped_model=wrapped, tokenizer=mock.Mock(eod=self.VOCAB_SIZE - 1)
        )
        return controller, context

    def _prepare_active_rank(self, controller, context, state):
        """Give this rank real requests and the decoder hidden states MTP consumes."""
        context.add_dummy_requests_for_cudagraph_capture(_STATE_DIMS[state])
        context.initialize_attention_state()

        active_request_count = context.total_request_count - context.paused_request_count
        controller._init_mtp_sampling_tensors()
        controller._sampled_tokens_cuda[:active_request_count] = torch.remainder(
            torch.arange(active_request_count, device='cuda'), self.VOCAB_SIZE
        )
        # Greedy sampling keeps the draft loop deterministic.
        context.active_request_metadata["temperature"][:active_request_count] = 1.0
        context.active_request_metadata["top_k"][:active_request_count] = 1
        context.active_request_metadata["top_p"][:active_request_count] = 0.0
        context.active_request_metadata["is_greedy"][:active_request_count] = True

        token_count = context.padded_active_token_count
        context.mtp_decoder_hidden_states = torch.randn(
            token_count, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
        )
        controller._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')
        return active_request_count

    def _prepare_idle_rank(self, controller, context):
        """Mirror what the engine run loop does on a rank with no schedulable work."""
        context.initialize_attention_state(is_expert_parallel_dummy_cuda_graph_step=True)
        controller._init_mtp_sampling_tensors()

    # ---- tests ------------------------------------------------------------ #

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.parametrize("rank_states", _STATE_COMBOS, ids=[",".join(s) for s in _STATE_COMBOS])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_idle_active_cross_product(self, rank_states, model_type):
        """Every assignment of per-rank load, including all-idle and all-active."""
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        my_state = rank_states[ep_rank]
        is_idle = my_state == NONE

        model = self._build_model(model_type=model_type)
        controller, context = self._build_controller(model)

        # EP ranks must agree on the CUDA-graph decision before either MTP path runs; that
        # agreement is what keeps the two paths' graph/eager modes matched.
        if is_idle:
            self._prepare_idle_rank(controller, context)
        else:
            self._prepare_active_rank(controller, context, my_state)

        uses_graph = torch.tensor(
            [int(context.using_cuda_graph_this_step())], device='cuda', dtype=torch.int32
        )
        lo, hi = uses_graph.clone(), uses_graph.clone()
        ep_group = parallel_state.get_expert_model_parallel_group()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=ep_group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=ep_group)
        assert lo.item() == hi.item(), (
            f"EP ranks disagree on CUDA graph usage (rank_states={rank_states}); the real and "
            f"dummy MTP paths would run in different modes"
        )

        if is_idle:
            controller._run_dummy_serial_mtp_forward()
        else:
            controller._compute_serial_mtp_and_sample()
            active = context.total_request_count - context.paused_request_count
            sampled = controller._sampled_mtp_tokens_cuda[:, :active]
            assert sampled.shape == (controller.num_mtp_depths, active)
            assert torch.all(sampled >= 0) and torch.all(sampled < self.VOCAB_SIZE)

        torch.cuda.synchronize()
        dist.barrier()

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.internal
    @torch.inference_mode()
    def test_idle_rank_matches_active_rank_with_cuda_graphs(self, model_type):
        """Same parity contract with MTP CUDA graphs captured by the engine warmup.

        Graphed is the harder case: with the MTP KV cache on, both ranks replay the KV-aware
        ("mtp_kv", ...) graphs (the idle rank staged on the dummy block), so the family has to
        have been captured at the batch size both ranks resolve to.
        """
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        is_idle = ep_rank % 2 == 0

        model = self._build_model(model_type=model_type)
        controller, context = self._build_controller(model, num_cuda_graphs=-1)
        # Engine construction runs create_cuda_graphs(), capturing the MTP graphs exactly as
        # production warmup does.
        DynamicInferenceEngine(controller, context)

        if is_idle:
            self._prepare_idle_rank(controller, context)
        else:
            self._prepare_active_rank(controller, context, DECODE)

        # Both ranks must agree on the MTP batch size. In production `_mtp_resolved_padded_count`
        # carries an EP-synced value set during the main decode step, which this test bypasses --
        # and `_init_mtp_sampling_tensors` (called by both prepare helpers) resets it to None.
        # Left at None the idle rank falls back to padded_count=1 while the active rank uses its
        # own request count, so `moe_pad_experts_for_cuda_graph_inference` derives a different
        # capacity per rank and the fixed-size MoE all-to-alls deadlock. It also forces both
        # ranks eager, so neither would replay the graphs this test exists to exercise.
        # `cuda_graph_batch_dimensions_list` is config-derived, so both ranks pick the same size.
        warmed_sizes = sorted(
            {dim.req_count for dim in context.cuda_graph_batch_dimensions_list if dim.req_count > 0}
        )
        min_count = _STATE_DIMS[DECODE].decode_req_count
        eligible = [n for n in warmed_sizes if n >= min_count]
        assert eligible, (
            f"No MTP CUDA graph was warmed at a batch size >= {min_count}; "
            f"warmed sizes were {warmed_sizes}"
        )
        controller._mtp_resolved_padded_count = eligible[0]

        if is_idle:
            controller._run_dummy_serial_mtp_forward()
        else:
            controller._compute_serial_mtp_and_sample()

        torch.cuda.synchronize()
        dist.barrier()


# --------------------------------------------------------------------------- #
#  TestMTPBlockScopeCudaGraph (TP = 1)
# --------------------------------------------------------------------------- #


class TestMTPBlockScopeCudaGraph:
    """Tests that block-scope CUDA graphs correctly propagate decoder hidden
    states for MTP inference.

    When ``inference_cuda_graph_scope='block'``, the entire model forward is
    captured as a single CUDA graph. ``context.mtp_decoder_hidden_states``
    holds a pre-allocated buffer that is written via ``copy_()`` during every
    graph replay so that it is available on every replay, not just during capture.
    """

    HIDDEN_SIZE = 32
    VOCAB_SIZE = 100
    MAX_SEQ_LEN = 64
    NUM_LAYERS = 4
    NUM_ATTN_HEADS = 4

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        Utils.destroy_model_parallel()

    def teardown_method(self):
        delete_cuda_graphs()

    def _build_model(self, *, inference_cuda_graph_scope='block', model_type='hybrid'):
        """Build a GPT or Hybrid model with MTP and local CUDA graph support."""
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        config = TransformerConfig(
            flash_attention_version=2,
            num_layers=self.NUM_LAYERS,
            hidden_size=self.HIDDEN_SIZE,
            num_attention_heads=self.NUM_ATTN_HEADS,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.local,
            params_dtype=torch.bfloat16,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            pipeline_dtype=torch.bfloat16,
            mtp_num_layers=1,
            cuda_graph_impl="local",
            inference_cuda_graph_scope=inference_cuda_graph_scope,
        )
        if model_type == 'gpt':
            layer_spec = get_gpt_layer_local_spec()
            mtp_block_spec = get_gpt_mtp_block_spec(
                config=config, spec=layer_spec, use_transformer_engine=False
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=layer_spec,
                mtp_block_spec=mtp_block_spec,
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                position_embedding_type='none',
            ).cuda()
        elif model_type == 'hybrid':
            hybrid_stack_spec = _build_hybrid_stack_spec()
            model = HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=self.VOCAB_SIZE,
                max_sequence_length=self.MAX_SEQ_LEN,
                parallel_output=True,
                pre_process=True,
                post_process=True,
                hybrid_layer_pattern="****/*",
                position_embedding_type='none',
            ).cuda()
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_engine(
        self, *, inference_cuda_graph_scope='block', num_speculative_tokens=1, model_type='hybrid'
    ):
        """Build a DynamicInferenceEngine with block-scope CUDA graphs."""
        delete_cuda_graphs()
        model = self._build_model(
            inference_cuda_graph_scope=inference_cuda_graph_scope, model_type=model_type
        )
        config = model.config
        context = DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                materialize_only_last_token_logits=False,
                num_speculative_tokens=num_speculative_tokens,
                block_size_tokens=256,
                max_requests=16,
                num_cuda_graphs=-1,
                sampling_backend='torch',
            ),
        )
        wrapped = GPTInferenceWrapper(model, context)
        wrapped.model_is_pipeline_parallel = False
        mock_tokenizer = mock.Mock(eod=self.VOCAB_SIZE - 1)
        ctrl = TextGenerationController(inference_wrapped_model=wrapped, tokenizer=mock_tokenizer)
        engine = DynamicInferenceEngine(ctrl, context)
        return engine

    @pytest.mark.parametrize("model_type", ['gpt', 'hybrid'])
    @pytest.mark.parametrize("inference_cuda_graph_scope", ['block', 'layer'])
    @torch.inference_mode()
    def test_decoder_hidden_states_set_after_forward(self, inference_cuda_graph_scope, model_type):
        """Decoder hidden states are accessible via the context after each forward pass.

        Block-scope CUDA graphs: forward() writes via copy_() into the pre-allocated
        context buffer, captured once and replayed to the same GPU address each step.
        Layer-scope (non-block) CUDA graphs: forward() assigns the tensor directly to
        the context attribute; the controller sets it back to None after reading to allow GC.
        Both scopes are valid with cuda_graph_impl='local'. Covers GPTModel and HybridModel.
        """
        engine = self._build_engine(
            inference_cuda_graph_scope=inference_cuda_graph_scope, model_type=model_type
        )
        ctrl = engine.controller
        context = engine.context

        prompt_length = 10
        req = DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=torch.arange(prompt_length, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=20),
        )
        context.add_request(req)
        context.initialize_attention_state()

        active_mask = torch.ones(1, device='cuda', dtype=torch.int32)
        new_tokens = torch.zeros(1, device='cuda', dtype=torch.int64)
        new_spec = torch.zeros(1, 1, device='cuda', dtype=torch.int64)
        context.update_requests(
            active_requests_mask=active_mask, new_tokens=new_tokens, new_speculative_tokens=new_spec
        )
        context.initialize_attention_state()

        for step in range(3):
            # Simulate the controller consuming hidden states from the previous step.
            if inference_cuda_graph_scope != 'block':
                context.mtp_decoder_hidden_states = None

            input_ids, position_ids, _ = ctrl._dynamic_step_context_init()
            ctrl._dynamic_step_forward_logits(input_ids, position_ids)

            assert context.mtp_decoder_hidden_states is not None, (
                f"Step {step}: context.mtp_decoder_hidden_states is None "
                f"(scope={inference_cuda_graph_scope})"
            )
            assert context.mtp_decoder_hidden_states.shape[-1] == self.HIDDEN_SIZE

    @torch.inference_mode()
    def test_mtp_forward_with_runtime_tokens_below_max(self):
        """Block-scope MTP forward is correct when runtime tokens < ``max_tokens``.

        The decoder hidden-states buffer is pre-allocated to the worst-case
        ``(max_tokens, 1, hidden_size)`` so the block CUDA graph can write into a
        fixed GPU address, but a real decode step only fills the ``[:n]`` prefix
        (``n = active_request_count`` rows, far below ``max_tokens``).

        This verifies two things in one shot:
        1. **No shape issues** — the controller gathers ``[:n]`` rows from the
           ``max_tokens``-sized buffer and the downstream MTP layer forward runs
           without any shape mismatch.
        2. **Forward correctness** — the unused buffer tail does not leak into the
           computation. The tail is poisoned with NaN; the sampled MTP tokens must
           still match a reference run against an exactly ``(n, 1, H)``-sized
           buffer (and stay finite/in-range). If the MTP forward read past the
           valid prefix, the NaNs would change the result.
        """
        engine = self._build_engine(inference_cuda_graph_scope='block')
        ctrl = engine.controller
        context = engine.context

        num_spec = ctrl.num_speculative_tokens
        assert num_spec > 0 and ctrl.num_mtp_depths > 0

        # The block-scope buffer is sized to the worst case; pick an active count
        # that is comfortably below capacity to exercise the partial-fill path.
        active_request_count = 3
        assert active_request_count < context.max_tokens

        buffer = context.mtp_decoder_hidden_states
        assert buffer is not None
        assert buffer.shape == (context.max_tokens, 1, self.HIDDEN_SIZE)

        # Deterministic hidden states for the valid prefix, shared by both runs.
        torch.manual_seed(42)
        prefix_hidden = torch.randn(
            active_request_count, 1, self.HIDDEN_SIZE, device='cuda', dtype=torch.bfloat16
        )

        def _run_eager_mtp(decoder_hidden_states):
            """Set up decode state and run eager MTP, returning sampled tokens."""
            context.reset()
            context.total_request_count = active_request_count
            context.paused_request_count = 0
            context.request_kv_length_offsets[:active_request_count] = torch.arange(
                active_request_count, dtype=torch.int32, device='cuda'
            )
            context.request_query_lengths[:active_request_count] = torch.ones(
                active_request_count, dtype=torch.int32, device='cuda'
            )
            # reset() zeroes padded_active_token_count; the block-scope path slices the
            # decoder hidden-states buffer to [:padded_active_token_count], so it must
            # reflect the runtime token count (one decode token per active request).
            context.padded_active_token_count = active_request_count

            ctrl.num_speculative_tokens = num_spec
            ctrl._init_mtp_sampling_tensors()
            ctrl._mtp_token_ids_buf.zero_()
            ctrl._mtp_position_ids_buf.zero_()
            ctrl._sampled_tokens_cuda[:active_request_count] = torch.remainder(
                torch.arange(active_request_count, device='cuda'), self.VOCAB_SIZE
            )

            # Eager path (no CUDA graph, no SP padding for TP=1).
            ctrl._mtp_resolved_padded_count = None
            context._using_cuda_graph_this_step = False

            context.mtp_decoder_hidden_states = decoder_hidden_states
            ctrl._last_accepted_seq_indices = torch.arange(active_request_count, device='cuda')

            # Greedy sampling for all active requests.
            context.active_request_metadata["temperature"][:active_request_count] = 1.0
            context.active_request_metadata["top_k"][:active_request_count] = 1
            context.active_request_metadata["top_p"][:active_request_count] = 0.0
            context.active_request_metadata["is_greedy"][:active_request_count] = True

            ctrl._compute_serial_mtp_and_sample()

            return [
                ctrl._sampled_mtp_tokens_cuda[d, :active_request_count].clone()
                for d in range(ctrl.num_mtp_depths)
            ]

        # Run 1: max_tokens-sized buffer with only the [:n] prefix valid; poison
        # the unused tail with NaN so any over-read corrupts the result.
        buffer.fill_(float('nan'))
        buffer[:active_request_count].copy_(prefix_hidden)
        oversized_tokens = _run_eager_mtp(buffer)

        # Run 2: reference buffer sized exactly to the runtime token count.
        exact_buffer = prefix_hidden.clone()
        reference_tokens = _run_eager_mtp(exact_buffer)

        for depth in range(ctrl.num_mtp_depths):
            sampled = oversized_tokens[depth]
            assert sampled.shape == (active_request_count,), (
                f"depth={depth}: expected shape ({active_request_count},), "
                f"got {tuple(sampled.shape)}"
            )
            assert sampled.dtype == torch.int64
            assert torch.all(sampled >= 0) and torch.all(sampled < self.VOCAB_SIZE)
            assert torch.equal(sampled, reference_tokens[depth]), (
                f"depth={depth}: MTP tokens from the max_tokens-sized buffer "
                f"{sampled.tolist()} != reference {reference_tokens[depth].tolist()}; "
                "the unused buffer tail leaked into the MTP forward"
            )

    @pytest.mark.parametrize("model_type", ['gpt', 'hybrid'])
    @pytest.mark.parametrize("inference_cuda_graph_scope", ['block', 'layer'])
    @torch.inference_mode()
    def test_no_spec_decode_leaves_decoder_hidden_states_unset(
        self, inference_cuda_graph_scope, model_type
    ):
        """Regression: a model with an MTP head but ``num_speculative_tokens == 0``.

        When the model has MTP layers (``mtp_num_layers >= 1``) but speculative
        decoding is disabled, plain inference must NOT touch
        ``context.mtp_decoder_hidden_states`` — there is no serial post-verification
        MTP step to consume it, and for block-scope CUDA graphs the buffer is never
        even allocated (it is allocated only when ``num_speculative_tokens > 0``).

        Covers both GPTModel and HybridModel since each carries the same MTP
        post-process branch (``gpt_model.py`` / ``hybrid_model.py``).
        """
        engine = self._build_engine(
            inference_cuda_graph_scope=inference_cuda_graph_scope,
            num_speculative_tokens=0,
            model_type=model_type,
        )
        ctrl = engine.controller
        context = engine.context

        # No speculative decoding -> no MTP depths and no pre-allocated buffer.
        assert ctrl.num_speculative_tokens == 0
        assert ctrl.num_mtp_depths == 0
        assert context.mtp_decoder_hidden_states is None

        prompt_length = 10
        req = DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=torch.arange(prompt_length, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=20),
        )
        context.add_request(req)
        context.initialize_attention_state()

        active_mask = torch.ones(1, device='cuda', dtype=torch.int32)
        new_tokens = torch.zeros(1, device='cuda', dtype=torch.int64)
        context.update_requests(
            active_requests_mask=active_mask, new_tokens=new_tokens, new_speculative_tokens=None
        )
        context.initialize_attention_state()

        # Force the inference flag on so the forward takes the in_inference_mode
        # branch even though we drive the step directly rather than via the engine
        # run loop.
        with InferenceMode.active():
            for step in range(3):
                input_ids, position_ids, _ = ctrl._dynamic_step_context_init()
                ctrl._dynamic_step_forward_logits(input_ids, position_ids)

                assert context.mtp_decoder_hidden_states is None, (
                    f"Step {step}: mtp_decoder_hidden_states should stay None when "
                    f"num_speculative_tokens == 0 (model={model_type}, "
                    f"scope={inference_cuda_graph_scope}), got a tensor of shape "
                    f"{tuple(context.mtp_decoder_hidden_states.shape)}"
                )


# --------------------------------------------------------------------------- #
#  TestMLAMTPCudaGraphInference (TP = 2, sequence parallelism)
# --------------------------------------------------------------------------- #

# FlashMLA's dense decode kernel on a tiny input. A FlashMLA build without kernels for this GPU
# exits the process at the first launch, so the kernel is probed in a subprocess.
_FLASH_MLA_DECODE_PROBE = """
import sys

import torch
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

torch.cuda.set_device(int(sys.argv[1]))
q = torch.zeros(1, 1, 16, 576, device="cuda", dtype=torch.bfloat16)
kv_cache = torch.zeros(1, 64, 1, 576, device="cuda", dtype=torch.bfloat16)
cache_seqlens = torch.ones(1, device="cuda", dtype=torch.int32)
block_table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
metadata, num_splits = get_mla_metadata(cache_seqlens, 16, 1)
flash_mla_with_kvcache(q, kv_cache, block_table, cache_seqlens, 512, metadata, num_splits)
torch.cuda.synchronize()
"""


@functools.cache
def _flash_mla_decode_runs() -> bool:
    """Whether FlashMLA's dense decode kernel, which dynamic-batching MLA decode runs, works on
    this GPU."""
    if not HAVE_FMLA:
        return False
    probe = subprocess.run(
        [sys.executable, "-c", _FLASH_MLA_DECODE_PROBE, str(torch.cuda.current_device())],
        capture_output=True,
        timeout=600,
    )
    return probe.returncode == 0


class TestMLAMTPCudaGraphInference:
    """MTP speculative decoding of an MLA model in the dynamic engine, at TP=2 with sequence
    parallelism and with CUDA graphs.

    Dynamic-batching MLA attends over its latent cache, so an MLA head drafts on the MTP draft KV
    plane: each draft appends its latent there and attends over the request's draft history,
    applying MLA's RoPE at the draft's position. A head whose one MLA layer drafts every depth
    gets the plane, whether repeated or of a single layer (as DeepSeek-V3 checkpoints have); a
    head with a layer per depth gets none, and the controller rejects it.
    """

    TP_SIZE = 2
    VOCAB_SIZE = 128
    MAX_SEQ_LEN = 256
    NUM_TOKENS_TO_GENERATE = 8
    PROMPT_LENGTHS = (70, 7, 45, 130)
    MAX_STEPS = 200

    @classmethod
    def setup_class(cls):
        if Utils.world_size < cls.TP_SIZE:
            pytest.skip(f"Need at least {cls.TP_SIZE} GPUs")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=cls.TP_SIZE, pipeline_model_parallel_size=1
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        SymmetricMemoryManager.destroy()  # its buffers are registered on this TP group
        Utils.destroy_model_parallel()

    def teardown_method(self):
        InferenceMode.unset_active()  # the engine activates it
        delete_cuda_graphs()

    @staticmethod
    def _skip_without_mla_kernels():
        if not (HAVE_FA4 or HAVE_FA3):
            # FlashAttention-2's varlen kernel needs equal query/key and value head dims.
            pytest.skip("MLA prefill with cached latents needs FlashAttention-3 or -4")
        if not _flash_mla_decode_runs():
            pytest.skip("MLA decode needs FlashMLA with kernels for this GPU")

    def _build_model(
        self, *, mtp_num_layers=1, mtp_use_repeated_layer=True, cache_mla_latents=True
    ):
        # The model sets the NVTE attention variables from its config; drop any set before.
        clear_nvte_env_vars()
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=512,
            ffn_hidden_size=512,
            num_attention_heads=16,
            # FlashMLA decodes latents of kv_lora_rank 512 with a 64-dim RoPE part.
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=True,
            rope_type="rope",
            cache_mla_latents=cache_mla_latents,
            # Transformer Engine picks the backend of attention without an inference context.
            # Dynamic prefill runs the newest FlashAttention installed (no flash_attention_version
            # pinned).
            attention_backend=AttnBackend.auto,
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            # The inference-optimized layers require sequence parallelism at TP > 1.
            transformer_impl="inference_optimized",
            tensor_model_parallel_size=self.TP_SIZE,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            cuda_graph_impl="local",
        )
        layer_spec = get_gpt_layer_with_inference_spec(
            qk_layernorm=True, multi_latent_attention=True
        )
        return GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=self.VOCAB_SIZE,
            max_sequence_length=self.MAX_SEQ_LEN,
            parallel_output=True,
            pre_process=True,
            post_process=True,
            # The head's norms and projection come from the layers' (inference-optimized) backend.
            mtp_block_spec=get_gpt_mtp_block_spec_for_backend(
                config=config, spec=layer_spec, backend=get_backend_from_config(config)
            ),
            # MLA applies its own RoPE; GPTModel then builds none.
            position_embedding_type="rope",
        ).eval()

    def _build_engine(self, model, num_speculative_tokens=2):
        context = DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.1,
                materialize_only_last_token_logits=False,
                num_speculative_tokens=num_speculative_tokens,
                block_size_tokens=64,  # required with cached MLA latents
                max_requests=16,
                max_tokens=512,
                num_cuda_graphs=2,
                unified_memory_level=0,
            ),
        )
        wrapped = GPTInferenceWrapper(model, context)
        wrapped.model_is_pipeline_parallel = False
        mock_tokenizer = mock.Mock(eod=self.VOCAB_SIZE - 1)
        ctrl = TextGenerationController(inference_wrapped_model=wrapped, tokenizer=mock_tokenizer)
        return DynamicInferenceEngine(ctrl, context)

    def _run_to_completion(self, engine):
        finished = {}
        for _ in range(self.MAX_STEPS):
            if not engine.has_unfinished_requests():
                return finished
            for request in engine.step_modern()["finished_requests"]:
                finished[request.request_id] = request
        pytest.fail(f"the engine did not finish within {self.MAX_STEPS} steps")

    @pytest.mark.parametrize(
        "mtp_use_repeated_layer,num_speculative_tokens",
        [(True, 2), (False, 1)],
        ids=["repeated", "single-layer"],
    )
    @torch.inference_mode()
    def test_greedy_generation_with_mtp_cuda_graphs(
        self, mtp_use_repeated_layer, num_speculative_tokens
    ):
        """The engine captures the MTP CUDA graphs and completes greedy requests, drafting on the
        draft KV plane at every decode step."""
        self._skip_without_mla_kernels()
        engine = self._build_engine(
            self._build_model(mtp_use_repeated_layer=mtp_use_repeated_layer),
            num_speculative_tokens=num_speculative_tokens,
        )
        assert engine.context.enable_mtp_kv_cache
        assert engine.controller.num_mtp_depths == num_speculative_tokens

        # The same prompts on every rank.
        generator = torch.Generator().manual_seed(1234)
        for request_id, length in enumerate(self.PROMPT_LENGTHS):
            engine.add_request(
                request_id,
                torch.randint(0, self.VOCAB_SIZE, (length,), generator=generator).cuda(),
                SamplingParams(
                    num_tokens_to_generate=self.NUM_TOKENS_TO_GENERATE, termination_id=-1, top_k=1
                ),
            )
        finished = self._run_to_completion(engine)

        assert sorted(finished) == list(range(len(self.PROMPT_LENGTHS)))
        for request in finished.values():
            assert request.status == Status.COMPLETED
            assert len(request.generated_tokens) == self.NUM_TOKENS_TO_GENERATE
        assert int(engine._spec_tokens_proposed_per_pos.sum()) > 0
        TestMTPCudaGraphInference._assert_mtp_cuda_graphs_were_replayed(
            engine.controller.inference_wrapped_model.model, expect_replayed=True
        )

    @torch.inference_mode()
    def test_head_with_a_layer_per_depth_is_rejected(self):
        """Each depth's own MLA layer would need a plane of its own, so such a head gets none,
        and an MLA head cannot draft without one."""
        model = self._build_model(mtp_num_layers=2, mtp_use_repeated_layer=False)
        with pytest.raises(ValueError, match="MLA MTP heads need the MTP draft KV cache"):
            self._build_engine(model, num_speculative_tokens=2)

    @torch.inference_mode()
    def test_first_draft_matches_mtp_forward_over_the_whole_sequence(self):
        """A request's first draft, made on the draft KV plane in the step that prefills it, has
        the logits of the MTP head run as in training over the whole sequence, at the last prompt
        position: the draft attends over the draft KV of every earlier position, with MLA's RoPE
        at their positions.

        The reference model holds the same weights without cached latents and runs with no
        inference context: the decoder over the prompt, then the MTP layer over each position's
        hidden state and the token after it. Both run in bf16, so they differ by rounding; the
        same forward over only the last positions differs by far more.
        """
        self._skip_without_mla_kernels()
        # Spans two 64-token KV blocks, and splits evenly across the sequence-parallel ranks.
        prompt_length = 70
        reference = self._build_model(cache_mla_latents=False)
        model = self._build_model()
        # Before the engine's first forward absorbs the KV up-projection.
        model.load_state_dict(reference.state_dict())
        engine = self._build_engine(model)
        assert engine.context.enable_mtp_kv_cache

        compute_mtp_single_step = model.compute_mtp_single_step
        draft_steps = []

        def record_draft_step(**kwargs):
            # The token and position buffers are rewritten at the next depth.
            inputs = (kwargs["next_token_ids"][0, 0].clone(), kwargs["position_ids"][0, 0].clone())
            hidden_states, logits = compute_mtp_single_step(**kwargs)
            draft_steps.append((*inputs, logits[0, 0].clone()))
            return hidden_states, logits

        # The same prompt on every rank.
        generator = torch.Generator().manual_seed(1234)
        prompt = torch.randint(0, self.VOCAB_SIZE, (prompt_length,), generator=generator).cuda()
        with mock.patch.object(model, "compute_mtp_single_step", side_effect=record_draft_step):
            engine.add_request(
                0, prompt, SamplingParams(num_tokens_to_generate=2, termination_id=-1, top_k=1)
            )
            self._run_to_completion(engine)

        # The prefill step's first draft: depth 0 of the only request, which writes and queries
        # the draft KV of the last prompt position, paired with the token sampled after it.
        base_token, base_position, draft_logits = draft_steps[0]
        assert int(base_position) == prompt_length

        InferenceMode.unset_active()  # the reference runs as training does
        tp_group = reference.pg_collection.tp
        tokens = torch.cat([prompt, base_token.view(1)])
        positions = torch.arange(prompt_length + 1, device=prompt.device)
        hidden_states = reference.decoder(
            hidden_states=reference.embedding(
                input_ids=tokens[None, :-1], position_ids=positions[None, :-1]
            ),
            attention_mask=None,
        )
        hidden_states = gather_from_sequence_parallel_region(hidden_states, group=tp_group)

        def reference_logits(first_position):
            """The MTP head's logits at the last prompt position, over the positions from
            `first_position` on."""
            _, logits = reference.compute_mtp_single_step(
                hidden_states=scatter_to_sequence_parallel_region(
                    hidden_states[first_position:], group=tp_group
                ),
                next_token_ids=tokens[None, first_position + 1 :],
                position_ids=positions[None, first_position + 1 :],
                eager=True,
            )
            return logits[-1, 0]

        tolerances = dict(rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(draft_logits, reference_logits(0), **tolerances)
        # A draft that attended over only the last positions would not pass the check above.
        assert not torch.allclose(
            draft_logits, reference_logits(prompt_length - self.TP_SIZE), **tolerances
        )
