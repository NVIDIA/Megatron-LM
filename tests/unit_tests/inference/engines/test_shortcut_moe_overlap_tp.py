# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shortcut-MoE inference overlap at tensor-parallel size 2.

With overlap, only routed expert compute runs on a side stream. Routing, NVLS dispatch
and combine, the paired GDP or attention layer and the shared expert run on the calling
stream, together with every TP sequence-parallel collective. The kernels and their inputs
are the same as in the serial schedule, so the generated tokens and their log-probs must
match it exactly, in eager mode and with CUDA graphs, for expert-tensor-parallel and
expert-parallel layouts.

The same holds with speculative decoding: the verify step, the MTP draft-KV commit pass and the
draft depths run the same kernels whichever schedule the shortcut pairs take, whether the MTP
block is itself a shortcut pair or (`moe_shortcut_disable_mtp`) an ordinary attention + MoE
stack, and whether an expert-parallel peer is idle and only issues dummy forwards.
"""

import gc
import random
import types

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.activations import squared_relu
from megatron.core.inference.config import (
    InferenceConfig,
    MambaInferenceStateConfig,
    mtp_layer_types_from_model,
)
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    wide_residual_gated_delta_product_inference_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.ops.ssm.common.packed_seq import check_fla_sequence_packing_support
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import HAVE_FA3
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines.ssm_test_helpers import HAVE_GDP_DEPS
from tests.unit_tests.inference.engines.test_dynamic_engine_parallel_and_chunked_prefill import (
    TestDynamicInferenceEngineParallel as _ParallelTest,
)
from tests.unit_tests.inference.engines.test_gdp_cuda_graph_e2e import (
    FLASH_ATTENTION_VERSION,
    MAX_SEQ_LEN,
    NUM_CUDA_GRAPHS,
    VOCAB_SIZE,
)
from tests.unit_tests.inference.engines.test_gdp_cuda_graph_e2e import (
    TestGDPCudaGraphE2E as _GDPGraphTest,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

NUM_TOKENS_TO_GENERATE = 8

# FA4 cannot split KV on SM90, and it picks a split for these batches unless batch-invariant mode
# pins num_splits=1, which overlap rejects. Pin FA3, Hopper's native kernel, there instead.
_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
_FLASH_VERSION = (3 if HAVE_FA3 else None) if _SM90 else FLASH_ATTENTION_VERSION

# (expert TP, EP, TP collectives, layer pattern) at TP 2. "nccl" forces the TP layers onto
# their NCCL fallback. NCCL TP and NVLS dispatch collectives both run on the calling stream.
# "*E*E" pairs each MoE with attention; "ME*E" also pairs one with GDP.
LAYOUTS = [
    pytest.param(2, 1, "nvls", "*E*E", id="tp2_etp2"),
    pytest.param(1, 2, "nvls", "*E*E", id="tp2_ep2"),
    pytest.param(2, 1, "nccl", "*E*E", id="tp2_etp2_nccl_tp"),
    pytest.param(2, 1, "nvls", "ME*E", id="tp2_etp2_gdp"),
]

# (expert TP, EP, MTP block is a shortcut pair, speculative tokens, repeated MTP layer, idle rank)
# at TP 2 with the decoder "*E*E" and one "*E" MTP depth per layer. A repeated layer drafts
# through the MTP KV cache (the commit pass, then one forward per depth); separate layers draft
# without it and so without an inference context, which keeps the MTP pairs serial. "idle"
# leaves the second data-parallel rank without requests, so it only issues EP dummy forwards.
# The idle cases use EP4: at EP2 the idle data-parallel rank's two TP ranks form a dispatch group
# of their own, where dummy forwards only ever meet dummy forwards. EP4 puts them in the same
# dispatch group as the first data-parallel rank, so its real forwards meet their dummy ones.
MTP_LAYOUTS = [
    pytest.param(1, 2, True, 2, True, False, id="tp2_ep2_shortcut_mtp_k2"),
    pytest.param(2, 1, True, 1, True, False, id="tp2_etp2_shortcut_mtp_k1"),
    pytest.param(1, 2, False, 1, True, False, id="tp2_ep2_disable_shortcut_mtp_k1"),
    pytest.param(2, 1, False, 2, True, False, id="tp2_etp2_disable_shortcut_mtp_k2"),
    pytest.param(1, 2, True, 2, False, False, id="tp2_ep2_shortcut_mtp_no_kv_cache_k2"),
    pytest.param(1, 4, True, 2, True, True, id="tp2_ep4_shortcut_mtp_k2_idle_rank"),
    pytest.param(1, 4, False, 1, True, True, id="tp2_ep4_disable_shortcut_mtp_k1_idle_rank"),
]


@pytest.mark.internal
@pytest.mark.skipif(not is_fa_min_version("2.7.3"), reason="need flash attn")
@pytest.mark.skipif(_SM90 and not HAVE_FA3, reason="FA4 cannot split KV on SM90; needs FA3")
class TestShortcutMoEOverlapTP:
    """Overlap must reproduce the serial schedule bit for bit at TP 2."""

    def setup_method(self, method):
        self._model = None
        clear_nvte_env_vars()
        Utils.initialize_distributed()
        if torch.distributed.get_world_size() % 2:
            pytest.skip("needs an even number of ranks")

    def teardown_method(self, method):
        # Free the captured graphs before their communicators are destroyed: they hold NCCL
        # work (e.g. the TP logits gather), and some torch builds then hang in
        # destroy_process_group.
        if self._model is not None:
            _GDPGraphTest._reset_cuda_graph_state(self._model)
            self._model = None
        gc.collect()
        torch.cuda.synchronize()
        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _create_model(self, expert_tp, ep, pattern, **mtp_config):
        torch.manual_seed(1234)
        config = TransformerConfig(
            **mtp_config,
            params_dtype=torch.bfloat16,
            num_layers=4,
            hidden_size=256,
            num_attention_heads=16,
            ffn_hidden_size=512,
            activation_func=squared_relu,
            mamba_num_heads=8,
            mamba_head_dim=32,
            mamba_num_groups=8,
            mamba_state_dim=64,
            gdp_num_householder=2,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_pre_softmax=True,
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            moe_shortcut_connection=True,
            moe_shared_expert_intermediate_size=512,
            moe_shortcut_post_norm=True,
            wide_residual=WideResidualConfig(num_streams=3),
            use_cpu_initialization=True,
            transformer_impl="inference_optimized",
            inference_moe_token_dispatcher_type="nvls",
            normalization="RMSNorm",
            cuda_graph_impl="local",
            inference_cuda_graph_scope="block",
            inference_rng_tracker=True,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            expert_tensor_parallel_size=expert_tp,
            expert_model_parallel_size=ep,
            pipeline_model_parallel_size=1,
            pipeline_dtype=torch.bfloat16,
            add_bias_linear=False,
            is_hybrid_model=True,
            attention_dropout=0.0,
            attention_backend=AttnBackend.flash,
            flash_attention_version=_FLASH_VERSION,
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=wide_residual_gated_delta_product_inference_stack_spec,
            vocab_size=VOCAB_SIZE,
            max_sequence_length=MAX_SEQ_LEN,
            parallel_output=True,
            hybrid_layer_pattern=pattern,
            pre_process=True,
            post_process=True,
        ).cuda()
        blocks = [layer for layer in model.decoder.layers if isinstance(layer, ShortcutMoEBlock)]
        assert len(blocks) == 2
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_engine(self, model, num_cuda_graphs, overlap, num_speculative_tokens=0):
        _GDPGraphTest._reset_cuda_graph_state(model)
        context = DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                materialize_only_last_token_logits=False,
                mamba_inference_state_config=MambaInferenceStateConfig.from_model(model),
                unified_memory_level=0,
                num_cuda_graphs=num_cuda_graphs,
                use_cuda_graphs_for_non_decode_steps=True,
                sampling_backend="torch",
                inference_shortcut_moe_overlap=overlap,
                num_speculative_tokens=num_speculative_tokens,
                mtp_layer_type_list=(
                    mtp_layer_types_from_model(model) if num_speculative_tokens else None
                ),
            ),
        )
        wrapper = GPTInferenceWrapper(model, context)
        wrapper.model_is_pipeline_parallel = False
        controller = TextGenerationController(
            inference_wrapped_model=wrapper,
            tokenizer=types.SimpleNamespace(
                vocab_size=VOCAB_SIZE, detokenize=lambda tokens: "tokenized_prompt"
            ),
        )
        return DynamicInferenceEngine(controller, context)

    @staticmethod
    def _make_request(req_id, prompt):
        return DynamicInferenceRequest(
            request_id=req_id,
            prompt_tokens=prompt,
            sampling_params=SamplingParams(
                num_tokens_to_generate=NUM_TOKENS_TO_GENERATE,
                termination_id=-1,
                top_k=1,
                return_log_probs=True,
            ),
        )

    def _run(self, engine, prompts, idle=False):
        """Run to completion, adding half of the requests once the first half decodes.

        The late arrivals force mixed prefill+decode steps. An idle rank adds no requests and,
        like the engine loop, runs a dummy forward on every step an expert-parallel peer runs.
        """
        if not idle:
            for i, prompt in enumerate(prompts[:2]):
                engine._add_request(self._make_request(i, prompt))
        pending = [] if idle else list(enumerate(prompts))[2:]
        finished, graphed = {}, []
        while True:
            local_work = int(engine.has_unfinished_requests() or bool(pending))
            global_work = torch.tensor([local_work], device="cuda")
            torch.distributed.all_reduce(global_work)
            if not global_work.item():
                break
            if not local_work:
                engine.controller.dummy_forward()
                engine.context.step_count += 1
                continue
            dims = engine.context.batch_dimensions
            if pending and graphed and dims.decode_req_count > 0:
                for i, prompt in pending:
                    engine._add_request(self._make_request(i, prompt))
                pending = []
            result = engine.step_modern()
            graphed.append(engine.context.using_cuda_graph_this_step())
            for request in result["finished_requests"]:
                finished[request.request_id] = (
                    list(request.generated_tokens),
                    [float(x) for x in request.generated_log_probs],
                    list(request.acceptance_step_lengths),
                )
        return finished, graphed

    def _run_with_mtp_trace(self, engine, prompts, idle, monkeypatch):
        """Trace real drafts and graph replays only after engine warmup and capture."""
        controller = engine.controller
        context = engine.context
        sample = controller._compute_serial_mtp_and_sample
        drafts = []
        replays = []
        manager = controller._unwrapped_model._mtp_cudagraph_manager
        get_runner = manager.get_cudagraph_runner
        wrapped = set()

        def record_drafts(*args, **kwargs):
            sample(*args, **kwargs)
            ids = context.request_ids[context.paused_request_count : context.total_request_count]
            # The next step overwrites this buffer, including drafts the verifier will reject.
            tokens = controller._sampled_mtp_tokens_cuda[:, : len(ids)]
            drafts.append((ids.tolist(), tokens.tolist()))

        def trace_runner(*args, **kwargs):
            runner = get_runner(*args, **kwargs)
            if id(runner) not in wrapped:
                replay = runner.replay_graph_capture

                def trace_replay(*args, **kwargs):
                    result = replay(*args, **kwargs)
                    replays.append(context.step_count)
                    return result

                monkeypatch.setattr(runner, "replay_graph_capture", trace_replay)
                wrapped.add(id(runner))
            return runner

        monkeypatch.setattr(controller, "_compute_serial_mtp_and_sample", record_drafts)
        monkeypatch.setattr(manager, "get_cudagraph_runner", trace_runner)
        finished, graphed = self._run(engine, prompts, idle=idle)
        if not idle:
            assert drafts and all(ids for ids, _ in drafts)
            assert len(replays) == sum(graphed) * controller.num_speculative_tokens
        return finished, graphed, drafts

    def _count_overlap_calls(self, monkeypatch):
        """Record (layer number, is MTP) for every block that takes the overlap schedule."""
        calls = []
        overlap_forward = ShortcutMoEBlock._forward_inference_overlap

        def counting_overlap_forward(block, *args, **kwargs):
            calls.append((block.layer_number, block.is_mtp_layer))
            return overlap_forward(block, *args, **kwargs)

        monkeypatch.setattr(
            ShortcutMoEBlock, "_forward_inference_overlap", counting_overlap_forward
        )
        return calls

    def _compare(self, serial, overlapped, num_prompts, idle):
        if idle:
            assert not serial and not overlapped
            return
        assert sorted(serial) == list(range(num_prompts))
        for req_id, (tokens, log_probs, accepted) in serial.items():
            assert overlapped[req_id][0] == tokens, f"request {req_id}: tokens differ"
            # Bitwise: both schedules run the same kernels on the same inputs.
            assert overlapped[req_id][1] == log_probs, f"request {req_id}: log-probs differ"
            assert overlapped[req_id][2] == accepted, f"request {req_id}: acceptance differs"

    @pytest.mark.parametrize("expert_tp,ep,tp_comm,pattern", LAYOUTS)
    @torch.inference_mode()
    def test_overlap_matches_serial(self, monkeypatch, expert_tp, ep, tp_comm, pattern):
        if "M" in pattern:
            if not HAVE_GDP_DEPS:
                pytest.skip("GDP requires fla + mamba_ssm + einops")
            ok, reason = check_fla_sequence_packing_support()
            if not ok:
                pytest.skip(reason)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=expert_tp,
        )
        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        if tp_comm == "nccl":
            monkeypatch.setattr(inference_layers, "are_tensors_nvls_eligible", lambda *t: False)
        overlap_calls = self._count_overlap_calls(monkeypatch)

        model = self._model = self._create_model(expert_tp, ep, pattern)
        device = torch.cuda.current_device()
        # Same prompts on every rank (seeded above); none a multiple of the GDP chunk size.
        prompts = [
            torch.randint(0, VOCAB_SIZE, (n,), dtype=torch.int64, device=device)
            for n in (70, 129, 33, 200)
        ]
        for num_cuda_graphs in (None, NUM_CUDA_GRAPHS):
            serial, serial_graphed = self._run(
                self._build_engine(model, num_cuda_graphs, overlap=False), prompts
            )
            assert not overlap_calls
            overlapped, overlap_graphed = self._run(
                self._build_engine(model, num_cuda_graphs, overlap=True), prompts
            )
            assert overlap_calls, "the overlap schedule never ran"
            overlap_calls.clear()

            self._compare(serial, overlapped, len(prompts), idle=False)
            assert any(overlap_graphed) == (num_cuda_graphs is not None), overlap_graphed
            assert serial_graphed == overlap_graphed

    @pytest.mark.parametrize(
        "expert_tp,ep,shortcut_mtp,num_speculative_tokens,repeated,idle", MTP_LAYOUTS
    )
    @torch.inference_mode()
    def test_overlap_matches_serial_with_mtp(
        self, monkeypatch, expert_tp, ep, shortcut_mtp, num_speculative_tokens, repeated, idle
    ):
        if torch.distributed.get_world_size() % (expert_tp * ep):
            pytest.skip(f"needs a multiple of {expert_tp * ep} ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=expert_tp,
        )
        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        overlap_calls = self._count_overlap_calls(monkeypatch)
        mtp_num_layers = 1 if repeated else num_speculative_tokens
        model = self._model = self._create_model(
            expert_tp,
            ep,
            "*E*E" + "/*E" * mtp_num_layers,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=repeated,
            moe_shortcut_disable_mtp=not shortcut_mtp,
        )
        mtp_blocks = [m for m in model.mtp.modules() if isinstance(m, ShortcutMoEBlock)]
        assert len(mtp_blocks) == (mtp_num_layers if shortcut_mtp else 0)
        # The second data-parallel rank gets no requests and only issues dummy forwards.
        idle_rank = idle and parallel_state.get_data_parallel_rank() == 1
        device = torch.cuda.current_device()
        if idle:
            # Each idle rank must share its MoE dispatch group with an active rank. Otherwise
            # only dummy forwards meet in its collectives, and a dummy path that issues
            # different collectives from the real one would still pass.
            block = next(m for m in model.decoder.layers if isinstance(m, ShortcutMoEBlock))
            dispatch_group = block.moe_layer.mlp.token_dispatcher.tp_ep_group
            group_idle = torch.empty(dispatch_group.size(), dtype=torch.int32, device=device)
            torch.distributed.all_gather_into_tensor(
                group_idle,
                torch.tensor([int(idle_rank)], dtype=torch.int32, device=device),
                group=dispatch_group,
            )
            assert not idle_rank or not group_idle.all(), (
                f"rank {torch.distributed.get_rank()} is idle and so is every rank of its "
                f"dispatch group {torch.distributed.get_process_group_ranks(dispatch_group)}"
            )
        prompts = [
            torch.randint(0, VOCAB_SIZE, (n,), dtype=torch.int64, device=device)
            for n in (70, 129, 33, 200)
        ]
        for num_cuda_graphs in (None, NUM_CUDA_GRAPHS):
            runs = {}
            for overlap in (False, True):
                engine = self._build_engine(model, num_cuda_graphs, overlap, num_speculative_tokens)
                assert engine.context.enable_mtp_kv_cache == repeated
                with monkeypatch.context() as patch:
                    runs[overlap] = self._run_with_mtp_trace(engine, prompts, idle_rank, patch)
                if not overlap:
                    assert not overlap_calls
            serial, serial_graphed, serial_drafts = runs[False]
            overlapped, overlap_graphed, overlap_drafts = runs[True]
            assert serial_drafts == overlap_drafts
            # Every rank, idle or not, runs the decoder pairs with overlap; the MTP pairs take it
            # exactly when the draft forwards carry the inference context (the MTP KV cache).
            assert {is_mtp for _, is_mtp in overlap_calls} == (
                {False, True} if shortcut_mtp and repeated else {False}
            ), sorted(set(overlap_calls))
            overlap_calls.clear()
            self._compare(serial, overlapped, len(prompts), idle=idle_rank)
            if not idle_rank:
                assert any(overlap_graphed) == (num_cuda_graphs is not None), overlap_graphed
                assert serial_graphed == overlap_graphed

    @torch.inference_mode()
    def test_overlap_with_mtp_refreshes_accepted_kv(self, monkeypatch):
        """Force two accepted drafts, then verify that the eager commit rewrites their K and V."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
        )
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        model = self._model = self._create_model(
            1, 2, "*E*E/*E", mtp_num_layers=1, mtp_use_repeated_layer=True
        )
        engine = self._build_engine(model, None, overlap=True, num_speculative_tokens=2)
        _ParallelTest._force_full_draft_acceptance(types.SimpleNamespace(engine=engine))
        context = engine.context
        assert context.enable_mtp_kv_cache
        commit = engine.controller._mtp_commit_forward
        refreshed = []

        def check_refresh(ctx, unwrapped_model, **kwargs):
            n = kwargs["num_decode_requests"]
            if not n:
                return commit(ctx, unwrapped_model, **kwargs)
            # With full acceptance the first two positions of each three-token verify
            # row must be refreshed. Depth zero will write the third position later.
            assert kwargs["append_counts"][:n].tolist() == [2] * n
            starts = ctx.request_kv_length_offsets[:n].long()
            assert kwargs["request_start_positions"][:n].tolist() == starts.tolist()
            positions = starts[:, None] + torch.arange(2)
            rows = torch.arange(n)[:, None]
            blocks = ctx.request_to_kv_block_ids[rows, positions // ctx.block_size_tokens]
            offsets = positions % ctx.block_size_tokens
            kv = ctx.memory_buffer[:, ctx.mtp_kv_layer_slot]
            kv[:, blocks, offsets] = torch.nan
            commit(ctx, unwrapped_model, **kwargs)
            # Check before another draft forward can mask a missing commit.
            assert torch.isfinite(kv[:, blocks, offsets]).all()
            refreshed.extend(ctx.request_ids[:n].tolist())

        monkeypatch.setattr(engine.controller, "_mtp_commit_forward", check_refresh)
        prompts = [torch.arange(n, device="cuda") % VOCAB_SIZE for n in (70, 129)]
        finished, _ = self._run(engine, prompts)
        assert sorted(finished) == list(range(len(prompts)))
        assert set(refreshed) == set(finished)
        assert all(3 in accepted for _, _, accepted in finished.values())
