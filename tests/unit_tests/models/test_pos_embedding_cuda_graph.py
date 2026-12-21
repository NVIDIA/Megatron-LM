# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GPT/Hybrid positional embedding caches must survive train/generation transitions."""

import copy
import gc
import io
import types
import weakref
from contextlib import nullcontext

import pytest
import torch

from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import (
    ConstantCacheKey,
    ConstantCacheSpec,
    CudaGraphManager,
    _CudagraphGlobalRecord,
    capture_constants,
    clear_all_capture_constant_caches,
    create_cudagraphs,
    delete_cuda_graphs,
    get_capture_constant_cache,
    release_capture_constants,
)
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.layer_interface import LayerAuxOutputs
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _RotaryConsumer(torch.nn.Module):
    """Expose HybridModel's embedding without attention/MLP kernels."""

    input_tensor = None

    def forward_interface(self, hidden_states, aux_inputs):
        return aux_inputs.rotary.pos_emb, LayerAuxOutputs()


@pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
@pytest.mark.parametrize("position_embedding_type", ["rope", "yarn"])
@pytest.mark.parametrize("clear_api", ["instance", "legacy_bound", "legacy_class"])
def test_block_graph_rotary_survives_train_generation_switch(
    model_type, position_embedding_type, clear_api
):
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=1 if model_type == "gpt" else 2,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
        )
        # Model-level YaRN options are attributes, not TransformerConfig fields.
        config.yarn_rotary_scaling_factor = 4.0
        config.yarn_original_max_position_embeddings = 64
        config.yarn_beta_fast = 32.0
        config.yarn_beta_slow = 1.0
        config.yarn_mscale = 1.0
        config.yarn_mscale_all_dim = 0.0
        config.yarn_correction_range_round_to_int = True
        if model_type == "gpt":
            model = GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=128,
                max_sequence_length=128,
                position_embedding_type=position_embedding_type,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
        else:
            model = HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                hybrid_layer_pattern="*-",
                vocab_size=128,
                max_sequence_length=128,
                position_embedding_type=position_embedding_type,
                post_process=False,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            model.decoder = _RotaryConsumer()
        model = model.cuda().eval()
        if clear_api == "instance":
            clear_cache = model.rotary_pos_emb.clear_cache
        elif clear_api == "legacy_bound":
            clear_cache = model.rotary_pos_emb.forward.cache_clear
        else:
            clear_cache = type(model.rotary_pos_emb).forward.cache_clear

        # Capture the actual preprocessing that runs inside a block graph. The
        # attention/MLP arithmetic is not needed to exercise this ownership bug.
        config.cuda_graph_impl = "local"
        config.inference_cuda_graph_scope = InferenceCudaGraphScope.block
        context = types.SimpleNamespace(
            max_sequence_length=128,
            max_sequence_length_for_model=128,
            is_static_batching=lambda: False,
            is_dynamic_batching=lambda: True,
            use_flashinfer_fused_rope=False,
            num_speculative_tokens=0,
        )
        hidden = torch.zeros((16, 1, 32), device="cuda")
        InferenceMode.set_active()

        def forward(inference_context=None):
            if model_type == "hybrid":
                return model.forward(
                    input_ids=None,
                    position_ids=None,
                    attention_mask=None,
                    decoder_input=hidden,
                    inference_context=inference_context,
                    runtime_gather_output=True,
                )
            return model._preprocess(
                input_ids=None,
                position_ids=None,
                decoder_input=hidden,
                inference_context=inference_context,
            )[1]

        with torch.inference_mode():
            graphs = []
            for seq_len in (64, 128, 64):
                context.max_sequence_length = seq_len
                context.max_sequence_length_for_model = seq_len
                # Capture must retain the same constant used by warmup.
                ref = weakref.ref(forward(context))
                expected = forward(context) + 1
                graph = torch.cuda.CUDAGraph()
                with capture_constants(graph), torch.cuda.graph(graph):
                    output = forward(context) + 1
                graphs.append((seq_len, ref, graph, output, expected))

        # Generation -> training: captured constants survive cleanup and can be
        # saved for backward even though generation populated them in inference mode.
        model.train()
        InferenceMode.unset_active()
        clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
        for seq_len, ref, *_ in graphs:
            assert ref() is not None, "block graph lost its cached positional embedding"
            hidden = torch.zeros((seq_len, 1, 32), device="cuda")
            embedding = forward()
            torch.testing.assert_close(embedding, ref(), rtol=0, atol=0)
            assert not embedding.is_inference()
            activations = torch.randn_like(embedding, requires_grad=True)
            (activations * embedding).sum().backward()
            torch.testing.assert_close(activations.grad, embedding, rtol=0, atol=0)
        del embedding

        # Training -> generation: discard ordinary training entries while preserving
        # the tensors and addresses consumed by the already-captured graphs.
        hidden = torch.zeros((16, 1, 32), device="cuda")
        training_ref = weakref.ref(forward())
        model.eval()
        InferenceMode.set_active()
        clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
        assert training_ref() is None
        with torch.inference_mode():
            for seq_len, ref, graph, output, expected in graphs:
                context.max_sequence_length = seq_len
                context.max_sequence_length_for_model = seq_len
                torch.testing.assert_close(forward(context), ref(), rtol=0, atol=0)
                graph.replay()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)

        # Two graphs share the warmup tensor. Deleting one must not invalidate the other.
        clear_cache()
        first_graph = graphs[0][2]
        first_graph.reset()
        release_capture_constants(first_graph)
        assert graphs[0][1]() is not None
        graphs[2][2].replay()
        torch.testing.assert_close(graphs[2][3], graphs[2][4], rtol=0, atol=0)
        for _, _, graph, _, _ in graphs:
            graph.reset()
            release_capture_constants(graph)
        gc.collect()
        assert all(ref() is None for _, ref, *_ in graphs)

    finally:
        InferenceMode.unset_active()
        Utils.destroy_model_parallel()


class _RotaryGraphModule(MegatronModule):
    def __init__(self, config, embedding_type) -> None:
        super().__init__(config)
        self.rotary_pos_emb = embedding_type(32, 1.0)
        self.embedding_ref = None

    def project(self, x):
        embedding = self.rotary_pos_emb(x.shape[0])
        if isinstance(embedding, tuple):
            embedding = embedding[0]
        self.embedding_ref = weakref.ref(embedding)
        return x * embedding


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_rotary_constants_follow_managed_graph_lifetime(embedding_type, training, cache_hit):
    """Exercise capture misses, replay, graph deletion and recapture through the real manager."""
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(
        123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
    )
    try:
        config = TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=1, cuda_graph_impl="local"
        )
        module = _RotaryGraphModule(config, embedding_type).cuda().train(training)
        manager = CudaGraphManager(
            config,
            base_module=module,
            function_name="project",
            need_backward=training,
            inline_capture=not training,
            num_warmup_steps=0,
        )
        for _ in range(2):
            x = torch.randn(16, 1, 1, 32, device="cuda", requires_grad=training)
            expected = module.project(x, eager=True).detach().clone()
            caller_stream = torch.cuda.current_stream()
            if training:
                module.project(x).sum().backward()
                assert torch.cuda.current_stream() == caller_stream
                x.grad = None
            if not cache_hit:
                module.rotary_pos_emb.clear_cache()

            if training:
                create_cudagraphs()
            else:
                with torch.inference_mode():
                    module.project(x)
                assert torch.cuda.current_stream() == caller_stream
            ref = module.embedding_ref
            module.rotary_pos_emb.clear_cache()
            gc.collect()
            torch.cuda.empty_cache()
            assert ref() is not None

            with torch.set_grad_enabled(training):
                output = module.project(x)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                if training:
                    # Backward must own its saved constants independently of the forward graph.
                    torch.cuda.synchronize()
                    graph = manager.cudagraph_runners[0].fwd_graph
                    graph.reset()
                    release_capture_constants(graph)
                    assert ref() is not None
                    output.sum().backward()
                    torch.testing.assert_close(x.grad, ref(), rtol=0, atol=0)
            del output

            delete_cuda_graphs()
            gc.collect()
            assert all(
                r.fwd_graph is None and r.bwd_graph is None for r in manager.cudagraph_runners
            )
            assert ref() is None, "destroyed graph retained a positional embedding"
    finally:
        delete_cuda_graphs()
        torch.cuda.set_stream(torch.cuda.default_stream())
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_failed_capture_releases_rotary_constants(embedding_type):
    Utils.initialize_model_parallel(1, 1)
    try:
        module = embedding_type(32, 1.0)
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="abort capture"):
            with capture_constants(graph), torch.cuda.graph(graph):
                embedding = module(16)
                if isinstance(embedding, tuple):
                    embedding = embedding[0]
                ref = weakref.ref(embedding)
                output = embedding + 1
                del embedding
                raise RuntimeError("abort capture")
        graph.reset()
        del output
        gc.collect()
        assert ref() is None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_unmanaged_rotary_capture_retains_constants(embedding_type, cache_hit, monkeypatch):
    """Unowned constants survive cache/graph cleanup; owned constants follow their graph."""
    Utils.initialize_model_parallel(1, 1)
    monkeypatch.setattr(_CudagraphGlobalRecord, "unowned_capture_constants", {})
    module = embedding_type(32, 1.0)
    graphs = []
    captured = []
    try:
        for seq_len, managed in ((16, False), (32, False), (64, True)):
            expected = _embedding_tensor(module, seq_len) + 1
            if not cache_hit:
                module.clear_cache()
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            owner = capture_constants(graph) if managed else nullcontext()
            with owner, torch.cuda.graph(graph):
                embedding = _embedding_tensor(module, seq_len)
                ref = weakref.ref(embedding)
                output = embedding + 1
            del embedding
            captured.append((ref, output, expected))

        module.clear_cache()
        delete_cuda_graphs()
        gc.collect()
        torch.cuda.empty_cache()
        for graph, (ref, output, expected) in zip(graphs, captured):
            assert ref() is not None
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
            release_capture_constants(graph)
        gc.collect()
        assert all(ref() is not None for ref, _, _ in captured[:2])
        assert captured[2][0]() is None
    finally:
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
            release_capture_constants(graph)
        module.clear_cache()
        # All external graphs in this test are destroyed, so the isolated registry is safe to clear.
        _CudagraphGlobalRecord.unowned_capture_constants.clear()
        Utils.destroy_model_parallel()


def _embedding_tensor(module, seq_len=16):
    result = module(seq_len)
    return result[0] if isinstance(result, tuple) else result


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_rotary_cache_capacity_is_shared_across_instances(embedding_type):
    Utils.initialize_model_parallel(1, 1)
    try:
        clear_all_capture_constant_caches()
        first = embedding_type(32, 1.0, rotary_base=10000)
        second = embedding_type(32, 1.0, rotary_base=100000)
        first_tensor = _embedding_tensor(first)
        second_tensor = _embedding_tensor(second)
        assert not torch.equal(first_tensor, second_tensor)
        assert _embedding_tensor(first) is first_tensor
        assert _embedding_tensor(second) is second_tensor
        first_ref, second_ref = weakref.ref(first_tensor), weakref.ref(second_tensor)
        del first_tensor, second_tensor

        capacity = embedding_type.CACHE_CAPACITY_FOR_NON_CG_EMBS
        for seq_len in range(32, 32 + capacity - 2):
            second(seq_len)
        assert first_ref() is not None
        assert second_ref() is not None

        # Touching the first instance must update the shared LRU order.
        assert _embedding_tensor(first) is first_ref()
        second(32 + capacity)
        assert first_ref() is not None
        assert second_ref() is None
    finally:
        embedding_type.clear_cache()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_class_cache_clear_scope_and_module_lifetime(embedding_type):
    Utils.initialize_model_parallel(1, 1)
    try:
        # Use test-unique rotary_base values so live models retained by earlier tests
        # in the same pytest process cannot keep this test's shared spec alive.
        first = embedding_type(32, 1.0, rotary_base=12345)
        second = embedding_type(32, 1.0, rotary_base=67890)
        other_type = YarnRotaryEmbedding if embedding_type is RotaryEmbedding else RotaryEmbedding
        other = other_type(32, 1.0)

        other_ref = weakref.ref(_embedding_tensor(other))
        for forward in (None, first.forward, embedding_type.forward):
            first_ref = weakref.ref(_embedding_tensor(first))
            second_ref = weakref.ref(_embedding_tensor(second))
            first_cos_ref = weakref.ref(first.get_cached_cos_sin(16, dtype=torch.bfloat16)[0])
            if forward is None:
                first.clear_cache()
            elif hasattr(forward, "cache_parameters"):
                assert forward.cache_parameters() == {
                    "maxsize": embedding_type.CACHE_CAPACITY_FOR_NON_CG_EMBS,
                    "typed": False,
                }
                forward.cache_clear()
            assert first_ref() is None
            assert second_ref() is None
            assert first_cos_ref() is None
            assert other_ref() is not None

        first_refs = [weakref.ref(_embedding_tensor(first, seq_len)) for seq_len in (16, 32)]
        first_cos_ref = weakref.ref(first.get_cached_cos_sin(32, dtype=torch.bfloat16)[0])
        second_ref = weakref.ref(_embedding_tensor(second))
        module_ref = weakref.ref(first)
        del first
        gc.collect()
        assert module_ref() is None
        assert all(tensor_ref() is None for tensor_ref in first_refs)
        assert first_cos_ref() is None
        assert second_ref() is not None
        assert other_ref() is not None
    finally:
        RotaryEmbedding.clear_cache()
        YarnRotaryEmbedding.clear_cache()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_identical_layers_share_emb_and_cos_sin_without_cache_overflow(embedding_type, monkeypatch):
    """Deep stacks with identical rotary configs share one cache slot and never thrash."""
    Utils.initialize_model_parallel(1, 1)
    try:
        embedding_type.clear_cache()
        kwargs = {"rotary_base": 12347}
        if embedding_type is YarnRotaryEmbedding:
            kwargs["scaling_factor"] = 4.0
        num_layers = embedding_type.CACHE_CAPACITY_FOR_NON_CG_EMBS * 2
        layers = [embedding_type(64, 1.0, **kwargs) for _ in range(num_layers)]

        emb_calls = 0
        orig_get_emb = embedding_type.get_emb

        def counting_get_emb(self, *args, **kwargs):
            nonlocal emb_calls
            emb_calls += 1
            return orig_get_emb(self, *args, **kwargs)

        monkeypatch.setattr(embedding_type, "get_emb", counting_get_emb)

        # 1. cos/sin path alone shares one table across all layers and does not retain fp32 emb.
        cos_0, sin_0 = layers[0].get_cached_cos_sin(64, dtype=torch.bfloat16)
        for layer in layers[1:]:
            cos_i, sin_i = layer.get_cached_cos_sin(64, dtype=torch.bfloat16)
            assert cos_i is cos_0
            assert sin_i is sin_0
        cos_short, sin_short = layers[-1].get_cached_cos_sin(32, dtype=torch.bfloat16)
        torch.testing.assert_close(cos_short, cos_0[:32], rtol=0, atol=0)
        torch.testing.assert_close(sin_short, sin_0[:32], rtol=0, atol=0)
        assert emb_calls == 1
        assert [k.kind for k in get_capture_constant_cache().entries_for(embedding_type)] == [
            "cos_sin"
        ]

        # 2. Forward + reverse recompute + next forward across 64 layers hits one shared emb entry.
        emb_0 = _embedding_tensor(layers[0], 64)
        for pass_layers in (layers, list(reversed(layers)), layers):
            for layer in pass_layers:
                assert _embedding_tensor(layer, 64) is emb_0
        assert emb_calls == 2
        assert [k.kind for k in get_capture_constant_cache().entries_for(embedding_type)] == [
            "cos_sin",
            "emb",
        ]

        # 3. Mutating a tracked tensor (once or repeatedly) or runtime scalar isolates that
        # instance from shared entries while invalidating stale per-instance entries.
        mutated = embedding_type(64, 1.0, **kwargs)
        if embedding_type is YarnRotaryEmbedding:
            mutated.inv_freq_extra.mul_(2.0)
        else:
            mutated.inv_freq.mul_(2.0)
        emb_mut1 = _embedding_tensor(mutated, 64)
        cos_mut1, _ = mutated.get_cached_cos_sin(64, dtype=torch.bfloat16)
        assert not torch.equal(emb_mut1, emb_0)
        assert not torch.equal(cos_mut1, cos_0)
        assert _embedding_tensor(mutated, 64) is emb_mut1
        assert mutated.get_cached_cos_sin(64, dtype=torch.bfloat16)[0] is cos_mut1

        if embedding_type is YarnRotaryEmbedding:
            mutated.inv_freq_extra.mul_(3.0)
        else:
            mutated.inv_freq.mul_(3.0)
        emb_mut2 = _embedding_tensor(mutated, 64)
        assert not torch.equal(emb_mut2, emb_mut1)
        assert _embedding_tensor(mutated, 64) is emb_mut2

        scalar_mutated = embedding_type(64, 1.0, **kwargs)
        if embedding_type is YarnRotaryEmbedding:
            scalar_mutated.beta_fast = 16.0
        else:
            scalar_mutated.seq_len_interpolation_factor = 2.0
        emb_scalar = _embedding_tensor(scalar_mutated, 64)
        assert not torch.equal(emb_scalar, emb_0)
        assert _embedding_tensor(layers[0], 64) is emb_0
        del mutated, emb_mut1, emb_mut2, cos_mut1, scalar_mutated, emb_scalar
        gc.collect()
        assert [k.kind for k in get_capture_constant_cache().entries_for(embedding_type)] == [
            "cos_sin",
            "emb",
        ]

        # 4. Shared entries stay alive until the last matching instance is collected.
        emb_ref = weakref.ref(emb_0)
        cos_ref = weakref.ref(cos_0)
        del emb_0, cos_0, sin_0, cos_i, sin_i, cos_short, sin_short, layer, pass_layers
        last_layer = layers.pop()
        layers.clear()
        gc.collect()
        assert emb_ref() is not None
        assert cos_ref() is not None

        del last_layer
        gc.collect()
        assert emb_ref() is None
        assert cos_ref() is None
    finally:
        embedding_type.clear_cache()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
@pytest.mark.parametrize("cache_state", ["cold", "warm_emb", "warm_cos_sin"])
def test_cos_sin_cuda_graph_capture_constants_lifecycle(embedding_type, cache_state):
    """Captured cos/sin (and reused eager emb) constants survive clear_cache() until teardown."""
    Utils.initialize_model_parallel(1, 1)
    try:
        embedding_type.clear_cache()
        emb_ref = None
        if cache_state == "warm_cos_sin":
            module = embedding_type(32, 1.0)
            warmup_cos, warmup_sin = module.get_cached_cos_sin(32, dtype=torch.bfloat16)
            expected = warmup_cos + warmup_sin
            del warmup_cos, warmup_sin
        else:
            ref_module = embedding_type(32, 1.0)
            expected_cos, expected_sin = ref_module.get_cached_cos_sin(32, dtype=torch.bfloat16)
            expected = (expected_cos + expected_sin).clone()
            del ref_module, expected_cos, expected_sin
            embedding_type.clear_cache()

            module = embedding_type(32, 1.0)
            if cache_state == "warm_emb":
                emb_ref = weakref.ref(_embedding_tensor(module, 32))

        graph = torch.cuda.CUDAGraph()
        with capture_constants(graph), torch.cuda.graph(graph):
            cos, sin = module.get_cached_cos_sin(32, dtype=torch.bfloat16)
            cos_ref, sin_ref = weakref.ref(cos), weakref.ref(sin)
            output = cos + sin
        del cos, sin

        if cache_state == "cold":
            assert len(get_capture_constant_cache().entries_for(embedding_type)) == 0
        elif cache_state == "warm_emb":
            assert [k.kind for k in get_capture_constant_cache().entries_for(embedding_type)] == [
                "emb"
            ]

        module.clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
        assert cos_ref() is not None
        assert sin_ref() is not None
        if emb_ref is not None:
            assert emb_ref() is not None
        graph.replay()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

        torch.cuda.synchronize()
        graph.reset()
        release_capture_constants(graph)
        gc.collect()
        assert cos_ref() is None
        assert sin_ref() is None
        if emb_ref is not None:
            assert emb_ref() is None
    finally:
        embedding_type.clear_cache()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_inference_mode_cpu_init_and_migration(embedding_type):
    """Constructing and migrating CPU frequencies under inference_mode keeps sharing intact."""
    Utils.initialize_model_parallel(1, 1)
    try:
        embedding_type.clear_cache()
        with torch.inference_mode():
            first = embedding_type(32, 1.0, use_cpu_initialization=True)
            second = embedding_type(32, 1.0, use_cpu_initialization=True)
            if embedding_type is RotaryEmbedding:
                cos_raw, sin_raw = first.get_cos_sin(16)
                assert cos_raw.device.type == "cuda"
                assert sin_raw.device.type == "cuda"
                assert not first.inv_freq.is_inference()
            emb_first = _embedding_tensor(first, 16)
            emb_second = _embedding_tensor(second, 16)
            cos_first, sin_first = first.get_cached_cos_sin(16, dtype=torch.bfloat16)
            cos_second, sin_second = second.get_cached_cos_sin(16, dtype=torch.bfloat16)

        assert emb_first is emb_second
        assert cos_first is cos_second
        assert sin_first is sin_second
        assert not emb_first.is_inference()
        assert not cos_first.is_inference()

        # Shared cache hits during eager warmup must still migrate second's frequencies
        # so a later cache miss during CUDA graph capture does not run a blocking H2D copy.
        if embedding_type is YarnRotaryEmbedding:
            assert second.inv_freq_extra.device.type == "cuda"
            assert second.inv_freq_inter.device.type == "cuda"
        else:
            assert second.inv_freq.device.type == "cuda"
        embedding_type.clear_cache()
        graph = torch.cuda.CUDAGraph()
        try:
            with capture_constants(graph), torch.cuda.graph(graph):
                _embedding_tensor(second, 32)
        finally:
            torch.cuda.synchronize()
            graph.reset()
            release_capture_constants(graph)
    finally:
        embedding_type.clear_cache()
        Utils.destroy_model_parallel()


class _FakeCPGroup:
    """Minimal ProcessGroup stub exposing size() and rank() for zigzag CP sharding."""

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


@pytest.mark.parametrize("embedding_type", [RotaryEmbedding, YarnRotaryEmbedding])
def test_cp_cos_sin_shrink_and_regrow_uses_exact_seq_len(embedding_type):
    """CP-sharded cos/sin entries must key on exact seq_len across 8 -> 4 -> 8 transitions."""
    Utils.initialize_model_parallel(1, 1)
    try:
        expected_positions = {
            (0, 8): [0, 1, 6, 7],
            (1, 8): [2, 3, 4, 5],
            (0, 4): [0, 3],
            (1, 4): [1, 2],
        }
        for rank in (0, 1):
            embedding_type.clear_cache()
            cp_group = _FakeCPGroup(size=2, rank=rank)
            first = embedding_type(32, 1.0, cp_group=cp_group)
            second = embedding_type(32, 1.0, cp_group=cp_group)

            for seq_len in (8, 4, 8):
                cos_0, sin_0 = first.get_cached_cos_sin(
                    seq_len, dtype=torch.bfloat16, packed_seq=False
                )
                cos_1, sin_1 = second.get_cached_cos_sin(
                    seq_len, dtype=torch.bfloat16, packed_seq=False
                )
                assert cos_1 is cos_0
                assert sin_1 is sin_0

                full_emb, scale = first._get_emb_and_scale(seq_len, 0)
                idx = torch.tensor(expected_positions[(rank, seq_len)], device=full_emb.device)
                expected_cos, expected_sin = first._compute_cos_sin(
                    full_emb.index_select(0, idx), scale, torch.bfloat16
                )
                torch.testing.assert_close(cos_0, expected_cos, rtol=0, atol=0)
                torch.testing.assert_close(sin_0, expected_sin, rtol=0, atol=0)

            assert [k.kind for k in get_capture_constant_cache().entries_for(embedding_type)] == [
                "cos_sin",
                "cos_sin",
            ]
    finally:
        embedding_type.clear_cache()
        Utils.destroy_model_parallel()


class _StandaloneRotaryModule(torch.nn.Module):
    """Minimal non-RotaryEmbedding module using the shared CUDA-graph constant cache."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        device = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False):
            self.inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )
            self.freq_scale = torch.ones(dim // 2, dtype=torch.float32, device=device)
        spec = ConstantCacheSpec.from_params(type(self), {"dim": dim, "base": float(base)})
        self._cache_owner = get_capture_constant_cache().register_owner(
            self, spec, tracked_attrs=("inv_freq", "freq_scale")
        )

    def forward(self, seq_len: int) -> torch.Tensor:
        key = ConstantCacheKey.from_params(
            self._cache_owner.resolve(self),
            "emb",
            {"seq_len": seq_len, "device": self.inv_freq.device},
        )
        return get_capture_constant_cache().get(
            key,
            seq_len=seq_len,
            compute=lambda: torch.outer(
                torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device),
                self.inv_freq * self.freq_scale,
            ),
            tensors_fn=lambda emb: (emb,),
        )


def test_standalone_rotary_cache_composition():
    """Standalone nn.Module classes support multi-tensor tracking and global cache clearing."""
    Utils.initialize_model_parallel(1, 1)
    try:
        clear_all_capture_constant_caches()
        a = _StandaloneRotaryModule(32)
        b = _StandaloneRotaryModule(32)
        mutated = _StandaloneRotaryModule(32)
        mutated.freq_scale.mul_(2.0)

        emb_a = a(16)
        assert b(16) is emb_a
        assert not torch.equal(mutated(16), emb_a)

        rope = RotaryEmbedding(32, 1.0)
        rope_ref = weakref.ref(_embedding_tensor(rope, 16))
        emb_ref = weakref.ref(emb_a)
        del emb_a

        clear_all_capture_constant_caches()
        gc.collect()
        assert emb_ref() is None
        assert rope_ref() is None
    finally:
        clear_all_capture_constant_caches()
        Utils.destroy_model_parallel()


def test_rotary_cache_serialization_and_subclass_contracts():
    """Verify torch.save/deepcopy, subclass forward.cache_clear(), and forward() override parity."""
    # 1. torch.save (CPU init, no process group) and deepcopy (warm & mutated) preserve semantics.
    clear_all_capture_constant_caches()
    saved_pairs = []
    for cls in (RotaryEmbedding, YarnRotaryEmbedding):
        cpu_mod = cls(32, 1.0, use_cpu_initialization=True, cp_group=None)
        buf = io.BytesIO()
        torch.save(cpu_mod, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)
        saved_pairs.append((cls, cpu_mod, loaded))

    Utils.initialize_model_parallel(1, 1)
    try:
        for cls, cpu_mod, loaded in saved_pairs:
            warm_emb = _embedding_tensor(cpu_mod, 16)
            assert _embedding_tensor(loaded, 16) is warm_emb

            copied = copy.deepcopy(cpu_mod)
            assert _embedding_tensor(copied, 16) is warm_emb
            assert len(get_capture_constant_cache().entries_for(cls)) == 1

            if cls is YarnRotaryEmbedding:
                copied.inv_freq_extra.mul_(2.0)
            else:
                copied.inv_freq.mul_(2.0)
            mutated_clone = copy.deepcopy(copied)
            assert not torch.equal(_embedding_tensor(mutated_clone, 16), warm_emb)

        # 2. Subclass inheriting forward() clears its own cache via forward.cache_clear().
        class _InheritedForwardRoPE(RotaryEmbedding):
            pass

        base_mod = RotaryEmbedding(32, 1.0)
        sub_mod = _InheritedForwardRoPE(32, 1.0)
        base_ref = weakref.ref(_embedding_tensor(base_mod, 16))
        sub_ref = weakref.ref(_embedding_tensor(sub_mod, 16))
        sub_mod.forward.cache_clear()
        gc.collect()
        assert sub_ref() is None
        assert base_ref() is not None

        # 3. Subclass overriding forward() keeps get_cached_cos_sin() consistent with forward().
        class _PhaseShiftedRoPE(RotaryEmbedding):
            def forward(self, max_seq_len, offset=0, packed_seq=False, cp_group=None):
                return super().forward(max_seq_len, offset, packed_seq, cp_group) + 0.5

        shifted = _PhaseShiftedRoPE(32, 1.0)
        expected_emb = shifted(16)
        cos, sin = shifted.get_cached_cos_sin(16, dtype=torch.bfloat16)
        torch.testing.assert_close(cos, expected_emb.cos().to(torch.bfloat16), rtol=0, atol=0)
        torch.testing.assert_close(sin, expected_emb.sin().to(torch.bfloat16), rtol=0, atol=0)
    finally:
        clear_all_capture_constant_caches()
        Utils.destroy_model_parallel()
