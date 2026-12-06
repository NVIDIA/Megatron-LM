# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""V4.1 state orchestration and real CUDA model integration."""

import copy
import os
import sys
from dataclasses import fields, replace
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.models.deepseek_v41 import hybrid_adapter as v41_adapter
from megatron.core.models.deepseek_v41.config import DeepSeekV41Config
from megatron.core.models.deepseek_v41.graph import AttentionRegion, attention_region
from megatron.core.models.deepseek_v41.hybrid_adapter import (
    V41ForwardContext,
    deepseek_v41_stack_spec,
)
from megatron.core.models.deepseek_v41.state import BatchShape, V41StateCodec
from megatron.core.models.hybrid import hybrid_block
from megatron.core.models.hybrid.layers.utils import create_layer_config
from megatron.core.pipeline_parallel.pipeline_payload import (
    PipelinePayloadPlan,
    TensorStatePayload,
    backward_pipeline_payload,
)
from megatron.core.pipeline_parallel.typed_p2p_communication import TypedP2PCommunicator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import async_gather_from_sequence_parallel_region
from megatron.core.transformer.cuda_graphs import (
    _set_capture_end,
    _set_capture_start,
    is_graph_capturing,
)
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as attention,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2State
from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
    get_csa2_module_spec_for_backend,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_shared_state import (
    CSA2SharedStatePlan,
    gather_shared_state,
    scatter_shared_state,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.state_boundary import TensorField, TensorSchema
from megatron.core.transformer.stateful_module import StatefulGraphs, StatefulModule
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import (
    CpuRoPE,
    Group,
    Linear,
    Norm,
    _setup,
)


class Backend:
    def linear(self):
        return Linear

    column_parallel_linear = linear
    row_parallel_linear = linear

    def layer_norm(self, **kwargs):
        return Norm


class CpuYarn(CpuRoPE):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def get_rotary_seq_len(self, inference, transformer, hidden, config, packed=None):
        return hidden.shape[0] if packed is None else packed.max_seqlen_q

    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs), 1.0


class Dense(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x, **kwargs):
        return self.proj(x).tanh(), None


def _config():
    cfg, _ = _setup()
    values = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}
    values.update(
        num_layers=6,
        csa_compress_ratios=[2, 0, 2, 0, 2, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 2],
        enable_mhc_connections=True,
        mhc_single_pass=True,
        mhc_num_residual_streams=2,
        output_projection_groups=1,
        output_projection_lora_rank=4,
    )
    return DeepSeekV41Config(**values)


@pytest.fixture
def setup(monkeypatch):
    if not torch.cuda.is_available():
        from megatron.core.tensor_parallel import random as rng

        # These cases use CPU tensors and zero dropout; preserve the real CPU
        # RNG while making checkpoint's otherwise-unused CUDA snapshot optional.
        monkeypatch.setattr(rng, '_get_cuda_rng_state', lambda **kw: torch.empty(0))
        monkeypatch.setattr(rng, '_set_cuda_rng_state', lambda *a, **kw: None)
        if not rng.HAVE_TE:
            checkpoint_init = rng.CheckpointWithoutOutput.__init__

            def cpu_checkpoint_init(self, *args, **kwargs):
                checkpoint_init(self, *args, **kwargs)
                # These FP32 CPU cases do not use TE's FP8 bookkeeping contexts.
                self.fp8 = False

            monkeypatch.setattr(rng.CheckpointWithoutOutput, '__init__', cpu_checkpoint_init)
    monkeypatch.setattr(attention, 'YarnRotaryEmbedding', CpuYarn)
    monkeypatch.setattr(hybrid_block, 'TENorm', Norm)
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, 'save_loss_to_tracker', lambda **kw: None)
    monkeypatch.setattr(DSAIndexerLossAutoScaler, 'main_loss_backward_scale', torch.tensor(1.0))
    cpu_attention = get_csa2_module_spec_for_backend(Backend())
    # Exercise CPU orchestration even when the installed TE exports its CUDA-only op.
    cpu_attention.submodules = replace(cpu_attention.submodules, linear_o_group_proj=None)
    attn = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=Norm, self_attention=cpu_attention, self_attn_bda=get_bias_dropout_add
        ),
    )
    dense = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            pre_mlp_layernorm=Norm, mlp=Dense, mlp_bda=get_bias_dropout_add
        ),
    )
    spec = replace(deepseek_v41_stack_spec.submodules, csa2_layer=attn, moe_layer=dense)
    g = Group()
    groups = ProcessGroupCollection(tp=g, cp=g, pp=g, dp=g, dp_cp=g, ep=g, expt_dp=g, tp_cp=g)
    return _config(), spec, groups


def _stack(cfg, spec, groups, start=0, end=6):
    return hybrid_block.HybridStack(
        cfg,
        spec,
        pre_process=start == 0,
        post_process=end == 6,
        pp_layer_offset=start,
        layer_config_list=[create_layer_config(cfg, s) for s in ('VE' * 3)[start:end]],
        pg_collection=groups,
    )


@pytest.mark.parametrize("fused", [False, True])
def test_hybrid_final_contraction_uses_configured_aggregate(setup, monkeypatch, fused):
    """Do not silently drop the fusion callback at the HybridStack boundary."""
    cfg, spec, groups = setup
    cfg.use_fused_mhc = fused
    cfg.mhc_fused_backend = "native"
    calls = []

    def aggregate(streams, mix):
        calls.append((streams.shape, mix.dtype))
        return (streams.float() * mix.unsqueeze(-1)).sum(-2)

    monkeypatch.setattr(
        hybrid_block,
        "get_mhc_aggregate",
        lambda config: aggregate if config.use_fused_mhc else None,
    )
    stack = _stack(cfg, spec, groups)
    x = torch.randn(8, 2, cfg.hidden_size, requires_grad=True)
    output, _ = _run(stack, x, cfg, groups)
    output.square().mean().backward()
    assert calls == ([(torch.Size([8, 2, 2, 16]), torch.float32)] if fused else [])
    assert torch.isfinite(x.grad).all()


def _run(stack, x, cfg, groups, values=None, *, capture=None, shape=None, hasher=None):
    codec = V41StateCodec(cfg, shape or BatchShape(x.shape[0], x.shape[1]), groups.cp)
    context = V41ForwardContext(
        codec=codec, values={} if values is None else values, capture=capture, hasher=hasher
    )
    _, context.mhc_state, _ = codec.restore(context.values, stack.forward_adapter.start)
    if not stack.pre_process:
        stack.set_input_tensor(x)
    out = stack(x, None, forward_context=context)
    return out, context


def test_restore_reuses_previous_packed_layouts(setup):
    """A later boundary of the same microbatch reuses its packed layouts, equal to a rebuild."""
    cfg, _, groups = setup
    codec = V41StateCodec(cfg, BatchShape(16, 1, max_seqlen=10, num_sequences=2), groups.cp)
    values = dict(
        cu=torch.tensor([0, 9, 14], dtype=torch.int32),
        cu_padded=torch.tensor([0, 10, 16], dtype=torch.int32),
    )
    first, _, _ = codec.restore(values, 1)
    reused, _, _ = codec.restore(values, 3, previous=first)
    rebuilt, _, _ = codec.restore(values, 3)
    assert first.thd_layout is not None and first.compressed_layout is not None
    assert reused.thd_layout is first.thd_layout
    assert reused.compressed_layout is first.compressed_layout
    for name in ('thd_layout', 'compressed_layout'):
        actual, expected = getattr(reused, name), getattr(rebuilt, name)
        assert actual is not expected
        for item in fields(expected):
            value, reference = getattr(actual, item.name), getattr(expected, item.name)
            if isinstance(reference, torch.Tensor):
                assert value.dtype == reference.dtype, (name, item.name)
                assert torch.equal(value, reference), (name, item.name)
            else:
                assert value == reference, (name, item.name)


def test_prepare_forward_keeps_the_model_restored_state(setup):
    """The stack restores its start boundary only when the model wrapper has not."""
    cfg, spec, groups = setup
    adapter = _stack(cfg, spec, groups).forward_adapter
    codec = V41StateCodec(cfg, BatchShape(8, 2), groups.cp)
    csa, mhc, _ = codec.restore({}, adapter.start)
    context = V41ForwardContext(cross_layer_state=csa, mhc_state=mhc, codec=codec, values={})
    assert adapter.prepare_forward(None, None, None, context) is context
    assert context.cross_layer_state is csa and context.mhc_state is mhc
    fresh = V41ForwardContext(codec=codec, values={})
    assert adapter.prepare_forward(None, None, None, fresh) is fresh
    assert fresh.cross_layer_state is not None and fresh.cross_layer_state is not csa


def test_full_iteration_graphs_reject_engram():
    """V4.1 accepts full-iteration graphs, which need no single-pass mHC state adapter. With
    default NCCL Engram, lookup still requires host planning outside full capture."""
    from megatron.core.models.deepseek_v41.config import EngramConfig

    cfg = _config()
    values = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}
    values.update(cuda_graph_impl='full_iteration', cuda_graph_modules=[])
    assert DeepSeekV41Config(**values).cuda_graph_impl == 'full_iteration'
    values['engram_config'] = EngramConfig(
        layer_ids=[0],
        num_embeddings=[96],
        max_ngram_size=2,
        vocab_size=17,
        n_heads=2,
        head_dim=4,
        pad_token_id=2,
        compressed_vocab_size=128,
    )
    with pytest.raises(NotImplementedError, match='full_iteration'):
        DeepSeekV41Config(**values)
    static = replace(values['engram_config'], communication_backend='static')
    assert DeepSeekV41Config(**{**values, 'engram_config': static}).engram_config is static
    with pytest.raises(ValueError, match='cuda_graph_warmup_steps'):
        DeepSeekV41Config(**{**values, 'engram_config': static, 'cuda_graph_warmup_steps': 0})
    values['cuda_graph_impl'] = 'none'
    assert DeepSeekV41Config(**values).engram_config is values['engram_config']


class RoutedDense(nn.Module):
    """Small differentiable MoE substitute for CPU orchestration checks."""

    def __init__(self, config, **kwargs):
        super().__init__()
        self.router = nn.Linear(config.hidden_size, 2, bias=False)
        self.experts = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def select_token_dispatcher(self):
        pass

    def compute_routing(self, hidden, padding_mask=None, input_ids=None, packed_seq_params=None):
        probs = self.router(hidden).reshape(-1, 2).softmax(-1)
        return probs, torch.ones_like(probs, dtype=torch.bool)

    def forward(self, hidden, router_output=None, **kwargs):
        assert not is_graph_capturing(), 'Experts must remain eager'
        probs, _ = self.compute_routing(hidden) if router_output is None else router_output
        return self.experts(hidden).tanh() * probs[:, :1].reshape(*hidden.shape[:-1], 1), None


class EagerGraphSlots:
    """Exercise tensor boundaries on CPU; this does not emulate CUDA graph numerics."""

    def __init__(self, region, hidden, values, **kwargs):
        self.region = region
        self.first_microbatches = []
        names = tuple(name for name, _ in region.named_parameters())
        assert not any('hyper_connection' in name or 'experts' in name for name in names)

    def run(self, hidden, values, **kwargs):
        self.first_microbatches.append(kwargs.get('is_first_microbatch'))
        _set_capture_start()
        try:
            return self.region.run(hidden, values)
        finally:
            _set_capture_end()


def test_cli_warmup_arms_public_stateful_regions_with_pipeline_slots(setup, monkeypatch):
    """The existing TE helper supplies peak in-flight slots to model-owned regions."""
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.transformer import cuda_graphs
    from megatron.core.transformer.enums import CudaGraphModule

    cfg, spec, groups = setup
    cfg = replace(
        cfg,
        num_moe_experts=2,
        cuda_graph_impl='transformer_engine',
        cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.moe_router],
    )
    adapters = [
        _stack(cfg, spec, groups, 0, 2).forward_adapter,
        _stack(cfg, spec, groups, 2, 6).forward_adapter,
    ]
    helper = object.__new__(cuda_graphs.TECudaGraphHelper)
    helper.stateful_graph_adapters = list(enumerate(adapters))
    helper.pp_group = SimpleNamespace(size=lambda: 2)
    helper.num_model_chunks = 2
    helper.config = SimpleNamespace(microbatch_group_size_per_vp_stage=2)
    helper.p2p_communicator = None
    monkeypatch.setattr(cuda_graphs, 'get_num_microbatches', lambda: 2)
    monkeypatch.setattr(schedules, 'get_pp_rank_microbatches', lambda *a, **kw: (0, 0, 2, 0))
    monkeypatch.setattr(
        schedules, 'get_schedule_table', lambda *a: [(0, 0), (1, 0), (0, 1), (1, 1)]
    )
    helper._prepare_stateful_graphs()
    assert adapters[0]._automatic_capture == dict(
        layers={0, 1}, slots=2, backend='transformer_engine'
    )
    assert adapters[1]._automatic_capture == dict(
        layers={2, 3, 4, 5}, slots=1, backend='transformer_engine'
    )


@pytest.mark.parametrize('selective', [False, True])
@pytest.mark.parametrize('scopes', [('attn',), ('attn', 'moe_router')])
@pytest.mark.parametrize('overlap_param_gather', [None, False, True])
def test_cli_captures_warmed_consumers_together_between_steps(
    setup, monkeypatch, selective, scopes, overlap_param_gather
):
    """Exercise warmup, batch installation and replay with real CPU CSA2/mHC math."""
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.transformer import cuda_graphs

    cfg, spec, groups = setup
    cfg = replace(
        cfg,
        num_moe_experts=2,
        cuda_graph_impl='transformer_engine',
        cuda_graph_modules=list(scopes),
    )
    if selective:
        cfg.recompute_granularity = 'selective'
        cfg.recompute_modules = ['mhc']
        cfg.mhc_recompute_layer_num = 2
    spec = replace(
        spec,
        moe_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=Norm, mlp=RoutedDense, mlp_bda=get_bias_dropout_add
            ),
        ),
    )
    reference = _stack(cfg, spec, groups)
    actual = copy.deepcopy(reference)
    adapter = actual.forward_adapter
    adapter.record_cuda_graphs()
    selected = 3 * len(scopes)

    def compare_step():
        reference.zero_grad(set_to_none=True)
        actual.zero_grad(set_to_none=True)
        for microbatch in range(3):
            for stack in (reference, actual):
                cuda_graphs.set_current_microbatch(SimpleNamespace(decoder=stack), microbatch)
            x = torch.randn(8, 1, cfg.hidden_size, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            expected = _run(reference, x, cfg, groups)[0]
            observed = _run(actual, y, cfg, groups)[0]
            torch.testing.assert_close(observed, expected)
            expected.square().mean().backward()
            observed.square().mean().backward()
            torch.testing.assert_close(y.grad, x.grad)
        for (name, p), (_, q) in zip(reference.named_parameters(), actual.named_parameters()):
            torch.testing.assert_close(q.grad, p.grad, msg=name)

    compare_step()
    assert not adapter.graphs
    assert len(adapter._capture_samples) == selected
    for _, hidden, values, _ in adapter._capture_samples.values():
        assert hidden.is_leaf
        assert all(value.is_leaf for value in values.values() if value is not None)

    helper = object.__new__(cuda_graphs.TECudaGraphHelper)
    helper.stateful_graph_adapters = [(0, adapter)]
    helper.pp_group = SimpleNamespace(size=lambda: 1)
    helper.tp_group = groups.tp
    helper.num_model_chunks = 1
    helper.config = cfg
    helper.p2p_communicator = None
    helper.flattened_callables = []
    assert not hasattr(cfg, 'overlap_param_gather')

    def make_forward_pre_hook():
        return lambda module, *args: None

    helper.model = [
        (
            actual
            if overlap_param_gather is None
            else SimpleNamespace(
                ddp_config=DistributedDataParallelConfig(overlap_param_gather=overlap_param_gather),
                _make_forward_pre_hook=make_forward_pre_hook,
            )
        )
    ]
    # Exercise the public capture entry point, stubbing only its CUDA lifecycle.
    monkeypatch.setattr(helper, '_start_capturing', lambda: None)
    monkeypatch.setattr(helper, '_finish_capturing', lambda start: None)
    monkeypatch.setattr(cuda_graphs, 'get_num_microbatches', lambda: 2)
    monkeypatch.setattr(schedules, 'get_pp_rank_microbatches', lambda *a, **kw: (0, 0, 0, 0))
    monkeypatch.setattr(schedules, 'get_schedule_table', lambda *a: [(0, 0)])
    calls = []

    def capture_many(profiles, **kwargs):
        calls.append(kwargs)
        expected_hook = make_forward_pre_hook if overlap_param_gather else None
        assert all(hook is expected_hook for _, _, _, hook in profiles)
        return [EagerGraphSlots(region, hidden, values) for region, hidden, values, _ in profiles]

    monkeypatch.setattr(StatefulGraphs, 'capture_many', capture_many)
    helper.create_cudagraphs()
    assert len(calls) == 1
    assert calls[0]['order'] == [1, -1]
    assert calls[0]['num_layers_per_chunk'] == [selected]
    assert calls[0]['preserve_gradients'] is False
    assert calls[0]['clone_inputs'] is False
    assert helper.graphs_created()
    assert not adapter._capture_samples
    compare_step()
    compare_step()
    for graph in adapter.graphs.values():
        # PP1 reuses slot zero for every microbatch, including non-first ones.
        assert graph.first_microbatches == [True, False, False] * 2
    assert len(calls) == 1
    with pytest.raises(ValueError, match='warmed batch shape'):
        _run(actual, torch.randn(10, 1, cfg.hidden_size, requires_grad=True), cfg, groups)
    assert len(adapter.graphs) == selected


@pytest.mark.parametrize('backend', ['torch', 'transformer_engine'])
def test_stateful_replay_passes_te_microbatch_flag_without_changing_tensor_inputs(
    monkeypatch, backend
):
    """Check TE's replay keyword contract on CPU, including slot reuse across steps."""

    class Region(nn.Module):
        def forward(self, hidden, state):
            return hidden.square(), state

    region = StatefulModule(Region())
    sample = torch.ones(4, requires_grad=True)
    owner = object.__new__(StatefulGraphs)
    owner.region, owner.device = region, sample.device
    owner._backend = backend
    owner._output_wrapper = None
    owner.debug_checks = False
    owner._signature = (owner._tensor_signature(sample),)
    owner._busy, owner._generation, owner._recorded = [False], [0], [False]
    owner._manual_forward_hooks, owner._fused_grad_params = [], [()]
    flags = []

    def graphed(hidden, **kwargs):
        if backend == 'transformer_engine':
            assert isinstance(kwargs.get('is_first_microbatch'), bool)
            flags.append(kwargs['is_first_microbatch'])
        else:
            assert not kwargs, 'PyTorch graph wrappers accept only the captured tensor inputs'
        return region(hidden)

    owner._callables = [graphed]
    monkeypatch.setattr(owner, '_release', lambda slot: owner._busy.__setitem__(slot, False))
    for _ in range(2):
        for microbatch in range(3):
            hidden = sample.detach().clone().requires_grad_()
            output, state = owner.run(hidden, {}, is_first_microbatch=microbatch == 0)
            assert state == {}
            output.sum().backward()
            torch.testing.assert_close(hidden.grad, 2 * hidden)
            assert not owner._busy[0]
    assert flags == ([True, False, False] * 2 if backend == 'transformer_engine' else [])


@pytest.mark.parametrize('layout', ['extra', 'reordered', 'frozen', 'failure'])
def test_shared_graph_preserves_output_slots_with_legacy_te_buffer_reuse(monkeypatch, layout):
    """Exercise capture_many/run with TE's old cache key and real CPU autograd."""
    keys = ['ids', 'grad_a', 'readonly', 'grad_b', 'counts', 'candidates']
    other_keys = keys.copy()
    if layout == 'reordered':
        other_keys[0], other_keys[1] = other_keys[1], other_keys[0]
    else:
        other_keys.insert(4, 'extra_ids')

    class Region(nn.Module):
        def __init__(self, names):
            super().__init__()
            self.names = names
            self.weight = nn.Parameter(torch.tensor(0.75))

        def forward(self, hidden, state):
            output = hidden * self.weight
            values = {}
            for name in self.names:
                if name.startswith('grad_'):
                    value = output * (2 if name == 'grad_a' else 3)
                    if layout == 'frozen' and name == 'grad_b':
                        value = value.detach()
                elif name == 'readonly' and layout == 'frozen':
                    value = hidden.detach() + 17
                else:
                    value = torch.arange(hidden.numel(), device=hidden.device, dtype=torch.int32)
                values[name] = value
            return output, values

    def region(names):
        fields = tuple(
            TensorField(
                name,
                (4,),
                (
                    torch.float32
                    if name.startswith('grad_') or (name == 'readonly' and layout == 'frozen')
                    else torch.int32
                ),
                'contiguous',
                name.startswith('grad_'),
            )
            for name in names
        )
        return StatefulModule(Region(names), output_fields=fields)

    regions = [region(names) for names in (other_keys, keys)]
    references = copy.deepcopy(regions)
    sample = torch.ones(4, requires_grad=True)
    cache_entries = []
    original_calls = {}

    class LegacyTEReplay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, grad_slots, *outputs):
            ctx.grad_slots = grad_slots
            ctx.active = tuple(t is not None and t.requires_grad for t in outputs)
            return tuple(t.detach() if t is not None else None for t in outputs)

        @staticmethod
        def backward(ctx, *grads):
            if len(grads) != len(ctx.grad_slots):
                raise ValueError(
                    f'Backward graph grad dimension mismatch: received {len(grads)} grads, '
                    f'but expected {len(ctx.grad_slots)} static_grad_outputs'
                )
            if ctx.active != ctx.grad_slots:
                raise ValueError('Backward graph gradient slot positions mismatch')
            return (None, *grads)

    def capture(wrappers, args, **kwargs):
        assert kwargs['_reuse_graph_input_output_buffers'] is True
        if layout == 'failure':
            # TE temporarily replaces the capture module class's __call__.
            # An exception must not leave that replacement installed.
            cls = type(wrappers[0])
            original_calls[cls] = cls.__dict__.get('__call__')
            cls.__call__ = lambda *a, **kw: None
            raise RuntimeError('intentional shared capture failure')
        outputs = [wrapper(*inputs) for wrapper, inputs in zip(wrappers, args)]
        cache, slots = {}, [None] * len(wrappers)
        # TE captures each chunk's backwards in reverse layer order. Its old
        # key drops nondifferentiable slots; the cached value retains them.
        for i in reversed(range(len(wrappers))):
            key = tuple(
                (t.shape, t.dtype, t.layout)
                for t in outputs[i]
                if t is not None and t.requires_grad
            )
            slots[i] = cache.setdefault(
                key, tuple(t is not None and t.requires_grad for t in outputs[i])
            )
        cache_entries.append(len(cache))
        return [
            lambda *inputs, wrapper=wrapper, slots=slots, **kw: LegacyTEReplay.apply(
                slots, *wrapper(*inputs)
            )
            for wrapper, slots in zip(wrappers, slots)
        ]

    te = ModuleType('transformer_engine')
    te.pytorch = ModuleType('transformer_engine.pytorch')
    te.pytorch.graph = SimpleNamespace(
        is_graph_capturing=lambda: False, set_capture_end=lambda: None
    )
    te.pytorch.make_graphed_callables = capture
    monkeypatch.setitem(sys.modules, 'transformer_engine', te)
    monkeypatch.setitem(sys.modules, 'transformer_engine.pytorch', te.pytorch)

    def cpu_owner(self, region, hidden, state, *, slots, backend, **kwargs):
        assert kwargs['_defer_capture']
        self.region, self.device, self._backend = region, hidden.device, backend
        self._output_wrapper = None
        self.debug_checks = False
        self._signature = (self._tensor_signature(hidden),)
        self._busy, self._generation, self._recorded = [False] * slots, [0] * slots, [False] * slots
        self._wrappers, self._manual_forward_hooks = [], []

    monkeypatch.setattr(StatefulGraphs, '__init__', cpu_owner)
    if layout == 'failure':
        try:
            with pytest.raises(RuntimeError, match='intentional shared capture failure'):
                StatefulGraphs.capture_many(
                    [(module, sample, {}, None) for module in regions],
                    order=[1, -1],
                    num_layers_per_chunk=[2],
                )
            for cls, original in original_calls.items():
                assert cls.__dict__.get('__call__') is original
        finally:
            for cls, original in original_calls.items():
                if original is None:
                    if '__call__' in cls.__dict__:
                        delattr(cls, '__call__')
                else:
                    cls.__call__ = original
        return
    owners = StatefulGraphs.capture_many(
        [(module, sample, {}, None) for module in regions], order=[1, -1], num_layers_per_chunk=[2]
    )
    assert cache_entries == [1], 'Compatible gradient buffers must still be shared'
    for owner in owners:
        monkeypatch.setattr(
            owner, '_release', lambda slot, owner=owner: owner._busy.__setitem__(slot, False)
        )
    for _ in range(2):
        for owner, reference in zip(owners, references):
            owner.region.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            x = torch.randn(4, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            actual, state = owner.run(x, {})
            expected, ref_state = reference.run(y, {})
            assert tuple(state) == tuple(ref_state)
            for key in state:
                torch.testing.assert_close(state[key], ref_state[key])
                assert state[key].requires_grad == ref_state[key].requires_grad
            torch.testing.assert_close(actual, expected)
            (actual.sum() + state['grad_a'].sum() + state['grad_b'].sum()).backward()
            (expected.sum() + ref_state['grad_a'].sum() + ref_state['grad_b'].sum()).backward()
            torch.testing.assert_close(x.grad, y.grad)
            torch.testing.assert_close(
                owner.region.module.weight.grad, reference.module.weight.grad
            )


def test_between_step_capture_discards_gradients_without_main_grad_backups(monkeypatch):
    """A completed-step capture must not duplicate model-sized FP32 grad buffers."""
    module = nn.Linear(4, 4, bias=False)
    module.register_buffer('calls', torch.tensor(17))
    parameter = module.weight
    parameter.main_grad = torch.ones_like(parameter)
    parameter.grad = torch.full_like(parameter, 3)
    previous_grad = parameter.grad
    clone = torch.Tensor.clone

    def reject_main_grad_copy(tensor, *args, **kwargs):
        assert tensor is not parameter.main_grad, 'Completed-step main_grad must not be backed up'
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'clone', reject_main_grad_copy)
    owner = object.__new__(StatefulGraphs)
    owner.region = module
    with owner._capture_grad_state(None, preserve_gradients=False):
        parameter.main_grad.add_(7)
        module.calls.add_(3)
    assert parameter.grad is previous_grad
    assert torch.count_nonzero(parameter.main_grad) == 0
    assert module.calls.item() == 17


@pytest.mark.parametrize('counts,order', [([3], [1, -1]), ([1, 1], [1, 1, 2, -1, 2, -1, -2, -2])])
@pytest.mark.parametrize('clone_inputs', [False, True])
def test_scheduled_static_inputs_survive_all_outstanding_forwards(counts, order, clone_inputs):
    """Overwrite each incoming microbatch to detect any premature buffer reuse."""
    samples = [(torch.zeros(4, 8, requires_grad=True),) for _ in range(sum(counts))]
    args = StatefulGraphs._scheduled_sample_args(samples, order, counts, clone_inputs=clone_inputs)
    source_pointers = {sample[0].data_ptr() for sample in samples}
    captured_pointers = {sample[0].data_ptr() for sample in args}
    assert bool(source_pointers & captured_pointers) is not clone_inputs
    microbatches = len(order) // (2 * len(counts))
    offsets = [sum(counts[:i]) for i in range(len(counts))]
    forward_index = [0] * len(counts)
    pending = [[] for _ in counts]
    live_pointers, all_pointers = set(), set()
    max_live = 0
    for event, operation in enumerate(order):
        chunk = abs(operation) - 1
        if operation > 0:
            current = []
            for layer in range(counts[chunk]):
                index = offsets[chunk] * microbatches + forward_index[chunk] * counts[chunk] + layer
                tensor = args[index][0]
                pointer = tensor.data_ptr()
                assert pointer not in live_pointers
                with torch.no_grad():
                    tensor.fill_(event)
                current.append((tensor, event))
                live_pointers.add(pointer)
                all_pointers.add(pointer)
            pending[chunk].append(current)
            forward_index[chunk] += 1
            max_live = max(max_live, len(live_pointers))
        else:
            for tensor, expected in pending[chunk].pop(0):
                torch.testing.assert_close(tensor, torch.full_like(tensor, expected))
                live_pointers.remove(tensor.data_ptr())
    assert not live_pointers
    assert len(all_pointers) == max_live


@pytest.mark.parametrize('selected', [(0, 2, 4), (1, 3, 5), tuple(range(6))])
@pytest.mark.parametrize('selective', [False, True])
def test_consumer_graph_preserves_shared_state_and_mhc_checkpoints(
    setup, monkeypatch, selected, selective
):
    """Two outstanding forwards retain owner gradients through consumer-only regions."""
    cfg, spec, groups = setup
    if selective:
        cfg.recompute_granularity = 'selective'
        cfg.recompute_modules = ['mhc']
        cfg.mhc_recompute_layer_num = 2
    spec = replace(
        spec,
        moe_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=Norm, mlp=RoutedDense, mlp_bda=get_bias_dropout_add
            ),
        ),
    )
    reference = _stack(cfg, spec, groups)
    actual = copy.deepcopy(reference)
    monkeypatch.setattr(v41_adapter, 'StatefulGraphs', EagerGraphSlots)
    aggregate_calls = []
    for layer in actual.layers:
        original = layer.hyper_connection._single_pass_aggregate

        def aggregate(*args, original=original):
            aggregate_calls.append(is_graph_capturing())
            return original(*args)

        monkeypatch.setattr(layer.hyper_connection, '_single_pass_aggregate', aggregate)
    expected, observed = [], []
    inputs = [torch.randn(8, 1, cfg.hidden_size) for _ in range(2)]
    for i, value in enumerate(inputs):
        values = None
        shape = None
        x, y = value.clone().requires_grad_(), value.clone().requires_grad_()
        expected.append((_run(reference, x, cfg, groups, values, shape=shape)[0], x))
        capture = dict(layers=set(selected), slots=2, backend='torch') if i == 0 else None
        observed.append((_run(actual, y, cfg, groups, values, shape=shape, capture=capture)[0], y))
    for (want, x), (got, y) in zip(expected, observed):
        torch.testing.assert_close(got, want)
        want.square().mean().backward()
        got.square().mean().backward()
        torch.testing.assert_close(y.grad, x.grad)
    for (name, a), (_, b) in zip(reference.named_parameters(), actual.named_parameters()):
        torch.testing.assert_close(b.grad, a.grad, msg=name)
    assert len(actual.forward_adapter.graphs) == len(selected)
    assert aggregate_calls and not any(aggregate_calls)
    assert len(aggregate_calls) >= (24 if selective else 12)


@pytest.fixture
def graph_process_groups():
    """Initialize real groups and graph-safe TE RNG for the CUDA integration cases."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA integration requires a GPU')
    import os

    from transformer_engine.pytorch.distributed import get_all_rng_states, set_all_rng_states

    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import random as rng

    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    owned = not torch.distributed.is_initialized()
    if owned:
        torch.distributed.init_process_group('nccl')
    parallel_state.initialize_model_parallel()
    previous = get_all_rng_states()
    old_tracker, old_initialized = (
        rng._CUDA_RNG_STATE_TRACKER,
        rng._CUDA_RNG_STATE_TRACKER_INITIALIZED,
    )
    rng.model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    try:
        yield ProcessGroupCollection.use_mpu_process_groups()
    finally:
        set_all_rng_states(previous)
        rng._CUDA_RNG_STATE_TRACKER, rng._CUDA_RNG_STATE_TRACKER_INITIALIZED = (
            old_tracker,
            old_initialized,
        )
        parallel_state.destroy_model_parallel()
        if owned:
            torch.distributed.destroy_process_group()


@pytest.mark.parametrize('backend', ['torch', 'transformer_engine'])
@pytest.mark.parametrize('selective', [False, True])
@pytest.mark.parametrize('ratio', [1, 2])
def test_real_v41_consumer_graph_training_step(
    graph_process_groups, record_property, backend, selective, ratio
):
    """Real attention/router graphs, Engram, two microbatches and parameter updates."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.models.deepseek_v41.config import EngramConfig
    from megatron.core.models.deepseek_v41.engram_hash import EngramLayout
    from megatron.core.models.deepseek_v41.model import DeepSeekV41Model
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    torch.manual_seed(123)
    layout = EngramLayout.from_args(
        SimpleNamespace(
            engram_layer_ids=[0, 1],
            engram_num_embeddings=[0, 0],
            engram_max_ngram_size=2,
            engram_vocab_size=17,
            engram_n_heads=2,
            engram_head_dim=4,
        )
    )
    cfg = DeepSeekV41Config(
        num_layers=6,
        hidden_size=128,
        num_attention_heads=64,
        params_dtype=torch.bfloat16,
        bf16=True,
        multi_latent_attention=True,
        experimental_attention_variant='dsv4_hybrid',
        dsv4_version='v4.1',
        q_lora_rank=128,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        output_projection_groups=8,
        output_projection_lora_rank=16,
        qk_layernorm=True,
        normalization='RMSNorm',
        csa_compress_ratios=[ratio, 0, ratio, 0, ratio, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 2],
        csa_window_size=128,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=8,
        dsa_indexer_rotate_activation=False,
        dsa_kernel_backend='cudnn',
        dsa_indexer_loss_coeff=0.01,
        enable_mhc_connections=True,
        mhc_single_pass=True,
        mhc_num_residual_streams=2,
        use_fused_mhc=True,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        moe_router_dtype='fp32',
        moe_router_score_function='sqrtsoftplus',
        moe_router_fusion=True,
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type='none',
        moe_token_dispatcher_type='alltoall',
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        attention_dropout=0,
        hidden_dropout=0,
        gradient_accumulation_fusion=True,
        cuda_graph_impl='transformer_engine' if backend == 'transformer_engine' else 'none',
        cuda_graph_modules=['attn', 'moe_router'] if backend == 'transformer_engine' else [],
        recompute_granularity='selective' if selective else None,
        recompute_modules=['mhc'] if selective else [],
        mhc_recompute_layer_num=2,
        engram_config=EngramConfig(
            layer_ids=[0, 1],
            num_embeddings=[sum(sum(heads) for heads in layer) for layer in layout.primes],
            max_ngram_size=2,
            vocab_size=17,
            n_heads=2,
            head_dim=4,
            pad_token_id=2,
            compressed_vocab_size=128,
        ),
    )

    def build():
        return (
            DeepSeekV41Model(
                cfg,
                128,
                64,
                pg_collection=graph_process_groups,
                token_map=torch.arange(128),
                share_embeddings_and_output_weights=False,
                parallel_output=False,
            )
            .cuda()
            .train()
        )

    reference, actual = build(), build()
    actual.load_state_dict(reference.state_dict())
    # Exercise BF16 kernels with FP32 accumulated gradients and master weights.
    # SGD isolates graph parity from Adam's amplification of near-zero mHC
    # coefficient gradients; distributed Adam has separate public-graph coverage.
    wrapped = [
        DistributedDataParallel(
            cfg,
            DistributedDataParallelConfig(grad_reduce_in_fp32=True),
            model,
            pg_collection=graph_process_groups,
        )
        for model in (reference, actual)
    ]
    optimizers = [
        get_megatron_optimizer(
            OptimizerConfig(
                optimizer='sgd',
                lr=0.1,
                sgd_momentum=0.0,
                bf16=True,
                params_dtype=torch.bfloat16,
                weight_decay=0.0,
                clip_grad=0.0,
            ),
            [model],
            pg_collection=graph_process_groups,
            use_gloo_process_groups=False,
        )
        for model in wrapped
    ]
    if backend == 'transformer_engine':
        actual.decoder.forward_adapter.record_cuda_graphs()
    tokens = [torch.randint(0, 128, (1, 32), device='cuda') for _ in range(2)]
    hidden = [torch.randn(32, 1, 128, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
    metrics = {'logits': [], 'input_gradient': [], 'parameter_gradient': []}
    try:
        for step in range(3 if backend == 'transformer_engine' else 2):
            if step:
                # Test a captured replay after a parameter update at identical
                # weights. Independent BF16 trajectories can change discrete
                # selections and obscure the graph boundary comparison.
                actual.load_state_dict(reference.state_dict())
                for optimizer in optimizers:
                    optimizer.reload_model_params()
            results = []
            for model, wrapper, optimizer in zip((reference, actual), wrapped, optimizers):
                optimizer.zero_grad()
                wrapper.zero_grad_buffer()
                forwards = []
                for i in range(2):
                    x = hidden[i].clone().requires_grad_()
                    packed = None
                    if ratio == 2:
                        from megatron.core.packed_seq_params import PackedSeqParams

                        packed = PackedSeqParams(
                            qkv_format='thd',
                            cu_seqlens_q=torch.tensor(
                                [0, 13 - i, 29 - 2 * i], device='cuda', dtype=torch.int32
                            ),
                            cu_seqlens_kv=torch.tensor(
                                [0, 13 - i, 29 - 2 * i], device='cuda', dtype=torch.int32
                            ),
                            cu_seqlens_q_padded=torch.tensor(
                                [0, 16, 32], device='cuda', dtype=torch.int32
                            ),
                            cu_seqlens_kv_padded=torch.tensor(
                                [0, 16, 32], device='cuda', dtype=torch.int32
                            ),
                            max_seqlen_q=16,
                            max_seqlen_kv=16,
                            cp_group=graph_process_groups.cp,
                        )
                    kwargs = (
                        dict(capture_layers=list(range(6)), graph_slots=2, graph_backend=backend)
                        if model is actual and step == 0 and i == 0 and backend == 'torch'
                        else {}
                    )
                    out = wrapper(
                        tokens[i],
                        torch.arange(32, device='cuda').expand_as(tokens[i]),
                        decoder_input=x,
                        packed_seq_params=packed,
                        **kwargs,
                    )
                    forwards.append((out, x))
                for i, (out, _) in enumerate(forwards):
                    torch.nn.functional.cross_entropy(
                        out.float().reshape(-1, 128), tokens[i].reshape(-1)
                    ).backward()
                wrapper.finish_grad_sync()
                results.append(forwards)

            def close(a, b, name, *, gradient=False, updated=False):
                a, b = a.detach().double().flatten(), b.detach().double().flatten()
                # An angle is ill-conditioned for the near-zero mHC gradients.
                # Keep an absolute L2 gate as well as relative/cosine gates.
                if gradient and (a - b).norm() <= 1e-5:
                    return
                if updated and (a - b).norm() <= 1e-6:
                    return
                if a.numel() == 1:
                    torch.testing.assert_close(
                        a, b, rtol=0.02, atol=1e-6, msg=lambda msg: f'{name}: {msg}'
                    )
                elif min(a.norm(), b.norm()) < 1e-7:
                    assert (a - b).norm() <= 1e-6, name
                else:
                    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
                    relative_l2 = (a - b).norm() / b.norm()
                    category = 'logits'
                    if gradient:
                        category = (
                            'input_gradient' if name == 'input gradient' else 'parameter_gradient'
                        )
                    if not updated:
                        metrics[category].append((cosine.item(), relative_l2.item()))
                    assert cosine >= (0.999 if gradient else 0.99999), (name, cosine.item())
                    assert relative_l2 <= (0.03 if gradient else 0.01), (name, relative_l2.item())

            for (want, x), (got, y) in zip(*results):
                close(got, want, 'logits')
                close(y.grad, x.grad, 'input gradient', gradient=True)
            for (name, a), (_, b) in zip(reference.named_parameters(), actual.named_parameters()):
                close(b.main_grad, a.main_grad, name, gradient=True)
            for optimizer in optimizers:
                assert optimizer.step()[0]
            for (name, a), (_, b) in zip(reference.named_parameters(), actual.named_parameters()):
                close(b, a, 'updated ' + name, updated=True)
            for a, b in zip(reference.decoder.layers, actual.decoder.layers):
                if hasattr(a.inner_layer.mlp, 'router'):
                    torch.testing.assert_close(
                        a.inner_layer.mlp.router.local_tokens_per_expert,
                        b.inner_layer.mlp.router.local_tokens_per_expert,
                    )
            if step == 0 and backend == 'transformer_engine':
                adapter = actual.decoder.forward_adapter
                profiles = adapter.prepare_cuda_graphs(slots=2, backend=backend)
                graphs = StatefulGraphs.capture_many(
                    [sample for _, sample in profiles],
                    order=[1, 1, -1, -1],
                    num_layers_per_chunk=[6],
                    capture_kwargs=dict(num_warmup_iters=1),
                )
                adapter.install_cuda_graphs(
                    [(key, graph) for (key, _), graph in zip(profiles, graphs)], slots=2
                )
        assert len(actual.decoder.forward_adapter.graphs) == 6
        for category, values in metrics.items():
            if not values:
                continue
            record_property(category + '_min_cosine', min(c for c, _ in values))
            record_property(category + '_max_relative_l2', max(e for _, e in values))
    finally:
        for graph in actual.decoder.forward_adapter.graphs.values():
            graph.abort()
            graph.close()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_real_v41_symmetric_full_graph_train_eval_cp2():
    """Real BF16 CSA2/mHC/MoE/Engram: fresh packed CP2 inputs survive train/eval/train.

    Requires four Blackwell GPUs. Engram uses four row shards, independently of CP2/EP1;
    the separate DDP/optimizer graph test covers MXFP8 publication and optimizer updates.
    Here DDP supplies real main_grad buffers and the ordinary no-pipeline schedule.
    """
    import traceback
    from functools import partial

    from megatron.core.context_parallel.utils import ContextParallelBatch
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
        finalize_model_grads,
    )
    from megatron.core.full_cuda_graph import (
        FullCudaGraphWrapper,
        StaticBufferLoader,
        get_shared_capture_stream,
    )
    from megatron.core.models.deepseek_v41.config import EngramConfig
    from megatron.core.models.deepseek_v41.engram_hash import EngramLayout
    from megatron.core.models.deepseek_v41.model import DeepSeekV41Model
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
    from megatron.core.process_groups_config import create_row_parallel_groups
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.training.datasets.v41_pipeline import (
        finish_v41_pipeline_inputs,
        prepare_v41_full_graph_inputs,
        prepare_v41_pipeline_inputs,
    )
    from tests.unit_tests.test_utilities import Utils, restore_process_state, snapshot_process_state

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Real symmetric V4.1 graph integration requires Blackwell')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    pytest.importorskip('transformer_engine.pytorch')
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires exactly four GPUs for CP2 and four independent Engram shards')
    process_state = snapshot_process_state()
    Utils.initialize_model_parallel(context_parallel_size=2)
    old_static_buffers = StaticBufferLoader.static_buffers
    StaticBufferLoader.static_buffers = {'training': [], 'validation': []}
    rank, errors, models, wrapped = dist.get_rank(), [], [], []
    graph = None
    caller, compute = torch.cuda.current_stream(), get_shared_capture_stream()
    compute.wait_stream(caller)
    try:
        model_parallel_cuda_manual_seed(123, use_cudagraphable_rng=True, force_reset_rng=True)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pg.engram, pg.engram_dp = create_row_parallel_groups(
            pg.dp_cp, 4, world_group=dist.group.WORLD, name='ENGRAM_FULL_MODEL_GRAPH_TEST'
        )
        pg.parameter_replica_groups = {'engram': pg.engram_dp}
        layout = EngramLayout.from_args(
            SimpleNamespace(
                engram_layer_ids=[0, 1],
                engram_num_embeddings=[0, 0],
                engram_max_ngram_size=2,
                engram_vocab_size=17,
                engram_n_heads=2,
                engram_head_dim=32,
            )
        )
        for backend in ('nccl', 'symmetric'):
            cfg = DeepSeekV41Config(
                num_layers=4,
                hidden_size=128,
                num_attention_heads=64,
                context_parallel_size=2,
                attention_cp_layout='contiguous',
                linear_cp_layout='contiguous',
                params_dtype=torch.bfloat16,
                bf16=True,
                multi_latent_attention=True,
                experimental_attention_variant='dsv4_hybrid',
                dsv4_version='v4.1',
                q_lora_rank=128,
                v_head_dim=512,
                qk_pos_emb_head_dim=64,
                output_projection_groups=8,
                output_projection_lora_rank=16,
                qk_layernorm=True,
                normalization='RMSNorm',
                csa_compress_ratios=[2, 0, 2, 0],
                csa2_kv_source_layers=[0],
                csa2_index_source_layers=[0],
                # The miniature CP2 model has 32 local rows per rank.
                csa_window_size=32,
                dsa_indexer_n_heads=32,
                dsa_indexer_head_dim=128,
                dsa_indexer_topk=8,
                dsa_indexer_rotate_activation=False,
                dsa_kernel_backend='cudnn',
                dsa_indexer_loss_coeff=0.0,
                enable_mhc_connections=True,
                mhc_single_pass=True,
                mhc_num_residual_streams=2,
                use_fused_mhc=True,
                num_moe_experts=2,
                moe_router_topk=1,
                moe_ffn_hidden_size=128,
                moe_shared_expert_intermediate_size=128,
                moe_router_dtype='fp32',
                moe_router_score_function='sqrtsoftplus',
                moe_router_fusion=True,
                moe_router_load_balancing_type='none',
                moe_token_dispatcher_type='alltoall',
                # No token can be dropped, even if every token selects one expert.
                moe_expert_capacity_factor=2.0,
                moe_pad_expert_input_to_capacity=True,
                gated_linear_unit=True,
                activation_func=torch.nn.functional.silu,
                add_bias_linear=False,
                attention_dropout=0,
                hidden_dropout=0,
                gradient_accumulation_fusion=True,
                cuda_graph_impl='full_iteration' if backend == 'symmetric' else 'none',
                cuda_graph_modules=[],
                cuda_graph_warmup_steps=1,
                engram_config=EngramConfig(
                    layer_ids=[0, 1],
                    num_embeddings=[sum(sum(heads) for heads in layer) for layer in layout.primes],
                    max_ngram_size=2,
                    vocab_size=17,
                    n_heads=2,
                    head_dim=32,
                    pad_token_id=2,
                    compressed_vocab_size=128,
                    communication_backend=backend,
                    parallel_size=4,
                    prefetch=True,
                    defer_grad_transfer=True,
                    buffer_budget_mb=32,
                    communication_workspace_mb=1,
                ),
            )
            with torch.cuda.stream(compute):
                model = DeepSeekV41Model(
                    cfg,
                    128,
                    64,
                    pg_collection=pg,
                    token_map=torch.arange(128),
                    share_embeddings_and_output_weights=False,
                    parallel_output=False,
                ).cuda()
                models.append(model)
                if backend == 'symmetric':
                    model.load_state_dict(models[0].state_dict())
                ddp = DistributedDataParallel(
                    cfg,
                    DistributedDataParallelConfig(grad_reduce_in_fp32=True),
                    model,
                    pg_collection=pg,
                )
                cfg.no_sync_func = ddp.no_sync
                cfg.finalize_model_grads_func = finalize_model_grads
                wrapped.append(ddp)

        args = SimpleNamespace(
            context_parallel_size=2,
            seq_length=64,
            micro_batch_size=1,
            sft=True,
            dataloader_inter_document_masking=False,
            sequence_packing_scheduler=None,
        )
        calls = {'training': 0, 'validation': 0}

        def forward_step(iterator, model):
            cp_batch, kwargs = iterator.next_with_model_kwargs()
            batch = cp_batch.get_batch()
            if model is wrapped[1]:
                calls['training' if model.training else 'validation'] += 1
            output = model(
                batch['tokens'],
                batch['position_ids'],
                packed_seq_params=cp_batch.get_packed_seq_params(),
                **kwargs,
            )

            def loss_func(logits):
                losses = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, 128), batch['labels'].reshape(-1), reduction='none'
                )
                loss = (losses * batch['loss_mask'].reshape(-1)).mean()
                return loss, {'logits': logits.detach().clone(), 'loss': loss.detach().clone()}

            return output, loss_func

        load_batch = lambda iterator, vp_stage: next(iterator)
        forward_step.prepare_pipeline_inputs = partial(
            prepare_v41_pipeline_inputs, args=args, get_batch=load_batch
        )
        forward_step.finish_pipeline_inputs = finish_v41_pipeline_inputs
        forward_step.prepare_full_graph_inputs = partial(
            prepare_v41_full_graph_inputs, args=args, get_batch=load_batch
        )
        graph = FullCudaGraphWrapper(
            forward_backward_no_pipelining, cuda_graph_warmup_steps=1, use_single_mempool=True
        )
        graph.reset_cuda_graph()

        def batches(step, count, visit):
            result = []
            for microbatch in range(count):
                # Move the physical boundary across the CP shard boundary at row 32.
                split = 28 if (visit + microbatch) % 2 == 0 else 36
                rows = torch.arange(64, device='cuda')
                tokens = ((rows * 7 + step * 13 + microbatch * 19) % 128).unsqueeze(0)
                positions = torch.where(rows < split, rows, rows - split)
                valid = torch.where(rows < split, rows < split - 3, rows < 61)
                shard = slice(pg.cp.rank() * 32, (pg.cp.rank() + 1) * 32)
                logical = torch.tensor([0, split - 3, 58], device='cuda', dtype=torch.int32)
                padded = torch.tensor([0, split, 64], device='cuda', dtype=torch.int32)
                packed = PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=logical,
                    cu_seqlens_kv=logical,
                    cu_seqlens_q_padded=padded,
                    cu_seqlens_kv_padded=padded,
                    max_seqlen_q=64,
                    max_seqlen_kv=64,
                    total_tokens=64,
                    cp_group=pg.cp,
                )
                result.append(
                    ContextParallelBatch.from_single_layout(
                        'contiguous',
                        {
                            'tokens': tokens[:, shard].contiguous(),
                            'labels': ((tokens[:, shard] + 5) % 128).contiguous(),
                            'position_ids': positions[shard].unsqueeze(0).contiguous(),
                            'loss_mask': valid[shard].float().unsqueeze(0),
                            'cu_seqlens': logical.unsqueeze(0),
                        },
                        packed,
                    )
                )
            return result

        def close(actual, expected, label, *, gradient=False):
            actual, expected = actual.double().flatten(), expected.double().flatten()
            delta = (actual - expected).norm()
            tolerance = 1e-5 if gradient else 1e-6
            if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
                errors.append(f'{label}: nonfinite values')
            elif delta > tolerance:
                relative = delta / expected.norm().clamp_min(tolerance)
                if relative > (0.03 if gradient else 0.01):
                    errors.append(f'{label}: relative L2 {float(relative):.6g}')

        captured, previous_outputs = {}, {}
        visits = {'training': 0, 'validation': 0}
        # Eval between training warmup and capture must not consume captured parameter
        # publication. Then alternate both captured graphs without rebuilding either one.
        for step, forward_only in enumerate((False, True, False, True, False, True, False)):
            stage, count = ('validation', 1) if forward_only else ('training', 2)
            results = []
            for index, ddp in enumerate(wrapped):
                ddp.train(not forward_only)
                compute.wait_stream(caller)
                with torch.cuda.stream(compute), torch.set_grad_enabled(not forward_only):
                    ddp.zero_grad_buffer()
                    kwargs = dict(
                        forward_step_func=forward_step,
                        data_iterator=iter(batches(step, count, visits[stage])),
                        model=[ddp],
                        num_microbatches=count,
                        seq_length=64,
                        micro_batch_size=1,
                        forward_only=forward_only,
                        pg_collection=pg,
                    )
                    records = (
                        forward_backward_no_pipelining(**kwargs) if index == 0 else graph(**kwargs)
                    )
                caller.wait_stream(compute)
                if len(records) != count:
                    errors.append(f'{stage} step={step} branch={index}: {len(records)} records')
                # Snapshots must precede the other graph's use of the shared memory pool.
                results.append(
                    (
                        [record['logits'].detach().cpu().clone() for record in records],
                        {
                            name: parameter.main_grad.detach().cpu().clone()
                            for name, parameter in models[index].named_parameters()
                            if parameter.requires_grad
                        },
                    )
                )
            # A tiny Engram residual can be masked by BF16 tolerance in model logits.
            # Require exact freshness of the captured hash sources as a separate oracle.
            sources, _ = models[1]._engram_graph_inputs[stage]
            if len(sources) != count:
                errors.append(f'{stage} step={step}: wrong graph hash-source count')
            else:
                for source, batch in zip(sources, batches(step, count, visits[stage])):
                    expected = models[0]._engram_batch_hashes(
                        batch.get_batch()['tokens'], batch.get_packed_seq_params()
                    )
                    if not torch.equal(source.cpu(), expected.cpu()):
                        errors.append(f'{stage} step={step}: stale captured hash inputs')
            visits[stage] += 1
            if any(len(result[0]) != count for result in results):
                # Keep collective order identical even when a schedule returns too few results.
                continue
            for microbatch, (expected, actual) in enumerate(zip(results[0][0], results[1][0])):
                close(actual, expected, f'{stage} step={step} microbatch={microbatch} logits')
            for name, expected in results[0][1].items():
                actual = results[1][1][name]
                close(actual, expected, f'{stage} step={step} {name}', gradient=True)
                if forward_only and torch.count_nonzero(actual):
                    errors.append(f'{stage} step={step} wrote {name} main_grad')
            if stage in previous_outputs and torch.equal(previous_outputs[stage], results[1][0][0]):
                errors.append(f'{stage} step={step}: stale logits after changed tokens/prefixes')
            previous_outputs[stage] = results[1][0][0]
            current = FullCudaGraphWrapper.cuda_graph[stage]
            if current is not None:
                if stage in captured and current is not captured[stage]:
                    errors.append(f'{stage} graph was recaptured')
                captured[stage] = current
            if not forward_only:
                table_names = [name for name in results[1][1] if '.engram.embed.tables.' in name]
                if len(table_names) != 2 or not all(
                    torch.count_nonzero(results[1][1][name]) for name in table_names
                ):
                    errors.append(f'step={step}: missing gradients for both real Engram tables')
                # Some indexer parameters legitimately have no gradient with auxiliary
                # loss disabled. Require active gradients in every major model component.
                for component in (
                    '.self_attention.',
                    '.hyper_connection.',
                    '.mlp.',
                    '.engram.wkv.',
                    'embedding.word_embeddings.',
                    'output_layer.',
                ):
                    gradients = {
                        name: gradient
                        for name, gradient in results[1][1].items()
                        if component in name
                    }
                    if not gradients:
                        errors.append(f'step={step}: no parameters match {component}')
                    elif not any(torch.count_nonzero(gradient) for gradient in gradients.values()):
                        errors.append(
                            f'step={step}: no active {component} gradient: {list(gradients)}'
                        )
        if set(captured) != {'training', 'validation'} or calls != {'training': 4, 'validation': 2}:
            errors.append(
                f'expected one capture per stage, got stages={set(captured)}, calls={calls}'
            )
    finally:
        exception = sys.exc_info()
        print(
            f'ENGRAM_GRAPH_CLEANUP rank={rank} case=full_v41_cp2 '
            f'exception_active={exception[0] is not None}',
            file=sys.stderr,
            flush=True,
        )
        if exception[0] is not None:
            traceback.print_exception(*exception)
        try:
            torch.cuda.synchronize()
            if graph is not None:
                # Pytest can retain this frame, including `captured` and `current`,
                # after an assertion fails. Release native graphs before closing
                # NCCL communicators even while those Python references survive.
                for cuda_graph in FullCudaGraphWrapper.cuda_graph.values():
                    if cuda_graph is not None:
                        cuda_graph.reset()
                graph.reset_cuda_graph()
            for model in models:
                if model.engram_runtime is not None:
                    model.engram_runtime.close()
            Utils.destroy_model_parallel()
        finally:
            StaticBufferLoader.static_buffers = old_static_buffers
            restore_process_state(process_state)
    rank_errors = [None] * dist.get_world_size()
    dist.all_gather_object(rank_errors, errors)
    assert not any(rank_errors), rank_errors


@pytest.mark.parametrize(
    'method,num_layers',
    [
        ('uniform', 1),
        ('uniform', 2),
        ('uniform', 4),
        ('uniform', 7),
        ('block', 1),
        ('block', 3),
        ('block', 6),
    ],
)
def test_hybrid_stack_checkpoint_and_pipeline_owner_gradients(setup, method, num_layers):
    cfg, spec, groups = setup
    full = _stack(cfg, spec, groups)
    checkpointed = copy.deepcopy(full)
    checkpointed.config.recompute_granularity = 'full'
    checkpointed.config.recompute_method = method
    checkpointed.config.recompute_num_layers = num_layers
    # Split between Full and its future Reindex/Reuse consumers, including the mHC edge.
    stages = [_stack(cfg, spec, groups, 0, 2), _stack(cfg, spec, groups, 2, 6)]
    for stage, offset in zip(stages, (0, 2)):
        for i, layer in enumerate(stage.layers):
            layer.load_state_dict(full.layers[offset + i].state_dict())
    stages[-1].final_norm.load_state_dict(full.final_norm.state_dict())
    x = torch.randn(8, 2, cfg.hidden_size)
    expected, _ = _run(full, x.clone().requires_grad_(), cfg, groups)
    actual, _ = _run(checkpointed, x.clone().requires_grad_(), checkpointed.config, groups)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for reference, recomputed in zip(full.parameters(), checkpointed.parameters()):
        torch.testing.assert_close(recomputed.grad, reference.grad)
    hidden, context = _run(stages[0], x.clone().requires_grad_(), cfg, groups)
    sent = context.codec.payload(hidden, context.values, 2)
    assert sent.descriptor == context.codec.descriptor(2)
    received = TensorStatePayload(
        tuple(
            t.detach().clone().requires_grad_(f.requires_grad)
            for t, f in zip(sent.tensors, sent.tensor_specs)
        ),
        sent.spec,
    )
    hidden, values = received.restore()
    actual, _ = _run(stages[1], hidden, cfg, groups, values)
    torch.testing.assert_close(actual, expected)
    grads = backward_pipeline_payload(received, actual.square().mean(), None)
    backward_pipeline_payload(None, sent, grads)
    for stage, offset in zip(stages, (0, 2)):
        for i, layer in enumerate(stage.layers):
            for ref, split in zip(full.layers[offset + i].parameters(), layer.parameters()):
                torch.testing.assert_close(split.grad, ref.grad)


@pytest.mark.parametrize('method,num_layers', [('uniform', 4), ('block', 3)])
@pytest.mark.parametrize('defer', [False, True])
def test_engram_lookup_is_not_repeated_by_full_recompute(
    setup, monkeypatch, method, num_layers, defer
):
    from megatron.core.models.deepseek_v41.config import EngramConfig
    from megatron.core.models.deepseek_v41.engram import Engram
    from megatron.core.models.engram.distributed_embedding import EngramRuntime
    from tests.unit_tests.models.test_v41_engram import _hasher

    cfg, spec, groups = setup
    hasher = _hasher()
    cfg.engram_config = EngramConfig([0], list(hasher.layout.num_embeddings), 4, 11, 2, 3, 0, 20)
    full = _stack(cfg, spec, groups)
    full.layers[0].engram = Engram(cfg, hasher.layout, 0, groups)
    checkpointed = copy.deepcopy(full)
    checkpointed.config.recompute_granularity = 'full'
    checkpointed.config.recompute_method = method
    checkpointed.config.recompute_num_layers = num_layers
    runtime = EngramRuntime(1, defer_grad_transfer=defer)
    runtime.attach(checkpointed.layers[0].engram.embed)
    calls = []
    original = runtime.prefetch

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, 'prefetch', tracked)
    tokens = torch.randint(0, 20, (2, 8))
    x = torch.randn(8, 2, cfg.hidden_size)
    expected, _ = _run(
        full, x.clone().requires_grad_(), cfg, groups, {'tokens': tokens}, hasher=hasher
    )
    actual, _ = _run(
        checkpointed,
        x.clone().requires_grad_(),
        checkpointed.config,
        groups,
        {'tokens': tokens},
        hasher=hasher,
    )
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    runtime.finish_deferred_gradients()
    assert calls == [1]
    for ref, param in zip(full.parameters(), checkpointed.parameters()):
        torch.testing.assert_close(param.grad, ref.grad, rtol=2e-5, atol=2e-6)


def _graph_state_codec(
    *, cp_size=1, sharded=True, auxiliary=True, window_only=False, dtype=torch.float64
):
    config = SimpleNamespace(
        num_layers=8,
        hidden_size=2,
        mhc_single_pass=True,
        mhc_num_residual_streams=2,
        csa_compress_ratios=[1, 0, 0 if window_only else 1, 0, 1, 0, 1, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 4, 6],
        csa2_candidate_source_layer=0,
        csa2_candidate_block_size=2,
        csa2_candidate_topk_blocks=2,
        dsa_indexer_topk=2,
        dsa_indexer_head_dim=2,
        dsa_indexer_loss_coeff=0.1 if auxiliary else 0,
        v_head_dim=2,
        params_dtype=dtype,
        dsv41_pipeline_cp_sharding=sharded,
        fp8=None,
    )
    return V41StateCodec(config, BatchShape(4, 1, 4 * cp_size, 1, cp_size))


def _graph_state_region(codec, layer, *, loss=False):
    module = torch.nn.Module()
    module.layer_number = layer + 1
    return attention_region(module, codec, {}, loss)


@pytest.mark.parametrize('cp_size,sharded', [(1, True), (4, True), (4, False)])
def test_reuse_graph_excludes_relays_without_changing_pipeline_schema(cp_size, sharded):
    codec = _graph_state_codec(cp_size=cp_size, sharded=sharded)
    before = codec.descriptor(2)
    region = _graph_state_region(codec, 2)
    expected = {'cu', 'cu_padded', 'global_kv', 'global_indices'}
    assert {field.key for field in region.inputs.fields} == expected
    assert {field.key for field in region.outputs.fields} == expected - {'global_indices'}
    assert codec.descriptor(2) == before
    assert {'indexer_k', 'candidate_ids', 'candidate_counts'} <= {
        field.key for field in before.tensor_specs
    }


@pytest.mark.parametrize('auxiliary', [False, True])
def test_index_source_graph_consumes_keys_and_candidates_even_without_auxiliary_loss(auxiliary):
    codec = _graph_state_codec(auxiliary=auxiliary)
    region = _graph_state_region(codec, 4, loss=auxiliary)
    assert {field.key for field in region.inputs.fields} == {
        'cu',
        'cu_padded',
        'global_kv',
        'indexer_k',
        'candidate_ids',
        'candidate_counts',
    }
    assert ('indexer_loss' in {field.key for field in region.outputs.fields}) == auxiliary


def test_candidate_source_publishes_new_fields_and_final_consumer_retires_them():
    codec = _graph_state_codec()
    source = _graph_state_region(codec, 0, loss=True)
    assert {field.key for field in source.inputs.fields} == {'cu', 'cu_padded'}
    assert {field.key for field in source.outputs.fields} == {
        'cu',
        'cu_padded',
        'global_kv',
        'indexer_k',
        'global_indices',
        'candidate_ids',
        'candidate_counts',
        'indexer_loss',
    }
    final = _graph_state_region(codec, 6, loss=True)
    assert {field.key for field in final.outputs.fields} == {'cu', 'cu_padded', 'indexer_loss'}


class _GraphStateArithmeticAttention(torch.nn.Module):
    """Small differentiable consumers behind the real model boundary and codec.

    This substitutes only attention math; it exercises actual region serialization,
    caller-state preservation, checkpointing and (when available) CUDA graph slots.
    """

    def __init__(self, codec, layer, device):
        super().__init__()
        self.config, self.layer_number = codec.config, layer + 1
        self.gain = torch.nn.Parameter(
            torch.tensor(0.5, dtype=self.config.params_dtype, device=device)
        )
        if layer == 0:
            self.key_gain = torch.nn.Parameter(
                torch.tensor(0.25, dtype=self.config.params_dtype, device=device)
            )

    def _forward_self_attention_output_with_bias(
        self, hidden_states, packed_seq_params, cross_layer_state
    ):
        state, layer = cross_layer_state, self.layer_number - 1
        output = hidden_states * self.gain
        if self.config.csa_compress_ratios[layer]:
            if layer == 0:
                state.global_kv = hidden_states * self.gain
                key_input = (
                    hidden_states.detach() if self.config.dsa_indexer_loss_coeff else hidden_states
                )
                state.indexer_k = key_input * self.key_gain
                ids = hidden_states[:, 0, :].detach().round().to(torch.int32)
                state.candidates = CSA2CandidateBlocks(
                    ids, torch.full_like(ids[:, 0], 2), self.config.csa2_candidate_block_size
                )
            if layer in self.config.csa2_index_source_layers:
                state.global_indices = state.candidates.indices.remainder(4)
                if self.config.dsa_indexer_loss_coeff:
                    state.indexer_loss = (state.indexer_k.square().sum() * 0.1).float()
            output = output + state.global_kv.square() * self.gain
            output = output + state.global_indices.to(output.dtype).sum() * 0.01
        return (output, None), None, hidden_states

    def _group_offload_output_with_bias(self, output, manager, *, forced_released_tensors):
        return output


def _graph_state_flow(
    *, filtered, mode, auxiliary, window_only=False, dtype=torch.float64, device=None
):
    assert mode in ('eager', 'checkpoint', 'te_graph')
    use_graphs = mode == 'te_graph'
    device = device or ('cuda' if use_graphs else 'cpu')
    codec = _graph_state_codec(auxiliary=auxiliary, window_only=window_only, dtype=dtype)
    regions = []
    for layer in (0, 2, 4, 6):
        module = _GraphStateArithmeticAttention(codec, layer, device)
        loss = auxiliary and layer in (0, 4, 6)
        if filtered:
            region = attention_region(module, codec, {}, loss)
        else:
            # Previous boundary contract is the independent full-state reference.
            inputs = tuple(f for f in codec.schema(layer).fields if f.key != 'mhc')
            outputs = tuple(f for f in codec.schema(layer + 1, loss=loss).fields if f.key != 'mhc')
            region = StatefulModule(
                AttentionRegion(module, codec, {}, loss, outputs), inputs, outputs
            )
        regions.append(region)

    def batch(microbatch):
        hidden = (
            torch.arange(8, dtype=codec.config.params_dtype, device=device).reshape(4, 1, 2) / 8
            + microbatch
        ).requires_grad_()
        prefixes = torch.tensor([0, 4], dtype=torch.int32, device=device)
        return hidden, {'cu': prefixes, 'cu_padded': prefixes}

    graphs = []
    try:
        if use_graphs:
            hidden, values = batch(1)
            profiles = []
            for region in regions:
                sample = {
                    key: value.detach().requires_grad_(value.requires_grad)
                    for key, value in values.items()
                }
                profiles.append((region, hidden.detach().requires_grad_(), sample, None))
                hidden, values = region.run(hidden, values)
                values.pop('indexer_loss', None)
            # Capture the same two-live-forward schedule used below, including
            # TE's shared input buffers and backward output-slot normalization.
            graphs = StatefulGraphs.capture_many(
                profiles,
                order=[1, 1, -1, -1],
                num_layers_per_chunk=[4],
                capture_kwargs=dict(num_warmup_iters=2),
            )

        results = []
        # Each step accumulates two microbatches, then clears gradients before slot reuse.
        for iteration in range(2):
            pending, observed, inputs = [], [], []
            for slot in range(2):
                hidden, values = batch(1 + iteration * 2 + slot)
                inputs.append(hidden)
                objectives = []
                for index, region in enumerate(regions):
                    bypassed = {
                        key: values[key]
                        for key in ('indexer_k', 'candidate_ids', 'candidate_counts')
                        if key in values
                    }
                    if use_graphs:
                        hidden, values = graphs[index].run(hidden, values, slot=slot)
                    else:
                        hidden, values = region.run(hidden, values, recompute=mode == 'checkpoint')
                    if filtered and index == 1:
                        assert all(values[key] is tensor for key, tensor in bypassed.items())
                    objective = values.pop('indexer_loss', None)
                    if objective is not None:
                        objectives.append(objective)
                    if index == 1:
                        observed.append(
                            tuple(values[key] for key in ('indexer_k', 'candidate_ids'))
                        )
                assert set(values) == {'cu', 'cu_padded'}
                pending.append(hidden.square().sum() + sum(objectives))
                results.append(hidden.detach().clone())
            assert observed[0][0].data_ptr() != observed[1][0].data_ptr()
            assert observed[0][1].data_ptr() != observed[1][1].data_ptr()
            for loss, tensor in zip(pending, inputs):
                loss.backward()
                # TE may reuse non-parameter input-gradient buffers for the next backward.
                results.append(tensor.grad.detach().clone())
            results.extend(
                None if parameter.grad is None else parameter.grad.detach().clone()
                for region in regions
                for parameter in region.parameters()
            )
            if auxiliary:
                assert regions[0].module.layer.key_gain.grad.abs() > 0
            else:
                assert regions[0].module.layer.key_gain.grad is None
            for region in regions:
                region.zero_grad(set_to_none=True)
        return results
    finally:
        for graph in graphs:
            graph.abort()
            graph.close()


@pytest.mark.parametrize('auxiliary', [False, True])
@pytest.mark.parametrize('window_only', [False, True])
@pytest.mark.parametrize('mode', ['eager', 'checkpoint'])
def test_bypassed_state_preserves_two_microbatch_outputs_and_owner_gradients(
    mode, auxiliary, window_only
):
    reference = _graph_state_flow(
        filtered=False, mode='eager', auxiliary=auxiliary, window_only=window_only
    )
    actual = _graph_state_flow(
        filtered=True, mode=mode, auxiliary=auxiliary, window_only=window_only
    )
    for expected, result in zip(reference, actual):
        if expected is None:
            assert result is None
        else:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TE scheduled capture requires a GPU')
@pytest.mark.parametrize('auxiliary', [False, True])
def test_full_state_survives_scheduled_te_graph_slot_reuse(graph_state_te_rng_tracker, auxiliary):
    """The previous full-state schema is a control under production TE capture."""
    options = dict(auxiliary=auxiliary, dtype=torch.float32, device='cuda')
    reference = _graph_state_flow(filtered=False, mode='eager', **options)
    actual = _graph_state_flow(filtered=False, mode='te_graph', **options)
    for expected, result in zip(reference, actual):
        if expected is None:
            assert result is None
        else:
            torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


@pytest.fixture
def graph_state_te_rng_tracker(monkeypatch):
    """Keep graph-safe TE RNG setup local to the scheduled capture regression."""
    import os

    te_distributed = pytest.importorskip('transformer_engine.pytorch.distributed')
    from megatron.core.extensions.transformer_engine import TECudaRNGStatesTracker
    from megatron.core.tensor_parallel import random as rng

    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    previous = te_distributed.get_all_rng_states()
    tracker = TECudaRNGStatesTracker()
    monkeypatch.setattr(rng, '_CUDA_RNG_STATE_TRACKER', tracker)
    monkeypatch.setattr(rng, '_CUDA_RNG_STATE_TRACKER_INITIALIZED', True)
    try:
        tracker.add(rng._MODEL_PARALLEL_RNG_TRACKER_NAME, 123)
        yield
    finally:
        te_distributed.set_all_rng_states(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TE scheduled capture requires a GPU')
@pytest.mark.parametrize('auxiliary', [False, True])
def test_bypassed_state_survives_scheduled_te_graph_slot_reuse(
    graph_state_te_rng_tracker, auxiliary
):
    """Full-owned K/candidates survive Reuse until later Reindex consumers run."""
    options = dict(auxiliary=auxiliary, dtype=torch.float32, device='cuda')
    reference = _graph_state_flow(filtered=False, mode='eager', **options)
    actual = _graph_state_flow(filtered=True, mode='te_graph', **options)
    for expected, result in zip(reference, actual):
        if expected is None:
            assert result is None
        else:
            torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


class _PipelineCPDescriptorGroup:
    """Host group geometry only; codec execution must not invoke collectives."""

    def __init__(self, size=4):
        self._size = size

    def size(self):
        return self._size

    def rank(self):
        return 0


def _pipeline_cp_sharding_codec(
    *,
    enabled=True,
    cp_size=4,
    max_seqlen=16,
    auxiliary_loss=0.1,
    stage_start=2,
    stage_end=8,
    index_sources=(0, 4, 8),
    group=True,
):
    config = SimpleNamespace(
        num_layers=10,
        hidden_size=16,
        mhc_single_pass=True,
        mhc_num_residual_streams=2,
        csa_compress_ratios=[2, 0, 2, 0, 2, 0, 2, 0, 2, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=list(index_sources),
        csa2_candidate_source_layer=0,
        csa2_candidate_block_size=2,
        csa2_candidate_topk_blocks=3,
        dsa_indexer_topk=4,
        dsa_indexer_head_dim=3,
        dsa_indexer_loss_coeff=auxiliary_loss,
        dsa_kernel_backend='cudnn',
        v_head_dim=5,
        params_dtype=torch.float32,
        dsv41_pipeline_cp_sharding=enabled,
    )
    return V41StateCodec(
        config,
        BatchShape(8, 1, max_seqlen, 1, cp_size),
        _PipelineCPDescriptorGroup(cp_size) if group else None,
        stage_start=stage_start,
        stage_end=stage_end,
    )


def _pipeline_cp_sharding_values(codec, boundary):
    values = {
        field.key: torch.ones(field.shape, dtype=field.dtype, requires_grad=field.differentiable)
        for field in codec.schema(boundary).fields
    }
    for key in ('cu', 'cu_padded'):
        values[key] = torch.tensor([0, codec.shape.max_seqlen], dtype=torch.int32)
    return values


@pytest.mark.parametrize('max_seqlen,full_rows', [(16, 8), (14, 7)])
def test_stage_boundary_schema_matches_sharded_payload_and_graph_input(max_seqlen, full_rows):
    codec = _pipeline_cp_sharding_codec(max_seqlen=max_seqlen)
    for boundary in (2, 8):
        fields = {field.key: field for field in codec.schema(boundary).fields}
        assert fields['global_kv'].shape == (2, 1, 5)
        assert fields['indexer_k'].shape == (2, 1, 3)
        assert fields['candidate_ids'].shape == (8, 3)
        assert fields['candidate_counts'].shape == (8,)
        descriptor = codec.descriptor(boundary)
        assert descriptor.metadata == (8, 1, max_seqlen, 1, 4)
        descriptor_fields = {field.key: field for field in descriptor.tensor_specs[1:]}
        assert descriptor_fields['global_kv'].shape == (2, 1, 5)
        assert descriptor_fields['indexer_k'].shape == (2, 1, 3)
    intermediate = {field.key: field for field in codec.schema(3).fields}
    assert intermediate['global_kv'].shape == (full_rows, 1, 5)
    assert intermediate['indexer_k'].shape == (2, 1, 3)
    incoming = {field.key: field for field in codec.schema(2).fields}
    assert incoming['global_indices'].shape == (8, 4)


def test_indexer_k_stays_sharded_through_pure_forward_chunk():
    codec = _pipeline_cp_sharding_codec(stage_start=2, stage_end=4)
    for boundary in (2, 3, 4):
        fields = {field.key: field for field in codec.schema(boundary).fields}
        assert fields['indexer_k'].shape == (2, 1, 3)
        csa, _, _ = codec.restore(_pipeline_cp_sharding_values(codec, boundary), boundary)
        assert csa.indexer_k.shape == (2, 1, 3)
        assert csa.indexer_k_flat is None


def test_graph_boundaries_keep_full_k_only_between_actual_indexer_consumers():
    codec = _pipeline_cp_sharding_codec(index_sources=(0, 4, 6, 8))
    for boundary, rows in ((2, 2), (4, 2), (5, 8), (6, 8), (7, 2), (8, 2)):
        fields = {field.key: field for field in codec.schema(boundary).fields}
        assert fields['indexer_k'].shape == (rows, 1, 3)


@pytest.mark.parametrize('enabled,cp_size', [(True, 4), (False, 4), (True, 1)])
def test_codec_forwards_existing_tensors_without_communication_or_copy(enabled, cp_size):
    codec = _pipeline_cp_sharding_codec(enabled=enabled, cp_size=cp_size, max_seqlen=8 * cp_size)
    values = _pipeline_cp_sharding_values(codec, 2)
    hidden = torch.ones(8, 1, 32, requires_grad=True)
    payload = codec.payload(hidden, values, 2)
    _, received = payload.restore()
    csa, _, _ = codec.restore(received, 2)
    assert csa.global_kv is values['global_kv']
    assert csa.indexer_k is values['indexer_k']
    assert csa.global_kv_flat is None
    assert csa.indexer_k_flat is None
    if not enabled or cp_size == 1:
        assert csa.global_kv.shape == (4 * cp_size, 1, 5)
    (csa.global_kv.sum() + csa.indexer_k.sum()).backward()
    assert torch.equal(values['global_kv'].grad, torch.ones_like(values['global_kv']))
    assert torch.equal(values['indexer_k'].grad, torch.ones_like(values['indexer_k']))


@pytest.mark.parametrize('group_size', [None, 2])
def test_sharded_runtime_requires_explicit_matching_cp_group(group_size):
    codec = _pipeline_cp_sharding_codec(group=False)
    if group_size is not None:
        codec.cp_group = _PipelineCPDescriptorGroup(group_size)
    # Host-only descriptors do not require live process groups.
    codec.descriptor(2)
    values = _pipeline_cp_sharding_values(codec, 2)
    with pytest.raises(ValueError, match='CP group'):
        codec.payload(torch.ones(8, 1, 32), values, 2)
    with pytest.raises(ValueError, match='CP group'):
        codec.restore(values, 2)


def test_indexer_gradient_eligibility_is_preserved_without_auxiliary_loss():
    codec = _pipeline_cp_sharding_codec(auxiliary_loss=0)
    fields = {field.key: field for field in codec.schema(2).fields}
    assert fields['global_kv'].differentiable
    assert not fields['indexer_k'].differentiable
    assert not fields['global_indices'].differentiable


def _csa_state_config():
    return SimpleNamespace(
        num_layers=80,
        csa_compress_ratios=[1 if i % 2 == 0 else 0 for i in range(80)],
        csa2_kv_source_layers=[0, 16, 28, 40],
        csa2_index_source_layers=[0, 16, 28, 40, 48, 56, 64, 72],
        dsv41_pipeline_cp_sharding=True,
    )


@pytest.fixture(scope='module')
def csa_state_cp_group():
    owns = not dist.is_initialized()
    size = int(os.environ.get('WORLD_SIZE', '1')) if owns else dist.get_world_size()
    if size != 4:
        pytest.skip('Consumer transition tests require four ranks')
    if owns:
        dist.init_process_group('gloo', timeout=timedelta(seconds=60))
    group = dist.new_group(list(range(4)), backend='gloo')
    yield group
    dist.destroy_process_group(group)
    if owns:
        dist.destroy_process_group()


@pytest.mark.parametrize('auxiliary', [False, True])
def test_first_consumer_restores_once_last_consumer_partitions_after_use(
    csa_state_cp_group, auxiliary
):
    full = torch.arange(6, dtype=torch.float64).reshape(3, 1, 2)
    kv = scatter_shared_state(full, csa_state_cp_group).clone().requires_grad_()
    ik = scatter_shared_state(full + 10, csa_state_cp_group).clone().requires_grad_(auxiliary)
    state = CSA2State(
        global_kv=kv,
        indexer_k=ik,
        compressed_layout=SimpleNamespace(capacity=3),
        shared_state_plan=CSA2SharedStatePlan(_csa_state_config(), 4, stage_start=44, stage_end=50),
        shared_state_sharded_fields=frozenset(('global_kv', 'indexer_k')),
    )
    with patch.object(dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor) as ag:
        state.prepare_fused_kv()
        assert state.global_kv_flat is state.indexer_k_flat is None
        losses = []
        for layer in (44, 46, 48):
            state.prepare_shared_tensors(layer, csa_state_cp_group)
            torch.testing.assert_close(state.global_kv, full)
            if layer == 44:
                restored_kv = state.global_kv
            assert state.global_kv is restored_kv
            state.prepare_fused_kv()
            losses.append(state.global_kv.square().sum())
            if layer == 48:
                torch.testing.assert_close(state.indexer_k, full + 10)
                if auxiliary:
                    losses.append(state.indexer_k.square().sum())
            else:
                assert state.indexer_k is ik
                assert state.indexer_k_flat is None
            state.finish_shared_tensors(layer, csa_state_cp_group)
            assert ag.call_count == (2 if layer == 48 else 1)
    assert state.global_kv.shape == state.indexer_k.shape == (1, 1, 2)
    assert state.global_kv_flat is state.indexer_k_flat is None
    assert state.shared_state_sharded_fields == frozenset(('global_kv', 'indexer_k'))
    # The next PP consumer contributes through the outgoing slice as well.
    loss = (csa_state_cp_group.rank() + 1) * sum(losses) + state.global_kv.sum()
    if auxiliary:
        loss = loss + state.indexer_k.sum()
    with patch.object(dist, 'reduce_scatter_tensor', wraps=dist.reduce_scatter_tensor) as rs:
        loss.backward()
        assert rs.call_count == (2 if auxiliary else 1)
    expected_kv = 60 * full + 1
    expected_k = 20 * (full + 10) + 1
    torch.testing.assert_close(kv.grad, scatter_shared_state(expected_kv, csa_state_cp_group))
    if auxiliary:
        torch.testing.assert_close(ik.grad, scatter_shared_state(expected_k, csa_state_cp_group))
    else:
        assert ik.grad is None


@pytest.mark.parametrize('start,end', [(50, 56), (66, 70)])
def test_indexer_key_passes_relay_chunk_without_restoration(csa_state_cp_group, start, end):
    kv = torch.full((1, 1, 2), float(csa_state_cp_group.rank()), requires_grad=True)
    ik = torch.full((1, 1, 2), float(csa_state_cp_group.rank() + 10), requires_grad=True)
    state = CSA2State(
        global_kv=kv,
        indexer_k=ik,
        compressed_layout=SimpleNamespace(capacity=4),
        shared_state_plan=CSA2SharedStatePlan(
            _csa_state_config(), 4, stage_start=start, stage_end=end
        ),
        shared_state_sharded_fields=frozenset(('global_kv', 'indexer_k')),
    )
    with patch.object(dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor) as ag:
        for layer in range(start, end, 2):
            state.prepare_shared_tensors(layer, csa_state_cp_group)
            state.prepare_fused_kv()
            assert state.indexer_k is ik
            assert state.indexer_k_flat is None
            state.finish_shared_tensors(layer, csa_state_cp_group)
        assert ag.call_count == 1  # KV has local attention consumers; K has none.
    state.indexer_k.sum().backward()
    torch.testing.assert_close(ik.grad, torch.ones_like(ik))


class _CSAStateSharedKeyConsumer(torch.nn.Module):
    """Exercise production state serialization around simple differentiable consumers."""

    def __init__(self, codec, layer, outputs, csa_state_cp_group, auxiliary):
        super().__init__()
        self.codec, self.layer, self.outputs = codec, layer, TensorSchema(outputs)
        self.cp_group, self.auxiliary = csa_state_cp_group, auxiliary

    def forward(self, hidden, values):
        prefixes = torch.tensor([0, 3], dtype=torch.int32)
        state, mhc, _ = self.codec.restore(
            dict(values, cu=prefixes, cu_padded=prefixes), self.layer
        )
        state.prepare_shared_tensors(self.layer, self.cp_group)
        state.prepare_fused_kv()
        output = hidden + state.global_kv_flat.square().sum()
        if self.layer == 48 and self.auxiliary:
            output = output + state.indexer_k_flat.square().sum()
        state.finish_shared_tensors(self.layer, self.cp_group)
        values = self.codec.snapshot(state, mhc, values, self.layer + 1, schema=self.outputs)
        return output, values


@pytest.mark.parametrize('auxiliary', [False, True])
def test_mixed_shared_state_schemas_preserve_checkpoint_outputs_and_gradients(
    csa_state_cp_group, auxiliary
):
    cfg = _csa_state_config()
    cfg.hidden_size = cfg.v_head_dim = cfg.dsa_indexer_head_dim = 2
    cfg.mhc_single_pass = False
    cfg.mhc_num_residual_streams = 1
    cfg.params_dtype = torch.float64
    cfg.dsa_indexer_loss_coeff = 0.1 if auxiliary else 0
    cfg.dsa_indexer_topk = 2
    cfg.csa2_candidate_source_layer = None
    codec = V41StateCodec(
        cfg, BatchShape(1, 1, 3, 1, 4), csa_state_cp_group, stage_start=44, stage_end=50
    )

    def shared_fields(schema):
        return tuple(field for field in schema.fields if field.key in ('global_kv', 'indexer_k'))

    regions = []
    for layer in (44, 46, 48):
        module = torch.nn.Module()
        module.layer_number = layer + 1
        declared = attention_region(module, codec, {}, loss=False)
        inputs, outputs = shared_fields(declared.inputs), shared_fields(declared.outputs)
        regions.append(
            StatefulModule(
                _CSAStateSharedKeyConsumer(codec, layer, outputs, csa_state_cp_group, auxiliary),
                inputs,
                outputs,
            )
        )
    # The same tensor contract used by attention CUDA graphs carries full KV only
    # between actual local consumers; K bypasses Reuse regions until Reindex needs it.
    assert [region.inputs.fields[0].shape for region in regions] == [
        (1, 1, 2),
        (3, 1, 2),
        (3, 1, 2),
    ]
    assert [region.outputs.fields[0].shape for region in regions] == [
        (3, 1, 2),
        (3, 1, 2),
        (1, 1, 2),
    ]
    for region in regions[:2]:
        assert tuple(field.key for field in region.inputs.fields) == ('global_kv',)
        assert tuple(field.key for field in region.outputs.fields) == ('global_kv',)
    assert tuple(field.key for field in regions[2].inputs.fields) == ('global_kv', 'indexer_k')
    assert tuple(field.key for field in regions[2].outputs.fields) == ('global_kv', 'indexer_k')
    assert regions[2].inputs.fields[1].shape == (1, 1, 2)
    full = torch.arange(6, dtype=torch.float64).reshape(3, 1, 2)
    results = []
    for recompute in (False, True):
        kv = scatter_shared_state(full, csa_state_cp_group).clone().requires_grad_()
        ik = scatter_shared_state(full + 10, csa_state_cp_group).clone().requires_grad_(auxiliary)
        hidden = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
        output, values = hidden, dict(global_kv=kv, indexer_k=ik)
        for index, region in enumerate(regions):
            output, values = region.run(output, values, recompute=recompute)
            if index < 2:
                assert values['indexer_k'] is ik
        loss = (csa_state_cp_group.rank() + 1) * output.sum() + values['global_kv'].sum()
        if auxiliary:
            loss = loss + values['indexer_k'].sum()
        loss.backward()
        results.append(
            (
                output.detach(),
                values['global_kv'].detach(),
                values['indexer_k'].detach(),
                hidden.grad,
                kv.grad,
                ik.grad,
            )
        )
        torch.testing.assert_close(kv.grad, scatter_shared_state(60 * full + 1, csa_state_cp_group))
        if auxiliary:
            torch.testing.assert_close(
                ik.grad, scatter_shared_state(20 * (full + 10) + 1, csa_state_cp_group)
            )
        else:
            assert ik.grad is None
    for eager, recomputed in zip(*results):
        if eager is None:
            assert recomputed is None
        else:
            torch.testing.assert_close(recomputed, eager, rtol=0, atol=0)


@pytest.fixture(scope='module')
def pipeline_cp_transport_groups():
    """Own only this gate's Gloo groups; preserve a caller's initialized world."""
    owns_world = not dist.is_initialized()
    world_size = int(os.environ.get('WORLD_SIZE', '1')) if owns_world else dist.get_world_size()
    if world_size != 4:
        pytest.skip('Unit protocol gate requires exactly four ranks')
    if owns_world:
        dist.init_process_group('gloo', timeout=timedelta(seconds=60))
    pp = cp = None
    owned_groups = []
    try:
        for members in ([0, 2], [1, 3], [0, 1], [2, 3]):
            group = dist.new_group(members, backend='gloo')
            if dist.get_rank() in members:
                owned_groups.append(group)
                if members[1] - members[0] == 2:
                    pp = group
                else:
                    cp = group
        yield pp, cp
    finally:
        for group in reversed(owned_groups):
            dist.destroy_process_group(group)
        if owns_world:
            dist.destroy_process_group()


def _pipeline_cp_transport_codec(cp, full_rows, auxiliary, pp_rank):
    config = SimpleNamespace(
        num_layers=6,
        hidden_size=16,
        mhc_single_pass=True,
        mhc_num_residual_streams=2,
        csa_compress_ratios=[4, 0, 4, 0, 4, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 4],
        csa2_candidate_source_layer=0,
        csa2_candidate_block_size=2,
        csa2_candidate_topk_blocks=3,
        dsa_indexer_topk=4,
        dsa_indexer_head_dim=3,
        dsa_indexer_loss_coeff=0.1 if auxiliary else 0,
        v_head_dim=5,
        params_dtype=torch.float32,
        dsv41_pipeline_cp_sharding=True,
    )
    return V41StateCodec(
        config,
        BatchShape(8, 1, full_rows * 4, 1, 2),
        cp,
        stage_start=0 if pp_rank == 0 else 2,
        stage_end=2 if pp_rank == 0 else 6,
    )


def _pipeline_cp_transport_local_values(cp_rank, width, microbatch):
    return (
        torch.arange(2 * width, dtype=torch.float32).reshape(2, 1, width)
        + 100 * cp_rank
        + 10 * microbatch
    )


@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('auxiliary', [False, True])
def test_real_typed_pp2_cp2_sharded_relay_matches_source_gradient(
    pipeline_cp_transport_groups, monkeypatch, prepared, auxiliary
):
    pp, cp = pipeline_cp_transport_groups
    # The existing source gather's backward chooses its allocation device through
    # this accessor. Only device selection is adapted; real AG/RS and autograd run.
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: torch.device('cpu'))
    codecs = [_pipeline_cp_transport_codec(cp, rows, auxiliary, pp.rank()) for rows in (4, 3)]
    descriptors = tuple(c.descriptor(2) for c in codecs)
    plans = (
        [
            PipelinePayloadPlan(
                tuple(None if pp.rank() == 0 else d for d in descriptors),
                tuple(d if pp.rank() == 0 else None for d in descriptors),
            )
        ]
        if prepared
        else None
    )
    config = ModelParallelConfig(
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        pipeline_dtype=torch.float32,
        batch_p2p_comm=False,
        deallocate_pipeline_outputs=True,
    )
    transport = TypedP2PCommunicator(
        pp,
        config,
        TensorStatePayload,
        device=torch.device('cpu'),
        payload_plans=plans,
        control_group=pp,
    )
    for microbatch, (rows, c) in enumerate(zip((4, 3), codecs)):
        if pp.rank() == 0:
            kv_leaf = _pipeline_cp_transport_local_values(cp.rank(), 5, microbatch).requires_grad_()
            ik_leaf = _pipeline_cp_transport_local_values(cp.rank(), 3, microbatch).requires_grad_(
                auxiliary
            )
            kv = async_gather_from_sequence_parallel_region(kv_leaf, group=cp).wait()[:rows]
            ik = async_gather_from_sequence_parallel_region(ik_leaf, group=cp).wait()[:rows]
            schema = c.schema(2)
            values = {
                f.key: torch.full(
                    f.shape, cp.rank() + 1, dtype=f.dtype, requires_grad=f.differentiable
                )
                for f in schema.fields
            }
            # CSA2 leaves each stage's final consumer with shards. The common
            # payload only transports these already prepared execution tensors.
            values.update(
                global_kv=scatter_shared_state(kv, cp), indexer_k=scatter_shared_state(ik, cp)
            )
            hidden_leaf = torch.ones(8, 1, 32, requires_grad=True)
            local_consumer = (cp.rank() + 1) * kv.sum()
            if auxiliary:
                local_consumer = local_consumer + 2 * (cp.rank() + 1) * ik.sum()
            hidden = hidden_leaf + local_consumer / hidden_leaf.numel()
            outgoing = c.payload(hidden, values, 2)
            assert outgoing.spec == descriptors[microbatch]
            _, wire = outgoing.restore()
            assert wire['global_kv'] is values['global_kv']
            assert wire['indexer_k'] is values['indexer_k']
            assert wire['global_kv'].shape == (2, 1, 5)
            assert wire['indexer_k'].shape == (2, 1, 3)
            if rows == 3 and cp.rank() == 1:
                assert torch.count_nonzero(wire['global_kv'][1]) == 0
                assert torch.count_nonzero(wire['indexer_k'][1]) == 0
            gradients = transport.send_forward_recv_backward(outgoing, None, False)
            outgoing.release_output()
            backward_pipeline_payload(None, outgoing, gradients)
            # Independent all-reduce + slice reference: sum both local and remote
            # CP consumers once, then select this original producer's owned rows.
            reference = torch.full((4, 1, 5), float(4 * (cp.rank() + 1)))
            reference[rows:] = 0
            dist.all_reduce(reference, group=cp)
            torch.testing.assert_close(kv_leaf.grad, reference[cp.rank() * 2 : (cp.rank() + 1) * 2])
            if auxiliary:
                torch.testing.assert_close(
                    ik_leaf.grad, 2 * reference[cp.rank() * 2 : (cp.rank() + 1) * 2, :, :3]
                )
            else:
                assert ik_leaf.grad is None
            torch.testing.assert_close(hidden_leaf.grad, torch.ones_like(hidden_leaf))
            torch.testing.assert_close(values['mhc'].grad, torch.full_like(values['mhc'], 2.0))
        else:
            incoming = transport.recv_forward(None, False)
            hidden, wire = incoming.restore()
            assert incoming.spec == descriptors[microbatch]
            assert wire['global_kv'].shape == (2, 1, 5)
            # The first actual CSA2 consumer restores its operands. Neither the
            # generic transport nor the model entrance performs a collective.
            restored = dict(wire)
            restored['global_kv'] = gather_shared_state(wire['global_kv'], (rows, 1, 5), cp)
            restored['indexer_k'] = gather_shared_state(wire['indexer_k'], (rows, 1, 3), cp)
            for key, width in (('global_kv', 5), ('indexer_k', 3)):
                expected = torch.cat(
                    [_pipeline_cp_transport_local_values(i, width, microbatch) for i in range(2)]
                )[:rows]
                torch.testing.assert_close(restored[key], expected)
            for key in (
                'global_indices',
                'candidate_ids',
                'candidate_counts',
                'cu',
                'cu_padded',
                'mhc',
            ):
                assert restored[key] is wire[key]
                assert torch.all(restored[key] == cp.rank() + 1)
            loss = (
                hidden.sum()
                + 3 * (cp.rank() + 1) * restored['global_kv'].sum()
                + 2 * restored['mhc'].sum()
            )
            if auxiliary:
                loss = loss + 6 * (cp.rank() + 1) * restored['indexer_k'].sum()
            else:
                assert not restored['indexer_k'].requires_grad
            gradients = backward_pipeline_payload(incoming, loss, None)
            transport.send_backward(gradients, False)
    transport.finish()
    dist.barrier(group=pp)
    dist.barrier(group=cp)
