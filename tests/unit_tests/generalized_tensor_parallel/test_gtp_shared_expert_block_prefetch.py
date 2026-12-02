# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the opt-in shared-expert prefetch chains (``shared_expert_block_prefetch``).

``classify_gtp_remat_chains(shared_expert_block_prefetch=True)`` registers the shared-expert FC1
and FC2 weights of eager MoE layers on one default chain per role. Consuming layer N's FC2 then
issues layer N+1's FC2 gather, a whole MoE layer of runway, where the dense chain has layer N's
FC1 consume issue it, one GEMM of runway. Only the issue points move, so logits and main_grads
must stay bitwise equal to the dense chain, also from the third step on, when the prefetch plans
recorded between the first two fences take over.

Each role's forward gathers alternate between two buffers. If neighbours shared one, the prefetch
would overwrite the weight the previous layer's GEMM still reads; that race only shows
numerically when the timing lines up, so the buffers are checked directly.

Model: embedding -> NUM_LAYERS x [mixer linear, shared-expert fc1 -> gelu -> fc2, every
RECOMPUTE_EVERY-th one recomputed] -> output layer; STEPS optimizer steps of two microbatches.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp_module
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTPEmbeddingWeight,
    GTPShardedParam,
    classify_gtp_remat_chains,
    wait_for_gtp_grad_reduction_on_current_stream,
    wrap_module_params_gtp,
)
from megatron.core.tensor_parallel.layers import linear_with_grad_accumulation_and_async_allreduce
from megatron.core.tensor_parallel.random import CheckpointWithoutOutput
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _make_gtp_linear,
    _requires_multi_gpu,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

HIDDEN = 256
FFN = 512
VOCAB = 1024  # unlike FFN, so the head weights never share a gather buffer with FC1
NUM_LAYERS = 6
RECOMPUTE_EVERY = 3
STEPS = 4  # the plans are built at the second fence and used from the third step on
TOKENS = 64
DTYPE = torch.bfloat16


@pytest.fixture(autouse=True)
def restore_capture_config():
    """Keep classification independent of earlier graph tests."""
    gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")
    yield
    gtp_module.set_cuda_graph_modules(None, cuda_graph_impl="none")


class _Embedding(torch.nn.Module):
    def __init__(self, group):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(VOCAB, HIDDEN, dtype=DTYPE, device="cuda"))
        wrap_module_params_gtp(self, ["weight"], group)
        self.weight._need_weight_prefetch = False  # as VocabParallelEmbedding: on-demand head

    def forward(self, ids):
        return F.embedding(ids, GTPEmbeddingWeight.apply(self.weight))


class _OutputLayer(torch.nn.Module):
    def __init__(self, group):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(VOCAB, HIDDEN, dtype=DTYPE, device="cuda") * HIDDEN**-0.5
        )
        wrap_module_params_gtp(self, ["weight"], group)
        self.gtp_remat_size = group.size()

    def forward(self, x):
        return linear_with_grad_accumulation_and_async_allreduce(
            input=x,
            weight=self.weight,
            bias=None,
            gradient_accumulation_fusion=False,
            allreduce_dgrad=False,
            sequence_parallel=False,
            gtp_remat_size=self.gtp_remat_size,
        )


def _linear(in_f, out_f, group):
    layer = _make_gtp_linear(in_f, out_f, group, DTYPE, fuse_wgrad_accumulation=True)
    with torch.no_grad():
        layer.weight.mul_(0.5)  # keep activations bounded over the stack
    return layer


def _build(group, block_prefetch):
    torch.manual_seed(1234)  # same full weights on every rank and in both configurations
    model = torch.nn.Module()
    model.embedding = _Embedding(group)
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList()
    for _ in range(NUM_LAYERS):
        layer = torch.nn.Module()
        layer.mixer = _linear(HIDDEN, HIDDEN, group)
        layer.mlp = torch.nn.Module()
        layer.mlp.shared_experts = torch.nn.Module()
        layer.mlp.shared_experts.linear_fc1 = _linear(HIDDEN, FFN, group)
        layer.mlp.shared_experts.linear_fc2 = _linear(FFN, HIDDEN, group)
        model.decoder.layers.append(layer)
    model.output_layer = _OutputLayer(group)
    for p in model.parameters():
        if isinstance(p, GTPShardedParam):
            # GTP reduce-scatters wgrad into main_grad, on the local shard shape.
            p.main_grad = torch.zeros(p.shape, dtype=DTYPE, device="cuda")
    classify_gtp_remat_chains(model, shared_expert_block_prefetch=block_prefetch)
    return model


def _shared(layer, h):
    se = layer.mlp.shared_experts
    return se.linear_fc2(F.gelu(se.linear_fc1(h)))


def _fwd_bwd(model, ids):
    h = model.embedding(ids)
    for i, layer in enumerate(model.decoder.layers):
        h = F.gelu(layer.mixer(h))
        if i % RECOMPUTE_EVERY == 0:
            ckpt = CheckpointWithoutOutput()
            y = ckpt.checkpoint(lambda inp, l=layer: _shared(l, inp), h)
            z = F.gelu(y)  # gelu saves y, so discarding y forces the recompute
            ckpt.discard_output_and_register_recompute(z)
        else:
            z = F.gelu(_shared(layer, h))
        h = h + z
    logits = model.output_layer(h)
    logits.float().pow(2).mean().backward()
    return logits.detach().clone()


def _run(group, block_prefetch, events=None):
    """STEPS steps of two microbatches; return the logits, the main_grads and the model."""
    gtp_module._GTP_CACHE = None  # fresh gather buffers for each configuration
    model = _build(group, block_prefetch)
    logits, grads = [], []
    for step in range(STEPS):
        for mb in range(2):
            if events is not None:
                events.append(("microbatch", step, mb))
            torch.manual_seed(100 * step + mb)
            ids = torch.randint(0, VOCAB, (TOKENS,), device="cuda")
            dist.broadcast(ids, src=0)
            logits.append(_fwd_bwd(model, ids))
        # The fence: adds the in-flight reduce-scatters, forgets the gathers, builds the plans.
        wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()
        grads.append([p.main_grad.clone() for p in model.parameters()])
        with torch.no_grad():  # an update every BF16 value notices
            for p in model.parameters():
                p.data.mul_(-0.5).add_(p.main_grad)
                p.main_grad.zero_()
    return logits, grads, model


def _fc(model, i, role):
    return getattr(model.decoder.layers[i].mlp.shared_experts, f"linear_{role}").weight


def _gather_buffer_addr(param):
    """Address of the buffer ``param``'s forward gathers land in (test-only)."""
    slot = gtp_module.get_global_GTP_cache()._slots[param._ag_ticket_fwd]
    return slot.buf.data_ptr()


def _worker_bitwise_and_two_buffers_per_role(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    ref_logits, ref_grads, ref_model = _run(group, block_prefetch=False)
    logits, grads, model = _run(group, block_prefetch=True)

    assert len(logits) == len(ref_logits) == 2 * STEPS and len(grads) == len(ref_grads) == STEPS
    for a, b in zip(logits + sum(grads, []), ref_logits + sum(ref_grads, [])):
        assert torch.equal(a, b), "shared-expert block prefetch changed the logits or main_grads"
    assert all(torch.isfinite(t.float()).all() for t in logits), "non-finite logits"

    # Default: FC1 links to its own layer's FC2 on the dense chain. Opt-in: each role links the
    # same role of the next layer, and the dense chain keeps the mixers and the head.
    for i in range(NUM_LAYERS):
        ref_mixer = ref_model.decoder.layers[i].mixer.weight
        assert _fc(ref_model, i, "fc1").next_w is _fc(ref_model, i, "fc2")
        assert _fc(ref_model, i, "fc1").chain_id == ref_mixer.chain_id
        for role in ("fc1", "fc2"):
            weight = _fc(model, i, role)
            assert weight._gtp_prefetch_chain_name == f"default_shared_expert_{role}"
            nxt = _fc(model, i + 1, role) if i + 1 < NUM_LAYERS else None
            assert weight.next_w is nxt
        mixer = model.decoder.layers[i].mixer.weight
        assert mixer._gtp_prefetch_chain_name == "default_dense"
        assert mixer.next_w is (
            model.decoder.layers[i + 1].mixer.weight
            if i + 1 < NUM_LAYERS
            else model.output_layer.weight
        )
    chain_ids = {_fc(model, 0, "fc1").chain_id, _fc(model, 0, "fc2").chain_id}
    assert len(chain_ids | {model.decoder.layers[0].mixer.weight.chain_id}) == 3
    assert not any(gtp_module._chain_is_grouped(c) for c in chain_ids)

    # A gather a layer ahead must never land in the buffer the previous layer still reads: the
    # forward gathers of each role alternate between exactly two buffers.
    for role in ("fc1", "fc2"):
        addrs = [_gather_buffer_addr(_fc(model, i, role)) for i in range(NUM_LAYERS)]
        assert all(addrs[i] != addrs[i + 1] for i in range(NUM_LAYERS - 1)), (role, addrs)
        assert len(set(addrs)) == 2, f"{role}: want 2 alternating buffers, got {addrs}"


def _record_gathers(events):
    """Patch GTPShardedParam to log forward consumes and async forward gathers into ``events``."""
    consume = GTPShardedParam.all_gather_and_prefetch
    gather = GTPShardedParam._all_gather_weight

    def logging_consume(self, fwd=True, *args, **kwargs):
        if fwd and not gtp_module.in_activation_recompute_phase():
            events.append(("consume", self._debug_name))
        return consume(self, fwd, *args, **kwargs)

    def logging_gather(self, async_op, fwd, *args, **kwargs):
        if async_op and fwd and not gtp_module.in_activation_recompute_phase():
            events.append(("prefetch", self._debug_name))
        return gather(self, async_op, fwd, *args, **kwargs)

    GTPShardedParam.all_gather_and_prefetch = logging_consume
    GTPShardedParam._all_gather_weight = logging_gather
    return consume, gather


def _fc_name(i, role):
    return f"decoder.layers.{i}.mlp.shared_experts.linear_{role}.weight"


def _worker_fc2_gathered_a_layer_ahead(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    for block_prefetch in (False, True):
        events = []
        consume, gather = _record_gathers(events)
        try:
            _run(group, block_prefetch, events=events)
        finally:
            GTPShardedParam.all_gather_and_prefetch = consume
            GTPShardedParam._all_gather_weight = gather
        # The first microbatch after each fence, where nothing is resident. The first step
        # builds the links on demand; the second prefetches over them; the third and fourth
        # follow the plans, whose cold start also prefetches the chain head.
        for step in range(1, STEPS):
            start = events.index(("microbatch", step, 0))
            window = events[start : events.index(("microbatch", step, 1))]
            for i in range(NUM_LAYERS):
                fc1_consumed = window.index(("consume", _fc_name(i, "fc1")))
                prefetch = ("prefetch", _fc_name(i, "fc2"))
                if block_prefetch and i == 0 and step == 1:
                    # No link reaches the chain head, so it is gathered on demand.
                    assert prefetch not in window, step
                    continue
                issued = window.index(prefetch)
                if block_prefetch:
                    # In flight before the layer's shared expert starts.
                    assert issued < fc1_consumed, (step, i)
                else:
                    # Issued by the FC1 consume itself, one GEMM ahead.
                    assert issued > fc1_consumed, (step, i)


class TestGTPSharedExpertBlockPrefetch:
    def test_bitwise_and_two_buffers_per_role(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_bitwise_and_two_buffers_per_role, 4)

    def test_fc2_gathered_a_layer_ahead(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_fc2_gathered_a_layer_ahead, 4)


def _weight(group):
    weight = GTPShardedParam(torch.zeros(4, device="cuda"))
    weight.group = group
    return weight


@pytest.mark.parametrize(
    "impl,scope,overlap,eager",
    [
        ("none", [], False, True),
        ("local", ["attn"], False, True),
        ("local", ["moe"], False, False),
        ("local", ["moe"], True, True),  # an overlapped shared expert is never captured
        ("full_iteration", [], False, False),
    ],
)
@pytest.mark.parametrize("block_prefetch", [False, True])
def test_only_eager_shared_experts_get_their_own_chains(
    impl, scope, overlap, eager, block_prefetch
):
    group = object()
    names = ("mixer.in_proj", "mlp.shared_experts.linear_fc1", "mlp.shared_experts.linear_fc2")
    weights = {
        f"module.decoder.layers.{i}.{name}.weight": _weight(group)
        for i in range(2)
        for name in names
    }
    model = SimpleNamespace(named_parameters=lambda: iter(weights.items()))
    classify_gtp_remat_chains(
        model,
        cuda_graph_impl=impl,
        cuda_graph_modules=scope,
        moe_shared_expert_overlap=overlap,
        shared_expert_block_prefetch=block_prefetch,
    )
    for name, weight in weights.items():
        expected = "default_dense"
        if block_prefetch and eager and ".shared_experts." in name:
            expected = "default_shared_expert_" + name.split(".linear_")[1].split(".")[0]
        assert weight._gtp_prefetch_chain_name == expected, name
    # Both layers' weights of one role always share a chain.
    for name in names:
        layer0, layer1 = (weights[f"module.decoder.layers.{i}.{name}.weight"] for i in range(2))
        assert layer0.chain_id == layer1.chain_id


@pytest.mark.parametrize("passed", [None, False, True])
def test_unset_option_follows_each_chunks_config(passed):
    """Without the keyword, as from an integrator that forwards only the CUDA-graph settings, each
    model chunk's own config decides; a chunk without a config keeps the dense chain. The keyword,
    when passed, decides for every chunk."""
    group = object()
    config_flags = (True, False, None)  # None: the chunk has no config
    chunks = []
    for flag in config_flags:
        weights = {
            f"decoder.layers.0.mlp.shared_experts.linear_{role}.weight": _weight(group)
            for role in ("fc1", "fc2")
        }
        chunk = SimpleNamespace(named_parameters=lambda w=weights: iter(w.items()))
        if flag is not None:
            chunk.config = SimpleNamespace(gtp_shared_expert_block_prefetch=flag)
        chunks.append((chunk, weights))
    classify_gtp_remat_chains([c for c, _ in chunks], shared_expert_block_prefetch=passed)
    for (_, weights), flag in zip(chunks, config_flags):
        own_chains = bool(flag) if passed is None else passed
        prefix = "default_shared_expert_" if own_chains else "default_dense"
        for name, weight in weights.items():
            assert weight._gtp_prefetch_chain_name.startswith(prefix), (passed, flag, name)
