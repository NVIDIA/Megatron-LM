# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Exact canonical GDP mixer parity through real Megatron execution paths."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_product import (
    GatedDeltaProductMixer,
    GatedDeltaProductMixerSubmodules,
)
from megatron.core.tensor_parallel.inference_layers import (
    InferenceLayerNormColumnParallelLinear,
    InferenceRowParallelLinear,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import HAVE_FA4
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tuning import policy as tuning_policy
from tests.unit_tests.test_utilities import Utils


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (
        (a.float() - b.float()).abs().max().item()
    )


@pytest.fixture(params=[(1, 32), (3, 16), (3, 32)])
def canonical_mixer(request, monkeypatch):
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    enable_batch_invariant_mode(backend="te_native")
    yield _make_canonical_mixer(*request.param)
    disable_batch_invariant_mode()
    Utils.destroy_model_parallel()


def _make_canonical_mixer(
    num_householder,
    block_size,
    *,
    tp_size=1,
    sequence_parallel=False,
    submodules=None,
    num_heads=4,
    num_groups=4,
):
    cfg = TransformerConfig(
        num_layers=1,
        tensor_model_parallel_size=tp_size,
        sequence_parallel=sequence_parallel,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=128,
        normalization="RMSNorm",
        bf16=True,
        params_dtype=torch.bfloat16,
        mamba_num_heads=num_heads,
        mamba_num_groups=num_groups,
        mamba_head_dim=16,
        mamba_state_dim=32,
        gdp_num_householder=num_householder,
        gdp_batch_invariant_block_size=block_size,
        is_hybrid_model=True,
        batch_invariant_mode=True,
        batch_invariant_backend="te_native",
        attention_backend=AttnBackend.flash,
        # Hopper can also use FA4, and the test image may not include FA3.
        flash_attention_version=4 if HAVE_FA4 else 3,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    pg = ProcessGroupCollection(
        tp=parallel_state.get_tensor_model_parallel_group(),
        cp=parallel_state.get_context_parallel_group(),
    )
    # Batch-invariant GDN is this mixer with one update (gdp_num_householder=1), built
    # from the 'M' layer of gated_delta_product_stack_spec or its inference variant.
    # The separate GatedDeltaNet layer ('G') keeps its FLA kernels and rejects this mode.
    mixer = (
        GatedDeltaProductMixer(
            cfg,
            submodules
            or GatedDeltaProductMixerSubmodules(
                in_proj=InferenceLayerNormColumnParallelLinear, out_proj=InferenceRowParallelLinear
            ),
            64,
            layer_number=1,
            pg_collection=pg,
        )
        .cuda()
        .bfloat16()
    )
    return mixer


def test_training_static_decode(canonical_mixer):
    mixer = canonical_mixer
    x = torch.randn(23, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mixer.train()
    expected = mixer(x)[0]
    expected.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in mixer.parameters())
    mixer.eval()
    context = StaticInferenceContext(max_batch_size=2, max_sequence_length=128)
    with torch.no_grad():
        # A two-token prompt also exercises left-padding the width-four conv cache.
        parts = [mixer(x[:2].detach(), inference_context=context)[0]]
        context.sequence_len_offset = 2
        for token in range(2, 23):
            parts.append(mixer(x[token : token + 1].detach(), inference_context=context)[0])
            context.sequence_len_offset += 1
        exact(expected, torch.cat(parts))
        isolated = StaticInferenceContext(max_batch_size=1, max_sequence_length=128)
        isolated_input = x[:, 1:2].detach()
        assert not isolated_input.is_contiguous()
        alone = mixer(isolated_input, inference_context=isolated)[0]
        exact(expected[:, 1:2], alone)


def test_one_token_static_prefill(monkeypatch):
    """A one-token projection slice needs compact strides for the channel-last convolution."""
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    enable_batch_invariant_mode(backend="te_native")
    try:
        # One head and group, key width 32, value width 16 and one update: the input
        # projection row is 98 elements wide, which is not a multiple of eight.
        mixer = _make_canonical_mixer(1, 16, num_heads=1, num_groups=1)
        x = torch.randn(2, 1, 64, device="cuda", dtype=torch.bfloat16)
        mixer.train()
        first = x[:1].clone().requires_grad_()
        mixer(first)[0].float().sum().backward()
        assert torch.isfinite(first.grad).all()
        with torch.no_grad():
            expected = mixer(x)[0]
        mixer.eval()
        context = StaticInferenceContext(max_batch_size=1, max_sequence_length=8)
        with torch.no_grad():
            parts = [mixer(x[:1], inference_context=context)[0]]
            context.sequence_len_offset = 1
            parts.append(mixer(x[1:], inference_context=context)[0])
        exact(expected, torch.cat(parts))
    finally:
        disable_batch_invariant_mode()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "layout", ["shared_offsets", "copied_offsets", "trailing_padding", "gaps", "uneven"]
)
def test_packed_training_workspace_bound(canonical_mixer, monkeypatch, layout):
    """Padding metadata must not expand every sequence to the whole pack length."""
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.ops.gdp import batch_invariant_mixer

    mixer = canonical_mixer.train()
    if layout == "uneven":
        logical = torch.tensor([0, 8, 16, 24, 152], device="cuda", dtype=torch.int32)
        physical = logical
        total, logical_max, physical_max = 152, 128, 128
    elif layout == "trailing_padding":
        logical = torch.tensor([0, 16, 32], device="cuda", dtype=torch.int32)
        physical = logical
        total, logical_max, physical_max = 128, 16, 96
    elif layout == "gaps":
        logical = torch.tensor([0, 5, 23], device="cuda", dtype=torch.int32)
        physical = torch.tensor([0, 8, 32], device="cuda", dtype=torch.int32)
        total, logical_max, physical_max = 32, 18, 24
    else:
        logical = torch.arange(9, device="cuda", dtype=torch.int32) * 16
        physical = logical if layout == "shared_offsets" else logical.clone()
        total, logical_max, physical_max = 128, 16, 16
    x = torch.randn(total, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=physical,
        cu_seqlens_kv_padded=physical,
        max_seqlen_q=logical_max,
        max_seqlen_kv=logical_max,
    )
    reference_input = x.detach().clone().requires_grad_()
    bounds = physical.tolist()
    if bounds[-1] < total:
        bounds.append(total)
    expected = torch.cat(
        [mixer(reference_input[start:end])[0] for start, end in zip(bounds, bounds[1:])]
    )
    original_train = batch_invariant_mixer.train
    shapes = []

    def record_workspace(*xs, **kwargs):
        shapes.append(xs[0].shape)
        return original_train(*xs, **kwargs)

    monkeypatch.setattr(batch_invariant_mixer, "train", record_workspace)
    actual = mixer(x, packed_seq_params=params)[0]
    assert shapes and max(shape[1] for shape in shapes) == physical_max
    assert sum(shape[0] * shape[1] for shape in shapes) < 2 * total
    plan = params._gdp_packed_plan
    assert batch_invariant_mixer._packed_plan(params, total) is plan
    exact(actual, expected)
    upstream = torch.randn_like(actual)
    actual_gradient = torch.autograd.grad(actual, x, upstream)[0]
    expected_gradient = torch.autograd.grad(expected, reference_input, upstream)[0]
    exact(actual_gradient, expected_gradient)


def test_packed_training_and_serving(canonical_mixer):
    from types import SimpleNamespace

    from megatron.core.packed_seq_params import PackedSeqParams

    mixer = canonical_mixer
    x = torch.randn(23, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 5, 23], device="cuda", dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=18,
        max_seqlen_kv=18,
        total_tokens=23,
    )
    mixer.train()
    expected = mixer(x, packed_seq_params=params)[0]
    expected.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    with torch.no_grad():
        separate = torch.cat([mixer(x[:5].detach())[0], mixer(x[5:].detach())[0]])
        exact(expected, separate)
        mixer.eval()
        conv, state = mixer.allocate_inference_cache(3, 128)
        slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
        context = SimpleNamespace(
            mamba_slot_allocator=None,
            mamba_metadata=SimpleNamespace(
                cu_seqlens=cu,
                batch_indices_prefill=slots,
                intermediate_ssm_out=None,
                conv_seq_idx=params.seq_idx[0],
                conv_seq_start=cu[params.seq_idx[0].long()],
            ),
        )
        projected = mixer.in_proj(x.detach())[0]
        actual = mixer.out_proj(mixer.ssm_prefill(projected, conv, state, context))[0]
        exact(expected, actual)
        next_x = torch.randn(1, 2, 64, device="cuda", dtype=torch.bfloat16)
        next_projected = mixer.in_proj(next_x)[0].transpose(0, 1)
        decoded = mixer.out_proj(
            mixer.ssm_decode(next_projected, conv, state, batch_indices=slots).transpose(0, 1)
        )[0]
        separate_next = torch.cat(
            [
                mixer(torch.cat([x[:5].detach(), next_x[:, :1]]))[0][-1:],
                mixer(torch.cat([x[5:].detach(), next_x[:, 1:]]))[0][-1:],
            ],
            1,
        )
        exact(decoded, separate_next)


def test_packed_training_local_graph(canonical_mixer, monkeypatch):
    from dataclasses import replace

    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.ops.gdp import batch_invariant as gdp
    from megatron.core.tensor_parallel.random import initialize_rng_tracker
    from megatron.core.transformer.cuda_graphs import (
        CudaGraphManager,
        create_cudagraphs,
        delete_cuda_graphs,
    )

    # Exercise block checkpointing inside both the forward and backward graphs.
    monkeypatch.setattr(gdp, "_BOUNDARY_TAPE_BYTES", 1)
    mixer = canonical_mixer.train().requires_grad_(False)
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    model_parallel_cuda_manual_seed(123)
    config = replace(mixer.config, cuda_graph_impl="local", inference_cuda_graph_scope=None)
    CudaGraphManager(config, base_module=mixer, function_name="forward", num_warmup_steps=0)
    cu_options = dict(device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 5, 74], **cu_options)
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, max_seqlen_q=69)
    x = torch.randn(74, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    try:
        mixer(x, packed_seq_params=params)[0].backward(dy)
        create_cudagraphs()
        replay_x = torch.randn_like(x, requires_grad=True)
        # Equal offsets in a different input buffer, as in the next microbatch.
        replay_params = replace(params, cu_seqlens_q=cu.clone())
        expected = mixer.forward(replay_x, packed_seq_params=replay_params, eager=True)[0]
        (expected_grad,) = torch.autograd.grad(expected, replay_x, dy)
        actual = mixer(replay_x, packed_seq_params=replay_params)[0]
        actual.backward(dy)
        exact(actual, expected)
        exact(replay_x.grad, expected_grad)
        # Same shapes and maximum length, but swapped lengths: reject before launch.
        swapped = replace(params, cu_seqlens_q=torch.tensor([0, 69, 74], **cu_options))
        with pytest.raises(AssertionError, match="Packed GDP sequence offsets"):
            mixer(replay_x.detach().requires_grad_(), packed_seq_params=swapped)
        torch.cuda.synchronize()
        # The device is still usable, and the captured layout still replays.
        again = mixer(replay_x, packed_seq_params=replace(params, cu_seqlens_q=cu.clone()))[0]
        exact(again, expected)
        again.backward(dy)
        torch.cuda.synchronize()
    finally:
        delete_cuda_graphs()


def build_hybrid(canonical_mixer, pattern):
    from dataclasses import replace

    from megatron.core.inference.utils import InferenceMode
    from megatron.core.models.hybrid.hybrid_layer_specs import (
        gated_delta_product_inference_stack_spec,
    )
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    cfg = replace(
        canonical_mixer.config,
        num_layers=3,
        hidden_size=128,
        num_attention_heads=2,
        kv_channels=64,
        num_query_groups=2,
        ffn_hidden_size=256,
    )
    return HybridModel(
        config=cfg,
        hybrid_stack_spec=gated_delta_product_inference_stack_spec,
        vocab_size=128,
        max_sequence_length=128,
        hybrid_layer_pattern=pattern,
        logit_dtype=torch.float32,
    ).cuda()


@pytest.mark.parametrize("pattern", ["M-M", "M*-"])
def test_hybrid_logits_and_raw_logprobs(canonical_mixer, pattern):
    from megatron.core.inference.utils import InferenceMode

    model = build_hybrid(canonical_mixer, pattern)
    tokens = torch.randint(0, 128, (2, 23), device="cuda")
    positions = torch.arange(23, device="cuda").expand(2, -1)
    model.train()
    expected = model(tokens, positions, None, runtime_gather_output=True)
    expected.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    context = StaticInferenceContext(max_batch_size=2, max_sequence_length=128)
    with torch.inference_mode(), InferenceMode.active():
        parts = [
            model(
                tokens[:, :5],
                positions[:, :5],
                None,
                inference_context=context,
                runtime_gather_output=True,
            )
        ]
        context.sequence_len_offset = 5
        for token in range(5, 23):
            parts.append(
                model(
                    tokens[:, token : token + 1],
                    positions[:, token : token + 1],
                    None,
                    inference_context=context,
                    runtime_gather_output=True,
                )
            )
            context.sequence_len_offset += 1
        actual = torch.cat(parts, 1)
        # Static prefill exposes its final token, followed by every decoded token.
        exact(actual, expected[:, 4:])
        lp = torch.log_softmax(actual.float(), -1).gather(-1, tokens[:, 4:, None]).squeeze(-1)
        reference = (
            torch.log_softmax(expected[:, 4:].float(), -1)
            .gather(-1, tokens[:, 4:, None])
            .squeeze(-1)
        )
        assert torch.isfinite(lp).all()
        print(
            f"GDP_LOGPROB_PARITY pattern={pattern} "
            f"updates={model.config.gdp_num_householder} "
            f"block_size={model.config.gdp_batch_invariant_block_size} "
            f"max_abs_diff={(lp - reference).abs().max().item()} "
            f"mismatched={(lp != reference).sum().item()}",
            flush=True,
        )
        exact(lp, reference)


def test_hybrid_dynamic_packed_prefill_and_graph(canonical_mixer):
    # The engine requires an attention layer to allocate its paged KV cache.
    pattern = "M*-"
    from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
    from megatron.core.inference.contexts import DynamicInferenceContext
    from megatron.core.inference.inference_request import DynamicInferenceRequest
    from megatron.core.inference.sampling_params import SamplingParams
    from megatron.core.inference.utils import InferenceMode

    model = build_hybrid(canonical_mixer, pattern)
    prompts = [torch.randint(0, 128, (1, t), device="cuda") for t in (5, 19)]
    continuations = torch.randint(0, 128, (2, 18), device="cuda")
    model.train()
    with torch.no_grad():
        complete = [torch.cat([p, continuations[i : i + 1]], 1) for i, p in enumerate(prompts)]
        complete_logits = [
            model(
                p, torch.arange(p.shape[1], device="cuda")[None], None, runtime_gather_output=True
            )
            for p in complete
        ]
        expected = torch.cat(
            [
                model(
                    p,
                    torch.arange(p.shape[1], device="cuda")[None],
                    None,
                    runtime_gather_output=True,
                )
                for p in prompts
            ],
            1,
        )
    model.eval()
    ctx = DynamicInferenceContext(
        model_config=model.config,
        inference_config=InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=256,
            materialize_only_last_token_logits=False,
            mamba_inference_state_config=MambaInferenceStateConfig.from_model(model),
            num_cuda_graphs=0,
            use_cuda_graphs_for_non_decode_steps=False,
            max_requests=4,
            max_tokens=128,
            enable_prefix_caching=False,
        ),
    )
    for i, prompt in enumerate(prompts):
        ctx.add_request(
            DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=prompt[0].cpu(),
                sampling_params=SamplingParams(num_tokens_to_generate=32, termination_id=-1),
            )
        )
    ctx.initialize_attention_state()
    ids, positions = ctx.current_input_and_position_ids()
    initial = (ctx.mamba_conv_states.clone(), ctx.mamba_ssm_states.clone())

    def restore():
        ctx.mamba_conv_states.copy_(initial[0])
        ctx.mamba_ssm_states.copy_(initial[1])

    def forward():
        return model(ids, positions, None, inference_context=ctx, runtime_gather_output=True)

    with torch.inference_mode(), InferenceMode.active():
        actual = forward()
        exact(actual[:, :24], expected)
        restore()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = forward()
        restore()
        graph.replay()
        torch.cuda.synchronize()
        exact(replayed[:, :24], expected)
        exact(
            torch.log_softmax(replayed[:, :24].float(), -1), torch.log_softmax(expected.float(), -1)
        )
        # Exercise the real scheduler transition, paged KV cache, and GDP slots
        # across unequal sequence positions and several internal block boundaries.
        for step in range(continuations.shape[1]):
            ctx.update_requests(
                active_requests_mask=torch.ones(2, dtype=torch.int32),
                new_tokens=continuations[:, step],
            )
            ctx.initialize_attention_state()
            ids, positions = ctx.current_input_and_position_ids()
            decoded = forward()[:, :2]
            reference = torch.cat(
                [
                    logits[:, p.shape[1] + step : p.shape[1] + step + 1]
                    for p, logits in zip(prompts, complete_logits)
                ],
                1,
            )
            exact(decoded, reference)
            exact(torch.log_softmax(decoded.float(), -1), torch.log_softmax(reference.float(), -1))


def test_dynamic_state_config_rejects_mixed_block_sizes(canonical_mixer):
    """One allocator serves every recurrent layer, so their cache layouts must agree."""
    from dataclasses import replace

    from megatron.core.inference.config import MambaInferenceStateConfig

    model = build_hybrid(canonical_mixer, "M*M")
    second = model.decoder.layers[2].mixer
    other = 48 - second.config.gdp_batch_invariant_block_size
    second.config = replace(second.config, gdp_batch_invariant_block_size=other)
    with pytest.raises(ValueError, match="must share one inference state shape"):
        MambaInferenceStateConfig.from_model(model)


@pytest.mark.parametrize(
    "tp_size, num_householder, block_size, layout",
    [(2, 1, 32, "dense"), (2, 3, 16, "packed"), (4, 3, 32, "padded")],
)
def test_sequence_parallel_training(monkeypatch, tp_size, num_householder, block_size, layout):
    """SP preserves the complete recurrence and packed boundaries after its input all-gather."""
    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.packed_seq_params import PackedSeqParams

    if Utils.world_size < tp_size:
        pytest.skip(f"requires at least {tp_size} GPUs")
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp_size)
    model_parallel_cuda_manual_seed(123)
    enable_batch_invariant_mode(backend="te_native")
    try:
        submodules = GatedDeltaProductMixerSubmodules(
            in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
        )
        baseline = _make_canonical_mixer(
            num_householder, block_size, tp_size=tp_size, submodules=submodules
        )
        sharded = _make_canonical_mixer(
            num_householder,
            block_size,
            tp_size=tp_size,
            sequence_parallel=True,
            submodules=submodules,
        )
        sharded.load_state_dict(baseline.state_dict())
        baseline.train()
        sharded.train()
        torch.manual_seed(456)
        x = torch.randn(128, 2 if layout == "dense" else 1, 64, device="cuda", dtype=torch.bfloat16)
        upstream = torch.randn_like(x)
        rank = torch.distributed.get_rank(sharded.pg_collection.tp)
        local = slice(rank * (128 // tp_size), (rank + 1) * (128 // tp_size))
        reference_input = x.detach().requires_grad_()
        local_input = x[local].clone().requires_grad_()
        params = None
        if layout != "dense":
            cu = torch.tensor([0, 19, 73, 109], dtype=torch.int32, device="cuda")
            padded = (
                torch.tensor([0, 32, 96, 120], dtype=torch.int32, device="cuda")
                if layout == "padded"
                else None
            )
            params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                cu_seqlens_q_padded=padded,
                cu_seqlens_kv_padded=padded,
                max_seqlen_q=54,
                max_seqlen_kv=54,
            )
        core_inputs = []

        def record_core(_module, args):
            core_inputs.append(args[0].detach().clone())

        core_hook = baseline.out_proj.register_forward_pre_hook(record_core)
        expected = baseline(reference_input, packed_seq_params=params)[0]
        actual = sharded(local_input, packed_seq_params=params)[0]
        exact(actual, expected[local])
        expected.backward(upstream)
        actual.backward(upstream[local].contiguous())
        # Replicated normalization parameters have rank-local token gradients
        # under SP. Training's gradient finalizer sums them over the TP group.
        for parameter in sharded.parameters():
            if getattr(parameter, "sequence_parallel", False) and parameter.grad is not None:
                torch.distributed.all_reduce(parameter.grad, group=sharded.pg_collection.tp)
        torch.testing.assert_close(
            local_input.grad, reference_input.grad[local], rtol=0.03, atol=0.002
        )
        for (name, ref), (actual_name, parameter) in zip(
            baseline.named_parameters(), sharded.named_parameters()
        ):
            assert name == actual_name
            assert (ref.grad is None) == (parameter.grad is None), name
            if ref.grad is not None:
                torch.testing.assert_close(
                    parameter.grad, ref.grad, rtol=0.03, atol=0.002, msg=name
                )
        # Serving uses the same TP shards without SP. Check the dense request
        # (or first packed request) through prefill followed by one cached decode.
        baseline.eval()
        length = 128 if layout == "dense" else 19
        context = StaticInferenceContext(max_batch_size=x.shape[1], max_sequence_length=128)
        with torch.no_grad():
            prefill = baseline(x[: length - 1], inference_context=context)[0]
            context.sequence_len_offset = length - 1
            decoded = baseline(x[length - 1 : length], inference_context=context)[0]
            exact(torch.cat(core_inputs[1:]), core_inputs[0][:length])
            # TP>=3 needs ordered output reductions for cross-batch bitwise
            # parity: stock NCCL sums can change order with message size. The
            # recurrence itself must remain exact at every tested TP size.
            if tp_size == 2:
                exact(torch.cat([prefill, decoded]), expected[:length])
        core_hook.remove()
    finally:
        disable_batch_invariant_mode()
        Utils.destroy_model_parallel()


def test_qk_l2_norm_is_row_count_invariant_and_matches_fla_formula():
    from megatron.core.ssm.ops.gdp.batch_invariant_mixer import _l2_norm

    torch.manual_seed(0)
    d = 128
    # More rows than FLA's 65,536-row autotune bucket, so a row-count-keyed config would change.
    big = torch.randn(70_000, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    small = big.detach()[:3].clone().requires_grad_()
    dy = torch.randn(70_000, d, device="cuda", dtype=torch.bfloat16)
    y_big, y_small = _l2_norm(big), _l2_norm(small)
    exact(y_big[:3], y_small)
    (dx_big,) = torch.autograd.grad(y_big, big, dy)
    (dx_small,) = torch.autograd.grad(y_small, small, dy[:3])
    exact(dx_big[:3], dx_small)
    # Repeated calls are bitwise identical (no timing-selected configuration).
    exact(_l2_norm(big.detach()), _l2_norm(big.detach()))
    # FLA's formula: y = x / sqrt(sum x^2 + eps) in FP32, gradient from the rounded output.
    x = big.detach().float()
    ref = (x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    torch.testing.assert_close(y_big, ref, rtol=0, atol=2**-8)
    y = y_big.detach().float()
    rstd = 1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    ref_dx = (dy.float() * rstd - (dy.float() * y).sum(-1, keepdim=True) * y * rstd).to(
        torch.bfloat16
    )
    torch.testing.assert_close(dx_big, ref_dx, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "cp_size, tp_size, block_size, num_groups, layout",
    [(4, 1, 16, 8, "sbhd"), (4, 1, 32, 2, "thd"), (2, 2, 16, 4, "thd")],
)
def test_context_parallel_training(monkeypatch, cp_size, tp_size, block_size, num_groups, layout):
    """Headwise CP matches CP=1 forward bitwise and agrees on gradients for sbhd and thd."""
    import transformer_engine  # noqa: F401
    import transformer_engine_torch as tex

    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.packed_seq_params import PackedSeqParams

    if Utils.world_size < cp_size * tp_size:
        pytest.skip(f"requires at least {cp_size * tp_size} GPUs")
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)

    seq_len = 256
    batch_size = 2 if layout == "sbhd" else 1
    packed_lengths = [96, 40, 64, 56]
    params = None

    def _cp_index(rank):
        if layout == "thd":
            return tex.thd_get_partitioned_indices(
                params.cu_seqlens_q_padded, seq_len, cp_size, rank
            ).long()
        chunk = seq_len // (2 * cp_size)
        return torch.cat(
            [
                torch.arange(rank * chunk, (rank + 1) * chunk, device="cuda"),
                torch.arange(
                    (2 * cp_size - 1 - rank) * chunk, (2 * cp_size - rank) * chunk, device="cuda"
                ),
            ]
        )

    def _gather_sp(tensor, tp_group):
        if tp_group.size() == 1:
            return tensor
        chunks = [torch.empty_like(tensor) for _ in range(tp_group.size())]
        torch.distributed.all_gather(chunks, tensor.contiguous(), group=tp_group)
        return torch.cat(chunks, dim=0)

    def _gather_cp(shard, full_like, cp_group):
        shards = [torch.empty_like(shard) for _ in range(cp_group.size())]
        torch.distributed.all_gather(shards, shard.contiguous(), group=cp_group)
        out = torch.empty_like(full_like)
        for r, rank_shard in enumerate(shards):
            out.index_copy_(0, _cp_index(r), rank_shard)
        return out

    def _is_tp_sharded(param):
        return getattr(param, "tensor_model_parallel", False) or not getattr(
            param, "allreduce", True
        )

    def _make_mixer(cp):
        cfg = TransformerConfig(
            num_layers=1,
            tensor_model_parallel_size=tp_size,
            sequence_parallel=tp_size > 1,
            context_parallel_size=cp,
            cp_comm_type="all_gather" if cp > 1 else None,
            hidden_size=64,
            num_attention_heads=4,
            ffn_hidden_size=128,
            normalization="RMSNorm",
            bf16=True,
            params_dtype=torch.bfloat16,
            mamba_num_heads=8,
            mamba_num_groups=num_groups,
            mamba_head_dim=16,
            mamba_state_dim=32,
            gdp_num_householder=3,
            gdp_batch_invariant_block_size=block_size,
            is_hybrid_model=True,
            batch_invariant_mode=True,
            batch_invariant_backend="te_native",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4 if HAVE_FA4 else 3,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        pg = ProcessGroupCollection(
            tp=parallel_state.get_tensor_model_parallel_group(),
            cp=parallel_state.get_context_parallel_group(),
        )
        return (
            GatedDeltaProductMixer(
                cfg,
                GatedDeltaProductMixerSubmodules(
                    in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
                ),
                64,
                layer_number=1,
                pg_collection=pg,
            )
            .cuda()
            .bfloat16()
        )

    enable_batch_invariant_mode(backend="te_native")
    try:
        Utils.initialize_model_parallel(tensor_model_parallel_size=tp_size)
        model_parallel_cuda_manual_seed(123)
        if layout == "thd":
            cu = torch.tensor([0] + packed_lengths, dtype=torch.int32, device="cuda").cumsum(
                0, dtype=torch.int32
            )
            params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                cu_seqlens_q_padded=cu,
                cu_seqlens_kv_padded=cu,
                max_seqlen_q=max(packed_lengths),
                max_seqlen_kv=max(packed_lengths),
            )
        else:
            params = PackedSeqParams(qkv_format="sbhd")
        ref_mixer = _make_mixer(1).train()
        dp_group = parallel_state.get_data_parallel_group()
        dp_src = torch.distributed.get_process_group_ranks(dp_group)[0]
        for p in ref_mixer.parameters():
            if _is_tp_sharded(p):
                torch.distributed.broadcast(p.data, src=dp_src, group=dp_group)
            else:
                torch.distributed.broadcast(p.data, src=0)
        state_dict = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in ref_mixer.state_dict().items()
        }

        gen = torch.Generator(device="cuda").manual_seed(456)
        x_full = torch.randn(
            seq_len, batch_size, 64, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        upstream = torch.randn_like(x_full)
        tp_group1 = parallel_state.get_tensor_model_parallel_group()
        tp_rank1 = tp_group1.rank()
        x1 = (
            x_full[tp_rank1 * (seq_len // tp_size) : (tp_rank1 + 1) * (seq_len // tp_size)]
            .clone()
            .requires_grad_()
            if tp_size > 1
            else x_full.clone().requires_grad_()
        )
        up1 = (
            upstream[
                tp_rank1 * (seq_len // tp_size) : (tp_rank1 + 1) * (seq_len // tp_size)
            ].contiguous()
            if tp_size > 1
            else upstream
        )
        y1 = ref_mixer(x1, packed_seq_params=params)[0]
        y1.backward(up1)
        y1_full = _gather_sp(y1.detach(), tp_group1)
        x1_grad = _gather_sp(x1.grad.detach(), tp_group1)
        ref_grads = {}
        for name, p in ref_mixer.named_parameters():
            if p.grad is not None:
                grad = p.grad.float().clone()
                if not _is_tp_sharded(p):
                    torch.distributed.all_reduce(grad, group=tp_group1)
                ref_grads[name] = grad
        del ref_mixer
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)
        cp_mixer = _make_mixer(cp_size).train()
        cp_mixer.load_state_dict(state_dict)
        cp_group = parallel_state.get_context_parallel_group()
        tp_group2 = parallel_state.get_tensor_model_parallel_group()
        t_idx = _cp_index(cp_group.rank())
        x_cp = x_full[t_idx]
        up_cp = upstream[t_idx]
        local_cp_len = seq_len // cp_size
        tp_rank2 = tp_group2.rank()
        x2 = (
            x_cp[tp_rank2 * (local_cp_len // tp_size) : (tp_rank2 + 1) * (local_cp_len // tp_size)]
            .clone()
            .requires_grad_()
            if tp_size > 1
            else x_cp.clone().requires_grad_()
        )
        up2 = (
            up_cp[
                tp_rank2 * (local_cp_len // tp_size) : (tp_rank2 + 1) * (local_cp_len // tp_size)
            ].contiguous()
            if tp_size > 1
            else up_cp.contiguous()
        )
        y2 = cp_mixer(x2, packed_seq_params=params)[0]
        y2.backward(up2)

        y2_full = _gather_cp(_gather_sp(y2.detach(), tp_group2), y1_full, cp_group)
        x2_grad = _gather_cp(_gather_sp(x2.grad.detach(), tp_group2), x1_grad, cp_group)
        exact(y2_full, y1_full)
        rel_dx = (x2_grad.float() - x1_grad.float()).norm() / x1_grad.float().norm().clamp_min(
            1e-12
        )
        assert rel_dx < 2e-2
        for name, p in cp_mixer.named_parameters():
            assert (p.grad is None) == (name not in ref_grads), name
            if p.grad is not None:
                grad = p.grad.float().clone()
                torch.distributed.all_reduce(grad, group=cp_group)
                if not _is_tp_sharded(p):
                    torch.distributed.all_reduce(grad, group=tp_group2)
                err = (grad - ref_grads[name]).norm() / ref_grads[name].norm().clamp_min(1e-12)
                assert err < 2e-2, f"{name}: rel err {err.item():.3e}"
    finally:
        disable_batch_invariant_mode()
        Utils.destroy_model_parallel()


def test_context_parallel_rejects_chunkwise_and_inference(monkeypatch):
    """Canonical GDP rejects chunkwise CP and CP>1 inference cleanly."""
    from types import SimpleNamespace

    from megatron.core.ssm.ops.gdp import batch_invariant_mixer

    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)

    fake_cp = SimpleNamespace(size=lambda: 2)
    fake_mixer = SimpleNamespace(
        config=SimpleNamespace(
            fp8=None, fp4=None, linear_cp_mode="chunkwise", dynamic_context_parallel=False
        ),
        pg_collection=SimpleNamespace(cp=fake_cp),
        d_conv=4,
        recompute_in_proj=False,
        recompute_qkv=False,
        offload_gdp_qkv=False,
    )
    with pytest.raises(NotImplementedError, match="linear_cp_mode='chunkwise'"):
        batch_invariant_mixer.validate_config(fake_mixer)

    with pytest.raises(NotImplementedError, match="requires runtime CP=1"):
        batch_invariant_mixer.chunk_forward(
            fake_mixer,
            torch.empty(1),
            conv_state=torch.empty(1),
            runtime_cp=SimpleNamespace(chunkwise=False, group=fake_cp, helper=None),
        )


def test_packed_plan_invalidates_after_broadcast_overwrite(monkeypatch):
    """Reusing PackedSeqParams after an in-place broadcast invalidates GDP's cached plan."""
    if Utils.world_size < 2:
        pytest.skip("requires at least 2 GPUs")
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)

    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.packed_seq_params import PackedSeqParams

    enable_batch_invariant_mode(backend="te_native")
    try:
        Utils.initialize_model_parallel(context_parallel_size=2)
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=1,
            context_parallel_size=2,
            cp_comm_type="all_gather",
            calculate_per_token_loss=True,
            hidden_size=64,
            num_attention_heads=4,
            ffn_hidden_size=128,
            normalization="RMSNorm",
            bf16=True,
            params_dtype=torch.bfloat16,
            mamba_num_heads=8,
            mamba_num_groups=2,
            mamba_head_dim=16,
            mamba_state_dim=32,
            gdp_num_householder=2,
            gdp_batch_invariant_block_size=16,
            is_hybrid_model=True,
            batch_invariant_mode=True,
            batch_invariant_backend="te_native",
            attention_backend=AttnBackend.flash,
            flash_attention_version=4 if HAVE_FA4 else 3,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        mixer = (
            GatedDeltaProductMixer(
                cfg,
                GatedDeltaProductMixerSubmodules(
                    in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
                ),
                64,
                layer_number=1,
                pg_collection=pg,
            )
            .cuda()
            .bfloat16()
            .train()
        )
        for p in mixer.parameters():
            torch.distributed.broadcast(p.data, src=0)

        cp_group = parallel_state.get_context_parallel_group()
        src_rank = torch.distributed.get_process_group_ranks(cp_group)[0]
        gen = torch.Generator(device="cuda").manual_seed(789)
        x = torch.randn(8, 1, 64, device="cuda", dtype=torch.bfloat16, generator=gen)

        cu = torch.tensor([0, 4, 16], dtype=torch.int32, device="cuda")
        params = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu
        )
        with torch.no_grad():
            mixer(x, packed_seq_params=params)
        old_plan = params._gdp_packed_plan
        assert old_plan is not None and old_plan.matches(params)

        if torch.distributed.get_rank() == src_rank:
            cu.copy_(torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda"))
        torch.distributed.broadcast(cu, src=src_rank, group=cp_group)

        assert not old_plan.matches(params)

        fresh_cu = torch.tensor([0, 12, 16], dtype=torch.int32, device="cuda")
        fresh_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=fresh_cu,
            cu_seqlens_kv=fresh_cu,
            cu_seqlens_q_padded=fresh_cu,
        )
        with torch.no_grad():
            actual = mixer(x, packed_seq_params=params)[0]
            expected = mixer(x, packed_seq_params=fresh_params)[0]
        assert params._gdp_packed_plan is not old_plan
        exact(actual, expected)
    finally:
        disable_batch_invariant_mode()
        Utils.destroy_model_parallel()
