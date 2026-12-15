# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 on Megatron Core's fused kernels against its plain PyTorch arithmetic.

Needs a GPU of the generation that the kernel path is tested on, with FlashMLA and the cuDNN
sparse-attention kernels installed; skipped elsewhere.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import kernels, ops, sparse_attention
from tests.unit_tests.bridge.deepseek.deepseek_v41_utils import uncalled_parameter_owners

# The H100 runners' FlashMLA has no kernels for their GPUs: these tests run on GB200.
pytestmark = pytest.mark.launch_on_gb200

HEADS, HIDDEN, STREAMS = 8, 64, 4


def _config(backend, **overrides):
    return SimpleNamespace(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        v_head_dim=kernels.HEAD_DIM,
        params_dtype=torch.bfloat16,
        qk_pos_emb_head_dim=64,
        q_lora_rank=32,
        output_projection_groups=2,
        output_projection_lora_rank=16,
        layernorm_epsilon=1e-6,
        csa_window_size=8,
        attention_rotary_base=10000.0,
        csa_compress_rotary_base=160000.0,
        original_max_position_embeddings=16,
        rotary_scaling_factor=4.0,
        beta_fast=32.0,
        beta_slow=1.0,
        # One Full layer: it compresses its input and selects with its own indexer.
        csa_compress_ratios=[2, 0],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0],
        csa2_candidate_source_layer=None,
        csa2_candidate_topk_blocks=2,
        csa2_candidate_block_size=2,
        # Fewer indexer heads and selected positions than the kernels' blocks hold.
        dsa_indexer_n_heads=16,
        dsa_indexer_head_dim=kernels.INDEX_HEAD_DIM,
        dsa_indexer_topk=5,
        dsa_indexer_loss_coeff=0.5,
        dsa_indexer_use_sparse_loss=True,
        dsa_kernel_backend=backend,
        mhc_num_residual_streams=STREAMS,
        mhc_epsilon=1e-6,
        mhc_sinkhorn_iterations=20,
        mhc_init_gating_factor=0.01,
        **overrides,
    )


@pytest.fixture(autouse=True)
def _needs_kernels():
    reason = kernels.unavailable_reason(_config("cudnn"))
    if reason is not None:
        pytest.skip(f"fused DeepSeek-V4.1 kernels cannot run here: {reason}")


def _relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def _pair(build, fp32=lambda name: True, **fused_settings):
    """The same module on the fused kernels and in plain PyTorch, with equal parameters.

    Parameters are BF16 except those that ``fp32`` names, which Megatron keeps in FP32.
    ``fused_settings`` are config fields of the fused module only.
    """
    torch.manual_seed(0)
    fused = build(_config("cudnn", **fused_settings)).cuda()
    plain = build(_config("none")).cuda()
    for name, parameter in fused.named_parameters():
        if name.endswith("attn_sink"):
            torch.nn.init.normal_(parameter, std=0.5)
    plain.load_state_dict(fused.state_dict())
    for module in (fused, plain):
        for name, parameter in module.named_parameters():
            if not fp32(name):
                parameter.data = parameter.data.bfloat16()
    return fused, plain


@pytest.mark.parametrize("recompute", [False, True], ids=["kept", "recomputed"])
def test_attention_layer_matches_plain_pytorch(recompute):
    """Output, indexer loss and every parameter gradient of a Full layer, halo and padding included.

    With ``recompute`` the fused layer releases its query after the forward pass and projects
    it again in backward (selective recomputation of ``mla_up_proj``).
    """
    role = sparse_attention.csa2_layer_role(_config("none"), 1)
    settings = dict(recompute_granularity="selective", recompute_modules=["mla_up_proj"])
    fused, plain = _pair(
        lambda config: sparse_attention.V41AttentionBranch(config, role),
        fp32=lambda name: name.endswith("attn_sink"),
        **(settings if recompute else {}),
    )
    assert fused.self_attention.recompute_up_proj == recompute
    x = torch.randn(2, 37, HIDDEN, device="cuda").bfloat16()
    valid = torch.ones(2, 37, dtype=torch.bool, device="cuda")
    valid[:, :3] = False
    valid[1, -6:] = False

    results = []
    for module in (fused, plain):

        def step(module=module):
            state = sparse_attention.CSA2State(valid_tokens=valid)
            output = module(x, state)
            seed = torch.randn(output.shape, generator=torch.Generator().manual_seed(1)).cuda()
            ((output.float() * seed).sum() + state.indexer_loss).backward()
            results.append((output, state.indexer_loss, dict(module.named_parameters())))

        # The kernels take weights as tensors; they are still read in their owners' forward.
        assert uncalled_parameter_owners(module, step) == []
    (output, loss, parameters), (expected, expected_loss, expected_parameters) = results

    assert output.dtype == torch.bfloat16
    assert _relative_error(output, expected) < 2e-2
    torch.testing.assert_close(loss, expected_loss, rtol=1e-3, atol=0.0)
    for name, parameter in parameters.items():
        assert parameter.grad is not None, name
        assert _relative_error(parameter.grad, expected_parameters[name].grad) < 5e-2, name


@pytest.mark.parametrize("per_row", [False, True], ids=["rows-from-zero", "rows-from-anywhere"])
def test_output_rotation_in_the_kernel_matches_rotate_tail(per_row):
    """The fused attention removes the query's rotation as ``ops.rotate_tail`` does.

    With context parallelism or packed documents a row starts anywhere in its document, so
    every row brings its own rotations.
    """
    torch.manual_seed(0)
    batch, seq, rows, slots, rotary, scale = 2, 9, 12, 6, 64, 0.05
    query = torch.randn(batch, seq, HEADS, kernels.HEAD_DIM, device="cuda").bfloat16()
    kv = torch.randn(batch, rows, kernels.HEAD_DIM, device="cuda").bfloat16()
    query.requires_grad_(), kv.requires_grad_()
    sink = torch.randn(HEADS, device="cuda")
    indices = torch.rand(batch, seq, rows, device="cuda").argsort(dim=-1)[..., :slots]
    indices[..., -2:] = -1
    table = ops.rope_frequencies(rotary, 40, base=10000.0, device="cuda")
    freqs = table[torch.randint(0, 40, (batch, seq), device="cuda")] if per_row else table[:seq]

    output, _ = kernels.sparse_attention(query, kv, sink, indices, scale, freqs)
    expected = ops.sparse_attention(query, kv, sink, indices, scale)
    expected = ops.rotate_tail(expected, freqs, rotary, inverse=True)
    seed = torch.randn(output.shape, generator=torch.Generator().manual_seed(1)).cuda()
    grads = torch.autograd.grad((output.float() * seed).sum(), [query, kv])
    expected_grads = torch.autograd.grad((expected.float() * seed).sum(), [query, kv])

    assert _relative_error(output, expected) < 2e-2
    for grad, expected_grad in zip(grads, expected_grads):
        assert _relative_error(grad, expected_grad) < 5e-2


def test_hyper_connection_matches_plain_pytorch():
    """Updated streams, the next collapse weights and every gradient of one sublayer."""
    fused, plain = _pair(sparse_attention.V41HyperConnection)
    streams = torch.randn(11, 2, STREAMS * HIDDEN, device="cuda").bfloat16().requires_grad_()
    pre_mix = torch.rand(11, 2, STREAMS, device="cuda").requires_grad_()
    branch = torch.nn.Linear(HIDDEN, HIDDEN, device="cuda", dtype=torch.bfloat16)

    results = []
    for module in (fused, plain):

        def step(module=module):
            mixed, next_pre = module(streams, pre_mix, branch)
            generator = torch.Generator().manual_seed(1)
            seeds = [torch.randn(t.shape, generator=generator).cuda() for t in (mixed, next_pre)]
            inputs = [streams, pre_mix, *module.parameters()]
            scalar = (mixed.float() * seeds[0]).sum() + (next_pre * seeds[1]).sum()
            results.append((mixed, next_pre, torch.autograd.grad(scalar, inputs)))

        assert uncalled_parameter_owners(module, step) == []
    (mixed, next_pre, grads), (expected, expected_pre, expected_grads) = results

    assert mixed.dtype == torch.bfloat16 and next_pre.dtype == torch.float32
    assert _relative_error(mixed, expected) < 1e-2
    torch.testing.assert_close(next_pre, expected_pre, rtol=1e-4, atol=1e-6)
    for grad, expected_grad in zip(grads, expected_grads):
        assert _relative_error(grad, expected_grad) < 2e-2


def test_mhc_recompute_blocks_reproduce_the_gradients():
    """Three chained fused sublayers with and without selective ``mhc`` recomputation.

    Blocks of two sublayers: the first block releases its collapsed inputs and the streams
    between its sublayers and recomputes them in backward; the last sublayer is a block of its
    own.
    """
    from megatron.core.activation_policy.recompute.residual_recompute import (
        build_residual_stream_recompute_plan,
    )

    torch.manual_seed(0)
    module = sparse_attention.V41HyperConnection(_config("cudnn")).cuda()
    branch = torch.nn.Linear(HIDDEN, HIDDEN, device="cuda", dtype=torch.bfloat16)
    parameters = [*module.parameters(), *branch.parameters()]

    results = []
    for recompute in (False, True):
        generator = torch.Generator().manual_seed(1)
        streams = torch.randn(11, 2, STREAMS * HIDDEN, generator=generator).cuda().bfloat16()
        pre_mix = torch.rand(11, 2, STREAMS, generator=generator).cuda()
        streams.requires_grad_(), pre_mix.requires_grad_()
        plan = [None] * 3
        if recompute:
            plan = build_residual_stream_recompute_plan(num_layers=3, block_size=2)
            assert [context.is_block_end for context in plan] == [False, True, True]
        mixed, next_pre = streams, pre_mix
        for context in plan:
            mixed, next_pre = module(mixed, next_pre, branch, context)
            if context is not None:
                context.finalize(mixed)
        seeds = [torch.randn(t.shape, generator=generator).cuda() for t in (mixed, next_pre)]
        for parameter in parameters:
            parameter.grad = None
        ((mixed.float() * seeds[0]).sum() + (next_pre * seeds[1]).sum()).backward()
        gradients = [streams.grad, pre_mix.grad, *(p.grad.clone() for p in parameters)]
        results.append((mixed.detach().clone(), next_pre.detach().clone(), gradients))
    (expected, expected_pre, expected_grads), (mixed, next_pre, grads) = results

    # The recomputation runs the same kernels on the same inputs.
    assert torch.equal(mixed, expected) and torch.equal(next_pre, expected_pre)
    for grad, expected_grad in zip(grads, expected_grads):
        assert _relative_error(grad, expected_grad) < 1e-4
