# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 on Megatron Core's fused kernels against its plain PyTorch arithmetic.

Needs a GPU of the generation that the kernel path is tested on, with FlashMLA and the cuDNN
sparse-attention kernels installed; skipped elsewhere.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import (
    engram,
    kernels,
    ops,
    sparse_attention,
)
from tests.unit_tests.bridge.deepseek.deepseek_v41_utils import uncalled_parameter_owners

# The H100 runners' FlashMLA has no kernels for their GPUs: these tests run on GB200.
pytestmark = pytest.mark.launch_on_gb200

HEADS, HIDDEN, STREAMS = 8, 64, 4


def _config(backend, **overrides):
    settings = dict(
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
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


@pytest.fixture(autouse=True)
def _needs_kernels():
    reason = kernels.unavailable_reason(_config("cudnn"))
    if reason is not None:
        pytest.skip(f"fused DeepSeek-V4.1 kernels cannot run here: {reason}")


def _relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def _pair(build, fp32=lambda name: True, shared=None, **fused_settings):
    """The same module on the fused kernels and in plain PyTorch, with equal parameters.

    Parameters are BF16 except those that ``fp32`` names, which Megatron keeps in FP32.
    ``shared`` are config fields of both modules, ``fused_settings`` of the fused one only.
    """
    torch.manual_seed(0)
    shared = shared or {}
    fused = build(_config("cudnn", **shared, **fused_settings)).cuda()
    plain = build(_config("none", **shared)).cuda()
    for name, parameter in fused.named_parameters():
        if name.endswith("attn_sink"):
            torch.nn.init.normal_(parameter, std=0.5)
    plain.load_state_dict(fused.state_dict())
    for module in (fused, plain):
        for name, parameter in module.named_parameters():
            if not fp32(name):
                parameter.data = parameter.data.bfloat16()
    return fused, plain


@pytest.mark.parametrize(
    ("recompute", "kernel_selection"),
    [(False, False), (True, False), (False, True)],
    ids=["kept", "recomputed", "kernel-selection"],
)
def test_attention_layer_matches_plain_pytorch(recompute, kernel_selection):
    """Output, indexer loss and every parameter gradient of a Full layer, halo and padding included.

    With ``recompute`` the fused layer releases its query after the forward pass and projects
    it again in backward (selective recomputation of ``mla_up_proj``). With
    ``kernel_selection`` the indexer has a number of heads that cuDNN scores, and both layers
    keep every position in reach, where the kernel's top-k and the stable one must agree.
    """
    role = sparse_attention.csa2_layer_role(_config("none"), 1)
    settings = dict(recompute_granularity="selective", recompute_modules=["mla_up_proj"])
    shared = dict(dsa_indexer_n_heads=32, dsa_indexer_topk=24) if kernel_selection else {}
    fused, plain = _pair(
        lambda config: sparse_attention.V41AttentionBranch(config, role),
        fp32=lambda name: name.endswith("attn_sink"),
        shared=shared,
        **(settings if recompute else {}),
    )
    assert fused.self_attention.recompute_up_proj == recompute
    assert fused.self_attention.core_attention.indexer.fused_selection == kernel_selection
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


def test_attention_layer_replays_from_a_cuda_graph():
    """A Full layer on the fused kernels, captured with its backward pass, replays on new inputs.

    A replay repeats the captured kernels only: a value that the layer read back from the
    device while it was captured, or a shape that followed from its data, would stay as it
    was.
    """
    role = sparse_attention.csa2_layer_role(_config("none"), 1)
    fused, _ = _pair(
        lambda config: sparse_attention.V41AttentionBranch(config, role),
        fp32=lambda name: name.endswith("attn_sink"),
        shared=dict(dsa_indexer_n_heads=32, dsa_indexer_topk=24),
    )
    batch, length = 2, 37
    inputs = [torch.randn(batch, length, HIDDEN, device="cuda").bfloat16() for _ in range(3)]
    x = inputs[0].clone()
    seed = torch.randn(batch, length, HIDDEN, device="cuda")
    valid = torch.ones(batch, length, dtype=torch.bool, device="cuda")
    valid[1, -6:] = False

    def step():
        fused.zero_grad(set_to_none=True)
        state = sparse_attention.CSA2State(valid_tokens=valid)
        output = fused(x, state)
        ((output.float() * seed).sum() + state.indexer_loss).backward()
        return output, state.indexer_loss

    def result(output, loss):
        gradients = {name: p.grad.clone() for name, p in fused.named_parameters()}
        return output.clone(), loss.clone(), gradients

    # The eager steps run on the stream of the capture: autograd keeps, for every parameter,
    # the stream on which its gradient was first accumulated.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        expected = []
        for sample in inputs:
            x.copy_(sample)
            expected.append(result(*step()))
        # The first two inputs must tell a replay from a repetition of the captured step.
        assert _relative_error(expected[1][0], expected[0][0]) > 0.5

        graph = torch.cuda.CUDAGraph()
        x.copy_(inputs[0])
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        for sample, (output, loss, gradients) in zip(inputs, expected):
            x.copy_(sample)
            graph.replay()
            replayed_output, replayed_loss, replayed_gradients = result(*captured)
            assert _relative_error(replayed_output, output) < 1e-2
            torch.testing.assert_close(replayed_loss, loss, rtol=1e-3, atol=0.0)
            for name, gradient in gradients.items():
                assert _relative_error(replayed_gradients[name], gradient) < 2e-2, name


@pytest.mark.parametrize("per_row", [False, True], ids=["rows-from-zero", "rows-from-anywhere"])
def test_index_selection_matches_plain_pytorch(per_row):
    """cuDNN's indexer scores and top-k against :mod:`.ops`, on rows of different reach.

    Among equal scores :mod:`.ops` keeps the lowest positions. The kernel is compared on such
    scores where the installed cuDNN can be told to do the same, and on distinct scores
    everywhere.
    """
    torch.manual_seed(0)
    batch, seq_len, heads, positions, topk, offset = 2, 37, 32, 150, 8, 37
    query = torch.randn(batch, seq_len, heads, kernels.INDEX_HEAD_DIM, device="cuda").bfloat16()
    keys = torch.randn(batch, positions, kernels.INDEX_HEAD_DIM, device="cuda").bfloat16()
    weights = (torch.randn(batch, seq_len, heads, device="cuda") / heads).bfloat16()
    if per_row:
        # The second row starts 60 tokens into its document, as a later context-parallel slice.
        starts = torch.tensor([0, 60], device="cuda").view(batch, 1)
        visible = ((starts + torch.arange(1, seq_len + 1, device="cuda")) * 2).unsqueeze(-1)
    else:
        visible = ops.visible_compressed_lengths(seq_len, 1, query.device) * 2
    visible = visible.clamp(max=positions)

    scores = kernels.indexer_scores(query, keys, weights, visible)
    expected = ops.indexer_scores(query, keys, weights, visible)
    assert scores.dtype == torch.float32 and scores.shape == expected.shape
    reachable = expected > -torch.inf
    assert torch.equal(scores > -torch.inf, reachable)
    assert _relative_error(scores[reachable], expected[reachable]) < 2e-2

    # Distinct values per query, three in four positions ruled out as non-candidates do.
    order = torch.rand(batch, seq_len, positions, device="cuda").argsort(dim=-1)
    ranking = order.float().masked_fill_(~reachable, -torch.inf)
    ranking.masked_fill_(torch.rand(batch, 1, positions, device="cuda") < 0.75, -torch.inf)
    selected = kernels.select_topk_positions(ranking, visible, topk, offset)
    assert torch.equal(selected, ops.select_topk_positions(ranking, visible, topk, offset))
    assert bool((selected[..., 1:] > selected[..., :-1]).logical_or(selected[..., 1:] < 0).all())

    if kernels._stable_topk_options():
        # Four values only, so that many positions of a query tie at the cut.
        tied = torch.where(ranking > -torch.inf, ranking.remainder(4), ranking)
        selected = kernels.select_topk_positions(tied, visible, topk, offset)
        assert torch.equal(selected, ops.select_topk_positions(tied, visible, topk, offset))


@pytest.mark.parametrize(
    ("per_row", "fits_kernel"),
    [(False, True), (True, True), (True, False)],
    ids=["rows-from-zero", "rows-from-anywhere", "too-large-for-the-kernel"],
)
def test_output_rotation_matches_rotate_tail(monkeypatch, per_row, fits_kernel):
    """The fused attention removes the query's rotation as ``ops.rotate_tail`` does.

    With context parallelism or packed documents a row starts anywhere in its document, so
    every row brings its own rotations. Megatron Core's kernel rotates the output where it is;
    an output of more elements than the kernel can address must not reach it.
    """
    torch.manual_seed(0)
    batch, seq, rows, slots, rotary, scale = 2, 9, 12, 6, 64, 0.05
    query = torch.randn(batch, seq, HEADS, kernels.HEAD_DIM, device="cuda").bfloat16()
    if not fits_kernel:
        from megatron.core.ops.attention.csa import output_rope

        def refuse(*args, **kwargs):
            raise AssertionError("The output is too large for the kernel.")

        monkeypatch.setattr(kernels, "_OUTPUT_ROTATION_ELEMENTS", query.numel())
        monkeypatch.setattr(output_rope, "OutputRopeParams", refuse)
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


def test_engram_layer_matches_plain_pytorch():
    """Updated streams and every gradient of an Engram layer whose gate runs on the fused kernel."""
    table_sizes, multipliers = [[53, 59], [61, 67]], [3, 5, 7]
    token_map = torch.arange(40)

    def build(config):
        config.engram_max_ngram_size, config.engram_pad_token_id = 3, 0
        config.engram_head_dim, config.engram_freeze_tables = 16, False
        # Without an initializer the tables are left as allocated.
        return engram.V41Engram(
            config, table_sizes, multipliers, token_map, init_method=torch.nn.init.normal_
        )

    fused, plain = _pair(build, fp32=lambda name: False)
    with torch.no_grad():
        for module in (fused, plain):
            # Gate weights away from their initial ones, the same in both modules.
            generator = torch.Generator().manual_seed(2)
            for weight in (module.q_weight, module.k_weight):
                weight.copy_(1 + 0.2 * torch.randn(weight.shape, generator=generator))
    assert fused.fused and not plain.fused
    length, batch = 13, 2
    streams = torch.randn(length, batch, STREAMS * HIDDEN, device="cuda").bfloat16()
    streams.requires_grad_()
    token_ids = torch.randint(0, 40, (batch, length), device="cuda")
    # The layer's streams are sequence-major, its token IDs one row per document.
    layout = SimpleNamespace(sequence=lambda rows: rows.transpose(0, 1))

    results = []
    for module in (fused, plain):

        def step(module=module):
            updated = module(streams, token_ids, layout)
            seed = torch.randn(updated.shape, generator=torch.Generator().manual_seed(1)).cuda()
            inputs = [streams, *module.parameters()]
            results.append((updated, torch.autograd.grad((updated.float() * seed).sum(), inputs)))

        assert uncalled_parameter_owners(module, step) == []
    (updated, grads), (expected, expected_grads) = results

    assert updated.dtype == torch.bfloat16
    assert _relative_error(updated, expected) < 1e-2
    names = ["streams", *(name for name, _ in fused.named_parameters())]
    for name, grad, expected_grad in zip(names, grads, expected_grads):
        assert _relative_error(grad, expected_grad) < 2e-2, name


@pytest.mark.parametrize("hidden", [HIDDEN, 1024], ids=["fused-ops", "single-pass-kernels"])
def test_hyper_connection_matches_plain_pytorch(hidden):
    """Updated streams, the next collapse weights and every gradient of one sublayer.

    Streams of a width that the fused single-pass kernels are built for run on those; others
    on Megatron Core's fused mHC operations.
    """
    fused, plain = _pair(sparse_attention.V41HyperConnection, shared=dict(hidden_size=hidden))
    streams = torch.randn(11, 2, STREAMS * hidden, device="cuda").bfloat16().requires_grad_()
    pre_mix = torch.rand(11, 2, STREAMS, device="cuda").requires_grad_()
    branch = torch.nn.Linear(hidden, hidden, device="cuda", dtype=torch.bfloat16)
    single_pass = kernels.single_pass_supported(streams, fused.mapping_proj.weight, STREAMS)
    assert single_pass == (hidden == 1024)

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


def test_sparse_teacher_survives_a_dominant_sink():
    """Equal compressed logits must give equal teacher weights even at tiny mass."""
    query = torch.zeros(1, 128, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = query[:, :, 0].contiguous()
    iq = query.new_ones(1, 128, 32, 128, requires_grad=True)
    ik = query.new_zeros(1, 128, 128)
    ik[:, 0, 0] = 2.75
    ik.requires_grad_()
    weights = query.new_full((1, 128, 32), 1 / 64, requires_grad=True)
    scores = torch.tensor([1.375, 0.0], device="cuda").expand(1, 128, 2)
    selected = torch.arange(2, device="cuda").expand(1, 128, 2).clone()
    selected[:, 0] = -1
    lse = torch.full(query.shape[:-1], 5.0, device="cuda")
    sink = torch.full((64,), 200.0, device="cuda")
    loss = kernels.sparse_indexer_loss(
        iq, ik, weights, scores, selected, query, kv, sink, lse, 512**-0.5
    )
    expected = -(scores[0, 0].log_softmax(0) + torch.log(scores.new_tensor(2.0))).mean()
    torch.testing.assert_close(loss / 127, expected)
    loss.backward()
    assert weights.grad[:, 0].count_nonzero() == 0
    grad = (scores[0, 0].softmax(0)[0] - 0.5) * 2.75
    torch.testing.assert_close(
        weights.grad[:, 1:].float(), grad.expand_as(weights[:, 1:]), rtol=0.01, atol=0
    )


@pytest.mark.parametrize("mxfp8", [False, True])
def test_compact_indexer_matches_visible_candidates(mxfp8):
    """Exercise both selections on two document rows with a partial final block."""
    if mxfp8 and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 needs Blackwell")
    query = torch.ones(2, 33, 32, 128, device="cuda", dtype=torch.bfloat16)
    keys = query.new_zeros(2, 131, 128)
    # Exactly representable values across several quantization scales.
    keys[:, :, 0] = torch.arange(131, device="cuda").remainder(8) + 1
    keys[:, :, 32] = (torch.arange(131, device="cuda") // 8) * 8
    keys[1] = keys[1].flip(0)
    weights = query.new_full(query.shape[:-1], 1 / 64)
    visible = torch.arange(33, device="cuda").view(1, 33, 1) * 4
    visible = visible + torch.tensor([0, 3], device="cuda").view(2, 1, 1)
    selected, blocks, prediction = kernels.select_indexer_keys(
        query,
        keys,
        weights,
        visible,
        8,
        candidates=None,
        block_size=8,
        publish_blocks=4,
        mxfp8=mxfp8,
        supervised=True,
    )
    reference = ops.indexer_scores(query, keys, weights, visible)
    assert torch.equal(selected, ops.select_topk_positions(reference, visible, 8, 0))
    assert torch.equal(blocks, ops.select_candidate_blocks(reference, visible, 4, 8))
    gathered = reference.gather(-1, selected.clamp_min(0))
    torch.testing.assert_close(prediction[selected >= 0], gathered[selected >= 0].float())
    selected, _, prediction = kernels.select_indexer_keys(
        query,
        keys,
        -weights,
        visible,
        8,
        candidates=blocks,
        block_size=8,
        publish_blocks=0,
        mxfp8=mxfp8,
        supervised=True,
    )
    ranking = ops.indexer_scores(query, keys, -weights, visible)
    ranking.masked_fill_(~ops.candidate_mask(blocks, 8, keys.size(1)), -torch.inf)
    assert torch.equal(selected, ops.select_topk_positions(ranking, visible, 8, 0))
    gathered = ranking.gather(-1, selected.clamp_min(0))
    torch.testing.assert_close(prediction[selected >= 0], gathered[selected >= 0].float())
