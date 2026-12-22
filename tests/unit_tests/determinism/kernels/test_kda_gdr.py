# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the distributed state scan against full, sequential KDA and FLA."""

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA peer access")
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("normalize", [False, True])
def test_packed_kda_scan(cp_size, normalize):
    """Check persistent KDA and reuse its CP window across packed layouts."""
    if Utils.world_size % cp_size or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell and a full CP group")
    pytest.importorskip("fla.ops.kda")
    pytest.importorskip("cudnn.linear_attention.frost.kernel.kda_bprop_summary_f16")
    from dataclasses import replace

    from fla.ops.cp import build_cp_context
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.naive import naive_recurrent_kda

    from megatron.core import parallel_state
    from megatron.core.fusions.kda.gdr import persistent_kda
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from tests.unit_tests.ssm.gated_delta_net.test_kda import _build_kda, _make_config

    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        model_parallel_cuda_manual_seed(41)
        base = _make_config(cp_size=cp_size, linear_cp_mode="chunkwise")
        assert base.kda_gdr_backend == "fla"
        with pytest.raises(ValueError, match="kda_gdr_backend"):
            replace(base, kda_gdr_backend="persistent")
        cfg = replace(
            base,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            kda_gdr_backend="persistent",
            linear_cp_layout="contiguous",
        )
        if normalize:
            cfg = replace(
                cfg,
                kda_pre_gdr_backend="cute",
                gdn_pre_gated_delta_rule_fusion=True,
                kda_gdr_qk_l2norm=True,
            )
        backend = _build_kda(cfg).gated_delta_rule
        assert backend is persistent_kda
        group = parallel_state.get_context_parallel_group()
        generator = torch.Generator(device="cuda").manual_seed(83)
        heads = 8
        shard = 129
        length = shard * cp_size
        local = slice(shard * group.rank(), shard * (group.rank() + 1))

        def draw():
            return torch.randn(1, length, heads, 128, device="cuda", generator=generator)

        if normalize:
            q, k = draw().bfloat16(), draw().bfloat16()
        else:
            q, k = (torch.nn.functional.normalize(draw(), dim=-1).bfloat16() for _ in range(2))
        v, g, dy = (draw().bfloat16() for _ in range(3))
        beta = draw()[..., 0].sigmoid()
        a = torch.zeros(heads, device="cuda")
        bias = torch.full((heads * 128,), -5.0, device="cuda")
        inputs = [x.requires_grad_() for x in (q, k, v, g, beta, a, bias)]
        shards = [x[:, local].detach().requires_grad_() for x in inputs[:5]] + [a, bias]

        layouts = [
            [0, length],
            # Rank one sends a short prefix gradient, but can start
            # its longer independent suffix immediately.
            (
                [0, shard + 2, *range(2 * shard, length + 1, shard)]
                if normalize
                else [0, 1, shard - 1, shard + 2, length - 1, length]
            ),
            list(range(0, length + 1, shard)),
            [0, length],
        ]
        if normalize:
            # Each 129-token shard ends a document at the 64-row prefetch
            # boundary and starts a 65-row document with a one-row tail.
            layouts.append(
                [pos for start in range(0, length, shard) for pos in (start, start + 64)] + [length]
            )
        # The reverse prefix consumes seven 16-token chunks. Its first
        # partial tile and last full tile reuse the same gate slot.
        layouts.append([0, shard + 97, *range(2 * shard, length + 1, shard)])
        # Exercise slow decay past the second shard, where small errors
        # in TF32 transition composition accumulate across ranks.
        cases = [(bounds, False) for bounds in layouts]
        if not normalize and cp_size == 4:
            cases.append(([0, length], True))
        for bounds, slow in cases:
            with torch.no_grad():
                bias.fill_(-20.0 if slow else -5.0)
            cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")
            cp = build_cp_context(cu, group)
            kwargs = dict(
                A_log=a,
                dt_bias=bias,
                lower_bound=-5.0,
                safe_gate=True,
                use_gate_in_kernel=True,
                use_qk_l2norm_in_kernel=normalize,
                cu_seqlens=cu,
                cp_context=cp,
            )

            def evaluate(backend):
                y, _ = backend(*shards[:5], **kwargs)
                return (y.detach(), *torch.autograd.grad(y, shards, dy[:, local]))

            result = evaluate(backend)
            replay = evaluate(backend)
            torch.testing.assert_close(result, replay, rtol=0, atol=0)
            if slow:
                # Replicate independent heads to verify exact results at production width.
                copies = 96 // heads
                wide = [
                    x.detach().repeat_interleave(copies, dim=2).requires_grad_() for x in shards[:5]
                ]
                wide_args = dict(
                    kwargs,
                    A_log=a.repeat_interleave(copies),
                    dt_bias=bias.view(heads, 128).repeat_interleave(copies, dim=0).flatten(),
                )
                out, _ = backend(*wide, **wide_args)
                grads_wide = torch.autograd.grad(
                    out, wide, dy[:, local].repeat_interleave(copies, dim=2)
                )
                for got, want in zip(result[:6], (out, *grads_wide)):
                    torch.testing.assert_close(got, want[:, :, ::copies], rtol=0, atol=0)

                # At bias -20, FROST's tanh-based sigmoid rounds many values to zero.
                # Use the same gate arithmetic in an independent, unsharded cuDNN call.
                from cudnn.linear_attention.ops.kda import kimi_delta_attention

                full = kimi_delta_attention(
                    *(x.squeeze(0).contiguous() for x in inputs[:5]),
                    cu,
                    scale=128**-0.5,
                    safe_gate=True,
                    gate_lower_bound=-5.0,
                    a_log=a,
                    dt_bias=bias.view(heads, 128),
                    checkpoint_every_n_tokens=16,
                )[0].unsqueeze(0)
            else:
                reference = evaluate(chunk_kda)
                # FLA and cuDNN accumulate the recurrence with different chunk sizes.
                for got, want in zip(result, reference):
                    assert (got.float() - want.float()).norm() <= 0.03 * want.float().norm() + 1e-6

                # Compare with a token-by-token reference that never partitions time.
                decay = -5 * torch.sigmoid(a.exp()[:, None] * (g.float() + bias.view(heads, 128)))
                q_ref, k_ref = q, k
                if normalize:
                    q_ref, k_ref = (
                        x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
                        for x in (q, k)
                    )
                full = torch.cat(
                    [
                        naive_recurrent_kda(
                            q_ref[:, i:j], k_ref[:, i:j], v[:, i:j], decay[:, i:j], beta[:, i:j]
                        )[0]
                        for i, j in zip(bounds, bounds[1:])
                    ],
                    dim=1,
                )
            grads = torch.autograd.grad(full, inputs, dy)
            expected = [full[:, local], *(x[:, local] for x in grads[:5]), *grads[5:]]
            for tensor in result[-2:]:
                dist.all_reduce(tensor, group=group)
            for got, want in zip(result, expected):
                assert (got.float() - want.float()).norm() <= 0.03 * want.float().norm() + 1e-6
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("tokens,recompute", [(129, False), (128, True)])
def test_persistent_kda_output_fallback(tokens, recompute):
    """Partial scale tiles and output recomputation must keep the dense layout."""
    from types import SimpleNamespace

    from megatron.core.ssm.gated_delta_net import KimiDeltaAttention

    config = SimpleNamespace(
        kda_gdr_backend="persistent",
        gdn_gated_output_norm_fusion=True,
        fp8="e4m3",
        tensor_model_parallel_size=1,
        sequence_parallel=False,
    )
    layer = SimpleNamespace(
        training=True,
        config=config,
        recompute_norm_out=recompute,
        _apply_gated_norm=lambda x, gate: x * gate,
    )
    x = torch.ones((1, tokens, 2, 128), dtype=torch.bfloat16)
    gate = torch.arange(x.numel(), dtype=torch.float32).reshape_as(x).bfloat16()
    actual = KimiDeltaAttention._gated_norm_and_layout_restore(
        layer, x, gate, None, 1, tokens, None, 1, None, 4, None, None
    )
    assert torch.equal(actual, gate.view(tokens, 1, -1))
