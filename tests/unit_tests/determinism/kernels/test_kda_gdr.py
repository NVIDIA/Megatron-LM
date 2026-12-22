# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the distributed state scan against full, sequential KDA and FLA."""

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA peer access")
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("mode", ["nvlink", "cudnn_nvlink", "persistent", "persistent_norm"])
def test_packed_kda_scan(cp_size, mode):
    """Reverse the direction at every backward and reuse the mailbox across layouts."""
    if Utils.world_size % cp_size or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell and a full CP group")
    pytest.importorskip("fla.ops.kda")
    use_cudnn = mode != "nvlink"
    normalize = mode == "persistent_norm"
    if use_cudnn:
        ops = pytest.importorskip("cudnn.linear_attention.ops.kda")
        if not hasattr(ops, "kimi_delta_attention_summary_bwd"):
            pytest.skip("requires cuDNN Frontend with KDA summaries")
    from dataclasses import replace

    from fla.ops.cp import build_cp_context
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.naive import naive_recurrent_kda

    from megatron.core import parallel_state
    from megatron.core.fusions.kda_gdr import packed_kda
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from tests.unit_tests.ssm.gated_delta_net.test_kda import _build_kda, _make_config

    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        model_parallel_cuda_manual_seed(41)
        base = _make_config(cp_size=cp_size, linear_cp_mode="chunkwise")
        assert base.kda_gdr_backend == "fla"
        with pytest.raises(ValueError, match="kda_gdr_backend"):
            replace(base, kda_gdr_backend="nvlink")
        cfg = replace(
            base,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            kda_gdr_backend="nvlink",
            linear_cp_layout="contiguous",
        )
        backend = _build_kda(cfg).gated_delta_rule
        assert backend is packed_kda
        if use_cudnn:
            with pytest.raises(ValueError, match="cudnn_nvlink"):
                replace(cfg, kda_gdr_save_states=True)
            if normalize:
                cfg = replace(
                    cfg,
                    kda_gdr_backend="persistent",
                    kda_pre_gdr_backend="cute",
                    gdn_pre_gated_delta_rule_fusion=True,
                    kda_gdr_qk_l2norm=True,
                )
            else:
                cfg = replace(cfg, kda_gdr_backend=mode)
            backend = _build_kda(cfg).gated_delta_rule
            assert backend.func is packed_kda
            assert backend.keywords[
                "persistent" if cfg.kda_gdr_backend == "persistent" else "cudnn"
            ]
        group = parallel_state.get_context_parallel_group()
        generator = torch.Generator(device="cuda").manual_seed(83)
        heads = 8
        shard = 129 if use_cudnn else 65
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
        if mode in ("persistent", "persistent_norm"):
            # The reverse prefix consumes seven 16-token chunks. Its first
            # partial tile and last full tile reuse the same gate slot.
            layouts.append([0, shard + 97, *range(2 * shard, length + 1, shard)])
        for case, bounds in enumerate(layouts):
            if mode == "cudnn_nvlink":
                # Exercise the same mailbox with and without saved states.
                backend = _build_kda(
                    replace(cfg, kda_gdr_save_states=case in (2, 3))
                ).gated_delta_rule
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
            if mode == "persistent" and cp_size == 4 and case == 3:
                # Slow decay makes small errors in the TF32 state composition
                # visible past the second shard. Compare before reducing the
                # two FP32 parameter gradients across the CP group.
                from functools import partial

                with torch.no_grad():
                    bias.fill_(-20.0)
                slow = evaluate(backend)
                saved = partial(packed_kda, cudnn=True, save_states=True)
                mapped = evaluate(saved)
                for got, want in zip(slow, mapped):
                    diff = (got.float() - want.float()).norm()
                    assert diff <= 0.03 * want.float().norm() + 1e-6

                # cuDNN splits V for this small shape. Replicate independent
                # heads to use the same unsplit schedule as the production
                # 96-head recurrence. Keep the original tokens and CP cuts.
                copies = 96 // heads
                wide = [
                    x.detach().repeat_interleave(copies, dim=2).requires_grad_() for x in shards[:5]
                ]
                wide_args = dict(
                    kwargs,
                    A_log=a.repeat_interleave(copies),
                    dt_bias=bias.view(heads, 128).repeat_interleave(copies, dim=0).flatten(),
                )
                out, _ = saved(*wide, **wide_args)
                grads_wide = torch.autograd.grad(
                    out, wide, dy[:, local].repeat_interleave(copies, dim=2)
                )
                for got, want in zip(slow[:6], (out, *grads_wide)):
                    torch.testing.assert_close(got, want[:, :, ::copies], rtol=0, atol=0)
                with torch.no_grad():
                    bias.fill_(-5.0)

            reference = evaluate(chunk_kda)
            torch.testing.assert_close(result, replay, rtol=0, atol=0)
            # FLA and cuDNN accumulate the recurrence with different chunk sizes.
            tolerance = 0.03 if use_cudnn else 0.003
            for got, want in zip(result, reference):
                assert (got.float() - want.float()).norm() <= tolerance * want.float().norm() + 1e-6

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
