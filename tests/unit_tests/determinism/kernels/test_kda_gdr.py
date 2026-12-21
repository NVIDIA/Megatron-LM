# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the distributed state scan against full, sequential KDA and FLA."""

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA peer access")
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("use_cudnn", [False, True])
def test_packed_kda_scan(cp_size, use_cudnn):
    """Reverse the direction at every backward and reuse the mailbox across layouts."""
    if Utils.world_size % cp_size or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell and a full CP group")
    pytest.importorskip("fla.ops.kda")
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
            cfg = replace(cfg, kda_gdr_backend="cudnn_nvlink")
            backend = _build_kda(cfg).gated_delta_rule
            assert backend.func is packed_kda and backend.keywords["cudnn"]
        group = parallel_state.get_context_parallel_group()
        generator = torch.Generator(device="cuda").manual_seed(83)
        heads = 8
        shard = 129 if use_cudnn else 65
        length = shard * cp_size
        local = slice(shard * group.rank(), shard * (group.rank() + 1))

        def draw():
            return torch.randn(1, length, heads, 128, device="cuda", generator=generator)

        q, k = (torch.nn.functional.normalize(draw(), dim=-1).bfloat16() for _ in range(2))
        v, g, dy = (draw().bfloat16() for _ in range(3))
        beta = draw()[..., 0].sigmoid()
        a = torch.zeros(heads, device="cuda")
        bias = torch.full((heads * 128,), -5.0, device="cuda")
        inputs = [x.requires_grad_() for x in (q, k, v, g, beta, a, bias)]
        shards = [x[:, local].detach().requires_grad_() for x in inputs[:5]] + [a, bias]

        for case, bounds in enumerate(
            (
                [0, length],
                [0, 1, shard - 1, shard + 2, length - 1, length],
                list(range(0, length + 1, shard)),
                [0, length],
            )
        ):
            if use_cudnn:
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
                cu_seqlens=cu,
                cp_context=cp,
            )

            def evaluate(backend):
                y, _ = backend(*shards[:5], **kwargs)
                return (y.detach(), *torch.autograd.grad(y, shards, dy[:, local]))

            result = evaluate(backend)
            replay = evaluate(backend)
            reference = evaluate(chunk_kda)
            torch.testing.assert_close(result, replay, rtol=0, atol=0)
            # FLA and cuDNN accumulate the recurrence with different chunk sizes.
            tolerance = 0.03 if use_cudnn else 0.003
            for got, want in zip(result, reference):
                assert (got.float() - want.float()).norm() <= tolerance * want.float().norm() + 1e-6

            # Compare with a token-by-token reference that never partitions time.
            decay = -5 * torch.sigmoid(a.exp()[:, None] * (g.float() + bias.view(heads, 128)))
            full = torch.cat(
                [
                    naive_recurrent_kda(
                        q[:, i:j], k[:, i:j], v[:, i:j], decay[:, i:j], beta[:, i:j]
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
