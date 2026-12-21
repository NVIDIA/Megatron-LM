# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the distributed state scan against full, sequential KDA and FLA."""

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA peer access")
@pytest.mark.parametrize("cp_size", [2, 4])
def test_packed_kda_scan(cp_size):
    """Reverse the direction at every backward and reuse the mailbox across layouts."""
    if Utils.world_size % cp_size or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell and a full CP group")
    pytest.importorskip("fla.ops.kda")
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
        group = parallel_state.get_context_parallel_group()
        generator = torch.Generator(device="cuda").manual_seed(83)
        heads = 8
        length = 65 * cp_size
        local = slice(65 * group.rank(), 65 * (group.rank() + 1))

        def draw():
            return torch.randn(1, length, heads, 128, device="cuda", generator=generator)

        q, k = (torch.nn.functional.normalize(draw(), dim=-1).bfloat16() for _ in range(2))
        v, g, dy = (draw().bfloat16() for _ in range(3))
        beta = draw()[..., 0].sigmoid()
        a = torch.zeros(heads, device="cuda")
        bias = torch.full((heads * 128,), -5.0, device="cuda")
        inputs = [x.requires_grad_() for x in (q, k, v, g, beta, a, bias)]
        shards = [x[:, local].detach().requires_grad_() for x in inputs[:5]] + [a, bias]

        for bounds in (
            [0, length],
            [0, 1, 64, 67, length - 1, length],
            list(range(0, length + 1, 65)),
            [0, length],
        ):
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
            for got, want in zip(result, reference):
                assert (got.float() - want.float()).norm() <= 0.003 * want.float().norm() + 1e-6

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
