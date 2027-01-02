# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Qwen4's packed GDN exchange and strided sigmoid output gate."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling import fused_gdn
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpGatedDeltaNet
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net.common import a2a_cp_to_hp, a2a_hp_to_cp
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or fused_gdn.triton is None, reason="needs CUDA and Triton"
)

SECTIONS = (2048, 2048, 4096, 4096, 32, 32)


def _layer():
    """Exercise the real boundary checks and gate without constructing the recurrence."""
    layer = Qwen4ExpGatedDeltaNet.__new__(Qwen4ExpGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(
        linear_cp_mode="headwise",
        linear_attention_output_gate_activation="sigmoid",
        deterministic_mode=False,
    )
    layer.in_proj_split_sections = SECTIONS
    layer.gdn_pre_gated_delta_rule_fusion = True
    layer.tp_size = 1
    layer.out_norm = torch.nn.Identity()
    return layer


@pytest.mark.parametrize("size", [4, 8])
def test_headwise_exchange_replay(size):
    """Check both directions and their input gradients against Core's THD layout."""
    if Utils.world_size % size:
        pytest.skip(f"needs a CP{size} group")
    Utils.initialize_model_parallel(context_parallel_size=size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        seeded(1234 + group.rank())
        layer = _layer()
        total = 512
        cu = torch.tensor([0, 128, 384, total], dtype=torch.int32, device="cuda")
        params = PackedSeqParams(qkv_format="thd", cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu)
        x = torch.randn(
            total // size, 1, sum(SECTIONS), dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        y = torch.randn(
            total, 1, 4096 // size, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        assert fused_gdn.supported(layer, x, params, group)
        cu, rows, inverse = fused_gdn.packed_layout(layer, params, size, total)
        assert fused_gdn.packed_layout(layer, params, size, total)[1] is rows

        def exchange(x, y):
            return (
                fused_gdn.to_head_parallel(x, group, rows, inverse),
                fused_gdn.to_context_parallel(y, group, rows, inverse),
            )

        hp, inv = a2a_cp_to_hp(x, SECTIONS, size, group, cu, total, params)
        cp = a2a_hp_to_cp(y, size, group, params, inv)
        dhp, dcp = torch.randn_like(hp), torch.randn_like(cp)
        dx, dy = torch.autograd.grad((hp, cp), (x, y), (dhp, dcp))
        outputs, grads = assert_replays_bit_exact(
            exchange,
            {"x": x, "y": y},
            grad_outputs={"out[0]": dhp, "out[1]": dcp},
            what=f"Qwen4 GDN headwise CP{size} exchange",
        )
        assert torch.equal(outputs["out[0]"], hp)
        assert torch.equal(outputs["out[1]"], cp)
        assert torch.equal(grads["in.x"], dx)
        assert torch.equal(grads["in.y"], dy)

        # A buffer can be refilled in place or replaced between microbatches.
        cu[1] = 64
        assert not torch.equal(fused_gdn.packed_layout(layer, params, size, total)[1], rows)
        params.cu_seqlens_kv_padded = cu.clone()
        params.cu_seqlens_kv_padded[1] = 128
        with pytest.raises(ValueError, match="identical Q and KV"):
            fused_gdn.packed_layout(layer, params, size, total)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("size", [4, 8])
def test_sigmoid_gate_replay(size):
    """Read Z as a view of the packed projection, including the final partial tile."""
    seeded()
    layer = _layer()
    tokens = 4099
    proj = torch.randn(tokens, sum(SECTIONS) // size, device="cuda", dtype=torch.bfloat16)
    z = proj[:, 8192 // size : 12288 // size].view(1, tokens, 32 // size, 128).requires_grad_()
    x = torch.randn(z.shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    expected = layer._apply_gated_norm(x, z)
    grad = torch.randn_like(expected)
    dx, dz = torch.autograd.grad(expected, (x, z), grad)
    outputs, grads = assert_replays_bit_exact(
        lambda x, z: layer._apply_gated_norm(x, z, fused=True),
        {"x": x, "z": z},
        grad_outputs={"out": grad},
        contention=True,
        what=f"Qwen4 GDN CP{size} strided sigmoid gate",
    )
    for actual, target in ((outputs["out"], expected), (grads["in.x"], dx), (grads["in.z"], dz)):
        torch.testing.assert_close(actual, target, atol=1e-5, rtol=0.01)


def test_bijective_row_gradients():
    """GDN and QSA use opposite permutations for their strided head and token rows."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import PermuteRows

    seeded()
    x = torch.randn(4096, 2, 128, device="cuda", dtype=torch.bfloat16)[:, :1].requires_grad_()
    rows = torch.randperm(x.size(0), device=x.device)
    inverse = rows.argsort()
    grad = torch.randn(4096, 2, 128, device=x.device, dtype=x.dtype)[:, 1:]
    outputs, grads = assert_replays_bit_exact(
        PermuteRows.apply,
        (x, rows, inverse),
        grad_outputs={"out": grad},
        what="invertible GDN and QSA row exchange",
    )
    assert torch.equal(outputs["out"], x[rows])
    expected = torch.empty_like(x)
    expected[rows] = grad
    assert torch.equal(grads["in[0]"], expected)


def test_replay_keeps_both_headwise_exchanges_outside_checkpoint(monkeypatch):
    """Compare VJPs and observe that backward replays only the local stage."""
    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing

    if Utils.world_size % 4:
        pytest.skip("needs a CP4 group")
    Utils.initialize_model_parallel(context_parallel_size=4)
    try:
        layer = _layer()
        layer.pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        layer.tp_group = layer.pg_collection.tp
        layer.recompute_norm_out = False
        layer.config.gdn_fused_headwise_cp = True
        layer.config.fp8 = layer.config.fp4 = None
        seeded(42 + layer.pg_collection.cp.rank())
        cu = torch.tensor([0, 128, 512], device="cuda", dtype=torch.int32)
        params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        events = []
        layer.in_proj = lambda x: (x, None)
        weight = torch.nn.Parameter(torch.randn(1024, device="cuda", dtype=torch.bfloat16))

        def recurrence(projected, cu, seq_idx, group):
            events.append(("local", is_activation_recomputing()))
            return projected[..., :1024] * weight

        layer._local_recurrence = recurrence
        for op in ("to_head_parallel", "to_context_parallel"):
            original = getattr(fused_gdn, op)

            def wrapped(*args, name=op, fn=original):
                events.append((name, is_activation_recomputing()))
                return fn(*args)

            monkeypatch.setattr(fused_gdn, op, wrapped)

        hidden = torch.randn(128, 1, sum(SECTIONS), dtype=torch.bfloat16, device="cuda")
        grad = torch.randn(128, 1, 4096, dtype=torch.bfloat16, device="cuda")

        def run(recompute):
            events.clear()
            layer.recompute_local_gdn = recompute
            weight.grad = None
            x = hidden.detach().requires_grad_()
            out = layer.forward_pre_attn_and_core_attn(x, None, packed_seq_params=params)
            out.backward(grad)
            return out.detach(), x.grad, weight.grad

        reference = run(False)
        actual = run(True)
        assert [name for name, replay in events if replay] == ["local"]
        for a, b in zip(actual, reference):
            assert torch.equal(a, b)
        with pytest.raises(ValueError, match="Local GDN replay"):
            layer.forward_pre_attn_and_core_attn(hidden, None, packed_seq_params=None)
    finally:
        Utils.destroy_model_parallel()
