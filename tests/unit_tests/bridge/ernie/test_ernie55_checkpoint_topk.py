# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exercise per-forward metadata with overlapping microbatches and reentrant checkpoints."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.ernie.modeling_ernie55.checkpoint_topk import (
    checkpoint_selections,
    prepare_checkpoint_topk,
)
from megatron.core.activation_policy.recompute import recompute
from megatron.core.packed_seq_params import PackedSeqParams


def test_mtp_and_decoder_share_only_their_own_microbatch():
    pack = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 32]))
    other = PackedSeqParams(qkv_format="thd")
    batch = SimpleNamespace(packed_seq_params_by_layout={"zigzag": pack, "contiguous": other})
    decoder, mtp = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    mtp.weight = decoder.weight
    calls = [dict(packed_seq_params=pack, cp_batch=batch) for _ in range(2)]
    for index, call in enumerate(calls):
        prepare_checkpoint_topk(call)
        local = call["packed_seq_params"]
        layouts = call["cp_batch"].packed_seq_params_by_layout
        assert local is layouts["zigzag"] and local is not pack
        assert local.cu_seqlens_q is pack.cu_seqlens_q
        saved = checkpoint_selections(local)
        saved[decoder] = (index, "decoder")
        saved[mtp] = (index, "mtp")
        assert checkpoint_selections(layouts["contiguous"]) is saved
    assert checkpoint_selections(pack) is checkpoint_selections(other) is None
    assert batch.packed_seq_params_by_layout["zigzag"] is pack
    for index in (1, 0):
        saved = checkpoint_selections(calls[index]["packed_seq_params"])
        assert saved[mtp] == (index, "mtp")
        assert saved[decoder] == (index, "decoder")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("method", ["uniform", "block"])
def test_checkpoint_replay_uses_the_right_selection(monkeypatch, enabled, method):
    events = []

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, packed_seq_params=None, **kwargs):
            cache = checkpoint_selections(packed_seq_params)
            value = hidden_states.detach().clone()
            if cache is not None:
                if not torch.is_grad_enabled():
                    assert self not in cache
                    cache[self] = value
                elif self in cache:
                    torch.testing.assert_close(cache[self], value, rtol=0, atol=0)
                    events.append(self)
            return hidden_states * value

    def cpu_checkpoint(function, _config, _tp_group, *args, **kwargs):
        return checkpoint(function, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    stack = SimpleNamespace(
        config=SimpleNamespace(
            enable_mhc_connections=False,
            fp8=False,
            fp4=False,
            distribute_saved_activations=False,
            recompute_method=method,
            recompute_num_layers=1,
        ),
        pg_collection=SimpleNamespace(tp=None),
        num_layers_per_pipeline_rank=2,
        layers=[Layer(), Layer()],
    )
    pack = PackedSeqParams(qkv_format="thd")
    xs = [torch.tensor([a], requires_grad=True) for a in (2.0, 3.0)]
    outputs = []
    for x in xs:
        kwargs = {"packed_seq_params": pack}
        if enabled:
            prepare_checkpoint_topk(kwargs)
        outputs.append(
            recompute.checkpointed_forward(
                stack,
                x,
                attention_mask=None,
                context=None,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=None,
                use_inner_quantization_context=False,
                **kwargs,
            )
        )
    for output in reversed(outputs):
        output.sum().backward()
    assert checkpoint_selections(pack) is None
    for x in xs:
        torch.testing.assert_close(x.grad, x.detach() ** 3)
    expected = 4 if method == "uniform" else 2
    assert len(events) == (expected if enabled else 0)
