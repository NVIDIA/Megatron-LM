# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Forward parity of the bridge's Megatron-Core model against transformers' ``ErgoForCausalLM``."""

import pytest
import torch

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et

pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)

pytestmark = [pytest.mark.single_rank, et.requires_cuda]

SLIDING, FULL = [0, 2, 4, 8, 10, 12], [6, 14]  # the toy's attention positions
MOE = [3, 5, 7, 9, 11, 13, 15]


def build_eval_model(bridge, dtype):
    """The unwrapped model returns its own output dtypes; ``Float16Module`` would upcast logits."""
    return bh.unwrap(bh.build_model(bridge, dtype=dtype)).eval()


@pytest.fixture(scope="module")
def fp32_model(toy_bridge, megatron_single_rank):
    return build_eval_model(toy_bridge, torch.float32)


@pytest.fixture(scope="module")
def local_fp32_model(toy_bridge, megatron_single_rank):
    """The local backend, whose GEMMs ``bh.ieee_fp32`` keeps in IEEE FP32."""
    return bh.unwrap(bh.build_model(toy_bridge, backend="local")).eval()


@pytest.fixture(scope="module")
def bf16_model(toy_bridge, megatron_single_rank):
    return build_eval_model(toy_bridge, torch.bfloat16)


def forward(model, input_ids, modules=()):
    """Logits and the ``(inputs, output)`` of each named submodule, from one forward."""
    with torch.no_grad(), bh.capture({name: model.get_submodule(name) for name in modules}) as seen:
        logits = bh.gpt_forward(model, input_ids)
    return logits, seen


def test_fp32_forward_matches_hf(local_fp32_model, hf_fp32, toy_config):
    """FP32 logits within 1e-4 and every HF layer's output within 5e-5 relative."""
    ids = et.toy_input_ids(toy_config["vocab_size"])
    layers = [f"decoder.layers.{2 * i + 1}" for i in range(toy_config["num_hidden_layers"])]
    with bh.ieee_fp32():
        logits, seen = forward(local_fp32_model, ids, layers)
    hf_layers = hf_fp32.model.layers
    with (
        torch.no_grad(),
        bh.capture({str(i): layer for i, layer in enumerate(hf_layers)}) as hf_seen,
    ):
        expected = hf_fp32(ids).logits
    errors = [
        et.max_relative(
            bh.tensor_of(seen[name][1]).transpose(0, 1), bh.tensor_of(hf_seen[str(i)][1])
        )
        for i, name in enumerate(layers)
    ]
    assert all(error <= 5e-5 for error in errors), f"per-HF-layer max relative: {errors}"
    report = et.logits_report(logits, expected)
    assert logits.dtype == torch.float32 and report["max_abs"] <= 1e-4, report
    assert report["next_token_match"] and report["cosine"] >= 0.999999, report


def test_bf16_forward_matches_hf_on_a_well_conditioned_toy(
    bridge_runtime, megatron_single_rank, tmp_path
):
    path = et.write_toy_checkpoint(tmp_path, seed=777, fill=et.well_conditioned_fill)
    model = build_eval_model(bridge_runtime.from_hf_pretrained(str(path)), torch.bfloat16)
    hf_model = et.load_hf_reference(path, torch.bfloat16)
    ids = et.toy_input_ids(hf_model.config.vocab_size)
    with torch.no_grad():
        report = et.logits_report(bh.gpt_forward(model, ids), hf_model(ids).logits)
    assert report["next_token_match"] and report["cosine"] >= 0.99, report


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_rope_on_windowed_layers_and_nope_on_full_attention(request, toy_config, dtype):
    """Megatron's post-RoPE q/k equal HF's rotation of its pre-RoPE q/k; full attention is NoPE.

    512 positions: long enough for FP32 and FP64 angles to give different BF16 q/k.
    """
    model = request.getfixturevalue("bf16_model" if dtype == torch.bfloat16 else "fp32_model")
    parts = ("q_layernorm", "k_layernorm", "core_attention")
    names = [f"decoder.layers.{p}.self_attention.{part}" for p in SLIDING + FULL for part in parts]
    ids = et.toy_input_ids(toy_config["vocab_size"], length=512, batch=1, seed=3)
    _, seen = forward(model, ids, names)
    failures = []
    for p in SLIDING + FULL:
        prefix = f"decoder.layers.{p}.self_attention"
        post_q, post_k = seen[f"{prefix}.core_attention"][0][:2]
        for pre, post in (
            (seen[f"{prefix}.q_layernorm"][1], post_q),
            (seen[f"{prefix}.k_layernorm"][1], post_k),
        ):
            pre = bh.tensor_of(pre)
            if pre.dtype != dtype:
                failures.append(f"{p}: q/k norm output is {pre.dtype}; HF rounds it before RoPE")
            elif p in FULL and not torch.equal(post, pre):
                failures.append(f"{p}: RoPE applied on a NoPE layer")
            elif p in SLIDING:
                expected = et.hf_rope(pre, toy_config["rope_theta"])
                violation = et.rope_bar_violation(post, expected, reference=pre)
                failures += [f"{p}: {violation}"] if violation else []
    assert not failures, failures


def test_moe_combine_matches_hf(bf16_model, toy_config):
    """HF's combine of Megatron's router and normalized expert rows equals its MoE output bitwise.

    HF rounds the routing weights to BF16, sums the weighted routes in FP32, rounds once and adds
    the shared expert. On one rank the permuted rows are expert-major, then token-ascending.
    """
    parts = ("", ".router", ".experts.linear_fc2_norm", ".shared_experts")
    names = [f"decoder.layers.{p}.mlp{part}" for p in MOE for part in parts]
    _, seen = forward(bf16_model, et.toy_input_ids(toy_config["vocab_size"]), names)
    for p in MOE:
        mlp = f"decoder.layers.{p}.mlp"
        output = bh.tensor_of(seen[mlp][1])
        tokens = output.shape[0] * output.shape[1]
        probs, routing_map = (t.detach().cpu() for t in seen[f"{mlp}.router"][1][:2])
        routes = bh.tensor_of(seen[f"{mlp}.experts.linear_fc2_norm"][1])
        shared = bh.tensor_of(seen[f"{mlp}.shared_experts"][1]).reshape(tokens, -1)
        experts = routing_map.shape[1]
        mask = routing_map.T.bool()
        token = torch.arange(tokens).expand(experts, -1)[mask]
        expert = torch.arange(experts)[:, None].expand(-1, tokens)[mask]
        weights = probs[token, expert].to(routes.dtype).float()
        routed = torch.zeros(tokens, routes.shape[-1]).index_add_(
            0, token, routes.float() * weights[:, None]
        )
        expected = routed.to(routes.dtype) + shared.to(routes.dtype)
        et.assert_bitwise_equal(output.reshape(tokens, -1), expected, f"MoE output at position {p}")


def test_global_attention_scale_matches_hf(bridge_runtime, megatron_single_rank, tmp_path):
    """The full-attention Q and K gains must not affect sliding-window layers."""
    path = et.write_toy_checkpoint(tmp_path, et.toy_config_dict(global_attention_scale=2.0))
    model = bh.unwrap(
        bh.build_model(bridge_runtime.from_hf_pretrained(str(path)), backend="local")
    ).eval()
    ids = et.toy_input_ids(97, length=19)
    with bh.ieee_fp32():
        logits, _ = forward(model, ids)
    with torch.no_grad():
        expected = et.load_hf_reference(path)(ids).logits
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=0)
