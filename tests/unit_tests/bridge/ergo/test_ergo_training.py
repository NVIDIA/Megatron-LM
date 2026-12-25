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
"""One FP32 SGD step, Megatron vs transformers' Ergo, compared per tensor in raw key names."""

import re
import shutil
import tempfile

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et

pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)

pytestmark = [pytest.mark.single_rank, et.requires_cuda]

# Large enough that each update is far above the FP32 rounding of the weight.
LR = 10.0
# Per tensor: max |update_megatron - update_hf| <= RTOL * max |update_hf|.
RTOL = 1e-4
# Expert stacks and their expert axis.
EXPERT_AXIS = {"up_proj": 0, "down_proj": 0, "expert_output_norm.scale": 0, "gate_kernel": 1}


def unrouted(layer: int) -> list[int]:
    """The two experts that get no token in HF layer ``layer`` of the training toy."""
    return [layer % 8, (layer + 3) % 8]


def unrouted_experts_fill(name, tensor, generator):
    et.standard_fill(name, tensor, generator)
    match = re.search(r"layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$", name)
    if match:
        tensor[unrouted(int(match.group(1)))] = -1e3


def sgd_step(params, loss_fn) -> None:
    params = [p for p in params if p.requires_grad]
    for p in params:
        p.grad = None
    loss_fn().backward()
    torch.optim.SGD([p for p in params if p.grad is not None], lr=LR).step()


def next_token_loss(logits, ids):
    vocab = logits.shape[-1]
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, vocab), ids[:, 1:].reshape(-1))


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """The training toy, and an FP32 copy whose bridge exports without rounding the updates."""
    root = tmp_path_factory.mktemp("ergo_training")
    source = et.write_toy_checkpoint(root / "toy", seed=4321, fill=unrouted_experts_fill)
    shutil.copytree(source, root / "fp32")
    tensors = {k: v.float() for k, v in et.read_checkpoint(source).items()}
    save_file(tensors, str(root / "fp32" / "model.safetensors"), metadata={"format": "pt"})
    return source, root / "fp32"


@pytest.fixture(scope="module")
def ids():
    return et.toy_input_ids(97, length=32, batch=2, seed=7)


@pytest.fixture(scope="module")
def hf_updates(checkpoints, ids):
    model = et.load_hf_reference(checkpoints[0], torch.float32).train()

    def raw_state():
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            return et.read_checkpoint(directory)

    before = raw_state()
    sgd_step(model.parameters(), lambda: next_token_loss(model(ids).logits, ids))
    return {key: tensor - before[key] for key, tensor in raw_state().items()}


@pytest.fixture(scope="module")
def megatron_updates(bridge_runtime, checkpoints, ids, megatron_single_rank):
    # The local backend, whose GEMMs bh.ieee_fp32 keeps in IEEE FP32.
    model = bh.build_model(bridge_runtime.from_hf_pretrained(str(checkpoints[0])), backend="local")
    export_bridge = bridge_runtime.from_hf_pretrained(str(checkpoints[1]))
    for chunk in model:
        chunk.train()
    before = bh.export_all(export_bridge, model)
    params = [p for chunk in model for p in chunk.parameters()]
    with bh.ieee_fp32():
        sgd_step(params, lambda: next_token_loss(bh.gpt_forward(model, ids), ids))
    after = bh.export_all(export_bridge, model)
    return {key: tensor - before[key] for key, tensor in after.items()}


def test_sgd_step_updates_match_hf(megatron_updates, hf_updates):
    """Every raw tensor's update matches HF's, and unrouted experts stay untouched on both sides."""
    assert megatron_updates.keys() == hf_updates.keys()
    failures = []
    for key, expected in sorted(hf_updates.items()):
        actual = megatron_updates[key]
        assert actual.dtype == torch.float32, f"{key}: the export rounded the update"
        scale = expected.abs().max().item()
        error = (actual.double() - expected.double()).abs().max().item()
        if error > RTOL * scale:
            failures.append(f"{key}: update differs by {error:.2e}, HF max {scale:.2e}")
        name = key.split(".", 2)[-1].removeprefix("feed_forward.")
        if name in EXPERT_AXIS:
            axis = EXPERT_AXIS[name]
            dims = [d for d in range(actual.dim()) if d != axis]
            changed = {
                side: (update.abs().amax(dim=dims) > 0).nonzero().flatten().tolist()
                for side, update in (("Megatron", actual), ("HF", expected))
            }
            excluded = unrouted(int(key.split(".")[1]))
            if changed["Megatron"] != changed["HF"] or set(excluded) & set(changed["HF"]):
                failures.append(f"{key}: updated experts {changed}, unrouted {excluded}")
    assert not failures, "\n".join(failures[:25])


# Training-only load balancing, all on at once (DeepSeek-style), on top of the next-token loss.
LOAD_BALANCING = {
    "moe_router_load_balancing_type": "seq_aux_loss",
    "moe_aux_loss_coeff": 1e-2,
    "moe_z_loss_coeff": 1e-3,
    "moe_router_bias_update_rate": 1e-3,
}


def test_load_balanced_step_updates_the_fp32_expert_bias_and_exports_it(
    bridge_runtime, checkpoints, ids, megatron_single_rank
):
    """Aux loss, z-loss and the bias update run; the updated FP32 bias exports as router_bias."""
    from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    bridge = bridge_runtime.from_hf_pretrained(str(checkpoints[0]))
    model = bh.build_model(bridge, dtype=torch.bfloat16, **LOAD_BALANCING)
    routers = {
        name: module
        for name, module in bh.unwrap(model).named_modules()
        if name.endswith(".mlp.router")
    }
    assert routers and not any(router.frozen_expert_bias for router in routers.values())
    before = {name: router.expert_bias.clone() for name, router in routers.items()}
    tracker = get_moe_metrics_tracker()
    tracker.clear()
    for chunk in model:
        chunk.train()
    try:
        loss = next_token_loss(bh.gpt_forward(model, ids), ids)
        assert torch.isfinite(loss), loss
        loss.backward()
        _update_router_expert_bias(model, bh.unwrap(model).config)
        aux = {name: entry.values.sum().item() for name, entry in tracker.metrics.items()}
    finally:
        tracker.clear()
        for chunk in model:
            chunk.eval()
    for name in ("seq_load_balancing_loss", "z_loss"):
        assert name in aux and 0 < aux[name] < float("inf"), aux
    exported = bh.export_all(bridge_runtime.from_hf_pretrained(str(checkpoints[1])), model)
    for name, router in routers.items():
        bias = router.expert_bias
        assert bias.dtype == torch.float32, f"{name}: expert_bias is {bias.dtype}"
        assert not torch.equal(bias, before[name]), f"{name}: expert_bias was not updated"
        layer = (int(name.split(".")[2]) - 1) // 2  # decoder.layers.{2i + 1}.mlp.router
        et.assert_bitwise_equal(
            exported[f"layers.{layer}.feed_forward.router_bias"], bias.cpu(), name
        )


def test_training_flop_count_matches_a_count_by_hand(
    toy_bridge, toy_hf_config, megatron_single_rank
):
    """pretrain's FLOP count, from Megatron-Core's layer estimators, equals a count written by hand.

    Megatron-Core's conventions: 2 FLOPs per multiply-add; causal attention scores L^2/2 pairs per
    sequence, of which a W-key window keeps W(L - W/2); backward costs twice the forward; the output
    head runs three matmuls. Norms, residual gates, RoPE, the router and the expert norms are not
    counted. No Ergo layer needs an estimator of its own.
    """
    from megatron.training.training import num_floating_point_operations

    hf = toy_hf_config
    batch, length = 3, 16  # longer than the toy's 4-token window
    tokens, window = batch * length, min(hf.sliding_window, length)
    h, q, kv = (
        hf.hidden_size,
        hf.num_attention_heads * hf.head_dim,
        hf.num_key_value_heads * hf.head_dim,
    )
    forward = 0.0
    for attention, mlp in zip(hf.layer_types, hf.mlp_layer_types):
        forward += 2 * tokens * h * (2 * q + 2 * kv)  # Q, K, V and output projections
        pairs = length**2 / 2 if attention == "full_attention" else window * (length - window / 2)
        forward += 4 * batch * pairs * q  # scores and weighted values
        if mlp == "dense":
            width = hf.first_dense_intermediate_size
        else:
            width = hf.num_experts_per_tok * hf.moe_intermediate_size + hf.shared_intermediate_size
        forward += 4 * tokens * h * width  # up and down projections
    expected = 3 * forward + 3 * 2 * tokens * h * hf.vocab_size

    model = bh.build_model(toy_bridge, load_weights=False)
    model_config = toy_bridge.get_model_config()
    bh.apply_settings(model_config, bh.one_rank_settings())
    flops = num_floating_point_operations(
        model_config, batch, sequence_length=length, hybrid_models=[bh.unwrap(model)]
    )
    assert flops == pytest.approx(expected, rel=1e-12)
