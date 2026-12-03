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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/9881ba7165616907b072dc0147fb81b9e4e9772d/tests/unit_tests/models/inkling/test_inkling2_loop_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the looped Inkling2 (Inkling 2 Mini) bridge and loop stack."""

from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version
from transformers import __version__ as _transformers_version

pytest.importorskip("transformers", minversion="5.23")

from megatron.bridge.models.conversion.model_bridge import (
    MegatronModelBridge,
    WeightConversionTask,
    get_model_bridge,
)
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.inkling import Inkling2Config, Inkling2ModelConfig
from megatron.bridge.models.inkling.inkling2_bridge import LOOP_ARCHITECTURE, Inkling2LoopBridge
from megatron.bridge.models.inkling.modeling_inkling2 import loop as loop_mod
from megatron.bridge.models.inkling.modeling_inkling2.loop import (
    Inkling2LoopStack,
    decoder_block_runs,
    loop_core_blocks,
)
from megatron.core.transformer.moe.router_replay import RouterReplayAction

_HAS_NATIVE_LOOP_CONFIG = Version(_transformers_version) >= Version("5.24")
if _HAS_NATIVE_LOOP_CONFIG:
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

pytestmark = pytest.mark.unit

TEXT = {
    "hidden_size": 64,
    "num_hidden_layers": 12,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "vocab_size": 512,
    "unpadded_vocab_size": 500,
    "d_rel": 8,
    "rel_extent": 32,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "q_bias": False,
    "o_bias": False,
    "use_value_norm_no_gamma": True,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [i for i in range(12) if i % 3 != 2],
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "sliding_window_size": 16,
    "n_layers_per_attn_res_block": 3,
    "attn_res_normalize_values": True,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 32,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": True,
    "loop_config": {
        "core_start": 3,
        "core_end": 9,
        "num_passes": 3,
        "gate_rank": 8,
        "is_varloop": False,
    },
}

# Transformers checks that the image projection's width matches the toy decoder's.
VISION = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "native_patch_size": 4,
    "text_hidden_size": TEXT["hidden_size"],
    "temporal_patch_size": 2,
}


def _make_loop_hf_config(text_overrides: dict | None = None):
    text = dict(TEXT)
    if text_overrides:
        text.update(text_overrides)
    if _HAS_NATIVE_LOOP_CONFIG:
        return Inkling2LoopConfig.from_dict(
            dict(text_config=text, vision_config=dict(VISION), architectures=[LOOP_ARCHITECTURE])
        )
    # On Transformers 5.23, Inkling2LoopConfig is not shipped yet; synthesize the same attribute shape.
    loop_cfg = dict(text["loop_config"])
    base_text = {k: v for k, v in text.items() if k != "loop_config"}
    base_text.setdefault("pre_norm_pre_affine", False)
    base_text.setdefault("final_norm_pre_affine", False)
    cfg = Inkling2Config.from_dict(
        dict(text_config=base_text, vision_config=dict(VISION), architectures=[LOOP_ARCHITECTURE])
    )
    cfg.model_type = "inkling2_loop"
    cfg.text_config.loop_config = loop_cfg
    cfg.text_config.loop_layer_index_start = loop_cfg["core_start"]
    cfg.text_config.loop_layer_index_end = loop_cfg["core_end"]
    cfg.text_config.loop_num_passes = loop_cfg["num_passes"]
    cfg.text_config.loop_gate_rank = loop_cfg["gate_rank"]
    return cfg


@pytest.fixture
def hf_config():
    return _make_loop_hf_config()


@pytest.fixture
def bridge(hf_config):
    bridge = Inkling2LoopBridge()
    bridge.hf_config = hf_config
    return bridge


def test_loop_bridge_is_registered_for_the_looped_architecture(hf_config):
    assert type(get_model_bridge(LOOP_ARCHITECTURE, hf_config)) is Inkling2LoopBridge


def test_loop_config_mapping(bridge, hf_config):
    config = bridge.hf_config_to_model_config(hf_config)
    assert isinstance(config, Inkling2ModelConfig)
    t = config.transformer
    assert (t.inkling2_loop_core_start, t.inkling2_loop_core_end) == (3, 9)
    assert (t.inkling2_loop_num_passes, t.inkling2_loop_gate_rank) == (3, 8)
    assert loop_core_blocks(t) == range(3, 9)

    # Prelude, core x 3 passes, coda: one routing per decoder-block run, in execution order.
    runs = decoder_block_runs(t, 12)
    assert len(runs) == 12 + 2 * 6
    assert runs[:4] == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert runs[9] == (3, 1)
    assert runs[-1] == (11, 0)


def test_loop_config_round_trips(bridge, hf_config):
    exported = Inkling2LoopBridge.megatron_to_hf_config(bridge.hf_config_to_model_config(hf_config))
    assert exported["architectures"] == [LOOP_ARCHITECTURE]
    assert exported["model_type"] == "inkling2_loop"

    text = exported["text_config"]
    assert text["loop_config"] == TEXT["loop_config"]
    assert (text["loop_layer_index_start"], text["loop_layer_index_end"]) == (3, 9)
    if _HAS_NATIVE_LOOP_CONFIG:
        reloaded = Inkling2LoopConfig.from_dict(exported)
        assert (
            reloaded.text_config.loop_layer_index_start,
            reloaded.text_config.loop_num_passes,
        ) == (3, 3)


def test_variable_pass_checkpoints_are_rejected():
    config = _make_loop_hf_config({"loop_config": dict(TEXT["loop_config"], is_varloop=True)})
    bridge = Inkling2LoopBridge()
    bridge.hf_config = config
    with pytest.raises(ValueError, match="is_varloop"):
        bridge.hf_config_to_model_config(config)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("inkling2_loop_core_start", 2, "whole AttnRes blocks"),
        ("inkling2_loop_core_end", 13, "whole AttnRes blocks"),
        ("inkling2_loop_gate_rank", 0, "gate_rank"),
        ("pipeline_model_parallel_size", 2, "pipeline or context"),
        ("context_parallel_size", 2, "pipeline or context"),
    ],
)
def test_finalize_rejects_invalid_loops(bridge, hf_config, field, value, message):
    config = bridge.hf_config_to_model_config(hf_config)
    setattr(config.transformer, field, value)
    with pytest.raises(ValueError, match=message):
        config.finalize()


def test_loop_mappings(bridge):
    mappings = {mapping.megatron_param: mapping for mapping in bridge.mapping_registry().mappings}
    # Core block 3: attn / k / v controllers on Hybrid layer 6 (attention), mlp on layer 7 (MoE).
    for module, layer in (("attn", 6), ("k", 6), ("v", 6), ("mlp", 7)):
        mapping = mappings[f"decoder.layers.{layer}.controllers.{module}.down_weight"]
        assert isinstance(mapping, ReplicatedMapping)
        assert mapping.hf_param == f"model.llm.layers.3.controllers.{module}.down_weight"
    assert (
        mappings["decoder.layers.17.controllers.mlp.gain_weight"].hf_param
        == "model.llm.layers.8.controllers.mlp.gain_weight"
    )
    # Blocks outside the core have none.
    assert not any(
        name.startswith(("decoder.layers.4.controllers", "decoder.layers.18.controllers"))
        for name in mappings
    )
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        assert mappings[f"decoder.loop_queries.{name}"].hf_param == f"model.llm.{name}"
    # The unlooped mappings are all still there.
    assert (
        mappings["decoder.layers.23.output_res_query"].hf_param == "model.llm.attn_res.output_query"
    )


def test_plain_export_keeps_loop_queries_in_float32(bridge, monkeypatch):
    """Plain BF16 export preserves FP32 cross-pass queries and casts controller weights to BF16."""
    float32 = [
        "decoder.layers.2.attn_res_query",
        "decoder.layers.1.mlp_res_query",
        "decoder.layers.23.output_res_query",
        "decoder.layers.1.mlp.router.expert_bias",
        "decoder.loop_queries.middle_cycle_cross_pass_queries",
        "decoder.loop_queries.middle_cycle_cross_pass_kv_queries",
    ]
    cast = [
        "decoder.layers.6.controllers.attn.down_weight",
        "decoder.layers.6.controllers.attn.gain_weight",
        "decoder.layers.6.controllers.attn.forget_weight",
        "decoder.layers.7.controllers.mlp.down_weight",
    ]

    def build(self, hf_pretrained, megatron_model, weight_dtype=None, **kwargs):
        return [
            WeightConversionTask(
                param_name=name, global_param_name=name, mapping=None, weight_dtype=weight_dtype
            )
            for name in float32 + cast
        ]

    monkeypatch.setattr(MegatronModelBridge, "build_conversion_tasks", build)

    plain = Inkling2LoopBridge().build_conversion_tasks(None, [], torch.bfloat16)
    default = Inkling2LoopBridge().build_conversion_tasks(None, [])

    assert {task.global_param_name: task.weight_dtype for task in plain} == {
        **dict.fromkeys(float32, torch.float32),
        **dict.fromkeys(cast, torch.bfloat16),
    }
    assert {task.weight_dtype for task in default} == {None}

    megatron_params = [m.megatron_param for m in bridge.mapping_registry().mappings]
    for suffix in Inkling2LoopBridge.FLOAT32_PARAM_SUFFIXES:
        assert any(name.endswith(suffix) for name in megatron_params), suffix


class _ToyAttnLayer(torch.nn.Module):
    """Minimal attention layer matching the packed AttnRes state transitions."""

    def __init__(self, hidden: int, starts_block: bool, scale: float) -> None:
        super().__init__()
        self.hidden = hidden
        self.starts_block = starts_block
        self.weight = torch.nn.Parameter(torch.full((hidden,), scale))

    def forward(self, hidden_states, *, loop_bank=None, loop_queries=None, **kwargs):
        del kwargs
        h = self.hidden
        partial, bank = hidden_states[..., :h], hidden_states[..., h:]
        out = partial * self.weight
        if loop_bank is not None:
            bank_mean = loop_bank.unflatten(-1, (-1, h)).mean(dim=-2)
            out = out + bank_mean * loop_queries[0]
        if self.starts_block:
            return torch.cat((out, bank, partial), dim=-1), None
        return torch.cat((partial, out, bank), dim=-1), None


class _ToyMoELayer(torch.nn.Module):
    """Minimal MoE layer recording replay slices and honoring ``apply_output_res``."""

    def __init__(self, hidden: int, starts_block: bool, is_last_block: bool, scale: float) -> None:
        super().__init__()
        self.hidden = hidden
        self.starts_block = starts_block
        self.is_last_block = is_last_block
        self.weight = torch.nn.Parameter(torch.full((hidden,), scale))
        self.seen_replay: list[torch.Tensor | None] = []
        self.seen_apply_output_res: list[bool] = []
        self.seen_bank_blocks: list[int] = []
        self.mlp = SimpleNamespace(
            router=SimpleNamespace(
                router_replay=SimpleNamespace(
                    router_replay_action=None, target_topk_idx=None, replay_backward_list=[]
                )
            )
        )

    def forward(
        self,
        hidden_states,
        *,
        loop_bank=None,
        loop_queries=None,
        replay_topk_idx=None,
        apply_output_res: bool = True,
        **kwargs,
    ):
        del kwargs
        h = self.hidden
        self.seen_replay.append(replay_topk_idx)
        self.seen_apply_output_res.append(apply_output_res)
        if loop_bank is not None:
            self.seen_bank_blocks.append(loop_bank.shape[-1] // h)
        if self.starts_block:
            attn, bank = hidden_states[..., :h], hidden_states[..., h:]
            partial = attn + attn * self.weight
        else:
            partial, attn, bank = (
                hidden_states[..., :h],
                hidden_states[..., h : 2 * h],
                hidden_states[..., 2 * h :],
            )
            partial = partial + attn + attn * self.weight
        if loop_bank is not None:
            bank_mean = loop_bank.unflatten(-1, (-1, h)).mean(dim=-2)
            partial = partial + bank_mean * loop_queries[3]
        if self.is_last_block and apply_output_res:
            return partial + bank.unflatten(-1, (-1, h)).mean(dim=-2), None
        return torch.cat((partial, bank), dim=-1), None


class _ToyLoopQueries(torch.nn.Module):
    def __init__(self, core_start: int, n_core: int, hidden: int) -> None:
        super().__init__()
        self.core_start = core_start
        self.queries = torch.nn.Parameter(
            torch.linspace(0.05, 0.25, n_core * 4 * hidden).reshape(n_core, 4, hidden)
        )

    def for_block(self, block: int) -> torch.Tensor:
        return self.queries[block - self.core_start]


def _make_toy_stack(
    *,
    num_blocks: int,
    block_size: int,
    core_start: int,
    core_end: int,
    num_passes: int,
    hidden: int = 4,
    recompute_granularity: str | None = None,
    recompute_method: str | None = None,
    recompute_num_layers: int | None = None,
    distribute_saved_activations: bool = False,
):
    layers = torch.nn.ModuleList()
    for b in range(num_blocks):
        starts = b % block_size == 0
        layers.append(_ToyAttnLayer(hidden, starts, scale=0.1 * (b + 1)))
        layers.append(
            _ToyMoELayer(hidden, starts, is_last_block=(b == num_blocks - 1), scale=0.05 * (b + 1))
        )
    config = SimpleNamespace(
        hidden_size=hidden,
        num_layers=2 * num_blocks,
        inkling2_attn_res_block_size=block_size,
        inkling2_loop_core_start=core_start,
        inkling2_loop_core_end=core_end,
        inkling2_loop_num_passes=num_passes,
        recompute_granularity=recompute_granularity,
        recompute_method=recompute_method,
        recompute_num_layers=recompute_num_layers,
        distribute_saved_activations=distribute_saved_activations,
    )
    stack = SimpleNamespace(
        config=config,
        layers=layers,
        loop_queries=_ToyLoopQueries(core_start, core_end - core_start, hidden),
        pre_process=True,
        post_process=True,
        post_layer_norm=False,
        training=True,
        pg_collection=SimpleNamespace(tp=None),
    )
    return stack


def test_loop_stack_defers_final_attnres_when_core_reaches_last_block():
    """When core_end == num_blocks (empty coda), only the final pass collapses via output_res_query."""
    # 6 blocks, block_size=2 -> prelude [0, 2), core [2, 6) (2 AttnRes blocks), empty coda.
    stack = _make_toy_stack(num_blocks=6, block_size=2, core_start=2, core_end=6, num_passes=2)
    x = torch.randn(3, 1, 4, requires_grad=True)

    out = Inkling2LoopStack.forward(stack, x, attention_mask=None)

    assert out.shape == (3, 1, 4)
    last_moe = stack.layers[-1]
    assert last_moe.seen_apply_output_res == [False, True]
    # Core produced 2 AttnRes blocks ([2, 4) completed + [4, 6) partial), so pass 1 bank has 2 blocks.
    assert last_moe.seen_bank_blocks == [2]
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert (
        stack.loop_queries.queries.grad is not None
        and stack.loop_queries.queries.grad.abs().sum() > 0
    )


@pytest.mark.parametrize("recompute_method", ["uniform", "block"])
def test_loop_stack_distribute_saved_activations_preserves_prelude(monkeypatch, recompute_method):
    """Checkpoint input sharding under distribute_saved_activations must not mutate the shared prelude."""

    class _ShardingCheckpoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fn, *args):
            ctx.fn = fn
            with torch.no_grad():
                out = fn(*args)
            # Mirror CheckpointFunction's in-place 1D sharding of args[0].
            ctx.orig_shape = args[0].data.shape
            ctx.full_data = args[0].data.clone()
            args[0].data = args[0].data.reshape(-1)[: args[0].numel() // 2].clone()
            ctx.save_for_backward(*args)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            inputs = ctx.saved_tensors
            inputs[0].data = ctx.full_data.view(ctx.orig_shape)
            detached = tuple(t.detach().requires_grad_(t.requires_grad) for t in inputs)
            with torch.enable_grad():
                out = ctx.fn(*detached)
            torch.autograd.backward(out, grad_out)
            return (None,) + tuple(t.grad for t in detached)

    def fake_checkpoint(fn, config, tp_group, *args, distribute_saved_activations=False):
        if distribute_saved_activations:
            return _ShardingCheckpoint.apply(fn, *args)
        return fn(*args)

    monkeypatch.setattr(loop_mod, "precision_aware_checkpoint", fake_checkpoint)

    torch.manual_seed(0)
    x_ref = torch.randn(2, 1, 4, requires_grad=True)
    x_dist = x_ref.detach().clone().requires_grad_(True)

    ref_stack = _make_toy_stack(num_blocks=6, block_size=2, core_start=2, core_end=4, num_passes=3)
    dist_stack = _make_toy_stack(
        num_blocks=6,
        block_size=2,
        core_start=2,
        core_end=4,
        num_passes=3,
        recompute_granularity="full",
        recompute_method=recompute_method,
        recompute_num_layers=6,
        distribute_saved_activations=True,
    )

    ref_out = Inkling2LoopStack.forward(ref_stack, x_ref, attention_mask=None)
    dist_out = Inkling2LoopStack.forward(dist_stack, x_dist, attention_mask=None)
    torch.testing.assert_close(dist_out, ref_out)

    grad_out = torch.randn_like(ref_out)
    ref_out.backward(grad_out)
    dist_out.backward(grad_out)

    torch.testing.assert_close(x_dist.grad, x_ref.grad)
    torch.testing.assert_close(
        dist_stack.loop_queries.queries.grad, ref_stack.loop_queries.queries.grad
    )


def test_loop_stack_per_pass_router_replay(monkeypatch):
    """Each core pass receives its own [tokens, topk] replay slice and clears the backward queue."""

    def fake_checkpoint(fn, config, tp_group, *args, distribute_saved_activations=False):
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)

    monkeypatch.setattr(loop_mod, "precision_aware_checkpoint", fake_checkpoint)

    stack = _make_toy_stack(
        num_blocks=6,
        block_size=2,
        core_start=2,
        core_end=4,
        num_passes=3,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=2,
    )
    for idx, layer in enumerate(stack.layers):
        if not isinstance(layer, _ToyMoELayer):
            continue
        block = idx // 2
        runs = 3 if 2 <= block < 4 else 1
        target = torch.arange(runs * 4, dtype=torch.long).reshape(runs, 2, 2) + 100 * block
        replay = layer.mlp.router.router_replay
        replay.router_replay_action = RouterReplayAction.REPLAY_FORWARD
        replay.target_topk_idx = target
        replay.replay_backward_list = [target]

    x = torch.randn(2, 1, 4, requires_grad=True)
    out = Inkling2LoopStack.forward(stack, x, attention_mask=None)
    out.sum().backward()

    # Core MoE block 2 (layer 5): forward saw passes 0, 1, 2; recompute backward replayed 2, 1, 0.
    core_moe = stack.layers[5]
    assert core_moe.mlp.router.router_replay.replay_backward_list == []
    assert len(core_moe.seen_replay) == 6
    for p in range(3):
        torch.testing.assert_close(
            core_moe.seen_replay[p], core_moe.mlp.router.router_replay.target_topk_idx[p]
        )
    # Recompute backward replayed the exact same three per-pass slices (in reverse chunk order).
    for p in range(3):
        torch.testing.assert_close(
            core_moe.seen_replay[3 + p], core_moe.mlp.router.router_replay.target_topk_idx[2 - p]
        )
