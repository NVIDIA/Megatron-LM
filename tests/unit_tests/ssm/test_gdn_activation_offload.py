# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration and forward-scope tests for GDN activation offloading."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from megatron.core.activation_policy.offload import fine_grained_activation_offload as offload
from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_pattern
from megatron.core.models.hybrid.hybrid_model import _validate_gdn_offload
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from megatron.core.ssm.gdn_layer_config import GDNLayerConfig
from megatron.core.transformer import TransformerConfig

_SCOPES = ["gdn_qkv", "gdn_core_attn", "gdn_out_proj"]


def _config(modules, **kwargs):
    options = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        experimental_attention_variant="gdn",
        linear_attention_freq=[1],
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        fine_grained_activation_offloading=True,
        offload_modules=modules,
    )
    options.update(kwargs)
    return TransformerConfig(**options)


@pytest.mark.parametrize("variant", ["gdn", "gated_delta_net", None])
def test_gdn_offload_scopes(variant):
    config = _config(
        _SCOPES, experimental_attention_variant=variant, is_hybrid_model=variant is None
    )
    assert config.offload_modules == _SCOPES


@pytest.mark.parametrize(
    "scope,options,match",
    [
        ("gdn_core_attn", dict(experimental_attention_variant=None), "Gated Delta Net layers"),
        ("gdn_qkv", dict(gdn_pre_gated_delta_rule_fusion=True), "gdn_pre_gated_delta_rule_fusion"),
        ("gdn_core_attn", dict(cuda_graph_impl="local"), "graphs"),
        (
            "gdn_core_attn",
            dict(recompute_granularity="selective", recompute_modules=["gdn"]),
            "whole-GDN",
        ),
        (
            "gdn_out_proj",
            dict(recompute_granularity="selective", recompute_modules=["gdn_norm_out"]),
            "gdn_norm_out",
        ),
        (
            "gdn_qkv",
            dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1),
            "whole-GDN",
        ),
    ],
)
def test_gdn_offload_conflicts(scope, options, match):
    with pytest.raises(ValueError, match=match):
        _config([scope], **options)


@pytest.mark.parametrize("freq", [1, [0, 0]])
def test_gpt_offload_requires_a_gdn_layer(freq):
    with pytest.raises(ValueError, match="Gated Delta Net layers"):
        _config(["gdn_qkv"], num_layers=2, linear_attention_freq=freq)
    _config(["gdn_qkv"], num_layers=2, linear_attention_freq=2)


def test_hybrid_gdn_offload_with_dsa_root():
    config = _config(
        ["gdn_core_attn"],
        num_layers=2,
        experimental_attention_variant="dsa",
        is_hybrid_model=True,
        add_bias_linear=False,
        dsa_kernel_backend="none",
        linear_attention_freq=None,
    )
    _validate_gdn_offload(config, parse_hybrid_pattern("GD").main_pattern or "")
    with pytest.raises(ValueError, match="hybrid model with GDN layers"):
        _validate_gdn_offload(config, "DD")
    with pytest.raises(ValueError, match="hybrid model with GDN layers"):
        _validate_gdn_offload(config, (config,))


@pytest.mark.parametrize(
    "root,layer",
    [(["gdn_core_attn"], []), ([], ["gdn_core_attn"]), (["gdn_qkv"], ["gdn_out_proj"])],
)
def test_hybrid_gdn_offload_scopes_must_match(root, layer):
    config = _config(root, is_hybrid_model=True, fine_grained_activation_offloading=bool(root))
    matching = GDNLayerConfig.from_config(config)
    _validate_gdn_offload(config, (matching,))
    other = GDNLayerConfig.from_config(
        _config(layer, is_hybrid_model=True, fine_grained_activation_offloading=bool(layer))
    )
    with pytest.raises(ValueError, match="must match the root"):
        _validate_gdn_offload(config, (matching, other))


def test_gdn_core_offload_with_pre_fusion_and_norm_recompute():
    _config(
        ["gdn_core_attn"],
        gdn_pre_gated_delta_rule_fusion=True,
        recompute_granularity="selective",
        recompute_modules=["gdn_norm_out"],
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_gdn_offload_group_order(monkeypatch, enabled):
    """Exercise both forward stages with a frozen query and a trainable key."""
    events = []

    def start(tensor, name):
        assert tensor.requires_grad
        events.append(("start", name))
        return tensor

    def commit(tensor, name, *args):
        assert tensor.requires_grad
        events.append(("commit", name))
        return tensor

    monkeypatch.setattr(offload, "fine_grained_offloading_group_start", start)
    monkeypatch.setattr(offload, "fine_grained_offloading_group_offload", commit)
    monkeypatch.setattr(offload.PipelineOffloadManager, "get_instance", MagicMock())

    # Keep the actual GDN scope boundaries, replacing the numerical kernels only.
    layer = GatedDeltaNet.__new__(GatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.config = _config(_SCOPES, fine_grained_activation_offloading=enabled)
    layer.pg_collection = SimpleNamespace(cp=None)
    layer.sp_size = 1
    layer.in_proj_split_sections = (1,)
    layer.offload_modules = layer.config.gdn_offload_modules
    layer.recompute_norm_out = False
    layer.gdn_pre_gated_delta_rule_fusion = False
    layer.in_proj = lambda x: (x, None)
    layer.pre_gated_delta_rule = lambda x, *args: (x.detach(), x, x, x, x, x)
    layer.gated_delta_rule = lambda q, k, **kwargs: (q * k, None)
    layer._gated_norm_and_a2a = lambda x, *args: x
    layer.out_proj = lambda x: (2 * x, None)

    x = torch.ones(4, 1, 1, requires_grad=True)
    norm = layer.forward_pre_attn_and_core_attn(x, None)
    out, _ = layer.forward_post_core_attn(norm)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    expected = [(event, name) for name in _SCOPES for event in ("start", "commit")]
    assert events == (expected if enabled else [])
    events.clear()
    with torch.no_grad():
        layer.forward_post_core_attn(layer.forward_pre_attn_and_core_attn(x, None))
    assert not events
