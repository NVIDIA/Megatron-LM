# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for static per-layer activation recomputation policy and mixed execution."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.core.activation_policy.recompute.policy import (
    LayerMetadata,
    LayerRecomputePolicy,
    LayerSelector,
    RecomputePolicyConfig,
    RecomputeRule,
    apply_layer_recompute_policy_to_config,
    format_recompute_policy_summary,
    resolve_recompute_policy,
)
from megatron.core.transformer.transformer_config import TransformerConfig


def _base_config_kwargs(**overrides):
    kwargs = dict(
        num_layers=8,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        cuda_graph_impl="none",
        attention_backend="unfused",
    )
    kwargs.update(overrides)
    return kwargs


class TestRecomputePolicySchemaAndResolver:
    """Pure-Python / CPU unit tests for schema validation, resolution, and config guards."""

    def test_policy_invariants(self):
        assert LayerRecomputePolicy() == LayerRecomputePolicy(mode="none", modules=())
        assert LayerRecomputePolicy(mode="full") == LayerRecomputePolicy(mode="full", modules=())
        sel = LayerRecomputePolicy(mode="selective", modules=("mlp", "layernorm", "mlp"))
        assert sel.modules == ("mlp", "layernorm")

        with pytest.raises(ValueError, match="at least one module"):
            LayerRecomputePolicy(mode="selective", modules=())
        with pytest.raises(ValueError, match="cannot specify selective modules"):
            LayerRecomputePolicy(mode="full", modules=("mlp",))
        with pytest.raises(ValueError, match="cannot specify selective modules"):
            LayerRecomputePolicy(mode="none", modules=("mlp",))
        with pytest.raises(ValueError, match="Invalid recompute policy mode"):
            LayerRecomputePolicy(mode="offload")  # type: ignore[arg-type]

    def test_selector_validation(self):
        with pytest.raises(TypeError):
            LayerSelector(pp_ranks=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="step cannot be 0"):
            LayerSelector(global_layers="0:4:0")
        with pytest.raises(ValueError, match="cannot be empty"):
            LayerSelector(local_layers=[])
        with pytest.raises(ValueError, match="empty"):
            LayerSelector(layer_types="")

    def test_resolver_precedence_non_contiguous_and_pp_vpp(self):
        # 2 PP ranks x 2 VP stages x 2 layers per chunk = 8 global layers (alternating attn/moe).
        layers = [
            LayerMetadata(0, 0, pp_rank=0, vp_stage=0, layer_type="attention"),
            LayerMetadata(1, 1, pp_rank=0, vp_stage=0, layer_type="moe"),
            LayerMetadata(2, 0, pp_rank=1, vp_stage=0, layer_type="attention"),
            LayerMetadata(3, 1, pp_rank=1, vp_stage=0, layer_type="moe"),
            LayerMetadata(4, 0, pp_rank=0, vp_stage=1, layer_type="attention"),
            LayerMetadata(5, 1, pp_rank=0, vp_stage=1, layer_type="moe"),
            LayerMetadata(6, 0, pp_rank=1, vp_stage=1, layer_type="attention"),
            LayerMetadata(7, 1, pp_rank=1, vp_stage=1, layer_type="moe"),
        ]
        cfg = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                # Non-contiguous full layers by explicit global indices
                RecomputeRule(
                    LayerSelector(global_layers=(0, 3, 5)), LayerRecomputePolicy(mode="full")
                ),
                # Selective MLP on all attention layers in pp_rank=0
                RecomputeRule(
                    LayerSelector(pp_ranks=0, layer_types="attention"),
                    LayerRecomputePolicy(mode="selective", modules=("core_attn",)),
                ),
                # Last-match-wins: restore global layer 0 back to full
                RecomputeRule(LayerSelector(global_layers=0), LayerRecomputePolicy(mode="full")),
                # Last matched moe layer per chunk in pp_rank=1, vp_stage=1
                RecomputeRule(
                    LayerSelector(pp_ranks=1, vp_stages=1, layer_types="moe", matched_layers="-1:"),
                    LayerRecomputePolicy(mode="selective", modules=("moe",)),
                ),
            ),
        )
        resolved = resolve_recompute_policy(cfg, layers, total_num_layers=8, pp_size=2, vp_size=2)
        assert [p.mode for p in resolved] == [
            "full",  # 0: restored to full
            "none",  # 1: default
            "none",  # 2: default
            "full",  # 3: non-contiguous full
            "selective",  # 4: pp=0 attention
            "full",  # 5: non-contiguous full
            "none",  # 6: default
            "selective",  # 7: pp=1 vp=1 last moe
        ]
        assert resolved[4].modules == ("core_attn",)
        assert resolved[7].modules == ("moe",)

        summary = format_recompute_policy_summary(layers, resolved)
        assert "pp=0 vp=0" in summary
        assert "0:F" in summary
        assert "7:S(moe)" in summary

    def test_resolver_uneven_and_empty_stage(self):
        cfg = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                RecomputeRule(
                    LayerSelector(global_layers="-2:"),
                    LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                ),
            ),
        )
        assert resolve_recompute_policy(cfg, (), total_num_layers=6, pp_size=3, vp_size=1) == ()

        # Stage 2 holds only 1 uneven trailing layer (global idx 5).
        stage2 = [LayerMetadata(5, 0, pp_rank=2, vp_stage=0, layer_type="dense")]
        res = resolve_recompute_policy(cfg, stage2, total_num_layers=6, pp_size=3, vp_size=1)
        assert res == (LayerRecomputePolicy(mode="selective", modules=("mlp",)),)

    def test_transformer_config_mutual_exclusion_and_guards(self):
        policy = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                RecomputeRule(LayerSelector(global_layers=0), LayerRecomputePolicy(mode="full")),
                RecomputeRule(
                    LayerSelector(global_layers=1),
                    LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                ),
            ),
        )
        cfg = TransformerConfig(**_base_config_kwargs(recompute_policy=policy))
        assert cfg.recompute_policy is policy
        assert cfg.recompute_granularity is None

        # Legacy fields must be rejected when recompute_policy is set.
        with pytest.raises(ValueError, match="legacy recompute settings"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy, recompute_granularity="selective")
            )
        with pytest.raises(ValueError, match="legacy recompute settings"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy, recompute_modules=["mlp"])
            )
        with pytest.raises(ValueError, match="legacy recompute settings"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy, distribute_saved_activations=True)
            )
        # Unsupported v1 features fail fast.
        with pytest.raises(ValueError, match="cuda_graph_impl"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy, cuda_graph_impl="local")
            )
        with pytest.raises(ValueError, match="Invalid choices"):
            TransformerConfig(
                **_base_config_kwargs(
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="selective", modules=("nonexistent",))
                    )
                )
            )
        with pytest.raises(ValueError, match="block- or shortcut-scoped modules"):
            TransformerConfig(
                **_base_config_kwargs(
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="selective", modules=("mhc",))
                    )
                )
            )

    def test_projection_does_not_mutate_base_config_and_sets_projected_fields(self):
        policy = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                RecomputeRule(LayerSelector(global_layers=0), LayerRecomputePolicy(mode="full")),
                RecomputeRule(
                    LayerSelector(global_layers=1),
                    LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                ),
            ),
        )
        base = TransformerConfig(**_base_config_kwargs(recompute_policy=policy))
        p_full = apply_layer_recompute_policy_to_config(
            base, LayerRecomputePolicy(mode="full"), clone=True
        )
        p_sel = apply_layer_recompute_policy_to_config(
            base, LayerRecomputePolicy(mode="selective", modules=("mlp",)), clone=True
        )
        p_none = apply_layer_recompute_policy_to_config(
            base, LayerRecomputePolicy(mode="none"), clone=True
        )
        assert base.recompute_policy is policy
        assert base.recompute_granularity is None
        assert p_full.recompute_granularity == "full"
        assert p_full.recompute_method == "block"
        assert p_full.recompute_num_layers == 1
        assert p_sel.recompute_granularity == "selective"
        assert p_sel.recompute_modules == ["mlp"]
        assert p_none.recompute_granularity is None
        assert p_none.recompute_modules == []

    def test_cli_excludes_recompute_policy(self):
        import argparse

        from megatron.training.arguments import _add_network_size_args

        parser = argparse.ArgumentParser()
        _add_network_size_args(parser)
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        assert "--recompute-policy" not in option_strings

    def test_mfsdp_v2_rejects_recompute_policy(self):
        from megatron.core.distributed.distributed_data_parallel_config import (
            DistributedDataParallelConfig,
        )
        from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2

        cfg = TransformerConfig(**_base_config_kwargs(recompute_policy=RecomputePolicyConfig()))
        ddp_cfg = DistributedDataParallelConfig()
        pg = SimpleNamespace(dp_cp=object())
        with pytest.raises(ValueError, match="recompute_policy"):
            FullyShardedDataParallelV2._validate_config(
                cfg, ddp_cfg, torch.nn.Linear(4, 4), pg, False
            )

    def test_heterogeneous_config_preserves_recompute_policy_across_asdict(self, tmp_path):
        import json

        from megatron.core.transformer.heterogeneous.heterogeneous_config import (
            HeterogeneousTransformerConfig,
        )

        hf_cfg = {
            "block_configs": [
                {"attention": {"n_heads_in_group": 1}, "ffn": {"ffn_mult": 2}},
                {"attention": {"n_heads_in_group": 1}, "ffn": {"ffn_mult": 2}},
            ]
        }
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps(hf_cfg))
        policy = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                RecomputeRule(LayerSelector(global_layers=0), LayerRecomputePolicy(mode="full")),
            ),
        )
        hcfg = HeterogeneousTransformerConfig(
            **_base_config_kwargs(
                num_layers=2,
                heterogeneous_layers_config_path=str(cfg_file),
                recompute_policy=policy,
            )
        )
        layer_cfg = hcfg.get_config_for_layer(1)
        assert isinstance(layer_cfg, TransformerConfig)
        assert layer_cfg.recompute_policy is None
        assert hcfg.recompute_policy is policy

    def test_checkpointed_forward_non_contiguous_cpu_routing(self, monkeypatch):
        """Exercise checkpointed_forward mixed F/S/N dispatch, extraction, and frozen fallback."""
        from megatron.core.activation_policy.recompute import recompute as recompute_mod

        ckpt_calls: list[int] = []
        layer_calls = [0, 0, 0, 0]

        class _DummyLayer(torch.nn.Module):
            def __init__(self, idx: int):
                super().__init__()
                self.layer_number = idx + 1
                self.idx = idx
                self.scale = torch.nn.Parameter(torch.tensor(1.0 + 0.1 * idx))

            def forward(self, hidden_states, **kwargs):
                layer_calls[self.idx] += 1
                return hidden_states * self.scale, kwargs.get("context")

        def _fake_ckpt(fn, config, tp_group, *args, **kwargs):
            # Record which layer got checkpointed by running twice (forward + simulated replay).
            ckpt_calls.append(1)
            return fn(*args)

        monkeypatch.setattr(recompute_mod, "precision_aware_checkpoint", _fake_ckpt)

        class _DummyBlock:
            def __init__(self):
                self.config = TransformerConfig(**_base_config_kwargs(num_layers=4))
                self.layers = torch.nn.ModuleList([_DummyLayer(i) for i in range(4)])
                self.num_layers_per_pipeline_rank = 4
                self.pg_collection = SimpleNamespace(tp=None)

        blk = _DummyBlock()
        policies = (
            LayerRecomputePolicy(mode="selective", modules=("mlp",)),
            LayerRecomputePolicy(mode="full"),
            LayerRecomputePolicy(mode="none"),
            LayerRecomputePolicy(mode="full"),
        )
        x = torch.randn(4, 2, 8, requires_grad=True)
        out, mids = recompute_mod.checkpointed_forward(
            blk,
            hidden_states=x,
            extract_layer_indices={0, 1, 2, 3},
            layer_offset=0,
            layer_recompute_policies=policies,
        )
        assert len(ckpt_calls) == 2  # only layers 1 and 3 hit precision_aware_checkpoint
        assert layer_calls == [1, 1, 1, 1]
        assert len(mids) == 4
        assert out.shape == x.shape

        # Frozen input: layer 1 (full) must fall back to eager without shifting to layer 2!
        ckpt_calls.clear()
        x_frozen = torch.randn(4, 2, 8, requires_grad=False)
        recompute_mod.checkpointed_forward(
            blk, hidden_states=x_frozen, layer_recompute_policies=policies
        )
        # Layer 0 has requires_grad=True output because self.scale is trainable, so layer 1 sees
        # requires_grad=True! Freeze layer 0 too to verify exact non-migrating fallback on layer 1.
        blk.layers[0].scale.requires_grad_(False)
        blk.layers[1].scale.requires_grad_(False)
        ckpt_calls.clear()
        recompute_mod.checkpointed_forward(
            blk,
            hidden_states=x_frozen,
            layer_recompute_policies=(
                LayerRecomputePolicy(mode="none"),
                LayerRecomputePolicy(mode="full"),
                LayerRecomputePolicy(mode="none"),
                LayerRecomputePolicy(mode="full"),
            ),
        )
        # Layer 1 skipped checkpoint due to frozen input; layer 2 stayed eager (no migration!);
        # layer 3 still checkpointed because layer 2's trainable scale restored requires_grad=True!
        assert len(ckpt_calls) == 1

    def test_real_gpt_dense_and_moe_spec_detection_and_capability_guards(self, monkeypatch):
        """Verify standard GPT partial(MoELayer, ...) specs resolve as 'moe', not 'dense'."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_decoder_layer_specs,
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.transformer import transformer_block as tb_mod

        cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=4,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_layer_freq=[0, 1, 0, 1],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="full"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(layer_types="moe"),
                            LayerRecomputePolicy(mode="selective", modules=("moe_act",)),
                        ),
                    ),
                ),
            )
        )
        layer_specs = get_gpt_decoder_layer_specs(cfg, use_transformer_engine=False)
        assert len(layer_specs) == 4
        block_spec = tb_mod.TransformerBlockSubmodules(layer_specs=layer_specs, layer_norm=None)

        built_configs = []

        class _StubLayer(torch.nn.Module):
            def __init__(self, config, layer_number, **kwargs):
                super().__init__()
                self.config = config
                self.layer_number = layer_number

        def _stub_build_module(spec, *, config, layer_number, **kwargs):
            built_configs.append(config)
            return _StubLayer(config=config, layer_number=layer_number)

        monkeypatch.setattr(tb_mod, "build_module", _stub_build_module)
        monkeypatch.setattr(tb_mod, "get_transformer_layer_offset", lambda *a, **kw: 0)

        blk = object.__new__(tb_mod.TransformerBlock)
        torch.nn.Module.__init__(blk)
        blk.config = cfg
        blk.submodules = block_spec
        blk.pg_collection = SimpleNamespace(pp=None, tp=None)
        blk.vp_stage = None
        blk.name = None
        blk.post_layer_norm = False
        blk.post_process = False
        blk._build_layers()

        assert [p.mode for p in blk.layer_recompute_policies] == [
            "full",
            "selective",
            "full",
            "selective",
        ]
        assert [p.modules for p in blk.layer_recompute_policies] == [
            (),
            ("moe_act",),
            (),
            ("moe_act",),
        ]
        assert [c.recompute_granularity for c in built_configs] == [
            "full",
            "selective",
            "full",
            "selective",
        ]

        # Also verify real TE MoE spec (partial(MoELayer, submodules=MoESubmodules(...))).
        te_moe_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=4, moe_grouped_gemm=True
        )
        built_configs.clear()
        blk.submodules = tb_mod.TransformerBlockSubmodules(
            layer_specs=[te_moe_spec], layer_norm=None
        )
        blk.config = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="full"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(layer_types="moe"),
                            LayerRecomputePolicy(mode="selective", modules=("moe_act",)),
                        ),
                    ),
                ),
            )
        )
        blk._build_layers()
        assert blk.layer_recompute_policies == (
            LayerRecomputePolicy(mode="selective", modules=("moe_act",)),
        )

        # Verify dense layer rejecting 'moe_act' and MoE layer rejecting 'mlp'.
        blk.submodules = block_spec
        bad_dense_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=4,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_layer_freq=[0, 1, 0, 1],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("moe_act",))
                ),
            )
        )
        blk.config = bad_dense_cfg
        with pytest.raises(ValueError, match="not valid for dense layer 0"):
            blk._build_layers()

        bad_moe_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=4,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_layer_freq=[0, 1, 0, 1],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("mlp",))
                ),
            )
        )
        blk.config = bad_moe_cfg
        with pytest.raises(ValueError, match="not valid for MoE layer 1"):
            blk._build_layers()

    def test_gdn_validation_regressions(self):
        """Ensure _validate_recompute_settings imports is_gated_delta_net_variant cleanly."""
        # Valid non-hybrid GDN config must pass (no NameError).
        cfg_gdn = TransformerConfig(
            **_base_config_kwargs(
                experimental_attention_variant="gdn",
                linear_attention_freq=2,
                recompute_granularity="selective",
                recompute_modules=["gdn_norm_out"],
            )
        )
        assert cfg_gdn.recompute_modules == ["gdn_norm_out"]

        # Invalid non-GDN config must raise ValueError (not NameError).
        with pytest.raises(ValueError, match="GDN-family layers"):
            TransformerConfig(
                **_base_config_kwargs(
                    recompute_granularity="selective", recompute_modules=["gdn_norm_out"]
                )
            )
        with pytest.raises(ValueError, match="GDN-family layers"):
            TransformerConfig(
                **_base_config_kwargs(recompute_granularity="selective", recompute_modules=["gdn"])
            )

        # KDA variant and hybrid model must pass.
        cfg_kda = TransformerConfig(
            **_base_config_kwargs(
                experimental_attention_variant="kda",
                recompute_granularity="selective",
                recompute_modules=["gdn"],
            )
        )
        assert cfg_kda.recompute_modules == ["gdn"]

        cfg_hybrid = TransformerConfig(
            **_base_config_kwargs(
                is_hybrid_model=True,
                recompute_granularity="selective",
                recompute_modules=["gdn_norm_out"],
            )
        )
        assert cfg_hybrid.recompute_modules == ["gdn_norm_out"]

    def test_checkpointed_forward_legacy_positional_signature_and_non_tensor_bias(
        self, monkeypatch
    ):
        """Verify legacy 9-positional-arg call preserves exact bindings and non-Tensor bias."""
        from megatron.core.activation_policy.recompute import recompute as recompute_mod

        captured = {}

        def _fake_ckpt(fn, config, tp_group, *args, **kwargs):
            # Ensure every positional tensor arg passed to save_for_backward is Tensor or None.
            for idx, arg in enumerate(args):
                assert arg is None or isinstance(
                    arg, torch.Tensor
                ), f"Non-tensor arg {idx} leaked into checkpoint args: {arg!r}"
            captured["num_args"] = len(args)
            return fn(*args)

        monkeypatch.setattr(recompute_mod, "precision_aware_checkpoint", _fake_ckpt)

        class _CaptureLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_number = 1

            def forward(self, hidden_states, **kwargs):
                captured["layer_kwargs"] = kwargs
                return hidden_states, kwargs.get("context")

        blk = SimpleNamespace(
            config=TransformerConfig(
                **_base_config_kwargs(
                    num_layers=1,
                    recompute_granularity="full",
                    recompute_method="uniform",
                    recompute_num_layers=1,
                )
            ),
            layers=torch.nn.ModuleList([_CaptureLayer()]),
            num_layers_per_pipeline_rank=1,
            pg_collection=SimpleNamespace(tp=None),
        )
        x = torch.randn(2, 2, 4, requires_grad=True)
        # Legacy positional signature: (block, x, mask, ctx, ctx_mask, rope, bias, packed, use_inner_quant)
        recompute_mod.checkpointed_forward(blk, x, None, None, None, None, None, None, False)
        assert captured["layer_kwargs"]["rotary_pos_cos_sin"] is None
        assert captured["layer_kwargs"]["attention_bias"] is None

        # Non-Tensor attention_bias must NOT be passed into checkpoint tensor args.
        sentinel_bias = {"custom": "bias"}
        recompute_mod.checkpointed_forward(
            blk, x, None, None, None, None, sentinel_bias, None, False
        )
        assert captured["layer_kwargs"]["attention_bias"] is sentinel_bias

    def test_legacy_full_recompute_preserves_11_kwarg_gemma4_ple_contract(self, monkeypatch):
        """Legacy recompute_granularity='full' must only pass the original 11 kwargs."""
        from megatron.core.transformer import transformer_block as tb_mod

        seen_kwargs = {}

        def _strict_gemma4_ple_hook(
            block,
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb,
            attention_bias,
            packed_seq_params,
            use_inner_quantization_context,
            padding_mask=None,
            extract_layer_indices=None,
            layer_offset=0,
        ):
            seen_kwargs["called"] = True
            return hidden_states

        monkeypatch.setattr(tb_mod, "checkpointed_forward", _strict_gemma4_ple_hook)
        monkeypatch.setattr(tb_mod, "get_transformer_layer_offset", lambda *a, **kw: 0)

        blk = object.__new__(tb_mod.TransformerBlock)
        torch.nn.Module.__init__(blk)
        blk.config = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                recompute_granularity="full",
                recompute_method="uniform",
                recompute_num_layers=1,
            )
        )
        blk.pg_collection = SimpleNamespace(pp=None, tp=None)
        blk.vp_stage = None
        blk.pre_process = True
        blk.post_process = False
        blk.post_layer_norm = False
        blk.final_layernorm = None
        blk.layers = torch.nn.ModuleList([])
        blk.mhc_recompute_enabled = False
        blk.layer_recompute_policies = None
        blk._has_full_recompute_policy = False
        blk.train()

        x = torch.randn(2, 2, 4, requires_grad=True)
        out = blk.forward(x, attention_mask=None)
        assert seen_kwargs["called"] is True
        assert out.shape == x.shape

    def test_post_projection_offload_te_mok_and_shortcut_conflicts(self, monkeypatch):
        """Verify offload, TE megakernel, MOK, and shortcut checks run after policy projection."""
        from megatron.core.transformer import transformer_config as tc_mod

        policy_moe = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="selective", modules=("moe",))
        )
        # Post-projection conflict: selective("moe") + offload_modules=["expert_fc1"]
        cfg_offload = TransformerConfig(
            **_base_config_kwargs(
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                fine_grained_activation_offloading=True,
                offload_modules=["expert_fc1"],
                recompute_policy=policy_moe,
            )
        )
        with pytest.raises(AssertionError, match="Cannot offload"):
            apply_layer_recompute_policy_to_config(
                cfg_offload, LayerRecomputePolicy(mode="selective", modules=("moe",))
            )

        # Post-projection conflict: gdp_in_proj + gdp_qkv offload
        cfg_gdp = TransformerConfig(
            **_base_config_kwargs(
                fine_grained_activation_offloading=True,
                offload_modules=["gdp_qkv"],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("gdp_in_proj",))
                ),
            )
        )
        with pytest.raises(ValueError, match="gdp_qkv"):
            apply_layer_recompute_policy_to_config(
                cfg_gdp, LayerRecomputePolicy(mode="selective", modules=("gdp_in_proj",))
            )

        # Post-projection conflict: valid TE megakernel base + selective("moe_act") / full+offload
        orig_is_te_min_version = tc_mod.is_te_min_version
        with monkeypatch.context() as mp:
            mp.setattr(
                tc_mod,
                "is_te_min_version",
                lambda version, *a, **kw: (
                    True if version == "2.14.0" else orig_is_te_min_version(version, *a, **kw)
                ),
            )
            cfg_te_moe = TransformerConfig(
                **_base_config_kwargs(
                    num_moe_experts=4,
                    moe_ffn_hidden_size=256,
                    moe_grouped_gemm=True,
                    moe_megakernel_backend="te",
                    expert_model_parallel_size=2,
                    activation_func=torch.nn.functional.silu,
                    moe_single_grouped_weight=True,
                    fine_grained_activation_offloading=True,
                    offload_modules=["fused_moe_op"],
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="none"),
                        rules=(
                            RecomputeRule(
                                LayerSelector(global_layers=0),
                                LayerRecomputePolicy(mode="selective", modules=("moe_act",)),
                            ),
                            RecomputeRule(
                                LayerSelector(global_layers=1), LayerRecomputePolicy(mode="full")
                            ),
                        ),
                    ),
                )
            )
            with pytest.raises(ValueError, match="TE MoE backend"):
                apply_layer_recompute_policy_to_config(
                    cfg_te_moe, LayerRecomputePolicy(mode="selective", modules=("moe_act",))
                )
            with pytest.raises(ValueError, match="TE MoE backend"):
                apply_layer_recompute_policy_to_config(
                    cfg_te_moe, LayerRecomputePolicy(mode="full")
                )

        # Legacy deprecated moe_layer_recompute + MOK + moe_act must also fail fast
        with pytest.raises(ValueError, match="MOK executes routed experts"):
            TransformerConfig(
                **_base_config_kwargs(
                    num_moe_experts=4,
                    moe_ffn_hidden_size=256,
                    moe_shared_expert_intermediate_size=256,
                    moe_grouped_gemm=True,
                    moe_megakernel_backend="mok",
                    gradient_accumulation_fusion=True,
                    activation_func=torch.nn.functional.silu,
                    moe_layer_recompute=True,
                    recompute_granularity=None,
                    recompute_modules=["moe_act"],
                )
            )

        # Post-projection conflict: valid MOK base + selective("shared_experts") and selective("moe_act")
        cfg_mok = TransformerConfig(
            **_base_config_kwargs(
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_shared_expert_intermediate_size=256,
                moe_grouped_gemm=True,
                moe_megakernel_backend="mok",
                gradient_accumulation_fusion=True,
                activation_func=torch.nn.functional.silu,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("shared_experts",))
                ),
            )
        )
        with pytest.raises(ValueError, match="MOK does not support"):
            apply_layer_recompute_policy_to_config(
                cfg_mok, LayerRecomputePolicy(mode="selective", modules=("shared_experts",))
            )
        with pytest.raises(ValueError, match="MOK executes routed experts"):
            apply_layer_recompute_policy_to_config(
                cfg_mok, LayerRecomputePolicy(mode="selective", modules=("moe_act",))
            )

        # Shortcut MoE connections and shortcut_pre_mlp_layernorm are rejected fail-fast in v1.
        with pytest.raises(ValueError, match="shortcut_pre_mlp_layernorm"):
            TransformerConfig(
                **_base_config_kwargs(
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(
                            mode="selective", modules=("shortcut_pre_mlp_layernorm",)
                        )
                    )
                )
            )
        with pytest.raises(ValueError, match="moe_shortcut_connection"):
            TransformerConfig(
                **_base_config_kwargs(
                    num_moe_experts=4,
                    is_hybrid_model=True,
                    moe_shortcut_connection=True,
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="selective", modules=("moe",))
                    ),
                )
            )

    def test_legacy_graph_aliases_dsa_and_replace_reinit(self):
        """Verify legacy graph aliases, DSA index sharing, and dataclasses.replace re-init."""
        from dataclasses import replace

        policy_simple = RecomputePolicyConfig(default=LayerRecomputePolicy(mode="none"))
        with pytest.raises(ValueError, match="enable_cuda_graph"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy_simple, enable_cuda_graph=True)
            )
        with pytest.raises(ValueError, match="external_cuda_graph"):
            TransformerConfig(
                **_base_config_kwargs(recompute_policy=policy_simple, external_cuda_graph=True)
            )

        # DSA index sharing (dsa_indexer_topk_freq > 1) must fail fast in v1.
        with pytest.raises(ValueError, match="DSA index sharing"):
            TransformerConfig(
                **_base_config_kwargs(
                    experimental_attention_variant="dsa",
                    dsa_indexer_topk_freq=2,
                    recompute_policy=policy_simple,
                )
            )

        # dataclasses.replace() on an initialized policy config must not trip legacy conflict.
        cfg_ok = TransformerConfig(**_base_config_kwargs(recompute_policy=policy_simple))
        assert cfg_ok.recompute_modules == []
        cfg_replaced = replace(cfg_ok, hidden_size=512)
        assert cfg_replaced.recompute_policy is policy_simple
        assert cfg_replaced.recompute_modules == []

    def test_transformer_block_monkeypatched_build_layers_defaults(self, monkeypatch):
        """Existing tests monkeypatching TransformerBlock._build_layers must not hit AttributeError."""
        from megatron.core.transformer import transformer_block as tb_mod

        class _IdentityLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_number = 1

            def forward(self, hidden_states, **kwargs):
                return hidden_states, kwargs.get("context")

        def _custom_build(self):
            self.layers = torch.nn.ModuleList([_IdentityLayer()])
            self.final_layernorm = None

        monkeypatch.setattr(tb_mod.TransformerBlock, "_build_layers", _custom_build)
        monkeypatch.setattr(tb_mod, "get_transformer_layer_offset", lambda *a, **kw: 0)
        monkeypatch.setattr(tb_mod, "get_pg_rank", lambda *a, **kw: 0)

        cfg = TransformerConfig(**_base_config_kwargs(num_layers=1))
        pg = SimpleNamespace(pp=None, tp=None)
        spec = tb_mod.TransformerBlockSubmodules(layer_specs=[], layer_norm=None)
        blk = tb_mod.TransformerBlock(cfg, spec, post_layer_norm=False, pg_collection=pg)
        assert blk.layer_recompute_policies is None
        assert blk._has_full_recompute_policy is False
        blk.train()
        x = torch.randn(2, 2, 4, requires_grad=True)
        out = blk(x, attention_mask=None)
        assert out.shape == x.shape

    def test_fsdp_post_init_overlap_and_capability_guards(self, monkeypatch):
        """Verify MFSDP v1/v2, Torch FSDP2, post-init EP overlap, and capability guards."""
        from megatron.core.distributed import torch_fully_sharded_data_parallel as tfsdp_mod
        from megatron.core.distributed.distributed_data_parallel_config import (
            DistributedDataParallelConfig,
        )
        from megatron.core.distributed.fsdp.mcore_adapter_v1 import FullyShardedDataParallelV1
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.transformer import transformer_block as tb_mod

        policy = RecomputePolicyConfig(default=LayerRecomputePolicy(mode="none"))
        cfg = TransformerConfig(**_base_config_kwargs(recompute_policy=policy))
        ddp_cfg = DistributedDataParallelConfig()

        # MFSDP v1 and Torch FSDP2 fail fast.
        with pytest.raises(ValueError, match="recompute_policy"):
            FullyShardedDataParallelV1(cfg, ddp_cfg, torch.nn.Linear(4, 4))
        monkeypatch.setattr(tfsdp_mod, "HAVE_FSDP", True)
        with pytest.raises(ValueError, match="recompute_policy"):
            tfsdp_mod.TorchFullyShardedDataParallel(cfg, ddp_cfg, torch.nn.Linear(4, 4))

        # Post-init overlap_moe_expert_parallel_comm rejected by CommOverlapConfig and TransformerBlock.
        from megatron.training.config.comm_overlap import CommOverlapConfig

        cfg_ep_comm = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_token_dispatcher_type="alltoall",
                expert_model_parallel_size=2,
                recompute_policy=policy,
            )
        )
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, overlap_moe_expert_parallel_comm=True)
        comm_cfg.finalize()
        with pytest.raises(AssertionError, match="recompute_policy"):
            comm_cfg._get_model_comm_overlap_cfgs(cfg_ep_comm, ddp_cfg)

        cfg_mut = TransformerConfig(**_base_config_kwargs(num_layers=1, recompute_policy=policy))
        cfg_mut.overlap_moe_expert_parallel_comm = True
        blk = object.__new__(tb_mod.TransformerBlock)
        torch.nn.Module.__init__(blk)
        blk.config = cfg_mut
        blk.submodules = tb_mod.TransformerBlockSubmodules(
            layer_specs=[get_gpt_layer_with_transformer_engine_spec()], layer_norm=None
        )
        blk.pg_collection = SimpleNamespace(pp=None, tp=None)
        blk.vp_stage = None
        blk.name = None
        blk.post_layer_norm = False
        blk.post_process = False
        monkeypatch.setattr(tb_mod, "get_transformer_layer_offset", lambda *a, **kw: 0)
        with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm"):
            blk._build_layers()

        # MoE layer without shared expert must reject 'shared_experts' selective module.
        cfg_no_shared = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_shared_expert_intermediate_size=None,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("shared_experts",))
                ),
            )
        )
        blk.config = cfg_no_shared
        blk.submodules = tb_mod.TransformerBlockSubmodules(
            layer_specs=[
                get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=True)
            ],
            layer_norm=None,
        )
        with pytest.raises(ValueError, match="moe_shared_expert_intermediate_size is None"):
            blk._build_layers()

        # Standard GPT dense layer must reject GDP-only selective modules.
        cfg_gpt_gdp = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("gdp_in_proj",))
                ),
            )
        )
        blk.config = cfg_gpt_gdp
        blk.submodules = tb_mod.TransformerBlockSubmodules(
            layer_specs=[get_gpt_layer_with_transformer_engine_spec()], layer_norm=None
        )
        with pytest.raises(ValueError, match="GatedDeltaProductMixer"):
            blk._build_layers()

    def test_hybrid_pattern_inheritance_vs_sublayer_conflicts_and_gdp_guard(self, monkeypatch):
        """Verify Hybrid pattern + from_config inheritance works, while explicit conflicts fail."""
        from copy import copy as _copy

        from megatron.core.models.hybrid.hybrid_block import HybridStack
        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            parse_hybrid_pattern,
            select_pipeline_segment_pattern,
        )
        from megatron.core.models.hybrid.layers.utils import (
            AttentionLayerConfig,
            MLPLayerConfig,
            MoELayerConfig,
        )

        policy = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="none"),
            rules=(
                RecomputeRule(LayerSelector(layer_types="mlp"), LayerRecomputePolicy(mode="full")),
            ),
        )
        hybrid_cfg = TransformerConfig(
            **_base_config_kwargs(num_layers=2, is_hybrid_model=True, recompute_policy=policy)
        )
        pg = SimpleNamespace(pp=None, tp=None, cp=None, tp_cp=None)

        # Case 1: Pattern derivation (clearing recompute_policy on pattern_config as HybridModel does).
        from megatron.core.models.hybrid import hybrid_layer_allocation as hla_mod

        monkeypatch.setattr(hla_mod, "log_on_each_pipeline_stage", lambda *a, **kw: None)
        parsed = parse_hybrid_pattern("*-")
        segment_pattern, _ = select_pipeline_segment_pattern(
            parsed.main_pattern, pp_group=None, vp_stage=None
        )
        pattern_cfg = _copy(hybrid_cfg)
        pattern_cfg.recompute_policy = None
        derived_lcs = segment_pattern.layer_configs(pattern_cfg)
        assert all(lc.recompute_policy is None for lc in derived_lcs)

        # Case 2: Explicit from_config(root_with_policy) inherits identical policy (NOT a conflict!).
        inherited_lcs = [
            AttentionLayerConfig.from_config(hybrid_cfg),
            MLPLayerConfig.from_config(hybrid_cfg),
        ]
        assert inherited_lcs[0].recompute_policy == policy
        from megatron.core.models.hybrid import hybrid_block as hb_mod

        class _StubHybridLayer(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config

        with monkeypatch.context() as mp:
            mp.setattr(
                hb_mod,
                "build_module",
                lambda spec, *args, **kwargs: _StubHybridLayer(
                    args[0] if args else kwargs["config"]
                ),
            )
            stack = HybridStack(
                config=hybrid_cfg,
                submodules=SimpleNamespace(attention_layer=object(), mlp_layer=object()),
                layer_config_list=inherited_lcs,
                post_layer_norm=False,
                pg_collection=pg,
            )
            assert [lc.recompute_granularity for lc in stack.layer_config_list] == [None, "full"]
            assert stack.layers[0].config is stack.layer_config_list[0]
            assert stack.layers[1].config is stack.layer_config_list[1]
            # Caller-owned inherited configs must remain unmutated.
            assert inherited_lcs[0].recompute_policy == policy
            assert inherited_lcs[1].recompute_granularity is None

        # Case 3: Explicit conflicting layer-local legacy setting or distinct policy MUST fail.
        sub_conflict_lc = AttentionLayerConfig(
            **_base_config_kwargs(
                num_layers=2,
                is_hybrid_model=True,
                recompute_granularity="selective",
                recompute_modules=["core_attn"],
            )
        )
        with pytest.raises(ValueError, match="cannot specify layer-local recompute settings"):
            HybridStack(
                config=hybrid_cfg,
                submodules=SimpleNamespace(),
                layer_config_list=[sub_conflict_lc, MLPLayerConfig.from_config(pattern_cfg)],
                pg_collection=pg,
            )

        distinct_policy_lc = AttentionLayerConfig.from_config(pattern_cfg)
        distinct_policy_lc.recompute_policy = RecomputePolicyConfig(
            default=LayerRecomputePolicy(mode="full")
        )
        with pytest.raises(ValueError, match="recompute_policy"):
            HybridStack(
                config=hybrid_cfg,
                submodules=SimpleNamespace(),
                layer_config_list=[distinct_policy_lc, MLPLayerConfig.from_config(pattern_cfg)],
                pg_collection=pg,
            )

        # Case 4: Hybrid MLP layer rejecting GDP-only module and Hybrid MoE rejecting missing shared.
        gdp_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                is_hybrid_model=True,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("gdp_in_proj",))
                ),
            )
        )
        with pytest.raises(ValueError, match="not valid for Hybrid 'mlp'"):
            HybridStack(
                config=gdp_cfg,
                submodules=SimpleNamespace(),
                layer_config_list=[MLPLayerConfig.from_config(pattern_cfg)],
                pg_collection=pg,
            )

        moe_no_shared_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                is_hybrid_model=True,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                moe_shared_expert_intermediate_size=None,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("shared_experts",))
                ),
            )
        )
        moe_lc = MoELayerConfig.from_config(
            TransformerConfig(
                **_base_config_kwargs(
                    num_layers=1,
                    is_hybrid_model=True,
                    num_moe_experts=4,
                    moe_ffn_hidden_size=256,
                    moe_grouped_gemm=True,
                    moe_shared_expert_intermediate_size=None,
                )
            )
        )
        with pytest.raises(ValueError, match="moe_shared_expert_intermediate_size is None"):
            HybridStack(
                config=moe_no_shared_cfg,
                submodules=SimpleNamespace(),
                layer_config_list=[moe_lc],
                pg_collection=pg,
            )

        # Case 5: Hybrid sub-layer distribute_saved_activations=True conflicts with recompute_policy.
        sub_dsa_lc = AttentionLayerConfig.from_config(pattern_cfg)
        sub_dsa_lc.distribute_saved_activations = True
        with pytest.raises(ValueError, match="distribute_saved_activations"):
            HybridStack(
                config=hybrid_cfg,
                submodules=SimpleNamespace(),
                layer_config_list=[sub_dsa_lc, MLPLayerConfig.from_config(pattern_cfg)],
                pg_collection=pg,
            )

        # Case 6: GDP capability matrix — plain Mamba rejects gdp_qkv; real GDP spec accepts both.
        from megatron.core.models.hybrid.hybrid_layer_specs import (
            gated_delta_product_stack_spec,
            hybrid_stack_spec,
        )
        from megatron.core.models.hybrid.layers.utils import MambaLayerConfig

        mamba_lc = MambaLayerConfig.from_config(
            TransformerConfig(**_base_config_kwargs(num_layers=1, is_hybrid_model=True))
        )
        for gdp_mod in ("gdp_in_proj", "gdp_qkv"):
            gdp_root = TransformerConfig(
                **_base_config_kwargs(
                    num_layers=1,
                    is_hybrid_model=True,
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="selective", modules=(gdp_mod,))
                    ),
                )
            )
            with pytest.raises(ValueError, match="not valid for Hybrid 'mamba'"):
                HybridStack(
                    config=gdp_root,
                    submodules=hybrid_stack_spec.submodules,
                    layer_config_list=[mamba_lc],
                    post_layer_norm=False,
                    pg_collection=pg,
                )
            with monkeypatch.context() as mp:
                mp.setattr(
                    hb_mod,
                    "build_module",
                    lambda spec, *args, **kwargs: _StubHybridLayer(
                        args[0] if args else kwargs["config"]
                    ),
                )
                gdp_stack = HybridStack(
                    config=gdp_root,
                    submodules=gated_delta_product_stack_spec.submodules,
                    layer_config_list=[mamba_lc],
                    post_layer_norm=False,
                    pg_collection=pg,
                )
                assert gdp_stack.layer_config_list[0].recompute_granularity == "selective"
                assert gdp_stack.layer_config_list[0].recompute_modules == [gdp_mod]

        # Case 7: Hybrid MoE post-build backend capability guard rejects non-TEGroupedMLP for moe_act.
        moe_act_root = TransformerConfig(
            **_base_config_kwargs(
                num_layers=1,
                is_hybrid_model=True,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                moe_grouped_gemm=True,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="selective", modules=("moe_act",))
                ),
            )
        )

        class _BadExpertsLayer(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                self.mlp = SimpleNamespace(experts=torch.nn.Linear(4, 4))

        with monkeypatch.context() as mp:
            mp.setattr(
                hb_mod,
                "build_module",
                lambda spec, *args, **kwargs: _BadExpertsLayer(
                    args[0] if args else kwargs["config"]
                ),
            )
            with pytest.raises(ValueError, match="requires TEGroupedMLP"):
                HybridStack(
                    config=moe_act_root,
                    submodules=SimpleNamespace(moe_layer=object()),
                    layer_config_list=[moe_lc],
                    post_layer_norm=False,
                    pg_collection=pg,
                )

    def test_transformer_block_gdn_per_layer_guard_and_pp_layout_ids(self):
        from megatron.core.activation_policy.recompute._integration import (
            resolve_transformer_block_recompute_policies,
        )
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.transformer.pipeline_parallel_layer_layout import (
            PipelineParallelLayerLayout,
        )
        from megatron.core.transformer.spec_utils import ModuleSpec
        from megatron.core.transformer.transformer_layer import (
            TransformerLayer,
            TransformerLayerSubmodules,
        )

        gdn_spec = ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(self_attention=ModuleSpec(module=GatedDeltaNet)),
        )
        attn_spec = ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(self_attention=ModuleSpec(module=SelfAttention)),
        )

        # Hybrid GDN+Full-Attention GPT: selecting 'gdn' on GDN layer 0 succeeds,
        # while selecting 'gdn' or 'gdn_norm_out' on Full-Attention layer 1 fails fast.
        ok_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=2,
                experimental_attention_variant="gdn",
                linear_attention_freq=[1, 0],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="none"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(global_layers=0),
                            LayerRecomputePolicy(mode="selective", modules=("gdn",)),
                        ),
                    ),
                ),
            )
        )
        policies, has_full = resolve_transformer_block_recompute_policies(
            ok_cfg, [gdn_spec, attn_spec], pp_rank=0, vp_stage=0, layer_offset=0
        )
        assert not has_full
        assert policies == (
            LayerRecomputePolicy(mode="selective", modules=("gdn",)),
            LayerRecomputePolicy(mode="none"),
        )

        for bad_mod in ("gdn", "gdn_norm_out"):
            bad_cfg = TransformerConfig(
                **_base_config_kwargs(
                    num_layers=2,
                    experimental_attention_variant="gdn",
                    linear_attention_freq=[1, 0],
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="none"),
                        rules=(
                            RecomputeRule(
                                LayerSelector(global_layers=1),
                                LayerRecomputePolicy(mode="selective", modules=(bad_mod,)),
                            ),
                        ),
                    ),
                )
            )
            with pytest.raises(ValueError, match="non-GDN GPT"):
                resolve_transformer_block_recompute_policies(
                    bad_cfg, [gdn_spec, attn_spec], pp_rank=0, vp_stage=0, layer_offset=0
                )

        # Custom pipeline_model_parallel_layout: uneven 1+3 split across PP=2
        layout = PipelineParallelLayerLayout("Et|t*3L", pipeline_model_parallel_size=2)
        pp_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=4,
                pipeline_model_parallel_size=2,
                pipeline_dtype=torch.bfloat16,
                pipeline_model_parallel_layout=layout,
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="none"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(global_layers=(1, 3)), LayerRecomputePolicy(mode="full")
                        ),
                    ),
                ),
            )
        )
        # On PP rank 1, decoder layers are global [1, 2, 3] (even if layer_offset were miscomputed)
        p_rank1, has_full_r1 = resolve_transformer_block_recompute_policies(
            pp_cfg, [attn_spec, attn_spec, attn_spec], pp_rank=1, vp_stage=0, layer_offset=2
        )
        assert has_full_r1
        assert p_rank1 == (
            LayerRecomputePolicy(mode="full"),
            LayerRecomputePolicy(mode="none"),
            LayerRecomputePolicy(mode="full"),
        )

        # Layout length mismatch under explicit policy must raise instead of silently falling back.
        with pytest.raises(ValueError, match="pipeline_model_parallel_layout returned"):
            resolve_transformer_block_recompute_policies(
                pp_cfg, [attn_spec, attn_spec], pp_rank=1, vp_stage=0, layer_offset=2
            )

        # GDN layer must reject 'core_attn', and non-DSA layer must reject DSA selective modules.
        gdn_core_attn_cfg = TransformerConfig(
            **_base_config_kwargs(
                num_layers=2,
                experimental_attention_variant="gdn",
                linear_attention_freq=[1, 0],
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="none"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(global_layers=0),
                            LayerRecomputePolicy(mode="selective", modules=("core_attn",)),
                        ),
                    ),
                ),
            )
        )
        with pytest.raises(ValueError, match="not valid for GDN GPT"):
            resolve_transformer_block_recompute_policies(
                gdn_core_attn_cfg, [gdn_spec, attn_spec], pp_rank=0, vp_stage=0, layer_offset=0
            )

        for dsa_mod in ("dsa_simple_routing", "dsa_indexer_k", "dsa_selected_scores"):
            non_dsa_cfg = TransformerConfig(
                **_base_config_kwargs(
                    num_layers=2,
                    recompute_policy=RecomputePolicyConfig(
                        default=LayerRecomputePolicy(mode="selective", modules=(dsa_mod,))
                    ),
                )
            )
            with pytest.raises(ValueError, match="non-DSA GPT"):
                resolve_transformer_block_recompute_policies(
                    non_dsa_cfg, [attn_spec, attn_spec], pp_rank=0, vp_stage=0, layer_offset=0
                )

    def test_peft_enable_recompute_input_grad_recognizes_policy(self):
        """PEFT enable_recompute_input_grad must attach _require_input_grad for active policies."""
        from megatron.core.transformer.transformer_block import TransformerBlock
        from megatron.training.peft.utils import enable_recompute_input_grad

        class _StubBlock(TransformerBlock):
            def __init__(self, cfg, policies):
                torch.nn.Module.__init__(self)
                self.config = cfg
                self.layer_recompute_policies = policies

        active_cfg = TransformerConfig(
            **_base_config_kwargs(
                recompute_policy=RecomputePolicyConfig(
                    default=LayerRecomputePolicy(mode="none"),
                    rules=(
                        RecomputeRule(
                            LayerSelector(global_layers=0),
                            LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                        ),
                    ),
                )
            )
        )
        active_blk = _StubBlock(
            active_cfg,
            (
                LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                LayerRecomputePolicy(mode="none"),
            ),
        )
        enable_recompute_input_grad([active_blk])
        assert len(active_blk._forward_pre_hooks) == 1

        # All-none local stage needs no input-grad hook.
        none_blk = _StubBlock(
            active_cfg, (LayerRecomputePolicy(mode="none"), LayerRecomputePolicy(mode="none"))
        )
        enable_recompute_input_grad([none_blk])
        assert len(none_blk._forward_pre_hooks) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestRecomputePolicyCUDAExecution:
    """CUDA tests covering TransformerBlock and HybridStack mixed F/S/N execution."""

    def test_transformer_block_non_contiguous_mixed_parity_and_extraction(self):
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.transformer_block import TransformerBlock
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            # Non-contiguous pattern: 0=S(mlp), 1=F, 2=N, 3=F
            policy = RecomputePolicyConfig(
                default=LayerRecomputePolicy(mode="none"),
                rules=(
                    RecomputeRule(
                        LayerSelector(global_layers=0),
                        LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                    ),
                    RecomputeRule(
                        LayerSelector(global_layers=(1, 3)), LayerRecomputePolicy(mode="full")
                    ),
                ),
            )
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def build_block(use_policy: bool):
                torch.manual_seed(100)
                torch.cuda.manual_seed(100)
                model_parallel_cuda_manual_seed(100)
                cfg = TransformerConfig(
                    **_base_config_kwargs(
                        num_layers=4, recompute_policy=policy if use_policy else None
                    )
                )
                spec = get_gpt_layer_with_transformer_engine_spec()
                return TransformerBlock(cfg, spec, pg_collection=pg).cuda().to(torch.bfloat16)

            blk_ref = build_block(False)
            blk_pol = build_block(True)

            assert list(blk_ref.state_dict().keys()) == list(blk_pol.state_dict().keys())

            layer_calls = [0, 0, 0, 0]
            mlp_calls = [0, 0, 0, 0]
            for i, layer in enumerate(blk_pol.layers):
                orig_l = layer.forward
                orig_m = layer.mlp.forward

                def make_wrap(fn, arr, idx):
                    def wrapped(*a, **kw):
                        arr[idx] += 1
                        return fn(*a, **kw)

                    return wrapped

                layer.forward = make_wrap(orig_l, layer_calls, i)
                layer.mlp.forward = make_wrap(orig_m, mlp_calls, i)

            torch.manual_seed(202)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            x_ref = x.clone().requires_grad_(True)
            out_ref, mids_ref = blk_ref(x_ref, mask, extract_layer_indices={0, 1, 2, 3})
            loss_ref = out_ref.float().square().mean() + 0.1 * mids_ref[1].float().square().mean()
            loss_ref.backward()

            x_pol = x.clone().requires_grad_(True)
            out_pol, mids_pol = blk_pol(x_pol, mask, extract_layer_indices={0, 1, 2, 3})
            loss_pol = out_pol.float().square().mean() + 0.1 * mids_pol[1].float().square().mean()
            loss_pol.backward()

            # Verify exact non-contiguous replay pattern: S(mlp), F, N, F.
            assert layer_calls == [1, 2, 1, 2]
            assert mlp_calls == [2, 2, 1, 2]
            assert len(mids_pol) == 4
            assert torch.allclose(out_pol, out_ref, atol=1e-3, rtol=1e-3)
            assert torch.allclose(x_pol.grad, x_ref.grad, atol=1e-3, rtol=1e-3)
            for (k_r, p_r), (k_p, p_p) in zip(
                blk_ref.named_parameters(), blk_pol.named_parameters()
            ):
                assert k_r == k_p
                assert torch.allclose(
                    p_p.grad, p_r.grad, atol=2e-3, rtol=2e-3
                ), f"grad mismatch {k_r}"

            # Frozen input fallback must not raise or migrate full recompute onto other layers.
            blk_pol.zero_grad()
            x_frozen = x.clone().requires_grad_(False)
            out_f = blk_pol(x_frozen, mask)
            out_f.float().square().mean().backward()
            assert any(
                p.grad is not None and p.grad.abs().sum().item() > 0 for p in blk_pol.parameters()
            )
        finally:
            Utils.destroy_model_parallel()

    def test_hybrid_stack_non_contiguous_policy_and_config_identity(self):
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
        from megatron.core.models.hybrid.hybrid_model import HybridModel
        from megatron.core.models.hybrid.layers.utils import AttentionLayerConfig, MLPLayerConfig
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            # Pattern: 0=S(core_attn), 1=F, 2=N, 3=F (non-contiguous whole-layer full!)
            policy = RecomputePolicyConfig(
                default=LayerRecomputePolicy(mode="none"),
                rules=(
                    RecomputeRule(
                        LayerSelector(global_layers=0, layer_types="attention"),
                        LayerRecomputePolicy(mode="selective", modules=("core_attn",)),
                    ),
                    RecomputeRule(
                        LayerSelector(global_layers=(1, 3)), LayerRecomputePolicy(mode="full")
                    ),
                ),
            )
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def build_hybrid(use_policy: bool):
                torch.manual_seed(303)
                torch.cuda.manual_seed(303)
                model_parallel_cuda_manual_seed(303)
                plain = TransformerConfig(**_base_config_kwargs(num_layers=4, is_hybrid_model=True))
                root = TransformerConfig(
                    **_base_config_kwargs(
                        num_layers=4,
                        is_hybrid_model=True,
                        recompute_policy=policy if use_policy else None,
                    )
                )
                configs = [
                    AttentionLayerConfig.from_config(plain),
                    MLPLayerConfig.from_config(plain),
                    AttentionLayerConfig.from_config(plain),
                    MLPLayerConfig.from_config(plain),
                ]
                model = (
                    HybridModel(
                        config=root,
                        hybrid_stack_spec=hybrid_stack_spec,
                        vocab_size=512,
                        max_sequence_length=64,
                        hybrid_layer_config_list=configs,
                        pg_collection=pg,
                        position_embedding_type="rope",
                    )
                    .cuda()
                    .to(torch.bfloat16)
                )
                return model, configs

            m_ref, _ = build_hybrid(False)
            m_pol, caller_cfgs = build_hybrid(True)

            # Verify caller configs were not mutated and stack identity invariant holds.
            for idx, (layer, stack_cfg, orig_cfg) in enumerate(
                zip(m_pol.decoder.layers, m_pol.decoder.layer_config_list, caller_cfgs)
            ):
                assert layer.config is stack_cfg, f"layer {idx} identity mismatch"
                assert orig_cfg.recompute_granularity is None

            calls = [0, 0, 0, 0]
            for i, layer in enumerate(m_pol.decoder.layers):
                orig_fwd = layer.forward

                def make_wrap(fn, idx):
                    def wrapped(*a, **kw):
                        calls[idx] += 1
                        return fn(*a, **kw)

                    return wrapped

                layer.forward = make_wrap(orig_fwd, i)

            torch.manual_seed(404)
            tokens = torch.randint(0, 512, (2, 32), device="cuda")
            pos_ids = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            out_ref = m_ref(tokens, pos_ids, mask)
            out_ref.float().square().mean().backward()

            out_pol = m_pol(tokens, pos_ids, mask)
            out_pol.float().square().mean().backward()

            assert calls == [1, 2, 1, 2]
            assert torch.allclose(out_pol, out_ref, atol=1e-3, rtol=1e-3)
            for (k_r, p_r), (k_p, p_p) in zip(m_ref.named_parameters(), m_pol.named_parameters()):
                assert k_r == k_p
                assert torch.allclose(
                    p_p.grad, p_r.grad, atol=2e-3, rtol=2e-3
                ), f"grad mismatch {k_r}"
        finally:
            Utils.destroy_model_parallel()

    def test_peft_frozen_input_selective_mlp_grad_parity(self):
        """Frozen base + frozen input + real apply_lora() adapters inside selective('mlp')."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.peft.wrappers import AdapterWrapper
        from megatron.core.transformer.transformer_block import TransformerBlock
        from megatron.training.peft import LoRAConfig
        from megatron.training.peft.transform import apply_lora
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            policy = RecomputePolicyConfig(
                default=LayerRecomputePolicy(mode="none"),
                rules=(
                    RecomputeRule(
                        LayerSelector(global_layers=0),
                        LayerRecomputePolicy(mode="selective", modules=("mlp",)),
                    ),
                    RecomputeRule(
                        LayerSelector(global_layers=1), LayerRecomputePolicy(mode="full")
                    ),
                ),
            )
            pg = ProcessGroupCollection.use_mpu_process_groups()

            def build_block(use_policy: bool):
                torch.manual_seed(505)
                torch.cuda.manual_seed(505)
                model_parallel_cuda_manual_seed(505)
                cfg = TransformerConfig(
                    **_base_config_kwargs(
                        num_layers=2, recompute_policy=policy if use_policy else None
                    )
                )
                spec = get_gpt_layer_with_transformer_engine_spec()
                return TransformerBlock(cfg, spec, pg_collection=pg).cuda().to(torch.bfloat16)

            blk_ref = build_block(False)
            blk_pol = build_block(True)

            # Attach real LoRA adapters ONLY inside layer 0's selective('mlp'); apply_lora()
            # freezes all base weights and automatically calls enable_recompute_input_grad().
            lora_cfg = LoRAConfig(
                dim=4,
                lora_B_init_method="normal",
                target_modules=["layers.0.mlp.linear_fc1", "layers.0.mlp.linear_fc2"],
                canonical_mlp_projections=False,
            )
            apply_lora(blk_ref, lora_cfg, pg_collection=pg)
            apply_lora(blk_pol, lora_cfg, pg_collection=pg)
            blk_ref.cuda().to(torch.bfloat16)
            blk_pol.cuda().to(torch.bfloat16)
            blk_pol.load_state_dict(blk_ref.state_dict())

            assert isinstance(blk_pol.layers[0].mlp.linear_fc1, AdapterWrapper)
            assert isinstance(blk_pol.layers[0].mlp.linear_fc2, AdapterWrapper)
            assert len(blk_pol._forward_pre_hooks) == 1
            adapter_names = {name for name, p in blk_pol.named_parameters() if p.requires_grad}
            assert len(adapter_names) >= 4
            assert all(
                "adapter" in name and name.startswith("layers.0.mlp.") for name in adapter_names
            )

            mlp0_calls = [0]
            orig_mlp0 = blk_pol.layers[0].mlp.forward

            def _wrap_mlp0(*a, **kw):
                mlp0_calls[0] += 1
                return orig_mlp0(*a, **kw)

            blk_pol.layers[0].mlp.forward = _wrap_mlp0

            torch.manual_seed(606)
            x_frozen = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            x_frozen.requires_grad_(False)
            mask = torch.ones((2, 1, 32, 32), dtype=torch.bool, device="cuda").triu(1)

            out_ref = blk_ref(x_frozen.clone(), mask)
            assert out_ref.requires_grad
            out_ref.float().square().mean().backward()

            out_pol = blk_pol(x_frozen.clone(), mask)
            assert out_pol.requires_grad
            out_pol.float().square().mean().backward()

            assert mlp0_calls[0] == 2, f"Expected selective MLP replay=2, got {mlp0_calls[0]}"
            assert not x_frozen.requires_grad and x_frozen.grad is None
            assert torch.allclose(out_pol, out_ref, atol=1e-3, rtol=1e-3)
            for (n_r, p_r), (n_p, p_p) in zip(
                blk_ref.named_parameters(), blk_pol.named_parameters()
            ):
                assert n_r == n_p
                if n_r in adapter_names:
                    assert (
                        p_p.grad is not None and p_r.grad is not None
                    ), f"Missing adapter grad on {n_r}"
                    assert (
                        torch.isfinite(p_p.grad).all() and torch.isfinite(p_r.grad).all()
                    ), f"Non-finite adapter grad on {n_r}"
                    assert p_p.grad.abs().sum().item() > 0.0, f"Zero adapter grad on {n_r}"
                    assert torch.allclose(
                        p_p.grad, p_r.grad, atol=2e-3, rtol=2e-3
                    ), f"Adapter grad mismatch on {n_r}"
                else:
                    assert not p_p.requires_grad and p_p.grad is None
        finally:
            Utils.destroy_model_parallel()
