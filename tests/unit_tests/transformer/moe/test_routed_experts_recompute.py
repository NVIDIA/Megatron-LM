# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for selective ``routed_experts`` activation recomputation in MoELayer."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.transformer.transformer_config import TransformerConfig


def _base_moe_config_kwargs(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        num_moe_experts=4,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.01,
        cuda_graph_impl="none",
        recompute_granularity="selective",
        recompute_modules=["routed_experts"],
    )
    kwargs.update(overrides)
    return kwargs


class TestRoutedExpertsRecomputeConfigValidation:
    """CPU-runnable configuration validation tests for selective 'routed_experts' recompute."""

    def test_valid_single_and_combined_modules(self):
        cfg = TransformerConfig(**_base_moe_config_kwargs())
        assert cfg.recompute_granularity == "selective"
        assert "routed_experts" in cfg.recompute_modules

        cfg_shared = TransformerConfig(
            **_base_moe_config_kwargs(
                moe_shared_expert_intermediate_size=256,
                moe_shared_expert_overlap=False,
                recompute_modules=["routed_experts", "shared_experts", "layernorm"],
            )
        )
        assert set(cfg_shared.recompute_modules) == {
            "routed_experts",
            "shared_experts",
            "layernorm",
        }

        cfg_allgather = TransformerConfig(
            **_base_moe_config_kwargs(moe_token_dispatcher_type="allgather")
        )
        assert cfg_allgather.moe_token_dispatcher_type == "allgather"

        # moe_shared_expert_overlap=True without shared experts or latent MoE is a no-op and allowed.
        cfg_noop_overlap = TransformerConfig(
            **_base_moe_config_kwargs(
                moe_shared_expert_intermediate_size=None,
                moe_latent_size=None,
                moe_shared_expert_overlap=True,
            )
        )
        assert cfg_noop_overlap.moe_shared_expert_overlap is True

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"recompute_modules": ["routed_experts", "moe"]}, "cannot be used together"),
            ({"recompute_modules": ["routed_experts", "moe_act"]}, "cannot be used together"),
            ({"moe_layer_recompute": True}, "cannot be used together"),
            ({"num_moe_experts": None, "moe_grouped_gemm": False}, "num_moe_experts"),
            ({"moe_grouped_gemm": False}, "moe_grouped_gemm"),
            ({"moe_token_dispatcher_type": "flex"}, "token dispatchers"),
            (
                {
                    "moe_megakernel_backend": "te",
                    "expert_model_parallel_size": 2,
                    "activation_func": torch.nn.functional.silu,
                    "moe_single_grouped_weight": True,
                },
                "moe_megakernel_backend",
            ),
            ({"moe_ncclep_zero_copy": True}, "moe_ncclep_zero_copy"),
            ({"moe_use_grouped_tensor": True}, "moe_use_grouped_tensor"),
            ({"use_transformer_engine_op_fuser": True}, "use_transformer_engine_op_fuser"),
            ({"overlap_moe_expert_parallel_comm": True}, "overlap_moe_expert_parallel_comm"),
            (
                {"overlap_dispatch_backward_with_experts_wgrad": True},
                "overlap_dispatch_backward_with_experts_wgrad",
            ),
            ({"delay_wgrad_compute": True}, "delay_wgrad_compute"),
            ({"moe_training_matches_inference": True}, "moe_training_matches_inference"),
            ({"cuda_graph_impl": "local"}, "cuda_graph_impl"),
            ({"enable_cuda_graph": True}, "enable_cuda_graph"),
            ({"external_cuda_graph": True}, "external_cuda_graph"),
            ({"fine_grained_activation_offloading": True}, "fine_grained_activation_offloading"),
            ({"moe_paged_stash": True}, "moe_paged_stash"),
            ({"moe_virtual_expert_load_balance": True}, "moe_virtual_expert_load_balance|flex"),
            ({"mlp_chunks_for_training": 2}, "mlp_chunks_for_training"),
            (
                {"moe_shared_expert_intermediate_size": 256, "moe_shared_expert_overlap": True},
                "moe_shared_expert_overlap",
            ),
            ({"fp4": "e2m1"}, "fp4"),
        ],
    )
    def test_unsupported_configs_fail_fast(self, monkeypatch, overrides, match):
        if overrides.get("moe_single_grouped_weight"):
            monkeypatch.setattr(
                "megatron.core.transformer.transformer_config.is_te_min_version",
                lambda *args, **kwargs: True,
            )
        with pytest.raises((ValueError, AssertionError), match=match):
            TransformerConfig(**_base_moe_config_kwargs(**overrides))

    def test_zero_copy_runtime_guard(self):
        """routed_experts_compute rejects runtime zero-copy buffers from token dispatcher."""
        from megatron.core.transformer.moe.moe_layer import MoELayer

        layer = object.__new__(MoELayer)
        layer.config = SimpleNamespace(overlap_dispatch_backward_with_experts_wgrad=False)
        layer.routed_experts_recompute = True
        layer.training = True
        dummy = torch.randn(4, 8, requires_grad=True)
        counts = torch.tensor([2, 2], dtype=torch.int64)
        probs = torch.ones(4, requires_grad=True)
        layer.token_dispatcher = SimpleNamespace(
            dispatch_postprocess=lambda h, p: (dummy, counts, probs),
            get_expert_zero_copy_buffers=lambda: (torch.empty(4, 8), None),
            combine_preprocess=lambda x: x,
        )
        layer.experts = lambda *a, **kw: (a[0], None)

        with pytest.raises(ValueError, match="zero-copy"):
            layer.routed_experts_compute(dummy, probs)

    def test_fsdp_rejects_routed_experts_root_and_layer_local(self):
        from megatron.core.distributed.distributed_data_parallel_config import (
            DistributedDataParallelConfig,
        )
        from megatron.core.distributed.fsdp.mcore_adapter_v1 import FullyShardedDataParallelV1
        from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2

        cfg_root = TransformerConfig(**_base_moe_config_kwargs())
        cfg_none = TransformerConfig(
            **_base_moe_config_kwargs(recompute_granularity=None, recompute_modules=None)
        )
        ddp_cfg = DistributedDataParallelConfig()
        pg = SimpleNamespace(dp_cp=object())

        # Root-config rejection on MFSDP v1 and v2.
        with pytest.raises(ValueError, match="routed_experts"):
            FullyShardedDataParallelV1(cfg_root, ddp_cfg, torch.nn.Linear(4, 4))
        with pytest.raises(ValueError, match="routed_experts"):
            FullyShardedDataParallelV2._validate_config(
                cfg_root, ddp_cfg, torch.nn.Linear(4, 4), pg, False
            )

        # Layer-local submodule rejection (e.g., HybridStack sub-layer enabling routed_experts
        # while root config leaves recompute_granularity=None).
        class _LayerLocalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.moe = torch.nn.Linear(4, 4)
                self.moe.routed_experts_recompute = True

        layer_local_model = _LayerLocalModel()
        with pytest.raises(ValueError, match="routed_experts"):
            FullyShardedDataParallelV1(cfg_none, ddp_cfg, layer_local_model)
        with pytest.raises(ValueError, match="routed_experts"):
            FullyShardedDataParallelV2._validate_config(
                cfg_none, ddp_cfg, layer_local_model, pg, False
            )

        # Torch FSDP2 rejection on both root config and layer-local submodule.
        from megatron.core.distributed import torch_fully_sharded_data_parallel as tfsdp_mod

        with patch.object(tfsdp_mod, "HAVE_FSDP", True):
            with pytest.raises(ValueError, match="routed_experts"):
                tfsdp_mod.TorchFullyShardedDataParallel(cfg_root, ddp_cfg, torch.nn.Linear(4, 4))
            with pytest.raises(ValueError, match="routed_experts"):
                tfsdp_mod.TorchFullyShardedDataParallel(cfg_none, ddp_cfg, layer_local_model)

    def test_post_init_ep_overlap_guard_in_comm_overlap(self):
        """Post-init overlap_moe_expert_parallel_comm must reject routed_experts (root & Hybrid)."""
        from megatron.core.distributed.distributed_data_parallel_config import (
            DistributedDataParallelConfig,
        )
        from megatron.core.models.hybrid.fine_grained_callables import validate_overlap_schedule
        from megatron.training.config.comm_overlap import CommOverlapConfig

        cfg = TransformerConfig(**_base_moe_config_kwargs(expert_model_parallel_size=2))
        comm_cfg = CommOverlapConfig(tp_comm_overlap=False, overlap_moe_expert_parallel_comm=True)
        comm_cfg.finalize()
        with pytest.raises(AssertionError, match="routed_experts"):
            comm_cfg._get_model_comm_overlap_cfgs(cfg, DistributedDataParallelConfig())

        # Hybrid model-level overlap validation: independent MoE sub-layer with routed_experts
        # combined with root overlap_moe_expert_parallel_comm=True (init-time or post-init).
        root_overlap_cfg = TransformerConfig(
            **_base_moe_config_kwargs(
                expert_model_parallel_size=2,
                recompute_granularity=None,
                recompute_modules=None,
                overlap_moe_expert_parallel_comm=True,
                moe_shared_expert_overlap=False,
            )
        )
        sub_routed_lc = TransformerConfig(**_base_moe_config_kwargs(expert_model_parallel_size=2))
        sub_clean_lc = TransformerConfig(
            **_base_moe_config_kwargs(
                expert_model_parallel_size=2, recompute_granularity=None, recompute_modules=None
            )
        )
        fake_cp = SimpleNamespace(size=lambda: 1)

        class _FakeHybridModel(torch.nn.Module):
            def __init__(self, root_cfg, lcs, *, mark_module_routed=False):
                super().__init__()
                self.config = root_cfg
                self._has_custom_layers = False
                self.decoder = SimpleNamespace(
                    layer_config_list=lcs,
                    cp_group=fake_cp,
                    boundary_layout="sbhd",
                    required_cp_layouts={"sbhd"},
                    _has_linear_layer_with_chunkwise_cp=False,
                )
                self.moe = torch.nn.Linear(4, 4)
                if mark_module_routed:
                    self.moe.routed_experts_recompute = True

        # Init-time root overlap + sub-layer config routed_experts -> rejected.
        with pytest.raises(ValueError, match="routed_experts"):
            validate_overlap_schedule(_FakeHybridModel(root_overlap_cfg, [sub_routed_lc]))

        # Post-init root overlap + built submodule routed_experts_recompute=True -> rejected.
        root_post_cfg = TransformerConfig(
            **_base_moe_config_kwargs(
                expert_model_parallel_size=2, recompute_granularity=None, recompute_modules=None
            )
        )
        root_post_cfg.overlap_moe_expert_parallel_comm = True
        with pytest.raises(ValueError, match="routed_experts"):
            validate_overlap_schedule(
                _FakeHybridModel(root_post_cfg, [sub_clean_lc], mark_module_routed=True)
            )

        # Clean root + clean sub-layer overlap -> passes cleanly.
        validate_overlap_schedule(_FakeHybridModel(root_overlap_cfg, [sub_clean_lc]))

    def test_post_init_mutation_rejected_by_validator(self):
        """Post-init mutations (e.g., delay_wgrad_compute or flex dispatcher) must fail validation."""
        cfg = TransformerConfig(**_base_moe_config_kwargs())
        cfg.delay_wgrad_compute = True
        with pytest.raises(ValueError, match="delay_wgrad_compute"):
            cfg._validate_routed_experts_recompute()

        cfg2 = TransformerConfig(**_base_moe_config_kwargs())
        cfg2.moe_token_dispatcher_type = "flex"
        with pytest.raises(ValueError, match="alltoall.*allgather"):
            cfg2._validate_routed_experts_recompute()

    def test_gpt_moe_spec_builder_callable_on_cpu(self):
        """Verify standard GPT MoE layer_spec.submodules.mlp is a callable partial(MoELayer)."""
        from functools import partial

        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.transformer.moe.moe_layer import MoELayer

        layer_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=4, moe_grouped_gemm=True
        )
        assert isinstance(layer_spec.submodules.mlp, partial)
        assert layer_spec.submodules.mlp.func is MoELayer

    def test_shared_experts_compute_frozen_input_fallback_on_cpu(self, monkeypatch):
        """Frozen input must bypass shared_experts checkpoint so shared weights keep grads."""
        from megatron.core.transformer.moe import moe_layer as moe_layer_mod

        ckpt_calls = []

        def _fake_ckpt(fn, cfg, tp_group, *args, **kwargs):
            ckpt_calls.append(1)
            return fn(*args)

        monkeypatch.setattr(moe_layer_mod, "precision_aware_checkpoint", _fake_ckpt)

        layer = object.__new__(moe_layer_mod.MoELayer)
        torch.nn.Module.__init__(layer)
        layer.config = SimpleNamespace(cuda_graph_impl="none")
        layer.tp_group = None
        layer.use_shared_expert = True
        layer.shared_expert_overlap = False
        layer.shared_experts_recompute = True
        layer.training = True
        layer.shared_experts = torch.nn.Linear(8, 8)

        # Requires-grad input hits checkpoint.
        x_grad = torch.randn(4, 8, requires_grad=True)
        out_grad = layer.shared_experts_compute(x_grad)
        assert len(ckpt_calls) == 1
        assert out_grad.shape == (4, 8)

        # Frozen input falls back to eager and still produces non-zero gradients on shared weights!
        ckpt_calls.clear()
        layer.shared_experts.zero_grad()
        x_frozen = torch.randn(4, 8, requires_grad=False)
        out_frozen = layer.shared_experts_compute(x_frozen)
        assert ckpt_calls == []
        out_frozen.square().mean().backward()
        for param in layer.shared_experts.parameters():
            assert param.grad is not None and param.grad.abs().sum().item() > 0

    def test_routed_experts_compute_cpu_checkpoint_routing(self, monkeypatch):
        """Exercise MoELayer.routed_experts_compute checkpoint vs eager routing on CPU."""
        from megatron.core.transformer.moe import moe_layer as moe_layer_mod

        ckpt_called = []

        def _fake_ckpt(fn, cfg, tp_group, *args, distribute_saved_activations=False, **kwargs):
            ckpt_called.append((tp_group, distribute_saved_activations, len(args)))
            return fn(*args)

        monkeypatch.setattr(moe_layer_mod, "precision_aware_checkpoint", _fake_ckpt)

        layer = object.__new__(moe_layer_mod.MoELayer)
        torch.nn.Module.__init__(layer)
        layer.config = SimpleNamespace(overlap_dispatch_backward_with_experts_wgrad=False)
        layer.routed_experts_recompute = True
        layer.training = True
        expt_tp_sentinel = object()

        class _DummyExperts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tp_group = expt_tp_sentinel
                self.calls = 0

            def forward(self, x, counts, probs, **kw):
                self.calls += 1
                return x * probs.unsqueeze(-1), None

        layer.experts = _DummyExperts()
        dummy = torch.randn(4, 8, requires_grad=True)
        counts = torch.tensor([2, 2], dtype=torch.int64)
        probs = torch.ones(4, requires_grad=True)
        layer.token_dispatcher = SimpleNamespace(
            dispatch_postprocess=lambda h, p: (dummy, counts, probs),
            get_expert_zero_copy_buffers=lambda: (None, None),
            combine_preprocess=lambda x: x,
        )

        out, bias = layer.routed_experts_compute(dummy, probs)
        assert bias is None
        assert out.shape == dummy.shape
        assert ckpt_called == [(expt_tp_sentinel, False, 3)]
        assert layer.experts.calls == 1

        # Eval mode must bypass checkpoint.
        ckpt_called.clear()
        layer.training = False
        layer.routed_experts_compute(dummy, probs)
        assert ckpt_called == []
        assert layer.experts.calls == 2

        # Non-Tensor tokens_per_expert raises TypeError in recompute path.
        layer.training = True
        layer.token_dispatcher = SimpleNamespace(
            dispatch_postprocess=lambda h, p: (dummy, [2, 2], probs),
            get_expert_zero_copy_buffers=lambda: (None, None),
            combine_preprocess=lambda x: x,
        )
        with pytest.raises(TypeError, match="Tensor"):
            layer.routed_experts_compute(dummy, probs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestRoutedExpertsRecomputeCUDA:
    """CUDA correctness, replay-boundary, aux-loss, and state-dict parity tests."""

    def _build_moe_layer(
        self,
        *,
        recompute_modules,
        aux_loss_coeff=0.01,
        shared_expert_size=256,
        dispatcher_type="alltoall",
        seed=1234,
    ):
        from megatron.core import parallel_state
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)

        cfg = TransformerConfig(
            **_base_moe_config_kwargs(
                recompute_granularity="selective" if recompute_modules else None,
                recompute_modules=recompute_modules if recompute_modules else None,
                moe_token_dispatcher_type=dispatcher_type,
                moe_aux_loss_coeff=aux_loss_coeff,
                moe_router_load_balancing_type="aux_loss" if aux_loss_coeff > 0 else "none",
                moe_shared_expert_intermediate_size=shared_expert_size,
                moe_shared_expert_overlap=False,
                expert_model_parallel_size=parallel_state.get_expert_model_parallel_world_size(),
                tensor_model_parallel_size=parallel_state.get_tensor_model_parallel_world_size(),
                sequence_parallel=parallel_state.get_tensor_model_parallel_world_size() > 1,
            )
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=cfg.num_moe_experts, moe_grouped_gemm=True
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        # Standard GPT MoE specs store a functools.partial(MoELayer, submodules=...) builder.
        moe_layer = (
            layer_spec.submodules.mlp(config=cfg, layer_number=1, pg_collection=pg)
            .cuda()
            .to(torch.bfloat16)
        )
        return moe_layer

    def _run_forward_backward(self, moe_layer, x, *, track_calls=False):
        counts = {"route": 0, "dispatch": 0, "combine": 0, "fc1": 0, "fc2": 0, "shared": 0}
        orig_route = moe_layer.route
        orig_dispatch = moe_layer.token_dispatcher.token_dispatch
        orig_combine = moe_layer.token_dispatcher.token_combine
        orig_fc1 = moe_layer.experts.linear_fc1.forward
        orig_fc2 = moe_layer.experts.linear_fc2.forward
        orig_shared = (
            moe_layer.shared_experts.forward if moe_layer.shared_experts is not None else None
        )

        if track_calls:

            def wrap(fn, key):
                def wrapped(*a, **kw):
                    counts[key] += 1
                    return fn(*a, **kw)

                return wrapped

            moe_layer.route = wrap(orig_route, "route")
            moe_layer.token_dispatcher.token_dispatch = wrap(orig_dispatch, "dispatch")
            moe_layer.token_dispatcher.token_combine = wrap(orig_combine, "combine")
            moe_layer.experts.linear_fc1.forward = wrap(orig_fc1, "fc1")
            moe_layer.experts.linear_fc2.forward = wrap(orig_fc2, "fc2")
            if orig_shared is not None:
                moe_layer.shared_experts.forward = wrap(orig_shared, "shared")

        inp = x.detach().clone().requires_grad_(True)
        out, _ = moe_layer(inp)
        loss = out.float().square().mean()
        loss.backward()

        grads = {}
        for name, param in moe_layer.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Missing gradient for trainable parameter {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
                grads[name] = param.grad.detach().clone()
        return out.detach().clone(), inp.grad.detach().clone(), grads, counts

    def test_parity_replay_counts_and_aux_loss_single_gpu(self):
        """Verify parity, exact replay counts (router/dispatch/combine=1, experts=2), aux grad,
        eval/no_grad/frozen-input bypass, and state_dict equality."""
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            torch.manual_seed(77)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)

            layer_none = self._build_moe_layer(recompute_modules=None, aux_loss_coeff=0.01)
            layer_routed = self._build_moe_layer(
                recompute_modules=["routed_experts"], aux_loss_coeff=0.01
            )
            layer_both = self._build_moe_layer(
                recompute_modules=["routed_experts", "shared_experts"], aux_loss_coeff=0.01
            )
            layer_moe = self._build_moe_layer(recompute_modules=["moe"], aux_loss_coeff=0.01)

            # State dict and sharded_state_dict key/shape/dtype parity (no wrapper module added).
            assert list(layer_none.state_dict().keys()) == list(layer_routed.state_dict().keys())
            for k in layer_none.state_dict():
                assert layer_none.state_dict()[k].shape == layer_routed.state_dict()[k].shape
                assert layer_none.state_dict()[k].dtype == layer_routed.state_dict()[k].dtype
            ssd_none = layer_none.sharded_state_dict()
            ssd_routed = layer_routed.sharded_state_dict()
            assert list(ssd_none.keys()) == list(ssd_routed.keys())
            for k in ssd_none:
                if hasattr(ssd_none[k], "local_shape"):
                    assert ssd_none[k].local_shape == ssd_routed[k].local_shape
                    assert ssd_none[k].global_shape == ssd_routed[k].global_shape
                if hasattr(ssd_none[k], "dtype"):
                    assert ssd_none[k].dtype == ssd_routed[k].dtype

            out_n, dx_n, g_n, c_n = self._run_forward_backward(layer_none, x, track_calls=True)
            out_r, dx_r, g_r, c_r = self._run_forward_backward(layer_routed, x, track_calls=True)
            out_b, dx_b, g_b, c_b = self._run_forward_backward(layer_both, x, track_calls=True)
            _, _, _, c_m = self._run_forward_backward(layer_moe, x, track_calls=True)

            assert c_n == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 1, "fc2": 1, "shared": 1}
            assert c_r == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 2, "fc2": 2, "shared": 1}
            assert c_b == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 2, "fc2": 2, "shared": 2}
            assert c_m == {"route": 2, "dispatch": 2, "combine": 2, "fc1": 2, "fc2": 2, "shared": 2}

            assert torch.allclose(out_r, out_n, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dx_r, dx_n, atol=1e-3, rtol=1e-3)
            assert torch.allclose(out_b, out_n, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dx_b, dx_n, atol=1e-3, rtol=1e-3)
            assert set(g_r.keys()) == set(g_n.keys())
            assert set(g_b.keys()) == set(g_n.keys())
            for k in g_n:
                assert torch.allclose(g_r[k], g_n[k], atol=2e-3, rtol=2e-3), f"grad mismatch {k}"
                assert torch.allclose(g_b[k], g_n[k], atol=2e-3, rtol=2e-3), f"grad mismatch {k}"

            # Differential auxiliary-loss gradient test: prove aux loss gradient is preserved.
            layer_none_noaux = self._build_moe_layer(recompute_modules=None, aux_loss_coeff=0.0)
            layer_routed_noaux = self._build_moe_layer(
                recompute_modules=["routed_experts"], aux_loss_coeff=0.0
            )
            _, _, g_n0, _ = self._run_forward_backward(layer_none_noaux, x)
            _, _, g_r0, _ = self._run_forward_backward(layer_routed_noaux, x)
            aux_delta_none = g_n["router.weight"].float() - g_n0["router.weight"].float()
            aux_delta_routed = g_r["router.weight"].float() - g_r0["router.weight"].float()
            assert aux_delta_none.abs().max().item() > 0.0
            assert aux_delta_routed.abs().max().item() > 0.0
            rel_err = (
                (aux_delta_routed - aux_delta_none).norm() / aux_delta_none.norm().clamp_min(1e-12)
            ).item()
            assert rel_err < 2e-2, f"aux delta relative error too high: {rel_err}"

            # Eval / no_grad / frozen input bypass (including routed_experts + shared_experts
            # and router-only trainable path), compared against eager frozen baseline.
            layer_routed.eval()
            with torch.no_grad():
                out_eval, _ = layer_routed(x)
            assert torch.isfinite(out_eval).all()

            layer_none.train()
            layer_none.zero_grad()
            frozen_x = x.detach().clone().requires_grad_(False)
            for p in layer_none.router.parameters():
                p.requires_grad_(False)
            out_none_f, _ = layer_none(frozen_x)
            out_none_f.float().square().mean().backward()
            eager_frozen_grads = {
                n: p.grad.detach().clone()
                for n, p in layer_none.named_parameters()
                if p.requires_grad
            }

            for candidate_layer, check_shared in ((layer_routed, False), (layer_both, True)):
                candidate_layer.train()
                candidate_layer.zero_grad()
                for p in candidate_layer.router.parameters():
                    p.requires_grad_(False)
                out_frozen, _ = candidate_layer(frozen_x)
                out_frozen.float().square().mean().backward()
                for name, p in candidate_layer.experts.named_parameters():
                    assert (
                        p.grad is not None and p.grad.abs().sum().item() > 0
                    ), f"Missing routed expert grad under frozen input: {name}"
                    assert torch.allclose(
                        p.grad, eager_frozen_grads[f"experts.{name}"], atol=2e-3, rtol=2e-3
                    )
                if check_shared:
                    for name, p in candidate_layer.shared_experts.named_parameters():
                        assert (
                            p.grad is not None and p.grad.abs().sum().item() > 0
                        ), f"Missing shared expert grad under frozen input: {name}"
                        assert torch.allclose(
                            p.grad,
                            eager_frozen_grads[f"shared_experts.{name}"],
                            atol=2e-3,
                            rtol=2e-3,
                        )

            # Strict router-only trainable path (aux_loss=0, frozen input, frozen experts & shared):
            # proves main-loss gradient flows via permuted_probs and experts still replay 2x.
            for lyr in (layer_none_noaux, layer_routed_noaux):
                lyr.train()
                lyr.zero_grad()
                for n, p in lyr.named_parameters():
                    p.requires_grad_(n.startswith("router."))
            fc1_calls = [0]
            orig_r_fc1 = layer_routed_noaux.experts.linear_fc1.forward

            def _count_fc1(*a, **kw):
                fc1_calls[0] += 1
                return orig_r_fc1(*a, **kw)

            layer_routed_noaux.experts.linear_fc1.forward = _count_fc1
            out_nf2, _ = layer_none_noaux(frozen_x)
            out_nf2.float().square().mean().backward()
            out_rf2, _ = layer_routed_noaux(frozen_x)
            out_rf2.float().square().mean().backward()
            assert fc1_calls[0] == 2
            assert layer_routed_noaux.router.weight.grad is not None
            assert layer_routed_noaux.router.weight.grad.abs().max().item() > 0.0
            assert torch.allclose(
                layer_routed_noaux.router.weight.grad,
                layer_none_noaux.router.weight.grad,
                atol=2e-3,
                rtol=2e-3,
            )
        finally:
            Utils.destroy_model_parallel()

    def test_allgather_dispatcher_parity_single_gpu(self):
        """Verify selective 'routed_experts' parity under the 'allgather' token dispatcher."""
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:
            torch.manual_seed(99)
            x = torch.randn(32, 2, 256, device="cuda", dtype=torch.bfloat16)
            layer_none = self._build_moe_layer(
                recompute_modules=None, dispatcher_type="allgather", seed=555
            )
            layer_routed = self._build_moe_layer(
                recompute_modules=["routed_experts"], dispatcher_type="allgather", seed=555
            )
            out_n, dx_n, g_n, c_n = self._run_forward_backward(layer_none, x, track_calls=True)
            out_r, dx_r, g_r, c_r = self._run_forward_backward(layer_routed, x, track_calls=True)
            assert c_n == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 1, "fc2": 1, "shared": 1}
            assert c_r == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 2, "fc2": 2, "shared": 1}
            assert torch.allclose(out_r, out_n, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dx_r, dx_n, atol=1e-3, rtol=1e-3)
            for k in g_n:
                assert torch.allclose(g_r[k], g_n[k], atol=2e-3, rtol=2e-3), f"grad mismatch {k}"
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.parametrize("fp8_recipe", ["delayed", "tensorwise"])
    def test_fp8_parity_single_gpu(self, fp8_recipe):
        """Verify selective 'routed_experts' FP8 parity and replay counts across 2 steps."""
        from transformer_engine.pytorch.fp8 import check_fp8_support

        fp8_available, fp8_reason = check_fp8_support()
        if not fp8_available:
            pytest.skip(f"FP8 unsupported on this device: {fp8_reason}")

        from megatron.core.fp8_utils import get_fp8_context
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1)
        try:

            def _build_fp8(recompute_modules):
                torch.manual_seed(321)
                torch.cuda.manual_seed(321)
                model_parallel_cuda_manual_seed(321)
                extra = (
                    dict(recompute_granularity="selective", recompute_modules=recompute_modules)
                    if recompute_modules
                    else dict(recompute_granularity=None, recompute_modules=None)
                )
                cfg = TransformerConfig(
                    **_base_moe_config_kwargs(
                        hidden_size=256,
                        ffn_hidden_size=512,
                        moe_ffn_hidden_size=512,
                        num_moe_experts=4,
                        moe_router_topk=2,
                        moe_shared_expert_intermediate_size=256,
                        moe_shared_expert_overlap=False,
                        fp8="hybrid",
                        fp8_recipe=fp8_recipe,
                        fp8_amax_history_len=4,
                        fp8_amax_compute_algo="max",
                        **extra,
                    )
                )
                spec = get_gpt_layer_with_transformer_engine_spec(
                    num_experts=4, moe_grouped_gemm=True
                )
                pg = ProcessGroupCollection.use_mpu_process_groups()
                layer = (
                    spec.submodules.mlp(config=cfg, layer_number=1, pg_collection=pg)
                    .cuda()
                    .to(torch.bfloat16)
                )
                return cfg, layer

            cfg_n, layer_n = _build_fp8(None)
            cfg_r, layer_r = _build_fp8(["routed_experts"])
            assert layer_n.routed_experts_recompute is False
            assert layer_r.routed_experts_recompute is True
            layer_r.load_state_dict(layer_n.state_dict())

            torch.manual_seed(77)
            x = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.1
            dy = torch.randn(64, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.1

            def _attach_counters(layer):
                counts = {"route": 0, "dispatch": 0, "combine": 0, "fc1": 0, "fc2": 0}
                orig_route = layer.route
                orig_disp = layer.token_dispatcher.token_dispatch
                orig_comb = layer.token_dispatcher.token_combine
                orig_fc1 = layer.experts.linear_fc1.forward
                orig_fc2 = layer.experts.linear_fc2.forward

                def _wrap(fn, key):
                    def _wrapped(*a, **kw):
                        counts[key] += 1
                        return fn(*a, **kw)

                    return _wrapped

                layer.route = _wrap(orig_route, "route")
                layer.token_dispatcher.token_dispatch = _wrap(orig_disp, "dispatch")
                layer.token_dispatcher.token_combine = _wrap(orig_comb, "combine")
                layer.experts.linear_fc1.forward = _wrap(orig_fc1, "fc1")
                layer.experts.linear_fc2.forward = _wrap(orig_fc2, "fc2")
                return counts

            counts_n = _attach_counters(layer_n)
            counts_r = _attach_counters(layer_r)

            for _step in range(2):
                for k in counts_n:
                    counts_n[k] = 0
                    counts_r[k] = 0
                x_n = x.detach().clone().requires_grad_(True)
                x_r = x.detach().clone().requires_grad_(True)
                layer_n.zero_grad(set_to_none=True)
                layer_r.zero_grad(set_to_none=True)

                with get_fp8_context(cfg_n, layer_no=0):
                    y_n, _ = layer_n(x_n)
                y_n.backward(dy)

                with get_fp8_context(cfg_r, layer_no=0):
                    y_r, _ = layer_r(x_r)
                y_r.backward(dy)

                assert counts_n == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 1, "fc2": 1}
                assert counts_r == {"route": 1, "dispatch": 1, "combine": 1, "fc1": 2, "fc2": 2}
                assert torch.isfinite(y_n).all() and torch.isfinite(y_r).all()
                assert torch.isfinite(x_n.grad).all() and torch.isfinite(x_r.grad).all()
                assert torch.allclose(y_r, y_n, atol=1e-3, rtol=1e-3)
                assert torch.allclose(x_r.grad, x_n.grad, atol=1e-3, rtol=1e-3)
                checked_grads = 0
                for (n1, p1), (n2, p2) in zip(
                    layer_n.named_parameters(), layer_r.named_parameters()
                ):
                    assert n1 == n2
                    if not p1.requires_grad:
                        continue
                    assert (
                        p1.grad is not None and p2.grad is not None
                    ), f"Missing FP8 ({fp8_recipe}) grad on {n1}"
                    assert (
                        torch.isfinite(p1.grad).all() and torch.isfinite(p2.grad).all()
                    ), f"Non-finite FP8 ({fp8_recipe}) grad on {n1}"
                    assert torch.allclose(
                        p2.grad, p1.grad, atol=2e-3, rtol=2e-3
                    ), f"FP8 ({fp8_recipe}) grad mismatch on {n1}"
                    checked_grads += 1
                assert checked_grads > 0
        finally:
            Utils.destroy_model_parallel()
