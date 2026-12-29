# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import gc
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import (
    HAVE_TE,
    CheckpointWithoutOutputManager,
    MHCCheckpointManager,
    initialize_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    _CudagraphGlobalRecord,
    _CudaGraphRunner,
    create_cudagraphs,
)
from megatron.core.transformer.enums import AttnMaskType, CudaGraphModule, InferenceCudaGraphScope
from megatron.core.transformer.hyper_connection_transformer_layer import (
    HyperConnectionTransformerLayer,
)
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.residual_recompute import (
    ResidualStreamRecomputeContext,
    build_residual_stream_recompute_plan,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    MoETransformerLayer,
    TransformerLayer,
    TransformerLayerSubmodules,
    get_transformer_layer_offset,
)
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils


def _make_mhc_config(hidden_size=64, num_streams=4, **extra):
    """Build a TransformerConfig with common MHC defaults.

    Any default can be overridden via **extra
    (e.g. ``_make_mhc_config(num_layers=8, recompute_modules=["core_attn", "mhc"])``).
    """
    base = dict(
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=4,
        use_cpu_initialization=True,
        enable_hyper_connections=True,
        num_residual_streams=num_streams,
        mhc_sinkhorn_iterations=5,
        mhc_init_gating_factor=0.01,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    base.update(extra)
    return TransformerConfig(**base)


def _make_cuda_graph_gpt_block(**config_kwargs):
    cfg = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        **config_kwargs,
    )
    from megatron.core.transformer.transformer_block import TransformerBlock

    return TransformerBlock(cfg, get_gpt_layer_with_transformer_engine_spec())


def _reset_cudagraph_state():
    _CudagraphGlobalRecord.cudagraph_created = False
    _CudagraphGlobalRecord.cudagraph_record = []
    CudaGraphManager.global_mempool = None
    torch.cuda.synchronize()


def _all_layers_have_manager(block) -> bool:
    return all(hasattr(layer, 'cudagraph_manager') for layer in block.layers)


def _no_layers_have_manager(block) -> bool:
    return all(not hasattr(layer, 'cudagraph_manager') for layer in block.layers)


def _make_mhc_layer_spec(*, stages="both", **kwargs):
    """Build a layer spec with HyperConnectionModule submodules.

    This helper patches the mHC submodules directly so these layer tests do not
    depend on GPT-spec wiring.
    """
    from megatron.core.transformer.hyper_connection import HyperConnectionModule

    layer_spec = get_gpt_layer_with_transformer_engine_spec(**kwargs)
    layer_spec.module = HyperConnectionTransformerLayer
    layer_spec.submodules.self_attention_hyper_connection = HyperConnectionModule
    layer_spec.submodules.mlp_hyper_connection = HyperConnectionModule
    if stages == "attention":
        layer_spec.submodules.pre_mlp_layernorm = IdentityOp
        layer_spec.submodules.mlp = IdentityOp
        layer_spec.submodules.mlp_bda = IdentityFuncOp
        layer_spec.submodules.mlp_hyper_connection = IdentityOp
    elif stages == "mlp":
        layer_spec.submodules.input_layernorm = IdentityOp
        layer_spec.submodules.self_attention = IdentityOp
        layer_spec.submodules.self_attn_bda = IdentityFuncOp
        layer_spec.submodules.self_attention_hyper_connection = IdentityOp
    return layer_spec


class TestParallelTransformerLayer:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        self.parallel_transformer_layer = TransformerLayer(
            transformer_config, get_gpt_layer_with_transformer_engine_submodules()
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    def test_activation_must_be_positional(self):
        with pytest.raises(TypeError, match="hidden_states"):
            self.parallel_transformer_layer(hidden_states=torch.empty(0), attention_mask=None)

    @pytest.mark.single_rank
    def test_constructor(self):
        parallel_transformer_layer = self.parallel_transformer_layer
        assert isinstance(parallel_transformer_layer, TransformerLayer)
        assert parallel_transformer_layer.layer_number == 1
        # The TE dense spec fuses both norms into their following linears, leaving
        # IdentityOp placeholders that must not be checkpointed independently.
        assert not parallel_transformer_layer.mhc_checkpoint_input_layernorm
        assert not parallel_transformer_layer.mhc_checkpoint_pre_mlp_layernorm

        num_weights = sum([p.numel() for p in parallel_transformer_layer.parameters()])
        assert num_weights == 1884

    @pytest.mark.parametrize("cp_comm_type", ["all_gather", ["p2p", "all_gather"]])
    def test_dynamic_cp_passes_cp_comm_type_at_configured_cp1(self, cp_comm_type):
        seen = {}

        class RecordingAttention(torch.nn.Module):
            def __init__(self, *, cp_comm_type=None, **_kwargs):
                super().__init__()
                seen["cp_comm_type"] = cp_comm_type

        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            context_parallel_size=1,
            dynamic_context_parallel=True,
            max_seqlen_per_dp_cp_rank=128,
            cp_comm_type=cp_comm_type,
            # Required by TransformerConfig whenever dynamic_context_parallel is set:
            # loss scaling cannot use the static TP x CP group once CP groups are picked
            # per microbatch. This test only records cp_comm_type plumbing, so the flag
            # is incidental to what it covers.
            calculate_per_token_loss=True,
        )

        for layer_number in (1, 2):
            TransformerLayer(
                config,
                TransformerLayerSubmodules(self_attention=RecordingAttention),
                layer_number=layer_number,
            )

            expected = (
                cp_comm_type[layer_number - 1] if isinstance(cp_comm_type, list) else cp_comm_type
            )
            assert seen["cp_comm_type"] == expected

    def test_fp8_mlp_recompute_forwards_mlp_kwargs_through_checkpoint(self, monkeypatch):
        """FP8 MLP recompute must deliver ``padding_mask`` and the MoE kwargs to the MLP.

        ``te_checkpoint`` only receives the hidden states positionally; every other MLP
        argument travels as a keyword and must survive the checkpoint boundary (TE's own
        ``_CheckpointFunction`` forwards kwargs, torch's reentrant fallback rejects them).
        """
        import megatron.core.extensions.transformer_engine as transformer_engine
        import megatron.core.transformer.transformer_layer as transformer_layer_module

        layer = self.parallel_transformer_layer
        layer.config.fp8 = "hybrid"
        layer.recompute_mlp = True
        # Mark the layer as MoE so ``_run_mlp`` builds ``input_ids``/``packed_seq_params``
        # kwargs; ``_maybe_unflatten_for_moe`` stays a no-op without ``tokens_per_sample``.
        layer.is_moe_layer = True

        seen = {}

        class RecordingMLP(torch.nn.Module):
            def forward(
                self, hidden_states, padding_mask=None, input_ids=None, packed_seq_params=None
            ):
                seen["padding_mask"] = padding_mask
                seen["input_ids"] = input_ids
                seen["packed_seq_params"] = packed_seq_params
                return hidden_states + 1, None

        layer.mlp = RecordingMLP()
        monkeypatch.setattr(
            layer,
            "_pre_mlp_layernorm_and_residual",
            lambda hidden_states, **_kwargs: (hidden_states, hidden_states, ()),
        )
        monkeypatch.setattr(transformer_layer_module, "nvtx_range_push", lambda **kwargs: None)
        monkeypatch.setattr(transformer_layer_module, "nvtx_range_pop", lambda **kwargs: None)

        def checkpoint(forward_func, _distribute, _rng_tracker, _tp_group, *args, **kwargs):
            seen["checkpoint_args"] = args
            seen["checkpoint_kwargs"] = kwargs
            return forward_func(*args, **kwargs)

        monkeypatch.setattr(transformer_engine, "te_checkpoint", checkpoint)

        hidden_states = torch.randn(4, 2, layer.config.hidden_size)
        padding_mask = torch.ones(2, 4, dtype=torch.bool)
        input_ids = torch.arange(8, dtype=torch.long).view(2, 4)
        packed_seq_params = PackedSeqParams(qkv_format="thd")
        output_with_bias, residual = layer._forward_mlp_output_with_bias(
            hidden_states,
            padding_mask=padding_mask,
            packed_seq_params=packed_seq_params,
            input_ids=input_ids,
        )

        # Only the checkpointed activation is positional; nothing else may leak into args.
        assert len(seen["checkpoint_args"]) == 1
        assert seen["checkpoint_args"][0] is hidden_states
        assert set(seen["checkpoint_kwargs"]) == {"padding_mask", "input_ids", "packed_seq_params"}
        assert seen["padding_mask"] is padding_mask
        assert seen["input_ids"] is input_ids
        assert seen["packed_seq_params"] is packed_seq_params
        assert torch.equal(output_with_bias[0], hidden_states + 1)
        assert output_with_bias[1] is None
        assert residual is hidden_states

    def test_offload_scope_in_cuda_graph_preserves_gpt_rules(self):
        """The shared helper keeps the existing GPT attention/dense-MLP scope rules."""
        layer = self.parallel_transformer_layer
        layer.config.fine_grained_activation_offloading = True
        layer.offload_qkv_linear = False
        layer.offload_core_attn = True
        layer.offload_attn_proj = False
        layer.offload_mlp_norm = False
        layer.is_moe_layer = False

        layer.config.cuda_graph_modules = [CudaGraphModule.attn]
        assert layer.offload_scope_in_cuda_graph()

        layer.offload_core_attn = False
        assert not layer.offload_scope_in_cuda_graph()

        layer.config.cuda_graph_modules = [CudaGraphModule.mlp]
        layer.offload_mlp_norm = True
        assert layer.offload_scope_in_cuda_graph()

        layer.is_moe_layer = True
        assert not layer.offload_scope_in_cuda_graph()

    def test_offload_scope_in_cuda_graph_can_require_concrete_branches(self):
        """Hybrid split layers ignore configured scopes backed only by IdentityOp."""
        from megatron.core.transformer.identity_op import IdentityOp

        layer = self.parallel_transformer_layer
        layer.config.fine_grained_activation_offloading = True
        layer.config.cuda_graph_modules = [CudaGraphModule.attn, CudaGraphModule.mlp]
        layer.offload_qkv_linear = False
        layer.offload_core_attn = True
        layer.offload_attn_proj = False
        layer.offload_mlp_norm = True
        layer.is_moe_layer = False
        layer.self_attention = IdentityOp()
        layer.cross_attention = IdentityOp()
        layer.mlp = IdentityOp()

        # The default intentionally preserves GPT's config-based rule.
        assert layer.offload_scope_in_cuda_graph()
        assert not layer.offload_scope_in_cuda_graph(require_concrete_modules=True)

        layer.self_attention = torch.nn.Linear(2, 2)
        assert layer.offload_scope_in_cuda_graph(require_concrete_modules=True)

        layer.offload_core_attn = False
        layer.mlp = torch.nn.Linear(2, 2)
        assert layer.offload_scope_in_cuda_graph(require_concrete_modules=True)

    def test_set_offload_modules_requires_concrete_attention_branch(self, monkeypatch):
        """The stored capture flag must not survive on an attention-free split layer."""
        import megatron.core.transformer.transformer_layer_mixins as transformer_layer_mixins_module
        from megatron.core.transformer.identity_op import IdentityOp

        layer = self.parallel_transformer_layer
        layer.config.fine_grained_activation_offloading = True
        layer.config.offload_modules = ['core_attn']
        layer.config.cuda_graph_impl = "transformer_engine"
        layer.config.cuda_graph_modules = [CudaGraphModule.attn]
        layer.config.cuda_graph_warmup_steps = 1
        layer.is_moe_layer = False
        # TE graph registration owns the offload-in-graph flag and its version gates. Keep the
        # shared offload stream/event out of this flag check.
        monkeypatch.setattr(
            transformer_layer_mixins_module, 'is_torch_min_version', lambda _version: True
        )
        monkeypatch.setattr(
            transformer_layer_mixins_module, 'is_te_min_version', lambda _version: True
        )
        monkeypatch.setattr(layer, 'get_offload_interface', lambda: None)

        # A normal GPT attention layer owns the configured core-attention boundary.
        assert not isinstance(layer.self_attention, IdentityOp)
        layer._set_offload_modules()
        layer.register_te_cuda_graph()
        assert layer.offload_module_in_cuda_graph

        # A split Hybrid MoE tail shares the config but has no attention body.
        layer.self_attention = IdentityOp()
        layer.cross_attention = IdentityOp()
        layer._set_offload_modules()
        layer.register_te_cuda_graph()
        assert not layer.offload_module_in_cuda_graph

    def test_split_branch_norms_join_mhc_recompute_manager(self, monkeypatch):
        """Explicit norms in split hybrid branches use the unified mHC manager."""
        from contextlib import nullcontext

        import megatron.core.transformer.transformer_layer as transformer_layer_module

        def build_layernorm(config, hidden_size, eps):
            del config
            return torch.nn.LayerNorm(hidden_size, eps=eps)

        submodules = transformer_layer_module.TransformerLayerSubmodules(
            input_layernorm=build_layernorm, pre_mlp_layernorm=build_layernorm
        )
        layer = TransformerLayer(self.parallel_transformer_layer.config, submodules)
        assert layer.mhc_checkpoint_input_layernorm
        assert layer.mhc_checkpoint_pre_mlp_layernorm
        assert not layer.recompute_input_layernorm
        assert not layer.recompute_pre_mlp_layernorm
        layer.off_interface = lambda _enabled, hidden_states, _name: nullcontext(hidden_states)

        class IdentityBranch(torch.nn.Module):
            def forward(self, hidden_states, **_kwargs):
                return hidden_states, None

        layer.self_attention = IdentityBranch()
        layer.mlp = IdentityBranch()
        layer.is_moe_layer = False

        seen_managers = []
        retained_inputs = []
        discarded_outputs = []

        class RecordingCheckpoint:
            def __init__(self, fp8=False, ckpt_manager=None, retain_input_tensors=False):
                del fp8
                seen_managers.append(ckpt_manager)
                retained_inputs.append(retain_input_tensors)

            def checkpoint(self, function, *args):
                return function(*args)

            def discard_output_and_register_recompute(self, hook_tensor):
                discarded_outputs.append(hook_tensor)

        monkeypatch.setattr(
            transformer_layer_module.tensor_parallel, "CheckpointWithoutOutput", RecordingCheckpoint
        )
        monkeypatch.setattr(transformer_layer_module, "nvtx_range_push", lambda **_kwargs: None)
        monkeypatch.setattr(transformer_layer_module, "nvtx_range_pop", lambda **_kwargs: None)

        hidden_states = torch.randn(4, 2, layer.config.hidden_size)

        layer._forward_self_attention_output_with_bias(hidden_states)
        layer._forward_mlp_output_with_bias(hidden_states)
        assert seen_managers == []

        manager = MHCCheckpointManager()
        attention_output, _, _ = layer._forward_self_attention_output_with_bias(
            hidden_states, mhc_recompute_manager=manager
        )
        mlp_output, _ = layer._forward_mlp_output_with_bias(
            hidden_states, mhc_recompute_manager=manager
        )

        assert seen_managers == [manager, manager]
        assert retained_inputs == [False, False]
        assert len(discarded_outputs) == 1
        assert discarded_outputs[0] is attention_output[0]
        assert mlp_output[0].shape == hidden_states.shape

    @pytest.mark.single_rank
    @pytest.mark.parametrize("threshold, is_hash_layer", [(None, False), (0, False), (2, True)])
    def test_function_moe_builder_receives_hash_layer_threshold(self, threshold, is_hash_layer):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="allgather",
            moe_num_hash_layers=1,
            hash_moe_vocab_size=32,
            use_cpu_initialization=True,
        )
        moe_builder = get_moe_module_spec(use_te=False, num_experts=2, moe_grouped_gemm=False)

        def build_moe(**kwargs):
            return moe_builder(**kwargs)

        submodules = TransformerLayerSubmodules(mlp=build_moe)
        layer = TransformerLayer(
            config,
            submodules,
            layer_number=2,
            add_layer_offset=False,
            hash_moe_layer_threshold=threshold,
        )

        assert layer.mlp.router.hash_moe_layer_threshold == threshold
        assert layer.mlp.router.is_hash_layer is is_hash_layer

    @pytest.mark.single_rank
    def test_mtp_flag_is_forwarded_to_attention(self):
        """All attention builders receive the MTP-layer flag."""
        config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        config.experimental_attention_variant = "gdn"
        strict_attention_spec = object()
        submodules = TransformerLayerSubmodules(self_attention=strict_attention_spec)
        attention_kwargs = {}

        def fake_build_module(spec, *args, **kwargs):
            if spec is strict_attention_spec:
                attention_kwargs.update(kwargs)
            return torch.nn.Identity()

        with patch(
            "megatron.core.transformer.transformer_layer.build_module",
            side_effect=fake_build_module,
        ):
            TransformerLayer(config, submodules, is_mtp_layer=True)

        assert attention_kwargs["is_mtp_layer"] is True

    @pytest.mark.single_rank
    def test_gpu_forward(self):
        parallel_transformer_layer = self.parallel_transformer_layer
        config: TransformerConfig = parallel_transformer_layer.config
        sequence_length = 32
        micro_batch_size = 2
        parallel_transformer_layer.cuda()
        parallel_transformer_layer.eval()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        output, context = parallel_transformer_layer(hidden_states, attention_mask=attention_mask)
        assert not parallel_transformer_layer.supports_two_stage_attention()
        assert context is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.10.0")),
        reason="TE CUDA graph kwargs require TransformerEngine >= 1.10",
    )
    def test_te_cuda_graph_omits_absent_attention_mask(self):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            create_attention_mask_in_dataloader=False,
        )
        layer = TransformerLayer(config, get_gpt_layer_with_transformer_engine_submodules())

        static_inputs = layer.get_layer_static_inputs(seq_length=32, micro_batch_size=1)
        assert "attention_mask" not in static_inputs

        hidden_states = torch.ones((32, 1, config.hidden_size), device="cuda")
        _, cudagraph_kwargs = layer._get_te_cuda_graph_replay_args(
            hidden_states, attention_mask=None
        )
        assert "attention_mask" not in cudagraph_kwargs

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.10.0")),
        reason="TE CUDA graph kwargs require TransformerEngine >= 1.10",
    )
    def test_te_cuda_graph_keeps_configured_attention_mask(self):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            create_attention_mask_in_dataloader=True,
        )
        layer = TransformerLayer(config, get_gpt_layer_with_transformer_engine_submodules())

        static_inputs = layer.get_layer_static_inputs(seq_length=32, micro_batch_size=1)
        assert static_inputs["attention_mask"].shape == (1, 1, 32, 32)

        hidden_states = torch.ones((32, 1, config.hidden_size), device="cuda")
        _, cudagraph_kwargs = layer._get_te_cuda_graph_replay_args(
            hidden_states, attention_mask=None
        )
        assert cudagraph_kwargs["attention_mask"].shape == (1, 1, 32, 32)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.10.0")),
        reason="TE CUDA graph kwargs require TransformerEngine >= 1.10",
    )
    def test_te_cuda_graph_warns_when_omitting_padding_attention_mask(self, monkeypatch):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            create_attention_mask_in_dataloader=False,
        )
        layer = TransformerLayer(config, get_gpt_layer_with_transformer_engine_submodules())
        layer.self_attention.attn_mask_type = AttnMaskType.padding

        warning_messages = []
        monkeypatch.setattr(
            "megatron.core.transformer.transformer_layer_mixins.log_single_rank",
            lambda _logger, _level, message: warning_messages.append(message),
        )

        static_inputs = layer.get_layer_static_inputs(seq_length=32, micro_batch_size=1)

        assert "attention_mask" not in static_inputs
        assert any(
            "attn_mask_type=padding may require an explicit mask" in msg for msg in warning_messages
        )

    @pytest.mark.single_rank
    def test_chunked_mlp(self):
        with torch.no_grad():
            num_layers = 2
            hidden_size = 12
            num_attention_heads = 4
            sequence_length = 32
            micro_batch_size = 2

            transformer_config = TransformerConfig(
                num_layers=num_layers,
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                mlp_chunks_for_prefill=1,
                mlp_chunks_for_training=1,
                add_bias_linear=True,
                use_cpu_initialization=True,
                hidden_dropout=0.0,
                attention_dropout=0.0,
            )
            parallel_transformer_layer = TransformerLayer(
                transformer_config, get_gpt_layer_with_transformer_engine_submodules()
            )
            parallel_transformer_layer.cuda()

            # [sequence length, batch size, hidden size]
            torch.manual_seed(42)
            input_hidden_states = torch.randn((sequence_length, micro_batch_size, hidden_size))
            input_hidden_states = input_hidden_states.cuda()

            attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

            # Test chunked prefill: chunks=1 vs chunks=4 should be identical
            parallel_transformer_layer.eval()
            inference_context = StaticInferenceContext(
                max_batch_size=micro_batch_size, max_sequence_length=sequence_length
            )
            outputs = {}
            with InferenceMode.active():
                for mlp_chunks_for_prefill in [1, 4]:
                    transformer_config.mlp_chunks_for_prefill = mlp_chunks_for_prefill
                    hidden_states, context = parallel_transformer_layer(
                        input_hidden_states,
                        attention_mask=attention_mask,
                        inference_context=inference_context,
                    )
                    assert hidden_states.shape[0] == sequence_length
                    assert hidden_states.shape[1] == micro_batch_size
                    assert hidden_states.shape[2] == hidden_size
                    outputs[mlp_chunks_for_prefill] = (hidden_states, context)

            assert torch.equal(outputs[1][0], outputs[4][0])

            # Test chunked training: chunks=1 vs chunks=4 should be identical
            parallel_transformer_layer.train()
            outputs = {}
            for mlp_chunks_for_training in [1, 4]:
                transformer_config.mlp_chunks_for_training = mlp_chunks_for_training
                hidden_states, context = parallel_transformer_layer(
                    input_hidden_states, attention_mask=attention_mask, inference_context=None
                )
                assert hidden_states.shape[0] == sequence_length
                assert hidden_states.shape[1] == micro_batch_size
                assert hidden_states.shape[2] == hidden_size
                outputs[mlp_chunks_for_training] = (hidden_states, context)

            assert torch.equal(outputs[1][0], outputs[4][0])

        # Test gradient equivalence: chunked vs non-chunked training
        parallel_transformer_layer.train()
        grads = {}
        for mlp_chunks_for_training in [1, 4]:
            transformer_config.mlp_chunks_for_training = mlp_chunks_for_training
            parallel_transformer_layer.zero_grad()
            hidden_states, _ = parallel_transformer_layer(
                input_hidden_states, attention_mask=attention_mask, inference_context=None
            )
            loss = hidden_states.sum()
            loss.backward()
            grads[mlp_chunks_for_training] = {
                name: param.grad.clone()
                for name, param in parallel_transformer_layer.named_parameters()
                if param.grad is not None
            }

        for name in grads[1]:
            assert torch.allclose(grads[1][name], grads[4][name], atol=1e-6), (
                f"Gradient mismatch for {name}: "
                f"max diff={torch.max(torch.abs(grads[1][name] - grads[4][name])).item()}"
            )

    @pytest.mark.single_rank
    def test_get_layer_offset(self):
        config = self.parallel_transformer_layer.config
        assert get_transformer_layer_offset(config) == 0

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "config_params,expected_offsets",
        [
            # Test case 1: Both first and last stages set (30 layers: 8+6+6+10)
            (
                {
                    "num_layers": 30,
                    "pipeline_model_parallel_size": 4,
                    "virtual_pipeline_model_parallel_size": 2,
                    "num_layers_in_first_pipeline_stage": 8,
                    "num_layers_in_last_pipeline_stage": 10,
                    "pipeline_dtype": torch.bfloat16,
                },
                {
                    (0, 0): 0,  # Stage 0, VP 0: layers 0-3
                    (0, 1): 15,  # Stage 0, VP 1: layers 15-18
                    (1, 0): 4,  # Stage 1, VP 0: layers 4-6
                    (1, 1): 19,  # Stage 1, VP 1: layers 19-21
                    (2, 0): 7,  # Stage 2, VP 0: layers 7-9
                    (2, 1): 22,  # Stage 2, VP 1: layers 22-24
                    (3, 0): 10,  # Stage 3, VP 0: layers 10-14
                    (3, 1): 25,  # Stage 3, VP 1: layers 25-29
                },
            ),
            # Test case 2: Only first stage set (26 layers: 8+6+6+6)
            (
                {
                    "num_layers": 26,
                    "pipeline_model_parallel_size": 4,
                    "virtual_pipeline_model_parallel_size": 2,
                    "num_layers_in_first_pipeline_stage": 8,
                    "num_layers_in_last_pipeline_stage": None,
                    "pipeline_dtype": torch.bfloat16,
                },
                {
                    (0, 0): 0,  # Stage 0, VP 0: layers 0-3
                    (0, 1): 13,  # Stage 0, VP 1: layers 13-16
                    (1, 0): 4,  # Stage 1, VP 0: layers 4-6
                    (1, 1): 17,  # Stage 1, VP 1: layers 17-19
                    (2, 0): 7,  # Stage 2, VP 0: layers 7-9
                    (2, 1): 20,  # Stage 2, VP 1: layers 20-22
                    (3, 0): 10,  # Stage 3, VP 0: layers 10-12
                    (3, 1): 23,  # Stage 3, VP 1: layers 23-25
                },
            ),
            # Test case 3: Only last stage set (26 layers: 6+6+6+8)
            (
                {
                    "num_layers": 26,
                    "pipeline_model_parallel_size": 4,
                    "virtual_pipeline_model_parallel_size": 2,
                    "num_layers_in_first_pipeline_stage": None,
                    "num_layers_in_last_pipeline_stage": 8,
                    "pipeline_dtype": torch.bfloat16,
                },
                {
                    (0, 0): 0,  # Stage 0, VP 0: layers 0-2
                    (0, 1): 13,  # Stage 0, VP 1: layers 13-15
                    (1, 0): 3,  # Stage 1, VP 0: layers 3-5
                    (1, 1): 16,  # Stage 1, VP 1: layers 16-18
                    (2, 0): 6,  # Stage 2, VP 0: layers 6-8
                    (2, 1): 19,  # Stage 2, VP 1: layers 19-21
                    (3, 0): 9,  # Stage 3, VP 0: layers 9-12
                    (3, 1): 22,  # Stage 3, VP 1: layers 22-25
                },
            ),
            # Test case 4: Even distribution (24 layers: 6+6+6+6)
            (
                {
                    "num_layers": 24,
                    "pipeline_model_parallel_size": 4,
                    "virtual_pipeline_model_parallel_size": 2,
                    "num_layers_in_first_pipeline_stage": None,
                    "num_layers_in_last_pipeline_stage": None,
                    "pipeline_dtype": torch.bfloat16,
                },
                {
                    (0, 0): 0,  # Stage 0, VP 0: layers 0-2
                    (0, 1): 12,  # Stage 0, VP 1: layers 12-14
                    (1, 0): 3,  # Stage 1, VP 0: layers 3-5
                    (1, 1): 15,  # Stage 1, VP 1: layers 15-17
                    (2, 0): 6,  # Stage 2, VP 0: layers 6-8
                    (2, 1): 18,  # Stage 2, VP 1: layers 18-20
                    (3, 0): 9,  # Stage 3, VP 0: layers 9-11
                    (3, 1): 21,  # Stage 3, VP 1: layers 21-23
                },
            ),
        ],
    )
    def test_get_layer_offset_parametrized(self, config_params, expected_offsets):
        """
        Parametrized test for get_transformer_layer_offset with different configurations.
        Tests various combinations of first/last stage settings and virtual pipeline sizes.

        This test verifies that the layer offset calculation correctly handles:
        - Asymmetric pipeline stages (different layer counts per stage)
        - Virtual pipeline parallelism (splitting physical stages into virtual stages)
        - Various combinations of first/last stage configurations

        The expected_offsets dictionary maps (pipeline_rank, vp_stage) tuples to
        the expected starting layer index for that stage combination.
        """

        config = TransformerConfig(
            hidden_size=512, num_attention_heads=8, use_cpu_initialization=True, **config_params
        )

        for (pipeline_rank, vp_stage), expected_offset in expected_offsets.items():
            original_get_pipeline_rank = parallel_state.get_pipeline_model_parallel_rank
            parallel_state.set_pipeline_model_parallel_rank(pipeline_rank)

            try:
                actual_offset = get_transformer_layer_offset(config, vp_stage)
                assert actual_offset == expected_offset, (
                    f"Expected offset {expected_offset} for pipeline rank {pipeline_rank}, "
                    f"VP stage {vp_stage}, but got {actual_offset}"
                )
            finally:
                parallel_state.set_pipeline_model_parallel_rank(original_get_pipeline_rank)

    @pytest.mark.parametrize('order', ['tp-pp-dp', 'tp-dp-pp'])
    @pytest.mark.parametrize('tp_pp', [(4, 2), (1, 1), (8, 1), (2, 2)])
    def test_sharded_state_dict(self, tp_pp, order):
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(*tp_pp, order=order)

        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=8, use_cpu_initialization=True
        )
        parallel_transformer_layer = TransformerLayer(
            transformer_config, get_gpt_layer_with_transformer_engine_submodules()
        )

        sharded_state_dict = parallel_transformer_layer.sharded_state_dict()

        extra_states = {k: v for k, v in sharded_state_dict.items() if k.endswith('extra_state')}
        sharded_tensors = {
            k: v for k, v in sharded_state_dict.items() if not k.endswith('extra_state')
        }
        assert all(isinstance(t, ShardedObject) for t in extra_states.values())
        assert all(isinstance(t, ShardedTensor) for t in sharded_tensors.values())

        # Test all local shapes
        tensor_local_shapes = {k: v.local_shape for k, v in sharded_tensors.items()}
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        assert tensor_local_shapes == get_tensor_shapes_for_tp(transformer_config, tp_size)

        # Test all global shapes. Prepend num layers in front of expected shapes
        tensor_global_shapes = {k: v.global_shape for k, v in sharded_tensors.items()}
        expected_global_shapes = get_tensor_shapes_for_tp(transformer_config, 1)
        assert tensor_global_shapes == expected_global_shapes

        # Test ShardedTensor keys
        for state_dict_key, sh_ten in sharded_tensors.items():
            assert state_dict_key == sh_ten.key

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)


def get_tensor_shapes_for_tp(transformer_config, tp_size):
    hs = transformer_config.hidden_size
    return {
        'mlp.linear_fc1.layer_norm_weight': (hs,),
        'mlp.linear_fc1.layer_norm_bias': (hs,),
        'mlp.linear_fc1.weight': (hs * 4 // tp_size, hs),
        'mlp.linear_fc1.bias': (hs * 4 // tp_size,),
        'mlp.linear_fc2.weight': (hs, hs * 4 // tp_size),
        'mlp.linear_fc2.bias': (hs,),
        'self_attention.linear_proj.weight': (hs, hs // tp_size),
        'self_attention.linear_proj.bias': (hs,),
        'self_attention.linear_qkv.layer_norm_weight': (hs,),
        'self_attention.linear_qkv.layer_norm_bias': (hs,),
        'self_attention.linear_qkv.weight': (hs * 3 // tp_size, hs),
        'self_attention.linear_qkv.bias': (hs * 3 // tp_size,),
    }


class TestTransformerLayerWithHyperConnectionRecomputeDevFeatures:
    """Test TransformerLayer with HyperConnection and MHC block recomputation."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _create_layer_with_hyper_connection(
        self, hidden_size=64, num_streams=4, layer_number=1, **extra
    ):
        """Create a HyperConnectionTransformerLayer with hyper connection enabled."""
        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            recompute_modules=["core_attn", "mhc"],
            recompute_granularity='selective',
            **extra,
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec(enable_hyper_connection=True)
        layer = HyperConnectionTransformerLayer(
            config, layer_spec.submodules, layer_number=layer_number
        )
        layer.cuda()
        return layer, config

    def test_forward_with_hyper_connection_recompute(self):
        """
        Test that TransformerLayer forward works correctly with HyperConnection
        and MHC block recomputation enabled.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2

        layer, config = self._create_layer_with_hyper_connection(hidden_size, num_streams)
        layer.train()  # Enable training mode for recomputation

        # Input shape: [seq_len, batch_size, n * hidden_size] for hyper connections
        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Create manager for MHC block recomputation
        manager = MHCCheckpointManager()

        # Forward pass with recompute manager
        manager.is_last_layer_in_recompute_block = True
        output, context = layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            mhc_recompute_manager=manager,
        )

        # Verify output shape
        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Expected output shape {(seq_len, batch_size, n_channels)}, got {output.shape}"

        # Register unified recompute hook at block boundary.
        manager.discard_all_outputs_and_register_unified_recompute(output)

        # Backward pass should work without error
        loss = output.sum()
        loss.backward()

        # Verify gradients exist
        assert hidden_states.grad is not None, "Gradients should be computed for hidden_states"
        assert hidden_states.grad.shape == hidden_states.shape

    def test_intermediate_layer_with_recompute(self):
        """
        Test TransformerLayer as an intermediate layer (not last in block).
        In this case, MLP BDA should also be checkpointed.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2

        layer, config = self._create_layer_with_hyper_connection(hidden_size, num_streams)
        layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        manager = MHCCheckpointManager()

        # Forward pass - NOT the last layer in block
        manager.is_last_layer_in_recompute_block = False
        output, context = layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            mhc_recompute_manager=manager,
        )

        # Verify output shape
        assert output.shape == (seq_len, batch_size, n_channels)

        # Backward pass should work
        loss = output.sum()
        # For intermediate layers, we need to pass output to next layer
        # Here we just register the recompute hook on output for testing
        manager.discard_all_outputs_and_register_unified_recompute(loss)

        loss.backward()

        assert hidden_states.grad is not None
        assert hidden_states.grad.shape == hidden_states.shape

    def test_multiple_layers_chain_with_recompute(self):
        """
        Test multiple TransformerLayers chained together with a single
        MHCCheckpointManager, simulating TransformerBlock behavior.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2
        num_layers = 3

        layers = [
            self._create_layer_with_hyper_connection(
                hidden_size, num_streams, layer_number=i + 1, num_layers=num_layers
            )[0]
            for i in range(num_layers)
        ]

        for layer in layers:
            layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Single manager for all layers (like TransformerBlock)
        manager = MHCCheckpointManager()

        # Forward through all layers
        h = hidden_states
        for i, layer in enumerate(layers):
            is_last = i == num_layers - 1
            manager.is_last_layer_in_recompute_block = is_last
            h, _ = layer(
                hidden_states=h, attention_mask=attention_mask, mhc_recompute_manager=manager
            )
            if is_last:
                manager.discard_all_outputs_and_register_unified_recompute(h)

        # Backward pass
        loss = h.sum()
        loss.backward()

        # Verify gradients
        assert hidden_states.grad is not None
        assert hidden_states.grad.shape == hidden_states.shape
        # Check that gradient is non-trivial (not all zeros)
        assert hidden_states.grad.abs().sum() > 0


class TestMHCRecomputeMemorySavingDevFeatures:
    """Verify that 'mhc' in recompute_modules actually reduces peak GPU memory."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _run_forward_backward(
        num_layers,
        hidden_size,
        num_streams,
        seq_len,
        batch_size,
        use_recompute,
        recompute_block_size=2,
    ):
        """Run a full forward + backward pass and return (peak memory, output grad).

        When use_recompute=True, a new MHCCheckpointManager is created every
        `recompute_block_size` layers, mirroring TransformerBlock's
        _build_mhc_recompute_layer_plan logic.
        """
        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            num_layers=num_layers,
            recompute_modules=["core_attn", "mhc"] if use_recompute else None,
            recompute_granularity='selective' if use_recompute else None,
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec(enable_hyper_connection=True)
        layers = [
            HyperConnectionTransformerLayer(
                config, layer_spec.submodules, layer_number=i + 1
            ).cuda()
            for i in range(num_layers)
        ]
        for layer in layers:
            layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        manager = MHCCheckpointManager() if use_recompute else None

        h = hidden_states
        for i, layer in enumerate(layers):
            is_last_in_block = (i == num_layers - 1) or ((i + 1) % recompute_block_size == 0)
            kwargs = dict(attention_mask=attention_mask)
            if manager is not None:
                manager.is_last_layer_in_recompute_block = is_last_in_block
                kwargs['mhc_recompute_manager'] = manager
            h, _ = layer(h, **kwargs)
            if manager is not None and is_last_in_block:
                manager.discard_all_outputs_and_register_unified_recompute(h)
                if i < num_layers - 1:
                    manager = MHCCheckpointManager()

        loss = h.sum()
        loss.backward()
        torch.cuda.synchronize()

        peak_mem = torch.cuda.max_memory_allocated()
        grad = hidden_states.grad.clone()

        del layers, hidden_states, h, loss, manager
        torch.cuda.empty_cache()

        return peak_mem, grad

    def test_recompute_reduces_peak_memory(self):
        """Peak memory with recompute (block_size=2) should be lower than without."""
        num_layers = 8
        hidden_size = 128
        num_streams = 4
        seq_len = 64
        batch_size = 4

        peak_no_recompute, _ = self._run_forward_backward(
            num_layers, hidden_size, num_streams, seq_len, batch_size, use_recompute=False
        )
        peak_recompute, _ = self._run_forward_backward(
            num_layers,
            hidden_size,
            num_streams,
            seq_len,
            batch_size,
            use_recompute=True,
            recompute_block_size=2,
        )

        saving_pct = (peak_no_recompute - peak_recompute) / peak_no_recompute * 100

        assert peak_recompute < peak_no_recompute, (
            f"Recompute should reduce peak memory, but got "
            f"no_recompute={peak_no_recompute / 1e6:.1f}MB vs "
            f"recompute={peak_recompute / 1e6:.1f}MB "
            f"(saving={saving_pct:.1f}%)"
        )


class TestMHCWithCudaGraphDevFeatures:
    """Test HyperConnectionTransformerLayer compatibility with CUDA graphs.

    CUDA graph capture requires static computation graphs and fixed tensor shapes.
    These tests verify that the mHC layer properly supports the CUDA graph interface
    defined in GraphableMegatronModule and TransformerLayer.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123, use_cudagraphable_rng=True, force_reset_rng=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        _reset_cudagraph_state()

    def _create_mhc_layer(self, hidden_size=64, num_streams=4, **extra_config):
        config = _make_mhc_config(hidden_size=hidden_size, num_streams=num_streams, **extra_config)
        layer_spec = get_gpt_layer_with_transformer_engine_spec(enable_hyper_connection=True)
        layer = HyperConnectionTransformerLayer(config, layer_spec.submodules)
        layer.cuda()
        return layer, config

    def test_get_layer_static_inputs_shape_for_mhc(self):
        """get_layer_static_inputs must return [s, b, n*C] for mHC layers.

        CUDA graph capture creates static buffers whose shapes are determined by
        this method. If the shape is [s, b, C] instead of [s, b, n*C], the graph
        capture will produce a shape mismatch at the first hyper connection module.
        """
        layer, config = self._create_mhc_layer()
        seq_length = 32
        micro_batch_size = 2

        static_inputs = layer.get_layer_static_inputs(seq_length, micro_batch_size)
        hidden_states = static_inputs["hidden_states"]

        expected_hidden_dim = config.num_residual_streams * config.hidden_size
        assert hidden_states.shape[-1] == expected_hidden_dim, (
            f"get_layer_static_inputs returns hidden dim {hidden_states.shape[-1]} "
            f"but mHC expects {expected_hidden_dim} (n={config.num_residual_streams} * "
            f"C={config.hidden_size}). "
            f"HyperConnectionTransformerLayer must override get_layer_static_inputs."
        )

    def test_mhc_recompute_attention_graph_starts_from_one_stream_aggregate(self):
        """The split attention graph input is the eager mHC aggregate [s, b, C]."""
        layer, config = self._create_mhc_layer(
            bf16=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            recompute_granularity="selective",
            recompute_modules=["mhc"],
            mhc_recompute_attn_cuda_graph_split=True,
        )

        static_inputs = layer.get_layer_static_inputs(seq_length=32, micro_batch_size=2)
        assert static_inputs["hidden_states"].shape == (32, 2, config.hidden_size)

        graph_submodules = layer._get_submodules_under_cudagraphs()
        assert layer.self_attention in graph_submodules
        assert layer.self_attention_hyper_connection not in graph_submodules

    @pytest.mark.skipif(not is_te_min_version("2.9.0"), reason="THD packing requires TE >= 2.9")
    def test_mhc_split_static_inputs_preserve_packed_sequence_metadata(self):
        """Packed split capture keeps THD metadata beside the one-stream aggregate."""
        layer, config = self._create_mhc_layer(
            bf16=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            recompute_granularity="selective",
            recompute_modules=["mhc"],
            mhc_recompute_attn_cuda_graph_split=True,
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=32,
            thd_max_packed_sequences=2,
            pad_packed_seq_alignment="max",
        )
        inputs = layer.get_layer_static_inputs(32, 1)
        assert inputs["hidden_states"].shape == (32, 1, config.hidden_size)
        assert inputs["padding_mask"].shape == (1, 32)
        for name in (
            "cu_seqlens_q",
            "cu_seqlens_kv",
            "cu_seqlens_q_padded",
            "cu_seqlens_kv_padded",
        ):
            assert inputs[name].shape == (3,)

    @pytest.mark.parametrize(
        "offload_modules",
        [
            ["qkv_linear"],
            ["core_attn"],
            # attn_proj cannot be requested alone: its input is core_attn's output,
            # and an earlier config check rejects that combination on its own terms.
            ["core_attn", "attn_proj"],
        ],
    )
    @pytest.mark.parametrize("graph_modules", [["attn"], [CudaGraphModule.attn]])
    def test_mhc_split_config_rejects_attention_scope_offloading(
        self, offload_modules, graph_modules
    ):
        """Opting into the split rejects offloading a captured attention module.

        This shape is not one the split inherited -- before the split existed it
        went through the parent capture, which does plant the edges -- so the
        rejection blocks nothing that used to run and fails closed on a race
        whose only symptom is corrupted activations.

        The split replaces ``_te_cuda_graph_capture`` instead of extending it, so
        it never plants the parent's two offload synchronization edges. Both
        cuda_graph_modules spellings are exercised so the gate keeps comparing
        normalized module forms rather than whatever spelling the caller used.
        """
        with pytest.raises(ValueError, match="incompatible with offload_modules"):
            _make_mhc_config(
                cuda_graph_impl="transformer_engine",
                cuda_graph_modules=graph_modules,
                recompute_granularity="selective",
                recompute_modules=["mhc"],
                mhc_recompute_attn_cuda_graph_split=True,
                fine_grained_activation_offloading=True,
                offload_modules=offload_modules,
            )

    @pytest.mark.parametrize(
        "extra_config",
        [
            # The default. Capture covers the whole attention range, so the parent
            # plants the synchronization edges and there is nothing to reject --
            # this is the shape that ran before the split existed.
            dict(mhc_recompute_attn_cuda_graph_split=False),
            # Not the split: no capture at all, so there is nothing to synchronize.
            # The switch has to come off with it -- opting into a Transformer Engine
            # split while disabling CUDA graphs is self-contradictory and is rejected
            # on its own terms.
            dict(
                cuda_graph_impl="none",
                cuda_graph_modules=[],
                mhc_recompute_attn_cuda_graph_split=False,
            ),
            # Not the split: mHC recompute is off, so no eager checkpoint feeds the
            # graph and the parent capture path runs unchanged. The switch comes off
            # with it: the split requires mHC recompute and rejects it otherwise.
            dict(
                recompute_granularity=None,
                recompute_modules=[],
                mhc_recompute_attn_cuda_graph_split=False,
            ),
        ],
    )
    def test_attention_scope_offloading_allowed_outside_the_split(self, extra_config):
        """The guard must not leak into configurations the split does not own."""
        base = dict(
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            recompute_granularity="selective",
            recompute_modules=["mhc"],
            mhc_recompute_attn_cuda_graph_split=True,
            fine_grained_activation_offloading=True,
            offload_modules=["core_attn"],
        )
        base.update(extra_config)
        if (
            base.get("mhc_recompute_attn_cuda_graph_split") is False
            and base["cuda_graph_impl"] == "transformer_engine"
            and base["recompute_granularity"] == "selective"
        ):
            # The exact [attn]+[mhc] shape without the switch warns that the
            # captured producer's checkpoint no longer pays; pin it.
            with pytest.warns(UserWarning, match="capturing the whole attention range"):
                _make_mhc_config(**base)
        else:
            _make_mhc_config(**base)

    def test_te_graph_static_hidden_input_tracks_runtime_microbatch_slot(self):
        """Static-input handles use the same modulo slot selection as TE graphs."""
        layer, _ = self._create_mhc_layer()
        layer.te_cuda_graphs = [object(), object()]
        slot_inputs = (
            torch.empty((4, 1, 64), device="cuda"),
            torch.empty((4, 1, 64), device="cuda"),
        )
        layer.set_te_cuda_graph_static_hidden_inputs(slot_inputs)

        layer.te_cuda_graph_current_microbatch = 3
        assert layer.get_te_cuda_graph_static_hidden_input() is slot_inputs[1]
        layer.clear_te_cuda_graph_static_hidden_inputs()
        with pytest.raises(RuntimeError, match="have not been attached"):
            layer.get_te_cuda_graph_static_hidden_input()

    def test_te_graph_static_hidden_input_rejects_address_drift(self):
        """A retained static-input handle whose storage moved must refuse to serve."""
        layer, _ = self._create_mhc_layer()
        layer.te_cuda_graphs = [object()]
        slot = torch.empty((4, 1, 64), device="cuda")
        layer.set_te_cuda_graph_static_hidden_inputs((slot,))
        slot.data = torch.empty_like(slot)
        with pytest.raises(RuntimeError, match="changed address"):
            layer.get_te_cuda_graph_static_hidden_input()

    def test_set_te_cuda_graph_static_hidden_inputs_validates_inputs(self):
        layer, _ = self._create_mhc_layer()
        layer.te_cuda_graphs = [object(), object()]
        with pytest.raises(ValueError, match="match graph count"):
            layer.set_te_cuda_graph_static_hidden_inputs((torch.empty(2, device="cuda"),))
        with pytest.raises(TypeError, match="CUDA tensors"):
            layer.set_te_cuda_graph_static_hidden_inputs((torch.empty(2), torch.empty(2)))

    def _create_split_layer(self):
        layer, config = self._create_mhc_layer(
            bf16=True,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            recompute_granularity="selective",
            recompute_modules=["mhc"],
            mhc_recompute_attn_cuda_graph_split=True,
        )
        assert layer._uses_mhc_recompute_attn_cuda_graph_split()
        return layer, config

    def test_split_replay_dispatch_routes_split_configs(self, monkeypatch):
        """_te_cuda_graph_replay_impl must route split configs into the split method."""
        layer, config = self._create_split_layer()
        sentinel = (object(), object())
        monkeypatch.setattr(
            HyperConnectionTransformerLayer,
            "_te_cuda_graph_replay_mhc_attention_split",
            lambda self, args, kwargs, context: sentinel,
        )
        hidden = torch.randn(8, 2, config.num_residual_streams * config.hidden_size, device="cuda")
        assert layer._te_cuda_graph_replay_impl((hidden,), {}, None) is sentinel

        plain_layer, _ = self._create_mhc_layer()
        assert not plain_layer._uses_mhc_recompute_attn_cuda_graph_split()

    def test_split_replay_rejects_ambiguous_hidden_states(self):
        layer, config = self._create_split_layer()
        hidden = torch.randn(8, 2, config.num_residual_streams * config.hidden_size, device="cuda")
        with pytest.raises(ValueError, match="exactly one positional"):
            layer._te_cuda_graph_replay_mhc_attention_split((hidden, hidden), {}, None)
        with pytest.raises(ValueError, match="not both"):
            layer._te_cuda_graph_replay_mhc_attention_split(
                (hidden,), {"hidden_states": hidden}, None
            )

    def _run_split_replay(self, layer, config, fake_graph_output, monkeypatch, manager=None):
        """Drive the split replay with a stubbed captured graph and eager tails."""
        recorded = {}

        def fake_replay(layer_self, *args, **kwargs):
            recorded["graph_input"] = args[0]
            out = fake_graph_output(args[0])
            return out

        def fake_post(attention_output_with_bias, h_res, residual, h_post, **kwargs):
            recorded["attention_output_with_bias"] = attention_output_with_bias
            recorded["post_manager"] = kwargs.get("mhc_recompute_manager")
            return attention_output_with_bias[0], kwargs.get("context")

        def fake_mlp(hidden_states, **kwargs):
            recorded["mlp_manager"] = kwargs.get("mhc_recompute_manager")
            return hidden_states

        monkeypatch.setattr(type(layer), "_te_cuda_graph_replay_graph", fake_replay)
        layer._forward_mhc_attention_post_cuda_graph = fake_post
        layer._forward_mlp = fake_mlp
        layer._mhc_recompute_manager = manager

        hidden = torch.randn(8, 2, config.num_residual_streams * config.hidden_size, device="cuda")
        output, context = layer._te_cuda_graph_replay_mhc_attention_split(
            (hidden,), {"attention_mask": None}, None
        )
        return output, recorded

    def test_split_replay_maps_output_arity_and_bias(self, monkeypatch):
        """Captured output arity: 1 tensor -> (out, None); 2 -> (out, bias); else error."""
        layer, config = self._create_split_layer()

        _, recorded = self._run_split_replay(layer, config, lambda agg: agg * 2, monkeypatch)
        out, bias = recorded["attention_output_with_bias"]
        assert bias is None and torch.equal(out, recorded["graph_input"] * 2)

        bias_value = torch.randn(config.hidden_size, device="cuda")
        _, recorded = self._run_split_replay(
            layer, config, lambda agg: (agg * 2, bias_value), monkeypatch
        )
        assert recorded["attention_output_with_bias"][1] is bias_value

        with pytest.raises(RuntimeError, match="optional bias"):
            self._run_split_replay(layer, config, lambda agg: (agg, agg, agg), monkeypatch)

    def test_split_replay_without_manager_skips_arena(self, monkeypatch):
        """Eval / beyond-recompute-window layers replay without a checkpoint arena."""
        layer, config = self._create_split_layer()
        _, recorded = self._run_split_replay(layer, config, lambda agg: agg, monkeypatch)
        assert recorded["post_manager"] is None
        assert recorded["mlp_manager"] is None
        # The one-stream aggregate feeds the captured graph directly.
        assert recorded["graph_input"].shape == (8, 2, config.hidden_size)

    def test_split_replay_with_manager_direct_writes_arena_slot(self, monkeypatch):
        """Forward and recompute must produce directly at the captured input address."""
        from megatron.core.tensor_parallel.random import MHCCheckpointManager

        layer, config = self._create_split_layer()
        layer.te_cuda_graphs = [object()]
        slot = torch.empty((8, 2, config.hidden_size), device="cuda")
        layer.set_te_cuda_graph_static_hidden_inputs((slot,))

        manager = MHCCheckpointManager()
        _, recorded = self._run_split_replay(
            layer, config, lambda agg: agg, monkeypatch, manager=manager
        )
        assert recorded["post_manager"] is manager
        assert recorded["mlp_manager"] is manager
        assert len(manager.checkpoints) == 1
        assert manager.checkpoints[0].output_slot is not None
        assert len(manager.mhc_arena.slots) == 1
        assert recorded["graph_input"].data_ptr() == slot.data_ptr()

        # Poison the stable bytes after the captured forward consumer is done;
        # recompute must launch the aggregate kernel with the same tensor as its
        # output instead of materializing through a copy.
        expected = recorded["graph_input"].detach().clone()
        slot_ptr = slot.data_ptr()
        with torch.no_grad():
            slot.fill_(float("nan"))
        manager.discard_all_outputs()
        manager.recompute_now()
        assert slot.data_ptr() == slot_ptr
        assert torch.equal(slot, expected)
        assert manager.checkpoints[0].output_slot.metadata.data_ptr == slot_ptr

    def test_submodules_under_cudagraphs_includes_hyper_connection(self):
        """_get_submodules_under_cudagraphs must include hyper connection modules.

        CUDA graph manual hooks are set up for parameters of submodules returned
        by this method. Missing hyper connection modules means their parameters
        (mapping_proj, alpha_*, bias) will not get proper pre-forward hooks during
        graph replay, leading to stale parameter values.
        """
        layer, config = self._create_mhc_layer()

        submodules = layer._get_submodules_under_cudagraphs()

        hc_modules_found = any(
            hasattr(m, 'mapping_proj') for submod in submodules for m in submod.modules()
        )
        assert hc_modules_found, (
            "_get_submodules_under_cudagraphs does not include HyperConnectionModule. "
            "Parameters like mapping_proj, alpha_pre/post/res will not be updated "
            "during CUDA graph replay."
        )

    def test_forward_through_te_cuda_graph_capture_path(self):
        """_te_cuda_graph_capture must produce correct output shapes for mHC.

        TE CUDA graph capture calls _te_cuda_graph_capture() during warmup.
        For mHC layers, the input must be n-stream [s, b, n*C] and output must
        also be [s, b, n*C].
        """
        layer, config = self._create_mhc_layer()
        layer.eval()

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        hidden_states = torch.randn(seq_len, batch_size, n_channels, device='cuda')
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        with torch.no_grad():
            outputs = layer._te_cuda_graph_capture(
                hidden_states=hidden_states, attention_mask=attention_mask
            )

        if isinstance(outputs, tuple):
            output = outputs[0]
        else:
            output = outputs

        assert output.shape == (seq_len, batch_size, n_channels), (
            f"_te_cuda_graph_capture output shape {output.shape} != "
            f"expected {(seq_len, batch_size, n_channels)}"
        )

    def test_cuda_graph_fwd_bwd_with_hyper_connection(self):
        """End-to-end CUDA graph capture and replay for forward+backward with mHC.

        Captures both the forward and backward pass of HyperConnectionTransformerLayer
        into a torch.cuda.CUDAGraph and replays it with fresh input data, verifying
        that the computation graph is fully static (capturable) and produces correct
        output shapes and non-trivial gradients.
        """
        layer, config = self._create_mhc_layer()
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        static_input = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Warmup on side stream to trigger lazy allocations
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                out, _ = layer(static_input, attention_mask=attention_mask)
                out.sum().backward()
        torch.cuda.current_stream().wait_stream(s)

        # Set .grad to None so backward allocates fresh gradient tensors in the
        # graph's private memory pool during capture.
        layer.zero_grad(set_to_none=True)
        static_input.grad = None

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output, _ = layer(static_input, attention_mask=attention_mask)
            output.sum().backward()

        # Replay with new input data.
        # Use no_grad because backward inside the captured graph already
        # bumped the autograd version counter on static_input, making
        # in-place copy_ illegal without disabling grad tracking.
        with torch.no_grad():
            static_input.copy_(torch.randn_like(static_input))
        g.replay()

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"
        assert (
            static_input.grad is not None
        ), "Gradients should be computed for static_input after graph replay"
        assert static_input.grad.shape == static_input.shape
        assert static_input.grad.abs().sum() > 0, "Gradients should be non-trivial"

        # Verify numerical consistency: graph replay should match eager execution
        # with the same input and weights.
        test_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')

        with torch.no_grad():
            static_input.copy_(test_data)
        g.replay()
        graph_out = output.detach().clone()
        graph_grad = static_input.grad.detach().clone()

        eager_input = test_data.clone().requires_grad_(True)
        eager_output, _ = layer(eager_input, attention_mask=attention_mask)
        eager_output.sum().backward()

        assert torch.allclose(graph_out, eager_output.detach(), atol=1e-5), (
            f"Graph vs eager output mismatch: "
            f"max diff = {(graph_out - eager_output.detach()).abs().max().item()}"
        )
        assert torch.allclose(graph_grad, eager_input.grad, atol=1e-5), (
            f"Graph vs eager gradient mismatch: "
            f"max diff = {(graph_grad - eager_input.grad).abs().max().item()}"
        )

    def test_cuda_graph_fwd_bwd_with_hyper_connection_and_recompute(self):
        """CUDA graph capture+replay for fwd+bwd with mHC and MHCCheckpointManager.

        When a MHCCheckpointManager is used, additional CheckpointWithoutOutput
        objects are created for layernorm and hyper-connection operations. The
        manager discards intermediate activations during forward (storage.resize_(0))
        and recomputes them during backward via a unified gradient hook.
        This test verifies the full capture+replay still works correctly.
        """
        layer, config = self._create_mhc_layer()
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        static_input = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Warmup on side stream; fresh manager per iteration to avoid stale state.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                mgr = MHCCheckpointManager()
                mgr.is_last_layer_in_recompute_block = True
                out, _ = layer(
                    hidden_states=static_input,
                    attention_mask=attention_mask,
                    mhc_recompute_manager=mgr,
                )
                mgr.discard_all_outputs_and_register_unified_recompute(out)
                out.sum().backward()
        torch.cuda.current_stream().wait_stream(s)

        layer.zero_grad(set_to_none=True)
        static_input.grad = None

        capture_mgr = MHCCheckpointManager()
        capture_mgr.is_last_layer_in_recompute_block = True

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output, _ = layer(
                hidden_states=static_input,
                attention_mask=attention_mask,
                mhc_recompute_manager=capture_mgr,
            )
            capture_mgr.discard_all_outputs_and_register_unified_recompute(output)
            output.sum().backward()

        # Replay with new input data.
        with torch.no_grad():
            static_input.copy_(torch.randn_like(static_input))
        g.replay()

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"
        assert (
            static_input.grad is not None
        ), "Gradients should be computed for static_input after graph replay"
        assert static_input.grad.shape == static_input.shape
        assert static_input.grad.abs().sum() > 0, "Gradients should be non-trivial"

        # Numerical consistency: graph replay vs eager with the same input.
        test_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')

        with torch.no_grad():
            static_input.copy_(test_data)
        g.replay()
        graph_out = output.detach().clone()
        graph_grad = static_input.grad.detach().clone()

        eager_mgr = MHCCheckpointManager()
        eager_mgr.is_last_layer_in_recompute_block = True
        eager_input = test_data.clone().requires_grad_(True)
        eager_output, _ = layer(
            hidden_states=eager_input,
            attention_mask=attention_mask,
            mhc_recompute_manager=eager_mgr,
        )
        eager_mgr.discard_all_outputs_and_register_unified_recompute(eager_output)
        eager_output.sum().backward()

        assert torch.allclose(graph_out, eager_output.detach(), atol=1e-5), (
            f"Graph vs eager output mismatch: "
            f"max diff = {(graph_out - eager_output.detach()).abs().max().item()}"
        )
        assert torch.allclose(graph_grad, eager_input.grad, atol=1e-5), (
            f"Graph vs eager gradient mismatch: "
            f"max diff = {(graph_grad - eager_input.grad).abs().max().item()}"
        )

    def test_mcore_cudagraph_manager_with_mhc_recompute_manager(self):
        """MCore CudaGraphManager must not crash on mhc_recompute_manager kwarg.

        When cuda_graph_impl="local" is set, TransformerLayer.__call__ routes
        through MegatronModule.__call__ → CudaGraphManager.__call__, which
        iterates over all kwargs to check supported types. MHCCheckpointManager
        (used by mhc_recompute_manager) is not a CUDA-graph-supported type.

        This test verifies that mhc_recompute_manager is properly extracted
        from kwargs before the CudaGraphManager sees them, preventing the
        AssertionError that would otherwise occur.
        """
        layer, config = self._create_mhc_layer(cuda_graph_impl="local", cuda_graph_modules="attn")
        layer.train()

        assert hasattr(
            layer, 'cudagraph_manager'
        ), "Layer should have cudagraph_manager with cuda_graph_impl='local'"

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        mgr = MHCCheckpointManager()
        mgr.is_last_layer_in_recompute_block = True

        output, context = layer(
            hidden_states=hidden_states, attention_mask=attention_mask, mhc_recompute_manager=mgr
        )

        assert output.shape == (seq_len, batch_size, n_channels)

    def test_mcore_cudagraph_manager_without_mhc_recompute_manager(self):
        """MCore CudaGraphManager path works when mhc_recompute_manager is None."""
        layer, config = self._create_mhc_layer(cuda_graph_impl="local", cuda_graph_modules="attn")
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        output, context = layer(hidden_states, attention_mask=attention_mask)

        assert output.shape == (seq_len, batch_size, n_channels)


class TestMHCWithOffloadingDevFeatures:
    """Test HyperConnectionTransformerLayer with fine-grained activation offloading.

    Fine-grained activation offloading transfers specific activations (e.g., layernorm
    inputs) to CPU during forward and reloads them during backward. These tests verify
    that the mHC layer's multi-stream architecture works correctly with offloading.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _create_mhc_layer_with_offloading(
        self, hidden_size=64, num_streams=4, offload_modules=None
    ):
        if offload_modules is None:
            offload_modules = ["attn_norm", "mlp_norm"]

        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec(enable_hyper_connection=True)
        layer = HyperConnectionTransformerLayer(config, layer_spec.submodules)
        layer.cuda()
        return layer, config

    def test_forward_backward_with_offloading(self):
        """Forward+backward should work with activation offloading enabled.

        This exercises the off_interface context manager around layernorms in
        the mHC forward path, including the group_commit that commits the
        offloading group for the aggregated 1-stream layernorm input.
        """
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        layer, config = self._create_mhc_layer_with_offloading()
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        mgr = PipelineOffloadManager.get_instance()
        mgr.init_model_chunk_offload_handler(
            pp_rank=0, vp_size=1, vp_stage=0, min_offloaded_tensor_size=0
        )

        output, context = layer(hidden_states, attention_mask=attention_mask)

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"

        loss = output.sum()
        loss.backward()

        assert hidden_states.grad is not None, "Gradients should flow through offloaded path"
        assert hidden_states.grad.shape == hidden_states.shape
        assert hidden_states.grad.abs().sum() > 0, "Gradients should be non-trivial"

        PipelineOffloadManager.reset_instance()

    def test_offloading_numerical_equivalence(self):
        """Offloaded forward+backward must produce the same result as non-offloaded.

        Compares outputs and gradients between a layer with offloading disabled
        vs enabled to ensure the offloading path does not corrupt activations.
        """
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        PipelineOffloadManager.reset_instance()

        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2
        n_channels = num_streams * hidden_size

        torch.manual_seed(42)
        input_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Run without offloading
        config_no_offload = _make_mhc_config(hidden_size=hidden_size, num_streams=num_streams)
        layer_spec = get_gpt_layer_with_transformer_engine_spec(enable_hyper_connection=True)
        layer_no_offload = HyperConnectionTransformerLayer(
            config_no_offload, layer_spec.submodules
        ).cuda()
        layer_no_offload.train()

        h1 = input_data.clone().detach().requires_grad_(True)
        out1, _ = layer_no_offload(h1, attention_mask=attention_mask)
        out1.sum().backward()
        grad_no_offload = h1.grad.clone()
        out1_detached = out1.detach().clone()

        # Run with offloading using the same weights
        config_offload = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            fine_grained_activation_offloading=True,
            offload_modules=["attn_norm", "mlp_norm"],
        )
        layer_offload = HyperConnectionTransformerLayer(
            config_offload, layer_spec.submodules
        ).cuda()
        layer_offload.load_state_dict(layer_no_offload.state_dict())
        layer_offload.train()

        mgr = PipelineOffloadManager.get_instance()
        mgr.init_model_chunk_offload_handler(
            pp_rank=0, vp_size=1, vp_stage=0, min_offloaded_tensor_size=0
        )

        h2 = input_data.clone().detach().requires_grad_(True)
        out2, _ = layer_offload(h2, attention_mask=attention_mask)
        out2.sum().backward()
        grad_offload = h2.grad.clone()

        PipelineOffloadManager.reset_instance()

        assert torch.allclose(out1_detached, out2.detach(), atol=1e-5), (
            f"Forward outputs differ: max diff = "
            f"{(out1_detached - out2.detach()).abs().max().item()}"
        )
        assert torch.allclose(grad_no_offload, grad_offload, atol=1e-5), (
            f"Gradients differ: max diff = "
            f"{(grad_no_offload - grad_offload).abs().max().item()}"
        )


def _make_moe_transformer_layer(*, partial_cudagraph: bool):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        moe_ffn_hidden_size=64,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_token_dispatcher_type="allgather",
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_dropout_fusion=False,
        add_bias_linear=False,
        use_cpu_initialization=True,
        cuda_graph_impl="local" if partial_cudagraph else "none",
        cuda_graph_modules=[CudaGraphModule.moe_router] if partial_cudagraph else [],
    )
    submodules = TransformerLayerSubmodules(
        mlp=get_moe_module_spec(use_te=False, num_experts=4, moe_grouped_gemm=False),
        mlp_bda=get_bias_dropout_add,
    )
    return MoETransformerLayer(config, submodules)


@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_moe_router_synchronizes_host_outputs_and_reuses_event():
    layer = object.__new__(MoETransformerLayer)
    host_output = Mock()
    host_output.device.type = "cpu"
    cuda_output = torch.empty(1, device="cuda")
    event = Mock()

    with patch.object(torch.cuda, "Event", return_value=event) as event_factory:
        layer._synchronize_router_host_outputs((host_output,))
        layer._synchronize_router_host_outputs((cuda_output,))
        assert event.record.call_count == 1
        assert event.synchronize.call_count == 1
        layer._synchronize_router_host_outputs((host_output,))

    event_factory.assert_called_once_with()
    assert event.record.call_count == 2
    assert event.synchronize.call_count == 2


@pytest.mark.single_rank
@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("1.5.0")),
    reason="CUDA graph tests require TransformerEngine >= 1.5",
)
class TestTransformerLayerCudaGraphManagers:
    def setup_method(self, method):
        _reset_cudagraph_state()
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        _reset_cudagraph_state()
        gc.collect()

    def test_moe_router_partial_cudagraph_forward_matches_eager(self):
        eager_layer = _make_moe_transformer_layer(partial_cudagraph=False)
        partial_cg_layer = _make_moe_transformer_layer(partial_cudagraph=True)
        partial_cg_layer.load_state_dict(eager_layer.state_dict())
        eager_layer.cuda()
        partial_cg_layer.cuda()
        for param in partial_cg_layer.parameters():
            param.main_grad = torch.zeros_like(param)

        hidden_states = torch.randn(8, 2, 32, device="cuda", requires_grad=True)
        eager_output, _ = eager_layer(hidden_states.clone(), attention_mask=None)
        eager_output = eager_output.detach().clone()

        # The first forward/backward records the real router and postprocess graph boundaries.
        recorded_output, _ = partial_cg_layer(hidden_states.clone(), attention_mask=None)
        recorded_output.sum().backward()
        create_cudagraphs()

        assert _CudagraphGlobalRecord.cudagraph_created
        assert partial_cg_layer.use_partial_cudagraphs
        for manager in (
            partial_cg_layer.cudagraph_manager_router,
            partial_cg_layer.cudagraph_manager_postprocess,
        ):
            assert len(manager.cudagraph_runners) == 1
            assert manager.cudagraph_runners[0].fwd_graph is not None

        partial_cg_layer.zero_grad(set_to_none=True)
        partial_cg_output, _ = partial_cg_layer(hidden_states.clone(), attention_mask=None)
        partial_cg_output = partial_cg_output.detach().clone()

        # All-gather routing metadata stays on CUDA, so replay must not create a host-wait event.
        assert not hasattr(partial_cg_layer, '_router_dtoh_event')
        torch.testing.assert_close(partial_cg_output, eager_output, rtol=0, atol=0)

    def test_empty_scope_transformer_layer_has_per_layer_manager(self):
        block = _make_cuda_graph_gpt_block(
            cuda_graph_impl='local', cuda_graph_modules=[], inference_cuda_graph_scope='layer'
        )
        assert _all_layers_have_manager(block)
        _reset_cudagraph_state()

    def test_empty_scope_transformer_block_no_per_layer_manager(self):
        block = _make_cuda_graph_gpt_block(
            cuda_graph_impl='local', cuda_graph_modules=[], inference_cuda_graph_scope='block'
        )
        assert _no_layers_have_manager(block)
        _reset_cudagraph_state()

    def test_deprecated_full_iteration_inference_scope_string_matches_new_granularity(self):
        with pytest.warns(
            DeprecationWarning, match="cuda_graph_modules 'full_iteration_inference' is deprecated"
        ):
            block = _make_cuda_graph_gpt_block(
                cuda_graph_impl='local', cuda_graph_modules='full_iteration_inference'
            )
        assert block.config.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        assert block.config.cuda_graph_modules == []
        assert _no_layers_have_manager(block)
        _reset_cudagraph_state()


@pytest.mark.single_rank
class TestTransformerLayerWithHyperConnectionRecompute:
    """Test TransformerLayer with HyperConnection and MHC block recomputation."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        # The replay-vs-eager checks below need both passes to run equivalent compiled code. The
        # passes call the torch.compile'd mHC helpers under different guards (a no-grad record,
        # detached rebuild inputs), so Dynamo state left by earlier tests in this process can
        # send them down different code paths. For example, once a helper hits its recompile
        # limit, calls that match no cached entry run uncompiled, and the rounding difference
        # can exceed these tolerances. Start every case from an empty compile cache.
        torch._dynamo.reset()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _create_layer_with_hyper_connection(
        self, hidden_size=64, num_streams=4, layer_number=1, *, stages="both", **extra
    ):
        """Create a HyperConnectionTransformerLayer with hyper connection enabled."""
        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            recompute_modules=["core_attn", "mhc"],
            recompute_granularity='selective',
            **extra,
        )
        layer_spec = _make_mhc_layer_spec(stages=stages)
        layer = HyperConnectionTransformerLayer(
            config, layer_spec.submodules, layer_number=layer_number
        )
        layer.cuda()
        return layer, config

    @pytest.mark.parametrize("stages", ["attention", "mlp", "both"])
    def test_forward_with_hyper_connection_recompute(self, stages):
        """
        Exercise real attention/MLP modules and mHC replay for each branch layout.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2

        layer, config = self._create_layer_with_hyper_connection(
            hidden_size, num_streams, stages=stages
        )
        layer.train()  # Enable training mode for recomputation

        # Input shape: [seq_len, batch_size, n * hidden_size] for hyper connections
        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device='cuda').triu(
            diagonal=1
        )

        # Create manager for MHC block recomputation
        manager = CheckpointWithoutOutputManager()

        # Forward pass with the shared replay context at a block boundary.
        output, context = layer(
            hidden_states,
            attention_mask=attention_mask,
            residual_stream_recompute_context=ResidualStreamRecomputeContext(
                manager, is_block_end=True
            ),
        )

        # Verify output shape
        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Expected output shape {(seq_len, batch_size, n_channels)}, got {output.shape}"

        # Register unified recompute hook at block boundary.
        assert layer._mhc_recompute_context is None, "The layer must clear its context"
        assert manager.checkpoints, "The real mHC layer must register replay work"
        manager.discard_all_outputs_and_register_unified_recompute(output)

        # Backward pass should work without error
        weights = torch.linspace(0.25, 1.25, output.numel(), device=output.device).reshape_as(
            output
        )
        loss = (output.square() * weights).sum()
        loss.backward()

        # Verify gradients exist
        assert hidden_states.grad is not None, "Gradients should be computed for hidden_states"
        assert hidden_states.grad.shape == hidden_states.shape
        assert torch.isfinite(hidden_states.grad).all()
        for name, parameter in layer.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        replay_gradients = {
            name: parameter.grad.detach().clone() for name, parameter in layer.named_parameters()
        }

        # A subsequent call without a context must clear replay state and match numerically.
        layer.zero_grad(set_to_none=True)
        eager_input = hidden_states.detach().clone().requires_grad_(True)
        eager_output, _ = layer(eager_input, attention_mask=attention_mask)
        assert layer._mhc_recompute_context is None
        (eager_output.square() * weights).sum().backward()
        torch.testing.assert_close(output, eager_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hidden_states.grad, eager_input.grad, rtol=1e-5, atol=1e-6)
        for name, parameter in layer.named_parameters():
            torch.testing.assert_close(replay_gradients[name], parameter.grad, rtol=1e-5, atol=1e-6)

    def _real_layer_inputs(self, config, seq_len=8, batch_size=2):
        n_channels = config.mhc_num_residual_streams * config.hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device='cuda').triu(
            diagonal=1
        )
        return hidden_states, attention_mask

    def test_deprecated_manager_keyword_runs_real_replay(self):
        """The deprecated keyword still drives real mHC replay, with a warning."""
        layer, config = self._create_layer_with_hyper_connection()
        layer.train()
        hidden_states, attention_mask = self._real_layer_inputs(config)
        manager = CheckpointWithoutOutputManager()
        manager.is_last_layer_in_recompute_block = True

        with pytest.warns(DeprecationWarning, match="mhc_recompute_manager"):
            output, _ = layer(
                hidden_states, attention_mask=attention_mask, mhc_recompute_manager=manager
            )
        assert manager.checkpoints, "The deprecated keyword must still register replay work"
        assert layer._mhc_recompute_context is None
        manager.discard_all_outputs_and_register_unified_recompute(output)
        # Nonuniform weights expose changes that a uniform sum of residual streams can hide.
        weights = torch.linspace(0.25, 1.25, output.numel(), device=output.device).reshape_as(
            output
        )
        (output.square() * weights).sum().backward()

        eager_input = hidden_states.detach().clone().requires_grad_(True)
        eager_output, _ = layer(eager_input, attention_mask=attention_mask)
        (eager_output.square() * weights).sum().backward()
        torch.testing.assert_close(output, eager_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hidden_states.grad, eager_input.grad, rtol=1e-5, atol=1e-6)

    def test_direct_module_call_after_public_call_sees_no_context(self):
        """A call that bypasses __call__, as deferred local graph capture does, runs eagerly."""
        layer, config = self._create_layer_with_hyper_connection()
        layer.train()
        hidden_states, attention_mask = self._real_layer_inputs(config)
        manager = CheckpointWithoutOutputManager()
        output, _ = layer(
            hidden_states,
            attention_mask=attention_mask,
            residual_stream_recompute_context=ResidualStreamRecomputeContext(
                manager, is_block_end=True
            ),
        )
        registered = len(manager.checkpoints)
        assert registered, "The public call must register replay work"

        # _CudaGraphRunner's default func, used by deferred local capture, is this call. It
        # bypasses the mHC entry point.
        direct_input = hidden_states.detach().clone().requires_grad_(True)
        direct_output, _ = super(MegatronModule, layer).__call__(
            direct_input, attention_mask=attention_mask
        )
        assert len(manager.checkpoints) == registered, "Bypassing calls must not replay"
        torch.testing.assert_close(direct_output, output, rtol=1e-5, atol=1e-6)
        direct_output.sum().backward()
        assert direct_input.grad is not None and torch.isfinite(direct_input.grad).all()

    def test_attention_only_layer_does_not_advertise_two_stage_attention(self):
        """Real attention supports two-stage execution, but the mHC layer must not offer it."""
        layer, _ = self._create_layer_with_hyper_connection(stages="attention")
        assert layer.self_attention.supports_two_stage_attention()
        assert TransformerLayer.supports_two_stage_attention(layer)
        assert not layer.supports_two_stage_attention()

    def test_intermediate_layer_with_recompute(self):
        """
        Test TransformerLayer as an intermediate layer (not last in block).
        In this case, MLP BDA should also be checkpointed.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2

        layer, config = self._create_layer_with_hyper_connection(hidden_size, num_streams)
        layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        manager = CheckpointWithoutOutputManager()

        # Forward pass - NOT the last layer in block
        output, context = layer(
            hidden_states,
            attention_mask=attention_mask,
            residual_stream_recompute_context=ResidualStreamRecomputeContext(
                manager, is_block_end=False
            ),
        )

        # Verify output shape
        assert output.shape == (seq_len, batch_size, n_channels)

        # Backward pass should work
        loss = output.sum()
        # For intermediate layers, we need to pass output to next layer
        # Here we just register the recompute hook on output for testing
        manager.discard_all_outputs_and_register_unified_recompute(loss)

        loss.backward()

        assert hidden_states.grad is not None
        assert hidden_states.grad.shape == hidden_states.shape

    def test_multiple_layers_chain_with_recompute(self):
        """
        Test multiple TransformerLayers chained together with a single
        CheckpointWithoutOutputManager, simulating TransformerBlock behavior.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2
        num_layers = 3

        layers = [
            self._create_layer_with_hyper_connection(
                hidden_size, num_streams, layer_number=i + 1, num_layers=num_layers
            )[0]
            for i in range(num_layers)
        ]

        for layer in layers:
            layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Single manager for all layers (like TransformerBlock)
        manager = CheckpointWithoutOutputManager()

        # Forward through all layers
        h = hidden_states
        for i, layer in enumerate(layers):
            recompute_context = ResidualStreamRecomputeContext(
                manager, is_block_end=i == num_layers - 1
            )
            h, _ = layer(
                h,
                attention_mask=attention_mask,
                residual_stream_recompute_context=recompute_context,
            )
            recompute_context.finalize(h)

        # Backward pass
        loss = h.sum()
        loss.backward()

        # Verify gradients
        assert hidden_states.grad is not None
        assert hidden_states.grad.shape == hidden_states.shape
        # Check that gradient is non-trivial (not all zeros)
        assert hidden_states.grad.abs().sum() > 0

    def test_moe_layer_forward_backward_without_partial_cuda_graphs(self):
        """mHC uses the ordinary MoE execution path when partial graphs are disabled."""
        config = _make_mhc_config(
            hidden_size=32,
            num_streams=4,
            num_layers=1,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="allgather",
            add_bias_linear=False,
        )
        layer = HyperConnectionTransformerLayer(
            config,
            _make_mhc_layer_spec(
                num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
            ).submodules,
        )

        assert layer.is_moe_layer
        assert layer.supports_mhc_connections

        state_dict = layer.state_dict()
        assert any("self_attention_hyper_connection" in key for key in state_dict)
        assert any("mlp_hyper_connection" in key for key in state_dict)

        layer = layer.cuda()
        hidden_states = torch.randn(8, 2, 128, device="cuda", requires_grad=True)
        attention_mask = torch.zeros((1, 1, 8, 8), dtype=bool, device="cuda")
        output, _ = layer(hidden_states, attention_mask=attention_mask)
        output.float().sum().backward()

        assert output.shape == hidden_states.shape
        assert torch.isfinite(output).all()
        assert hidden_states.grad is not None

    @pytest.mark.parametrize(
        "stages,cuda_graph_modules",
        [
            ("both", [CudaGraphModule.mlp]),
            ("mlp", [CudaGraphModule.mlp]),
            ("mlp", [CudaGraphModule.attn]),
            ("mlp", [CudaGraphModule.attn, CudaGraphModule.mlp]),
        ],
    )
    def test_moe_layer_skips_mlp_cuda_graph(self, stages, cuda_graph_modules):
        """MLP-scope requests, and attn scopes without attention, leave mHC MoE layers eager."""
        config = _make_mhc_config(
            hidden_size=32,
            num_streams=4,
            num_layers=1,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="allgather",
        )
        config.cuda_graph_impl = "local"
        config.cuda_graph_modules = cuda_graph_modules

        layer = HyperConnectionTransformerLayer(
            config,
            _make_mhc_layer_spec(
                stages=stages, num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
            ).submodules,
        )

        assert layer.is_moe_layer
        assert (layer.self_attention_hyper_connection is None) == (stages == "mlp")
        assert not hasattr(layer, "cudagraph_manager")
        assert not hasattr(layer, "te_cuda_graphs")

    @pytest.mark.parametrize(
        "cuda_graph_module",
        [CudaGraphModule.moe, CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess],
    )
    def test_moe_layer_rejects_non_te_partial_cuda_graphs(self, cuda_graph_module):
        """Only the TE partial path transports the hyper-connection state."""
        config = _make_mhc_config(
            hidden_size=32,
            num_streams=4,
            num_layers=1,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="allgather",
        )
        config.cuda_graph_impl = "local"
        config.cuda_graph_modules = [cuda_graph_module]

        with pytest.raises(NotImplementedError, match="MoE CUDA graph"):
            HyperConnectionTransformerLayer(
                config,
                _make_mhc_layer_spec(
                    num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
                ).submodules,
            )

    def test_te_partial_moe_graph_transports_mhc_state(self):
        """The captured boundary keeps both mixing matrices attached to autograd."""
        config = _make_mhc_config(
            hidden_size=32,
            num_streams=4,
            num_layers=1,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
        )
        config.cuda_graph_impl = "transformer_engine"
        config.cuda_graph_modules = [CudaGraphModule.attn, CudaGraphModule.moe_router]
        layer = HyperConnectionTransformerLayer(
            config,
            _make_mhc_layer_spec(
                num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
            ).submodules,
        )
        assert layer.mlp_hyper_connection in layer._get_submodules_under_cudagraphs()
        residual = torch.randn(8, 2, 128, requires_grad=True)
        h_res = torch.randn(8, 2, 4, 4, requires_grad=True)
        h_post = torch.randn(8, 2, 4, requires_grad=True)
        router_output = [torch.randn(8, 2, 32), torch.randn(16, 4)]
        captured = layer._pack_mlp_cuda_graph_state(
            router_output, residual, (residual, h_res, h_post)
        )
        replay_residual, replay_state = layer._unpack_mlp_cuda_graph_state(captured)
        state_residual, replay_h_res, replay_h_post = replay_state
        assert state_residual is replay_residual
        assert all(actual is expected for actual, expected in zip(captured, router_output))
        (replay_residual.sum() + replay_h_res.sum() + replay_h_post.sum()).backward()
        assert residual.grad is not None and h_res.grad is not None and h_post.grad is not None

    @staticmethod
    def _te_moe_mhc_config(cuda_graph_modules):
        config = _make_mhc_config(
            hidden_size=32,
            num_streams=4,
            num_layers=1,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
        )
        config.cuda_graph_impl = "transformer_engine"
        config.cuda_graph_modules = cuda_graph_modules
        return config

    @pytest.mark.parametrize(
        "cuda_graph_modules",
        [[CudaGraphModule.moe], [CudaGraphModule.attn, CudaGraphModule.moe_router]],
    )
    def test_te_moe_graph_scopes_register_for_gpt_mhc_layer(self, cuda_graph_modules):
        """GPT mHC layers keep whole-MoE TE capture and hook the MLP hyper connection once."""
        layer = HyperConnectionTransformerLayer(
            self._te_moe_mhc_config(cuda_graph_modules),
            _make_mhc_layer_spec(
                num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
            ).submodules,
        )
        submodules = layer._get_submodules_under_cudagraphs()
        assert sum(module is layer.mlp_hyper_connection for module in submodules) == 1

    def test_te_moe_graph_scope_is_rejected_for_hybrid_mhc_layer(self):
        """Hybrid mHC TE graphs keep main's partial-MoE-only registration contract."""
        config = self._te_moe_mhc_config([CudaGraphModule.moe])
        config.is_hybrid_model = True
        with pytest.raises(NotImplementedError, match="hybrid models"):
            HyperConnectionTransformerLayer(
                config,
                _make_mhc_layer_spec(
                    num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
                ).submodules,
            )

    @pytest.mark.parametrize(
        "cuda_graph_modules",
        [[CudaGraphModule.attn], [CudaGraphModule.moe_router], [CudaGraphModule.moe]],
    )
    def test_te_non_split_replay_routes_padding_mask(self, cuda_graph_modules):
        """Non-split replay sends masks to the eager MLP or a reserved router input."""
        from megatron.core.transformer.transformer_layer_mixins import _validate_mhc_te_graph_inputs

        layer = HyperConnectionTransformerLayer(
            self._te_moe_mhc_config(cuda_graph_modules),
            _make_mhc_layer_spec(
                num_experts=4, moe_grouped_gemm=False, use_te_op_fuser=False
            ).submodules,
        )
        mask = torch.zeros(2, 8, dtype=torch.bool)
        kwargs = {"padding_mask": mask, "mhc_recompute_manager": None}
        _validate_mhc_te_graph_inputs(kwargs)
        assert kwargs["padding_mask"] is mask
        with pytest.raises(NotImplementedError, match="packed_seq_params"):
            _validate_mhc_te_graph_inputs({"packed_seq_params": object()})

        layer._te_cuda_graph_padding_mask_shape = None
        if CudaGraphModule.attn in cuda_graph_modules:
            # The router runs eagerly after the graph and consumes the caller's mask.
            assert layer._te_cuda_graph_padding_mask(mask, mask.device) is None
        else:
            with pytest.raises(RuntimeError, match="captured without a padding_mask input"):
                layer._te_cuda_graph_padding_mask(mask, mask.device)
            layer._te_cuda_graph_padding_mask_shape = tuple(mask.shape)
            assert layer._te_cuda_graph_padding_mask(mask, mask.device) is mask

    @pytest.mark.parametrize("norm_attr", ["input_layernorm", "pre_mlp_layernorm"])
    def test_residual_returning_layernorm_is_rejected(self, norm_attr):
        """A norm returning (output, residual) must fail fast, not feed a tuple downstream.

        Base TransformerLayer accepts that contract and uses the returned residual;
        mHC cannot, because its residual is the n-stream tensor captured before
        hyper-connection aggregation.
        """
        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2

        layer, _ = self._create_layer_with_hyper_connection(hidden_size, num_streams)
        layer.train()

        class _ResidualReturningNorm(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(x), x

        setattr(layer, norm_attr, _ResidualReturningNorm(getattr(layer, norm_attr)).cuda())

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(seq_len, batch_size, n_channels, device='cuda')
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        with pytest.raises(ValueError, match=norm_attr):
            layer(hidden_states, attention_mask=attention_mask)


@pytest.mark.single_rank
class TestMHCRecomputeMemorySaving:
    """Verify that 'mhc' in recompute_modules actually reduces peak GPU memory."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _run_forward_backward(
        num_layers,
        hidden_size,
        num_streams,
        seq_len,
        batch_size,
        use_recompute,
        recompute_block_size=2,
    ):
        """Run a full forward + backward pass and return (peak memory, output grad).

        When use_recompute=True, a new CheckpointWithoutOutputManager is created every
        `recompute_block_size` layers, mirroring TransformerBlock's
        build_residual_stream_recompute_plan logic.
        """
        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            num_layers=num_layers,
            recompute_modules=["core_attn", "mhc"] if use_recompute else None,
            recompute_granularity='selective' if use_recompute else None,
        )
        layer_spec = _make_mhc_layer_spec()
        layers = [
            HyperConnectionTransformerLayer(
                config, layer_spec.submodules, layer_number=i + 1
            ).cuda()
            for i in range(num_layers)
        ]
        for layer in layers:
            layer.train()

        n_channels = num_streams * hidden_size
        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        contexts = (
            build_residual_stream_recompute_plan(num_layers, recompute_block_size)
            if use_recompute
            else [None] * num_layers
        )

        h = hidden_states
        for layer, recompute_context in zip(layers, contexts):
            kwargs = dict(attention_mask=attention_mask)
            if recompute_context is not None:
                kwargs["residual_stream_recompute_context"] = recompute_context
            h, _ = layer(h, **kwargs)
            if recompute_context is not None:
                recompute_context.finalize(h)

        loss = h.sum()
        loss.backward()
        torch.cuda.synchronize()

        peak_mem = torch.cuda.max_memory_allocated()
        grad = hidden_states.grad.clone()

        del layers, hidden_states, h, loss, contexts, recompute_context
        torch.cuda.empty_cache()

        return peak_mem, grad

    def test_recompute_reduces_peak_memory(self):
        """Peak memory with recompute (block_size=2) should be lower than without."""
        num_layers = 8
        hidden_size = 128
        num_streams = 4
        seq_len = 64
        batch_size = 4

        peak_no_recompute, _ = self._run_forward_backward(
            num_layers, hidden_size, num_streams, seq_len, batch_size, use_recompute=False
        )
        peak_recompute, _ = self._run_forward_backward(
            num_layers,
            hidden_size,
            num_streams,
            seq_len,
            batch_size,
            use_recompute=True,
            recompute_block_size=2,
        )

        saving_pct = (peak_no_recompute - peak_recompute) / peak_no_recompute * 100

        assert peak_recompute < peak_no_recompute, (
            f"Recompute should reduce peak memory, but got "
            f"no_recompute={peak_no_recompute / 1e6:.1f}MB vs "
            f"recompute={peak_recompute / 1e6:.1f}MB "
            f"(saving={saving_pct:.1f}%)"
        )


@pytest.mark.single_rank
@pytest.mark.parametrize("has_mlp", [False, True])
def test_mhc_context_is_cleared_before_deferred_cuda_graph_runner_call(has_mlp):
    """The context is live only inside the public call; a deferred runner call sees none."""
    layer = HyperConnectionTransformerLayer.__new__(HyperConnectionTransformerLayer)
    MegatronModule.__init__(layer, _make_mhc_config(hidden_size=8, num_streams=2))
    layer.residual_write_mlp = torch.nn.Identity() if has_mlp else None
    manager = CheckpointWithoutOutputManager()
    recompute_context = ResidualStreamRecomputeContext(manager, is_block_end=True)
    hidden_states = torch.randn(2, 1, 16)
    live_views = []

    def record_live_views(*args, **kwargs):
        # Eager execution and local graph recording run here, inside the public call.
        live_views.append(
            (layer._residual_recompute_context(), layer._residual_recompute_context(is_mlp=True))
        )
        return "recorded"

    with patch.object(TransformerLayer, "__call__", side_effect=record_live_views) as base_call:
        assert (
            layer(hidden_states, residual_stream_recompute_context=recompute_context) == "recorded"
        )
    assert len(base_call.call_args.args) == 1
    assert base_call.call_args.args[0] is hidden_states
    assert not base_call.call_args.kwargs
    [(attention_context, mlp_context)] = live_views
    assert attention_context.manager is manager
    assert attention_context.is_block_end == (not has_mlp)
    assert mlp_context is recompute_context
    if not has_mlp:
        assert attention_context is recompute_context
    assert layer._mhc_recompute_context is None

    # Only the CUDA event is inert. The runner constructor chooses its real func, which
    # bypasses HyperConnectionTransformerLayer.__call__ as deferred local graph capture does.
    with patch("torch.cuda.Event"):
        runner = _CudaGraphRunner(
            base_module=layer,
            mempool=0,
            fwd_graph_input_args=list(base_call.call_args.args),
            fwd_graph_input_kwargs=base_call.call_args.kwargs,
            func=None,
            need_backward=False,
        )
    assert len(runner.fwd_graph_input_arg_metas) == 1
    assert not runner.fwd_graph_input_kwarg_metas

    def forward(hidden_states):
        # The block was finalized before deferred capture, so mHC must run without replay.
        assert layer._residual_recompute_context() is None
        assert layer._residual_recompute_context(is_mlp=True) is None
        return hidden_states

    with patch.object(layer, "forward", side_effect=forward) as deferred_forward:
        assert runner.func(*base_call.call_args.args, **base_call.call_args.kwargs) is hidden_states
    assert deferred_forward.call_count == 1
    assert layer._mhc_recompute_context is None


@pytest.mark.single_rank
class TestMHCWithCudaGraph:
    """Test HyperConnectionTransformerLayer compatibility with CUDA graphs.

    CUDA graph capture requires static computation graphs and fixed tensor shapes.
    These tests verify that the mHC layer properly supports the CUDA graph interface
    defined in GraphableMegatronModule and TransformerLayer.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123, use_cudagraphable_rng=True, force_reset_rng=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _create_mhc_layer(self, hidden_size=64, num_streams=4, **extra_config):
        config = _make_mhc_config(hidden_size=hidden_size, num_streams=num_streams, **extra_config)
        layer_spec = _make_mhc_layer_spec()
        layer = HyperConnectionTransformerLayer(config, layer_spec.submodules)
        layer.cuda()
        return layer, config

    def test_get_layer_static_inputs_shape_for_mhc(self):
        """get_layer_static_inputs must return [s, b, n*C] for mHC layers.

        CUDA graph capture creates static buffers whose shapes are determined by
        this method. If the shape is [s, b, C] instead of [s, b, n*C], the graph
        capture will produce a shape mismatch at the first hyper connection module.
        """
        layer, config = self._create_mhc_layer(cuda_graph_impl="transformer_engine")
        seq_length = 32
        micro_batch_size = 2

        static_inputs = layer.get_layer_static_inputs(seq_length, micro_batch_size)
        hidden_states = static_inputs["hidden_states"]

        expected_hidden_dim = config.mhc_num_residual_streams * config.hidden_size
        assert hidden_states.shape[-1] == expected_hidden_dim, (
            f"get_layer_static_inputs returns hidden dim {hidden_states.shape[-1]} "
            f"but mHC expects {expected_hidden_dim} (n={config.mhc_num_residual_streams} * "
            f"C={config.hidden_size}). "
            f"HyperConnectionTransformerLayer must override get_layer_static_inputs."
        )

    def test_submodules_under_cudagraphs_includes_hyper_connection(self):
        """_get_submodules_under_cudagraphs must include hyper connection modules.

        CUDA graph manual hooks are set up for parameters of submodules returned
        by this method. Missing hyper connection modules means their parameters
        (mapping_proj, alpha_*, bias) will not get proper pre-forward hooks during
        graph replay, leading to stale parameter values.
        """
        layer, config = self._create_mhc_layer(
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.mlp],
        )

        submodules = layer._get_submodules_under_cudagraphs()

        assert layer.self_attention_hyper_connection in submodules
        assert layer.mlp_hyper_connection in submodules

    def test_forward_through_te_cuda_graph_capture_path(self):
        """_te_cuda_graph_capture must produce correct output shapes for mHC.

        TE CUDA graph capture calls _te_cuda_graph_capture() during warmup.
        For mHC layers, the input must be n-stream [s, b, n*C] and output must
        also be [s, b, n*C].
        """
        layer, config = self._create_mhc_layer(cuda_graph_impl="transformer_engine")
        layer.eval()

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        hidden_states = torch.randn(seq_len, batch_size, n_channels, device='cuda')
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        with torch.no_grad():
            outputs = layer._te_cuda_graph_capture(hidden_states, attention_mask=attention_mask)

        if isinstance(outputs, tuple):
            output = outputs[0]
        else:
            output = outputs

        assert output.shape == (seq_len, batch_size, n_channels), (
            f"_te_cuda_graph_capture output shape {output.shape} != "
            f"expected {(seq_len, batch_size, n_channels)}"
        )

    def test_cuda_graph_fwd_bwd_with_hyper_connection(self):
        """End-to-end CUDA graph capture and replay for fused mHC.

        Captures both the forward and backward pass of HyperConnectionTransformerLayer
        into a torch.cuda.CUDAGraph and replays it with fresh input data, verifying
        that the configuration-bound backend policy is capturable and produces
        correct output shapes and non-trivial gradients.
        """
        layer, config = self._create_mhc_layer(use_fused_mhc=True)
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        static_input = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Warmup on side stream to trigger lazy allocations
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                out, _ = layer(static_input, attention_mask=attention_mask)
                out.sum().backward()
        torch.cuda.current_stream().wait_stream(s)

        # Set .grad to None so backward allocates fresh gradient tensors in the
        # graph's private memory pool during capture.
        layer.zero_grad(set_to_none=True)
        static_input.grad = None

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output, _ = layer(static_input, attention_mask=attention_mask)
            output.sum().backward()

        # Replay with new input data.
        # Use no_grad because backward inside the captured graph already
        # bumped the autograd version counter on static_input, making
        # in-place copy_ illegal without disabling grad tracking.
        with torch.no_grad():
            static_input.copy_(torch.randn_like(static_input))
        g.replay()

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"
        assert (
            static_input.grad is not None
        ), "Gradients should be computed for static_input after graph replay"
        assert static_input.grad.shape == static_input.shape
        assert static_input.grad.abs().sum() > 0, "Gradients should be non-trivial"

        # Verify numerical consistency: graph replay should match eager execution
        # with the same input and weights.
        test_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')

        with torch.no_grad():
            static_input.copy_(test_data)
        g.replay()
        graph_out = output.detach().clone()
        graph_grad = static_input.grad.detach().clone()

        eager_input = test_data.clone().requires_grad_(True)
        eager_output, _ = layer(eager_input, attention_mask=attention_mask)
        eager_output.sum().backward()

        assert torch.allclose(graph_out, eager_output.detach(), atol=1e-5), (
            f"Graph vs eager output mismatch: "
            f"max diff = {(graph_out - eager_output.detach()).abs().max().item()}"
        )
        assert torch.allclose(graph_grad, eager_input.grad, atol=1e-5), (
            f"Graph vs eager gradient mismatch: "
            f"max diff = {(graph_grad - eager_input.grad).abs().max().item()}"
        )

    def test_cuda_graph_fwd_bwd_with_hyper_connection_and_recompute(self):
        """CUDA graph capture+replay for fwd+bwd with mHC and CheckpointWithoutOutputManager.

        When a CheckpointWithoutOutputManager is used, additional CheckpointWithoutOutput
        objects are created for layernorm and hyper-connection operations. The
        manager discards intermediate activations during forward (storage.resize_(0))
        and recomputes them during backward via a unified gradient hook.
        This test verifies the full capture+replay still works correctly.
        """
        layer, config = self._create_mhc_layer()
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        static_input = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Warmup on side stream; fresh manager per iteration to avoid stale state.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                mgr = CheckpointWithoutOutputManager()
                out, _ = layer(
                    static_input,
                    attention_mask=attention_mask,
                    residual_stream_recompute_context=ResidualStreamRecomputeContext(
                        mgr, is_block_end=True
                    ),
                )
                mgr.discard_all_outputs_and_register_unified_recompute(out)
                out.sum().backward()
        torch.cuda.current_stream().wait_stream(s)

        layer.zero_grad(set_to_none=True)
        static_input.grad = None

        capture_mgr = CheckpointWithoutOutputManager()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output, _ = layer(
                static_input,
                attention_mask=attention_mask,
                residual_stream_recompute_context=ResidualStreamRecomputeContext(
                    capture_mgr, is_block_end=True
                ),
            )
            capture_mgr.discard_all_outputs_and_register_unified_recompute(output)
            output.sum().backward()

        # Replay with new input data.
        with torch.no_grad():
            static_input.copy_(torch.randn_like(static_input))
        g.replay()

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"
        assert (
            static_input.grad is not None
        ), "Gradients should be computed for static_input after graph replay"
        assert static_input.grad.shape == static_input.shape
        assert static_input.grad.abs().sum() > 0, "Gradients should be non-trivial"

        # Numerical consistency: graph replay vs eager with the same input.
        test_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')

        with torch.no_grad():
            static_input.copy_(test_data)
        g.replay()
        graph_out = output.detach().clone()
        graph_grad = static_input.grad.detach().clone()

        eager_mgr = CheckpointWithoutOutputManager()
        eager_input = test_data.clone().requires_grad_(True)
        eager_output, _ = layer(
            eager_input,
            attention_mask=attention_mask,
            residual_stream_recompute_context=ResidualStreamRecomputeContext(
                eager_mgr, is_block_end=True
            ),
        )
        eager_mgr.discard_all_outputs_and_register_unified_recompute(eager_output)
        eager_output.sum().backward()

        assert torch.allclose(graph_out, eager_output.detach(), atol=1e-5), (
            f"Graph vs eager output mismatch: "
            f"max diff = {(graph_out - eager_output.detach()).abs().max().item()}"
        )
        assert torch.allclose(graph_grad, eager_input.grad, atol=1e-5), (
            f"Graph vs eager gradient mismatch: "
            f"max diff = {(graph_grad - eager_input.grad).abs().max().item()}"
        )

    def test_mcore_cudagraph_manager_with_residual_stream_recompute_context(self):
        """The layer consumes the shared context before CUDA-graph argument validation.

        The context contains a live manager that CUDA-graph kwargs cannot carry.
        HyperConnectionTransformerLayer.__call__ holds it on the layer only while the call runs.
        """
        layer, config = self._create_mhc_layer(cuda_graph_impl="local", cuda_graph_scope="attn")
        layer.train()

        assert hasattr(
            layer, 'cudagraph_manager'
        ), "Layer should have cudagraph_manager with cuda_graph_impl='local'"

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        mgr = CheckpointWithoutOutputManager()

        output, context = layer(
            hidden_states,
            attention_mask=attention_mask,
            residual_stream_recompute_context=ResidualStreamRecomputeContext(
                mgr, is_block_end=True
            ),
        )

        assert output.shape == (seq_len, batch_size, n_channels)
        # The call took the local recording path, which runs the layer inside the call, so
        # replay work reaches the manager.
        runners = layer.cudagraph_manager.cudagraph_runners
        assert len(runners) == 1 and runners[0].fwd_graph_recorded, "Expected a local graph record"
        assert mgr.checkpoints, "mHC replay must stay active on the local CUDA-graph path"
        assert layer._mhc_recompute_context is None

    def test_mcore_cudagraph_manager_without_residual_stream_recompute_context(self):
        """MCore CudaGraphManager path works without a residual replay context."""
        layer, config = self._create_mhc_layer(cuda_graph_impl="local", cuda_graph_scope="attn")
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        output, context = layer(hidden_states, attention_mask=attention_mask)

        assert output.shape == (seq_len, batch_size, n_channels)


@pytest.mark.single_rank
class TestMHCWithOffloading:
    """Test HyperConnectionTransformerLayer with fine-grained activation offloading.

    Fine-grained activation offloading transfers specific activations (e.g., layernorm
    inputs) to CPU during forward and reloads them during backward. These tests verify
    that the mHC layer's multi-stream architecture works correctly with offloading.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _create_mhc_layer_with_offloading(
        self, hidden_size=64, num_streams=4, offload_modules=None
    ):
        if offload_modules is None:
            offload_modules = ["attn_norm", "mlp_norm"]

        config = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
        )
        layer_spec = _make_mhc_layer_spec()
        layer = HyperConnectionTransformerLayer(config, layer_spec.submodules)
        layer.cuda()
        return layer, config

    def test_forward_backward_with_offloading(self):
        """Forward+backward should work with activation offloading enabled.

        This exercises the off_interface context manager around layernorms in
        the mHC forward path, including the group_commit that commits the
        offloading group for the aggregated 1-stream layernorm input.
        """
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        layer, config = self._create_mhc_layer_with_offloading()
        layer.train()

        seq_len = 8
        batch_size = 2
        n_channels = config.mhc_num_residual_streams * config.hidden_size

        hidden_states = torch.randn(
            seq_len, batch_size, n_channels, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        mgr = PipelineOffloadManager.get_instance()
        mgr.init_model_chunk_offload_handler(
            pp_rank=0, vp_size=1, vp_stage=0, min_offloaded_tensor_size=0
        )

        output, context = layer(hidden_states, attention_mask=attention_mask)

        assert output.shape == (
            seq_len,
            batch_size,
            n_channels,
        ), f"Output shape {output.shape} != expected {(seq_len, batch_size, n_channels)}"

        loss = output.sum()
        loss.backward()

        assert hidden_states.grad is not None, "Gradients should flow through offloaded path"
        assert hidden_states.grad.shape == hidden_states.shape
        assert hidden_states.grad.abs().sum() > 0, "Gradients should be non-trivial"

        PipelineOffloadManager.reset_instance()

    def test_offloading_numerical_equivalence(self):
        """Offloaded forward+backward must produce the same result as non-offloaded.

        Compares outputs and gradients between a layer with offloading disabled
        vs enabled to ensure the offloading path does not corrupt activations.
        """
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        PipelineOffloadManager.reset_instance()

        hidden_size = 64
        num_streams = 4
        seq_len = 8
        batch_size = 2
        n_channels = num_streams * hidden_size

        torch.manual_seed(42)
        input_data = torch.randn(seq_len, batch_size, n_channels, device='cuda')
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=bool, device='cuda')

        # Run without offloading
        config_no_offload = _make_mhc_config(hidden_size=hidden_size, num_streams=num_streams)
        layer_spec = _make_mhc_layer_spec()
        layer_no_offload = HyperConnectionTransformerLayer(
            config_no_offload, layer_spec.submodules
        ).cuda()
        layer_no_offload.train()

        h1 = input_data.clone().detach().requires_grad_(True)
        out1, _ = layer_no_offload(h1, attention_mask=attention_mask)
        out1.sum().backward()
        grad_no_offload = h1.grad.clone()
        out1_detached = out1.detach().clone()

        # Run with offloading using the same weights
        config_offload = _make_mhc_config(
            hidden_size=hidden_size,
            num_streams=num_streams,
            fine_grained_activation_offloading=True,
            offload_modules=["attn_norm", "mlp_norm"],
        )
        layer_offload = HyperConnectionTransformerLayer(
            config_offload, layer_spec.submodules
        ).cuda()
        layer_offload.load_state_dict(layer_no_offload.state_dict())
        layer_offload.train()

        mgr = PipelineOffloadManager.get_instance()
        mgr.init_model_chunk_offload_handler(
            pp_rank=0, vp_size=1, vp_stage=0, min_offloaded_tensor_size=0
        )

        h2 = input_data.clone().detach().requires_grad_(True)
        out2, _ = layer_offload(h2, attention_mask=attention_mask)
        out2.sum().backward()
        grad_offload = h2.grad.clone()

        PipelineOffloadManager.reset_instance()

        assert torch.allclose(out1_detached, out2.detach(), atol=1e-5), (
            f"Forward outputs differ: max diff = "
            f"{(out1_detached - out2.detach()).abs().max().item()}"
        )
        assert torch.allclose(grad_no_offload, grad_offload, atol=1e-5), (
            f"Gradients differ: max diff = "
            f"{(grad_no_offload - grad_offload).abs().max().item()}"
        )
