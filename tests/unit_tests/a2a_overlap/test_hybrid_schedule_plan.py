# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.context_parallel.layout import convert_cp_layout
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.models.common.combined_1f1b_mfsdp_scheduler import (
    register_fsdp_ep_overlap_schedule_hooks,
)
from megatron.core.models.common.model_chunk_schedule_plan import (
    LayerScheduleGroup,
    TransformerLayerSchedulePlan,
    TransformerModelChunkSchedulePlan,
)
from megatron.core.models.hybrid.fine_grained_callables import validate_overlap_schedule
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.pipeline_parallel.schedules import deallocate_output_tensor
from megatron.core.pipeline_parallel.utils import set_streams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.models.hybrid.external_layer import ExternalGainConfig
from tests.unit_tests.test_utilities import Utils


def _overlap_model_stub(
    *, static_cp_size=1, layer_cp_layouts=("contiguous", "contiguous"), **config_overrides
):
    config = dict(
        cuda_graph_impl="none",
        enable_mhc_connections=False,
        moe_shortcut_connection=False,
        wide_residual=None,
        recompute_granularity=None,
        dynamic_context_parallel=False,
        sequence_parallel=False,
    )
    config.update(config_overrides)
    config = SimpleNamespace(**config)
    decoder = SimpleNamespace(
        config=config,
        layer_config_list=[],
        boundary_layout="contiguous",
        required_cp_layouts=frozenset(("contiguous", *layer_cp_layouts)),
        _has_linear_layer_with_chunkwise_cp=False,
        cp_group=SimpleNamespace(size=lambda: static_cp_size),
        tp_group=None,
        tp_cp_group=None,
    )
    return SimpleNamespace(config=config, _has_custom_layers=False, decoder=decoder)


@pytest.mark.parametrize(
    "static_cp_size, dynamic_cp, reject",
    [(1, False, False), (2, False, True), (1, True, True)],
    ids=["static_cp1", "static_cp2", "dynamic_from_cp1"],
)
@pytest.mark.parametrize(
    "layer_cp_layouts, chunkwise, message",
    [
        (("zigzag", "contiguous"), False, "mixed context-parallel layouts"),
        (("contiguous", "contiguous"), True, "linear_cp_mode='chunkwise'"),
    ],
    ids=["mixed_layout", "chunkwise"],
)
def test_hybrid_ep_overlap_cp_compatibility(
    static_cp_size, dynamic_cp, reject, layer_cp_layouts, chunkwise, message
):
    """Physical layout conversion and chunkwise metadata are needed only when CP may be active."""
    model = _overlap_model_stub(
        static_cp_size=static_cp_size,
        layer_cp_layouts=layer_cp_layouts,
        dynamic_context_parallel=dynamic_cp,
    )
    model.decoder._has_linear_layer_with_chunkwise_cp = chunkwise
    with pytest.raises(ValueError, match=message) if reject else nullcontext():
        validate_overlap_schedule(model)


@pytest.mark.parametrize(
    "static_cp_size, runtime_cp_size",
    [(2, None), (1, 1), (1, 2)],
    ids=["static_cp2", "dynamic_runtime_cp1", "dynamic_runtime_cp2"],
)
def test_hybrid_ep_overlap_accepts_uniform_headwise_cp(static_cp_size, runtime_cp_size):
    model = _overlap_model_stub(
        static_cp_size=static_cp_size, dynamic_context_parallel=runtime_cp_size is not None
    )
    validate_overlap_schedule(model)

    packed = None
    if runtime_cp_size is not None:
        packed = PackedSeqParams(
            local_cp_size=runtime_cp_size, cp_group=SimpleNamespace(size=lambda: runtime_cp_size)
        )
    group = resolve_cp_group(model.decoder.cp_group, packed)
    assert group.size() == (runtime_cp_size or static_cp_size)
    assert group is (model.decoder.cp_group if packed is None else packed.cp_group)
    hidden_states = torch.randn(4, 1, 8)
    for layout in model.decoder.required_cp_layouts:
        assert (
            convert_cp_layout(hidden_states, model.decoder.boundary_layout, layout, group)
            is hidden_states
        )


@pytest.mark.parametrize(
    "config_overrides, message",
    [
        (dict(cuda_graph_impl="transformer_engine"), "supports only cuda_graph_impl"),
        (dict(cuda_graph_impl="local"), "supports only cuda_graph_impl"),
        (dict(enable_mhc_connections=True), "does not support enable_mhc_connections"),
        (dict(moe_shortcut_connection=True), "moe_shortcut_connection"),
        (dict(recompute_granularity="full"), "recompute_granularity='full'"),
    ],
)
def test_hybrid_ep_overlap_rejects_unsupported_features(config_overrides, message):
    """Direct overlap callables must not bypass CUDA graphs or residual wrappers."""
    with pytest.raises(ValueError, match=message):
        validate_overlap_schedule(_overlap_model_stub(**config_overrides))


def test_hybrid_ep_overlap_accepts_full_iteration_cuda_graph():
    """A full-iteration graph captures the overlapped schedule as a whole."""
    validate_overlap_schedule(_overlap_model_stub(cuda_graph_impl="full_iteration"))


@pytest.mark.parametrize("wide_on_model", [False, True])
def test_hybrid_ep_overlap_rejects_wide_residual(wide_on_model):
    """First-class layer configs can be constructed separately from the model's overlap config."""
    model = _overlap_model_stub(wide_residual=object() if wide_on_model else None)
    model.decoder.layer_config_list = [
        SimpleNamespace(wide_residual=None if wide_on_model else object())
    ]
    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm.*wide_residual"):
        validate_overlap_schedule(model)


def test_hybrid_ep_overlap_rejects_custom_layers_at_construction():
    """An external layer can override forward without implementing the overlap slots."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            bf16=True,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            moe_token_dispatcher_type="alltoall",
            overlap_moe_expert_parallel_comm=True,
        )
        with pytest.raises(ValueError, match="Custom hybrid layers.*overlap_moe"):
            HybridModel(
                config=config,
                hybrid_layer_config_list=[ExternalGainConfig.from_config(config)],
                vocab_size=32,
                max_sequence_length=8,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
    finally:
        Utils.destroy_model_parallel()


def test_empty_intermediate_overlap_chunk_preserves_received_input():
    """Pseudo-deallocating a sent activation must preserve its received input and gradient."""
    if Utils.world_size < 4:
        pytest.skip("PP=2 with EP=2 requires four ranks")
    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
        expert_model_parallel_size=2,
    )
    try:
        config = MLATransformerConfig(
            num_layers=4,
            hidden_size=16,
            num_attention_heads=2,
            pipeline_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=2,
            pipeline_dtype=torch.bfloat16,
            bf16=True,
            params_dtype=torch.bfloat16,
            expert_model_parallel_size=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="alltoall",
            overlap_moe_expert_parallel_comm=True,
            deallocate_pipeline_outputs=True,
        )
        groups = ProcessGroupCollection.use_mpu_process_groups()
        # Each PP rank owns one empty intermediate chunk in this VPP-major pattern.
        model = HybridModel(
            config=config,
            hybrid_layer_pattern="[*E]|||[*E]",
            vp_stage=1 - groups.pp.rank(),
            pg_collection=groups,
            pre_process=False,
            post_process=False,
            vocab_size=32,
            max_sequence_length=4,
        )
        expected = torch.arange(
            4 * 2 * config.hidden_size, device="cuda", dtype=config.pipeline_dtype
        ).reshape(4, 2, config.hidden_size)
        received = expected.clone().requires_grad_()
        model.set_input_tensor(received)
        set_streams()
        plan = model.build_schedule_plan(input_ids=None, position_ids=None, attention_mask=None)
        assert plan.num_layers() == 0
        output = TransformerModelChunkSchedulePlan.run(plan, None)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

        deallocate_output_tensor(output, config.deallocate_pipeline_outputs)
        assert output.numel() == 1
        assert output is not received
        torch.testing.assert_close(received, expected, rtol=0, atol=0)

        upstream_grad = expected.flip(0) - 5
        TransformerModelChunkSchedulePlan.run(None, plan, b_grad=upstream_grad)
        torch.testing.assert_close(received.grad, upstream_grad, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("pattern, num_layers", [("[M-][*E]", 4), ("[+E]", 2), ("*E", 2)])
def test_grouped_overlap_matches_eager_outputs_and_gradients(pattern, num_layers, monkeypatch):
    """Compare the grouped-pattern and flat config-list 1F1B paths with eager training."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        config = MLATransformerConfig(
            num_layers=num_layers,
            hidden_size=256,
            num_attention_heads=4,
            ffn_hidden_size=256,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=False,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            moe_router_topk=2,
            moe_router_dtype="fp32",
            moe_shared_expert_intermediate_size=256,
            expert_model_parallel_size=2,
            moe_token_dispatcher_type="alltoall",
            overlap_moe_expert_parallel_comm=True,
            multi_latent_attention="+" in pattern,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=64,
            qk_pos_emb_head_dim=32,
            v_head_dim=64,
        )
        layers = (
            {"hybrid_layer_pattern": pattern}
            if "[" in pattern
            else {"hybrid_layer_config_list": validate_segment_layers(pattern, config)}
        )
        model = HybridModel(
            config=config,
            **layers,
            vocab_size=128,
            max_sequence_length=16,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        positions = torch.arange(16, device="cuda").unsqueeze(0)
        microbatches = [
            dict(
                input_ids=torch.randint(128, (1, 16), device="cuda"),
                position_ids=positions,
                attention_mask=None,
                labels=torch.randint(128, (1, 16), device="cuda"),
            )
            for _ in range(3)
        ]
        if pattern == "*E":

            def scaled_loss(
                *,
                hidden_states,
                output_layer,
                output_weight,
                compute_language_model_loss,
                scale_logits,
                labels,
                context,
                **kwargs,
            ):
                logits, _ = output_layer(hidden_states, weight=output_weight)
                return compute_language_model_loss(labels, scale_logits(logits)) * context

            for index, data in enumerate(microbatches):
                data.update(output_processor=scaled_loss, output_processor_context=index + 2)

        references = []
        for data in microbatches:
            output = model(**data)
            references.append(output.detach().clone())
            output.backward(torch.ones_like(output))
        reference_grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        model.zero_grad(set_to_none=True)

        with pytest.raises(ValueError, match="extra_block_kwargs"):
            model.build_schedule_plan(**microbatches[0], extra_block_kwargs={"attention_bias": 1})
        # Exercise omitted, None, and empty kwargs against the same eager references.
        microbatches[1]["extra_block_kwargs"] = None
        microbatches[2]["extra_block_kwargs"] = {}

        # Planning each microbatch must not reconstruct the legacy full-stack symbol list.
        monkeypatch.delattr(HybridStack, "layer_type_list")
        set_streams()
        outputs = []
        previous = None
        for data in microbatches:
            plan = model.build_schedule_plan(**data)
            groups = [plan.get_layer(i).layer.layers for i in range(plan.num_layers())]
            assert [layer for group in groups for layer in group] == list(model.decoder.layers)
            assert [len(group) for group in groups] == (
                [2] * pattern.count("[") if "[" in pattern else [1] * num_layers
            )
            output = TransformerModelChunkSchedulePlan.run(
                plan, previous, b_grad=None if previous is None else torch.ones_like(outputs[-1])
            )
            outputs.append(output.detach().clone())
            previous = plan
        TransformerModelChunkSchedulePlan.run(None, previous, b_grad=torch.ones_like(outputs[-1]))

        for output, reference in zip(outputs, references):
            torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)
        for name, param in model.named_parameters():
            if name in reference_grads:
                assert param.grad is not None, name
                torch.testing.assert_close(param.grad, reference_grads[name], rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()


def test_fsdp_callbacks_release_and_complete_each_physical_layer(monkeypatch):
    """The bracket has no parameters, so FSDP callbacks act on the physical layers.

    Forward releases each layer and its nested expert unit. Backward completes each
    unit once, last layer first, after the group's last backward operation.
    """
    events = []

    class Unit(torch.nn.Module, FsdpModule):
        def __init__(self, label):
            torch.nn.Module.__init__(self)
            self.label = label

        def reshard(self):
            events.append(("reshard", self.label))

        def post_accumulate_grad(self):
            events.append(("complete", self.label))

    layers = (Unit("layer0"), Unit("layer1"))
    layers[1].experts = Unit("experts")
    plan = TransformerLayerSchedulePlan.__new__(TransformerLayerSchedulePlan)
    plan.layer = LayerScheduleGroup(layers, [], {}, True, 1)
    plan.pre_dispatch_computation = Mock()
    plan.moe_combine = Mock()
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    # Every unit belongs to the group, so no chunk-level completion remains.
    assert register_fsdp_ep_overlap_schedule_hooks(torch.nn.Sequential(*layers), [plan]) is None

    plan.moe_combine.set_post_forward_hook.call_args.args[0]()
    assert events == [("reshard", "layer0"), ("reshard", "experts"), ("reshard", "layer1")]

    events.clear()
    plan.pre_dispatch_computation.set_post_backward_hook.call_args.args[0]()
    assert events == [
        ("reshard", "layer1"),
        ("complete", "layer1"),
        ("reshard", "experts"),
        ("complete", "experts"),
        ("reshard", "layer0"),
        ("complete", "layer0"),
    ]


def test_packed_moe_overlap_routes_per_sample_like_eager(monkeypatch):
    """A packed batch flattened to [mbs*s, 1, h] reaches the router per sample on both paths.

    The per-sample load-balancing loss reaches the router weight gradient, so routing the
    flattened [mbs*s, 1, h] tensor as one sequence would change that gradient.
    """
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    # Direct backward initializes a scalar aux-loss scale outside the training loop.
    monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        micro_batch_size, seq_length, hidden_size = 2, 8, 256
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=4,
            ffn_hidden_size=256,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=False,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            moe_router_topk=2,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=1.0,
            expert_model_parallel_size=2,
            moe_token_dispatcher_type="alltoall",
            overlap_moe_expert_parallel_comm=True,
        )
        model = HybridModel(
            config=config,
            hybrid_layer_pattern="E",
            vocab_size=128,
            max_sequence_length=seq_length,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()

        def decoder_output(*, hidden_states, **kwargs):
            # Compare the normalized packed activations on both model paths.
            return hidden_states.float()

        kwargs = dict(
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            packed_seq_params=PackedSeqParams(tokens_per_sample=seq_length),
            output_processor=decoder_output,
        )
        inputs = [
            torch.randn(
                micro_batch_size * seq_length, 1, hidden_size, device="cuda", dtype=torch.bfloat16
            )
            for _ in range(2)
        ]
        references = []
        for hidden_states in inputs:
            output = model(decoder_input=hidden_states.clone().requires_grad_(), **kwargs)
            references.append(output.detach().clone())
            output.backward(torch.ones_like(output))
        reference_grads = {
            name: param.grad.detach().clone()
            for name, param in model.decoder.named_parameters()
            if param.grad is not None
        }
        model.zero_grad(set_to_none=True)

        set_streams()
        outputs = []
        previous = None
        for hidden_states in inputs:
            plan = model.build_schedule_plan(
                decoder_input=hidden_states.clone().requires_grad_(), **kwargs
            )
            output = TransformerModelChunkSchedulePlan.run(
                plan, previous, b_grad=None if previous is None else torch.ones_like(outputs[-1])
            )
            outputs.append(output.detach().clone())
            previous = plan
        TransformerModelChunkSchedulePlan.run(None, previous, b_grad=torch.ones_like(outputs[-1]))

        for output, reference in zip(outputs, references):
            assert output.shape == reference.shape
            torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)
        router_grads = [name for name in reference_grads if name.endswith("router.weight")]
        assert router_grads
        assert "final_norm.weight" in reference_grads
        for name, param in model.decoder.named_parameters():
            if name in reference_grads:
                assert param.grad is not None, name
                torch.testing.assert_close(param.grad, reference_grads[name], rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()


def _mtp_overlap_model_stub(**config_overrides):
    config = dict(
        freeze_base_model_for_mtp=False,
        mtp_loss_early_backward=False,
        mtp_hsm=False,
        attention_cp_layout="contiguous",
    )
    config.update(config_overrides)
    model = _overlap_model_stub(**config)
    model.mtp_process = True
    model.hybrid_layer_config_list = None
    model.mtp = SimpleNamespace(layers=[])
    return model


def test_hybrid_mtp_overlap_accepts_scheduled_depths():
    validate_overlap_schedule(_mtp_overlap_model_stub())


@pytest.mark.parametrize(
    "flag", ["freeze_base_model_for_mtp", "mtp_loss_early_backward", "mtp_hsm"]
)
def test_hybrid_mtp_overlap_rejects_unscheduled_features(flag):
    """These features act outside the per-depth callables that the schedule runs."""
    with pytest.raises(ValueError, match=flag):
        validate_overlap_schedule(_mtp_overlap_model_stub(**{flag: True}))


def test_hybrid_mtp_overlap_rejects_cp_layout_conversion():
    """MultiTokenPredictionBlock.prepare_inputs converts layouts outside the schedule."""
    model = _mtp_overlap_model_stub(static_cp_size=2, attention_cp_layout="zigzag")
    with pytest.raises(ValueError, match="attention_cp_layout"):
        validate_overlap_schedule(model)


@pytest.mark.parametrize("static_cp_size", [1, 2], ids=["cp1", "cp2"])
@pytest.mark.parametrize(
    "layer_cp_layouts, chunkwise, message",
    [
        (("zigzag",), False, "MTP does not support mixed context-parallel layouts"),
        (("contiguous",), True, "MTP does not support linear_cp_mode='chunkwise'"),
    ],
    ids=["mixed_layout", "chunkwise"],
)
def test_hybrid_mtp_overlap_checks_mtp_stack_cp_layouts(
    static_cp_size, layer_cp_layouts, chunkwise, message
):
    """MTP layer configs can differ from the decoder's, and the schedule skips their conversion."""
    model = _mtp_overlap_model_stub(static_cp_size=static_cp_size)
    stack = SimpleNamespace(
        layers=[],
        layer_config_list=[],
        boundary_layout="contiguous",
        required_cp_layouts=frozenset(("contiguous", *layer_cp_layouts)),
        _has_linear_layer_with_chunkwise_cp=chunkwise,
    )
    model.mtp.layers = [SimpleNamespace(mtp_model_layer=stack)]
    with pytest.raises(ValueError, match=message) if static_cp_size > 1 else nullcontext():
        validate_overlap_schedule(model)


def _mtp_overlap_config(num_depths, **overrides):
    return MLATransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        num_moe_experts=4,
        moe_grouped_gemm=True,
        moe_router_topk=2,
        moe_router_dtype="fp32",
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="alltoall",
        overlap_moe_expert_parallel_comm=True,
        mtp_num_layers=num_depths,
        mtp_loss_scaling_factor=0.7,
        **overrides,
    )


def test_hybrid_mtp_overlap_rejects_depth_without_terminal_mlp():
    """A depth runs as one schedule group, so its MLP/MoE must come last."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        with pytest.raises(ValueError, match="Each MTP depth runs as one overlap schedule group"):
            HybridModel(
                config=_mtp_overlap_config(1),
                hybrid_layer_pattern="[*E]/E*",
                vocab_size=128,
                max_sequence_length=16,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
    finally:
        Utils.destroy_model_parallel()


def test_hybrid_mtp_overlap_rejects_hidden_state_mixing_with_inferred_depths():
    """The pattern sets two depths after TransformerConfig's mtp_num_layers > 1 check."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        config = _mtp_overlap_config(None, mtp_hsm=True)
        with pytest.raises(ValueError, match="HybridModel MTP does not support mtp_hsm"):
            HybridModel(
                config=config,
                hybrid_layer_pattern="[*E]/*E/*E",
                vocab_size=128,
                max_sequence_length=16,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
    finally:
        Utils.destroy_model_parallel()


def _mtp_batches(num_batches=3, seq_length=16):
    batches = []
    for _ in range(num_batches):
        input_ids = torch.randint(1, 128, (2, seq_length), device="cuda")
        padding_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        padding_mask[0, -2:] = True
        padding_mask[1, -4:] = True
        input_mask = ~padding_mask
        input_mask[0, 5] = False
        batches.append(
            dict(
                input_ids=input_ids,
                position_ids=torch.arange(seq_length, device="cuda").expand_as(input_ids),
                labels=torch.randint(1, 128, input_ids.shape, device="cuda"),
                attention_mask=None,
                padding_mask=padding_mask,
                loss_mask=(~padding_mask).float(),
                mtp_input_mask=input_mask,
            )
        )
    return batches


def _assert_mtp_overlap_matches_eager(model, num_depths, rounds=2):
    """Run eager and scheduled 1F1B over the same batches; compare outputs and gradients."""
    batches = _mtp_batches()
    set_streams()
    for _ in range(rounds):
        model.zero_grad(set_to_none=True)
        references = []
        for batch in batches:
            output = model(**batch)
            references.append(output.detach().float().clone())
            output.sum().backward()
        reference_grads = {
            name: None if param.grad is None else param.grad.detach().float().clone()
            for name, param in model.named_parameters()
        }
        model.zero_grad(set_to_none=True)

        previous_plan = None
        previous_output = None
        for batch, reference in zip(batches, references):
            plan = model.build_schedule_plan(**batch)
            depth_plans = [plan.get_layer(i) for i in range(plan.num_layers())][-num_depths:]
            assert [p.layer.mtp_layer for p in depth_plans] == [
                model.mtp.layers[0 if model.config.mtp_use_repeated_layer else depth]
                for depth in range(num_depths)
            ]
            for depth_plan in depth_plans:
                stack = depth_plan.layer.mtp_layer.mtp_model_layer
                assert depth_plan.layer.layers == tuple(stack.layers)
            output = TransformerModelChunkSchedulePlan.run(
                plan,
                previous_plan,
                b_grad=None if previous_output is None else torch.ones_like(previous_output),
            )
            # The depths roll the inputs; the loss and later consumers see the originals.
            assert plan.state.input_ids is batch["input_ids"]
            assert plan.state.mtp_input_mask is batch["mtp_input_mask"]
            torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
            previous_plan, previous_output = plan, output
        TransformerModelChunkSchedulePlan.run(
            None, previous_plan, b_grad=torch.ones_like(previous_output)
        )
        torch.cuda.synchronize()

        # The schedule splits shared parameters (embedding, tied output weight, a repeated
        # MTP layer) across separate backward calls, so bf16 sums round in another order.
        # Judge each gradient by its relative norm error and report every parameter.
        errors = {}
        for name, param in model.named_parameters():
            expected = reference_grads[name]
            assert (param.grad is None) == (expected is None), name
            if expected is not None:
                diff = param.grad.float() - expected
                relative = (diff.norm() / expected.norm().clamp_min(1e-12)).item()
                errors[name] = (relative, diff.abs().max().item())
        report = "\n".join(
            f"{name}: rel {rel:.2e}, max abs {abs_:.2e}"
            for name, (rel, abs_) in sorted(errors.items(), key=lambda kv: -kv[1][0])
        )
        assert all(rel < 2e-2 for rel, _ in errors.values()), report


@pytest.mark.parametrize("num_depths", [1, 2])
@pytest.mark.parametrize("mtp_pattern", ["*E", "E", "*-"])
def test_hybrid_mtp_overlap_matches_eager_outputs_and_gradients(num_depths, mtp_pattern):
    """Each depth's stack is one schedule group: MoE or dense tails, shared output weight."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        model = HybridModel(
            config=_mtp_overlap_config(num_depths),
            vocab_size=128,
            max_sequence_length=16,
            hybrid_layer_pattern="[*E]" + f"/{mtp_pattern}" * num_depths,
            share_embeddings_and_output_weights=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        _assert_mtp_overlap_matches_eager(model, num_depths)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("num_depths", [2, 3])
@pytest.mark.parametrize("mtp_pattern", ["*E", "E"])
def test_hybrid_repeated_mtp_overlap_matches_eager_outputs_and_gradients(num_depths, mtp_pattern):
    """One shared MTP layer gets a schedule group per depth and accumulates every depth's
    gradients, as MultiTokenPredictionBlock.forward does when it reuses the layer."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        model = HybridModel(
            config=_mtp_overlap_config(num_depths, mtp_use_repeated_layer=True),
            vocab_size=128,
            max_sequence_length=16,
            hybrid_layer_pattern="[*E]" + f"/{mtp_pattern}" * num_depths,
            share_embeddings_and_output_weights=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        assert len(model.mtp.layers) == 1
        _assert_mtp_overlap_matches_eager(model, num_depths)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("repeated", [False, True], ids=["per-depth", "repeated"])
def test_hybrid_mtp_overlap_padded_router_aux_loss_matches_eager(monkeypatch, repeated):
    """Each depth routes with its own shifted padding mask, which the router's
    padding-aware aux loss turns into router gradients."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    # Direct backward initializes a scalar aux-loss scale outside the training loop.
    monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        model = HybridModel(
            config=_mtp_overlap_config(
                2,
                mtp_use_repeated_layer=repeated,
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=1.0,
            ),
            vocab_size=128,
            max_sequence_length=16,
            hybrid_layer_pattern="[*E]/*E/*E",
            share_embeddings_and_output_weights=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        _assert_mtp_overlap_matches_eager(model, 2)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("repeated", [False, True], ids=["per-depth", "repeated"])
def test_hybrid_mtp_overlap_detach_heads_trains_only_mtp_layers(repeated):
    """The schedule bypasses MultiTokenPredictionBlock.forward, so it detaches the heads itself."""
    if Utils.world_size < 2:
        pytest.skip("Expert-parallel overlap requires at least two ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        model = HybridModel(
            config=_mtp_overlap_config(2, mtp_detach_heads=True, mtp_use_repeated_layer=repeated),
            vocab_size=128,
            max_sequence_length=16,
            hybrid_layer_pattern="[*E]/*E/*E",
            share_embeddings_and_output_weights=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        _assert_mtp_overlap_matches_eager(model, num_depths=2)

        # A zero output gradient leaves only the MTP loss, which MTPLossAutoScaler adds in
        # backward. With the heads detached it must reach the MTP layers and nothing else.
        model.zero_grad(set_to_none=True)
        plan = model.build_schedule_plan(**_mtp_batches(num_batches=1)[0])
        output = TransformerModelChunkSchedulePlan.run(plan, None)
        TransformerModelChunkSchedulePlan.run(None, plan, b_grad=torch.zeros_like(output))
        torch.cuda.synchronize()
        mtp_grads, leaked = [], []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            if name.startswith("mtp."):
                mtp_grads.append(param.grad.abs().sum().item())
            elif param.grad.count_nonzero().item():
                leaked.append(name)
        assert not leaked, f"MTP loss reached non-MTP parameters: {leaked}"
        assert mtp_grads and any(total > 0 for total in mtp_grads)
    finally:
        Utils.destroy_model_parallel()
