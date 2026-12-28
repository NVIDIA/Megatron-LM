# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Small real-builder Mini comparisons against native Transformers and Core recomputation."""

import copy
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers", minversion="5.24")

from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.router_replay import RouterReplayAction
from tests.unit_tests.test_utilities import Utils

_TF32_ERRORS: list[tuple[float, str]] = []

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Needs CUDA and Transformer Engine"
)


def tiny_config(core_end=6, passes=3):
    text = dict(
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        vocab_size=128,
        unpadded_vocab_size=128,
        d_rel=8,
        rel_extent=16,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        q_bias=False,
        o_bias=False,
        use_value_norm_no_gamma=True,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        layer_types=["hybrid_sliding" if i in [0, 1, 3, 4, 6, 7] else "hybrid" for i in range(8)],
        sconv_kernel_size=2,
        final_logit_softcapping=30.0,
        sliding_window_size=8,
        n_layers_per_attn_res_block=2,
        attn_res_normalize_values=True,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        intermediate_size=32,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=1.0,
        use_gate_bias=True,
        pad_token_id=None,
        eos_token_id=None,
        dtype='float32',
        loop_config=dict(
            core_start=2, core_end=core_end, num_passes=passes, gate_rank=8, is_varloop=False
        ),
    )
    vision = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        native_patch_size=4,
        patch_size=4,
        text_hidden_size=64,
        temporal_patch_size=2,
        adapter_merge_size=2,
        spatial_merge_size=2,
        projection_hidden_dim=64,
        posemb_grid_size=4,
        mlp_ratio=2.0,
    )
    return Inkling2LoopConfig.from_dict(
        dict(
            text_config=text,
            vision_config=vision,
            architectures=['Inkling2LoopForConditionalGeneration'],
        )
    )


def build_random(core_end=6, passes=3):
    torch.manual_seed(1234)
    bridge = AutoBridge.from_hf_config(tiny_config(core_end, passes))
    config = bridge.get_model_config()
    config.seq_length = 16
    config.transformer.gradient_accumulation_fusion = False
    model = bridge.get_model(
        config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
    )[0]
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.normal_(0, 0.08)
            if parameter.ndim == 1 and name.endswith("weight") and "norm" in name:
                parameter.add_(1.0)
    return bridge, config, model


def export(bridge, model):
    return {
        name: value.detach().cpu().clone().contiguous()
        for name, value in bridge.export_hf_weights([model], cpu=True, show_progress=False)
    }


def input_ids():
    return torch.tensor(
        [[1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]], device="cuda"
    )


def loss(logits, ids):
    return torch.nn.functional.cross_entropy(
        logits[:, 1:-1].reshape(-1, 128), ((ids[:, 1:-1] + 1) % 128).reshape(-1)
    )


@pytest.fixture(autouse=True)
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(1234)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    _TF32_ERRORS.clear()
    yield
    if _TF32_ERRORS:
        print("TF32_MAX_RELATIVE_ERRORS", sorted(_TF32_ERRORS, reverse=True)[:5])
    torch.backends.cuda.matmul.allow_tf32 = old_tf32
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("core_end,passes", [(6, 3), (8, 3), (6, 1)])
def test_native_logits_gradients_and_checkpoint_round_trip(
    tmp_path, tmp_path_dist_ckpt, core_end, passes
):
    bridge, config, model = build_random(core_end, passes)
    source = tmp_path / "source"
    source.mkdir()
    tiny_config(core_end, passes).save_pretrained(source)
    weights = export(bridge, model)
    save_file(weights, source / "model.safetensors")
    # Compare against the native HF implementation, independent of Hub CUDA binaries.
    native, info = Inkling2LoopForConditionalGeneration.from_pretrained(
        source, dtype=torch.float32, output_loading_info=True, use_kernels=False
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    native = native.cuda().train()
    ids = input_ids()
    actual = model(input_ids=ids)
    expected = native(input_ids=ids, use_cache=False).logits
    assert_execution_close(actual, expected, atol=2e-5, rtol=2e-4, name="logits")
    loss(actual, ids).backward()
    loss(expected, ids).backward()
    # Native save converts gradients independently back to release tensor layouts.
    with torch.no_grad():
        for parameter in native.parameters():
            parameter.copy_(
                parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            )
        for parameter in model.parameters():
            parameter.copy_(
                parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            )
    # Transformers writes weights on rank zero, so every rank must read a shared path.
    gradients = tmp_path_dist_ckpt / f"mini_gradients_{core_end}_{passes}"
    native.save_pretrained(gradients, is_main_process=torch.distributed.get_rank() == 0)
    torch.distributed.barrier()
    reference_grads = load_file(gradients / "model.safetensors")
    actual_grads = export(bridge, model)
    assert actual_grads.keys() == reference_grads.keys()
    for name, value in actual_grads.items():
        if not name.endswith(".mlp.gate.bias"):
            assert_execution_close(value, reference_grads[name], atol=5e-5, rtol=5e-3, name=name)
    loaded = AutoBridge.from_hf_pretrained(source)
    restored = loaded.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[0]
    roundtrip = export(loaded, restored)
    assert weights.keys() == roundtrip.keys()
    for name in weights:
        assert weights[name].dtype == roundtrip[name].dtype
        torch.testing.assert_close(weights[name], roundtrip[name], atol=0, rtol=0, msg=name)
    # One full checkpoint round trip suffices: the layout is shared by all pass counts.
    if core_end == 6 and passes == 3:
        loaded.save_megatron_model([restored], tmp_path_dist_ckpt / "mini_mlm")
        restored = loaded.load_megatron_model(
            tmp_path_dist_ckpt / "mini_mlm", wrap_with_ddp=False, mixed_precision_wrapper=None
        )[0]
        for name, value in export(loaded, restored).items():
            torch.testing.assert_close(value, weights[name], atol=0, rtol=0, msg=name)


def replay_run(bridge, config, state, mode, distribute=False, freeze=False):
    config = copy.deepcopy(config)
    transformer = config.transformer
    transformer.moe_enable_routing_replay = True
    if mode == "selective":
        transformer.recompute_granularity = "selective"
        transformer.recompute_modules = ["moe"]
    elif mode != "none":
        transformer.recompute_granularity = "full"
        transformer.recompute_method = mode
        transformer.recompute_num_layers = 3 if mode == "uniform" else 16
        transformer.distribute_saved_activations = distribute
    model = bridge.get_model(
        config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
    )[0]
    model.load_state_dict(state)
    if freeze:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("controllers" in name)
    routers = [layer.mlp.router.router_replay for layer in model.decoder.layers[1::2]]
    outputs = []
    ids = input_ids()
    for microbatch in range(2):
        for block, router in enumerate(routers):
            runs = (
                transformer.inkling2_loop_num_passes
                if 2 <= block < transformer.inkling2_loop_core_end
                else 1
            )
            indices = (
                torch.arange(16, device="cuda")[None, :, None]
                + torch.arange(runs, device="cuda")[:, None, None]
                + block
                + microbatch
            ) % 2 * 2 + torch.arange(2, device="cuda")
            router.set_target_indices(indices)
            router.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        outputs.append(model(input_ids=ids + microbatch))
    for router in routers:
        router.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
    sum(loss(output, ids) for output in outputs).backward()
    assert all(
        not router.replay_backward_list and router.call_topk_idx is None for router in routers
    )
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return [output.detach() for output in outputs], gradients


@pytest.mark.parametrize(
    "mode,distribute,freeze",
    [
        ("uniform", False, False),
        ("uniform", True, False),
        ("block", True, False),
        ("selective", False, False),
        ("uniform", True, True),
        ("selective", False, True),
    ],
)
def test_replay_recomputation_preserves_outputs_and_all_gradients(mode, distribute, freeze):
    bridge, config, model = build_random()
    state = copy.deepcopy(model.state_dict())
    expected = replay_run(bridge, config, state, "none", freeze=freeze)
    actual = replay_run(bridge, config, state, mode, distribute, freeze)
    assert actual[1].keys() == expected[1].keys()
    for actual_output, expected_output in zip(actual[0], expected[0]):
        assert_execution_close(actual_output, expected_output, atol=1e-6, rtol=1e-6, name="replay")
    for name in actual[1]:
        assert_execution_close(actual[1][name], expected[1][name], atol=2e-6, rtol=2e-5, name=name)


def test_single_pass_matches_ordinary_stack_and_supports_overlapping_ddp():
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig

    bridge, config, model = build_random(passes=1)
    ordinary_config = copy.deepcopy(config)
    for name, value in (("core_start", 0), ("core_end", 0), ("num_passes", 1), ("gate_rank", 0)):
        setattr(ordinary_config.transformer, "inkling2_loop_" + name, value)
    ordinary = bridge.get_model(
        ordinary_config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
    )[0]
    common = {
        name: value
        for name, value in model.state_dict().items()
        if "controllers" not in name and "loop_queries" not in name
    }
    ordinary.load_state_dict(common)
    ids = input_ids()
    actual, expected = model(input_ids=ids), ordinary(input_ids=ids)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    loss(actual, ids).backward()
    loss(expected, ids).backward()
    for name, parameter in ordinary.named_parameters():
        if parameter.grad is not None:
            # Allow small FP32 backward rounding differences between separate model executions.
            torch.testing.assert_close(
                dict(model.named_parameters())[name].grad,
                parameter.grad,
                atol=1e-7,
                rtol=0,
                msg=name,
            )
    model.zero_grad(set_to_none=True)
    model.vision.requires_grad_(False)  # This test supplies text only.
    wrapped = DistributedDataParallel(
        config.transformer,
        DistributedDataParallelConfig(overlap_grad_reduce=True),
        model,
        pg_collection=model.pg_collection,
    )
    for _ in range(2):
        wrapped.zero_grad_buffer()
        loss(wrapped(input_ids=ids), ids).backward()
        wrapped.finish_grad_sync()


def test_bf16_builder_and_plain_export_keep_loop_fp32_parameters(tmp_path, tmp_path_dist_ckpt):
    bridge, _, model = build_random()
    with torch.no_grad():
        for index, layer in enumerate(model.decoder.layers[1::2]):
            # Separate expert choices from BF16 rounding while retaining sigmoid weights.
            layer.mlp.router.expert_bias.copy_(
                torch.tensor([2.0, 1.0, 0.0, -1.0], device="cuda").roll(index)
            )
    original = export(bridge, model)
    weights = {
        name: value.detach().cpu().clone().contiguous()
        for name, value in bridge.export_hf_weights(
            [model], cpu=True, show_progress=False, weight_dtype=torch.bfloat16
        )
    }
    loop_fp32 = [
        name
        for name in weights
        if "middle_cycle_cross_pass" in name or name.endswith((".gain_weight", ".forget_weight"))
    ]
    assert len(loop_fp32) == 34
    for name in loop_fp32:
        assert weights[name].dtype == torch.float32
        torch.testing.assert_close(weights[name], original[name], rtol=0, atol=0)
    source = tmp_path / "bf16"
    source.mkdir()
    config = tiny_config()
    config.text_config.dtype = torch.bfloat16
    config.save_pretrained(source)
    save_file(weights, source / "model.safetensors")
    loaded = AutoBridge.from_hf_pretrained(source)
    config = loaded.get_model_config()
    config.transformer.gradient_accumulation_fusion = False
    model = loaded.get_model(config, wrap_with_ddp=False)[0]
    actual = export(loaded, model)
    for name in weights:
        assert actual[name].dtype == weights[name].dtype, name
        torch.testing.assert_close(actual[name], weights[name], rtol=0, atol=0, msg=name)
    ids = input_ids()
    native = (
        Inkling2LoopForConditionalGeneration.from_pretrained(
            source, dtype=torch.bfloat16, use_kernels=False
        )
        .cuda()
        .train()
    )
    reference = (
        Inkling2LoopForConditionalGeneration.from_pretrained(
            source, dtype=torch.float32, use_kernels=False
        )
        .cuda()
        .train()
    )
    value = model(input_ids=ids)
    native_value = native(input_ids=ids, use_cache=False).logits
    reference_value = reference(input_ids=ids, use_cache=False).logits
    # Both BF16 paths use the same quantized weights and an independent FP32 reference.
    assert relative_error(value, reference_value) < 0.02
    assert relative_error(native_value, reference_value) < 0.02
    assert (
        relative_error(value, reference_value)
        <= 2 * relative_error(native_value, reference_value) + 1e-7
    )
    for output in (value, native_value, reference_value):
        loss(output, ids).backward()
    for name, parameter in model.named_parameters():
        if "controllers" in name or "loop_queries" in name:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    with torch.no_grad():
        for network in (model, native, reference):
            for parameter in network.parameters():
                parameter.copy_(
                    parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                )
    gradients = tmp_path_dist_ckpt / "mini_bf16_gradients"
    is_main_process = torch.distributed.get_rank() == 0
    native.save_pretrained(gradients / "native", is_main_process=is_main_process)
    reference.save_pretrained(gradients / "reference", is_main_process=is_main_process)
    torch.distributed.barrier()
    actual_grads = export(loaded, model)
    native_grads = load_file(gradients / "native" / "model.safetensors")
    reference_grads = load_file(gradients / "reference" / "model.safetensors")
    actual_flat, native_flat, reference_flat = [], [], []
    gradient_errors = []
    assert actual_grads.keys() == native_grads.keys() == reference_grads.keys()
    for name, gradient in actual_grads.items():
        if name.endswith(".mlp.gate.bias"):
            continue  # Persistent routing buffer, not a trainable parameter.
        expected = reference_grads[name]
        gradient_errors.append(
            (relative_error(gradient, expected), relative_error(native_grads[name], expected), name)
        )
        actual_flat.append(gradient.float().flatten())
        native_flat.append(native_grads[name].float().flatten())
        reference_flat.append(expected.float().flatten())
    reference_flat = torch.cat(reference_flat)
    error = relative_error(torch.cat(actual_flat), reference_flat)
    native_error = relative_error(torch.cat(native_flat), reference_flat)
    print("BF16_GRADIENT_ERRORS", sorted(gradient_errors, reverse=True)[:5], error, native_error)
    # Individual dynamic-convolution gradients amplify BF16 rounding in both native and MLM.
    # Bound every tensor and also require a much tighter whole-model error below.
    for actual_error, reference_error, name in gradient_errors:
        assert actual_error < 0.1 and reference_error < 0.1, name
    assert error < 0.03 and native_error < 0.03
    assert error <= 2 * native_error + 1e-7


def relative_error(actual, expected):
    return (
        (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)
    ).item()


def assert_execution_close(actual, expected, *, atol, rtol, name):
    # TE FP32 GEMMs use TF32 independently of torch.backends.cuda.matmul.allow_tf32.
    # The override must be set before CUDA initialization, not in a test fixture.
    if os.environ.get("NVIDIA_TF32_OVERRIDE") == "0":
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=name)
    elif torch.count_nonzero(expected) == 0:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=name)
    else:
        error = relative_error(actual, expected)
        _TF32_ERRORS.append((error, name))
        assert error < 0.01, (name, error)
