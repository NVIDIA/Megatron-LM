# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Independent dense arithmetic oracle for the complete multistream/MoE topology.

Reference: SandAI-org/MAGI-2-preview, f68a0f9bbccbea56e0177a9bd912abc3b18ffe61.
The oracle uses explicit per-head expert evaluation and dense sink attention;
it does not call production routing, grouped GEMM, norms, rotary, mHC or layer code.
"""

import math
import unittest

import torch
import torch.nn.functional as F

from megatron.core.models.dit.batch import DiTBatch
from megatron.core.models.dit.magi2_preview_spec import (
    build_magi2_preview_model,
    get_magi2_preview_config,
)
from megatron.core.models.dit.multi_head_moe import MultiHeadLatentMoE
from megatron.core.transformer.transformer_config import TransformerConfig


def preview_runtime(*, bf16=False, implementation="local"):
    """Keep every architectural feature at a bounded five-layer width."""
    return TransformerConfig(
        num_layers=5,
        hidden_size=48,
        num_attention_heads=3,
        num_query_groups=3,
        kv_channels=16,
        ffn_hidden_size=32,
        num_moe_experts=3,
        moe_router_topk=2,
        moe_ffn_hidden_size=8,
        moe_router_load_balancing_type="none",
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        hidden_dropout=0,
        attention_dropout=0,
        transformer_impl=implementation,
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        gradient_accumulation_fusion=False,
        cuda_graph_impl="none",
    )


def preview_extras():
    """Grouped edge layers, one independently routed middle layer, and four mHC streams."""
    return get_magi2_preview_config(
        in_channels=4,
        audio_in_channels=3,
        text_dim=8,
        modality_layers=(0, 1, 3, 4),
        moe_layers=(2,),
        num_experts=3,
        top_k=2,
        expert_intermediate_size=8,
        shared_expert_intermediate_size=8,
        modality_expert_intermediate_size=8,
    )


def preview_batch(c, *, device="cpu"):
    """Two variable-length packed documents covering video, audio and text rows."""
    coordinates = (
        [[0, 0, w, 1, 1, 3, 1, 1, 3] for w in range(3)]
        + [[0, 0, 0, 1, 1, 1, 1, 1, 1], [-1, 0, 0, 1, 1, 1, 1, 1, 1]]
        + [[0, 0, w, 1, 1, 2, 1, 1, 2] for w in range(2)]
        + [[0, 0, 0, 1, 1, 1, 1, 1, 1], [-1, 0, 0, 1, 1, 1, 1, 1, 1], [-2, 0, 0, 1, 1, 1, 1, 1, 1]]
    )
    return DiTBatch(
        hidden_states=torch.randn(5, c.video_patch_dim, device=device),
        audio_hidden_states=torch.randn(2, c.audio_in_channels, device=device),
        encoder_hidden_states=torch.randn(3, c.text_dim, device=device),
        timestep=torch.zeros(1, device=device),
        timestep_indices=torch.zeros(10, dtype=torch.long, device=device),
        token_tags=torch.tensor([0, 0, 0, 1, 2, 0, 0, 1, 2, 2], dtype=torch.long, device=device),
        position_ids=torch.tensor(coordinates, dtype=torch.float32, device=device),
        video_indices=torch.tensor([0, 1, 2, 5, 6], dtype=torch.long, device=device),
        audio_indices=torch.tensor([3, 7], dtype=torch.long, device=device),
        text_indices=torch.tensor([4, 8, 9], dtype=torch.long, device=device),
        cu_seqlens=torch.tensor([0, 5, 10], dtype=torch.int32, device=device),
        max_seqlen=5,
        cu_seqlens_text=torch.tensor([0, 1, 3], dtype=torch.int32, device=device),
        max_seqlen_text=2,
        video_target=torch.zeros(5, c.video_patch_dim, device=device),
        audio_target=torch.zeros(2, c.audio_in_channels, device=device),
        video_loss_mask=torch.ones(5, dtype=torch.bool, device=device),
        token_counts=((1, 3, 1), (2, 2, 1)),
        video_grid_shapes=((1, 1, 3), (1, 1, 2)),
        global_token_indices=torch.arange(10, device=device),
    )


def reference_parameter_name(name):
    """Map native projection units to the independent source checkpoint names."""
    for child, source in (
        ("gate_proj.weight", "W_gate"),
        ("up_proj.weight", "W_up"),
        ("down_proj.weight", "W_down"),
    ):
        if name == child or name.endswith(".moe_mlp." + child):
            return name[: -len(child)] + source
    return name


def naive_moe(x, w, prefix, heads, experts, topk, scale):
    """Head-local router and explicit experts, preserving reference cast boundaries."""
    width = x.shape[-1] // heads
    outputs = []
    inputs_fp32 = x.float()
    for head in range(heads):
        z = inputs_fp32[:, head * width : (head + 1) * width]
        start = head * experts
        router = w[prefix + "gate"][start : start + experts].float()
        scores = (z.float() @ router.T).sigmoid()
        bias = w[prefix + "router.expert_bias"][start : start + experts]
        selected = (scores + bias).topk(topk, -1).indices
        probability = scores.gather(-1, selected)
        probability = F.normalize(probability, p=1, dim=-1, eps=1e-12) * scale
        result = torch.zeros_like(z, dtype=x.dtype)
        for expert in range(experts):
            rows, slots = torch.where(selected == expert)
            inputs = z[rows].float()
            gate = (inputs @ w[prefix + "W_gate"][start + expert].float()).clamp(max=7)
            up = (inputs @ w[prefix + "W_up"][start + expert].float()).clamp(-7, 7)
            active = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(x.dtype)
            value = active.float() @ w[prefix + "W_down"][start + expert].float()
            value = (value * probability[rows, slots, None]).to(x.dtype)
            result = result.index_add(0, rows, value)
        outputs.append(result)
    return torch.cat(outputs, -1)


def naive_preview(w, batch, runtime, c):
    """Full independent model including adapters, time injection, sinks and mHC."""
    tags = batch.token_tags

    def linear(x, prefix, groups=1):
        matrices = w[prefix + ".weight"].chunk(groups)
        bias = w.get(prefix + ".bias")
        if groups == 1:
            return F.linear(x.to(matrices[0].dtype), matrices[0], bias).to(x.dtype)
        result = x.new_zeros((x.shape[0], matrices[0].shape[0]))
        for tag, matrix in enumerate(matrices):
            rows = torch.where(tags == tag)[0]
            result = result.index_copy(
                0, rows, F.linear(x[rows].to(matrix.dtype), matrix).to(x.dtype)
            )
        return result

    def norm(x, prefix, groups=1):
        weights = w[prefix + ".weight"].view(groups, -1)
        scale = weights[tags] if groups > 1 else weights[0].expand(x.shape[0], -1)
        if x.ndim == 3:
            scale = scale[:, None]
        return (
            x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * (scale + 1)
        ).to(x.dtype)

    def activation(x):
        gate, up = x.float()[..., 0::2].clamp(max=7), x.float()[..., 1::2].clamp(-7, 7)
        return (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(x.dtype)

    coords = batch.position_ids.float()
    bands = 1 / (
        10000
        ** (
            torch.arange(runtime.kv_channels // 8, device=tags.device).float()
            / (runtime.kv_channels // 8)
        )
    )
    angles = []
    for axis in range(3):
        size, reference = coords[:, axis + 3], coords[:, axis + 6]
        scale = torch.where((size == 1) & (reference == 1), 1, (reference - 1) / (size - 1))
        center = 0 if axis == 0 else (size - 1) / 2
        angles.append(((coords[:, axis] - center) * scale)[:, None] * bands)
    angles = torch.cat(angles, -1)
    sine, cosine = angles.sin().repeat(1, 2)[:, None], angles.cos().repeat(1, 2)[:, None]

    def rotate(x):
        count = angles.shape[-1]
        left, right = x[..., :count], x[..., count : 2 * count]
        rotated = x[..., : 2 * count] * cosine + torch.cat((-right, left), -1) * sine
        return torch.cat((rotated, x[..., 2 * count :]), -1)

    hidden = batch.hidden_states.new_zeros(
        (len(tags), c.num_streams * runtime.hidden_size), dtype=torch.float32
    )
    for indices, inputs, name in (
        (batch.video_indices, batch.hidden_states, "video"),
        (batch.audio_indices, batch.audio_hidden_states, "audio"),
        (batch.text_indices, batch.encoder_hidden_states, "text"),
    ):
        hidden = hidden.index_copy(
            0, indices, linear(inputs.float(), "pre_adapter." + name + "_embedder")
        )
    half = c.time_channel_dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half, device=tags.device).float() / half)
    phase = batch.per_token_timesteps.float()[:, None] * 1000 * freq
    hidden = torch.cat((phase.cos(), phase.sin(), hidden[:, c.time_channel_dim :]), -1).to(
        runtime.params_dtype
    )

    for index in range(runtime.num_layers):
        prefix = f"block.layers.{index}."
        groups = 3 if index in c.modality_layers else 1
        streams = hidden.reshape(-1, c.num_streams, runtime.hidden_size)
        for branch in ("attn", "mlp"):
            coefficients = (
                norm(streams.flatten(1).float(), prefix + "mhc_norm", groups)
                @ w[prefix + "mhc_phi_fused_" + branch]
            )
            n = c.num_streams
            pre, post, residual = coefficients.split((n, n, n * n), -1)

            def affine(value, kind):
                return (
                    w[prefix + "mhc_alpha_" + kind + "_" + branch]
                    * (1 / math.sqrt(n * runtime.hidden_size))
                    * value
                    + w[prefix + "mhc_bias_" + kind + "_" + branch]
                )

            pre = affine(pre, "pre").sigmoid().to(streams.dtype)
            post = (2 * affine(post, "post").sigmoid()).to(streams.dtype)
            matrix = affine(residual.reshape(-1, n, n), "res")
            matrix = (matrix - matrix.amax((-2, -1), keepdim=True)).exp()
            for _ in range(c.sinkhorn_iterations):
                matrix = matrix / (matrix.sum(-2, keepdim=True) + c.sinkhorn_epsilon)
                matrix = matrix / (matrix.sum(-1, keepdim=True) + c.sinkhorn_epsilon)
            x = (pre[..., None] * streams).sum(1)
            if branch == "attn":
                p = prefix + "attention."
                x_norm = norm(x, p + "pre_norm", groups)
                gate = linear(x_norm, p + "linear_g", groups).sigmoid()
                q, k, v = linear(x_norm, p + "linear_qkv", groups).chunk(3, -1)
                q = norm(
                    q.reshape(-1, runtime.num_attention_heads, runtime.kv_channels).float(),
                    p + "q_norm",
                    groups,
                )
                k = norm(k.reshape_as(q).float(), p + "k_norm", groups)
                q, k = rotate(q).to(x.dtype), rotate(k).to(x.dtype)
                v = v.reshape_as(q)
                pieces = []
                boundaries = batch.cu_seqlens.tolist()
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    scores = torch.einsum(
                        "qhd,khd->hqk", q[start:end].float(), k[start:end].float()
                    ) / math.sqrt(runtime.kv_channels)
                    sink = w[p + "core_attention.softmax_offset"][:, None, None].expand(
                        -1, end - start, 1
                    )
                    prob = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
                    pieces.append(
                        torch.einsum("hqk,khd->qhd", prob, v[start:end].float()).to(x.dtype)
                    )
                output = (torch.cat(pieces) * gate[..., None]).flatten(1)
                output = linear(output, p + "linear_proj", groups)
            else:
                p = prefix + "mlp."
                normalized = norm(x, p + "pre_norm", 3 if index in c.moe_layers else groups)
                if index in c.moe_layers:
                    latent = linear(normalized, p + "split_linear")
                    routed = naive_moe(
                        latent,
                        w,
                        p + "moe_mlp.",
                        c.moe_num_heads,
                        c.num_experts,
                        c.top_k,
                        c.route_scale,
                    )
                    routed = linear(routed, p + "merge_linear")
                    shared = linear(
                        activation(linear(normalized, p + "shared_expert_fc1")),
                        p + "shared_expert_fc2",
                    )
                    modal = linear(
                        activation(
                            linear(normalized, p + "modality_specific_shared_expert_fc1", 3)
                        ),
                        p + "modality_specific_shared_expert_fc2",
                        3,
                    )
                    output = routed + (shared + modal)
                else:
                    output = linear(
                        activation(linear(normalized, p + "up_gate_proj", groups)),
                        p + "down_proj",
                        groups,
                    )
            streams = (matrix.to(streams.dtype) @ streams) + post[..., None] * output[:, None]
        hidden = streams.flatten(1)
    results = []
    for indices, name in ((batch.video_indices, "video"), (batch.audio_indices, "audio")):
        value = norm(hidden[indices].float(), "post_adapter.final_norm_" + name)
        results.append(linear(value, "post_adapter.final_linear_" + name))
    return tuple(results)


class TestPreviewArithmetic(unittest.TestCase):
    """Forward and parameter-gradient coverage independent of production operators."""

    def test_cpu_initialization_precision_seed_and_meta(self):
        """CPU BF16 experts follow FP32 Gaussian initialization without changing other dtypes."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(197)
                module = MultiHeadLatentMoE(256, 2, 16, 2, 256, dtype)
                torch.manual_seed(197)
                repeated = MultiHeadLatentMoE(256, 2, 16, 2, 256, dtype)
                for name, parameter in module.named_parameters():
                    self.assertEqual(parameter.dtype, torch.float32 if name == "gate" else dtype)
                    self.assertTrue(torch.isfinite(parameter).all().item(), name)
                    torch.testing.assert_close(
                        parameter, dict(repeated.named_parameters())[name], rtol=0, atol=0
                    )
                torch.manual_seed(197)
                for name, parameter in module.named_parameters():
                    reference = torch.empty(parameter.shape, dtype=torch.float32).normal_(std=0.02)
                    torch.testing.assert_close(
                        parameter, reference.to(parameter.dtype), rtol=0, atol=0, msg=name
                    )
                    if name != "gate":
                        self.assertLess(abs(parameter.float().mean().item()), 0.0001)
                        self.assertLess(abs(parameter.float().std().item() - 0.02), 0.0002)
                self.assertTrue(module.gate.keep_in_fp32)
        with torch.device("meta"):
            meta_module = MultiHeadLatentMoE(32, 2, 4, 2, 16, torch.bfloat16)
        self.assertTrue(all(parameter.is_meta for parameter in meta_module.parameters()))
        self.assertEqual(meta_module.gate.dtype, torch.float32)
        self.assertEqual(meta_module.gate_proj.weight.dtype, torch.bfloat16)

    def test_module_dtype_conversion_preserves_expert_arithmetic(self):
        """Conversion uses the current projection dtype, including the activation cast."""
        torch.manual_seed(71)
        module = MultiHeadLatentMoE(32, 2, 4, 2, 16, torch.bfloat16)
        for dtype in (torch.float32, torch.bfloat16):
            module.to(dtype=dtype)
            self.assertEqual(module.expert_dtype, dtype)
            module.to(device="cpu")
            self.assertEqual(module.expert_dtype, dtype)
            hidden = torch.randn(13, 32, dtype=dtype, requires_grad=True)
            reference_input = hidden.detach().clone().requires_grad_(True)
            weights = {
                reference_parameter_name(name): value.detach().clone().requires_grad_(True)
                for name, value in module.named_parameters()
            }
            weights.update({name: value.detach().clone() for name, value in module.named_buffers()})
            actual = module(hidden)
            expected = naive_moe(reference_input, weights, "", 2, 4, 2, 4.9)
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=2e-5)
            cotangent = torch.randn_like(actual)
            module.zero_grad(set_to_none=True)
            actual.backward(cotangent)
            expected.backward(cotangent)
            torch.testing.assert_close(hidden.grad, reference_input.grad, rtol=0.025, atol=2e-5)
            for name, parameter in module.named_parameters():
                torch.testing.assert_close(
                    parameter.grad,
                    weights[reference_parameter_name(name)].grad,
                    rtol=0.025,
                    atol=2e-5,
                    msg=name,
                )

    def test_complete_model_matches_independent_arithmetic(self):
        torch.manual_seed(341)
        runtime, config = preview_runtime(), preview_extras()
        model = build_magi2_preview_model(runtime, config)
        batch = preview_batch(config)
        batch.per_token_timesteps = torch.linspace(0.1, 0.9, len(batch.token_tags))
        oracle = {
            reference_parameter_name(name): value.detach().clone().requires_grad_(True)
            for name, value in model.named_parameters()
        }
        oracle.update({name: value.detach().clone() for name, value in model.named_buffers()})
        actual = model(batch)
        expected = naive_preview(oracle, batch, runtime, config)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-6)
        weights = [torch.randn_like(value) for value in actual]
        sum((value * weight).sum() for value, weight in zip(actual, weights)).backward()
        sum((value * weight).sum() for value, weight in zip(expected, weights)).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(
                parameter.grad,
                oracle[reference_parameter_name(name)].grad,
                rtol=3e-4,
                atol=3e-5,
                msg=name,
            )

    def _check_routed_experts(self, device, dtype):
        # The independent reference promises FP32 GEMMs, not TF32-rounded operands.
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(59)
        module = MultiHeadLatentMoE(32, 2, 4, 2, 16, dtype).to(device)
        with torch.no_grad():
            module.router.expert_bias.copy_(torch.linspace(-0.1, 0.1, 8, device=device))
        hidden = torch.randn(13, 32, device=device, dtype=dtype, requires_grad=True)
        reference_input = hidden.detach().clone().requires_grad_(True)
        weights = {
            reference_parameter_name(name): value.detach().clone().requires_grad_(True)
            for name, value in module.named_parameters()
        }
        weights.update({name: value.detach().clone() for name, value in module.named_buffers()})
        actual = module(hidden)
        expected = naive_moe(reference_input, weights, "", 2, 4, 2, 4.9)
        torch.testing.assert_close(
            actual, expected, rtol=0.01 if dtype == torch.bfloat16 else 1e-5, atol=2e-5
        )
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        tolerance = 0.025 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(hidden.grad, reference_input.grad, rtol=tolerance, atol=2e-5)
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(
                parameter.grad,
                weights[reference_parameter_name(name)].grad,
                rtol=tolerance,
                atol=2e-5,
                msg=name,
            )
        self.assertGreater(module.gate.grad.abs().sum().item(), 0)

    def test_independent_expert_routing_and_gradients(self):
        self._check_routed_experts("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA grouped GEMM validation")
    def test_cuda_grouped_expert_routing_and_gradients(self):
        self._check_routed_experts("cuda", torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
