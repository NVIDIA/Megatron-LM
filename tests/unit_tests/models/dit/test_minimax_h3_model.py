# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Independent H3 arithmetic checks, runnable with unittest on CPU.

Reference architecture/formulas:
The reference below uses ordinary PyTorch operations and never calls H3 model
helpers, Megatron attention, or TE. Production TE parity is a separate GPU test.
"""

import copy
import math
import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from megatron.core.models.dit.batch import DiTBatch
from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model, get_minimax_h3_config
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig


def small_h3_config():
    """DiT-specific dimensions for the tiny arithmetic fixture."""
    return get_minimax_h3_config(
        num_refiner_layers=1,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 2, 2),
        text_dim=10,
        freq_dim=8,
        time_embed_hidden_dim=16,
        time_embed_dim=12,
        rope_dims=(2, 2, 2),
    )


def transformer_config(
    *,
    num_layers=2,
    hidden_size=24,
    num_attention_heads=3,
    kv_channels=12,
    ffn_hidden_size=32,
    layernorm_epsilon=1e-5,
    implementation="local",
    bf16=False,
    recompute=False,
    meta=False,
):
    """Own the tiny fixture's native dimensions, preserving unequal attention/residual widths."""
    return TransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        kv_channels=kv_channels,
        ffn_hidden_size=ffn_hidden_size,
        num_query_groups=num_attention_heads,
        hidden_dropout=0,
        attention_dropout=0,
        normalization="RMSNorm",
        layernorm_epsilon=layernorm_epsilon,
        transformer_impl=implementation,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
        use_cpu_initialization=implementation == "local",
        cuda_graph_impl="none",
        recompute_granularity="full" if recompute else None,
        recompute_method="uniform" if recompute else None,
        recompute_num_layers=1 if recompute else None,
        init_model_with_meta_device=meta,
        gradient_accumulation_fusion=False,
    )


def small_batch(c, *, device="cpu", requires_grad=False):
    def floats(*shape):
        return torch.randn(*shape, device=device, requires_grad=requires_grad)

    def indices(values, dtype=torch.long):
        return torch.tensor(values, dtype=dtype, device=device)

    return DiTBatch(
        hidden_states=floats(5, c.video_patch_dim),
        audio_hidden_states=floats(3, c.audio_in_channels),
        encoder_hidden_states=floats(5, c.text_dim),
        timestep=torch.tensor([0.37, 0.83, 0.999], device=device, requires_grad=requires_grad),
        timestep_indices=indices([2, 2, 2, 0, 0, 1, 1, 2, 2, 2, 0, 0, 1]),
        token_tags=indices([1, 1, 0, 0, 0, 2, 2, 1, 1, 1, 0, 0, 2]),
        position_ids=indices([[i % 4, i % 3, i % 2] for i in range(13)], torch.float32),
        video_indices=indices([2, 3, 4, 10, 11]),
        audio_indices=indices([5, 6, 12]),
        text_indices=indices([0, 1, 7, 8, 9]),
        cu_seqlens=indices([0, 7, 13], torch.int32),
        max_seqlen=7,
        cu_seqlens_text=indices([0, 2, 5], torch.int32),
        max_seqlen_text=3,
        video_target=torch.zeros(5, c.video_patch_dim, device=device),
        audio_target=torch.zeros(3, c.audio_in_channels, device=device),
        video_loss_mask=indices([False, True, True, True, True], torch.bool),
        token_counts=((2, 3, 2), (3, 2, 1)),
    )


def naive_forward(weights, batch, runtime, c):
    """Functional reference: explicit per-document softmax attention and source math."""

    def dense(x, prefix):
        return F.linear(
            x.to(weights[prefix + ".weight"].dtype),
            weights[prefix + ".weight"],
            weights.get(prefix + ".bias"),
        )

    def norm(x, prefix, eps):
        return F.rms_norm(x, (x.shape[-1],), weights[prefix + ".weight"], eps)

    axes = []
    for axis, width in enumerate(c.rope_dims):
        frequencies = width // 2
        inv_freq = c.rope_theta ** (
            -torch.arange(frequencies, device=batch.position_ids.device, dtype=torch.float32)
            / max(frequencies, 1)
        )
        axes.append(batch.position_ids[:, axis].float()[:, None] * inv_freq[None])
    angles = torch.cat(axes, -1)
    angles = torch.cat((angles, angles), -1)

    def rotary(x):
        width = angles.shape[-1]
        x_rotated = x[..., :width]
        x_rotated = torch.cat((-x_rotated[..., width // 2 :], x_rotated[..., : width // 2]), -1)
        first = x[..., :width] * angles.cos().to(x.dtype)[:, None]
        first = first + x_rotated * angles.sin().to(x.dtype)[:, None]
        return torch.cat((first, x[..., width:]), -1)

    def attention(x, prefix, bounds, use_rotary):
        q = norm(
            dense(x, prefix + ".to_q").reshape(
                -1, runtime.num_attention_heads, runtime.kv_channels
            ),
            prefix + ".norm_q",
            c.qk_norm_eps,
        )
        k = norm(
            dense(x, prefix + ".to_k").reshape(
                -1, runtime.num_attention_heads, runtime.kv_channels
            ),
            prefix + ".norm_k",
            c.qk_norm_eps,
        )
        v = dense(x, prefix + ".to_v").reshape(-1, runtime.num_attention_heads, runtime.kv_channels)
        if use_rotary:
            q, k = rotary(q), rotary(k)
        documents = []
        for start, stop in zip(bounds[:-1], bounds[1:]):
            q_doc, k_doc, v_doc = (t[start:stop].transpose(0, 1).float() for t in (q, k, v))
            scores = torch.matmul(q_doc, k_doc.transpose(-1, -2)) / math.sqrt(runtime.kv_channels)
            attended = torch.matmul(scores.softmax(dim=-1), v_doc).to(q.dtype)
            documents.append(attended.transpose(0, 1).reshape(stop - start, -1))
        return dense(torch.cat(documents, dim=0), prefix + ".to_out.0")

    def ffn(x, prefix):
        up_and_gate = dense(x, prefix + ".net.0.proj")
        up, gate = up_and_gate.chunk(2, -1)
        return dense(up * F.silu(gate), prefix + ".net.2")

    text = dense(batch.encoder_hidden_states, "context_embedder")
    for layer in range(c.num_refiner_layers):
        p = f"token_refiner.refiner_blocks.{layer}"
        text = text + attention(
            norm(text, p + ".norm1", runtime.layernorm_epsilon),
            p + ".attn",
            batch.cu_seqlens_text.tolist(),
            False,
        )
        text = text + ffn(norm(text, p + ".norm2", runtime.layernorm_epsilon), p + ".ff")
    text = norm(text, "token_refiner.final_norm", c.final_norm_eps)
    rows = torch.zeros(
        batch.position_ids.shape[0], runtime.hidden_size, device=text.device, dtype=text.dtype
    )
    rows = rows.index_copy(
        0, batch.video_indices, dense(batch.hidden_states, "proj_in").to(text.dtype)
    )
    rows = rows.index_copy(
        0, batch.audio_indices, dense(batch.audio_hidden_states, "audio_proj_in").to(text.dtype)
    )
    rows = rows.index_copy(0, batch.text_indices, text)
    time_angles = batch.timestep.float()[:, None] * torch.exp(
        -math.log(10000.0)
        * torch.arange(c.freq_dim // 2, device=text.device, dtype=torch.float32)
        / (c.freq_dim // 2)
    )
    time_features = torch.cat((time_angles.cos(), time_angles.sin()), -1)
    time_features = dense(
        F.silu(dense(time_features, "time_embedder.linear_1")), "time_embedder.linear_2"
    )
    selected = batch.timestep_indices * 3 + batch.token_tags
    for layer in range(runtime.num_layers):
        p = f"transformer_blocks.{layer}"
        modulation = dense(F.silu(time_features), p + ".adaln_proj.linear")
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.view(
            -1, 6 * runtime.hidden_size
        ).chunk(6, dim=-1)
        attn_input = (
            norm(rows, p + ".norm1", runtime.layernorm_epsilon) * (1 + scale_a[selected])
            + shift_a[selected]
        )
        rows = rows + gate_a[selected] * attention(
            attn_input, p + ".attn", batch.cu_seqlens.tolist(), True
        )
        ffn_input = (
            norm(rows, p + ".norm2", runtime.layernorm_epsilon) * (1 + scale_f[selected])
            + shift_f[selected]
        )
        rows = rows + gate_f[selected] * ffn(ffn_input, p + ".ff")
    shift, scale = dense(F.silu(time_features), "norm_out.linear").chunk(2, -1)
    rows = norm(rows, "norm_out.norm", c.final_norm_eps)
    rows = rows * (1 + scale[batch.timestep_indices]) + shift[batch.timestep_indices]
    return (
        dense(rows, "proj_out")[batch.video_indices],
        dense(rows, "audio_proj_out")[batch.audio_indices],
    )


class TestMiniMaxH3Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_native_forward_and_all_gradients_match_independent_reference(self):
        c = small_h3_config()
        model = build_minimax_h3_model(transformer_config(), c)
        actual_batch = small_batch(c, requires_grad=True)
        reference_batch = copy.deepcopy(actual_batch)
        weights = {
            name: value.detach().clone().requires_grad_()
            for name, value in model.named_parameters()
        }
        actual = model(actual_batch)
        expected = naive_forward(weights, reference_batch, model.config, c)
        upstream = [torch.randn_like(x) for x in actual]
        sum((x * grad).sum() for x, grad in zip(actual, upstream)).backward()
        sum((x * grad).sum() for x, grad in zip(expected, upstream)).backward()
        for output, reference in zip(actual, expected):
            torch.testing.assert_close(output, reference, atol=2e-6, rtol=2e-5)
        for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "timestep"):
            torch.testing.assert_close(
                getattr(actual_batch, name).grad,
                getattr(reference_batch, name).grad,
                atol=3e-6,
                rtol=3e-4,
                msg=lambda message: name + ": " + message,
            )
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(weights[name].grad, name)
            torch.testing.assert_close(
                parameter.grad,
                weights[name].grad,
                atol=4e-6,
                rtol=5e-4,
                msg=lambda message: name + ": " + message,
            )

    def test_layer_specs_preserve_checkpoint_parameter_names(self):
        c = small_h3_config()
        model = build_minimax_h3_model(transformer_config(), c)
        expected = {
            "proj_in.weight",
            "proj_in.bias",
            "audio_proj_in.weight",
            "audio_proj_in.bias",
            "context_embedder.weight",
            "context_embedder.bias",
            "time_embedder.linear_1.weight",
            "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight",
            "time_embedder.linear_2.bias",
            "token_refiner.final_norm.weight",
            "norm_out.norm.weight",
            "norm_out.linear.weight",
            "norm_out.linear.bias",
            "proj_out.weight",
            "proj_out.bias",
            "audio_proj_out.weight",
            "audio_proj_out.bias",
        }
        common = {
            "norm1.weight",
            "attn.to_q.weight",
            "attn.to_k.weight",
            "attn.to_v.weight",
            "attn.norm_q.weight",
            "attn.norm_k.weight",
            "attn.to_out.0.weight",
            "norm2.weight",
            "ff.net.0.proj.weight",
            "ff.net.2.weight",
        }
        for index in range(c.num_refiner_layers):
            expected.update(f"token_refiner.refiner_blocks.{index}.{name}" for name in common)
        for index in range(model.config.num_layers):
            expected.update(
                f"transformer_blocks.{index}.{name}"
                for name in common | {"adaln_proj.linear.weight", "adaln_proj.linear.bias"}
            )
        self.assertEqual(set(dict(model.named_parameters())), expected)

    def test_malformed_packed_boundaries_fail_before_attention(self):
        c = small_h3_config()
        model = build_minimax_h3_model(transformer_config(), c)
        for boundaries, maximum in (
            ([1, 7, 13], 6),
            ([0, 7, 12], 7),
            ([0, 8, 7, 13], 8),
            ([0, 7, 13], 8),
        ):
            with self.subTest(boundaries=boundaries, maximum=maximum):
                batch = replace(
                    small_batch(c),
                    cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
                    max_seqlen=maximum,
                )
                with self.assertRaisesRegex(ValueError, "cu_seqlens must span"):
                    model(batch)
        for boundaries, maximum in (([1, 5], 4), ([0, 4], 4), ([0, 2, 5], 4)):
            with self.subTest(text_boundaries=boundaries, maximum=maximum):
                batch = replace(
                    small_batch(c),
                    cu_seqlens_text=torch.tensor(boundaries, dtype=torch.int32),
                    max_seqlen_text=maximum,
                )
                with self.assertRaisesRegex(ValueError, "cu_seqlens_text must span"):
                    model(batch)

    def test_empty_document_spans_remain_valid(self):
        from megatron.core.models.dit.model import _validate_packed_boundaries

        # Do not turn the dense optimization into a new nonempty-text policy.
        _validate_packed_boundaries(torch.tensor([0, 0, 5], dtype=torch.int32), 5, 5, "text")
        _validate_packed_boundaries(torch.tensor([0, 0], dtype=torch.int32), 0, 0, "text")

    def test_full_recompute_reenters_blocks_and_matches_gradients(self):
        c = small_h3_config()
        plain = build_minimax_h3_model(transformer_config(), c)
        recomputed = build_minimax_h3_model(transformer_config(recompute=True), c)
        recomputed.load_state_dict(plain.state_dict())
        batch = small_batch(c)
        calls = []
        handles = [
            block.register_forward_pre_hook(lambda module, args: calls.append(module))
            for block in list(recomputed.transformer_blocks)
            + list(recomputed.token_refiner.refiner_blocks)
        ]
        try:
            result = recomputed(batch)
            sum(x.square().sum() for x in result).backward()
        finally:
            for handle in handles:
                handle.remove()
        reference = plain(batch)
        sum(x.square().sum() for x in reference).backward()
        for output, expected in zip(result, reference):
            torch.testing.assert_close(output, expected)
        for (_, actual), (_, expected) in zip(
            recomputed.named_parameters(), plain.named_parameters()
        ):
            torch.testing.assert_close(actual.grad, expected.grad)
        self.assertGreaterEqual(
            len(calls), 2 * (recomputed.config.num_layers + c.num_refiner_layers)
        )

    def test_packed_documents_do_not_attend_to_each_other(self):
        c = small_h3_config()
        model = build_minimax_h3_model(transformer_config(), c)
        first = small_batch(c)
        changed = copy.deepcopy(first)
        changed.hidden_states[3:] += 10
        changed.audio_hidden_states[2:] -= 10
        changed.encoder_hidden_states[2:] *= -20
        left, right = model(first), model(changed)
        torch.testing.assert_close(left[0][:3], right[0][:3], rtol=0, atol=0)
        torch.testing.assert_close(left[1][:2], right[1][:2], rtol=0, atol=0)
        self.assertFalse(torch.allclose(left[0][3:], right[0][3:]))

    def test_fp32_boundaries_survive_native_bf16_wrapper(self):
        c = small_h3_config()
        model = build_minimax_h3_model(transformer_config(bf16=True), c)
        Float16Module(model.config, model)
        protected = model._keep_in_fp32_modules
        for name, value in model.named_parameters():
            expected = torch.float32 if name.split(".")[0] in protected else torch.bfloat16
            self.assertEqual(value.dtype, expected, name)
        self.assertEqual(model.rope.inv_freq.dtype, torch.float32)
        batch = small_batch(c)
        outputs = model(batch)
        self.assertEqual(batch.timestep.dtype, torch.float32)
        self.assertTrue(all(x.dtype == torch.float32 for x in outputs))

    def test_full_model_meta_shape_and_parameter_count(self):
        c = get_minimax_h3_config()
        runtime = transformer_config(
            num_layers=50,
            hidden_size=5376,
            num_attention_heads=56,
            kv_channels=128,
            ffn_hidden_size=14336,
            meta=True,
        )
        with torch.device("meta"):
            model = build_minimax_h3_model(runtime, c)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 33_122_992_896)
        self.assertEqual(len(model.transformer_blocks), 50)
        self.assertEqual(len(model.token_refiner.refiner_blocks), 2)
        self.assertEqual(tuple(model.transformer_blocks[0].attn.to_q.weight.shape), (7168, 5376))
        self.assertEqual(model.rope.inv_freq.numel(), 48)
        self.assertEqual(model.rope.inv_freq.device.type, "cpu")
        self.assertEqual(model.rope.inv_freq.dtype, torch.float32)
        self.assertTrue(torch.isfinite(model.rope.inv_freq).all())
        self.assertNotIn("rope.inv_freq", dict(model.named_buffers()))
        self.assertNotIn("rope.inv_freq", model.state_dict())

    def test_meta_materialization_initializes_every_leaf_and_preserves_precision(self):
        from megatron.core.distributed.fsdp.mcore_adapter_v2 import _materialize_owned_meta_modules

        c = small_h3_config()
        with torch.device("meta"):
            model = build_minimax_h3_model(transformer_config(meta=True, bf16=True), c)
        frequencies = model.rope.inv_freq
        self.assertTrue(getattr(model.proj_in.weight, "keep_in_fp32", False))
        _materialize_owned_meta_modules(model, torch.device("cpu"))
        self.assertIs(model.rope.inv_freq, frequencies)
        self.assertTrue(all(not p.is_meta and torch.isfinite(p).all() for p in model.parameters()))
        for name, parameter in model.named_parameters():
            protected = name.split(".")[0] in model._keep_in_fp32_modules
            expected_dtype = torch.float32 if protected else torch.bfloat16
            self.assertEqual(parameter.dtype, expected_dtype, name)
        self.assertTrue(torch.isfinite(model.rope.inv_freq).all())
        self.assertTrue(all(torch.isfinite(x).all() for x in model(small_batch(c))))

    def test_invalid_dimensions_and_topology_fail_before_allocation(self):
        c = small_h3_config()
        with self.assertRaisesRegex(ValueError, "Rotary width"):
            build_minimax_h3_model(transformer_config(kv_channels=4), c)
        cfg = transformer_config()
        cfg.context_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "context_parallel_size"):
            build_minimax_h3_model(cfg, c)

    def test_unsupported_activation_policies_fail_before_allocation(self):
        c = small_h3_config()
        cases = (
            (
                dict(
                    recompute_granularity="full", recompute_method="block", recompute_num_layers=1
                ),
                "recompute_method='uniform'",
            ),
            (
                dict(
                    recompute_granularity="full", recompute_method="uniform", recompute_num_layers=2
                ),
                "recompute_num_layers=1",
            ),
            (dict(recompute_granularity="selective"), "recompute_granularity='full'"),
            (dict(recompute_method="uniform", recompute_num_layers=1), "require full"),
            (dict(cpu_offloading=True), "CPU activation offloading"),
            (dict(fine_grained_activation_offloading=True), "CPU activation offloading"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                cfg = transformer_config()
                for name, value in overrides.items():
                    setattr(cfg, name, value)
                rng = torch.get_rng_state().clone()
                with self.assertRaisesRegex(ValueError, message):
                    build_minimax_h3_model(cfg, c)
                torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_h3_spec_rejects_conflicting_normalization(self):
        c = small_h3_config()
        cfg = transformer_config()
        cfg.normalization = "LayerNorm"
        rng = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "MiniMax H3 requires normalization='RMSNorm'"):
            build_minimax_h3_model(cfg, c)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_rotary_tail_is_untouched(self):
        from megatron.core.models.dit.layers import RotaryEmbedding3D, apply_rotary

        with torch.device("meta"):
            embedding = RotaryEmbedding3D((32, 32, 32), 10000)
        self.assertEqual(embedding.inv_freq.device.type, "cpu")
        self.assertFalse(dict(embedding.named_buffers()))
        self.assertFalse(embedding.state_dict())
        original = embedding.inv_freq.clone()
        copied = copy.deepcopy(embedding).bfloat16().to_empty(device="cpu")
        self.assertEqual(copied.inv_freq.dtype, torch.float32)
        self.assertNotEqual(copied.inv_freq.data_ptr(), embedding.inv_freq.data_ptr())
        torch.testing.assert_close(copied.inv_freq, original, rtol=0, atol=0)
        positions = torch.randn(7, 3, dtype=torch.float64)
        rotary = copied(positions)
        # Reproduce the released equal-axis frequencies independently of the new storage.
        legacy_frequencies = 1.0 / 10000 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32)
        torch.testing.assert_close(original, legacy_frequencies.repeat(3), rtol=0, atol=0)
        axes = [positions[:, axis].float()[:, None] * legacy_frequencies for axis in range(3)]
        angles = torch.cat(axes, dim=-1).repeat(1, 2)
        torch.testing.assert_close(rotary[0], angles.cos(), rtol=0, atol=0)
        torch.testing.assert_close(rotary[1], angles.sin(), rtol=0, atol=0)
        x = torch.randn(7, 56, 128)
        rotated = apply_rotary(x, rotary)
        torch.testing.assert_close(rotated[..., 96:], x[..., 96:], rtol=0, atol=0)

    def test_rotary_axis_widths_and_zero_axes(self):
        from megatron.core.models.dit.layers import RotaryEmbedding3D, apply_rotary

        positions = torch.tensor([[0.5, 1.25, -2.0], [3.0, -0.25, 0.75]], dtype=torch.float64)
        for dimensions, head_width in (((2, 4, 6), 12), ((0, 4, 2), 8), ((0, 0, 0), 8)):
            with self.subTest(dimensions=dimensions):
                config = replace(small_h3_config(), rope_dims=dimensions)
                config.validate_transformer_config(transformer_config(kv_channels=head_width))
                embedding = RotaryEmbedding3D(dimensions, 10000)
                cosine, sine = embedding(positions)
                self.assertEqual(embedding.inv_freq.numel(), sum(dimensions) // 2)
                self.assertEqual(cosine.shape, (2, sum(dimensions)))
                halves = []
                for axis, width in enumerate(dimensions):
                    count = width // 2
                    frequencies = 1.0 / 10000 ** (
                        torch.arange(count, dtype=torch.float32) / max(count, 1)
                    )
                    halves.append(positions[:, axis].float()[:, None] * frequencies)
                angles = torch.cat(halves, dim=-1).repeat(1, 2)
                torch.testing.assert_close(cosine, angles.cos(), rtol=0, atol=0)
                torch.testing.assert_close(sine, angles.sin(), rtol=0, atol=0)
                value = torch.arange(4 * head_width, dtype=torch.float32).reshape(2, 2, head_width)
                actual = apply_rotary(value, (cosine, sine))
                rotated_width = sum(dimensions)
                if not rotated_width:
                    self.assertIs(actual, value)
                half = rotated_width // 2
                expected = value.clone()
                left, right = value[..., :half], value[..., half:rotated_width]
                expected[..., :half] = left * cosine[:, None, :half] - right * sine[:, None, :half]
                expected[..., half:rotated_width] = (
                    right * cosine[:, None, half:] + left * sine[:, None, half:]
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    actual[..., rotated_width:], value[..., rotated_width:], rtol=0, atol=0
                )

    def test_rotary_dimensions_reject_invalid_axes_before_allocation(self):
        from megatron.core.models.dit.layers import RotaryEmbedding3D

        for dimensions in ((2, 2), (2, 2, 2, 2), (-2, 2, 2), (1, 2, 2), (True, 2, 2), (2.0, 2, 2)):
            with self.subTest(dimensions=dimensions):
                before = torch.get_rng_state().clone()
                with self.assertRaisesRegex(ValueError, "rope_dims must contain three"):
                    replace(small_h3_config(), rope_dims=dimensions)
                with self.assertRaisesRegex(ValueError, "rope_dims must contain three"):
                    RotaryEmbedding3D(dimensions, 10000)
                torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
