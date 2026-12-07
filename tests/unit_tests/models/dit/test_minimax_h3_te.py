# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Production-shape TE H3 parity. Requires the standard torchrun GPU test environment."""

import copy
import os
import unittest
from dataclasses import replace

import torch

from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model, get_minimax_h3_config
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.models.dit.test_minimax_h3_model import (
    naive_forward,
    small_batch,
    transformer_config,
)


def assert_similarity(test, actual, expected, name, eps=1e-3):
    """Bound cosine and symmetric relative error without large temporary GPU tensors."""
    test.assertTrue(torch.isfinite(actual).all(), name)
    test.assertTrue(torch.isfinite(expected).all(), name)
    # Chunked FP64 reductions retain the parity suite's metric definitions while
    # keeping temporary memory bounded for the 260M-element AdaLN projection.
    products = torch.zeros(3, device=actual.device, dtype=torch.float64)
    actual, expected = actual.flatten(), expected.flatten()
    for start in range(0, actual.numel(), 1 << 20):
        left, right = (
            actual[start : start + (1 << 20)].double(),
            expected[start : start + (1 << 20)].double(),
        )
        products += torch.stack(((left * left).sum(), (right * right).sum(), (left * right).sum()))
    aa, bb, ab = products.tolist()
    if aa + bb == 0:
        return
    test.assertGreaterEqual(2 * ab / (aa + bb), 1 - eps, name + " tensor similarity")
    test.assertGreaterEqual(ab / (aa * bb) ** 0.5 if aa * bb else 0, 1 - eps, name + " cosine")


@unittest.skipUnless(torch.cuda.is_available(), "Transformer Engine parity requires CUDA")
class TestMiniMaxH3TransformerEngine(unittest.TestCase):
    def setUp(self):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.test_utilities import Utils

        self.utils = Utils
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        # Utils initializes process groups and clears TE backend variables.
        # Packed THD attention deliberately exercises the production cuDNN backend.
        os.environ["NVTE_FLASH_ATTN"] = "0"
        os.environ["NVTE_FUSED_ATTN"] = "1"
        os.environ["NVTE_UNFUSED_ATTN"] = "0"
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        self.groups = ProcessGroupCollection.use_mpu_process_groups()

    def tearDown(self):
        self.utils.destroy_model_parallel()

    def test_real_width_bf16_outputs_and_gradients(self):
        self._check_real_width_outputs_and_gradients(single_document=False)

    def test_real_width_single_document_bf16_outputs_and_gradients(self):
        self._check_real_width_outputs_and_gradients(single_document=True)

    def _check_real_width_outputs_and_gradients(self, *, single_document):
        # Keep all released channel widths; reduce depth/sequence length for a
        # focused single-GPU test that still exercises 7168-wide attention and
        # the actual 96-channel rotary prefix.
        c = get_minimax_h3_config(num_refiner_layers=1)
        cfg = transformer_config(
            num_layers=1,
            hidden_size=5376,
            num_attention_heads=56,
            kv_channels=128,
            ffn_hidden_size=14336,
            implementation="transformer_engine",
            bf16=True,
        )
        model = build_minimax_h3_model(cfg, c, self.groups).cuda()
        # Native-style ordinary frequency tensors move on first forward, not .cuda().
        self.assertEqual(model.rope.inv_freq.device.type, "cpu")
        self.assertEqual(model.rope.inv_freq.dtype, torch.float32)
        actual_batch = small_batch(c, device="cuda", requires_grad=True)
        if single_document:
            actual_batch = replace(
                actual_batch,
                cu_seqlens=torch.tensor([0, 13], device="cuda", dtype=torch.int32),
                max_seqlen=13,
                cu_seqlens_text=torch.tensor([0, 5], device="cuda", dtype=torch.int32),
                max_seqlen_text=5,
                token_counts=((5, 5, 3),),
            )
        reference_batch = copy.deepcopy(actual_batch)
        weights = {
            name: parameter.detach().clone().requires_grad_()
            for name, parameter in model.named_parameters()
        }
        actual = model(actual_batch)
        self.assertEqual(model.rope.inv_freq.device, actual_batch.position_ids.device)
        self.assertEqual(model.rope.inv_freq.dtype, torch.float32)
        expected = naive_forward(weights, reference_batch, cfg, c)
        upstream = [torch.randn_like(output) for output in actual]
        sum((output * grad).sum() for output, grad in zip(actual, upstream)).backward()
        sum((output * grad).sum() for output, grad in zip(expected, upstream)).backward()
        for index, (output, reference) in enumerate(zip(actual, expected)):
            assert_similarity(self, output, reference, f"output {index}")
        for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "timestep"):
            assert_similarity(
                self, getattr(actual_batch, name).grad, getattr(reference_batch, name).grad, name
            )
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(weights[name].grad, name)
            assert_similarity(self, parameter.grad, weights[name].grad, name)
        if single_document:
            # Exercise dense -> packed -> dense on the same modules. Changing
            # the default TE layout would corrupt one of these calls.
            with torch.no_grad():
                packed_batch = small_batch(c, device="cuda")
                packed = model(packed_batch)
                packed_reference = naive_forward(weights, packed_batch, cfg, c)
                repeated = model(actual_batch)
            for index, (output, reference) in enumerate(zip(packed, packed_reference)):
                assert_similarity(self, output, reference, f"packed after dense {index}")
            for output, initial in zip(repeated, actual):
                torch.testing.assert_close(output, initial, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
