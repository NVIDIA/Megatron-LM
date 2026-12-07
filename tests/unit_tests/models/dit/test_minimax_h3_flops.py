# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU FLOPs accounting against actual forward/backward matmul dispatch."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from megatron.core.models.dit.batch import prepare_dit_batch
from megatron.core.models.dit.flops import dit_sample_flops
from megatron.core.models.dit.minimax_h3_spec import build_minimax_h3_model
from megatron.core.models.dit.noise import DiTNoiseConfig
from tests.unit_tests.models.dit.data_utils import make_dit_sample
from tests.unit_tests.models.dit.test_minimax_h3_model import (
    small_batch,
    small_h3_config,
    transformer_config,
)


class TestMiniMaxH3Flops(unittest.TestCase):
    def test_formula_matches_dispatched_matmuls_for_variable_documents(self):
        torch.manual_seed(17)
        for keyframes in (False, True):
            with self.subTest(keyframes=keyframes):
                c = small_h3_config()
                runtime = transformer_config()
                model = build_minimax_h3_model(runtime, c)
                data = SimpleNamespace(frames=22, height=64, width=64, text_tokens=8)
                samples = [
                    make_dit_sample(i, c, data, seed=31, keyframes=keyframes) for i in range(2)
                ]
                # The second document differs in every sequence length. Counting
                # attention over the whole concatenation would overestimate work.
                samples[1]["video_latent"] = samples[1]["video_latent"][:, :2]
                samples[1]["audio_latent"] = samples[1]["audio_latent"][:, :9]
                samples[1]["prompt_embeds"] = samples[1]["prompt_embeds"][:, :6]
                samples[1]["text_token_tags"] = samples[1]["text_token_tags"][:6]
                noise = DiTNoiseConfig(video_shift=12.0, audio_shift=3.0)
                batch = prepare_dit_batch(samples, c, noise_config=noise)
                # CPU math SDPA exposes QK/AV matmuls to the counter; it does not
                # include FlashAttention's kernel-internal QK recomputation.
                with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
                    video, audio = model(batch)
                    (video.square().sum() + audio.square().sum()).backward()
                estimated = sum(
                    dit_sample_flops(runtime, c, *counts) for counts in batch.token_counts
                )
                # The public MFU estimate intentionally excludes these small
                # conditioning GEMMs. Count them separately from their dimensions.
                times = len(batch.timestep)
                full_gradient_matrices = (
                    runtime.num_layers * c.time_embed_dim * 18 * runtime.hidden_size
                    + c.time_embed_dim * 2 * runtime.hidden_size
                    + c.time_embed_hidden_dim * c.time_embed_dim
                )
                conditioning = 6 * times * full_gradient_matrices
                # Timestep sinusoidal features are data: first MLP has no dgrad.
                conditioning += 4 * times * c.freq_dim * c.time_embed_hidden_dim
                self.assertEqual(counter.get_total_flops(), estimated + conditioning)

    def test_reporting_weights_variable_documents_and_uses_float64(self):
        import pretrain_dit
        from megatron.core.models.dit.minimax_h3_spec import (
            get_minimax_h3_config,
            get_minimax_h3_spec,
        )
        from megatron.training.models.dit import DiTModelConfig
        from megatron.training.training import num_floating_point_operations

        h3 = get_minimax_h3_config()
        runtime = transformer_config(
            num_layers=50,
            hidden_size=5376,
            num_attention_heads=56,
            kv_channels=128,
            ffn_hidden_size=14336,
        )
        # Representative DMAD lengths exceed float32's exact integer range.
        documents = ((92, 37296, 414), (158, 37296, 414), (412, 37296, 414))
        batches = (documents[:2], documents[2:])
        run_config = SimpleNamespace(
            model=DiTModelConfig(
                transformer=runtime, dit=h3, model_spec=get_minimax_h3_spec, seq_length=40000
            ),
            rerun_state_machine=SimpleNamespace(
                check_for_nan_in_loss=False, check_for_spiky_loss=False
            ),
        )
        pairs = []
        with (
            patch.object(pretrain_dit, "get_run_config", return_value=run_config),
            patch("megatron.training.losses.get_rerun_state_machine", return_value=None),
        ):
            for counts in batches:
                # Reporting needs only token metadata; small loss tensors keep
                # this entrypoint/aggregation regression inexpensive.
                batch = replace(small_batch(small_h3_config()), token_counts=counts)
                outputs = (
                    torch.ones_like(batch.video_target, requires_grad=True),
                    torch.full_like(batch.audio_target, 2.0, requires_grad=True),
                )
                loss, report = pretrain_dit.loss_func(batch, None, outputs)
                pair = report["dit model FLOPs per sample"]
                self.assertEqual(pair.dtype, torch.float64)
                self.assertFalse(pair.requires_grad)
                self.assertEqual(pair[1].item(), len(counts))
                self.assertEqual(
                    pair[0].item(), sum(dit_sample_flops(runtime, h3, *c) for c in counts)
                )
                self.assertTrue(loss.requires_grad)
                self.assertEqual(loss.item(), 5.0)
                self.assertEqual(
                    num_floating_point_operations(
                        run_config.model,
                        len(counts),
                        sequence_length=run_config.model.seq_length,
                        flops_per_sample=pair[0] / pair[1],
                    ),
                    pair[0].item(),
                )
                pairs.append(pair)
        # Native training sums numerator/denominator across microbatches and
        # ranks; uneven document counts must not become a mean of batch means.
        reduced = torch.stack(pairs).sum(dim=0)
        expected = sum(dit_sample_flops(runtime, h3, *c) for c in documents) / len(documents)
        self.assertEqual((reduced[0] / reduced[1]).item(), expected)
        self.assertNotEqual(
            (reduced[0] / reduced[1]).item(),
            torch.stack([pair[0] / pair[1] for pair in pairs]).mean().item(),
        )
        actual_batches = [
            num_floating_point_operations(
                run_config.model,
                64,
                sequence_length=run_config.model.seq_length,
                flops_per_sample=pair[0] / pair[1],
            )
            for pair in pairs
        ]
        self.assertNotEqual(actual_batches[0], actual_batches[1])
        with self.assertRaisesRegex(ValueError, "actual per-sample batch report"):
            num_floating_point_operations(
                run_config.model, 64, sequence_length=run_config.model.seq_length
            )


if __name__ == "__main__":
    unittest.main()
