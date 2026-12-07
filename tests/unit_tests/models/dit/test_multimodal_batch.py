# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Coordinate packing and objective invariants for multimodal DiT training."""

import unittest

import torch

from megatron.core.models.dit.context_parallel import shard_dit_batch
from megatron.core.models.dit.multimodal_batch import prepare_multistream_batch
from megatron.core.models.dit.multistream_model import MultiStreamDiTConfig
from megatron.core.models.dit.noise import DiTNoiseConfig


def sample(seed=17, *, empty_audio=False):
    generator = torch.Generator().manual_seed(seed)
    return {
        "video_latent": torch.randn(48, 2, 2, 3, generator=generator),
        "audio_latent": torch.randn(1, 0 if empty_audio else 5, 64, generator=generator),
        "prompt_embeds": torch.randn(1, 3, 5120, generator=generator),
        "_seed": seed,
    }


class TestCoordinateBatch(unittest.TestCase):
    def setUp(self):
        self.noise = DiTNoiseConfig(video_shift=2.0, audio_shift=3.0)

    def test_main_flow_sign_positions_and_repeatability(self):
        original = sample()
        config = MultiStreamDiTConfig()
        batch = prepare_multistream_batch([original], config, noise_config=self.noise)
        repeated = prepare_multistream_batch([original], config, noise_config=self.noise)
        clean_video = original["video_latent"].permute(1, 2, 3, 0).reshape(-1, 48)
        clean_audio = original["audio_latent"].squeeze(0)
        for inputs, target, indices, clean in (
            (batch.hidden_states, batch.video_target, batch.video_indices, clean_video),
            (batch.audio_hidden_states, batch.audio_target, batch.audio_indices, clean_audio),
        ):
            sigma = batch.per_token_timesteps[indices, None]
            torch.testing.assert_close(inputs - sigma * target, clean)
        torch.testing.assert_close(batch.hidden_states, repeated.hidden_states, rtol=0, atol=0)
        torch.testing.assert_close(batch.audio_target, repeated.audio_target, rtol=0, atol=0)
        self.assertEqual(batch.token_counts, ((3, 12, 5),))
        self.assertEqual(batch.video_grid_shapes, ((2, 2, 3),))
        torch.testing.assert_close(
            batch.position_ids[batch.video_indices[-1]],
            torch.tensor([1, 1, 2, 2, 2, 3, 2, 2, 3], dtype=torch.float32),
        )
        self.assertTrue((batch.per_token_timesteps[batch.text_indices] == 0).all())
        self.assertFalse(
            torch.equal(
                batch.per_token_timesteps[batch.video_indices[:1]],
                batch.per_token_timesteps[batch.audio_indices[:1]],
            )
        )

    def test_main_reference_image_and_special_token_are_clean_conditions(self):
        original = sample()
        original["ref_image_latents"] = torch.randn(1, 48, 1, 2, 3)
        original["ref_image_special_tokens"] = torch.randn(1, 5120)
        batch = prepare_multistream_batch(
            [original], MultiStreamDiTConfig(), noise_config=self.noise
        )
        self.assertEqual(batch.token_counts, ((4, 18, 5),))
        self.assertEqual(batch.video_loss_mask.sum().item(), 12)
        torch.testing.assert_close(
            batch.hidden_states[-6:],
            original["ref_image_latents"][0].permute(1, 2, 3, 0).reshape(-1, 48),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            batch.encoder_hidden_states[-1], original["ref_image_special_tokens"][0], rtol=0, atol=0
        )
        self.assertEqual(batch.position_ids[-7, 0].item(), 4)
        self.assertTrue((batch.per_token_timesteps[-7:] == 0).all())
        self.assertTrue((batch.video_target[-6:] == 0).all())

    def test_cp_partition_preserves_modalities_times_targets_and_padding(self):
        original = [sample(17), sample(18)]
        batch = prepare_multistream_batch(original, MultiStreamDiTConfig(), noise_config=self.noise)
        all_ids = []
        for rank in range(3):
            local = shard_dit_batch(batch, 3, rank)
            ids = local.global_token_indices
            valid = ids >= 0
            all_ids.extend(ids[valid].tolist())
            torch.testing.assert_close(
                local.position_ids[valid], batch.position_ids[ids[valid]], rtol=0, atol=0
            )
            torch.testing.assert_close(
                local.per_token_timesteps[valid],
                batch.per_token_timesteps[ids[valid]],
                rtol=0,
                atol=0,
            )
            self.assertTrue((local.position_ids[~valid, 3:] == 1).all())
            for name, field in (
                ("video_indices", "hidden_states"),
                ("audio_indices", "audio_hidden_states"),
            ):
                global_rows = ids[getattr(local, name)]
                source = torch.searchsorted(getattr(batch, name), global_rows)
                torch.testing.assert_close(
                    getattr(local, field), getattr(batch, field)[source], rtol=0, atol=0
                )
            torch.testing.assert_close(
                local.encoder_hidden_states[local.text_source_indices],
                batch.encoder_hidden_states[
                    torch.searchsorted(batch.text_indices, ids[local.text_indices])
                ],
                rtol=0,
                atol=0,
            )
        self.assertEqual(sorted(all_ids), list(range(len(batch.token_tags))))

    def test_main_rejects_empty_audio(self):
        with self.assertRaisesRegex(ValueError, "nonempty text and audio"):
            prepare_multistream_batch(
                [sample(empty_audio=True)], MultiStreamDiTConfig(), noise_config=self.noise
            )


if __name__ == "__main__":
    unittest.main()
