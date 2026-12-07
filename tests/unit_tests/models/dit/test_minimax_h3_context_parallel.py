# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU coverage of H3 CP ownership, padding, and unchanged flow targets."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from megatron.core.models.dit.batch import prepare_dit_batch
from megatron.core.models.dit.context_parallel import shard_dit_batch
from megatron.core.models.dit.noise import DiTNoiseConfig
from tests.unit_tests.models.dit.data_utils import make_dit_sample
from tests.unit_tests.models.dit.test_minimax_h3_model import small_batch, small_h3_config


class TestMiniMaxH3ContextParallel(unittest.TestCase):
    def test_cp1_is_identity_and_partition_is_not_applied_twice(self):
        batch = small_batch(small_h3_config())
        self.assertIs(shard_dit_batch(batch, 1, 0), batch)
        with self.assertRaisesRegex(ValueError, "only once"):
            shard_dit_batch(shard_dit_batch(batch, 2, 0), 2, 0)
        for size, rank in ((0, 0), (2, -1), (2, 2)):
            with self.subTest(size=size, rank=rank), self.assertRaises(ValueError):
                shard_dit_batch(batch, size, rank)

    def test_two_document_zigzag_and_empty_local_video(self):
        batch = small_batch(small_h3_config())
        left = shard_dit_batch(batch, 2, 0)
        right = shard_dit_batch(batch, 2, 1)
        self.assertEqual(left.cu_seqlens.tolist(), [0, 7, 13])
        self.assertEqual(left.cu_seqlens_padded.tolist(), [0, 8, 16])
        self.assertEqual(left.max_seqlen, 8)
        self.assertEqual(left.position_ids.shape[0], 8)
        self.assertEqual(left.video_indices.tolist(), [])
        self.assertEqual(left.audio_indices.tolist(), [2])
        self.assertEqual(left.text_indices.tolist(), [0, 1, 4, 5])
        self.assertEqual(left.text_source_indices.tolist(), [0, 1, 2, 3])
        self.assertEqual(right.video_indices.tolist(), [0, 1, 2, 5, 6])
        self.assertEqual(right.audio_indices.tolist(), [3, 7])
        self.assertEqual(right.text_indices.tolist(), [4])
        self.assertEqual(right.text_source_indices.tolist(), [4])
        self.assertEqual(left.video_target.shape[0], 0)
        self.assertIs(left.encoder_hidden_states, batch.encoder_hidden_states)
        self.assertIs(right.encoder_hidden_states, batch.encoder_hidden_states)
        torch.testing.assert_close(left.audio_target, batch.audio_target[1:2], rtol=0, atol=0)
        torch.testing.assert_close(right.hidden_states, batch.hidden_states, rtol=0, atol=0)
        moved = left.to("cpu")
        self.assertEqual(moved.cu_seqlens_padded.dtype, torch.int32)
        self.assertEqual(moved.text_source_indices.dtype, torch.int64)

    def test_partition_covers_each_flow_row_once_without_changing_conditioning(self):
        model = small_h3_config()
        data = SimpleNamespace(frames=22, height=64, width=64, text_tokens=8)
        samples = [make_dit_sample(i, model, data, seed=17, keyframes=True) for i in range(2)]
        samples[1]["prompt_embeds"] = samples[1]["prompt_embeds"][:, :-1]
        samples[1]["text_token_tags"] = samples[1]["text_token_tags"][:-1]
        noise = DiTNoiseConfig(video_shift=12.0, audio_shift=3.0)
        full = prepare_dit_batch(samples, model, noise_config=noise)
        # Unique positions expose source-row identity independently of the partitioner.
        full = replace(
            full,
            position_ids=torch.arange(full.position_ids.shape[0], dtype=torch.float64)
            .unsqueeze(1)
            .expand(-1, 3)
            .clone(),
        )
        original_rng = torch.random.get_rng_state().clone()
        for cp_size in (2, 4):
            seen = []
            with self.subTest(cp_size=cp_size):
                for rank in range(cp_size):
                    local = shard_dit_batch(full, cp_size, rank)
                    self.assertIs(local.encoder_hidden_states, full.encoder_hidden_states)
                    self.assertIs(local.cu_seqlens_text, full.cu_seqlens_text)
                    self.assertEqual(local.token_counts, full.token_counts)
                    lengths = local.cu_seqlens_padded.diff()
                    self.assertTrue((lengths % (2 * cp_size) == 0).all())
                    self.assertTrue((lengths >= full.cu_seqlens.diff()).all())
                    self.assertEqual(
                        local.position_ids.shape[0] * cp_size, local.cu_seqlens_padded[-1].item()
                    )
                    for modality, values, targets in (
                        ("video", "hidden_states", "video_target"),
                        ("audio", "audio_hidden_states", "audio_target"),
                        ("text", "encoder_hidden_states", None),
                    ):
                        local_indices = getattr(local, modality + "_indices")
                        global_rows = local.position_ids[local_indices, 0].long()
                        seen.extend(global_rows.tolist())
                        source_indices = getattr(full, modality + "_indices")
                        source_lookup = {row: i for i, row in enumerate(source_indices.tolist())}
                        expected = torch.tensor(
                            [source_lookup[row] for row in global_rows.tolist()], dtype=torch.long
                        )
                        actual = getattr(local, values)
                        if modality == "text":
                            torch.testing.assert_close(
                                local.text_source_indices, expected, rtol=0, atol=0
                            )
                            actual = actual.index_select(0, local.text_source_indices)
                        torch.testing.assert_close(
                            actual, getattr(full, values).index_select(0, expected), rtol=0, atol=0
                        )
                        if targets:
                            torch.testing.assert_close(
                                getattr(local, targets),
                                getattr(full, targets).index_select(0, expected),
                                rtol=0,
                                atol=0,
                            )
                        if modality == "video":
                            torch.testing.assert_close(
                                local.video_loss_mask,
                                full.video_loss_mask.index_select(0, expected),
                                rtol=0,
                                atol=0,
                            )
                self.assertEqual(sorted(seen), list(range(full.position_ids.shape[0])))
        self.assertTrue(torch.equal(original_rng, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
