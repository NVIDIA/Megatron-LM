# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU coverage for raw ultraVideo samples and model-owned H3 batch preparation."""

import json
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from megatron.core.datasets.ultra_video_dataset import UltraVideoDataset, _validate_multimodal_cache
from megatron.core.datasets.utils import Split
from megatron.core.models.dit.batch import prepare_dit_batch
from megatron.core.models.dit.minimax_h3_spec import get_minimax_h3_config, get_minimax_h3_spec
from megatron.core.models.dit.noise import DiTNoiseConfig
from megatron.core.models.dit.packing import build_packed_sequence, patchify_video_latents
from megatron.core.transformer.module import fp32_to_float16
from megatron.training.config.dit import DiTDataConfig
from megatron.training.datasets.dit_provider import build_dit_dataset
from pretrain_dit import train_valid_test_datasets_provider
from tests.unit_tests.models.dit.data_utils import make_dit_sample


class TestUltraVideoData(unittest.TestCase):
    def setUp(self):
        self.model = get_minimax_h3_config(
            in_channels=2, audio_in_channels=3, text_dim=4, patch_size=(1, 2, 2)
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = DiTDataConfig(path=directory.name)
        self.geometry = SimpleNamespace(frames=22, height=64, width=64, text_tokens=8)

        self.noise = DiTNoiseConfig(video_shift=12.0, audio_shift=3.0)

    def _pack(self, samples, noise_config=None):
        return prepare_dit_batch(samples, self.model, noise_config=noise_config or self.noise)

    def test_indexed_sampling_and_noise_are_rng_independent(self):
        dataset = [
            make_dit_sample(index, self.model, self.geometry, seed=38) for index in range(10)
        ]
        before = torch.random.get_rng_state().clone()
        first = self._pack([dataset[4], dataset[1]])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        torch.rand(73)
        again = self._pack([dataset[4], dataset[1]])
        for key, value in first.model_inputs.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, again.model_inputs[key]), key)
        self.assertTrue(torch.equal(first.video_target, again.video_target))
        self.assertFalse(torch.equal(dataset[4]["video_latent"], dataset[5]["video_latent"]))
        self.assertEqual(first.token_counts, ((8, 28, 74), (8, 28, 74)))
        # Exposing the raw cache layout must preserve the original RNG draw order.
        generator = torch.Generator().manual_seed(42)
        raw = dataset[4]
        self.assertNotIn("task", raw)
        expected_video = torch.randn(2, 7, 4, 4, generator=generator)
        expected_audio = torch.randn(2, 3, 37, generator=generator).transpose(1, 2)
        expected_text = torch.randn(8, 4, generator=generator).unsqueeze(0)
        for key, expected in (
            ("video_latent", expected_video),
            ("audio_latent", expected_audio),
            ("prompt_embeds", expected_text),
        ):
            torch.testing.assert_close(raw[key], expected, rtol=0, atol=0)
        moved = first.to("cpu")
        self.assertEqual(moved.hidden_states.dtype, torch.float32)
        self.assertEqual(moved.timestep.dtype, torch.float32)
        self.assertEqual(moved.position_ids.dtype, torch.float64)
        self.assertEqual(moved.cu_seqlens.dtype, torch.int32)
        self.assertIs(first.model_inputs["timestep"], first.timestep)
        converted = fp32_to_float16((first,), lambda value: value.bfloat16())
        self.assertIs(converted[0], first)
        self.assertEqual(converted[0].timestep.dtype, torch.float32)

    def test_flow_targets_and_keyframe_mask(self):
        for keyframes in (False, True):
            raw = make_dit_sample(1, self.model, self.geometry, keyframes=keyframes)
            batch = self._pack([raw])
            row_t = batch.timestep[batch.timestep_indices]
            video_t, audio_t = row_t[batch.video_indices], row_t[batch.audio_indices]
            condition_rows = 8 if keyframes else 0
            self.assertEqual((~batch.video_loss_mask).sum().item(), condition_rows)
            clean_video = patchify_video_latents(raw["video_latent"][None], self.model.patch_size)
            predicted_clean = batch.hidden_states + (1 - video_t[:, None]) * batch.video_target
            torch.testing.assert_close(
                predicted_clean[batch.video_loss_mask], clean_video, rtol=2e-5, atol=2e-6
            )
            clean_audio = raw["audio_latent"].reshape(-1, 3)
            torch.testing.assert_close(
                batch.audio_hidden_states + (1 - audio_t[:, None]) * batch.audio_target,
                clean_audio,
                rtol=2e-5,
                atol=2e-6,
            )
            # Independent pre-extraction formula: preserve u -> video -> audio -> keyframe RNG.
            generator = torch.Generator().manual_seed(
                (int(raw["_seed"]) ^ 0x5DEECE66D) % (2**63 - 1)
            )
            u = torch.rand((), generator=generator).item()
            original_sigma_v = 12.0 * u / (1 + 11.0 * u)
            original_sigma_a = 3.0 * u / (1 + 2.0 * u)
            clean_all_video = torch.cat(
                [
                    patchify_video_latents(frame[None], self.model.patch_size)
                    for frame in raw.get("keyframes", [])
                ]
                + [clean_video]
            )
            eps_video = torch.randn(clean_all_video.shape, generator=generator)
            eps_audio = torch.randn(clean_audio.shape, generator=generator)
            expected_video = (1 - original_sigma_v) * clean_all_video + original_sigma_v * eps_video
            if condition_rows:
                eps_conditions = torch.randn(
                    clean_all_video[:condition_rows].shape, generator=generator
                )
                expected_video[:condition_rows] = (
                    0.999 * clean_all_video[:condition_rows] + (1 - 0.999) * eps_conditions
                )
            torch.testing.assert_close(batch.hidden_states, expected_video, rtol=0, atol=0)
            torch.testing.assert_close(
                batch.audio_hidden_states,
                (1 - original_sigma_a) * clean_audio + original_sigma_a * eps_audio,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                batch.video_target, clean_all_video - eps_video, rtol=0, atol=0
            )
            torch.testing.assert_close(batch.audio_target, clean_audio - eps_audio, rtol=0, atol=0)
            sigma_v = 1 - video_t[batch.video_loss_mask][0]
            sigma_a = 1 - audio_t[0]
            base_v = sigma_v / (self.noise.video_shift - (self.noise.video_shift - 1) * sigma_v)
            base_a = sigma_a / (self.noise.audio_shift - (self.noise.audio_shift - 1) * sigma_a)
            torch.testing.assert_close(base_v, base_a, rtol=2e-5, atol=2e-6)
            if condition_rows:
                self.assertTrue(
                    (
                        video_t[~batch.video_loss_mask] == self.model.data_layout.keyframe_timestep
                    ).all()
                )
                self.assertTrue((batch.token_tags[batch.text_indices][:4] == 0).all())
            else:
                self.assertTrue(batch.video_loss_mask.all())
                self.assertTrue((batch.token_tags[batch.text_indices] == 1).all())

    def test_logit_normal_batch_shares_sample_time_and_replays_noise(self):
        raw = make_dit_sample(4, self.model, self.geometry, seed=37, keyframes=True)
        policy = DiTNoiseConfig(
            timestep_distribution="logit-normal",
            logit_mean=-0.7,
            logit_std=1.4,
            video_shift=12.0,
            audio_shift=3.0,
        )
        before = torch.random.get_rng_state().clone()
        first = self._pack([raw], noise_config=policy)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        torch.rand(11)
        replay = self._pack([raw], noise_config=policy)
        for name in (
            "hidden_states",
            "audio_hidden_states",
            "video_target",
            "audio_target",
            "timestep",
            "timestep_indices",
            "video_loss_mask",
        ):
            torch.testing.assert_close(getattr(first, name), getattr(replay, name), rtol=0, atol=0)
        generator = torch.Generator().manual_seed((raw["_seed"] ^ 0x5DEECE66D) % (2**63 - 1))
        u = torch.sigmoid(-0.7 + 1.4 * torch.randn((), generator=generator).double()).item()
        times = first.timestep[first.timestep_indices]
        video_time = times[first.video_indices][first.video_loss_mask]
        audio_time = times[first.audio_indices]
        torch.testing.assert_close(
            video_time, torch.full_like(video_time, 1 - 12 * u / (1 + 11 * u)), rtol=0, atol=0
        )
        torch.testing.assert_close(
            audio_time, torch.full_like(audio_time, 1 - 3 * u / (1 + 2 * u)), rtol=0, atol=0
        )

    def test_variable_length_documents_and_loader(self):
        samples = [make_dit_sample(i, self.model, self.geometry) for i in range(2)]
        first, second = samples
        second["prompt_embeds"] = second["prompt_embeds"][:, :5]
        second["text_token_tags"] = second["text_token_tags"][:5]
        second["video_latent"] = second["video_latent"][:, :2]
        second["audio_latent"] = second["audio_latent"][:, :9]
        for index, sample in enumerate(samples):
            sample["_seed"] = 8 + index
        collate = partial(prepare_dit_batch, model_config=self.model, noise_config=self.noise)
        batch = next(iter(DataLoader(samples, batch_size=2, collate_fn=collate)))
        self.assertEqual(batch.token_counts, ((8, 28, 74), (5, 8, 18)))
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 110, 141])
        self.assertEqual(batch.cu_seqlens_text.tolist(), [0, 8, 13])
        self.assertEqual(batch.max_seqlen, 110)
        self.assertEqual(batch.max_seqlen_text, 8)
        altered = dict(second, video_latent=second["video_latent"] + 7)
        alternate = self._pack([first, altered])
        torch.testing.assert_close(
            batch.hidden_states[:28], alternate.hidden_states[:28], rtol=0, atol=0
        )
        torch.testing.assert_close(
            batch.video_target[:28], alternate.video_target[:28], rtol=0, atol=0
        )
        torch.testing.assert_close(
            batch.position_ids[:110], alternate.position_ids[:110], rtol=0, atol=0
        )

    def test_mixed_sample_conditioning_matches_separate_batches(self):
        unconditioned = make_dit_sample(0, self.model, self.geometry, seed=17)
        conditioned = make_dit_sample(1, self.model, self.geometry, seed=17, keyframes=True)
        conditioned["prompt_embeds"] = conditioned["prompt_embeds"][:, :6]
        conditioned["text_token_tags"] = conditioned["text_token_tags"][:6]
        conditioned["video_latent"] = conditioned["video_latent"][:, :2]
        conditioned["audio_latent"] = conditioned["audio_latent"][:, :9]
        samples = [unconditioned, conditioned]
        singles = [self._pack([sample]) for sample in samples]
        mixed = self._pack(samples)
        self.assertEqual(mixed.token_counts, ((8, 28, 74), (6, 16, 18)))
        self.assertEqual(mixed.cu_seqlens.tolist(), [0, 110, 150])
        self.assertEqual(mixed.cu_seqlens_text.tolist(), [0, 8, 14])
        self.assertEqual((mixed.max_seqlen, mixed.max_seqlen_text), (110, 8))
        for name in (
            "hidden_states",
            "audio_hidden_states",
            "encoder_hidden_states",
            "video_target",
            "audio_target",
            "video_loss_mask",
            "position_ids",
            "token_tags",
        ):
            with self.subTest(field=name):
                expected = torch.cat([getattr(batch, name) for batch in singles])
                torch.testing.assert_close(getattr(mixed, name), expected, rtol=0, atol=0)
        for name in ("video_indices", "audio_indices", "text_indices"):
            expected = torch.cat((getattr(singles[0], name), getattr(singles[1], name) + 110))
            torch.testing.assert_close(getattr(mixed, name), expected, rtol=0, atol=0)
        # Unique timestep tables may differ, but each document keeps its own flow pair.
        expected_times = torch.cat([batch.timestep[batch.timestep_indices] for batch in singles])
        torch.testing.assert_close(
            mixed.timestep[mixed.timestep_indices], expected_times, rtol=0, atol=0
        )
        self.assertTrue(mixed.video_loss_mask[:28].all())
        self.assertFalse(mixed.video_loss_mask[28:36].any())
        self.assertTrue(mixed.video_loss_mask[36:].all())

    def test_sample_condition_validation(self):
        raw = make_dit_sample(0, self.model, self.geometry, keyframes=True)
        # Extra cache metadata does not determine model conditioning.
        item = dict(raw, task="t2va")
        self.assertEqual((~self._pack([item]).video_loss_mask).sum().item(), 8)
        without_keyframes = {key: value for key, value in raw.items() if key != "keyframes"}
        text_only = torch.full_like(raw["text_token_tags"], self.model.data_layout.text_tag)
        for wrong, message in (
            (without_keyframes, "without keyframes require text-only"),
            (dict(raw, keyframes=raw["keyframes"][:1]), "first/last frame latents"),
            (dict(raw, text_token_tags=text_only), "require tagged vision rows"),
            (
                dict(raw, text_token_tags=torch.full_like(text_only, 2)),
                "integer video or text tags",
            ),
            (dict(raw, video_latent=raw["video_latent"].long()), "floating-point"),
            (
                dict(raw, audio_latent=torch.full_like(raw["audio_latent"], float("nan"))),
                "finite floating-point",
            ),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self._pack([wrong])

    def _write_ultra_video_fixture(self, folder, *, sharded=True, clips=None, frames=22):
        root = Path(folder)
        clips = (("b1", 1), ("a0", 0)) if clips is None else clips
        geometry = SimpleNamespace(frames=frames, height=64, width=64, text_tokens=8)
        raw = make_dit_sample(0, self.model, geometry)
        prompt = {
            "conditioning": {
                "positive": {
                    "prompt_embeds": raw["prompt_embeds"][:, :6].bfloat16(),
                    "text_token_tags": raw["text_token_tags"][:6],
                }
            },
            "prompt": "fixture caption",
            "source_index": 7,
        }
        prompt["conditioning"]["positive"]["prompt_embeds"][0, 0, 0] = 15104
        condition_dir = root / "prompt_cache" / "conditions"
        condition_path = (
            condition_dir / "07" / "condition_00000007.pt"
            if sharded
            else condition_dir / "condition_00000007.pt"
        )
        condition_path.parent.mkdir(parents=True)
        torch.save(prompt, condition_path)
        # A redundant prompt metadata index is deliberately absent.
        mapping = root / "ultravideo_prompts" / "ultravideo_index_to_clipid.jsonl"
        mapping.parent.mkdir()
        mapping.write_text(
            json.dumps({"index": 7, "clip_ids": [f"{clip}.mp4" for clip, _ in clips]}) + "\n"
        )
        latent_paths, latent_samples, records = {}, {}, []
        for clip, offset in clips:
            meta = dict(clip_id=clip, num_frames=frames, height=64, width=64, fps=24)
            latent = dict(
                video_latent=(raw["video_latent"] + offset).bfloat16(),
                audio_latent=raw["audio_latent"].bfloat16(),
                meta=meta,
            )
            base = root / "real_latents" / "latents"
            path = base / clip[-2:] / f"{clip}.pt" if sharded else base / f"{clip}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(latent, path)
            latent_paths[clip], latent_samples[clip] = path, latent
            records.append(
                dict(
                    meta,
                    video_latent_shape=list(latent["video_latent"].shape),
                    audio_latent_shape=list(latent["audio_latent"].shape),
                )
            )
        records.extend(
            [
                dict(clip_id="short", skip="too_short_3.01"),
                dict(clip_id="other", num_frames=5, height=64, width=64, fps=24),
            ]
        )
        source_manifest = root / "real_latents" / "manifest_rank0.jsonl"
        source_manifest.write_text("".join(json.dumps(record) + "\n" for record in records))
        teacher = root / "teacher_latents"
        teacher.mkdir()
        (teacher / "00000007.pt").write_bytes(b"must never be read")
        return dict(
            prompt=prompt,
            condition=condition_path,
            mapping=mapping,
            manifest=source_manifest,
            latents=latent_paths,
            samples=latent_samples,
        )

    def test_ultra_video_source_order_and_raw_layout(self):
        for sharded in (False, True):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as folder:
                fixture = self._write_ultra_video_fixture(folder, sharded=sharded)
                before = torch.random.get_rng_state().clone()
                dataset = UltraVideoDataset(folder, num_frames=22)
                self.assertEqual(len(dataset), 2)
                with patch.object(torch, "load", wraps=torch.load) as load:
                    first, second = dataset[0], dataset[1]
                self.assertEqual(load.call_count, 4)
                for call in load.call_args_list:
                    self.assertNotIn("teacher_latents", str(call.args[0]))
                    self.assertTrue(call.kwargs["weights_only"])
                self.assertEqual((first["clip_id"], second["clip_id"]), ("b1", "a0"))
                self.assertEqual([row["clip_id"] for row in dataset.samples], ["b1", "a0"])
                self.assertNotIn("_seed", first)
                self.assertNotIn("_seed", second)
                self.assertEqual(first["caption_index"], 7)
                original = fixture["samples"]["b1"]
                positive = fixture["prompt"]["conditioning"]["positive"]
                for key, expected in (
                    ("video_latent", original["video_latent"]),
                    ("audio_latent", original["audio_latent"]),
                    ("prompt_embeds", positive["prompt_embeds"]),
                    ("text_token_tags", positive["text_token_tags"]),
                ):
                    self.assertEqual(first[key].dtype, expected.dtype)
                    torch.testing.assert_close(first[key], expected, rtol=0, atol=0)
                self.assertEqual(first["audio_latent"].shape, (2, 37, 3))
                self.assertEqual(first["prompt_embeds"].shape, (1, 6, 4))
                self.assertEqual(first["metadata"]["fps"], 24)
                packed = self._pack([first, second])
                self.assertEqual(packed.token_counts, ((6, 28, 74), (6, 28, 74)))
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                torch.rand(17)
                replay = self._pack([dataset[0], dataset[1]])
                for name, value in packed.model_inputs.items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(value, replay.model_inputs[name], rtol=0, atol=0)
                torch.testing.assert_close(packed.video_target, replay.video_target, rtol=0, atol=0)
                clean = patchify_video_latents(
                    first["video_latent"][None].float(), self.model.patch_size
                )
                row_t = packed.timestep[packed.timestep_indices][packed.video_indices[:28]]
                torch.testing.assert_close(
                    packed.hidden_states[:28] + (1 - row_t[:, None]) * packed.video_target[:28],
                    clean,
                    rtol=2e-5,
                    atol=2e-6,
                )
                with self.assertRaises(IndexError):
                    dataset[2]

    def test_ultra_video_rejects_missing_join_and_ambiguous_index(self):
        for invalid in ("mapping", "conflicting_mapping", "duplicate_clip", "condition", "latent"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as folder:
                fixture = self._write_ultra_video_fixture(folder)
                if invalid == "mapping":
                    fixture["mapping"].write_text(
                        json.dumps({"index": 7, "clip_ids": ["b1.mp4"]}) + "\n"
                    )
                elif invalid == "conflicting_mapping":
                    with fixture["mapping"].open("a") as stream:
                        stream.write(json.dumps({"index": 8, "clip_ids": ["a0.mp4"]}) + "\n")
                elif invalid == "duplicate_clip":
                    with fixture["manifest"].open("a") as stream:
                        stream.write(fixture["manifest"].read_text().splitlines()[0] + "\n")
                else:
                    (
                        fixture["condition"] if invalid == "condition" else fixture["latents"]["a0"]
                    ).unlink()
                if invalid in ("condition", "latent"):
                    dataset = UltraVideoDataset(folder, num_frames=22)
                    with self.assertRaises(FileNotFoundError):
                        dataset[1]
                else:
                    expected = dict(
                        mapping="missing caption mapping",
                        conflicting_mapping="conflicting caption",
                        duplicate_clip="duplicate clip_id",
                    )[invalid]
                    with self.assertRaisesRegex(ValueError, expected):
                        UltraVideoDataset(folder, num_frames=22)

    def test_ultra_video_payload_identity_and_model_conditions(self):
        for path in (None, ""):
            with self.subTest(path=path), self.assertRaises(ValueError):
                replace(self.data, path=path)
        for invalid in ("source_index", "clip_id", "audio_shape", "text_tags", "fps"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as folder:
                fixture = self._write_ultra_video_fixture(folder)
                if invalid in ("source_index", "text_tags"):
                    value = fixture["prompt"]
                    if invalid == "source_index":
                        value["source_index"] = 9
                    else:
                        value["conditioning"]["positive"]["text_token_tags"] = torch.zeros(
                            6, dtype=torch.long
                        )
                    torch.save(value, fixture["condition"])
                else:
                    value = fixture["samples"]["a0"]
                    if invalid == "clip_id":
                        value["meta"]["clip_id"] = "different"
                    elif invalid == "audio_shape":
                        value["audio_latent"] = value["audio_latent"].transpose(1, 2)
                    else:
                        value["meta"]["fps"] = 30
                        records = [
                            json.loads(line)
                            for line in fixture["manifest"].read_text().splitlines()
                        ]
                        for record in records:
                            if record["clip_id"] == "a0":
                                record["fps"] = 30
                        fixture["manifest"].write_text(
                            "".join(json.dumps(record) + "\n" for record in records)
                        )
                    torch.save(value, fixture["latents"]["a0"])
                dataset = UltraVideoDataset(folder, num_frames=22)
                expected = dict(
                    source_index="source_index",
                    clip_id="clip_id",
                    audio_shape="audio_latent shape",
                    text_tags="text-only",
                    fps="ultraVideo fps must be 24",
                )[invalid]
                if invalid == "text_tags":
                    raw = dataset[1]
                    with self.assertRaisesRegex(ValueError, expected):
                        self._pack([raw])
                else:
                    with self.assertRaisesRegex(ValueError, expected):
                        dataset[1]

    def test_ultra_video_checks_codec_geometry_after_manifest_identity(self):
        for invalid, metadata, message in (
            ("positive", {"height": 0}, "must be positive integers"),
            ("stride", {"width": 63}, "divisible by spatial stride 16"),
            ("chunk", {"num_frames": 23}, r"num_frames must be 17 \* n \+ 5"),
            ("video", {}, "video_latent shape does not match codec geometry"),
            ("audio", {}, "audio_latent must match stereo codec geometry"),
            ("stereo", {}, "audio_latent must match stereo codec geometry"),
        ):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as folder:
                fixture = self._write_ultra_video_fixture(folder, clips=(("a0", 0),))
                value = fixture["samples"]["a0"]
                value["meta"].update(metadata)
                if invalid == "video":
                    value["video_latent"] = value["video_latent"][:, :-1]
                elif invalid == "audio":
                    value["audio_latent"] = value["audio_latent"][:, :-1]
                elif invalid == "stereo":
                    value["audio_latent"] = value["audio_latent"][:1]
                torch.save(value, fixture["latents"]["a0"])
                # Keep manifest and payload consistent so the reader must check the codec itself.
                record = dict(
                    value["meta"],
                    video_latent_shape=list(value["video_latent"].shape),
                    audio_latent_shape=list(value["audio_latent"].shape),
                )
                fixture["manifest"].write_text(json.dumps(record) + "\n")
                dataset = UltraVideoDataset(folder, num_frames=record["num_frames"])
                with self.assertRaisesRegex(ValueError, message):
                    dataset[0]

    def test_multimodal_cache_requires_finite_positive_nonboolean_fps(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Unknown ultraVideo cache profile"):
                UltraVideoDataset(folder, cache_profile="wan22_refiner")
        for profile in ("wan22_preview",):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as folder:
                fixture = self._write_ultra_video_fixture(folder, clips=(("a0", 0),), frames=5)
                value = fixture["samples"]["a0"]
                value["meta"].update(
                    cache_profile=profile,
                    video_codec="wan2.2-ti2v-5b",
                    audio_codec="stable-audio-open-1.0",
                    text_encoder="qwen3.5-27b",
                    height=32,
                    width=32,
                    temporal_stride=4,
                )
                value["video_latent"] = torch.zeros(48, 2, 2, 2, dtype=torch.bfloat16)
                value["audio_latent"] = torch.zeros(1, 3, 64, dtype=torch.bfloat16)
                prompt = fixture["prompt"]
                prompt["text_encoder"] = "qwen3.5-27b"
                prompt["conditioning"]["positive"]["prompt_embeds"] = torch.zeros(
                    1, 6, 5120, dtype=torch.bfloat16
                )
                torch.save(prompt, fixture["condition"])
                for fps in (
                    24,
                    23.976,
                    True,
                    False,
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    0,
                    -1,
                    "24",
                    None,
                ):
                    with self.subTest(fps=fps):
                        value["meta"]["fps"] = fps
                        record = dict(
                            value["meta"],
                            video_latent_shape=list(value["video_latent"].shape),
                            audio_latent_shape=list(value["audio_latent"].shape),
                        )
                        torch.save(value, fixture["latents"]["a0"])
                        fixture["manifest"].write_text(json.dumps(record) + "\n")
                        dataset = UltraVideoDataset(folder, cache_profile=profile)
                        if type(fps) in (int, float) and fps in (24, 23.976):
                            self.assertEqual(dataset[0]["metadata"]["fps"], fps)
                        else:
                            # NaN fails payload identity first; also exercise the codec guard
                            # directly to ensure it rejects non-finite values independently.
                            with self.assertRaisesRegex(ValueError, "finite positive fps"):
                                _validate_multimodal_cache(record, value, profile)
                            with self.assertRaises(ValueError):
                                dataset[0]

    def test_batch_packs_the_audio_channels_in_each_sample(self):
        raw = make_dit_sample(0, self.model, self.geometry)
        samples = [dict(raw, audio_latent=raw["audio_latent"][:channels]) for channels in (1, 2)]
        batch = self._pack(samples)
        self.assertEqual(batch.token_counts, ((8, 28, 37), (8, 28, 74)))
        offset = 0
        for sample, channels in zip(samples, (1, 2)):
            count = 37 * channels
            indices = batch.audio_indices[offset : offset + count]
            positions = batch.position_ids[indices]
            expected_clock = (torch.arange(37, dtype=positions.dtype) + 8).repeat(channels)
            torch.testing.assert_close(positions[:, 0], expected_clock, rtol=0, atol=0)
            times = batch.timestep[batch.timestep_indices[indices]]
            clean = sample["audio_latent"].reshape(-1, self.model.audio_in_channels)
            torch.testing.assert_close(
                batch.audio_hidden_states[offset : offset + count]
                + (1 - times[:, None]) * batch.audio_target[offset : offset + count],
                clean,
                rtol=2e-5,
                atol=2e-6,
            )
            offset += count

    def test_ultra_video_shuffled_epochs_and_native_resume(self):
        from megatron.training.datasets.data_samplers import MegatronPretrainingSampler

        with tempfile.TemporaryDirectory() as folder:
            fixture = self._write_ultra_video_fixture(
                folder, clips=(("d3", 3), ("b1", 1), ("a0", 0), ("c2", 2)), frames=124
            )
            config = replace(self.data, path=folder)
            before = torch.random.get_rng_state().clone()
            train = build_dit_dataset(config, 12, seed=12, split=Split.train)
            self.assertIsInstance(train.source_dataset, UltraVideoDataset)
            self.assertEqual((len(train), len(train.source_dataset)), (12, 4))
            identities = [train[index]["clip_id"] for index in range(len(train))]
            physical = ["d3", "b1", "a0", "c2"]
            for start in range(0, 12, 4):
                self.assertCountEqual(identities[start : start + 4], physical)
            epochs = {tuple(identities[start : start + 4]) for start in (0, 4, 8)}
            self.assertGreater(len(epochs), 1)
            self.assertTrue(any(list(epoch) != physical for epoch in epochs))
            self.assertEqual([train[index]["_seed"] for index in range(12)], list(range(12, 24)))
            direct = self._pack([train[5]])
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            torch.rand(19)
            reconstructed = build_dit_dataset(config, 12, seed=12, split=Split.train)
            self.assertEqual([reconstructed[index]["clip_id"] for index in range(12)], identities)
            # The native sampler owns the consumed offset, including across shuffle epochs.
            sampler = MegatronPretrainingSampler(
                total_samples=len(reconstructed),
                consumed_samples=5,
                micro_batch_size=1,
                data_parallel_rank=0,
                data_parallel_size=1,
            )
            resumed = next(
                iter(
                    DataLoader(
                        reconstructed,
                        batch_sampler=sampler,
                        collate_fn=partial(
                            prepare_dit_batch, model_config=self.model, noise_config=self.noise
                        ),
                    )
                )
            )
            for key, tensor in direct.model_inputs.items():
                if isinstance(tensor, torch.Tensor):
                    torch.testing.assert_close(tensor, resumed.model_inputs[key], rtol=0, atol=0)
            torch.testing.assert_close(direct.video_target, resumed.video_target, rtol=0, atol=0)
            torch.testing.assert_close(direct.audio_target, resumed.audio_target, rtol=0, atol=0)
            same_clip = next(index for index in range(4, 8) if identities[index] == identities[0])
            self.assertFalse(
                torch.equal(
                    self._pack([train[0]]).hidden_states,
                    self._pack([train[same_clip]]).hidden_states,
                )
            )
            for split in (Split.valid, Split.test):
                with self.assertRaisesRegex(ValueError, "Cached DiT data supports training only"):
                    build_dit_dataset(config, 1, split=split)
            fixture["manifest"].write_text("")
            with self.assertRaisesRegex(ValueError, "No matching real clips found"):
                build_dit_dataset(config, 1, split=Split.train)

    def test_ultra_video_provider_supports_training_only(self):
        with tempfile.TemporaryDirectory() as folder:
            self._write_ultra_video_fixture(folder, frames=124)
            config = replace(self.data, path=folder)
            cfg = SimpleNamespace(
                data=config,
                model=SimpleNamespace(spec_metadata=lambda: get_minimax_h3_spec.metainfo),
                rng=SimpleNamespace(seed=12),
                validation=SimpleNamespace(full_validation=False, eval_iters=0),
            )
            with patch("megatron.training.global_vars.get_run_config", return_value=cfg):
                for requested in ((4, 3, 0), (4, 0, 3)):
                    with (
                        self.subTest(requested=requested),
                        self.assertRaisesRegex(
                            ValueError, "Cached DiT data supports training only"
                        ),
                    ):
                        train_valid_test_datasets_provider(requested)
                train, valid, test = train_valid_test_datasets_provider((4, 0, 0))
                self.assertEqual((len(train), len(train.source_dataset)), (4, 2))
                self.assertCountEqual([train[index]["clip_id"] for index in range(2)], ["a0", "b1"])
                self.assertIsNone(valid)
                self.assertIsNone(test)

    def test_published_workload_lengths(self):
        # Geometry only: no 33B model or large encoder feature tensor is allocated.
        for text_rows, anchors, expected in ((150, (), 29946), (1994, ("first", "last"), 33630)):
            positions, tags, vi, ai, ti, cond, _ = build_packed_sequence(
                torch.ones(text_rows, dtype=torch.long),
                32,
                46,
                80,
                178,
                (1, 2, 2),
                self.model.data_layout,
                anchors,
                audio_channels=2,
            )
            self.assertEqual(len(positions), expected)
            self.assertEqual(len(vi) - cond, 29440)
            self.assertEqual(len(ai), 356)
            self.assertEqual(cond, 1840 if anchors else 0)
            self.assertEqual(positions.dtype, torch.float64)
            self.assertEqual(positions[text_rows + cond, 0].item(), text_rows)


if __name__ == "__main__":
    unittest.main()
