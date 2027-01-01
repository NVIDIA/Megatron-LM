# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU coverage for mixed-modality Thinker inputs."""

import unittest

import torch

from megatron.bridge.models.qwen.qwen3_omni.modeling.media import VisualFeatures, merge_media


class TestThinkerMedia(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[1, 11, 10, 12, 11], [10, 1, 12, 10, 1]])
        self.text = torch.arange(40.0).reshape(2, 5, 4).requires_grad_()
        self.image = torch.arange(12.0).view(3, 4).requires_grad_()
        self.video = torch.arange(20.0, 28.0).view(2, 4).requires_grad_()
        self.audio = torch.arange(40.0, 48.0).view(2, 4).requires_grad_()
        self.ids_by_type = dict(image_id=10, video_id=11, audio_id=12)
        self.features = dict(
            image=VisualFeatures(self.image, (self.image * 2, self.image * 3)),
            video=VisualFeatures(self.video, (self.video * 2, self.video * 3)),
            audio=self.audio,
        )

    def test_interleaved_rows_and_gradients(self):
        inputs, mask, stack = merge_media(self.ids, self.text, **self.ids_by_type, **self.features)
        torch.testing.assert_close(mask, (self.ids == 10) | (self.ids == 11))
        expected = torch.stack(
            [self.video[0], self.image[0], self.video[1], self.image[1], self.image[2]]
        )
        torch.testing.assert_close(inputs[mask], expected)
        torch.testing.assert_close(inputs[self.ids == 12], self.audio)
        torch.testing.assert_close(stack[0], 2 * expected)
        torch.testing.assert_close(stack[1], 3 * expected)
        (inputs.sum() + stack[0].sum() + stack[1].sum()).backward()
        for features in (self.image, self.video):
            torch.testing.assert_close(features.grad, torch.full_like(features, 6))
        torch.testing.assert_close(self.audio.grad, torch.ones_like(self.audio))
        torch.testing.assert_close(
            self.text.grad, (self.ids == 1).unsqueeze(-1).expand_as(self.text).float()
        )

    def test_missing_and_misaligned_media(self):
        for changes in (
            dict(video=None),
            dict(audio=self.audio[:1]),
            dict(audio=self.audio[:, :3]),
            dict(image=VisualFeatures(self.image, (self.video,))),
            dict(video=VisualFeatures(self.video, ())),
            dict(audio_id=10),
        ):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                merge_media(self.ids, self.text, **(self.ids_by_type | self.features | changes))

    def test_single_modality(self):
        for kind in ("image", "video", "audio"):
            token = self.ids_by_type[kind + "_id"]
            ids = torch.where(self.ids == token, token, 1)
            out, mask, stack = merge_media(self.ids, self.text, **self.ids_by_type, **self.features)
            mixed = out
            out, mask, stack = merge_media(
                ids, self.text, **self.ids_by_type, **{kind: self.features[kind]}
            )
            torch.testing.assert_close(out[ids == token], mixed[ids == token])
            torch.testing.assert_close(out[ids == 1], self.text[ids == 1])
            if kind == "audio":
                self.assertIsNone(mask)
                self.assertIsNone(stack)
            else:
                torch.testing.assert_close(mask, ids == token)
                self.assertEqual(len(stack), 2)

    def test_text_only(self):
        out, mask, stack = merge_media(torch.ones_like(self.ids), self.text, **self.ids_by_type)
        torch.testing.assert_close(out, self.text)
        self.assertIsNone(mask)
        self.assertIsNone(stack)
