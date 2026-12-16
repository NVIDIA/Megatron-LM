# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/gemma_vl/test_gemma4_vl_modeling.py
# Source license: Apache-2.0.

"""Unit tests for Gemma4VLModel helpers (no GPU / Megatron distributed required)."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model import (
    Gemma4VLModel,
    _keep_hf_precision_buffers_in_fp32,
    _SimpleAudioEmbedder,
    _SimpleVisionEmbedder,
)

IMAGE_TOKEN_ID = 258_880


# ---------------------------------------------------------------------------
# Helpers to build a minimal Gemma4VLModel without actual GPU/Megatron init
# ---------------------------------------------------------------------------


def _make_model(image_token_id=IMAGE_TOKEN_ID, use_bidirectional_attention="vision"):
    """Build a Gemma4VLModel with all heavy dependencies mocked out."""
    config = Mock()
    config.image_token_id = image_token_id
    config.vision_config = Mock()
    config.text_config = Mock()
    config.text_config.use_bidirectional_attention = use_bidirectional_attention
    config.share_embeddings_and_output_weights = True
    config.sequence_parallel = False
    config._pg_collection = None

    # Patch out __init__ dependencies that require distributed env
    with (
        patch(
            "megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.AutoModel"
        ) as mock_am,
        patch.object(Gemma4VLModel, "_init_embed_vision"),
        patch.object(Gemma4VLModel, "config", config, create=True),
    ):
        mock_am.from_config.return_value = Mock()
        # Bypass MegatronModule.__init__ which needs distributed state
        model = object.__new__(Gemma4VLModel)
        model.config = config
        model.pre_process = True
        model.post_process = True
        model.vp_stage = None
    return model


def _tiny_audio_tower():
    """A tiny Transformers Gemma 4 audio encoder: 16 frames become 4 soft tokens."""
    from transformers import AutoModel
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig

    config = Gemma4AudioConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=16
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return AutoModel.from_config(config).eval()


def _padded_audio_batch():
    """Two clips of 8 and 16 valid frames padded to 16, as the processor returns them."""
    torch.manual_seed(1)
    input_features = torch.randn(2, 16, 128)
    input_features_mask = torch.tensor([[True] * 8 + [False] * 8, [True] * 16])
    return input_features, input_features_mask


# ---------------------------------------------------------------------------
# _compute_attention_mask
# ---------------------------------------------------------------------------


class TestComputeAttentionMask:
    """Test Gemma4VLModel._compute_attention_mask (pure tensor logic, CPU-only)."""

    IMAGE_TOKEN = IMAGE_TOKEN_ID
    TEXT_TOKEN = 1  # arbitrary non-image token

    def _make_ids(self, pattern: list[int]) -> torch.Tensor:
        """Build [1, seq_len] input_ids from a flat list."""
        return torch.tensor([pattern], dtype=torch.long)

    def test_pure_text_returns_causal_mask(self):
        """No image tokens: mask should be causal (lower-triangular)."""
        model = _make_model()
        seq = [self.TEXT_TOKEN] * 6
        input_ids = self._make_ids(seq)
        mask = model._compute_attention_mask(input_ids)

        assert mask is not None
        assert mask.shape == (1, 1, 6, 6)
        # causal: positions (i,j) are masked (True) where j > i
        # The returned mask is True where attention is BLOCKED
        for i in range(6):
            for j in range(6):
                expected_blocked = j > i
                assert (
                    mask[0, 0, i, j].item() == expected_blocked
                ), f"pos ({i},{j}): expected blocked={expected_blocked}, got {mask[0, 0, i, j].item()}"

    def test_image_block_gets_bidirectional_attention(self):
        """Image tokens within the same block should attend to each other bidirectionally."""
        model = _make_model()
        # Pattern: 2 text tokens, 3 image tokens, 2 text tokens
        seq = (
            [self.TEXT_TOKEN, self.TEXT_TOKEN]
            + [self.IMAGE_TOKEN] * 3
            + [self.TEXT_TOKEN, self.TEXT_TOKEN]
        )
        input_ids = self._make_ids(seq)
        mask = model._compute_attention_mask(input_ids)

        assert mask.shape == (1, 1, 7, 7)
        # Image positions 2, 3, 4 should attend to each other (bidirectional = not blocked)
        for i in range(2, 5):
            for j in range(2, 5):
                assert not mask[
                    0, 0, i, j
                ].item(), f"Image pos ({i},{j}) should be unblocked (bidirectional)"

    def test_image_block_stays_causal_when_bidirectional_attention_is_disabled(self):
        """Smaller Gemma 4 variants keep conventional causal attention for image tokens."""
        model = _make_model(use_bidirectional_attention=None)
        input_ids = self._make_ids([self.IMAGE_TOKEN, self.IMAGE_TOKEN])

        mask = model._compute_attention_mask(input_ids)

        assert mask[0, 0, 0, 1].item() is True

    def test_text_after_image_cannot_attend_back_to_image_beyond_causal(self):
        """Text token after image block uses causal attention (cannot look into future)."""
        model = _make_model()
        # 3 image tokens then 2 text tokens
        seq = [self.IMAGE_TOKEN] * 3 + [self.TEXT_TOKEN, self.TEXT_TOKEN]
        input_ids = self._make_ids(seq)
        mask = model._compute_attention_mask(input_ids)

        # Text token at pos 3 can look back to pos 0,1,2 (causal allows it), but pos 4 is blocked
        assert mask[0, 0, 3, 4].item() is True  # future token: blocked

    def test_two_separate_image_blocks(self):
        """Two distinct image blocks do not attend across blocks."""
        model = _make_model()
        # img_block_1 (pos 0-1), text (pos 2), img_block_2 (pos 3-4)
        seq = [
            self.IMAGE_TOKEN,
            self.IMAGE_TOKEN,
            self.TEXT_TOKEN,
            self.IMAGE_TOKEN,
            self.IMAGE_TOKEN,
        ]
        input_ids = self._make_ids(seq)
        mask = model._compute_attention_mask(input_ids)

        # Within block 1: positions 0,1 attend to each other
        assert not mask[0, 0, 0, 1].item(), "block1 pos 0→1 should be unblocked"
        assert not mask[0, 0, 1, 0].item(), "block1 pos 1→0 should be unblocked"

        # Within block 2: positions 3,4 attend to each other
        assert not mask[0, 0, 3, 4].item(), "block2 pos 3→4 should be unblocked"
        assert not mask[0, 0, 4, 3].item(), "block2 pos 4→3 should be unblocked"

        # Across blocks: block2 cannot attend back to block1 bidirectionally
        # (pos 3 looking at pos 0: this is causal, so it's allowed, but NOT because of bidirectional mask)
        # The key point: block1 CANNOT attend forward to block2 (causal blocks it)
        assert (
            mask[0, 0, 0, 3].item() is True
        ), "block1 pos 0 should be blocked from future block2 pos 3"

    @pytest.mark.parametrize("pre_process", [True, False])
    def test_image_attention_on_every_pipeline_stage(self, pre_process):
        """Later stages preserve image bidirectionality and text causality."""
        model = _make_model()
        model.pre_process = pre_process
        input_ids = self._make_ids(
            [self.TEXT_TOKEN, self.IMAGE_TOKEN, self.IMAGE_TOKEN, self.TEXT_TOKEN]
        )
        result = model._compute_attention_mask(input_ids)
        assert result[0, 0, 1, 2].item() is False
        assert result[0, 0, 0, 1].item() is True
        assert result[0, 0, 2, 3].item() is True

    def test_output_shape_batch_size_2(self):
        """Mask shape is [B, 1, S, S] for batch_size=2."""
        model = _make_model()
        seq = [self.TEXT_TOKEN, self.IMAGE_TOKEN, self.TEXT_TOKEN]
        input_ids = torch.tensor([seq, seq], dtype=torch.long)
        mask = model._compute_attention_mask(input_ids)
        assert mask.shape == (2, 1, 3, 3)

    def test_audio_tokens_follow_causal_mask(self):
        """Audio tokens do not receive image-style bidirectional attention."""
        model = _make_model()
        model.config.audio_token_id = 258_881
        seq = [model.config.audio_token_id, model.config.audio_token_id, self.TEXT_TOKEN]
        input_ids = self._make_ids(seq)

        mask = model._compute_attention_mask(input_ids)

        assert mask[0, 0, 0, 1].item() is True
        assert mask[0, 0, 1, 0].item() is False


class TestCallerAttentionMask:
    """The VL model keeps the caller's attention restrictions under its modality mask."""

    PAD, TEXT = 0, 7

    def _mask_reaching_language_model(self, input_ids, attention_mask):
        model = _make_model()
        model.config.audio_token_id = 258_881
        model.config.text_config.pad_token_id = self.PAD
        model.language_model = Mock()
        model.language_model.config = SimpleNamespace(
            scale_embeddings_by_hidden_size=False, hidden_size=4
        )
        batch_size, seq_len = input_ids.shape
        model.language_model.embedding.return_value = torch.zeros(seq_len, batch_size, 4)
        model.language_model.forward.return_value = torch.zeros(seq_len, batch_size, 8)

        Gemma4VLModel.forward(model, input_ids=input_ids, attention_mask=attention_mask)

        return model.language_model.forward.call_args.kwargs["attention_mask"]

    def test_left_padding_stays_blocked_while_the_image_block_stays_open(self):
        input_ids = torch.tensor([[self.PAD, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT]])
        padding = torch.tensor([[0, 1, 1, 1]])

        masks = self._mask_reaching_language_model(input_ids, padding)[0]

        # One mask per attention pattern: image blocks open, then causal.
        image, causal = masks
        for mask in (image, causal):
            # No real token sees the padding; the padded query still attends to itself.
            assert mask[1:, 0].all()
            assert not mask[0, 0]
            assert not mask[3, 1:].any()
        # The image tokens attend to each other in both directions, except in causal layers.
        assert not image[1, 2] and not image[2, 1]
        assert causal[1, 2] and not causal[2, 1]

    def test_explicit_mask_keeps_document_boundaries_and_blocked_keys(self):
        # Document A: text, image, image. Document B: text, text.
        input_ids = torch.tensor(
            [[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT, self.TEXT]]
        )
        document = torch.tensor([0, 0, 0, 1, 1])
        q = torch.arange(5)[:, None]
        k = torch.arange(5)[None, :]
        blocked = (k > q) | (document[:, None] != document[None, :])
        blocked[2, 1] = True  # the caller also blocks one key inside the image block

        image, causal = self._mask_reaching_language_model(input_ids, blocked[None, None])[0]

        for mask in (image, causal):
            assert mask[3:, :3].all()  # document B never sees document A
            # The image block never reopens a blocked key, and the block closes in both directions.
            assert mask[2, 1] and mask[1, 2]
            assert not mask[4, 3]  # attention within document B is unchanged

    def test_without_a_callers_mask_the_layers_get_the_image_block_mask_alone(self):
        input_ids = torch.tensor([[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT]])

        mask = self._mask_reaching_language_model(input_ids, None)

        assert mask.shape == (1, 1, 4, 4)
        assert not mask[0, 0, 1, 2]  # the image block is open

    @staticmethod
    def _masks_through_layers(monkeypatch, masks):
        """The masks each layer applies: dense sliding, dense global, TE sliding, TE global."""
        from megatron.bridge.models.gemma.modeling_gemma4 import model as modeling_gemma4
        from megatron.core.transformer.enums import AttnMaskType

        captured = []

        def capture(self, query, key, value, attention_mask, *args, **kwargs):
            captured.append(attention_mask[0, 0])
            return value

        def fake_init(self, **kwargs):
            self.attn_mask_type = kwargs["attn_mask_type"]
            self.scale_mask_softmax = SimpleNamespace(attn_mask_type=kwargs["attn_mask_type"])

        monkeypatch.setattr(modeling_gemma4.DotProductAttention, "__init__", fake_init)
        monkeypatch.setattr(modeling_gemma4.DotProductAttention, "forward", capture)
        monkeypatch.setattr(modeling_gemma4.TEDotProductAttention, "forward", capture)
        dense_config = SimpleNamespace(
            window_size=(511, 0),
            window_attn_skip_freq=["sliding_attention", "full_attention"],
            text_config=SimpleNamespace(use_bidirectional_attention="vision"),
        )
        qkv = torch.zeros(masks.shape[-1], 1, 1, 4)
        for layer_number in (1, 2):
            modeling_gemma4.Gemma4DotProductAttention(
                config=dense_config,
                layer_number=layer_number,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
            ).forward(qkv, qkv, qkv, masks)
        for image_bidirectional, window in ((True, 512), (False, None)):
            te_layer = object.__new__(modeling_gemma4.Gemma4TEDotProductAttention)
            te_layer._image_bidirectional_attention = image_bidirectional
            te_layer._left_window = window
            te_layer.forward(qkv, qkv, qkv, masks, AttnMaskType.causal)
        return captured

    def test_document_boundary_inside_an_image_run_stays_blocked_in_every_layer(self, monkeypatch):
        # Document A: text, image, image. Document B: image, text. One run of image tokens, 1-3,
        # crosses the boundary.
        input_ids = torch.tensor(
            [[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT]]
        )
        document = torch.tensor([0, 0, 0, 1, 1])
        q = torch.arange(5)[:, None]
        k = torch.arange(5)[None, :]
        blocked = (k > q) | (document[:, None] != document[None, :])

        masks = self._mask_reaching_language_model(input_ids, blocked[None, None])
        dense_sliding, dense_global, te_sliding, te_global = self._masks_through_layers(
            monkeypatch, masks
        )

        for sliding in (dense_sliding, te_sliding):
            # The boundary stays closed in both directions inside the image run.
            assert sliding[1, 3] and sliding[2, 3] and sliding[3, 1] and sliding[3, 2]
            # Image tokens of one document still attend to each other in both directions.
            assert not sliding[1, 2] and not sliding[2, 1]
        for global_mask in (dense_global, te_global):
            # Global layers stay causal, with the boundary blocked.
            assert global_mask[1, 2] and global_mask[3, 1]
            assert not global_mask[2, 1]

    def test_a_mask_that_places_image_attention_is_kept_in_every_layer(self, monkeypatch):
        input_ids = torch.tensor(
            [[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT]]
        )
        q = torch.arange(5)[:, None]
        k = torch.arange(5)[None, :]
        # The caller places the image attention itself: image token 1 sees image token 3 but not
        # image token 2, which may still see token 1. It also blocks key 0 for the last token.
        blocked = (k > q).clone()
        blocked[1, 3] = blocked[2, 3] = False
        blocked[4, 0] = True

        masks = self._mask_reaching_language_model(input_ids, blocked[None, None])
        dense_sliding, dense_global, te_sliding, te_global = self._masks_through_layers(
            monkeypatch, masks
        )

        for sliding in (dense_sliding, te_sliding):
            # The blocked later image key stays blocked; the permitted one stays open.
            assert sliding[1].tolist() == [False, False, True, False, True]
            assert not sliding[2, 1] and not sliding[2, 3]
            assert sliding[4, 0]
        for global_mask in (dense_global, te_global):
            # Global layers stay causal and keep the caller's blocked key.
            assert global_mask[1, 2] and global_mask[1, 3] and global_mask[4, 0]
            assert not global_mask[2, 1]

    @pytest.mark.parametrize(
        "attention_mask",
        [
            torch.ones(1, 5, dtype=torch.long),
            torch.tensor([[1, 1, 1, 1, 0]]),
            torch.ones(5, 5, dtype=torch.bool).triu(diagonal=1)[None, None],
        ],
        ids=["all-ones", "right-padding", "causal"],
    )
    def test_a_mask_restricting_no_earlier_key_keeps_the_default_mask(self, attention_mask):
        input_ids = torch.tensor([[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT, self.PAD]])

        mask = self._mask_reaching_language_model(input_ids, attention_mask)

        # The layers keep their default kernels: the image-block mask alone, as without a mask.
        torch.testing.assert_close(mask, self._mask_reaching_language_model(input_ids, None))

    @pytest.mark.parametrize(
        "attention_mask",
        [torch.zeros(1, 1, 4, 4), torch.ones(1, 3, dtype=torch.long)],
        ids=["additive-float", "wrong-length"],
    )
    def test_unsupported_mask_raises(self, attention_mask):
        input_ids = torch.tensor([[self.TEXT, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, self.TEXT]])

        with pytest.raises(ValueError, match="padding mask"):
            self._mask_reaching_language_model(input_ids, attention_mask)


class TestDenseAttentionImageMasks:
    """Dense Gemma 4 layers apply the VL mask as Hugging Face's create_masks_for_vision_model does."""

    @pytest.mark.parametrize("padded_first_key", [False, True], ids=["unpadded", "padded"])
    @pytest.mark.parametrize("layer_number", [1, 2])
    def test_dense_core_attention_matches_hf_per_layer_mask(
        self, monkeypatch, layer_number, padded_first_key
    ):
        from megatron.bridge.models.gemma.modeling_gemma4.model import (
            Gemma4DotProductAttention,
            stack_gemma4_layer_masks,
        )
        from megatron.core.transformer.enums import AttnMaskType

        sliding_window = 3
        image, text = IMAGE_TOKEN_ID, 1
        input_ids = torch.tensor(
            [[text, text, image, image, image, image, text, text, image, image, text]]
        )
        block_ids = torch.tensor([-1, -1, 0, 0, 0, 0, -1, -1, 1, 1, -1])
        vl_mask = _make_model()._compute_attention_mask(input_ids)
        # A caller restriction, such as left padding, survives both layer types.
        padding = torch.zeros(input_ids.shape[1], input_ids.shape[1], dtype=torch.bool)
        if padded_first_key:
            padding[1:, 0] = True
            causal = torch.ones_like(padding).triu(diagonal=1)
            vl_mask = stack_gemma4_layer_masks(vl_mask, (causal | padding)[None, None])

        captured = {}

        def fake_init(self, **kwargs):
            self.attn_mask_type = kwargs["attn_mask_type"]
            self.scale_mask_softmax = SimpleNamespace(attn_mask_type=kwargs["attn_mask_type"])

        monkeypatch.setattr(
            "megatron.bridge.models.gemma.modeling_gemma4.model.DotProductAttention.__init__",
            fake_init,
        )
        monkeypatch.setattr(
            "megatron.bridge.models.gemma.modeling_gemma4.model.DotProductAttention.forward",
            lambda self, q, k, v, mask, *args, **kwargs: captured.setdefault("mask", mask),
        )
        config = SimpleNamespace(
            window_size=(sliding_window - 1, 0),
            window_attn_skip_freq=["sliding_attention", "full_attention"],
            text_config=SimpleNamespace(use_bidirectional_attention="vision"),
        )
        attention = Gemma4DotProductAttention(
            config=config,
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
        )
        qkv = torch.zeros(input_ids.shape[1], 1, 1, 4)
        attention.forward(qkv, qkv, qkv, vl_mask)

        # Hugging Face: full attention is causal only; sliding attention is
        # AND(sliding window, OR(causal, same image block)).
        q = torch.arange(input_ids.shape[1])[:, None]
        k = torch.arange(input_ids.shape[1])[None, :]
        causal = k <= q
        same_image = (block_ids[:, None] == block_ids[None, :]) & (block_ids[:, None] >= 0)
        if layer_number == 1:
            hf_attends = (k > q - sliding_window) & (causal | same_image)
        else:
            hf_attends = causal
        torch.testing.assert_close(captured["mask"][0, 0], ~hf_attends | padding)


class TestHFPrecisionBuffers:
    def test_keep_hf_precision_buffers_in_fp32(self):
        class RopeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = object()
                self.rope_type = "default"
                self.attention_scaling = None
                self.register_buffer(
                    "inv_freq", torch.ones(2, dtype=torch.bfloat16), persistent=False
                )
                self.register_buffer(
                    "original_inv_freq", torch.ones(2, dtype=torch.bfloat16), persistent=False
                )

            def compute_default_rope_parameters(self, config, device):
                del config
                return torch.arange(2, device=device, dtype=torch.float32), 1.5

        class AudioPositionModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden_size = 4
                self.register_buffer(
                    "inv_timescales", torch.ones(1, 1, 2, dtype=torch.bfloat16), persistent=False
                )

        class SoftcapModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "softcap", torch.tensor(30.0, dtype=torch.bfloat16), persistent=False
                )

        module = torch.nn.Module()
        module.rope = RopeModule()
        module.audio_position = AudioPositionModule()
        module.softcap_module = SoftcapModule()

        _keep_hf_precision_buffers_in_fp32(module)

        assert module.rope.inv_freq.dtype == torch.float32
        assert module.rope.original_inv_freq.dtype == torch.float32
        assert module.rope.attention_scaling == 1.5
        assert module.audio_position.inv_timescales.dtype == torch.float32
        assert module.softcap_module.softcap.dtype == torch.float32


class TestFallbackEmbedders:
    def test_simple_vision_embedder_projects_to_text_hidden(self):
        embedder = _SimpleVisionEmbedder(vision_hidden=3, text_hidden=5, eps=1e-6)

        out = embedder(torch.ones(2, 4, 3))

        assert out.shape == (2, 4, 5)

    def test_simple_audio_embedder_projects_to_text_hidden(self):
        embedder = _SimpleAudioEmbedder(audio_proj_dim=3, text_hidden=5, eps=1e-6)

        out = embedder(torch.ones(2, 4, 3))

        assert out.shape == (2, 4, 5)


class TestScatterModalityFeatures:
    def test_scatter_modality_features_replaces_token_slots(self):
        model = _make_model()
        inputs = torch.zeros(1, 3, 4)
        input_ids = torch.tensor([[IMAGE_TOKEN_ID, 7, IMAGE_TOKEN_ID]])
        features = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]])

        out = model._scatter_modality_features(inputs, input_ids, features, IMAGE_TOKEN_ID, "image")

        torch.testing.assert_close(out[0, 0], features[0, 0])
        torch.testing.assert_close(out[0, 1], torch.zeros(4))
        torch.testing.assert_close(out[0, 2], features[0, 1])

    def test_scatter_modality_features_rejects_mismatched_counts(self):
        model = _make_model()
        inputs = torch.zeros(1, 3, 4)
        input_ids = torch.tensor([[IMAGE_TOKEN_ID, 7, IMAGE_TOKEN_ID]])
        features = torch.ones(1, 1, 4)

        with pytest.raises(ValueError, match="image token count mismatch"):
            model._scatter_modality_features(inputs, input_ids, features, IMAGE_TOKEN_ID, "image")

    def test_forward_scatters_audio_features(self):
        model = _make_model()
        model.config.audio_token_id = 258_881
        model.config.text_config.pad_token_id = 0
        model.language_model = Mock()
        model.language_model.config = SimpleNamespace(
            scale_embeddings_by_hidden_size=False, hidden_size=4
        )
        model.language_model.embedding.return_value = torch.zeros(3, 1, 4)
        model.language_model.forward.return_value = torch.zeros(3, 1, 8)
        model.audio_tower = Mock()
        model.get_audio_features = Mock(return_value=torch.full((1, 2, 4), 9.0))
        input_ids = torch.tensor([[model.config.audio_token_id, model.config.audio_token_id, 5]])

        Gemma4VLModel.forward(model, input_ids=input_ids, input_features=torch.ones(1, 8, 128))

        decoder_input = model.language_model.forward.call_args.kwargs["decoder_input"]
        assert decoder_input.shape == (3, 1, 4)
        torch.testing.assert_close(decoder_input[:2], torch.full((2, 1, 4), 9.0))
        torch.testing.assert_close(decoder_input[2], torch.zeros(1, 4))

    def test_forward_fills_audio_placeholders_with_valid_soft_tokens_only(self):
        model = _make_model()
        model.config.audio_token_id = 258_881
        model.config.text_config.pad_token_id = 0
        model.language_model = Mock()
        model.language_model.config = SimpleNamespace(
            scale_embeddings_by_hidden_size=False, hidden_size=4
        )
        model.language_model.embedding.return_value = torch.zeros(7, 1, 4)
        model.language_model.forward.return_value = torch.zeros(7, 1, 8)
        object.__setattr__(model, "audio_tower", _tiny_audio_tower())
        object.__setattr__(
            model, "embed_audio", _SimpleAudioEmbedder(audio_proj_dim=16, text_hidden=4, eps=1e-6)
        )
        input_features, input_features_mask = _padded_audio_batch()
        # The clips keep 2 and 4 of their 4 soft tokens each: six placeholders.
        input_ids = torch.tensor([[model.config.audio_token_id] * 6 + [5]])

        with torch.no_grad():
            Gemma4VLModel.forward(
                model,
                input_ids=input_ids,
                input_features=input_features,
                input_features_mask=input_features_mask,
            )
            encoded = model.audio_tower(
                input_features=input_features, attention_mask=input_features_mask
            )
            valid = model.embed_audio(encoded.last_hidden_state)[encoded.attention_mask]

        decoder_input = model.language_model.forward.call_args.kwargs["decoder_input"]
        assert valid.shape == (6, 4)
        torch.testing.assert_close(decoder_input[:6, 0], valid, rtol=0, atol=0)
        torch.testing.assert_close(decoder_input[6], torch.zeros(1, 4))

    def test_forward_scatters_sequence_parallel_decoder_input(self):
        model = _make_model()
        model.config.sequence_parallel = True
        model.config.audio_token_id = 258_881
        model.language_model = Mock()
        model.language_model.forward.return_value = "outputs"
        inputs_embeds = torch.ones(1, 2, 4)
        input_ids = torch.tensor([[7, 8]])
        calls = []

        def fake_scatter(tensor, *, group=None):
            assert group is None
            calls.append(tensor)
            return tensor + 1.0

        with patch(
            "megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.scatter_to_sequence_parallel_region",
            fake_scatter,
        ):
            out = Gemma4VLModel.forward(model, input_ids=input_ids, inputs_embeds=inputs_embeds)

        assert out == "outputs"
        torch.testing.assert_close(calls[0], inputs_embeds.transpose(1, 0).contiguous())
        torch.testing.assert_close(
            model.language_model.forward.call_args.kwargs["decoder_input"], calls[0] + 1.0
        )


class TestFeatureExtractionAndFreeze:
    class _Tower(torch.nn.Module):
        def __init__(self, output):
            super().__init__()
            self.output = output
            self.calls = []

        def forward(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(last_hidden_state=self.output)

    class _Embedder(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, x):
            return x + self.offset

    class _ParamHolder:
        def __init__(self):
            self.param = torch.nn.Parameter(torch.ones(1))

        def parameters(self):
            return [self.param]

    def test_get_image_features_runs_tower_and_embedder(self):
        model = _make_model()
        hidden = torch.ones(1, 2, 3)
        object.__setattr__(model, "vision_tower", self._Tower(hidden))
        object.__setattr__(model, "embed_vision", self._Embedder(offset=2.0))
        pixel_values = torch.zeros(1, 2, 3)
        image_position_ids = torch.zeros(1, 2, 2, dtype=torch.long)

        out = Gemma4VLModel.get_image_features(
            model, pixel_values, image_position_ids=image_position_ids
        )

        torch.testing.assert_close(out, hidden + 2.0)
        assert model.vision_tower.calls[-1]["pixel_values"] is pixel_values
        assert model.vision_tower.calls[-1]["pixel_position_ids"] is image_position_ids

    def test_get_audio_features_runs_tower_and_embedder(self):
        model = _make_model()
        hidden = torch.ones(1, 2, 3)
        object.__setattr__(model, "audio_tower", self._Tower(hidden))
        object.__setattr__(model, "embed_audio", self._Embedder(offset=3.0))
        input_features = torch.zeros(1, 8, 128)

        out = Gemma4VLModel.get_audio_features(model, input_features)

        torch.testing.assert_close(out, hidden + 3.0)
        assert model.audio_tower.calls[-1]["input_features"] is input_features
        assert model.audio_tower.calls[-1]["attention_mask"] is None

    def test_get_audio_features_keeps_only_valid_soft_tokens(self):
        model = _make_model()
        object.__setattr__(model, "audio_tower", _tiny_audio_tower())
        object.__setattr__(
            model, "embed_audio", _SimpleAudioEmbedder(audio_proj_dim=16, text_hidden=8, eps=1e-6)
        )
        input_features, input_features_mask = _padded_audio_batch()

        with torch.no_grad():
            out = Gemma4VLModel.get_audio_features(
                model, input_features, input_features_mask=input_features_mask
            )
            encoded = model.audio_tower(
                input_features=input_features, attention_mask=input_features_mask
            )
            projected = model.embed_audio(encoded.last_hidden_state)

        # Each clip has 4 soft tokens; the encoder marks 2 and 4 of them valid.
        assert encoded.attention_mask.sum(dim=-1).tolist() == [2, 4]
        assert out.shape == (6, 8)
        torch.testing.assert_close(out, projected[encoded.attention_mask], rtol=0, atol=0)

    def test_freeze_updates_requested_modules_only(self):
        model = SimpleNamespace(
            language_model=self._ParamHolder(),
            vision_tower=self._ParamHolder(),
            embed_vision=self._ParamHolder(),
            audio_tower=self._ParamHolder(),
            embed_audio=self._ParamHolder(),
        )

        Gemma4VLModel.freeze(
            model,
            freeze_language_model=True,
            freeze_vision_model=False,
            freeze_vision_projection=True,
            freeze_audio_model=True,
            freeze_audio_projection=False,
        )

        assert model.language_model.param.requires_grad is False
        assert model.vision_tower.param.requires_grad is True
        assert model.embed_vision.param.requires_grad is False
        assert model.audio_tower.param.requires_grad is False
        assert model.embed_audio.param.requires_grad is True

    def test_freeze_ignores_requested_but_missing_optional_modules(self):
        model = SimpleNamespace(language_model=self._ParamHolder())

        Gemma4VLModel.freeze(
            model,
            freeze_language_model=True,
            freeze_vision_model=True,
            freeze_vision_projection=True,
            freeze_audio_model=True,
            freeze_audio_projection=True,
        )

        assert model.language_model.param.requires_grad is False


# ---------------------------------------------------------------------------
# Construction by a builder
# ---------------------------------------------------------------------------


class TestBuilderConstruction:
    def test_builder_supplies_language_model_and_process_groups(self):
        """A builder passes a transformer config, which has no provide_language_model()."""
        config = SimpleNamespace(
            vision_config=Mock(),
            text_config=Mock(),
            audio_config=None,
            params_dtype=None,
            sequence_parallel=False,
        )
        language_model = Mock()
        language_model.share_embeddings_and_output_weights = True
        build_language_model = Mock(return_value=language_model)
        pg_collection = SimpleNamespace(tp="tp-group")

        with (
            patch("megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.AutoModel"),
            patch(
                "megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.hook_hf_module_setattr_for_tp_grad_sync"
            ),
            patch.object(Gemma4VLModel, "_init_embed_vision"),
        ):
            model = Gemma4VLModel(
                config,
                pre_process=True,
                post_process=False,
                vp_stage=None,
                build_language_model=build_language_model,
                pg_collection=pg_collection,
            )

        build_language_model.assert_called_once_with(
            pre_process=True, post_process=False, vp_stage=None
        )
        assert model.language_model is language_model
        assert model.share_embeddings_and_output_weights is True
        assert model.pg_collection is pg_collection

    def test_forward_uses_the_builder_process_groups(self):
        model = _make_model()
        model.config.sequence_parallel = True
        model.config.audio_token_id = None
        model.pg_collection = SimpleNamespace(tp="tp-group")
        model.language_model = Mock()
        model.language_model.forward.return_value = "outputs"
        groups = {}

        def fake_slice(**kwargs):
            groups["cp"] = kwargs["pg_collection"]
            return (
                kwargs[name]
                for name in (
                    "inputs_embeds",
                    "labels",
                    "loss_mask",
                    "position_ids",
                    "attention_mask",
                )
            )

        def fake_scatter(tensor, *, group=None):
            groups["tp"] = group
            return tensor

        with (
            patch(
                "megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.slice_batch_for_context_parallel",
                fake_slice,
            ),
            patch(
                "megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model.scatter_to_sequence_parallel_region",
                fake_scatter,
            ),
        ):
            Gemma4VLModel.forward(
                model, input_ids=torch.tensor([[7, 8]]), inputs_embeds=torch.ones(1, 2, 4)
            )

        assert groups == {"cp": model.pg_collection, "tp": "tp-group"}
