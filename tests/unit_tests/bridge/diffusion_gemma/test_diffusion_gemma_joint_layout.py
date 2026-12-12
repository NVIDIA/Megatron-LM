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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_joint_layout.py
# Source license: Apache-2.0.

"""The single-pass layout reproduces HF DiffusionGemma's encoder and decoder passes."""

import pytest
import torch

from megatron.bridge.models.gemma.diffusion_gemma.joint_layout import (
    joint_attention_mask,
    joint_position_index,
)

pytestmark = pytest.mark.unit


def test_mask_blocks_clean_canvas_from_noisy_rows_and_limits_their_sliding_prefix():
    # Prompt of 4 (first is padding) + clean canvas of 2 + noisy canvas of 2, window 3.
    encoder_blocked = ~torch.tril(torch.ones(6, 6, dtype=torch.bool))[None, None]
    prompt_valid = torch.tensor([[False, True, True, True]])
    mask = joint_attention_mask(encoder_blocked, prompt_valid, canvas_length=2, sliding_window=3)
    sliding, full = mask[0, 0], mask[0, 1]
    # Full layers: noisy rows see the real prompt and every noisy key, never the clean canvas.
    assert full[6].tolist() == [True, False, False, False, True, True, False, False]
    # Sliding layers: noisy rows see only the last W - 1 = 2 prompt keys.
    assert sliding[7].tolist() == [True, True, False, False, True, True, False, False]
    # Encoder rows keep the encoder mask, plus the causal window on sliding layers.
    assert torch.equal(full[:6, :6], encoder_blocked[0, 0])
    assert sliding[5].tolist()[:6] == [True, True, True, False, False, False]
    assert full[:6, 6:].all()


def test_positions_reuse_the_canvas_offset_for_noisy_rows():
    assert joint_position_index(6, 4, 2).tolist() == [0, 1, 2, 3, 4, 5, 4, 5]
    assert joint_position_index(4, 4, 2).tolist() == [0, 1, 2, 3, 4, 5]


def _toy_hf_model():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.diffusion_gemma")
    from transformers.models.diffusion_gemma import (
        DiffusionGemmaConfig,
        DiffusionGemmaForBlockDiffusion,
    )

    config = DiffusionGemmaConfig(
        canvas_length=8,
        image_token_id=2000,
        boi_token_id=2001,
        eoi_token_id=2002,
        text_config={
            "vocab_size": 2048,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_global_key_value_heads": 1,
            "max_position_embeddings": 256,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "use_bidirectional_attention": "vision",
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 16,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1e6,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
            },
            "final_logit_softcapping": 30.0,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 64,
        },
    )
    for sub in (config, config.text_config, config.vision_config):
        sub._attn_implementation = "eager"
        sub._experts_implementation = "eager"  # grouped_mm has no float64 kernel
    torch.manual_seed(0)
    del transformers
    return DiffusionGemmaForBlockDiffusion(config).to(torch.float64).eval()


def _float64_softmax(monkeypatch):
    # HF's eager attention computes softmax in float32 even in a float64 model. The joint pass's wider masked rows
    # then round differently from the separate passes, platform-dependently; keep the reference in float64.
    softmax = torch.nn.functional.softmax

    def float64_softmax(x, dim=None, _stacklevel=3, dtype=None):
        return softmax(x, dim=dim, dtype=None if x.dtype == torch.float64 else dtype)

    monkeypatch.setattr(torch.nn.functional, "softmax", float64_softmax)


@pytest.mark.parametrize("with_clean,leak_clean", [(False, False), (True, False), (True, True)])
def test_one_pass_matches_hf_encoder_and_decoder(monkeypatch, with_clean, leak_clean):
    """Run [prompt ‖ clean ‖ noisy] through HF's own (tied) stack with the joint mask and positions.

    ``leak_clean`` lets the noisy rows see the clean target: the decoder comparison must then fail.
    """
    _float64_softmax(monkeypatch)
    model = _toy_hf_model()
    encoder, decoder = model.model.encoder, model.model.decoder
    text_config = model.config.text_config
    window, canvas_length, pad = (
        text_config.sliding_window,
        model.config.canvas_length,
        text_config.pad_token_id,
    )
    fill = torch.finfo(torch.float32).min  # HF's own mask fill, finite in its float32 softmax
    generator = torch.Generator().manual_seed(1)
    # Two left-padded prompts longer than the window.
    width, lengths = 14, (14, 9)
    prompt_ids = torch.full((2, width), pad)
    prompt_mask = torch.zeros((2, width), dtype=torch.long)
    for row, length in enumerate(lengths):
        prompt_ids[row, width - length :] = torch.randint(3, 1999, (length,), generator=generator)
        prompt_mask[row, width - length :] = 1
    canvas = torch.randint(3, 1999, (2, canvas_length), generator=generator)
    canvas_mask = torch.ones_like(canvas)
    canvas_mask[0, -3:] = 0
    noisy = torch.randint(3, 1999, (2, canvas_length), generator=generator)

    def encoder_inputs(ids, mask):
        positions = torch.arange(ids.shape[1])[None].expand_as(ids)
        masks = encoder.create_masks_for_generate(
            config=model.config,
            inputs_embeds=torch.empty((*ids.shape, 0)),
            attention_mask=mask.bool(),
            past_key_values=None,
            position_ids=positions,
            mm_token_type_ids=torch.zeros_like(ids),
        )
        return {"input_ids": ids, "attention_mask": masks, "position_ids": positions}

    def capture(module, store):
        return module.register_forward_pre_hook(
            lambda _m, args: store.update(h=args[0].detach().clone())
        )

    allowed = torch.cat((prompt_mask.bool(), torch.ones_like(noisy, dtype=torch.bool)), 1)
    prefix = prompt_mask[:, -(window - 1) :].bool()
    allowed_sliding = torch.cat((prefix, torch.ones_like(noisy, dtype=torch.bool)), 1)
    additive = lambda a: torch.zeros(a.shape, dtype=torch.float64).masked_fill(
        ~a, fill
    )  # noqa: E731
    decoder_masks = {
        "full_attention": additive(allowed[:, None, None, :].expand(-1, 1, canvas_length, -1)),
        "sliding_attention": additive(
            allowed_sliding[:, None, None, :].expand(-1, 1, canvas_length, -1)
        ),
    }
    prompt_inputs = encoder_inputs(prompt_ids, prompt_mask)
    with torch.no_grad():
        noisy_store, head_store = {}, {}
        hooks = [capture(decoder.layers[0], noisy_store), capture(model.lm_head, head_store)]
        model(
            **prompt_inputs,
            mm_token_type_ids=torch.zeros_like(prompt_ids),
            decoder_input_ids=noisy,
            decoder_attention_mask=decoder_masks,
        )
        for hook in hooks:
            hook.remove()
        if with_clean:
            segment = encoder_inputs(
                torch.cat((prompt_ids, canvas), 1), torch.cat((prompt_mask, canvas_mask), 1)
            )
            segment_valid = torch.cat((prompt_mask, canvas_mask), 1).bool()
        else:
            segment, segment_valid = prompt_inputs, prompt_mask.bool()
        segment_store = {}
        hook = capture(encoder.language_model.layers[0], segment_store)
        reference_segment = encoder(**segment, use_cache=False).last_hidden_state
        hook.remove()

        encoder_length = segment["input_ids"].shape[1]
        mask = joint_attention_mask(
            segment["attention_mask"]["full_attention"] < 0,
            prompt_mask.bool(),
            canvas_length,
            window,
        )
        if leak_clean:
            mask[:, :, encoder_length:, width:encoder_length] = False
        joint = encoder.language_model(
            inputs_embeds=torch.cat((segment_store["h"], noisy_store["h"]), 1),
            attention_mask={
                "sliding_attention": additive(~mask[:, 0:1]),
                "full_attention": additive(~mask[:, 1:2]),
            },
            position_ids=joint_position_index(encoder_length, width, canvas_length)[None].expand(
                2, -1
            ),
        ).last_hidden_state

    torch.testing.assert_close(
        joint[:, :encoder_length][segment_valid],
        reference_segment[segment_valid],
        rtol=0,
        atol=1e-12,
    )
    if leak_clean:
        assert (joint[:, encoder_length:] - head_store["h"]).abs().max() > 1e-3
    else:
        torch.testing.assert_close(joint[:, encoder_length:], head_store["h"], rtol=0, atol=1e-12)
