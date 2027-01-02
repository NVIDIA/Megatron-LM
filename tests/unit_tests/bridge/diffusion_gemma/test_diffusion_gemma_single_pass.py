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

"""DiffusionGemma's single-pass forward on a built toy model.

The single pass must reproduce ``encode()`` followed by ``decode()``, and full activation recompute must
leave its gradients unchanged: recompute replays the same function, with nothing outside its inputs.
"""

import pytest
import torch

pytestmark = pytest.mark.unit

_CANVAS = 8
_WINDOW = 8


def _hf_config():
    pytest.importorskip("transformers.models.diffusion_gemma")
    from transformers.models.diffusion_gemma import DiffusionGemmaConfig

    return DiffusionGemmaConfig(
        canvas_length=_CANVAS,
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
            "sliding_window": _WINDOW,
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


@pytest.fixture
def model_parallel():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA model construction")
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()


def _build(recompute: bool, **overrides):
    from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_bridge import (
        DiffusionGemmaBridge,
    )
    from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_builder import (
        DiffusionGemmaModelBuilder,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
    config.gradient_accumulation_fusion = False
    config.params_dtype = torch.float32
    config.bf16 = False
    config.autocast_dtype = torch.float32
    config.hidden_dropout = 0.0
    config.attention_dropout = 0.0
    if recompute:
        config.recompute_granularity = "full"
        config.recompute_method = "uniform"
        config.recompute_num_layers = 1
    for name, value in overrides.items():
        setattr(config, name, value)
    config.finalize()
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(42)
    model = DiffusionGemmaModelBuilder(config).build_model(
        ProcessGroupCollection.use_mpu_process_groups()
    )
    return model.cuda()


def _inputs():
    generator = torch.Generator().manual_seed(1)
    width, lengths = 12, (12, 7)  # left-padded prompts, longer than the sliding window
    prompt = torch.zeros((2, width), dtype=torch.long)
    prompt_mask = torch.zeros((2, width), dtype=torch.bool)
    for row, length in enumerate(lengths):
        prompt[row, width - length :] = torch.randint(3, 1999, (length,), generator=generator)
        prompt_mask[row, width - length :] = True
    noisy = torch.randint(3, 1999, (2, _CANVAS), generator=generator)
    clean = torch.randint(3, 1999, (2, _CANVAS), generator=generator)
    clean_mask = torch.ones_like(clean, dtype=torch.bool)
    clean_mask[0, -3:] = False
    return {
        name: tensor.cuda()
        for name, tensor in dict(
            input_ids=prompt,
            encoder_attention_mask=prompt_mask,
            decoder_input_ids=noisy,
            mm_token_type_ids=torch.zeros_like(prompt),
            encoder_target_ids=clean,
            encoder_target_mask=clean_mask,
        ).items()
    }


def test_single_pass_matches_encode_then_decode(model_parallel):
    model = _build(recompute=False).eval()
    inputs = _inputs()
    with torch.no_grad():
        joint = model(**{k: v for k, v in inputs.items() if not k.startswith("encoder_target")})
        encoded = model.encode(
            input_ids=inputs["input_ids"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
            attention_mask=inputs["encoder_attention_mask"],
            return_key_values=True,
        )
        logits = model.decode(
            inputs["decoder_input_ids"],
            encoded.key_values,
            encoder_length=inputs["input_ids"].shape[1],
            encoder_attention_mask=inputs["encoder_attention_mask"],
        )
    valid = inputs["encoder_attention_mask"]
    # Transformer Engine runs FP32 GEMMs in TF32, and the two paths run the canvas rows through GEMMs of
    # different shapes, so they agree to TF32 rounding (~1e-3) rather than FP32. A mask read with the
    # wrong per-layer meaning moves outputs by ~1.
    torch.testing.assert_close(
        joint.encoder_last_hidden_state[valid],
        encoded.last_hidden_state[valid],
        rtol=5e-3,
        atol=5e-3,
    )
    torch.testing.assert_close(joint.logits, logits, rtol=5e-3, atol=5e-3)


def _image_inputs():
    """One prompt with a 16x16 image (4 soft tokens) between text tokens, longer than the window."""
    image = torch.linspace(-1.0, 1.0, 3 * 16 * 16).reshape(3, 4, 4, 4, 4)  # c, ph, p, pw, p
    pixel_values = image.permute(1, 3, 2, 4, 0).reshape(1, 16, 48)
    grid_x, grid_y = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="xy")
    input_ids = torch.tensor([[2, 17, 2001, 2000, 2000, 2000, 2000, 2002, 44, 91, 105, 106]])
    generator = torch.Generator().manual_seed(2)
    return {
        name: tensor.cuda()
        for name, tensor in dict(
            input_ids=input_ids,
            encoder_attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
            mm_token_type_ids=(input_ids == 2000).long(),
            pixel_values=pixel_values,
            image_position_ids=torch.stack((grid_x, grid_y), dim=-1).reshape(1, 16, 2),
            decoder_input_ids=torch.randint(3, 1999, (1, _CANVAS), generator=generator),
        ).items()
    }


@pytest.mark.parametrize("global_image_attention", [True, False])
def test_single_pass_matches_encode_then_decode_with_an_image(
    model_parallel, global_image_attention
):
    # Global layers open the image block only with global_image_bidirectional_attention.
    model = _build(
        recompute=False, global_image_bidirectional_attention=global_image_attention
    ).eval()
    inputs = _image_inputs()
    with torch.no_grad():
        joint = model(**inputs)
        encoded = model.encode(
            input_ids=inputs["input_ids"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
            pixel_values=inputs["pixel_values"],
            image_position_ids=inputs["image_position_ids"],
            attention_mask=inputs["encoder_attention_mask"],
            return_key_values=True,
        )
        logits = model.decode(
            inputs["decoder_input_ids"],
            encoded.key_values,
            encoder_length=inputs["input_ids"].shape[1],
            encoder_attention_mask=inputs["encoder_attention_mask"],
        )
    # TF32 rounding, as in test_single_pass_matches_encode_then_decode.
    torch.testing.assert_close(
        joint.encoder_last_hidden_state, encoded.last_hidden_state, rtol=5e-3, atol=5e-3
    )
    torch.testing.assert_close(joint.logits, logits, rtol=5e-3, atol=5e-3)


def test_clean_targets_do_not_change_the_noisy_canvas(model_parallel):
    # The clean canvas shares the pass (and, with per-token routing, nothing else) with the noisy
    # canvas: other targets change the encoder loss, not the noisy logits.
    model = _build(recompute=False).eval()
    inputs = _inputs()
    other_targets = torch.flip(inputs["encoder_target_ids"], dims=(1,))
    with torch.no_grad():
        output = model(**inputs)
        other = model(**dict(inputs, encoder_target_ids=other_targets))
    assert not torch.equal(output.encoder_loss, other.encoder_loss)
    # Expert GEMMs see other token counts per expert, so the logits agree to TF32 rounding.
    torch.testing.assert_close(other.logits, output.logits, rtol=5e-3, atol=5e-3)


def test_recipe_ddp_trains_an_image_step_then_a_text_only_step(model_parallel):
    # A text-only microbatch leaves the trainable vision tower without gradients. With the
    # recipe's DDP settings (no overlapped reduction, as in Megatron Bridge's recipe), the
    # gradient sync still finishes after a step whose buckets all saw gradients.
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig

    module = _build(recompute=False).train()
    assert any(p.requires_grad for p in module.vision_tower.parameters())
    model = DistributedDataParallel(
        module.config, ddp_config=DistributedDataParallelConfig(), module=module
    )
    image, text = _image_inputs(), _inputs()
    for inputs in (image, text):
        model.zero_grad_buffer()
        output = model(**inputs)
        loss = output.logits.float().logsumexp(-1).mean()
        if output.encoder_loss is not None:
            loss = loss + output.encoder_loss
        loss.backward()
        model.finish_grad_sync()
    vision_grads = [p.main_grad for p in module.vision_tower.parameters() if p.requires_grad]
    assert all(not grad.any() for grad in vision_grads)  # the text step's vision gradients


def test_full_recompute_leaves_gradients_unchanged(model_parallel):
    grads = []
    reference_state = None
    for recompute in (False, True):
        model = _build(recompute=recompute).train()
        if reference_state is None:
            reference_state = {
                k: v.clone() if torch.is_tensor(v) else v for k, v in model.state_dict().items()
            }
        else:
            model.load_state_dict(reference_state)
        output = model(**_inputs())
        loss = output.logits.float().logsumexp(-1).mean() + output.encoder_loss
        loss.backward()
        grads.append(
            {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
        )
        assert grads[-1], "no parameter received a gradient"
        del model
    plain, recomputed = grads
    assert plain.keys() == recomputed.keys()
    for layer in (0, 1):  # one sliding and one full-attention layer
        assert f"language_model.decoder.layers.{layer}.self_attention.linear_qkv.weight" in plain
    # The decoder's attention reaches the prompt's keys and values only through the joint mask, so the
    # replay sees them: every layer's attention weights get the same gradient as without recompute.
    for name in plain:
        torch.testing.assert_close(recomputed[name], plain[name], rtol=1e-5, atol=1e-7, msg=name)
