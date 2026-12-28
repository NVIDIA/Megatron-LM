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

# The toy model and parity inputs are adapted from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/examples/models/diffusion_gemma/toy_parity.py
# Source license: Apache-2.0.

"""GPU checks of the DiffusionGemma builder path on a two-layer toy checkpoint.

The exact HF -> Megatron -> HF weight round trip, the block-diffusion forward (the encoder's
hidden states and the decoder's logits) against Hugging Face in FP32, the gradients with and
without activation recompute, and a training step's loss and gradients at TP=2 with sequence
parallelism against TP=1.
"""

from pathlib import Path

import pytest
import torch

from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
)
from megatron.bridge.models.gemma.diffusion_gemma.modeling_diffusion_gemma.model import (
    DiffusionGemmaModel,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.unit

_ROUTER_WEIGHT_SCALE = 16.0


def _toy_config(dtype: torch.dtype = torch.float32):
    """A tiny, two-layer version of the public multimodal architecture.

    The bridge takes the model's parameter dtype from the text config, as the release declares it.
    """
    from transformers import DiffusionGemmaConfig

    dtype_name = str(dtype).removeprefix("torch.")
    config = DiffusionGemmaConfig(
        architectures=["DiffusionGemmaForBlockDiffusion"],
        dtype=dtype_name,
        image_token_id=2000,
        boi_token_id=2001,
        eoi_token_id=2002,
        canvas_length=16,
        text_config={
            "vocab_size": 2048,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "global_head_dim": 128,
            "num_global_key_value_heads": 2,
            "max_position_embeddings": 4096,
            "sliding_window": 16,
            "layer_types": ["sliding_attention", "full_attention"],
            "use_bidirectional_attention": "vision",
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 64,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
            },
            "final_logit_softcapping": 30.0,
            "dtype": dtype_name,
        },
        vision_config={
            "model_type": "gemma4_vision",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 256,
            "standardize": True,
            "dtype": dtype_name,
        },
    )
    for sub_config in (config, config.text_config, config.vision_config):
        sub_config._attn_implementation = "eager"
    return config


def _toy_model(dtype: torch.dtype):
    """A seeded toy model whose router top-k choices sit well clear of ties."""
    from transformers import DiffusionGemmaForBlockDiffusion

    torch.manual_seed(1234)
    model = DiffusionGemmaForBlockDiffusion(_toy_config(dtype))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("router.proj.weight"):
                param.mul_(_ROUTER_WEIGHT_SCALE)
    return model.to(dtype)


def _saved_tensors(path):
    """Load every tensor of a saved Hugging Face checkpoint."""
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        tensors.update(load_file(shard))
    return tensors


def _text_case() -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([[2, 17, 44, 91, 105, 333, 777, 1024, 1500, 7, 8, 9]])
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(input_ids.shape[1])[None],
        "mm_token_type_ids": torch.zeros_like(input_ids),
    }


def _image_case(config) -> dict[str, torch.Tensor]:
    """An image between text tokens, in the model's patch layout; 12 tokens long."""
    patch_size = config.vision_config.patch_size
    pooling = config.vision_config.pooling_kernel_size
    image = torch.linspace(-1.0, 1.0, 3 * 16 * 16).reshape(3, 16, 16)
    patches_height = image.shape[1] // patch_size
    patches_width = image.shape[2] // patch_size
    pixel_values = image.reshape(3, patches_height, patch_size, patches_width, patch_size)
    pixel_values = pixel_values.permute(1, 3, 2, 4, 0).reshape(
        1, patches_height * patches_width, -1
    )
    grid_x, grid_y = torch.meshgrid(
        torch.arange(patches_width), torch.arange(patches_height), indexing="xy"
    )
    image_position_ids = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
    soft_tokens = pixel_values.shape[1] // pooling**2
    input_ids = torch.tensor(
        [
            [
                2,
                17,
                config.boi_token_id,
                *([config.image_token_id] * soft_tokens),
                config.eoi_token_id,
                44,
                91,
                105,
                106,
            ]
        ]
    )
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(input_ids.shape[1])[None],
        "mm_token_type_ids": (input_ids == config.image_token_id).long(),
        "pixel_values": pixel_values,
        "image_position_ids": image_position_ids,
    }


def _hf_encoder_mask(hf_model, inputs: dict[str, torch.Tensor]):
    """Hugging Face's vision-aware encoder masks, passed explicitly as Megatron Bridge does."""
    return hf_model.model.encoder.create_masks_for_generate(
        config=hf_model.config,
        inputs_embeds=torch.empty(
            (*inputs["input_ids"].shape, 0), device=inputs["input_ids"].device
        ),
        attention_mask=inputs["attention_mask"].bool(),
        past_key_values=None,
        position_ids=inputs["position_ids"],
        mm_token_type_ids=inputs["mm_token_type_ids"],
    )


def _relative_l2(reference: torch.Tensor, actual: torch.Tensor) -> float:
    reference = reference.float()
    return float((reference - actual.float()).norm() / reference.norm().clamp_min(1e-12))


def _min_token_cosine(reference: torch.Tensor, actual: torch.Tensor) -> float:
    reference = reference.float().reshape(-1, reference.shape[-1])
    actual = actual.float().reshape(-1, actual.shape[-1])
    return float(torch.nn.functional.cosine_similarity(reference, actual, dim=-1).min())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestDiffusionGemmaWeightRoundTrip:
    """HF -> Megatron -> HF weight round trip through the DiffusionGemma builder."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(("tp", "ep"), [(1, 1), (2, 1), (1, 2)], ids=["tp1", "tp2", "ep2"])
    def test_hf_weights_round_trip_exactly(self, tmp_path_dist_ckpt, tp, ep):
        from megatron.bridge.models import AutoBridge
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        if Utils.world_size % (tp * ep):
            pytest.skip(f"Needs a world size divisible by TP={tp} x EP={ep}.")
        Utils.initialize_model_parallel(tp, 1, expert_model_parallel_size=ep)
        model_parallel_cuda_manual_seed(0)
        hf_model = _toy_model(torch.bfloat16)

        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        with TempNamedDir(tmp_path_dist_ckpt / f"diffusion_gemma_tp{tp}_ep{ep}") as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            expected = _saved_tensors(hf_path)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.transformer.tensor_model_parallel_size = tp
            model_config.transformer.expert_model_parallel_size = ep
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = {
                name: tensor
                for name, tensor in bridge.export_hf_weights(models, cpu=True, show_progress=False)
            }

        from megatron.core.utils import unwrap_model

        assert type(models[0].model_config) is DiffusionGemmaModelConfig
        assert type(unwrap_model(models[0])) is DiffusionGemmaModel
        # The tied text stack is stored once in Megatron; the export restores both HF copies.
        assert "model.encoder.language_model.layers.1.layer_scalar" in expected
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestDiffusionGemmaForwardMatchesHF:
    """The block-diffusion forward against Hugging Face's eager FP32 implementation.

    Transformer Engine runs FP32 GEMMs in TF32 unless NVIDIA_TF32_OVERRIDE=0 is set for the whole
    process, so the tolerances leave room for TF32 rounding: on H100 the relative L2 differences
    are up to 1e-3 with TF32, and about 2e-6 without. The toy's scaled router keeps TF32 rounding
    from flipping an expert choice.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2-sp"])
    def test_encoder_and_decoder_match_hf_fp32(self, tmp_path_dist_ckpt, tp):
        from transformers import DiffusionGemmaForBlockDiffusion

        from megatron.bridge.models import AutoBridge
        from megatron.core.transformer.enums import AttnBackend
        from megatron.core.utils import unwrap_model
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        if Utils.world_size % tp:
            pytest.skip(f"Needs a world size divisible by TP={tp}.")
        Utils.initialize_model_parallel(tp, 1)
        model_parallel_cuda_manual_seed(0)
        config = _toy_config()

        with TempNamedDir(tmp_path_dist_ckpt / f"diffusion_gemma_parity_tp{tp}") as hf_path:
            if torch.distributed.get_rank() == 0:
                _toy_model(torch.float32).save_pretrained(hf_path)
            torch.distributed.barrier()
            hf_model = (
                DiffusionGemmaForBlockDiffusion.from_pretrained(
                    hf_path,
                    dtype=torch.float32,
                    attn_implementation="eager",
                    experts_implementation="eager",
                )
                .cuda()
                .eval()
            )
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tp
            model_config.sequence_parallel = tp > 1
            model_config.params_dtype = torch.float32
            model_config.bf16 = False
            model_config.attention_backend = AttnBackend.unfused
            model = unwrap_model(bridge.get_model(model_config, wrap_with_ddp=False)[0]).eval()

        decoder_ids = torch.tensor(
            [[5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 102, 303, 707]],
            device="cuda",
        )
        vocab_size = config.text_config.vocab_size
        self_conditioning_logits = torch.linspace(
            -2, 2, decoder_ids.numel() * vocab_size, device="cuda"
        ).reshape(1, decoder_ids.shape[1], vocab_size)
        for case_name, raw_inputs in {"text": _text_case(), "image": _image_case(config)}.items():
            inputs = {key: value.cuda() for key, value in raw_inputs.items()}
            prompt_length = inputs["input_ids"].shape[1]
            hf_inputs = {
                key: inputs[key]
                for key in (
                    "input_ids",
                    "position_ids",
                    "mm_token_type_ids",
                    "pixel_values",
                    "image_position_ids",
                )
                if key in inputs
            }
            with torch.no_grad():
                hf_masks = _hf_encoder_mask(hf_model, inputs)
                hf_encoder = hf_model.model.encoder(
                    **hf_inputs, attention_mask=hf_masks, use_cache=False
                ).last_hidden_state
                encoder = model.encode(
                    input_ids=inputs["input_ids"],
                    position_ids=inputs["position_ids"],
                    pixel_values=inputs.get("pixel_values"),
                    image_position_ids=inputs.get("image_position_ids"),
                    mm_token_type_ids=inputs["mm_token_type_ids"],
                ).last_hidden_state
            assert _relative_l2(hf_encoder, encoder) < 1e-2, case_name
            assert _min_token_cosine(hf_encoder, encoder) > 0.9999, case_name

            for sc_logits in (None, self_conditioning_logits):
                with torch.no_grad():
                    hf_logits = hf_model(
                        **hf_inputs,
                        attention_mask=hf_masks,
                        decoder_input_ids=decoder_ids,
                        self_conditioning_logits=sc_logits,
                        decoder_attention_mask=torch.ones(
                            (1, prompt_length + decoder_ids.shape[1]),
                            device="cuda",
                            dtype=torch.long,
                        ),
                        decoder_position_ids=torch.arange(
                            prompt_length, prompt_length + decoder_ids.shape[1], device="cuda"
                        )[None],
                    ).logits
                    output = model(
                        input_ids=inputs["input_ids"],
                        decoder_input_ids=decoder_ids,
                        position_ids=inputs["position_ids"],
                        pixel_values=inputs.get("pixel_values"),
                        image_position_ids=inputs.get("image_position_ids"),
                        mm_token_type_ids=inputs["mm_token_type_ids"],
                        encoder_attention_mask=inputs["attention_mask"],
                        self_conditioning_logits=sc_logits,
                    )
                label = f"{case_name}, self-conditioning={sc_logits is not None}"
                assert output.logits.shape == hf_logits.shape, label
                assert _relative_l2(hf_logits, output.logits) < 1e-2, label
                assert _min_token_cosine(hf_logits, output.logits) > 0.9999, label
                # The single pass runs the prompt rows through GEMMs of other shapes than encode().
                assert _relative_l2(encoder, output.encoder_last_hidden_state) < 1e-2, label


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestDiffusionGemmaRecomputeGradients:
    """Activation recompute matches the gradients without recompute.

    The single-pass forward passes the decoder everything as attention inputs, so full and
    selective core_attn recompute replay it exactly. (Megatron Bridge's earlier two-pass forward
    reached the encoder K/V through forward-only hooks, and those replays put gradients off by
    O(1).)

    moe_act recompute gives bitwise-equal gradients. Whole-MoE recompute leaves the MoE's own
    gradients bitwise equal but moves the gradients before it at the rounding level: on H100,
    around 1e-6 of a parameter's largest gradient with TF32 off, and up to about 1e-3 with
    Transformer Engine's TF32 GEMMs. Its gradients are compared by relative L2 distance.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ("recompute_modules", "flag", "max_relative_l2"),
        [
            (["moe_act"], "activation_recompute", 0.0),
            (["moe"], "moe_layer_recompute", 1e-2),
            (["core_attn"], "checkpoint_core_attention", 1e-2),
            ("full", None, 1e-2),
        ],
        ids=["moe-act", "moe", "core-attn", "full"],
    )
    def test_recompute_keeps_gradients(
        self, tmp_path_dist_ckpt, recompute_modules, flag, max_relative_l2
    ):
        from megatron.bridge.models import AutoBridge
        from megatron.core.transformer.enums import AttnBackend
        from megatron.core.utils import unwrap_model
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(0)
        config = _toy_config()
        inputs = {key: value.cuda() for key, value in _image_case(config).items()}
        decoder_ids = torch.tensor(
            [[5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 102, 303, 707]],
            device="cuda",
        )
        vocab_size = config.text_config.vocab_size
        loss_weights = torch.linspace(
            -1, 1, decoder_ids.numel() * vocab_size, device="cuda"
        ).reshape(1, decoder_ids.shape[1], vocab_size)

        grads = {}
        with TempNamedDir(
            tmp_path_dist_ckpt / f"diffusion_gemma_recompute_{flag or 'full'}"
        ) as hf_path:
            if torch.distributed.get_rank() == 0:
                _toy_model(torch.float32).save_pretrained(hf_path)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
            for modules in (None, recompute_modules):
                model_config = bridge.get_model_config()
                model_config.params_dtype = torch.float32
                model_config.bf16 = False
                model_config.attention_backend = AttnBackend.unfused
                # Without a DDP wrapper, parameters have no main_grad for fused accumulation.
                model_config.gradient_accumulation_fusion = False
                if modules == "full":
                    model_config.recompute_granularity = "full"
                    model_config.recompute_method = "uniform"
                    model_config.recompute_num_layers = 1
                elif modules is not None:
                    model_config.recompute_granularity = "selective"
                    model_config.recompute_modules = modules
                model = unwrap_model(bridge.get_model(model_config, wrap_with_ddp=False)[0])
                model.train()
                if flag is not None:
                    recomputes = any(getattr(module, flag, False) for module in model.modules())
                    assert recomputes == (modules is not None)
                output = model(
                    input_ids=inputs["input_ids"],
                    decoder_input_ids=decoder_ids,
                    position_ids=inputs["position_ids"],
                    pixel_values=inputs["pixel_values"],
                    image_position_ids=inputs["image_position_ids"],
                    mm_token_type_ids=inputs["mm_token_type_ids"],
                    encoder_attention_mask=inputs["attention_mask"],
                )
                (output.logits * loss_weights).sum().backward()
                grads[modules is not None] = {
                    name: param.grad.detach().clone()
                    for name, param in model.named_parameters()
                    if param.grad is not None
                }

        reference, recomputed = grads[False], grads[True]
        assert any(".self_attention." in name for name in reference), "no attention gradients"
        assert set(recomputed) == set(reference)
        for name, grad in reference.items():
            if max_relative_l2:
                assert _relative_l2(grad, recomputed[name]) <= max_relative_l2, name
            else:
                torch.testing.assert_close(recomputed[name], grad, rtol=0, atol=0, msg=name)


def _sequence_parallel_batch(config) -> dict[str, torch.Tensor]:
    """A training microbatch: image prompt, noisy canvas, self-conditioning, clean targets."""
    image = _image_case(config)
    noisy_ids = torch.tensor(
        [[5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 102, 303, 707]]
    )
    clean_ids = torch.tensor(
        [[31, 41, 59, 26, 53, 58, 97, 93, 238, 462, 643, 383, 279, 502, 884, 197]]
    )
    clean_mask = torch.ones_like(clean_ids, dtype=torch.bool)
    clean_mask[:, -3:] = False  # targets the encoder loss leaves out
    vocab_size = config.text_config.vocab_size
    batch = {
        "input_ids": image["input_ids"],
        "decoder_input_ids": noisy_ids,
        "pixel_values": image["pixel_values"],
        "image_position_ids": image["image_position_ids"],
        "mm_token_type_ids": image["mm_token_type_ids"],
        "encoder_attention_mask": image["attention_mask"],
        "self_conditioning_logits": torch.linspace(-2, 2, noisy_ids.numel() * vocab_size).reshape(
            1, noisy_ids.shape[1], vocab_size
        ),
        "encoder_target_ids": clean_ids,
        "encoder_target_mask": clean_mask,
    }
    return {key: value.cuda() for key, value in batch.items()}


def _train_step_gradients(hf_path, tp: int, batch: dict[str, torch.Tensor]):
    """One training step at TP=tp, with sequence parallelism when tp > 1.

    Returns the loss, the names of the parameters that got a gradient, and the gradients in
    Hugging Face layout.
    """
    from types import SimpleNamespace

    from megatron.bridge.models import AutoBridge
    from megatron.core import parallel_state
    from megatron.core.distributed.finalize_model_grads import (
        _allreduce_non_tensor_model_parallel_grads,
    )
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.utils import unwrap_model

    Utils.initialize_model_parallel(tp, 1)
    model_parallel_cuda_manual_seed(0)
    bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
    model_config = bridge.get_model_config()
    model_config.tensor_model_parallel_size = tp
    model_config.sequence_parallel = tp > 1
    model_config.params_dtype = torch.float32
    model_config.bf16 = False
    model_config.attention_backend = AttnBackend.unfused
    # Without a DDP wrapper, parameters have no main_grad for fused accumulation.
    model_config.gradient_accumulation_fusion = False
    models = bridge.get_model(model_config, wrap_with_ddp=False)
    model = unwrap_model(models[0]).train()

    output = model(**batch)
    # The decoder denoises toward the clean canvas, which the encoder loss also scores.
    decoder_loss = torch.nn.functional.cross_entropy(
        output.logits.reshape(-1, output.logits.shape[-1]), batch["encoder_target_ids"].reshape(-1)
    )
    loss = decoder_loss + output.encoder_loss
    loss.backward()
    # As finalize_model_grads does in training, sum the sequence-parallel parameters' partial
    # gradients over the tensor-parallel ranks.
    model.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    _allreduce_non_tensor_model_parallel_grads(
        [model], model.config, tp_group=parallel_state.get_tensor_model_parallel_group()
    )
    graded = {name for name, param in model.named_parameters() if param.grad is not None}
    # Export the gradients in place of the weights: the export gathers the tensor-parallel shards
    # (query groups, gated halves, experts) into Hugging Face layout, as it does for weights.
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(param.grad if param.grad is not None else torch.zeros_like(param))
    grads = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
    return loss.detach().cpu(), graded, grads


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestDiffusionGemmaSequenceParallelGradients:
    """A training step at TP=2 with sequence parallelism matches TP=1 on the same weights.

    Under sequence parallelism, the single pass scatters the joint sequence over the
    tensor-parallel ranks, gathers it after the decoder, and re-scatters the noisy canvas and the
    clean targets for its two output-head calls. The forward parity tests run without gradients;
    this compares the loss and every gradient, after the training loop's tensor-parallel
    reduction.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_tp2_sequence_parallel_gradients_match_tp1(self, tmp_path_dist_ckpt):
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        if Utils.world_size % 2:
            pytest.skip("Needs a world size divisible by TP=2.")
        Utils.initialize_model_parallel(1, 1)
        batch = _sequence_parallel_batch(_toy_config())
        with TempNamedDir(tmp_path_dist_ckpt / "diffusion_gemma_sp_gradients") as hf_path:
            if torch.distributed.get_rank() == 0:
                _toy_model(torch.float32).save_pretrained(hf_path)
            torch.distributed.barrier()
            weights = _saved_tensors(hf_path)
            reference_loss, reference_graded, reference = _train_step_gradients(hf_path, 1, batch)
            loss, graded, grads = _train_step_gradients(hf_path, 2, batch)

        torch.testing.assert_close(loss, reference_loss, rtol=1e-3, atol=0)
        assert graded == reference_graded
        assert any(".self_attention." in name for name in graded), "no attention gradients"
        assert set(grads) == set(reference)
        # The export carries the gradients, not the checkpoint's weights.
        assert not all(torch.equal(grad, weights[name]) for name, grad in reference.items())
        # TP=1 and TP=2 run Transformer Engine's TF32 GEMMs in different shapes: on GB200 the
        # gradients differ by up to 6e-3 (median 3e-3). A doubled reduction moves them by about 1.
        for name, grad in reference.items():
            assert _relative_l2(grad, grads[name]) <= 3e-2, name
