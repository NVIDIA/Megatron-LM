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

"""Toy MiniMax-M3 checkpoints in the release's layout: exact round trips and logits on GPU."""

import json

import pytest
import torch
from safetensors import safe_open

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.minimax.minimax_m3.minimax_m3_bridge import MiniMaxM3Bridge
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

_IMAGE_TOKEN_ID = 250
_VIDEO_TOKEN_ID = 251
# The release stores the router weights, the router score correction biases and the vision patch
# embedding in FP32 and every other tensor in BF16 (named as Transformers' modules name them).
_FP32_SUFFIXES = ("mlp.gate.weight", "mlp.gate.e_score_correction_bias", "embeddings.proj.weight")


def _toy_config() -> dict:
    """A four-layer toy in the config.json schema of MiniMaxAI/MiniMax-M3.

    As in the release, the first layer is dense with full attention, the others are MoE layers
    with a shared expert and Lightning Indexer weights, and the vision config is the legacy
    ``clip_vision_model`` one with the merge sizes in ``img_token_compression_config``.
    """
    layer_flags = [0, 1, 1, 1]
    compression = {
        "image_token_compression_method": "patch_merge",
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }
    return {
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "model_type": "minimax_m3_vl",
        "text_config": {
            "architectures": ["MiniMaxM3SparseForCausalLM"],
            "hidden_size": 64,
            "intermediate_size": 32,
            "dense_intermediate_size": 96,
            "shared_intermediate_size": 32,
            "n_shared_experts": 1,
            "num_hidden_layers": len(layer_flags),
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 256,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": True,
            "rope_theta": 5000000,
            "rotary_dim": 8,
            "partial_rotary_factor": 0.5,
            "hidden_act": "swigluoai",
            "use_qk_norm": True,
            "qk_norm_type": "per_head",
            "tie_word_embeddings": False,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "scoring_func": "sigmoid",
            "use_routing_bias": True,
            "routed_scaling_factor": 2.0,
            "moe_layer_freq": layer_flags,
            "num_nextn_predict_layers": 1,
            "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0,
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_index_dim": 8,
                "sparse_num_index_heads": 2,
                "sparse_topk_blocks": 16,
                "sparse_block_size": 128,
                "sparse_disable_index_value": layer_flags,
                "sparse_score_type": "max",
                "sparse_init_block": 0,
                "sparse_local_block": 1,
                "sparse_attention_freq": layer_flags,
            },
        },
        "vision_config": {
            "model_type": "clip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "patch_size": 2,
            "image_size": 8,
            "projection_dim": 64,
            "rope_theta": 10000.0,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "attention_dropout": 0.0,
            "img_token_compression_config": compression,
        },
        "img_token_compression_config": compression,
        "image_token_index": _IMAGE_TOKEN_ID,
        "video_token_index": _VIDEO_TOKEN_ID,
        "projector_hidden_size": 48,
        "multimodal_projector_bias": True,
        "torch_dtype": "bfloat16",
    }


def _saved_tensors(path) -> dict[str, torch.Tensor]:
    tensors = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, "pt") as handle:
            tensors.update({name: handle.get_tensor(name) for name in handle.keys()})
    return tensors


def _write_toy_checkpoint(path, *, release_dtypes: bool) -> dict[str, torch.Tensor]:
    """Write a toy checkpoint on rank 0, wait for it on every rank, and return its tensors.

    Transformers saves its MiniMax-M3 modules under the release's tensor names. With
    ``release_dtypes`` the tensors are stored in the release's dtypes, else all in FP32.
    """
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLConfig
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3SparseForConditionalGeneration,
    )

    config = _toy_config()
    if torch.distributed.get_rank() == 0:
        hf_config = MiniMaxM3VLConfig(
            **{
                key: value
                for key, value in config.items()
                if key not in {"architectures", "model_type"}
            }
        )
        model = MiniMaxM3SparseForConditionalGeneration(hf_config)
        generator = torch.Generator().manual_seed(1234)
        fp32_tensors = {}
        with torch.no_grad():
            for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
                if "inv_freq" in name:
                    continue
                noise = torch.randn(tensor.shape, generator=generator)
                # Norm gains (Gemma-style ones are zero-centered), biases and router score
                # corrections move off their initial values; matrices are redrawn.
                if tensor.dim() == 1:
                    tensor.add_(noise.mul_(0.1))
                else:
                    tensor.copy_(noise.mul_(0.05))
                if name.endswith(_FP32_SUFFIXES):
                    fp32_tensors[name] = tensor.detach().clone()
        if release_dtypes:
            model.to(torch.bfloat16)
            named = {**dict(model.named_parameters()), **dict(model.named_buffers())}
            for name, value in fp32_tensors.items():
                named[name].data = value
        model.save_pretrained(path)
        # Keep the release's config schema rather than the one Transformers writes.
        (path / "config.json").write_text(json.dumps(config))
    torch.distributed.barrier()
    tensors = _saved_tensors(path)
    if "language_model.model.layers.0.mlp.gate_proj.weight" not in tensors:
        # Transformers 5.19.0, which this branch pins, renames every MiniMax-M3 `.mlp.` key to
        # `.block_sparse_moe.` on save, including the dense and vision MLPs. Transformers 5.23.0
        # renames only the MoE block, so its toy checkpoint keeps the release tensor names.
        pytest.skip("The installed Transformers saves MiniMax-M3 dense MLP keys as MoE keys.")
    return tensors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestMiniMaxM3WeightRoundTrip:
    """A toy checkpoint with the release's tensor names and dtypes converts there and back exactly.

    The model is built like the conversion CLI builds it, without the BF16 module wrapper; the
    FP32 router weights, router score correction biases and patch embedding keep their precision.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ("tensor_parallel_size", "pipeline_parallel_size", "expert_parallel_size"),
        [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 1, 2)],
        ids=("tp1", "tp2", "pp2", "ep2", "tp2_ep2"),
    )
    def test_checkpoint_round_trips_exactly(
        self, tmp_path_dist_ckpt, tensor_parallel_size, pipeline_parallel_size, expert_parallel_size
    ):
        ranks = tensor_parallel_size * pipeline_parallel_size * expert_parallel_size
        if Utils.world_size % ranks:
            pytest.skip(f"Needs a multiple of {ranks} ranks.")
        Utils.initialize_model_parallel(
            tensor_parallel_size,
            pipeline_parallel_size,
            expert_model_parallel_size=expert_parallel_size,
        )
        name = (
            f"minimax_m3_round_trip_tp{tensor_parallel_size}"
            f"_pp{pipeline_parallel_size}_ep{expert_parallel_size}"
        )
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            expected = _write_toy_checkpoint(hf_path, release_dtypes=True)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.pipeline_model_parallel_size = pipeline_parallel_size
            model_config.expert_model_parallel_size = expert_parallel_size
            model_config.sequence_parallel = tensor_parallel_size > 1
            # The default HybridEP dispatcher needs DeepEP; dispatch does not touch the weights.
            model_config.moe_token_dispatcher_type = "alltoall"
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert type(bridge._model_bridge) is MiniMaxM3Bridge
        assert set(exported) == set(expected)
        for tensor_name, tensor in exported.items():
            assert tensor.dtype == expected[tensor_name].dtype, tensor_name
            assert torch.equal(tensor, expected[tensor_name]), tensor_name


def _image_inputs(spatial_patches: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pixel values for one image of 4x4 patches, its grid and its token count after merging."""
    grid = torch.tensor([[1, 4, 4]])
    pixels = torch.randn(16, spatial_patches, generator=torch.Generator().manual_seed(11))
    return pixels, grid, 4


def _video_inputs(spatial_patches: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pixel values for a video of two temporal patches of 4x4, its grid and its token count."""
    grid = torch.tensor([[2, 4, 4]])
    pixels = torch.randn(32, spatial_patches, generator=torch.Generator().manual_seed(13))
    return pixels, grid, 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestMiniMaxM3ForwardMatchesTransformers:
    """FP32 logits of a toy checkpoint match Transformers' MiniMax-M3 for text, image and video.

    The inputs are far shorter than the Lightning Indexer's 16 blocks of 128 tokens, so
    Transformers' block-sparse attention keeps every causal key, as Megatron's full attention does.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("modality", ["text", "image", "video"])
    def test_logits_match_transformers(self, tmp_path_dist_ckpt, modality):
        from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
            MiniMaxM3SparseForConditionalGeneration,
        )

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        token_ids = torch.randint(3, 200, (1, 20), generator=torch.Generator().manual_seed(7))
        hf_kwargs, megatron_kwargs = {}, {}
        # Patch dimension: channels x temporal patch x patch height x patch width.
        spatial_patches = 3 * 2 * 2 * 2
        if modality != "text":
            make_inputs, token_id, grid_name, pixel_name = {
                "image": (_image_inputs, _IMAGE_TOKEN_ID, "image_grid_thw", "pixel_values"),
                "video": (_video_inputs, _VIDEO_TOKEN_ID, "video_grid_thw", "pixel_values_videos"),
            }[modality]
            pixels, grid, num_tokens = make_inputs(spatial_patches)
            placeholders = torch.full((1, num_tokens), token_id)
            token_ids = torch.cat([token_ids[:, :6], placeholders, token_ids[:, 6:]], dim=1)
            hf_kwargs = {pixel_name: pixels.cuda(), grid_name: grid.cuda()}
            megatron_kwargs = dict(hf_kwargs)
        input_ids = token_ids.cuda()

        with TempNamedDir(tmp_path_dist_ckpt / f"minimax_m3_forward_{modality}") as hf_path:
            _write_toy_checkpoint(hf_path, release_dtypes=False)
            hf_model = (
                MiniMaxM3SparseForConditionalGeneration.from_pretrained(
                    hf_path, dtype=torch.float32, attn_implementation="eager"
                )
                .cuda()
                .eval()
            )
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.params_dtype = torch.float32
            model_config.bf16 = False
            model_config.autocast_dtype = torch.float32
            model_config.moe_token_dispatcher_type = "alltoall"
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            torch.distributed.barrier()

        model = models[0].eval()
        position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            expected = hf_model(input_ids=input_ids, **hf_kwargs).logits
            actual = model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                **megatron_kwargs,
            )

        assert actual.shape == expected.shape
        # Transformer Engine computes FP32 GEMMs in TF32 (relative error about 3e-4 on H100), so
        # the logits agree to that level. With TF32 off (NVIDIA_TF32_OVERRIDE=0) they agree to
        # FP32 rounding, a relative error of about 4e-7.
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
