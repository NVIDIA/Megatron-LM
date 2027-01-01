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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/nemotron_omni/test_nemotron_omni_model.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/nemotron_omni/test_vision_dp_over_cp_distributed.py
# Source license: Apache-2.0.

"""Tests for the Nemotron Omni model: media insertion, the sound encoder and the vision configs.

Nemotron Omni builds the Nemotron 3.5 Super VL model class with the Parakeet sound encoder added.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.bridge.models.nemotron.nemotron_3_5_super_vl import (
    super_vl_builder as super_vl_builder_module,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling import modeling_super_vl
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    Nemotron35SuperVLModel,
    _pad_patch_grid_to_even,
    _pixel_shuffle_dynamic_resolution,
    _project_multimodal_embeddings,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder import (
    _make_omni_vision_config,
    _make_omni_vision_projection_config,
)
from megatron.bridge.models.nemotron.nemotron_omni.modeling.sound_encoder import BridgeSoundEncoder
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_bridge import NemotronOmniBridge
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_builder import (
    NemotronOmniModelBuilder,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
    NemotronOmniModelConfig,
)
from megatron.core.activations import squared_relu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from tests.unit_tests.test_utilities import Utils

_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a model on GPU.")


class _DictConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


class _FakeLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_kwargs = None

    def embedding(self, input_ids, position_ids):
        del position_ids
        values = input_ids.transpose(0, 1).unsqueeze(-1).to(torch.float32)
        return values.repeat(1, 1, 3)

    def forward(self, *, decoder_input, **kwargs):
        self.last_kwargs = kwargs
        return decoder_input


class _FakeCudaGraphLanguageModel(nn.Module):
    def __init__(self, *, variable_seq_lengths=False) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            cuda_graph_impl="transformer_engine", variable_seq_lengths=variable_seq_lengths
        )
        self.position_embedding_type = "rope"
        self.rotary_pos_emb = object()
        self.decoder = nn.Linear(1, 1)


class _BoundaryModel(Nemotron35SuperVLModel):
    """CPU-only shell that exercises the real expanded-sequence forward."""

    def __init__(self, image_features, sound_features=None) -> None:
        nn.Module.__init__(self)
        self.pre_process = True
        self.image_token_index = 18
        self.sound_token_index = 19
        self.context_parallel_lm = 1
        self.sequence_parallel_lm = False
        self.config = SimpleNamespace(mtp_num_layers=None)
        self.language_model = _FakeLanguageModel()
        self.image_features = image_features
        self.sound_features = torch.empty(0, 3) if sound_features is None else sound_features

    def _encode_images(self, images, imgs_sizes, vision_packed_seq_params, num_frames):
        del images, imgs_sizes, vision_packed_seq_params, num_frames
        return self.image_features

    def _encode_sound(self, sound_clips, sound_length):
        del sound_clips, sound_length
        return self.sound_features


class _FakeSoundModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(sound_pad_to_clip_duration=False)

    def forward(self, sound_clips, sound_length):
        del sound_clips, sound_length
        embeddings = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        return embeddings, torch.tensor([2, 1])


class _SoundEncoderBoundaryModel(Nemotron35SuperVLModel):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.sound_model = _FakeSoundModel()
        self.sound_projection = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.sound_projection.weight.copy_(torch.eye(2, dtype=torch.bfloat16))


class _RecordingProjection(nn.Module):
    def __init__(self, *, fp8: bool) -> None:
        super().__init__()
        self.config = SimpleNamespace(fp8="hybrid" if fp8 else None, fp8_recipe="tensorwise")
        self.input_shape = None

    def forward(self, hidden_states):
        self.input_shape = hidden_states.shape
        return hidden_states * 2


def _tiny_hf_config(*, has_sound=False) -> _DictConfig:
    """One Mamba layer, the RADIO media stack and optionally a one-layer Parakeet encoder."""
    llm_config = _DictConfig(
        torch_dtype="bfloat16",
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_norm_epsilon=1e-5,
        vocab_size=128,
        max_position_embeddings=32,
        hybrid_override_pattern="M",
        mamba_head_dim=32,
        mamba_num_heads=4,
        n_groups=1,
        ssm_state_size=16,
    )
    config = _DictConfig(
        architectures=["NemotronH_Nano_Omni_Reasoning_V3"],
        llm_config=llm_config,
        vision_config=_DictConfig(separate_video_embedder=True, video_temporal_patch_size=2),
        sound_config=None,
        projector_hidden_size=256,
        img_context_token_id=18,
    )
    if has_sound:
        config.sound_config = _DictConfig(
            model_type="parakeet",
            hidden_size=32,
            projection_hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            subsampling_factor=8,
            num_mel_bins=16,
            conv_kernel_size=9,
            convolution_bias=False,
        )
        config.sound_context_token_id = 19
    return config


def _tiny_model_config(*, has_sound=False, **overrides) -> NemotronOmniModelConfig:
    model_config = NemotronOmniBridge().hf_config_to_model_config(
        _tiny_hf_config(has_sound=has_sound)
    )
    model_config.seq_length = 32
    model_config.use_cpu_initialization = True
    model_config.gradient_accumulation_fusion = False
    for name, value in overrides.items():
        if not hasattr(model_config, name):
            raise ValueError(f"NemotronOmniModelConfig has no field {name!r}.")
        setattr(model_config, name, value)
    return model_config


def _tiny_vision_config(settings, language_cfg):
    """The RADIO config of the given settings, shrunk to one 128-wide layer."""
    vision_cfg = _make_omni_vision_config(settings, language_cfg)
    vision_cfg.num_layers = 1
    vision_cfg.hidden_size = 128
    vision_cfg.ffn_hidden_size = 256
    vision_cfg.num_attention_heads = 4
    vision_cfg.num_query_groups = 4
    vision_cfg.kv_channels = 32
    return vision_cfg


def _build_tiny_model(monkeypatch, model_config):
    monkeypatch.setattr(super_vl_builder_module, "_make_omni_vision_config", _tiny_vision_config)
    model_config.finalize()
    builder = NemotronOmniModelBuilder(model_config)
    return builder.build_model(ProcessGroupCollection.use_mpu_process_groups()).cuda()


@pytest.fixture
def single_rank_model_parallel():
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


def test_canonical_model_advertises_collator_owned_packing():
    assert Nemotron35SuperVLModel.model_owns_packing is False
    assert Nemotron35SuperVLModel.model_owns_mtp_loss_mask_packing is False
    assert Nemotron35SuperVLModel.model_slices_context_parallel_inputs is True


def test_canonical_model_exposes_nested_language_decoder_for_cuda_graph_helper():
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.language_model = _FakeCudaGraphLanguageModel()

    model._expose_language_model_for_cuda_graph_helper()

    assert model.position_embedding_type == "rope"
    assert model.rotary_pos_emb is model.language_model.rotary_pos_emb
    assert model.decoder is model.language_model.decoder
    assert "decoder" not in model._modules


def test_canonical_model_rejects_variable_sequences_with_cuda_graphs():
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.language_model = _FakeCudaGraphLanguageModel(variable_seq_lengths=True)

    with pytest.raises(AssertionError, match="requires fixed sequence lengths"):
        model._expose_language_model_for_cuda_graph_helper()


def test_vision_projection_matches_hf_and_vllm_activation():
    model_config = _tiny_model_config()

    vision_projection_config = _make_omni_vision_projection_config(
        model_config, model_config.transformer
    )
    values = torch.tensor([-2.0, 0.0, 3.0])

    assert vision_projection_config.activation_func is squared_relu
    assert torch.equal(
        vision_projection_config.activation_func(values), torch.tensor([0.0, 0.0, 9.0])
    )


def test_vision_backbone_fp8_policy_does_not_disable_language_or_projection_fp8():
    model_config = _tiny_model_config(fp8="hybrid", fp8_param=True)
    assert model_config.use_vision_backbone_fp8_arch is False

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)
    vision_projection_config = _make_omni_vision_projection_config(
        model_config, model_config.transformer
    )

    assert vision_config.fp8 is None
    assert vision_config.fp8_param is False
    assert model_config.fp8 == "hybrid"
    assert model_config.fp8_param is True
    assert vision_projection_config.fp8 == "hybrid"
    assert vision_projection_config.fp8_param is True


def test_multimodal_projection_pads_only_temporary_fp8_rows():
    projection = _RecordingProjection(fp8=True)
    embeddings = torch.arange(7 * 2 * 3, dtype=torch.float32).reshape(7, 2, 3).requires_grad_()

    projected = _project_multimodal_embeddings(projection, embeddings)
    projected.sum().backward()

    assert projection.input_shape == (16, 1, 3)
    assert projected.shape == embeddings.shape
    assert torch.equal(projected, embeddings * 2)
    assert torch.equal(embeddings.grad, torch.full_like(embeddings, 2))


def test_multimodal_projection_does_not_pad_bf16_rows():
    projection = _RecordingProjection(fp8=False)
    embeddings = torch.arange(7 * 2 * 3, dtype=torch.float32).reshape(7, 2, 3)

    projected = _project_multimodal_embeddings(projection, embeddings)

    assert projection.input_shape == (14, 1, 3)
    assert torch.equal(projected, embeddings * 2)


def test_radio_cpe_uses_square_interpolate_then_crop_by_default():
    assert NemotronOmniModelConfig.radio_interpolate_only_cpe is False
    assert _tiny_model_config().radio_interpolate_only_cpe is False


def test_vision_recompute_is_disabled_by_default():
    model_config = _tiny_model_config(
        recompute_granularity="selective", recompute_modules=["core_attn", "mlp"]
    )

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)

    assert vision_config.recompute_granularity is None
    assert vision_config.recompute_method is None
    assert vision_config.recompute_num_layers is None


def test_vision_configs_do_not_inherit_language_pipeline_partitioning():
    model_config = _tiny_model_config(
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
        num_layers_in_first_pipeline_stage=38,
        num_layers_in_last_pipeline_stage=50,
        account_for_embedding_in_pipeline_split=True,
        account_for_loss_in_pipeline_split=True,
    )

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)
    vision_projection_config = _make_omni_vision_projection_config(
        model_config, model_config.transformer
    )

    assert get_num_layers_to_build(vision_config, pp_rank=0) == 32
    for media_config in (vision_config, vision_projection_config):
        assert media_config.pipeline_model_parallel_size == 1
        assert media_config.virtual_pipeline_model_parallel_size is None
        assert media_config.num_layers_in_first_pipeline_stage is None
        assert media_config.num_layers_in_last_pipeline_stage is None
        assert media_config.pipeline_model_parallel_layout is None
        assert media_config.account_for_embedding_in_pipeline_split is False
        assert media_config.account_for_loss_in_pipeline_split is False


def test_vision_recompute_inherits_selective_model_config_when_enabled():
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        recompute_granularity="selective",
        recompute_modules=["core_attn", "mlp"],
    )

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)

    assert vision_config.recompute_granularity == "selective"
    assert vision_config.recompute_modules == ["core_attn", "mlp"]
    assert vision_config.recompute_num_layers is None


def test_vision_recompute_can_override_selective_modules():
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        recompute_granularity="selective",
        recompute_modules=["moe"],
        vision_recompute_granularity="selective",
        vision_recompute_modules=["core_attn"],
    )

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)

    assert model_config.recompute_modules == ["moe"]
    assert vision_config.recompute_modules == ["core_attn"]


def test_vision_recompute_can_use_per_layer_full_recompute_independently():
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        recompute_granularity="selective",
        recompute_modules=["core_attn", "mlp"],
        vision_recompute_granularity="full",
        vision_recompute_method="uniform",
        vision_recompute_num_layers=1,
    )

    vision_config = _make_omni_vision_config(model_config, model_config.transformer)

    assert model_config.recompute_granularity == "selective"
    assert vision_config.recompute_granularity == "full"
    assert vision_config.recompute_method == "uniform"
    assert vision_config.recompute_num_layers == 1


def test_vision_recompute_requires_effective_granularity():
    model_config = _tiny_model_config(recompute_vision=True, radio_force_eval_mode=False)

    with pytest.raises(ValueError, match="effective recompute granularity"):
        _make_omni_vision_config(model_config, model_config.transformer)


@pytest.mark.parametrize(
    ("method", "num_layers", "message"),
    [(None, 1, "requires a recompute method"), ("uniform", None, "requires a layer count")],
)
def test_full_vision_recompute_requires_complete_policy(method, num_layers, message):
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        recompute_granularity="selective",
        vision_recompute_granularity="full",
        vision_recompute_method=method,
        vision_recompute_num_layers=num_layers,
    )

    with pytest.raises(ValueError, match=message):
        _make_omni_vision_config(model_config, model_config.transformer)


@pytest.mark.parametrize("num_layers", [0, 33, 1.5, True])
def test_full_vision_recompute_rejects_invalid_layer_count(num_layers):
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        vision_recompute_granularity="full",
        vision_recompute_method="uniform",
        vision_recompute_num_layers=num_layers,
    )

    with pytest.raises(ValueError, match="integer between 1 and 32"):
        _make_omni_vision_config(model_config, model_config.transformer)


def test_vision_recompute_rejects_forced_radio_eval_mode():
    model_config = _tiny_model_config(recompute_vision=True)

    with pytest.raises(ValueError, match="radio_force_eval_mode=False"):
        _make_omni_vision_config(model_config, model_config.transformer)


def test_vision_recompute_rejects_empty_selective_modules():
    model_config = _tiny_model_config(
        recompute_vision=True,
        radio_force_eval_mode=False,
        vision_recompute_granularity="selective",
        vision_recompute_modules=[],
    )

    with pytest.raises(ValueError, match="must not be empty"):
        _make_omni_vision_config(model_config, model_config.transformer)


def test_dynamic_resolution_pixel_shuffle_groups_spatial_2x2_blocks():
    features = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(1, 8, 2)

    shuffled = _pixel_shuffle_dynamic_resolution(features, height=2, width=4)

    assert torch.equal(
        shuffled,
        torch.tensor(
            [[[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]]], dtype=torch.float32
        ),
    )


def test_even_patch_grid_is_returned_unchanged():
    features = torch.randn(1, 32 * 32, 8)

    padded, height, width = _pad_patch_grid_to_even(features, height=32, width=32)

    assert padded is features
    assert (height, width) == (32, 32)


def test_odd_patch_grid_is_zero_padded_so_pixel_shuffle_accepts_it():
    # The CP vision split injects 1x1-patch placeholder images to keep every
    # rank non-empty; pixel shuffle rejects odd grids outright.
    features = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)

    padded, height, width = _pad_patch_grid_to_even(features, height=1, width=1)

    assert (height, width) == (2, 2)
    assert torch.equal(padded[0, 0], features[0, 0])
    assert padded[0, 1:].abs().sum() == 0
    assert _pixel_shuffle_dynamic_resolution(padded, height=height, width=width).shape == (1, 1, 32)


def test_odd_patch_grid_padding_keeps_real_patches_differentiable():
    features = torch.randn(1, 3 * 5, 8, requires_grad=True)

    padded, height, width = _pad_patch_grid_to_even(features, height=3, width=5)
    _pixel_shuffle_dynamic_resolution(padded, height=height, width=width).sum().backward()

    assert (height, width) == (4, 6)
    assert torch.count_nonzero(features.grad) == features.numel()


def test_vision_dp_over_cp_rejects_process_group_mismatch():
    # The MCore splitter resolves the CP group from the global parallel state,
    # so a pg_collection that disagrees with the config would shard against the
    # wrong ranks instead of failing.
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.context_parallel_lm = 2
    model.patch_dim = 16
    model.config = SimpleNamespace(fp8_recipe=None)
    model.pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1))

    with pytest.raises(ValueError, match="config=2, group=1"):
        model._split_images_across_context_parallel_ranks(
            torch.zeros(1, 3, 32, 32),
            torch.tensor([[32, 32]], dtype=torch.int32),
            None,
            num_frames=None,
            temporal_patch_size=1,
        )


class _FakeDynamicVisionModel(nn.Module):
    """Returns one feature row per patch implied by the sizes it is handed."""

    temporal_patch_dim = 1
    add_class_token = False

    def __init__(self, hidden_size: int, patch_dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1))
        self.hidden_size = hidden_size
        self.patch_dim = patch_dim
        self.seen = {}

    def forward(self, images, *, imgs_sizes, packed_seq_params, num_frames):
        self.seen = {"images": images, "imgs_sizes": imgs_sizes, "num_frames": num_frames}
        patches = sum(
            (int(height) // self.patch_dim) * (int(width) // self.patch_dim)
            for height, width in imgs_sizes.tolist()
        )
        return torch.arange(patches * self.hidden_size, dtype=torch.float32).reshape(
            1, patches, self.hidden_size
        )


def test_sharded_encode_projects_locally_then_gathers_the_global_features(monkeypatch):
    # The distributed equivalence test covers the numerics with two ranks. This
    # exercises the same wiring in-process: the split feeds the tower, the
    # placeholder grid gets padded, and the projector runs before the gather
    # rather than after it.
    hidden_size = 8
    patch_dim = 16
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.patch_dim = patch_dim
    model.context_parallel_lm = 2
    model.vision_dp_over_cp = True
    model.config = SimpleNamespace(fp8_recipe=None)
    model.pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2))
    model.vision_model = _FakeDynamicVisionModel(hidden_size, patch_dim)
    model.vision_projection = nn.Linear(hidden_size * 4, 5, bias=False)

    # This rank keeps a single 1x1-patch placeholder, the shape MCore produces
    # when a microbatch has fewer images than CP ranks.
    local_num_frames = torch.tensor([1], dtype=torch.int32)
    calls = {}

    def fake_split(images, imgs_sizes, packed_seq_params, **kwargs):
        calls["split"] = kwargs
        local_sizes = torch.tensor([[patch_dim, patch_dim]], dtype=torch.int32)
        return images[:, :1, :], local_sizes, packed_seq_params, False, 1, local_num_frames

    def fake_gather(projected, num_padded_ranks):
        calls["gather"] = {"width": projected.shape[-1], "num_padded_ranks": num_padded_ranks}
        return projected

    monkeypatch.setattr(
        modeling_super_vl, "split_to_context_parallel_ranks_dynamic_res", fake_split
    )
    monkeypatch.setattr(
        modeling_super_vl, "gather_from_context_parallel_ranks_dynamic_res", fake_gather
    )
    encoded = model._encode_images(
        torch.randn(1, 3, 32, 32), torch.tensor([[32, 32]], dtype=torch.int32), None, None
    )

    assert calls["split"]["patch_dim"] == patch_dim
    # The tower must see this rank's shard, including the frame counts the
    # splitter recomputed for it rather than the microbatch-wide ones.
    assert model.vision_model.seen["images"].shape[1] == 1
    assert model.vision_model.seen["num_frames"] is local_num_frames
    # A 1x1 placeholder grid only survives pixel shuffle once padded to 2x2.
    assert encoded.shape == (1, 5)
    # Width 5 is the projector's output, so the gather ran on projected
    # features; gathering first would have handed it the wider encoder output.
    assert calls["gather"] == {"width": 5, "num_padded_ranks": 1}


def test_packed_scoring_can_skip_mtp_without_disabling_it_for_training():
    model = _BoundaryModel(torch.ones(1, 3))
    model.config.mtp_num_layers = 1
    input_ids = torch.tensor([[7, 18, 9, 11, 12, 13]])
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=3,
        max_seqlen_kv=3,
        total_tokens=6,
    )
    batch = dict(input_ids=input_ids, images=torch.ones(1), packed_seq_params=packed)
    model(**batch, compute_mtp_loss=False)
    assert model.language_model.last_kwargs.get("compute_mtp_loss", True) is False

    loss_mask = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]])
    model(**batch, labels=input_ids, loss_mask=loss_mask)
    kwargs = model.language_model.last_kwargs
    assert kwargs["compute_mtp_loss"] is True
    assert kwargs["packed_seq_params"] is packed
    assert torch.equal(kwargs["loss_mask"], loss_mask)
    assert torch.equal(kwargs["input_ids"], input_ids)


def test_image_forward_replaces_expanded_placeholders_without_changing_length():
    image_features = torch.tensor([[101.0, 102.0, 103.0], [201.0, 202.0, 203.0]])
    model = _BoundaryModel(image_features)
    input_ids = torch.tensor([[7, 18, 18, 9]])

    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
        images=torch.ones(1),
    )

    assert output.shape == (4, 1, 3)
    assert torch.equal(output[0, 0], torch.tensor([7.0, 7.0, 7.0]))
    assert torch.equal(output[1, 0], image_features[0])
    assert torch.equal(output[2, 0], image_features[1])
    assert torch.equal(output[3, 0], torch.tensor([9.0, 9.0, 9.0]))


def test_image_forward_does_not_use_mcore_causal_mask_as_token_validity():
    image_features = torch.tensor([[101.0, 102.0, 103.0], [201.0, 202.0, 203.0]])
    model = _BoundaryModel(image_features)
    input_ids = torch.tensor([[7, 18, 18, 9]])
    causal_attention_mask = torch.triu(torch.ones(1, 1, 4, 4, dtype=torch.bool), diagonal=1)

    output = model(input_ids=input_ids, attention_mask=causal_attention_mask, images=torch.ones(1))

    assert output.shape == (4, 1, 3)
    assert torch.equal(output[1, 0], image_features[0])
    assert torch.equal(output[2, 0], image_features[1])
    assert torch.equal(model.language_model.last_kwargs["attention_mask"], causal_attention_mask)


def test_audio_forward_replaces_expanded_placeholders_without_changing_length():
    sound_features = torch.tensor([[101.0, 102.0, 103.0], [201.0, 202.0, 203.0]])
    model = _BoundaryModel(torch.empty(0, 3), sound_features)
    input_ids = torch.tensor([[7, 19, 19, 9]])

    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
        sound_clips=torch.ones(1, 8, 2),
        sound_length=torch.tensor([8]),
    )

    assert output.shape == (4, 1, 3)
    assert torch.equal(output[0, 0], torch.tensor([7.0, 7.0, 7.0]))
    assert torch.equal(output[1, 0], sound_features[0])
    assert torch.equal(output[2, 0], sound_features[1])
    assert torch.equal(output[3, 0], torch.tensor([9.0, 9.0, 9.0]))


def test_image_and_audio_forward_fill_their_own_placeholders():
    image_features = torch.tensor([[101.0, 102.0, 103.0]])
    sound_features = torch.tensor([[201.0, 202.0, 203.0], [301.0, 302.0, 303.0]])
    model = _BoundaryModel(image_features, sound_features)
    input_ids = torch.tensor([[7, 19, 18, 19, 9]])

    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
        images=torch.ones(1),
        sound_clips=torch.ones(1, 8, 2),
        sound_length=torch.tensor([8]),
    )

    assert torch.equal(output[1, 0], sound_features[0])
    assert torch.equal(output[2, 0], image_features[0])
    assert torch.equal(output[3, 0], sound_features[1])


def test_image_only_forward_preserves_ordinary_sound_token():
    image_features = torch.tensor([[101.0, 102.0, 103.0]])
    model = _BoundaryModel(image_features)
    input_ids = torch.tensor([[7, 18, 19, 9]])

    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
        images=torch.ones(1),
    )

    assert torch.equal(output[1, 0], image_features[0])
    assert torch.equal(output[2, 0], torch.tensor([19.0, 19.0, 19.0]))


def test_sound_encoder_drops_padded_rows_and_preserves_sample_order():
    model = _SoundEncoderBoundaryModel()

    encoded = model._encode_sound(torch.ones(2, 8, 2), torch.tensor([8, 4]))

    assert torch.equal(
        encoded, torch.tensor([[0.0, 1.0], [2.0, 3.0], [6.0, 7.0]], dtype=torch.bfloat16)
    )


def test_sound_forward_requires_sound_lengths():
    model = _SoundEncoderBoundaryModel()

    with pytest.raises(ValueError, match="sound_length is required"):
        model._encode_sound(torch.ones(2, 8, 2), None)


def _tiny_sound_encoder_config(**overrides):
    config = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        num_mel_bins=8,
        subsampling_factor=8,
        conv_kernel_size=9,
        use_bias=False,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


def test_bridge_sound_encoder_reconstructs_parakeet_feature_mask_from_valid_length():
    class _RecordingEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention_mask = None

        def forward(self, *, input_features, attention_mask):
            self.attention_mask = attention_mask
            return SimpleNamespace(last_hidden_state=input_features)

        def _get_subsampling_output_length(self, lengths):
            for _ in range(3):
                lengths = (lengths + 1) // 2
            return lengths

    config = _tiny_sound_encoder_config()
    model = BridgeSoundEncoder(config)
    recording_encoder = _RecordingEncoder()
    model.encoder = recording_encoder

    _, embedding_lengths = model(torch.ones(1, 9, config.num_mel_bins), torch.tensor([8]))

    assert recording_encoder.attention_mask.tolist() == [[True] * 8 + [False]]
    assert embedding_lengths.tolist() == [1]


@pytest.mark.parametrize(
    ("sound_length", "match"),
    [
        (torch.tensor([0]), "0 < length"),
        (torch.tensor([10]), "physical sound_clips width"),
        (torch.tensor([8.0]), "integral dtype"),
        (torch.tensor([[8]]), "one value per sound_clips batch item"),
    ],
)
def test_bridge_sound_encoder_rejects_invalid_valid_lengths(sound_length, match):
    config = _tiny_sound_encoder_config()
    model = BridgeSoundEncoder(config)

    with pytest.raises(ValueError, match=match):
        model(torch.ones(1, 9, config.num_mel_bins), sound_length)


def test_bridge_sound_encoder_rejects_unbatched_features():
    config = _tiny_sound_encoder_config()
    model = BridgeSoundEncoder(config)

    with pytest.raises(ValueError, match=r"\[batch, frames, mel_bins\]"):
        model(torch.ones(9, config.num_mel_bins), torch.tensor([8]))


@_requires_cuda
def test_bridge_sound_encoder_validates_cuda_lengths_asynchronously(monkeypatch):
    class _RecordingEncoder(nn.Module):
        def forward(self, *, input_features, attention_mask):
            del attention_mask
            return SimpleNamespace(last_hidden_state=input_features)

        def _get_subsampling_output_length(self, lengths):
            return lengths

    config = _tiny_sound_encoder_config()
    model = BridgeSoundEncoder(config)
    model.encoder = _RecordingEncoder()
    assertions = []
    original_assert_async = torch._assert_async

    def _record_assertion(condition, message):
        assertions.append(condition)
        original_assert_async(condition, message)

    monkeypatch.setattr(torch, "_assert_async", _record_assertion)

    model(torch.ones(1, 9, config.num_mel_bins, device="cuda"), torch.tensor([8], device="cuda"))

    assert len(assertions) == 1
    assert assertions[0].is_cuda


def test_real_parakeet_sound_encoder_matches_subsampled_placeholder_count():
    config = _tiny_sound_encoder_config(sound_pad_to_clip_duration=False)
    model = _SoundEncoderBoundaryModel()
    model.sound_model = BridgeSoundEncoder(config)
    model.sound_projection = nn.Linear(config.hidden_size, 3, bias=False)
    sound_length = torch.tensor([64, 40])

    encoded = model._encode_sound(torch.randn(2, 64, config.num_mel_bins), sound_length)

    expected_lengths = model.sound_model.encoder._get_subsampling_output_length(sound_length)
    assert encoded.shape == (int(expected_lengths.sum().item()), 3)
    assert torch.isfinite(encoded).all()


def test_text_only_control_preserves_language_embeddings():
    model = _BoundaryModel(torch.empty(0, 3))
    input_ids = torch.tensor([[7, 8, 9]])

    output = model(input_ids=input_ids)

    expected = torch.tensor([[[7.0, 7.0, 7.0]], [[8.0, 8.0, 8.0]], [[9.0, 9.0, 9.0]]])
    assert torch.equal(output, expected)


def test_media_alignment_mismatch_fails_loudly():
    language_embeddings = torch.zeros(4, 1, 3)
    input_ids = torch.tensor([[7, 18, 18, 9]])

    with pytest.raises(ValueError, match="2 valid placeholders for 1 projected features"):
        Nemotron35SuperVLModel._merge_projected_media(
            language_embeddings, input_ids, torch.ones(1, 3), media_token_id=18, attention_mask=None
        )


def test_collapsed_llava_input_reports_contract_mismatch():
    language_embeddings = torch.zeros(3, 1, 3)
    input_ids = torch.tensor([[7, 18, 9]])

    with pytest.raises(ValueError, match="legacy LLaVAModel collapse/expand path"):
        Nemotron35SuperVLModel._merge_projected_media(
            language_embeddings, input_ids, torch.ones(2, 3), media_token_id=18, attention_mask=None
        )


def test_padded_placeholder_is_not_treated_as_media():
    language_embeddings = torch.zeros(4, 1, 3)
    input_ids = torch.tensor([[7, 18, 9, 18]])
    attention_mask = torch.tensor([[True, True, True, False]])
    media_embedding = torch.tensor([[1.0, 2.0, 3.0]])

    output = Nemotron35SuperVLModel._merge_projected_media(
        language_embeddings,
        input_ids,
        media_embedding,
        media_token_id=18,
        attention_mask=attention_mask,
    )

    assert torch.equal(output[1, 0], media_embedding[0])
    assert torch.equal(output[3, 0], torch.zeros(3))


def test_text_containing_the_placeholder_trains_with_a_caller_mask():
    """A row with no media may still spell the placeholder in ordinary prose.

    The media token is a normal vocabulary entry, so text can contain it -- a
    problem statement quoting ``<image>``, for instance. Derived masks answer
    "is this a real token", which cannot distinguish that from an anchor, so
    without a caller-supplied mask the merge demands a feature that was never
    meant to exist.
    """
    model = _BoundaryModel(torch.empty(0, 3))
    input_ids = torch.tensor([[7, 18, 9]])

    with pytest.raises(ValueError, match="1 valid placeholders for 0 projected features"):
        model(input_ids=input_ids)

    output = model(
        input_ids=input_ids, media_token_validity_mask=torch.tensor([[True, False, True]])
    )

    # The spared placeholder keeps its own language embedding instead of being
    # zeroed like a position that will receive a projected media feature.
    assert torch.equal(output, torch.tensor([[[7.0] * 3], [[18.0] * 3], [[9.0] * 3]]))


def test_caller_mask_takes_precedence_over_the_derived_one():
    """An explicit mask must win, or the caller cannot express this at all."""
    model = _BoundaryModel(torch.empty(0, 3))
    input_ids = torch.tensor([[7, 18, 9]])

    # A padding mask marks every position valid, so on its own it would treat
    # the placeholder as an anchor and raise.
    output = model(
        input_ids=input_ids,
        padding_mask=torch.zeros(1, 3, dtype=torch.bool),
        media_token_validity_mask=torch.tensor([[True, False, True]]),
    )

    assert output.shape == (3, 1, 3)


def test_media_merge_supports_backward_for_batch_size_one():
    language_embeddings = torch.randn(4, 1, 3, requires_grad=True)
    media_embeddings = torch.randn(2, 3, requires_grad=True)
    input_ids = torch.tensor([[7, 18, 18, 9]])

    output = Nemotron35SuperVLModel._merge_projected_media(
        language_embeddings, input_ids, media_embeddings, media_token_id=18, attention_mask=None
    )
    output.sum().backward()

    assert language_embeddings.grad is not None
    assert media_embeddings.grad is not None


def test_collator_owned_packing_is_preserved_while_model_applies_cp_shard(monkeypatch):
    cp_index = torch.tensor([0, 1, 4, 7], dtype=torch.long)
    seen = {}

    def fake_get_packed_seq_cp_partition_indices(packed_seq_params, **kwargs):
        seen["packed_seq_params"] = packed_seq_params
        seen.update(kwargs)
        return cp_index

    monkeypatch.setattr(
        modeling_super_vl,
        "get_packed_seq_cp_partition_indices",
        fake_get_packed_seq_cp_partition_indices,
    )

    image_features = torch.tensor([[101.0, 102.0, 103.0]])
    model = _BoundaryModel(image_features)
    model.context_parallel_lm = 2
    model.pg_collection = SimpleNamespace(
        cp=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
        tp=SimpleNamespace(size=lambda: 1, rank=lambda: 0),
    )
    input_ids = torch.tensor([[7, 18, 9, 0, 11, 12, 13, 0]])
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    labels = input_ids.clone()
    loss_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
    padding_mask = torch.tensor([[False, False, False, True, False, False, False, True]])
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32)
    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=4,
        max_seqlen_kv=4,
        total_tokens=8,
    )

    output, local_loss_mask = model(
        input_ids=input_ids,
        position_ids=position_ids,
        labels=labels,
        loss_mask=loss_mask,
        padding_mask=padding_mask,
        packed_seq_params=packed_seq_params,
        images=torch.ones(1),
    )

    assert seen["packed_seq_params"] is packed_seq_params
    assert seen["total_tokens"] == 8
    assert seen["cp_size"] == 2
    assert seen["cp_rank"] == 0
    assert output.shape == (4, 1, 3)
    assert torch.equal(output[0, 0], torch.tensor([7.0, 7.0, 7.0]))
    assert torch.equal(output[1, 0], image_features[0])
    assert torch.equal(output[2, 0], torch.tensor([11.0, 11.0, 11.0]))
    assert torch.equal(output[3, 0], torch.zeros(3))
    assert torch.equal(local_loss_mask, loss_mask.index_select(1, cp_index))
    assert model.language_model.last_kwargs["packed_seq_params"] is packed_seq_params
    assert torch.equal(model.language_model.last_kwargs["labels"], labels.index_select(1, cp_index))
    assert torch.equal(
        model.language_model.last_kwargs["padding_mask"], padding_mask.index_select(1, cp_index)
    )
    assert model.language_model.last_kwargs["attention_mask"] is None


def test_dense_expanded_sequence_is_cp_sharded_after_media_insertion():
    image_features = torch.tensor([[101.0, 102.0, 103.0]])
    model = _BoundaryModel(image_features)
    model.context_parallel_lm = 2
    model.pg_collection = SimpleNamespace(
        cp=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
        tp=SimpleNamespace(size=lambda: 1, rank=lambda: 0),
    )
    input_ids = torch.tensor([[7, 18, 9, 10, 11, 12, 13, 14]])
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    labels = input_ids.clone()
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    expected_index = torch.tensor([0, 1, 6, 7])

    output, local_loss_mask = model(
        input_ids=input_ids,
        position_ids=torch.arange(8).unsqueeze(0),
        attention_mask=attention_mask,
        labels=labels,
        loss_mask=loss_mask,
        images=torch.ones(1),
    )

    assert output.shape == (4, 1, 3)
    assert torch.equal(output[0, 0], torch.tensor([7.0, 7.0, 7.0]))
    assert torch.equal(output[1, 0], image_features[0])
    assert torch.equal(output[2, 0], torch.tensor([13.0, 13.0, 13.0]))
    assert torch.equal(output[3, 0], torch.tensor([14.0, 14.0, 14.0]))
    assert torch.equal(local_loss_mask, loss_mask.index_select(1, expected_index))
    assert torch.equal(
        model.language_model.last_kwargs["labels"], labels.index_select(1, expected_index)
    )
    assert torch.equal(
        model.language_model.last_kwargs["attention_mask"],
        attention_mask.index_select(1, expected_index),
    )


def test_freeze_skips_modules_absent_from_pipeline_stage():
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.language_model = nn.Linear(4, 4)
    model.vision_model = None
    model.vision_projection = None
    model.sound_model = None
    model.sound_projection = None

    model.freeze(
        freeze_language_model=True,
        freeze_vision_model=True,
        freeze_vision_projection=True,
        freeze_sound_model=True,
        freeze_sound_projection=True,
    )

    assert all(not param.requires_grad for param in model.language_model.parameters())


def test_freeze_sound_modules():
    model = Nemotron35SuperVLModel.__new__(Nemotron35SuperVLModel)
    nn.Module.__init__(model)
    model.language_model = nn.Linear(4, 4)
    model.vision_model = None
    model.vision_projection = None
    model.sound_model = nn.Linear(4, 4)
    model.sound_projection = nn.Linear(4, 4)

    model.freeze(freeze_sound_model=True, freeze_sound_projection=True)

    assert all(param.requires_grad for param in model.language_model.parameters())
    assert all(not param.requires_grad for param in model.sound_model.parameters())
    assert all(not param.requires_grad for param in model.sound_projection.parameters())


@_requires_cuda
def test_vision_dp_over_cp_is_disabled_when_cp_is_one(monkeypatch, single_rank_model_parallel):
    # Sharding images over a one-rank CP group is a no-op wrapped in two
    # collectives, so the model must ignore the request rather than pay for it.
    model_config = _tiny_model_config(vision_dp_over_cp=True)

    model = _build_tiny_model(monkeypatch, model_config)

    assert model_config.vision_dp_over_cp is True
    assert model.vision_dp_over_cp is False


@_requires_cuda
def test_cuda_graph_helper_discovers_nested_language_layers(
    monkeypatch, single_rank_model_parallel
):
    from megatron.core.transformer.cuda_graphs import TECudaGraphHelper

    model_config = _tiny_model_config(
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["mamba"],
        use_te_rng_tracker=True,
        variable_seq_lengths=False,
    )
    model = _build_tiny_model(monkeypatch, model_config).train()

    helper = TECudaGraphHelper(
        model=[model],
        config=model_config.transformer,
        seq_length=model_config.seq_length,
        micro_batch_size=1,
    )

    # MCore locates the exposed root ``decoder`` and then unwraps multimodal
    # roots to their nested language model for layer discovery.
    assert helper.chunks_with_decoder == [model.language_model]
    assert helper.chunks_with_decoder[0].decoder is model.decoder
    assert helper.num_layers_per_chunk[0] > 0


@_requires_cuda
def test_real_radio_image_forward_with_collator_owned_cp1_packing(
    monkeypatch, single_rank_model_parallel
):
    model = _build_tiny_model(monkeypatch, _tiny_model_config()).eval()
    input_ids = torch.tensor([[7, 18, 9, 10]], device="cuda")
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
    caller_packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=4,
        max_seqlen_kv=4,
        total_tokens=4,
    )

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            padding_mask=torch.zeros_like(input_ids, dtype=torch.bool),
            packed_seq_params=caller_packed_seq_params,
            pixel_values=torch.randn(1, 3, 32, 32, device="cuda"),
            imgs_sizes=torch.tensor([[32, 32]], dtype=torch.int32, device="cuda"),
            num_frames=torch.tensor([1], dtype=torch.int32, device="cuda"),
        )

    assert output.shape == (1, 4, 128)
    assert torch.isfinite(output).all()


@pytest.mark.timeout(300)
@_requires_cuda
def test_real_packed_multimodal_optimizer_step(monkeypatch, single_rank_model_parallel):
    model_config = _tiny_model_config(temporal_patch_dim=1, separate_video_embedder=False)
    model = _build_tiny_model(monkeypatch, model_config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    input_ids = torch.tensor([[7, 18, 9, 0, 11, 18, 12, 0]], device="cuda")
    labels = torch.tensor([[18, 9, -100, -100, 18, 12, -100, -100]], device="cuda")
    loss_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]], device="cuda")
    padding_mask = torch.tensor(
        [[False, False, False, True, False, False, False, True]], device="cuda"
    )
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32, device="cuda")
    cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=4,
        max_seqlen_kv=4,
        total_tokens=8,
    )

    optimizer.zero_grad(set_to_none=True)
    per_token_loss = model(
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        padding_mask=padding_mask,
        packed_seq_params=packed_seq_params,
        pixel_values=torch.randn(2, 3, 32, 32, device="cuda"),
        imgs_sizes=torch.tensor([[32, 32], [32, 32]], dtype=torch.int32, device="cuda"),
    )
    loss = (per_token_loss.float() * loss_mask).sum() / loss_mask.sum()
    loss.backward()

    updated_parameter = next(
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
    )
    parameter_before_step = updated_parameter.detach().clone()
    optimizer.step()

    assert torch.isfinite(loss)
    assert not torch.equal(updated_parameter, parameter_before_step)


@_requires_cuda
def test_real_radio_multiframe_video_forward(monkeypatch, single_rank_model_parallel):
    model = _build_tiny_model(monkeypatch, _tiny_model_config()).eval()
    input_ids = torch.tensor([[7, 18, 9, 10]], device="cuda")

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
            pixel_values=torch.randn(2, 3, 32, 32, device="cuda"),
            imgs_sizes=torch.tensor([[32, 32], [32, 32]], dtype=torch.int32, device="cuda"),
            num_frames=torch.tensor([2], dtype=torch.int32, device="cuda"),
        )

    assert output.shape == (1, 4, 128)
    assert torch.isfinite(output).all()


@_requires_cuda
def test_rectangular_image_and_video_use_exact_visual_token_counts(
    monkeypatch, single_rank_model_parallel
):
    model = _build_tiny_model(monkeypatch, _tiny_model_config(vision_final_layernorm=True)).eval()

    assert model.vision_model.decoder.final_layernorm is not None
    assert model.vision_model.video_embedder is not None

    # A 32x64 input has a 2x4 patch grid and therefore two visual tokens
    # after the spatial 2x2 shuffle. Exercise both the image embedder and the
    # separate two-frame video embedder against that non-square grid.
    image_input_ids = torch.tensor([[7, 18, 18, 9]], device="cuda")
    video_input_ids = torch.tensor([[7, 18, 18, 18, 18, 9]], device="cuda")
    image_sizes = torch.tensor([[32, 64]], dtype=torch.int32, device="cuda")
    video_sizes = torch.tensor([[32, 64]] * 4, dtype=torch.int32, device="cuda")

    with torch.no_grad():
        image_output = model(
            input_ids=image_input_ids,
            attention_mask=torch.ones_like(image_input_ids, dtype=torch.bool),
            pixel_values=torch.randn(1, 3, 32, 64, device="cuda"),
            imgs_sizes=image_sizes,
            num_frames=torch.tensor([1], dtype=torch.int32, device="cuda"),
        )
        video_output = model(
            input_ids=video_input_ids,
            attention_mask=torch.ones_like(video_input_ids, dtype=torch.bool),
            pixel_values=torch.randn(4, 3, 32, 64, device="cuda"),
            imgs_sizes=video_sizes,
            num_frames=torch.tensor([4], dtype=torch.int32, device="cuda"),
        )

    assert image_output.shape == (1, 4, 128)
    assert video_output.shape == (1, 6, 128)
    assert torch.isfinite(image_output).all()
    assert torch.isfinite(video_output).all()


@_requires_cuda
def test_real_radio_ragged_rectangular_multiframe_video_forward(
    monkeypatch, single_rank_model_parallel
):
    model = _build_tiny_model(monkeypatch, _tiny_model_config()).eval()
    input_ids = torch.tensor([[7, 18, 18, 18, 18, 18, 9, 10]], device="cuda")
    patch_features = 3 * model.patch_dim**2

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
            pixel_values=torch.randn(1, 40, patch_features, device="cuda"),
            imgs_sizes=torch.tensor(
                [[32, 64], [32, 64], [32, 96], [32, 96]], dtype=torch.int32, device="cuda"
            ),
            num_frames=torch.tensor([2, 2], dtype=torch.int32, device="cuda"),
        )

    assert output.shape == (1, 8, 128)
    assert torch.isfinite(output).all()


@_requires_cuda
def test_real_parakeet_sound_forward_through_the_built_model(
    monkeypatch, single_rank_model_parallel
):
    model = _build_tiny_model(monkeypatch, _tiny_model_config(has_sound=True)).eval()

    assert isinstance(model.sound_model, BridgeSoundEncoder)
    assert model.sound_model.encoder.dtype == torch.bfloat16
    assert model.sound_token_index == 19
    # 64 valid mel frames subsample to eight sound tokens.
    sound_length = torch.tensor([64], device="cuda")
    num_sound_tokens = int(model.sound_model.encoder._get_subsampling_output_length(sound_length))
    input_ids = torch.tensor([[7] + [19] * num_sound_tokens + [9]], device="cuda")

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids, dtype=torch.bool),
            sound_clips=torch.randn(1, 64, 16, device="cuda"),
            sound_length=sound_length,
        )

    assert num_sound_tokens == 8
    assert output.shape == (1, num_sound_tokens + 2, 128)
    assert torch.isfinite(output).all()


@_requires_cuda
def test_packed_mamba_resets_state_between_samples(monkeypatch, single_rank_model_parallel):
    model = _build_tiny_model(monkeypatch, _tiny_model_config()).eval()

    def forward(input_ids, padding_mask, cu_seqlens, cu_seqlens_padded):
        caller_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=4,
            max_seqlen_kv=4,
            total_tokens=input_ids.size(1),
        )
        return model(
            input_ids=input_ids,
            padding_mask=padding_mask,
            packed_seq_params=caller_packed_seq_params,
        )

    input_ids = torch.tensor([[7, 8, 9, 0, 11, 12, 0, 0]], device="cuda")
    padding_mask = torch.tensor(
        [[False, False, False, True, False, False, True, True]], device="cuda"
    )
    cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
    cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")

    with torch.no_grad():
        packed_output = forward(input_ids, padding_mask, cu_seqlens, cu_seqlens_padded)
        first_output = forward(
            input_ids[:, :4],
            padding_mask[:, :4],
            torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        )
        second_output = forward(
            input_ids[:, 4:],
            padding_mask[:, 4:],
            torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        )

    expected = torch.cat((first_output, second_output), dim=1)
    torch.testing.assert_close(packed_output, expected)


_CP_SIZE = 2


@_requires_cuda
def test_vision_dp_over_cp_matches_unsharded_encoder(monkeypatch):
    """The sharded vision tower returns, on every CP rank, the features of the unsharded one.

    It covers every split shape: fewer images than ranks (MCore injects placeholder
    images), an exact split, and a remainder that lands on the last rank.
    """
    if Utils.world_size % _CP_SIZE:
        pytest.skip(f"Needs a multiple of {_CP_SIZE} ranks.")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=_CP_SIZE)
    model_parallel_cuda_manual_seed(123)
    try:
        model_config = _tiny_model_config(
            context_parallel_size=_CP_SIZE, vision_dp_over_cp=True, mamba_num_groups=_CP_SIZE
        )
        model_config.mamba_num_heads = 8
        model = _build_tiny_model(monkeypatch, model_config).eval()

        # Each rank initializes its own weights, so replicate rank 0's. Real
        # training keeps the vision tower identical across CP ranks; without this
        # the comparison below would fail on weight divergence, not on sharding.
        with torch.no_grad():
            for tensor in list(model.parameters()) + list(model.buffers()):
                torch.distributed.broadcast(tensor.data, src=0)

        for num_images in (1, 2, 3):
            generator = torch.Generator(device="cpu").manual_seed(1234 + num_images)
            images = torch.randn(num_images, 3, 32, 32, generator=generator).cuda()
            imgs_sizes = torch.tensor([[32, 32]] * num_images, dtype=torch.int32, device="cuda")
            num_frames = torch.tensor([1] * num_images, dtype=torch.int32, device="cuda")

            with torch.no_grad():
                model.vision_dp_over_cp = True
                sharded = model._encode_images(images, imgs_sizes, None, num_frames)

                model.vision_dp_over_cp = False
                reference = model._encode_images(images, imgs_sizes, None, num_frames)
            model.vision_dp_over_cp = True

            assert sharded.shape == reference.shape, num_images
            max_delta = (sharded.float() - reference.float()).abs().max().item()
            assert max_delta < 1e-2, f"num_images={num_images}: max abs delta {max_delta}"
    finally:
        Utils.destroy_model_parallel()
