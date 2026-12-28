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

"""Toy Nemotron-3 Nano Omni checkpoints in the release's layout: exact round trips and logits on GPU.

The release names a remote-code config class. Exercise Bridge directly without registering
fixture configs in Transformers or contacting the Hugging Face Hub.
"""

import json
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl import (
    super_vl_builder as super_vl_builder_module,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    patchify_dynamic_images,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_bridge import (
    NemotronOmniBridge,
    NemotronSuperOmniBridge,
    _LegacyNemotronOmniBridge,
    load_omni_config,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

_IMAGE_TOKEN_ID = 18
_VIDEO_TOKEN_ID = 19
_SOUND_TOKEN_ID = 27
_PATCH = 16

_TEXT = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "hybrid_override_pattern": "M*EM",
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "mamba_num_heads": 8,
    "mamba_head_dim": 16,
    "n_groups": 2,
    "ssm_state_size": 16,
    "chunk_size": 128,
    "conv_kernel": 4,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "moe_shared_expert_intermediate_size": 48,
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "mlp_hidden_act": "relu2",
    "layer_norm_epsilon": 1e-5,
    "residual_in_fp32": False,
    "tie_word_embeddings": False,
    "max_position_embeddings": 4096,
}
_VISION = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2.0,
    "patch_size": _PATCH,
    "num_cls_tokens": 3,
    "num_registers": 7,
    "video_temporal_patch_size": 2,
    "summary_idxs": [0, 1],
}
_AUDIO = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "num_mel_bins": 16,
    "subsampling_factor": 8,
    "conv_kernel_size": 9,
    "convolution_bias": False,
    "attention_bias": False,
    "projection_hidden_size": 48,
    "projection_bias": False,
}
_PROJECTOR_HIDDEN_SIZE = 96

# The release keeps the router score correction biases and the RADIO input normalization in FP32,
# the sound BatchNorm step counters in INT64 and every other tensor in BF16.
_FP32_SUFFIXES = ("mixer.gate.e_score_correction_bias",)
# The release has no RADIO layer scales (they are the identity) and no RADIO summary indexes.
_DROPPED_SUBSTRINGS = (".layer_scale1.", ".layer_scale2.", "radio_model.summary_idxs")
# Megatron holds the Mamba A_log and D in FP32, as for Nemotron-H, and exports them in FP32.
_MEGATRON_FP32_SUFFIXES = ("mixer.A_log", "mixer.D")


@pytest.fixture
def tiny_radio(monkeypatch):
    """Size the Megatron RADIO tower like the toy's (the builder builds RADIO ViT-H)."""
    make_vision_config = super_vl_builder_module._make_omni_vision_config

    def make_tiny_vision_config(settings, language_cfg):
        vision_cfg = make_vision_config(settings, language_cfg)
        vision_cfg.num_layers = _VISION["num_hidden_layers"]
        vision_cfg.hidden_size = _VISION["hidden_size"]
        vision_cfg.ffn_hidden_size = int(_VISION["hidden_size"] * _VISION["mlp_ratio"])
        vision_cfg.num_attention_heads = _VISION["num_attention_heads"]
        vision_cfg.num_query_groups = _VISION["num_attention_heads"]
        vision_cfg.kv_channels = _VISION["hidden_size"] // _VISION["num_attention_heads"]
        return vision_cfg

    monkeypatch.setattr(
        super_vl_builder_module, "_make_omni_vision_config", make_tiny_vision_config
    )


def _release_config(label: str = "NemotronH_Nano_Omni_Reasoning_V3") -> dict:
    """The toy in the ``config.json`` schema of nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16."""
    return {
        "architectures": [label],
        "model_type": label,
        "auto_map": {
            "AutoConfig": f"configuration.{label}_Config",
            "AutoModelForCausalLM": f"modeling.{label}",
        },
        "llm_config": {
            **_TEXT,
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "torch_dtype": "bfloat16",
        },
        "vision_config": {
            "architectures": ["RADIOModel"],
            "patch_size": _PATCH,
            "max_resolution": 2048,
            "separate_video_embedder": True,
            "video_temporal_patch_size": 2,
        },
        "sound_config": {"model_type": "parakeet", **_AUDIO, "sampling_rate": 16000},
        "projector_hidden_size": _PROJECTOR_HIDDEN_SIZE,
        "vit_hidden_size": _VISION["hidden_size"],
        "downsample_ratio": 0.5,
        "img_context_token_id": _IMAGE_TOKEN_ID,
        "video_context_token_id": _VIDEO_TOKEN_ID,
        "sound_context_token_id": _SOUND_TOKEN_ID,
        "video_pruning_rate": 0.0,
        "torch_dtype": "bfloat16",
    }


def test_omni_loads_release_metadata_without_checkpoint_code(tmp_path):
    from transformers import AutoConfig
    from transformers.models.nemotron_h_omni.configuration_nemotron_h_omni import (
        NemotronH_Omni_Reasoning_V3_Config,
    )

    data = _release_config()
    data["img_context_token_id"] = 42
    data["trust_remote_code"] = True
    data["attribute_map"] = {"trust_remote_code": "use_thumbnail"}
    data["use_thumbnail"] = True
    data["vision_config"]["auto_map"] = {"AutoConfig": "configuration.RadioConfig"}
    (tmp_path / "config.json").write_text(json.dumps(data))
    (tmp_path / "configuration.py").write_text("raise AssertionError('checkpoint import')")

    assert AutoBridge.can_handle(tmp_path)
    bridge = AutoBridge.from_hf_pretrained(tmp_path, trust_remote_code=False)
    config = bridge.get_model_config()
    assert config.hybrid_layer_pattern == "M*EM"
    assert config.params_dtype == torch.bfloat16
    assert config.separate_video_embedder and config.temporal_patch_dim == 2
    assert config.image_token_index == 42
    assert config.sound_context_token_id == _SOUND_TOKEN_ID
    assert config.sound_config["model_type"] == "parakeet"
    assert not bridge._model_bridge.ADDITIONAL_FILE_PATTERNS
    hf_config = bridge.hf_pretrained.config
    assert isinstance(hf_config, NemotronH_Omni_Reasoning_V3_Config)
    assert hf_config.audio_config.model_type == "parakeet_encoder"
    assert not AutoBridge.from_hf_config(hf_config).trust_remote_code
    exported = tmp_path / "export"
    hf_config.save_pretrained(exported)
    bridge._model_bridge.postprocess_hf_export_artifacts(exported)
    native = AutoConfig.from_pretrained(exported, trust_remote_code=False)
    assert native.model_type == "nemotron_h_omni"
    assert native.text_config.model_type == "nemotron_h"
    assert AutoBridge.from_hf_config(native).get_model_config().sound_config == config.sound_config


@pytest.mark.parametrize("legacy_flag", [None, False, True])
def test_native_omni_video_projection(tmp_path, legacy_flag):
    from transformers import AutoConfig

    data = _release_config()
    if legacy_flag is None:
        del data["vision_config"]["separate_video_embedder"]
    else:
        data["vision_config"]["separate_video_embedder"] = legacy_flag
    (tmp_path / "config.json").write_text(json.dumps(data))
    native = load_omni_config(tmp_path)
    native.save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert config.model_type == "nemotron_h_omni"
    assert getattr(config.vision_config, "separate_video_embedder", None) is legacy_flag

    bridge = AutoBridge.from_hf_config(config)
    model_config = bridge.get_model_config()
    expected_video = legacy_flag is not False
    assert model_config.separate_video_embedder is expected_video
    assert model_config.temporal_patch_dim == (2 if expected_video else 1)
    assert model_config.temporal_ckpt_compat is (legacy_flag is True)
    assert bridge._model_bridge._hf_requires_video_embedder(config) is expected_video


def test_native_omni_defaults_do_not_turn_dense_v2_into_moe(tmp_path):
    data = _release_config("NemotronH_Nano_VL_V2")
    del data["llm_config"]["n_routed_experts"]
    (tmp_path / "config.json").write_text(json.dumps(data))

    with pytest.raises(ValueError, match="Dense Nemotron Nano v2 VL"):
        load_omni_config(tmp_path)


def test_omni_import_disables_tokenizer_code(tmp_path):
    """An omitted trust flag can cause AutoTokenizer to prompt during conversion."""
    (tmp_path / "config.json").write_text(json.dumps(_release_config()))
    with (
        patch("megatron.bridge.conversion.checkpoint.temporary_distributed_context"),
        patch.object(AutoBridge, "get_model"),
        patch("megatron.bridge.conversion.checkpoint.save_megatron_model") as save,
    ):
        AutoBridge.import_ckpt(tmp_path, tmp_path / "megatron", trust_remote_code=False)
    assert save.call_args.kwargs["hf_tokenizer_kwargs"]["trust_remote_code"] is False


def _hf_model():
    """Transformers' Nemotron Omni model at toy size, with random weights."""
    from transformers.models.nemotron_h_omni.configuration_nemotron_h_omni import (
        NemotronH_Omni_Reasoning_V3_Config,
    )
    from transformers.models.nemotron_h_omni.modeling_nemotron_h_omni import (
        NemotronH_Omni_Reasoning_V3,
    )

    config = NemotronH_Omni_Reasoning_V3_Config(
        text_config=_TEXT,
        vision_config=_VISION,
        audio_config=_AUDIO,
        projector_hidden_size=_PROJECTOR_HIDDEN_SIZE,
        vision_hidden_size=_VISION["hidden_size"],
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
        audio_token_id=_SOUND_TOKEN_ID,
        video_temporal_patch_size=2,
        video_pruning_rate=0.0,
    )
    model = NemotronH_Omni_Reasoning_V3(config)
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            if not tensor.is_floating_point() or any(
                part in name for part in ("layer_scale", "inv_freq")
            ):
                continue
            noise = torch.randn(tensor.shape, generator=generator)
            # Norm gains, biases and running statistics move off their initial values;
            # matrices are redrawn.
            if tensor.dim() <= 1:
                tensor.add_(noise.mul_(0.1))
                if "running_var" in name:
                    tensor.abs_().add_(0.5)
            else:
                tensor.copy_(noise.mul_(0.05))
    return model.eval()


def _saved_tensors(path) -> dict[str, torch.Tensor]:
    tensors = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, "pt") as handle:
            tensors.update({name: handle.get_tensor(name) for name in handle.keys()})
    return tensors


def _write_toy_checkpoint(
    path, *, release_dtypes: bool, label: str = "NemotronH_Nano_Omni_Reasoning_V3"
):
    """Write a toy checkpoint on rank 0, wait for it on every rank, and return it.

    Transformers saves Nemotron Omni under the release's tensor names. The release also
    stores the RADIO input normalization and the mel feature extractor's buffers, which no
    model reads, and omits RADIO's identity layer scales. With ``release_dtypes`` the
    tensors use the release's dtypes, else FP32. ``label`` is the config's architecture.
    """
    model = _hf_model()
    if torch.distributed.get_rank() == 0:
        model.save_pretrained(path)
        tensors = {
            name: tensor
            for name, tensor in _saved_tensors(path).items()
            if not any(part in name for part in _DROPPED_SUBSTRINGS)
        }
        generator = torch.Generator().manual_seed(4321)
        tensors["vision_model.radio_model.input_conditioner.norm_mean"] = torch.rand(
            3, 1, 1, generator=generator
        )
        tensors["vision_model.radio_model.input_conditioner.norm_std"] = torch.rand(
            3, 1, 1, generator=generator
        )
        tensors["sound_encoder.encoder.feature_extractor.featurizer.fb"] = torch.rand(
            1, _AUDIO["num_mel_bins"], 9, generator=generator
        )
        tensors["sound_encoder.encoder.feature_extractor.featurizer.window"] = torch.rand(
            32, generator=generator
        )
        if release_dtypes:
            tensors = {
                name: (
                    tensor
                    if not tensor.is_floating_point()
                    or name.endswith(_FP32_SUFFIXES)
                    or "input_conditioner" in name
                    else tensor.to(torch.bfloat16)
                )
                for name, tensor in tensors.items()
            }
        for file in path.glob("model*.safetensors*"):
            file.unlink()
        save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
        # Keep the release's config schema rather than the one Transformers writes.
        (path / "config.json").write_text(json.dumps(_release_config(label)))
    torch.distributed.barrier()
    return model, _saved_tensors(path)


def _assert_exported_exactly(exported: dict, expected: dict) -> None:
    """Every source tensor comes back with its values and dtype, A_log and D in FP32."""
    assert set(exported) == set(expected)
    for tensor_name, tensor in exported.items():
        reference = expected[tensor_name]
        if tensor_name.endswith(_MEGATRON_FP32_SUFFIXES):
            reference = reference.float()
        assert tensor.dtype == reference.dtype, tensor_name
        assert torch.equal(tensor, reference), tensor_name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
@pytest.mark.usefixtures("tiny_radio")
class TestNemotronOmniWeightRoundTrip:
    """A toy checkpoint with the release's tensor names and dtypes converts there and back exactly.

    The model is built like the conversion CLI builds it, without the BF16 module wrapper. The
    Mamba A_log and D come back in FP32, the dtype Megatron holds them in, with the same values.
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
        # The Mamba mixers initialize their weights under Megatron's model-parallel RNG.
        model_parallel_cuda_manual_seed(123)
        name = (
            f"nemotron_omni_round_trip_tp{tensor_parallel_size}"
            f"_pp{pipeline_parallel_size}_ep{expert_parallel_size}"
        )
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            _, expected = _write_toy_checkpoint(hf_path, release_dtypes=True)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.pipeline_model_parallel_size = pipeline_parallel_size
            model_config.expert_model_parallel_size = expert_parallel_size
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert type(bridge._model_bridge) is NemotronOmniBridge
        assert model_config.has_sound is True
        _assert_exported_exactly(exported, expected)

    def test_native_video_projection_import_and_export(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        key = "vision_model.radio_model.model.patch_generator.video_embedder.weight"
        with TempNamedDir(tmp_path_dist_ckpt / "native_video") as hf_path:
            _, expected = _write_toy_checkpoint(hf_path, release_dtypes=True)
            if torch.distributed.get_rank() == 0:
                native = load_omni_config(hf_path)
                del native.vision_config.separate_video_embedder
                native.save_pretrained(hf_path)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(hf_path, trust_remote_code=False)
            models = bridge.get_model(
                bridge.get_model_config(), wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            weight = models[0].vision_model.video_embedder.weight
            assert torch.equal(weight.detach().cpu(), expected[key])
            # A fallback to the original checkpoint would silently lose this update.
            with torch.no_grad():
                weight.neg_()
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert torch.equal(exported[key], -expected[key])

    @pytest.mark.parametrize(
        ("label", "bridge_class"),
        [
            ("NemotronH_Super_Omni_Reasoning_V3", NemotronSuperOmniBridge),
            ("NemotronH_Nano_VL_V2", _LegacyNemotronOmniBridge),
        ],
        ids=("super_omni", "nano_vl_v2"),
    )
    def test_other_registered_labels_round_trip_exactly(
        self, tmp_path_dist_ckpt, label, bridge_class
    ):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        with TempNamedDir(tmp_path_dist_ckpt / f"nemotron_omni_round_trip_{label}") as hf_path:
            _, expected = _write_toy_checkpoint(hf_path, release_dtypes=True, label=label)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert type(bridge._model_bridge) is bridge_class
        assert model_config.has_sound is True
        _assert_exported_exactly(exported, expected)


def _image_inputs():
    """One 32x64 image: a 2x4 patch grid, which pixel shuffle merges into two tokens."""
    image = torch.randn(1, 3, 32, 64, generator=torch.Generator().manual_seed(11))
    sizes = torch.tensor([[32, 64]])
    hf_kwargs = {
        "pixel_values": patchify_dynamic_images(image, sizes, patch_dim=_PATCH)[0],
        "image_grid_hw": torch.tensor([[2, 4]]),
    }
    megatron_kwargs = {"pixel_values": image, "imgs_sizes": sizes, "num_frames": torch.tensor([1])}
    return hf_kwargs, megatron_kwargs, _IMAGE_TOKEN_ID, 2


def _video_inputs():
    """Four 32x64 frames: two temporal patches of two tokens each."""
    frames = torch.randn(4, 3, 32, 64, generator=torch.Generator().manual_seed(13))
    hf_kwargs = {"pixel_values_videos": frames}
    megatron_kwargs = {
        "pixel_values": frames,
        "imgs_sizes": torch.tensor([[32, 64]] * 4),
        "num_frames": torch.tensor([4]),
    }
    return hf_kwargs, megatron_kwargs, _IMAGE_TOKEN_ID, 4


def _video_features(hf_model, hf_kwargs):
    """Transformers' video features, one tensor per temporal patch.

    Transformers 5.23's forward concatenates the video features as a tuple of tensors, but its
    video encoder returns one tensor, so the reference encodes the video itself.
    """
    output = hf_model.get_video_features(hf_kwargs["pixel_values_videos"])
    output.pooler_output = tuple(output.pooler_output)
    return output


def _audio_inputs():
    """One clip of 63 valid mel frames padded to 64, which subsample to eight sound tokens.

    Transformers counts ``valid + 1`` frames when it selects the encoded rows and Megatron
    counts the valid frames, so the clip length is one where both give eight rows.
    """
    features = torch.randn(
        1, 64, _AUDIO["num_mel_bins"], generator=torch.Generator().manual_seed(17)
    )
    mask = torch.ones(1, 64, dtype=torch.long)
    mask[:, 63:] = 0
    hf_kwargs = {"input_features": features, "input_features_mask": mask}
    megatron_kwargs = {"sound_clips": features, "sound_length": torch.tensor([63])}
    return hf_kwargs, megatron_kwargs, _SOUND_TOKEN_ID, 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
@pytest.mark.usefixtures("tiny_radio")
class TestNemotronOmniForwardMatchesTransformers:
    """FP32 logits of a toy checkpoint match Transformers' Nemotron Omni for every modality.

    Transformers floors the Mamba time step at ``time_step_min`` where the release's remote code
    and Megatron use ``(0, inf)``, so the reference uses ``(0, inf)`` too.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("modality", ["text", "image", "video", "audio"])
    def test_logits_match_transformers(self, tmp_path_dist_ckpt, modality):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        token_ids = torch.randint(30, 200, (1, 20), generator=torch.Generator().manual_seed(7))
        hf_kwargs, megatron_kwargs = {}, {}
        if modality != "text":
            hf_kwargs, megatron_kwargs, token_id, num_tokens = {
                "image": _image_inputs,
                "video": _video_inputs,
                "audio": _audio_inputs,
            }[modality]()
            placeholders = torch.full((1, num_tokens), token_id)
            token_ids = torch.cat([token_ids[:, :6], placeholders, token_ids[:, 6:]], dim=1)
        input_ids = token_ids.cuda()
        hf_kwargs = {name: value.cuda() for name, value in hf_kwargs.items()}
        megatron_kwargs = {name: value.cuda() for name, value in megatron_kwargs.items()}

        with TempNamedDir(tmp_path_dist_ckpt / f"nemotron_omni_forward_{modality}") as hf_path:
            hf_model, _ = _write_toy_checkpoint(hf_path, release_dtypes=False)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.params_dtype = torch.float32
            model_config.bf16 = False
            model_config.autocast_dtype = torch.float32
            # The bridge selects flash attention, which has no FP32 kernel.
            model_config.attention_backend = AttnBackend.unfused
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            torch.distributed.barrier()

        hf_model = hf_model.cuda()
        for module in hf_model.modules():
            if hasattr(module, "time_step_limit"):
                module.time_step_limit = (0.0, float("inf"))
        model = models[0].eval()
        position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            if "pixel_values_videos" in hf_kwargs:
                hf_kwargs = {"mm_encoder_outputs": {"video": _video_features(hf_model, hf_kwargs)}}
            expected = hf_model(input_ids=input_ids, **hf_kwargs).logits
            actual = model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                **megatron_kwargs,
            )

        assert actual.shape == expected.shape
        # The gate for real checkpoints, with a tighter bound in FP32: the same next token and the
        # cosine similarity of the logits. Not elementwise: Transformer Engine computes FP32 GEMMs in
        # TF32 and the Mamba scan kernels pick their tiling by timing, so the logits move by about
        # 1e-3 from one run to the next.
        cosine = torch.nn.functional.cosine_similarity(
            actual.double().flatten(), expected.double().flatten(), dim=0
        ).item()
        assert cosine > 0.9999, cosine
        assert torch.equal(actual[:, -1].argmax(-1), expected[:, -1].argmax(-1))
