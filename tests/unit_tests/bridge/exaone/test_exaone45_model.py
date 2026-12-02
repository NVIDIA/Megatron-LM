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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/exaone45/test_vision_model.py
# Source license: Apache-2.0.

"""EXAONE 4.5 model tests: process groups, freezing, masks, positions, MTP inputs and recompute."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from transformers.models.exaone4_5.configuration_exaone4_5 import Exaone4_5_Config

from megatron.bridge.models.exaone.exaone45.exaone45_bridge import Exaone45Bridge
from megatron.bridge.models.exaone.exaone45.exaone45_builder import Exaone45ModelBuilder
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.model import Exaone45Model
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.rope import (
    Exaone45MultimodalRotaryEmbedding,
)
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.text_model import Exaone45GPTModel
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.transformer_block import (
    Exaone45VisionTransformerBlock,
)
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.utils import (
    Exaone45VisionPatchMerger,
    PatchMergerSubmodules,
)
from megatron.bridge.models.exaone.exaone45.modelling_exaone45.vision_model import (
    Exaone45VisionModel,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler, process_mtp_loss
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

_MODELLING = "megatron.bridge.models.exaone.exaone45.modelling_exaone45"
_VISION_MODULE = f"{_MODELLING}.vision_model"

IMAGE, VIDEO, VISION_START, VISION_END = 67, 68, 73, 74
# One image (2 placeholders) and one video (1 placeholder) between text tokens.
INPUT_IDS = torch.tensor([[11, VISION_START, IMAGE, IMAGE, VISION_END, VIDEO, 12, 13]])
TEXT_POSITIONS = [[True, True, False, False, True, False, True, True]]


@pytest.mark.parametrize("explicit", [False, True], ids=["mpu_groups", "explicit_groups"])
def test_vision_model_builds_its_decoder_and_merger_in_its_process_groups(explicit):
    config = SimpleNamespace(hidden_size=64, num_attention_heads=4, patch_size=14)
    process_groups = SimpleNamespace(tp=Mock(), cp=Mock())
    # The global groups are the default; a model given a collection must not read them.
    mpu_groups = (
        {"side_effect": AssertionError("used the global groups")}
        if explicit
        else {"return_value": process_groups}
    )

    with (
        patch(f"{_VISION_MODULE}.VisionModule.__init__", return_value=None),
        patch(f"{_VISION_MODULE}.ProcessGroupCollection.use_mpu_process_groups", **mpu_groups),
        patch(f"{_VISION_MODULE}.Exaone45VisionPatchEmbed"),
        patch(f"{_VISION_MODULE}.Exaone45VisionRotaryEmbedding"),
        patch(f"{_VISION_MODULE}.Exaone45VisionTransformerBlock") as decoder,
        patch(f"{_VISION_MODULE}.Exaone45VisionPatchMerger") as merger,
    ):
        model = Exaone45VisionModel(
            config, Mock(), Mock(), pg_collection=process_groups if explicit else None
        )

    assert model.pg_collection is process_groups
    assert model.tp_group is process_groups.tp
    assert model.cp_group is process_groups.cp
    assert decoder.call_args.kwargs["pg_collection"] is process_groups
    assert merger.call_args.kwargs.get("tp_group") is process_groups.tp


def test_patch_merger_builds_its_linears_in_its_tensor_parallel_group():
    config = SimpleNamespace(
        hidden_size=8,
        spatial_merge_size=2,
        layernorm_epsilon=1e-6,
        init_method=None,
        output_layer_init_method=None,
        add_bias_linear=True,
        out_hidden_size=16,
    )
    submodules = PatchMergerSubmodules(
        patch_norm=object(), linear_fc1=object(), linear_fc2=object()
    )
    tp_group = object()

    with patch(f"{_MODELLING}.utils.build_module") as build_module:
        Exaone45VisionPatchMerger(config, submodules, tp_group=tp_group)

    built = {call.args[0]: call.kwargs for call in build_module.call_args_list}
    assert built[submodules.linear_fc1]["tp_group"] is tp_group
    assert built[submodules.linear_fc2]["tp_group"] is tp_group


class TestFreeze:
    @staticmethod
    def _model() -> Exaone45Model:
        model = Exaone45Model.__new__(Exaone45Model)
        torch.nn.Module.__init__(model)
        model.language_model = torch.nn.Module()
        model.language_model.decoder = torch.nn.Linear(2, 2)
        model.language_model.mtp = torch.nn.Linear(2, 2)
        model.vision_model = torch.nn.Module()
        model.vision_model.patch_embed = torch.nn.Linear(2, 2)
        model.vision_model.decoder = torch.nn.Linear(2, 2)
        model.vision_model.merger = torch.nn.Linear(2, 2)
        return model

    @staticmethod
    def _trainable(module: torch.nn.Module) -> bool:
        flags = {param.requires_grad for param in module.parameters()}
        assert len(flags) == 1
        return flags.pop()

    @pytest.mark.parametrize(
        ("freeze_vision_model", "freeze_vision_projection", "encoder", "projection"),
        [(True, False, False, True), (False, True, True, False), (True, True, False, False)],
        ids=["vision_model", "vision_projection", "both"],
    )
    def test_vision_model_and_projection_freeze_separately(
        self, freeze_vision_model, freeze_vision_projection, encoder, projection
    ):
        model = self._model()

        model.freeze(
            freeze_language_model=False,
            freeze_vision_model=freeze_vision_model,
            freeze_vision_projection=freeze_vision_projection,
            freeze_mtp_model=False,
        )

        # The projection is the patch merger; the vision model is everything else in the tower.
        assert self._trainable(model.vision_model.patch_embed) is encoder
        assert self._trainable(model.vision_model.decoder) is encoder
        assert self._trainable(model.vision_model.merger) is projection
        assert self._trainable(model.language_model)

    def test_freeze_mtp_model_without_freezing_language_model(self):
        model = self._model()

        model.freeze(
            freeze_language_model=False,
            freeze_vision_model=False,
            freeze_vision_projection=False,
            freeze_mtp_model=True,
        )

        assert self._trainable(model.language_model.decoder)
        assert not self._trainable(model.language_model.mtp)
        assert self._trainable(model.vision_model)

    def test_language_freeze_can_leave_mtp_trainable(self):
        model = self._model()

        model.freeze(
            freeze_language_model=True,
            freeze_vision_model=False,
            freeze_vision_projection=False,
            freeze_mtp_model=False,
        )

        assert not self._trainable(model.language_model.decoder)
        assert self._trainable(model.language_model.mtp)
        assert self._trainable(model.vision_model)


class TestAttentionMask:
    @staticmethod
    def _causal(batch: int, sequence: int) -> torch.Tensor:
        return torch.ones(sequence, sequence, dtype=torch.bool).triu(1).expand(batch, 1, -1, -1)

    @pytest.mark.parametrize("batch", [1, 2])
    def test_accepts_no_mask_or_the_causal_mask(self, batch):
        input_ids = torch.zeros(2, 6, dtype=torch.long)

        Exaone45Model._check_attention_mask(None, input_ids)
        Exaone45Model._check_attention_mask(self._causal(batch, 6), input_ids)
        Exaone45Model._check_attention_mask(self._causal(batch, 6), None)

    def test_rejects_padding_restrictions(self):
        mask = self._causal(2, 6).clone()
        # Left padding of the second sequence: its first two keys are masked for every query.
        mask[1, :, :, :2] = True

        with pytest.raises(ValueError, match="causal attention only"):
            Exaone45Model._check_attention_mask(mask, torch.zeros(2, 6, dtype=torch.long))

    @pytest.mark.parametrize(
        "mask",
        [
            torch.ones(2, 6, dtype=torch.bool),
            torch.ones(6, 6, dtype=torch.bool).triu(1).expand(2, 1, 6, 6).float(),
            torch.ones(5, 5, dtype=torch.bool).triu(1).expand(2, 1, 5, 5),
            torch.ones(6, 6, dtype=torch.bool).triu(1).expand(3, 1, 6, 6),
        ],
        ids=["hf_padding_mask", "float_mask", "wrong_length", "wrong_batch"],
    )
    def test_rejects_masks_that_are_not_megatron_attention_masks(self, mask):
        with pytest.raises(ValueError, match="Megatron boolean"):
            Exaone45Model._check_attention_mask(mask, torch.zeros(2, 6, dtype=torch.long))


class _RecordingLanguageModel:
    def __init__(self, mtp_process: bool):
        self.mtp_process = mtp_process
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return torch.zeros(1)


def _later_stage(
    *, mtp_process: bool, position_embedding_type: str = "rope", cp_size: int = 1, cp_rank: int = 0
) -> Exaone45Model:
    """A later pipeline stage of Exaone45Model (no vision tower or embeddings) around a recording LM."""
    model = Exaone45Model.__new__(Exaone45Model)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model.image_token_id = IMAGE
    model.video_token_id = VIDEO
    model.vision_start_token_id = VISION_START
    model.spatial_merge_size = 2
    model.position_embedding_type = position_embedding_type
    model.pg_collection = SimpleNamespace(
        cp=SimpleNamespace(rank=lambda: cp_rank, size=lambda: cp_size)
    )
    model.language_model = _RecordingLanguageModel(mtp_process)
    return model


@pytest.fixture
def _no_nvtx(monkeypatch):
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda *_args, **_kwargs: None)


@pytest.mark.usefixtures("_no_nvtx")
class TestMTPInputs:
    """The language model's MTP block reads token IDs and a vision-placeholder mask."""

    def test_mtp_stage_gets_token_ids_positions_and_vision_mask(self):
        model = _later_stage(mtp_process=True)
        labels = torch.roll(INPUT_IDS, -1, dims=1)
        loss_mask = torch.ones(INPUT_IDS.shape)

        _, returned_loss_mask = model.forward(
            input_ids=INPUT_IDS, labels=labels, loss_mask=loss_mask
        )

        kwargs = model.language_model.kwargs
        assert torch.equal(kwargs["input_ids"], INPUT_IDS)
        assert torch.equal(kwargs["position_ids"], torch.arange(INPUT_IDS.size(1)).unsqueeze(0))
        assert kwargs["mtp_input_mask"].tolist() == TEXT_POSITIONS
        assert kwargs["mtp_input_mask"].shape == kwargs["labels"].shape
        assert kwargs["decoder_input"] is None
        assert kwargs["labels"] is labels
        assert returned_loss_mask is loss_mask

    def test_stage_without_mtp_keeps_its_language_model_inputs(self):
        model = _later_stage(mtp_process=False)

        model.forward(input_ids=INPUT_IDS)

        kwargs = model.language_model.kwargs
        assert kwargs["input_ids"] is None
        assert kwargs["position_ids"] is None
        assert kwargs["mtp_input_mask"] is None

    def test_mtp_mask_follows_dataset_vision_masks(self):
        model = _later_stage(mtp_process=True)
        # Dataset masks take precedence over token-ID matching, as in reorganize_inputs.
        image_input_mask = torch.zeros(INPUT_IDS.shape, dtype=torch.bool)
        image_input_mask[0, 2] = True
        video_input_mask = torch.zeros(INPUT_IDS.shape, dtype=torch.bool)
        video_input_mask[0, 5] = True

        model.forward(
            input_ids=INPUT_IDS,
            image_input_mask=image_input_mask,
            video_input_mask=video_input_mask,
        )

        assert model.language_model.kwargs["mtp_input_mask"].tolist() == [
            [True, True, False, True, True, False, True, True]
        ]

    @pytest.mark.parametrize("cp_rank", [0, 1])
    def test_mtp_inputs_use_the_zigzag_context_parallel_split(self, cp_rank):
        model = _later_stage(mtp_process=True, cp_size=2, cp_rank=cp_rank)

        input_ids, position_ids, mtp_input_mask = model._get_mtp_inputs(
            INPUT_IDS,
            None,
            image_input_mask=None,
            video_input_mask=None,
            cp_size=2,
            cp_rank=cp_rank,
        )

        # Chunks r and 2 * cp_size - 1 - r of four, as split_data_cp_rank gives the labels and decoder input.
        positions = [[0, 1, 6, 7], [2, 3, 4, 5]][cp_rank]
        assert position_ids.tolist() == [positions]
        assert input_ids.tolist() == [INPUT_IDS[0, positions].tolist()]
        assert mtp_input_mask.tolist() == [[TEXT_POSITIONS[0][p] for p in positions]]

    def test_mrope_position_ids_stay_full_length(self):
        model = _later_stage(
            mtp_process=True, position_embedding_type="mrope", cp_size=2, cp_rank=1
        )
        mrope_position_ids = torch.arange(3 * INPUT_IDS.numel()).reshape(3, 1, -1)

        input_ids, position_ids, _ = model._get_mtp_inputs(
            INPUT_IDS,
            mrope_position_ids,
            image_input_mask=None,
            video_input_mask=None,
            cp_size=2,
            cp_rank=1,
        )

        # The multimodal rotary embedding splits the full positions across CP ranks itself.
        assert position_ids is mrope_position_ids
        assert input_ids.tolist() == [[IMAGE, IMAGE, VISION_END, VIDEO]]

    def test_language_model_forwards_mtp_input_mask_to_postprocess(self):
        preprocess_output = (torch.zeros(4, 1, 2), None, None, None, None)
        recorded = {}

        class _DummyLanguageModel:
            mtp_process = True

            def __init__(self):
                self.decoder = lambda **_kwargs: torch.zeros(4, 1, 2)

            def _preprocess(self, **_kwargs):
                return preprocess_output

            def _postprocess(self, **kwargs):
                recorded.update(kwargs)
                return "ok"

        mtp_input_mask = torch.tensor([[True, False, True, True]])

        output = Exaone45GPTModel.forward(
            _DummyLanguageModel(),
            input_ids=torch.zeros(1, 4, dtype=torch.long),
            position_ids=torch.arange(4).unsqueeze(0),
            attention_mask=None,
            mtp_input_mask=mtp_input_mask,
        )

        assert output == "ok"
        assert recorded["mtp_input_mask"] is mtp_input_mask
        assert recorded["mtp_in_postprocess"] is True

    def test_mtp_loss_skips_predictions_conditioned_on_vision_placeholders(self, monkeypatch):
        """Megatron Core's MTP loss drops every depth-1 prediction whose input is a vision placeholder."""
        monkeypatch.setattr(MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))
        model = _later_stage(mtp_process=True)
        _, _, mtp_input_mask = model._get_mtp_inputs(
            INPUT_IDS, None, image_input_mask=None, video_input_mask=None, cp_size=1, cp_rank=0
        )
        seq_len = INPUT_IDS.size(1)
        # Main and depth-1 MTP hidden states, concatenated along the sequence as GPTModel's MTP block returns them.
        hidden_states = torch.zeros(2 * seq_len, 1, 1, requires_grad=True)

        def output_layer(hidden, weight=None, runtime_gather_output=None):  # noqa: ARG001
            return hidden, None

        def per_token_loss(labels, logits):  # noqa: ARG001
            return logits.squeeze(-1).transpose(0, 1)

        output = process_mtp_loss(
            hidden_states=hidden_states,
            labels=torch.roll(INPUT_IDS, -1, dims=1),
            loss_mask=torch.ones(INPUT_IDS.shape),
            output_layer=output_layer,
            output_weight=None,
            is_training=False,
            compute_language_model_loss=per_token_loss,
            config=TransformerConfig(
                num_layers=1, hidden_size=8, num_attention_heads=1, mtp_num_layers=1
            ),
            cp_group=None,
            tp_group=None,
            mtp_input_mask=mtp_input_mask,
        )
        output.sum().backward()

        # Position i embeds token i + 1, so it trains only when that token is text and inside the sequence.
        trained = (hidden_states.grad[seq_len:, 0, 0] != 0).tolist()
        assert trained == [True, False, False, True, False, True, True, False]


def _causal_mask(sequence: int) -> torch.Tensor:
    return torch.ones(sequence, sequence, dtype=torch.bool).triu(1)[None, None]


# A 4 x 4-patch image (4 placeholders after 2 x 2 merging) between text tokens.
_IMAGE_GRID = torch.tensor([[1, 4, 4]])
_IMAGE_PROMPT = torch.tensor([[5, VISION_START] + [IMAGE] * 4 + [VISION_END, 9]])


@pytest.mark.usefixtures("_no_nvtx")
class TestMRoPEPositions:
    """With MRoPE, the language model gets the caller's positions or ones made from all tokens."""

    @pytest.mark.parametrize("mtp_process", [False, True], ids=["no_mtp", "mtp"])
    def test_precomputed_positions_reach_the_language_model(self, mtp_process):
        model = _later_stage(mtp_process=mtp_process, position_embedding_type="mrope")
        position_ids = torch.arange(3 * INPUT_IDS.numel()).reshape(3, 1, -1)

        model.forward(input_ids=INPUT_IDS, position_ids=position_ids)

        assert model.language_model.kwargs["position_ids"] is position_ids

    @pytest.mark.parametrize("mtp_process", [False, True], ids=["no_mtp", "mtp"])
    @pytest.mark.parametrize(
        ("input_ids", "image_grid_thw", "expected"),
        [
            (torch.tensor([[5, 6, 7, 8]]), None, [[[0, 1, 2, 3]]] * 3),
            (
                _IMAGE_PROMPT,
                _IMAGE_GRID,
                # Temporal, height and width positions: the merged patches share the temporal one.
                [
                    [[0, 1, 2, 2, 2, 2, 4, 5]],
                    [[0, 1, 2, 2, 3, 3, 4, 5]],
                    [[0, 1, 2, 3, 2, 3, 4, 5]],
                ],
            ),
        ],
        ids=["text", "image"],
    )
    def test_missing_positions_are_derived_from_the_tokens(
        self, mtp_process, input_ids, image_grid_thw, expected
    ):
        model = _later_stage(mtp_process=mtp_process, position_embedding_type="mrope")

        model.forward(input_ids=input_ids, image_grid_thw=image_grid_thw)

        assert model.language_model.kwargs["position_ids"].tolist() == expected

    @pytest.mark.parametrize(
        ("input_ids", "image_grid_thw"),
        [
            (torch.tensor([[5, 6, 7, 8]]), None),
            (_IMAGE_PROMPT, _IMAGE_GRID),
            (_IMAGE_PROMPT[:, :-2], _IMAGE_GRID),
        ],
        ids=["text", "image", "ends_in_image"],
    )
    def test_causal_mask_leaves_the_positions_unchanged(self, input_ids, image_grid_thw):
        model = _later_stage(mtp_process=False, position_embedding_type="mrope")
        model.forward(input_ids=input_ids, image_grid_thw=image_grid_thw)
        without_mask = model.language_model.kwargs["position_ids"]

        model.forward(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=_causal_mask(input_ids.shape[1]),
        )

        assert torch.equal(model.language_model.kwargs["position_ids"], without_mask)


class _RecordingVisionLayer:
    def __init__(self, index: int, calls: list):
        self.index = index
        self.layer_number = index + 1
        self.calls = calls

    def __call__(self, hidden_states, *, context, packed_seq_params, **_kwargs):
        self.calls.append((self.index, packed_seq_params))
        return hidden_states * 2 + self.index, context


class TestVisionUniformRecompute:
    """Uniform recompute runs each vision layer once, whatever the language model's chunk size."""

    @pytest.mark.parametrize(
        ("depth", "recompute_num_layers"),
        [(3, 2), (28, 6), (4, 2)],
        ids=["3_layers_by_2", "28_layers_by_6", "divisible"],
    )
    def test_every_layer_runs_once_in_order(self, monkeypatch, depth, recompute_num_layers):
        # Run each chunk directly: the chunk boundaries are under test, not checkpointing.
        monkeypatch.setattr(
            f"{_MODELLING}.transformer_block.tensor_parallel",
            SimpleNamespace(checkpoint=lambda function, _distribute, *args: function(*args)),
        )
        calls = []
        layers = [_RecordingVisionLayer(index, calls) for index in range(depth)]
        block = SimpleNamespace(
            config=SimpleNamespace(
                recompute_method="uniform",
                recompute_num_layers=recompute_num_layers,
                fullatt_block_indexes=[depth - 1],
                fp8=False,
                distribute_saved_activations=False,
            ),
            num_layers_per_pipeline_rank=depth,
            _get_layer=lambda index: layers[index],
        )
        windowed, full = object(), object()  # Packed-sequence parameters per attention type.

        output = Exaone45VisionTransformerBlock._checkpointed_forward(
            block,
            hidden_states=torch.ones(1),
            attention_mask=None,
            context=None,
            context_mask=None,
            rotary_pos_emb=None,
            attention_bias=None,
            packed_seq_params=windowed,
            packed_seq_params_full=full,
            use_inner_fp8_context=False,
        )

        # The result of running the layers one after another without recompute.
        expected = torch.ones(1)
        for layer in layers:
            expected = expected * 2 + layer.index
        assert torch.equal(output, expected)
        assert [index for index, _ in calls] == list(range(depth))
        # Only the last layer is a full-attention block.
        assert [params is full for _, params in calls] == [
            index == depth - 1 for index in range(depth)
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestExaone45MultimodalRotaryEmbedding:
    @pytest.mark.parametrize("num_positions", [4096, 10922, 10923, 32768])
    def test_angles_exact_when_tf32_allowed(self, num_positions):
        rope = Exaone45MultimodalRotaryEmbedding(
            kv_channels=128, rotary_base=1000000, cp_group=SimpleNamespace(size=lambda: 1)
        )
        positions = torch.arange(90000 - num_positions, 90000, device="cuda", dtype=torch.float32)
        position_ids = positions[None, None, :].expand(3, 1, -1)
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            outputs = {}
            for tf32 in (True, False):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                outputs[tf32] = rope(position_ids, None)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        angles = positions.double()[:, None] * rope.inv_freq.double()[None, :]
        expected = torch.cat((angles, angles), dim=-1)
        torch.testing.assert_close(outputs[True][:, 0, 0].double(), expected, rtol=0, atol=1e-2)
        assert torch.equal(outputs[True], outputs[False])


# A tiny EXAONE 4.5 with one MTP layer.
_TOY_CONFIG = {
    "architectures": ["Exaone4_5_ForConditionalGeneration"],
    "image_token_id": IMAGE,
    "video_token_id": VIDEO,
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "exaone4",
        "dtype": "bfloat16",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "num_nextn_predict_layers": 1,
    },
    "vision_config": {
        "depth": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_heads": 8,
        "num_key_value_heads": 4,
        "in_channels": 3,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "window_size": 16,
        "out_hidden_size": 64,
        "fullatt_block_indexes": [0],
    },
}


def _build_toy_model() -> Exaone45Model:
    model_config = Exaone45Bridge().hf_config_to_model_config(Exaone4_5_Config(**_TOY_CONFIG))
    model_config.finalize()
    return (
        Exaone45ModelBuilder(model_config)
        .build_model(
            ProcessGroupCollection.use_mpu_process_groups(), pre_process=True, post_process=True
        )
        .cuda()
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="EXAONE 4.5 layers use Transformer Engine"
)
class TestExaone45ModelBuild:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_builds_the_language_decoder_once(self, monkeypatch):
        built = []
        transformer_block_init = TransformerBlock.__init__

        def recording_init(block, *args, **kwargs):
            built.append(type(block).__name__)
            transformer_block_init(block, *args, **kwargs)

        monkeypatch.setattr(TransformerBlock, "__init__", recording_init)

        model = _build_toy_model()

        # GPTModel builds the decoder; a second build would hold two decoders at peak memory.
        assert built.count("TransformerBlock") == 1
        assert built.count("Exaone45VisionTransformerBlock") == 1
        assert type(model.language_model.decoder) is TransformerBlock


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="EXAONE 4.5 layers use Transformer Engine"
)
class TestExaone45MTPTraining:
    """A training forward and backward through the real language model and its MTP block."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_training_step_trains_the_mtp_layer(self):
        model = _build_toy_model()
        assert model.language_model.mtp_process

        # Vision placeholders without pixel values keep their token embeddings in the decoder input.
        input_ids = torch.tensor(
            [[11, VISION_START, IMAGE, IMAGE, VISION_END, 12, 13, 14] * 2], device="cuda"
        )
        loss, _ = model(
            input_ids=input_ids,
            labels=torch.roll(input_ids, -1, dims=1),
            loss_mask=torch.ones(input_ids.shape, device="cuda"),
        )
        loss.sum().backward()

        assert loss.shape == input_ids.shape
        mtp_grads = [param.grad for name, param in model.named_parameters() if ".mtp." in name]
        assert mtp_grads and all(
            grad is not None and torch.isfinite(grad).all() for grad in mtp_grads
        )
        assert any(grad.abs().sum() > 0 for grad in mtp_grads)
