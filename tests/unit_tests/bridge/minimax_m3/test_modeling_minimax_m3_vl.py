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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/minimax_m3/test_modeling_minimax_m3_vl.py
# Source license: Apache-2.0.

from types import SimpleNamespace

import pytest
import torch
import transformers
from packaging.version import Version

from megatron.bridge.models.minimax.minimax_m3.modeling.model import (
    MiniMaxM3LightningIndexerState,
    MiniMaxM3ProjectorMLP,
    MiniMaxM3VisionModel,
    MiniMaxM3VLModel,
    _apply_vision_rope,
)
from tests.unit_tests.test_utilities import Utils

_MODEL_MODULE = "megatron.bridge.models.minimax.minimax_m3.modeling.model"


class _Group:
    """Process-group stand-in with a size and this rank's index."""

    def __init__(self, size: int, rank: int = 0) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


def test_package_keeps_the_public_names_of_the_modeling_module():
    from megatron.bridge.models.minimax.minimax_m3 import modeling as modeling_minimax_m3_vl

    assert modeling_minimax_m3_vl.MiniMaxM3VLModel is MiniMaxM3VLModel
    assert modeling_minimax_m3_vl.MiniMaxM3VisionModel is MiniMaxM3VisionModel
    assert modeling_minimax_m3_vl.MiniMaxM3LightningIndexerState is MiniMaxM3LightningIndexerState


def test_lightning_indexer_state_has_exact_frozen_weight_shapes():
    config = SimpleNamespace(
        hidden_size=16, index_n_heads=2, index_head_dim=4, params_dtype=torch.bfloat16
    )

    indexer = MiniMaxM3LightningIndexerState(config)

    assert indexer.q_proj.weight.shape == (8, 16)
    assert indexer.k_proj.weight.shape == (4, 16)
    assert indexer.q_norm.weight.shape == (4,)
    assert indexer.k_norm.weight.shape == (4,)
    assert all(parameter.dtype == torch.bfloat16 for parameter in indexer.parameters())
    assert all(not parameter.requires_grad for parameter in indexer.parameters())


def test_wrapper_keeps_only_indexers_owned_by_local_pipeline_layers():
    class LocalLayer(torch.nn.Module):
        def __init__(self, layer_number: int) -> None:
            super().__init__()
            self.layer_number = layer_number

    class LanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([LocalLayer(1), LocalLayer(4)])
            self.share_embeddings_and_output_weights = False
            self.shared_embedding_or_output_weight = None

    config = SimpleNamespace(
        hidden_size=16,
        index_n_heads=2,
        index_head_dim=4,
        params_dtype=torch.bfloat16,
        lightning_indexer_layers=[1, 3],
    )

    model = MiniMaxM3VLModel(
        config, pre_process=False, build_language_model=lambda **_kwargs: LanguageModel()
    )

    assert list(model.lightning_indexers) == ["3"]
    assert set(model.state_dict()) == {
        "lightning_indexers.3.q_proj.weight",
        "lightning_indexers.3.k_proj.weight",
        "lightning_indexers.3.q_norm.weight",
        "lightning_indexers.3.k_norm.weight",
    }


def test_wrapper_requires_a_language_model_factory():
    config = SimpleNamespace(lightning_indexer_layers=[])

    with pytest.raises(ValueError, match="build_language_model"):
        MiniMaxM3VLModel(config, pre_process=False)


def _save_and_load_lightning_indexers(make_model, checkpoint_dir, device):
    from megatron.core.dist_checkpointing import load, save

    source = make_model().to(device)
    with torch.no_grad():
        for parameter_idx, parameter in enumerate(source.lightning_indexers.parameters()):
            values = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
            parameter.copy_(values.add(parameter_idx).to(parameter.dtype))
    expected_state = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    save(source.sharded_state_dict(), checkpoint_dir, async_sharded_save=False)

    destination = make_model().to(device)
    loaded_state = load(destination.sharded_state_dict(), checkpoint_dir)
    load_result = destination.load_state_dict(loaded_state, strict=True)
    return load_result, expected_state, destination.state_dict()


def test_lightning_indexer_distributed_checkpoint_round_trip(tmp_path, tmp_path_dist_ckpt):
    from megatron.core import parallel_state
    from tests.unit_tests.dist_checkpointing import TempNamedDir

    class LocalLayer(torch.nn.Module):
        def __init__(self, layer_number: int) -> None:
            super().__init__()
            self.layer_number = layer_number

    class LanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([LocalLayer(2)])
            self.share_embeddings_and_output_weights = False
            self.shared_embedding_or_output_weight = None

    def make_model() -> MiniMaxM3VLModel:
        config = SimpleNamespace(
            hidden_size=16,
            index_n_heads=2,
            index_head_dim=4,
            params_dtype=torch.bfloat16,
            lightning_indexer_layers=[1],
        )
        return MiniMaxM3VLModel(
            config, pre_process=False, build_language_model=lambda **_kwargs: LanguageModel()
        )

    if torch.distributed.is_initialized():
        # A launched run (such as Megatron-LM's unit-test CI) saves from its GPUs, with all of its
        # ranks writing one shared checkpoint.
        if not torch.cuda.is_available():
            pytest.skip("A launched run saves from its GPUs.")
        Utils.initialize_model_parallel(1, 1)
        try:
            with TempNamedDir(tmp_path_dist_ckpt / "minimax_m3_lightning_indexers") as path:
                load_result, expected_state, loaded = _save_and_load_lightning_indexers(
                    make_model, path, "cuda"
                )
        finally:
            Utils.destroy_model_parallel()
    else:
        # A plain pytest run saves on the CPU in its own single-rank gloo group.
        checkpoint_dir = tmp_path / "checkpoint"
        checkpoint_dir.mkdir()
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'dist_init'}", rank=0, world_size=1
        )
        parallel_state.initialize_model_parallel()
        try:
            load_result, expected_state, loaded = _save_and_load_lightning_indexers(
                make_model, checkpoint_dir, "cpu"
            )
        finally:
            parallel_state.destroy_model_parallel()
            torch.distributed.destroy_process_group()

    assert not load_result.missing_keys
    assert not load_result.unexpected_keys
    for name, expected in expected_state.items():
        torch.testing.assert_close(loaded[name], expected, rtol=0, atol=0)


def _vision_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=3,
        num_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        attention_dropout=0.0,
        layer_norm_eps=1e-5,
        rope_theta=10000.0,
    )


def test_vision_model_preserves_legacy_checkpoint_namespace_and_shapes():
    model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2)
    pixel_values = torch.randn(4, 3 * 2 * 2 * 2)
    grid_thw = torch.tensor([[1, 2, 2]])

    output = model(pixel_values, grid_thw)

    assert output.shape == (1, 4, 24)
    state = model.state_dict()
    assert "embeddings.patch_embedding.weight" in state
    assert "pre_layrnorm.weight" in state
    assert "encoder.layers.0.self_attn.q_proj.weight" in state
    assert "encoder.layers.0.mlp.fc2.bias" in state


def test_vision_model_matches_native_transformers_forward():
    configuration = pytest.importorskip(
        "transformers.models.minimax_m3_vl.configuration_minimax_m3_vl"
    )
    modeling = pytest.importorskip("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl")
    hf_config = configuration.MiniMaxM3VLVisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=3,
        num_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        attention_dropout=0.0,
        layer_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    native_model = modeling.MiniMaxM3VLVisionModel(hf_config).eval()
    bridge_model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2).eval()

    native_state = native_model.state_dict()
    renamed_state = {}
    for name in bridge_model.state_dict():
        native_name = name.replace("embeddings.patch_embedding", "embeddings.proj")
        native_name = native_name.replace("encoder.layers", "layers")
        renamed_state[name] = native_state[native_name]
    bridge_model.load_state_dict(renamed_state, strict=True)

    pixel_values = torch.randn(24, 3 * 2 * 2 * 2)
    grid_thw = torch.tensor([[1, 2, 4], [2, 4, 2]])
    lengths = grid_thw.prod(dim=-1).tolist()

    with torch.no_grad():
        actual = bridge_model(pixel_values, grid_thw)
        # Each image or video attends only to itself. A single-grid native forward has nothing
        # else to attend to, so it is the reference on every supported Transformers release.
        per_grid = torch.cat(
            [
                native_model(pixels, grid[None]).last_hidden_state
                for pixels, grid in zip(pixel_values.split(lengths), grid_thw)
            ],
            dim=-2,
        )
        torch.testing.assert_close(actual, per_grid, rtol=1e-5, atol=1e-6)
        if Version(transformers.__version__) >= Version("5.23.0"):
            # Transformers 5.23 isolates packed grids too (huggingface/transformers#50346).
            packed = native_model(pixel_values, grid_thw).last_hidden_state
            torch.testing.assert_close(actual, packed, rtol=1e-5, atol=1e-6)


def test_vision_model_keeps_packed_images_and_videos_apart():
    torch.manual_seed(0)
    model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2).eval()
    grid_thw = torch.tensor([[1, 2, 4], [2, 4, 2]])
    first, second = grid_thw.prod(dim=-1).tolist()
    pixel_values = torch.randn(first + second, 3 * 2 * 2 * 2, requires_grad=True)

    features = model(pixel_values, grid_thw)
    features[:, :first].sum().backward()
    assert torch.count_nonzero(pixel_values.grad[first:]) == 0
    assert torch.count_nonzero(pixel_values.grad[:first]) > 0

    with torch.no_grad():
        replaced = torch.cat([pixel_values[:first], torch.randn(second, pixel_values.shape[1])])
        changed = model(replaced, grid_thw)
        alone = model(pixel_values[:first], grid_thw[:1])
    assert torch.equal(changed[:, :first], features[:, :first].detach())
    assert not torch.allclose(changed[:, first:], features[:, first:].detach())
    torch.testing.assert_close(alone, features[:, :first].detach(), rtol=1e-5, atol=1e-6)


def test_vision_model_rejects_grids_that_do_not_cover_the_patches():
    model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2)

    with pytest.raises(ValueError, match="describe 8 patches, but pixel_values holds 12"):
        model(torch.randn(12, 3 * 2 * 2 * 2), torch.tensor([[1, 2, 4]]))


def test_patch_embedding_remains_float32():
    model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2)
    patch_embedding = model.embeddings.patch_embedding

    assert patch_embedding.weight.dtype == torch.float32
    assert patch_embedding._keep_in_float32_parameter_names == ("weight",)
    assert patch_embedding.weight.keep_in_fp32 is True


def test_float16_conversion_keeps_patch_embedding_in_float32():
    """Float16Module's conversion casts the vision tower but keeps the marked patch embedding."""
    from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked

    model = MiniMaxM3VisionModel(_vision_config(), spatial_merge_size=2)
    patch_weight = model.embeddings.patch_embedding.weight.detach().clone()

    convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)

    assert model.embeddings.patch_embedding.weight.dtype == torch.float32
    torch.testing.assert_close(
        model.embeddings.patch_embedding.weight, patch_weight, rtol=0, atol=0
    )
    assert model.pre_layrnorm.weight.dtype == torch.bfloat16
    assert model.encoder.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16


def test_vision_rope_leaves_unrotated_tail_unchanged():
    query = torch.randn(1, 2, 1, 8)
    key = torch.randn(1, 2, 1, 8)
    cosine = torch.zeros(2, 6)
    sine = torch.ones(2, 6)

    rotated_query, rotated_key = _apply_vision_rope(query, key, cosine, sine)

    torch.testing.assert_close(rotated_query[..., 6:], query[..., 6:])
    torch.testing.assert_close(rotated_key[..., 6:], key[..., 6:])
    assert not torch.equal(rotated_query[..., :6], query[..., :6])
    assert not torch.equal(rotated_key[..., :6], key[..., :6])


def test_two_projectors_match_minimax_merge_shapes():
    patch_projector = MiniMaxM3ProjectorMLP(24, 32, 16, bias=True)
    merge_projector = MiniMaxM3ProjectorMLP(16 * 4, 32, 16, bias=True)
    patch_features = patch_projector(torch.randn(4, 24))

    output = merge_projector(patch_features.reshape(1, -1))

    assert patch_features.shape == (4, 16)
    assert output.shape == (1, 16)


def test_scatter_features_handles_image_and_count_mismatch():
    inputs_embeds = torch.zeros(1, 3, 4)
    input_ids = torch.tensor([[7, 1, 7]])
    features = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    output = MiniMaxM3VLModel._scatter_features(
        inputs_embeds, input_ids, token_id=7, features=features, modality="image"
    )

    torch.testing.assert_close(output[0, 0], features[0])
    torch.testing.assert_close(output[0, 2], features[1])

    with pytest.raises(ValueError, match="does not match placeholder"):
        MiniMaxM3VLModel._scatter_features(
            inputs_embeds, input_ids, token_id=7, features=features[:1], modality="image"
        )


def test_wrapper_exposes_decoder_and_forwards_inference_arguments(monkeypatch):
    captured = {}

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = object()

        def forward(self, **kwargs):
            captured.update(kwargs)
            return torch.ones(1)

    model = MiniMaxM3VLModel.__new__(MiniMaxM3VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model.config = SimpleNamespace(sequence_parallel=False)
    # With context parallelism the model returns the loss mask's slice for its rank.
    model.pg_collection = SimpleNamespace(tp=_Group(1), cp=_Group(2))
    model.language_model = LanguageModel()

    monkeypatch.setattr(
        f"{_MODEL_MODULE}.slice_batch_for_context_parallel",
        lambda **kwargs: (
            kwargs["inputs_embeds"],
            kwargs["labels"],
            kwargs["loss_mask"],
            kwargs["position_ids"],
            kwargs["attention_mask"],
        ),
    )
    inference_context = object()
    inference_params = object()
    extra_block_kwargs = {"key": "value"}

    sliced_loss_mask = torch.ones(1, 1)
    output, returned_loss_mask = model(
        mm_token_type_ids=torch.zeros(1, 1, dtype=torch.int32),
        inference_context=inference_context,
        inference_params=inference_params,
        extra_block_kwargs=extra_block_kwargs,
        loss_mask=sliced_loss_mask,
    )

    assert model.decoder is model.language_model.decoder
    torch.testing.assert_close(output, torch.ones(1))
    assert returned_loss_mask is sliced_loss_mask
    assert captured["inference_context"] is inference_context
    assert captured["inference_params"] is inference_params
    assert captured["extra_block_kwargs"] == extra_block_kwargs


def test_wrapper_preserves_gpt_step_tensor_return_contract(monkeypatch):
    class LanguageModel(torch.nn.Module):
        def forward(self, **_kwargs):
            return torch.ones(1)

    model = MiniMaxM3VLModel.__new__(MiniMaxM3VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model.config = SimpleNamespace(sequence_parallel=False, _pg_collection=None)
    model.language_model = LanguageModel()

    monkeypatch.setattr(
        f"{_MODEL_MODULE}.slice_batch_for_context_parallel",
        lambda **kwargs: (
            kwargs["inputs_embeds"],
            kwargs["labels"],
            kwargs["loss_mask"],
            kwargs["position_ids"],
            kwargs["attention_mask"],
        ),
    )

    output = model()

    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, torch.ones(1))


class _BuiltLanguageModel(torch.nn.Module):
    def __init__(
        self, layer_numbers: list[int], *, share_embeddings_and_output_weights: bool
    ) -> None:
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList()
        for layer_number in layer_numbers:
            layer = torch.nn.Module()
            layer.layer_number = layer_number
            self.decoder.layers.append(layer)
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.shared_embedding_or_output_weight = None


def test_wrapper_builds_language_model_with_given_factory():
    """A builder passes the language-model factory and the process groups."""
    calls = []

    def build_language_model(**kwargs):
        calls.append(kwargs)
        return _BuiltLanguageModel([2, 3], share_embeddings_and_output_weights=True)

    config = SimpleNamespace(
        hidden_size=16,
        index_n_heads=2,
        index_head_dim=4,
        params_dtype=torch.bfloat16,
        lightning_indexer_layers=[2],
    )
    pg_collection = SimpleNamespace(tp=object())

    model = MiniMaxM3VLModel(
        config,
        pre_process=False,
        post_process=True,
        vp_stage=1,
        build_language_model=build_language_model,
        pg_collection=pg_collection,
    )

    assert calls == [{"pre_process": False, "post_process": True, "vp_stage": 1}]
    assert model.pg_collection is pg_collection
    assert list(model.lightning_indexers) == ["2"]
    # The tie flag comes from the built language model, which a builder config's transformer
    # config does not carry.
    assert model.share_embeddings_and_output_weights is True


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_wrapper_forward_prefers_builder_process_groups(monkeypatch, sequence_parallel):
    captured = {}

    class LanguageModel(torch.nn.Module):
        def forward(self, **kwargs):
            captured["decoder_input"] = kwargs["decoder_input"]
            return torch.ones(1)

    def fake_slice(**kwargs):
        captured["pg_collection"] = kwargs["pg_collection"]
        return (
            kwargs["inputs_embeds"],
            kwargs["labels"],
            kwargs["loss_mask"],
            kwargs["position_ids"],
            kwargs["attention_mask"],
        )

    def fake_scatter(inputs_embeds, group):
        captured["scatter_group"] = group
        return inputs_embeds

    model = MiniMaxM3VLModel.__new__(MiniMaxM3VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    builder_groups = SimpleNamespace(tp="builder-tp")
    model.pg_collection = builder_groups
    model.config = SimpleNamespace(
        sequence_parallel=sequence_parallel, _pg_collection=SimpleNamespace(tp="provider-tp")
    )
    model.language_model = LanguageModel()
    module = _MODEL_MODULE
    monkeypatch.setattr(f"{module}.slice_batch_for_context_parallel", fake_slice)
    monkeypatch.setattr(f"{module}.scatter_to_sequence_parallel_region", fake_scatter)

    model(inputs_embeds=torch.zeros(2, 1, 4))

    assert captured["pg_collection"] is builder_groups
    assert captured.get("scatter_group") == ("builder-tp" if sequence_parallel else None)


_HIDDEN = 3
_LABEL_OFFSET = 1000


class _RecordingLanguageModel(torch.nn.Module):
    """Embeds each token ID as a constant vector and records the language-model call."""

    def __init__(self, forward=None):
        super().__init__()
        self.calls = []
        self._forward = forward

    def embedding(self, input_ids, position_ids=None):
        # [batch, sequence] -> [sequence, batch, hidden]
        return (
            input_ids.float()
            .unsqueeze(-1)
            .expand(*input_ids.shape, _HIDDEN)
            .transpose(0, 1)
            .contiguous()
        )

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(1) if self._forward is None else self._forward(**kwargs)


def _embedding_stage(
    *,
    cp=1,
    cp_rank=0,
    sequence_parallel=False,
    cuda_graph_impl="none",
    flash_decode=False,
    language_model=None,
):
    """The wrapper on the pipeline stage that embeds tokens, as its builder passes its groups."""
    model = MiniMaxM3VLModel.__new__(MiniMaxM3VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = True
    model.config = SimpleNamespace(
        sequence_parallel=sequence_parallel,
        cuda_graph_impl=cuda_graph_impl,
        flash_decode=flash_decode,
        image_token_id=7,
        video_token_id=8,
    )
    model.pg_collection = SimpleNamespace(tp=_Group(1), cp=_Group(cp, cp_rank))
    model.language_model = language_model or _RecordingLanguageModel()
    return model


def _route_group_queries_to_stand_ins(monkeypatch):
    """Answer torch.distributed's size and rank queries for ``_Group`` stand-ins."""
    get_world_size, get_rank = torch.distributed.get_world_size, torch.distributed.get_rank
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda group=None: group.size() if isinstance(group, _Group) else get_world_size(group),
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: group.rank() if isinstance(group, _Group) else get_rank(group),
    )


def test_gpt_training_step_call_reaches_the_language_model():
    """``pretrain_gpt.py`` passes tokens, positions and mask positionally, then the padding mask."""
    model = _embedding_stage()
    tokens = torch.tensor([[11, 12, 13, 0]])
    position_ids = torch.arange(4).unsqueeze(0)
    attention_mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    labels = tokens + _LABEL_OFFSET
    loss_mask = (tokens != 0).float()
    padding_mask = tokens == 0

    # The call in pretrain_gpt.py's forward_step.
    output_tensor = model(
        tokens,
        position_ids,
        attention_mask,
        labels=labels,
        loss_mask=loss_mask,
        packed_seq_params=None,
        padding_mask=padding_mask,
    )

    # Without context parallelism the step's loss function gets a tensor.
    assert isinstance(output_tensor, torch.Tensor)
    call = model.language_model.calls[0]
    assert call["input_ids"] is tokens
    assert call["position_ids"] is position_ids
    assert call["attention_mask"] is attention_mask
    assert call["padding_mask"] is padding_mask
    assert call["labels"] is labels
    assert call["loss_mask"] is loss_mask
    torch.testing.assert_close(call["decoder_input"][:, 0, 0], tokens[0].float())


def test_token_ids_reach_gpt_preprocessing_in_static_batching_with_local_cuda_graphs(monkeypatch):
    """GPT preprocessing reads the token IDs' batch size in static batching with local graphs."""
    from megatron.core.inference.utils import InferenceMode
    from megatron.core.models.gpt.gpt_model import GPTModel

    monkeypatch.setattr(InferenceMode, "_is_active", True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    gpt = SimpleNamespace(
        pre_process=True,
        position_embedding_type="none",
        config=SimpleNamespace(
            cuda_graph_impl="local",
            flash_decode=False,
            multi_latent_attention=False,
            sequence_parallel=False,
        ),
    )
    inference_context = SimpleNamespace(
        is_static_batching=lambda: True, is_dynamic_batching=lambda: False, sequence_len_offset=3
    )

    def preprocess(*, input_ids, position_ids, decoder_input, inference_context, **_):
        preprocessed = GPTModel._preprocess(
            gpt,
            input_ids=input_ids,
            position_ids=position_ids,
            decoder_input=decoder_input,
            inference_context=inference_context,
        )
        return preprocessed[4]  # sequence_len_offset

    model = _embedding_stage(
        cuda_graph_impl="local", language_model=_RecordingLanguageModel(forward=preprocess)
    )
    tokens = torch.tensor([[11, 12], [21, 22]])
    position_ids = torch.arange(2).expand(2, -1)

    # The inference wrapper's call: tokens, positions and mask positionally.
    sequence_len_offset = model(tokens, position_ids, None, inference_context=inference_context)

    torch.testing.assert_close(sequence_len_offset, torch.tensor([3, 3], dtype=torch.int32))


@pytest.mark.parametrize(
    ("cuda_graph_impl", "flash_decode"), [("local", False), ("none", True)], ids=("graphs", "flash")
)
def test_embeddings_without_token_ids_are_rejected_where_gpt_reads_their_batch_size(
    cuda_graph_impl, flash_decode, monkeypatch
):
    """Static batching with local CUDA graphs or flash decoding needs the token IDs."""
    from megatron.core.inference.utils import InferenceMode

    model = _embedding_stage(cuda_graph_impl=cuda_graph_impl, flash_decode=flash_decode)
    inference_context = SimpleNamespace(is_static_batching=lambda: True)
    inputs_embeds = torch.zeros(1, 2, _HIDDEN)

    monkeypatch.setattr(InferenceMode, "_is_active", True)
    with pytest.raises(ValueError, match="needs input_ids"):
        model(inputs_embeds=inputs_embeds, inference_context=inference_context)
    assert not model.language_model.calls

    # Outside inference the embeddings alone still reach the language model.
    monkeypatch.setattr(InferenceMode, "_is_active", False)
    model(inputs_embeds=inputs_embeds, inference_context=inference_context)
    assert model.language_model.calls[0]["input_ids"] is None


def test_padding_mask_follows_the_embeddings_into_sequence_parallel_regions(monkeypatch):
    """The model scatters the padding mask itself: GPTModel does so only for its own embedding."""
    scattered = []

    def first_half_of_sequence(tensor, group):
        scattered.append(group)
        return tensor[: tensor.shape[0] // 2]

    monkeypatch.setattr(
        f"{_MODEL_MODULE}.scatter_to_sequence_parallel_region", first_half_of_sequence
    )
    model = _embedding_stage(sequence_parallel=True)
    tokens = torch.tensor([[11, 12, 0, 0], [21, 22, 23, 24]])
    padding_mask = tokens == 0

    model(tokens, torch.arange(4).expand(2, -1), None, padding_mask=padding_mask)

    call = model.language_model.calls[0]
    assert scattered == [model.pg_collection.tp, model.pg_collection.tp]
    torch.testing.assert_close(call["decoder_input"][:, :, 0], tokens[:, :2].t().float())
    torch.testing.assert_close(call["padding_mask"], padding_mask[:, :2])


@pytest.mark.parametrize(("cp_rank", "expected"), [(0, [0, 1, 6, 7]), (1, [2, 3, 4, 5])])
def test_cp2_split_keeps_token_ids_and_padding_mask_with_their_tokens(
    cp_rank, expected, monkeypatch
):
    """A padded CP2 batch splits into two-token chunks, chunk ``r`` and ``3 - r`` per rank."""
    _route_group_queries_to_stand_ins(monkeypatch)
    model = _embedding_stage(cp=2, cp_rank=cp_rank)
    tokens = torch.tensor([[11, 12, 13, 14, 15, 16, 0, 0]])
    labels = tokens + _LABEL_OFFSET
    loss_mask = (tokens != 0).float()
    padding_mask = tokens == 0
    position_ids = torch.arange(8).unsqueeze(0)

    _, cp_loss_mask = model(
        tokens, position_ids, None, labels=labels, loss_mask=loss_mask, padding_mask=padding_mask
    )

    index = torch.tensor(expected)
    call = model.language_model.calls[0]
    torch.testing.assert_close(call["input_ids"], tokens[:, index])
    torch.testing.assert_close(call["padding_mask"], padding_mask[:, index])
    torch.testing.assert_close(call["decoder_input"][:, 0, 0], tokens[0, index].float())
    torch.testing.assert_close(call["labels"], labels[:, index])
    torch.testing.assert_close(call["position_ids"], position_ids[:, index])
    torch.testing.assert_close(cp_loss_mask, loss_mask[:, index])


def _thd_partitioned_indices(cu_seqlens, total_tokens, cp_size, cp_rank):
    """CPU stand-in for Transformer Engine's ``thd_get_partitioned_indices`` CUDA kernel.

    Each sequence splits into ``2 * cp_size`` equal chunks, and rank ``r`` keeps chunks ``r`` and
    ``2 * cp_size - 1 - r``.
    """
    bounds = cu_seqlens.tolist()
    pieces = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        chunk = (end - start) // (2 * cp_size)
        for index in (cp_rank, 2 * cp_size - 1 - cp_rank):
            pieces.append(torch.arange(start + index * chunk, start + (index + 1) * chunk))
    return torch.cat(pieces)


@pytest.mark.parametrize(
    ("cp_rank", "expected"), [(0, [0, 1, 6, 7, 8, 9, 14, 15]), (1, [2, 3, 4, 5, 10, 11, 12, 13])]
)
def test_packed_cp2_documents_split_through_core_partitioning(cp_rank, expected, monkeypatch):
    """A packed CP2 stream is split per document by Megatron-Core's THD partitioning.

    Only Transformer Engine's CUDA index kernel and the process-group queries are replaced.
    """
    from megatron.core import utils as core_utils
    from megatron.core.packed_seq_params import PackedSeqParams

    monkeypatch.setattr(
        core_utils, "tex", SimpleNamespace(thd_get_partitioned_indices=_thd_partitioned_indices)
    )
    _route_group_queries_to_stand_ins(monkeypatch)
    model = _embedding_stage(cp=2, cp_rank=cp_rank)
    # Two eight-token documents; each splits into four two-token chunks for CP2.
    tokens = torch.arange(11, 27).unsqueeze(0)
    labels = tokens + _LABEL_OFFSET
    loss_mask = (tokens % 3 != 0).float()
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    position_ids = (torch.arange(16) % 8).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=8,
        max_seqlen_kv=8,
    )

    _, cp_loss_mask = model(
        tokens,
        position_ids,
        None,
        labels=labels,
        loss_mask=loss_mask,
        packed_seq_params=packed_seq_params,
        padding_mask=padding_mask,
    )

    index = torch.tensor(expected)
    call = model.language_model.calls[0]
    torch.testing.assert_close(call["input_ids"], tokens[:, index])
    torch.testing.assert_close(call["decoder_input"][:, 0, 0], tokens[0, index].float())
    torch.testing.assert_close(call["labels"], labels[:, index])
    torch.testing.assert_close(call["loss_mask"], loss_mask[:, index])
    torch.testing.assert_close(call["padding_mask"], padding_mask[:, index])
    torch.testing.assert_close(cp_loss_mask, loss_mask[:, index])
    # Positions restart at each document start.
    torch.testing.assert_close(call["position_ids"], position_ids[:, index])
    assert call["packed_seq_params"] is packed_seq_params
