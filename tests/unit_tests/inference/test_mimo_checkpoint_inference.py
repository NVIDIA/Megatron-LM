# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from examples.inference.advanced import vlm_dynamic_inference as vlm
from examples.multimodal.mimo_checkpoint_model import (
    MimoCheckpointLLaVAModel,
    _unfused_fast_gelu,
    vision_config,
    vision_projection_config,
)
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.inference.model_inference_wrappers.multimodal.vlm_inference_wrapper import (
    VLMInferenceWrapper,
)
from megatron.core.models.multimodal.llava_model import LLaVAModel
from megatron.core.models.vision.clip_vit_model import get_num_image_embeddings
from megatron.core.transformer.transformer_config import TransformerConfig

_MODALITY = 'modality_submodules.images.module.module.'
_LANGUAGE_KEY = 'language_model.module.module.embedding.word_embeddings.weight'
_ENCODER_KEY = f'{_MODALITY}encoders.vision_encoder.patch_embed.weight'
_PROJECTION_KEY = f'{_MODALITY}input_projections.0.encoder.linear_fc1.weight'
_PREFIX_MAP = {
    'language_model.': 'language_model.module.module.',
    'vision_model.': f'{_MODALITY}encoders.vision_encoder.',
    'vision_projection.': f'{_MODALITY}input_projections.0.',
}


@pytest.fixture
def checkpoint_keys(monkeypatch):
    """Serve the given keys as the tensor keys of the loaded checkpoint."""
    keys = [_LANGUAGE_KEY]
    monkeypatch.setattr(vlm, '_checkpoint_tensor_keys', lambda args, checkpoint_dir=None: keys)
    return keys


def test_checkpoint_detection(checkpoint_keys):
    args = SimpleNamespace(moe_router_enable_expert_bias=False)
    assert vlm._mimo_checkpoint_prefix_map(args) is None
    vlm._enable_checkpoint_expert_bias(args)
    assert not args.moe_router_enable_expert_bias

    checkpoint_keys += [
        _ENCODER_KEY,
        _PROJECTION_KEY,
        'language_model.module.module.decoder.layers.1.mlp.router.expert_bias',
    ]
    assert vlm._mimo_checkpoint_prefix_map(args) == _PREFIX_MAP
    # Trained biases in the checkpoint win over its saved args.
    vlm._enable_checkpoint_expert_bias(args)
    assert args.moe_router_enable_expert_bias

    checkpoint_keys += [f'{_MODALITY}encoders.other_encoder.patch_embed.weight']
    with pytest.raises(ValueError, match='one vision encoder'):
        vlm._mimo_checkpoint_prefix_map(args)


@pytest.mark.parametrize(
    ("balancing", "scope", "expected"),
    [
        ("quantile_balancing", "global_batch", False),
        (["quantile_balancing"], "global_batch", False),
        ("quantile_balancing", "micro_batch", True),
        ("aux_loss", None, True),
    ],
)
def test_checkpoint_expert_bias_with_balancing(checkpoint_keys, balancing, scope, expected):
    """Global-batch quantile balancing applies expert_bias without the flag."""
    checkpoint_keys.append("language_model.module.module.decoder.layers.1.mlp.router.expert_bias")
    args = SimpleNamespace(
        moe_router_enable_expert_bias=False,
        moe_router_load_balancing_type=balancing,
        moe_router_quantile_balancing_estimation_scope=scope,
    )
    vlm._enable_checkpoint_expert_bias(args)
    assert args.moe_router_enable_expert_bias is expected


@pytest.mark.parametrize("vision", [False, True], ids=["text", "vision"])
def test_checkpoint_without_saved_args_uses_cli_vision_args(tmp_path, monkeypatch, vision):
    """Without saved args (e.g. Megatron-Bridge), --vision-model-type selects the VLM."""
    (tmp_path / 'latest_checkpointed_iteration.txt').write_text('1')
    args = SimpleNamespace(
        model_provider='gpt', vision_model_type='pixtral-vit-large', load=str(tmp_path)
    )
    monkeypatch.setattr(vlm, 'load_args_from_checkpoint', lambda _: args)
    passed = {'vision_model_type'} if vision else set()

    assert vlm._detect_vlm_from_checkpoint(args, passed) is vision
    if vision:
        # LLaVAModel's own key names, each loaded from itself.
        assert args.mimo_checkpoint_prefix_map == {
            'language_model.': 'language_model.',
            'vision_model.': 'vision_model.',
            'vision_projection.': 'vision_projection.',
        }
        assert args.img_h == 1540  # from the encoder registry
    else:
        assert not hasattr(args, 'mimo_checkpoint_prefix_map')


@pytest.mark.parametrize("load", [None, 'missing'])
def test_missing_checkpoint_with_cli_vision_args_fails_early(tmp_path, monkeypatch, load):
    """A bad --load is reported before any model is built, not treated as a VLM checkpoint."""
    args = SimpleNamespace(
        model_provider='gpt',
        vision_model_type='pixtral-vit-large',
        load=load and str(tmp_path / load),
    )
    monkeypatch.setattr(vlm, 'load_args_from_checkpoint', lambda _: args)

    with pytest.raises(ValueError, match='No checkpoint found'):
        vlm._detect_vlm_from_checkpoint(args, {'vision_model_type'})
    assert not hasattr(args, 'mimo_checkpoint_prefix_map')


def test_sharded_state_dict_uses_checkpoint_keys(monkeypatch):
    names = ('language_model.embedding.weight', 'vision_model.patch_embed.weight')
    monkeypatch.setattr(
        LLaVAModel,
        'sharded_state_dict',
        lambda self, prefix='', *_: {
            name: ShardedTensor.from_rank_offsets(name, torch.zeros(1)) for name in names
        },
    )
    # Skip the full model build; only the key mapping is under test.
    model = MimoCheckpointLLaVAModel.__new__(MimoCheckpointLLaVAModel)
    object.__setattr__(model, 'checkpoint_prefix_map', _PREFIX_MAP)

    keys = {value.key for value in model.sharded_state_dict().values()}
    assert keys == {'language_model.module.module.embedding.weight', _ENCODER_KEY}
    assert model.sharded_checkpoint_keys == keys  # Recorded for the post-load check.


def test_resolve_mimo_vision_args(tmp_path):
    with pytest.raises(ValueError, match='--vision-model-type'):
        vlm._resolve_mimo_vision_args(SimpleNamespace(), SimpleNamespace(), set())

    # Without tokenizer declarations: CLI values win, the registry fills the image geometry and
    # the checkpoint the image token.
    args = SimpleNamespace(vision_model_type='pixtral-vit-large', patch_dim=16, pixel_shuffle=True)
    vlm._resolve_mimo_vision_args(
        args, SimpleNamespace(image_token_id=10), {'vision_model_type', 'patch_dim'}
    )
    assert (args.patch_dim, args.img_h, args.image_token_id) == (16, 1540, 10)
    assert args.conv_merging and not args.pixel_shuffle

    # The image tokens the tokenizer declares (possibly nested) win over the checkpoint's.
    tokens = {'10': '<|im_start|>', '18': '<img>', '19': '</img>', '20': '<image_break>'}
    (tmp_path / 'tokenizer_config.json').write_text(
        json.dumps(
            {
                'added_tokens_decoder': {i: {'content': t} for i, t in tokens.items()},
                'processor': {
                    'image_token': '<img>',
                    'image_break_token': '<image_break>',
                    'image_end_token': '</img>',
                },
            }
        )
    )
    args = SimpleNamespace(vision_model_type='pixtral-vit-large', tokenizer_model=str(tmp_path))
    vlm._resolve_mimo_vision_args(args, SimpleNamespace(image_token_id=10), {'vision_model_type'})
    assert (args.image_token_id, args.image_break_token_id, args.image_end_token_id) == (18, 20, 19)
    sources = {record['attr']: record['source'] for record in args._vlm_arg_resolution}
    assert (sources['img_h'], sources['image_token_id']) == ('encoder registry', 'tokenizer')


def test_check_mimo_checkpoint_fully_loaded(monkeypatch, checkpoint_keys):
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 1)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(vlm, '_loaded_checkpoint_dir', lambda args: '/checkpoint/iter_0000001')
    monkeypatch.setattr(
        torch.distributed, 'all_gather_object', lambda out, obj: out.__setitem__(0, obj)
    )
    monkeypatch.setattr(torch.distributed, 'broadcast_object_list', lambda objs, src: None)
    args = SimpleNamespace(
        mimo_checkpoint_prefix_map={'language_model.': _PREFIX_MAP['language_model.']}
    )
    factory_key = 'language_model.module.module.decoder.layers.0.mixer.in_proj.weight'
    model = SimpleNamespace(sharded_checkpoint_keys={_LANGUAGE_KEY, factory_key})
    checkpoint_keys += [
        f'{factory_key}.z',  # A factory sub-key of a requested key.
        'language_model.module.module.decoder.layers.1.mlp.router.qb_bin_bounds',
        _ENCODER_KEY,  # Outside the mapped prefixes.
    ]
    vlm._check_mimo_checkpoint_fully_loaded(args, model)

    checkpoint_keys += ['language_model.module.module.output_layer.weight']
    with pytest.raises(RuntimeError, match='output_layer'):
        vlm._check_mimo_checkpoint_fully_loaded(args, model)


@pytest.mark.parametrize("tp", [1, 2])
def test_mimo_vision_configs(tp):
    language_config = TransformerConfig(
        num_layers=1, hidden_size=32, num_attention_heads=4, tensor_model_parallel_size=tp
    )
    args = SimpleNamespace(
        vision_model_type='pixtral-vit-large',
        vision_num_layers=2,
        vision_hidden_size=64,
        vision_ffn_hidden_size=128,
        vision_num_attention_heads=4,
        vision_num_query_groups=None,
        vision_kv_channels=None,
        vision_projection_activation='fast_gelu',
    )
    config = vision_config(args, language_config)
    # Sizes come from the arguments, head layout follows them, structure from the registry.
    assert (config.num_layers, config.hidden_size, config.ffn_hidden_size) == (2, 64, 128)
    assert (config.num_query_groups, config.kv_channels) == (4, 16)
    assert config.normalization == 'RMSNorm' and not config.add_bias_linear

    projection = vision_projection_config(args, language_config, config.add_bias_linear)
    assert (projection.hidden_size, projection.ffn_hidden_size) == (32, 32)
    # The attention-free projection must build at any TP size the language model uses.
    assert projection.tensor_model_parallel_size == tp
    assert projection.activation_func is _unfused_fast_gelu
    # Native mcore ViTs have no class tokens.
    assert get_num_image_embeddings(1540, 1540, 14, 'pixtral-vit-large', False, 1, False) == 110**2


@pytest.mark.parametrize(
    "break_id, end_id, expanded, mask",
    [
        (None, None, [5, -1, -1, -1, -1, -1, -1, 7], [None, 0, 1, 2, 3, 4, 5, None]),
        (
            20,
            19,
            [5, -1, -1, -1, 20, -1, -1, -1, 19, 7],
            [None, 0, 1, 2, None, 3, 4, 5, None, None],
        ),
    ],
)
def test_dynamic_image_rows(break_id, end_id, expanded, mask):
    wrapper = object.__new__(VLMInferenceWrapper)
    wrapper.model = SimpleNamespace(
        image_token_index=18,
        dynamic_resolution=True,
        patch_dim=14,
        _pixel_shuffle=False,
        _conv_merging=True,
        _drop_vision_class_token=True,
    )
    wrapper._cache_model_attributes()
    image_config = SimpleNamespace(image_break_token_id=break_id, image_end_token_id=end_id)
    wrapper.inference_context = SimpleNamespace(
        config=SimpleNamespace(image_preprocessing_config=image_config)
    )
    # 56x84 pixels -> 4x6 patches -> 2 rows of 3 merged tokens.
    imgs_sizes = torch.tensor([[56, 84]])
    media_item_embedding_counts = wrapper.get_embedding_tokens_per_media_item(imgs_sizes=imgs_sizes)
    assert wrapper.expand_image_tokens(
        [[5, 18, 7]], media_item_embedding_counts, imgs_sizes=imgs_sizes, image_token_id=18
    ) == ([expanded], [mask])


def test_every_rank_resolves_the_checkpoint_dir(monkeypatch, checkpoint_keys):
    """Resolving the iteration from the tracker all-reduces, so a non-zero rank must join it."""
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 2)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 1)
    monkeypatch.setattr(torch.distributed, 'all_gather_object', lambda out, obj: None)
    monkeypatch.setattr(torch.distributed, 'broadcast_object_list', lambda objs, src: None)
    resolved = []
    monkeypatch.setattr(vlm, '_loaded_checkpoint_dir', lambda args: resolved.append(args))
    read = []
    monkeypatch.setattr(
        vlm, '_checkpoint_tensor_keys', lambda args, checkpoint_dir=None: read.append(args)
    )
    args = SimpleNamespace(mimo_checkpoint_prefix_map=_PREFIX_MAP)
    model = SimpleNamespace(sharded_checkpoint_keys={_LANGUAGE_KEY})

    vlm._check_mimo_checkpoint_fully_loaded(args, model)

    assert resolved == [args]
    assert read == []  # Only rank 0 reads the checkpoint metadata.


@pytest.fixture
def llava_provider(monkeypatch):
    """examples/multimodal/model.py, imported as the ``model`` module that get_model loads."""
    names = ("model", "config", "layer_specs")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/multimodal"))
    try:
        yield importlib.import_module("model")
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 parameter storage requires Blackwell",
)
@pytest.mark.parametrize("fp8_recipe", [None, "mxfp8"], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize("language_spec", ["te", "inference"])
def test_vlm_model_load_converts_only_inference_layers_to_mcore_mxfp8(
    monkeypatch, llava_provider, language_spec, fp8_recipe
):
    """Load a LLaVA model through the dense provider, then run a language-layer forward.

    With --use-te and no --spec the provider builds TE language layers, which keep their TE
    MXFP8 weights. An inference-optimized --spec gets MCore MXFP8 weights.
    """
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as TEMXFP8Tensor

    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_inference_spec
    from megatron.core.tensor_parallel.inference_layers import (
        InferenceLayerNormColumnParallelLinear,
        InferenceRowParallelLinear,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.training.models import LLaVAModelConfig
    from tests.unit_tests.test_utilities import Utils

    spec = None
    if language_spec == "inference":
        spec = (__name__, "_INFERENCE_LAYER_SPEC")
        monkeypatch.setattr(
            sys.modules[__name__],
            "_INFERENCE_LAYER_SPEC",
            get_gpt_layer_with_inference_spec(),
            raising=False,
        )
    args = SimpleNamespace(
        use_te=True,
        spec=spec,
        language_model_type="llama3.2_1b",
        vision_model_type="clip",
        enable_fusions=False,
        recompute_vision=False,
        recompute_vision_projection=False,
        vision_projection_type="mlp",
        allow_missing_vision_projection_checkpoint=False,
        allow_llm_only_checkpoint=False,
        pixel_shuffle=False,
        max_num_tiles=1,
        use_tile_tags=False,
        use_loss_scaling=False,
        freeze_vision_projection=False,
        unfreeze_router=False,
        mimo_checkpoint_prefix_map=None,
        inference_ckpt_non_strict=False,
        transformer_impl="inference_optimized",
        fp8_recipe=fp8_recipe,
        inference_grouped_gemm_backend="vllm",
    )
    transformer = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        normalization="RMSNorm",
        add_bias_linear=False,
        transformer_impl="inference_optimized",
        fp8="e4m3" if fp8_recipe else None,
        fp8_recipe=fp8_recipe or "delayed",
        fp8_param=fp8_recipe is not None,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    cfg_model = Mock()
    cfg_model.__class__ = LLaVAModelConfig
    cfg_model.transformer = transformer
    run_config = SimpleNamespace(
        model=cfg_model,
        checkpoint=SimpleNamespace(load="checkpoint"),
        tokenizer=SimpleNamespace(tokenizer_prompt_format=None),
    )

    class LanguageOnlyLLaVA(torch.nn.Module):
        """Builds the language decoder the provider configured; the encoders are not needed."""

        def __init__(self, *, language_transformer_config, language_transformer_layer_spec, **_):
            super().__init__()
            self.language_model = TransformerBlock(
                language_transformer_config, language_transformer_layer_spec
            )

        def freeze(self, **_):
            pass

    for module in (vlm, llava_provider):
        monkeypatch.setattr(module, "get_args", lambda: args)
        monkeypatch.setattr(module, "get_run_config", lambda: run_config)
    monkeypatch.setattr(llava_provider, "LLaVAModel", LanguageOnlyLLaVA)
    monkeypatch.setattr(
        llava_provider, "get_tokenizer", lambda: SimpleNamespace(image_token_index=0)
    )
    monkeypatch.setattr(llava_provider, "model_vocab_size", lambda *args, **kwargs: 256)
    monkeypatch.setattr(vlm, "_get_model", lambda provider, **kwargs: [provider()])
    monkeypatch.setattr(vlm, "load_checkpoint", lambda **kwargs: None)

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        model = vlm.get_model(is_vlm=True)

        layer = model.language_model.layers[0]
        linears = [layer.self_attention.linear_qkv, layer.self_attention.linear_proj]
        linears += [layer.mlp.linear_fc1, layer.mlp.linear_fc2]
        inference_types = (InferenceLayerNormColumnParallelLinear, InferenceRowParallelLinear)
        if language_spec == "inference":
            assert all(isinstance(linear, inference_types) for linear in linears)
        else:
            te_types = (TELayerNormColumnParallelLinear, TERowParallelLinear)
            assert all(isinstance(linear, te_types) for linear in linears)
            assert not any(isinstance(linear, inference_types) for linear in linears)
        for linear in linears:
            weight = linear.weight
            if fp8_recipe is None:
                assert weight.dtype == torch.bfloat16
                assert not isinstance(weight, (MXFP8Tensor, TEMXFP8Tensor))
            elif language_spec == "inference":
                assert isinstance(weight, MXFP8Tensor)
            else:
                assert isinstance(weight, TEMXFP8Tensor)
        # BF16 weights, such as the fused layer norms, keep their storage.
        assert layer.self_attention.linear_qkv.layer_norm_weight.dtype == torch.bfloat16

        hidden = torch.randn(32, 1, 256, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            out = model.language_model(hidden_states=hidden, attention_mask=None)
        assert out.shape == hidden.shape
        assert torch.isfinite(out).all()
    finally:
        Utils.destroy_model_parallel()
