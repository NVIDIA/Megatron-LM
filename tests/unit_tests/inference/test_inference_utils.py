# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference import utils as inference_utils
from megatron.core.inference.utils import (
    Counter,
    check_flashinfer_jit_cache_installed,
    detokenize_tokens,
    get_language_model,
    lm_head_can_emit,
)
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.tensor_parallel.layers import ColumnParallelLinear


class _Wrapper(torch.nn.Module):
    """Stands in for a multimodal wrapper such as LLaVAModel."""

    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model


class _MXFP8Head(torch.nn.Module):
    """Stands in for `TELMHeadColumnParallelLinear`, which emits only its input dtype."""


def _lm_head(head_cls, params_dtype):
    """An LM head of `head_cls` reduced to the config the predicate reads."""
    head = object.__new__(head_cls)
    head.config = SimpleNamespace(params_dtype=params_dtype)
    return head


class _FakeMoELayer(torch.nn.Module):
    """Stands in for `MoELayer`, with what the MoE layer cache's users read and set."""

    def __init__(self) -> None:
        super().__init__()
        self._inference_token_dispatcher = SimpleNamespace(_runs_metadata_sync=True)
        self.token_dispatcher = SimpleNamespace(drop_and_pad=False)
        self.router = SimpleNamespace()
        self.experts = torch.nn.Linear(8, 8, bias=False)  # stands in for the expert weights


class _FakeMoEModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace()
        self.layers = torch.nn.ModuleList([_FakeMoELayer(), _FakeMoELayer()])


@pytest.fixture
def fake_moe_layers(monkeypatch):
    """`_FakeMoELayer` counts as an MoE layer, and the MoE layer cache starts empty."""
    from megatron.core.transformer.moe import moe_layer as moe_layer_module

    monkeypatch.setattr(moe_layer_module, "MoELayer", _FakeMoELayer)
    monkeypatch.setattr(inference_utils, "moe_layer_cache", None)
    monkeypatch.setattr(inference_utils, "_moe_layer_cache_owner", None)
    monkeypatch.setattr(inference_utils, "_moe_metadata_sync_initialized", False)


def _tokenizer(generation_config=None):
    """A tokenizer whose `</s>` is id 2, detokenizing ids to space-separated text."""
    return SimpleNamespace(
        eod=2,
        generation_config=generation_config,
        detokenize=lambda tokens: " ".join(str(token) for token in tokens),
    )


class TestInferenceUtils:

    def test_counter(self):
        counter = Counter()
        r = next(counter)
        assert r == 0, f'Counter return value should be 0 but it is {r}'
        assert counter.counter == 1, f'Counter should be 1 but it is {counter.counter}'
        counter.reset()
        assert counter.counter == 0, f'Counter should be 0 but it is {counter.counter}'

    def test_get_language_model_returns_a_plain_model_itself(self):
        model = torch.nn.Linear(2, 2)
        assert get_language_model(model) is model

    def test_get_language_model_resolves_a_multimodal_wrapper(self):
        language_model = torch.nn.Linear(2, 2)
        assert get_language_model(_Wrapper(language_model)) is language_model

    def test_get_language_model_keeps_a_wrapper_without_a_language_model(self):
        # e.g. a pipeline stage that builds no decoder.
        wrapper = _Wrapper(None)
        assert get_language_model(wrapper) is wrapper

    def test_detokenize_strips_every_generation_config_eos(self):
        """A chat model can stop on `<|im_end|>` (11) as well as `</s>` (2)."""
        tokenizer = _tokenizer({"eos_token_id": [2, 11]})
        assert detokenize_tokens(tokenizer, [5, 6, 11]) == "5 6"
        assert detokenize_tokens(tokenizer, [5, 6, 2]) == "5 6"
        assert detokenize_tokens(tokenizer, [11]) == ""

    def test_detokenize_keeps_eos_inside_the_text_and_when_asked(self):
        tokenizer = _tokenizer({"eos_token_id": [2, 11]})
        assert detokenize_tokens(tokenizer, [5, 11, 6]) == "5 11 6"
        assert detokenize_tokens(tokenizer, [5, 6, 11], remove_EOD=False) == "5 6 11"

    def test_detokenize_without_generation_config_strips_only_eod(self):
        tokenizer = _tokenizer()
        assert detokenize_tokens(tokenizer, [5, 11, 2]) == "5 11"

    def test_moe_cache_follows_the_current_model(self, fake_moe_layers):
        """Metadata sync and decode padding act on a replacement model, not a stale cache."""
        first, replacement = _FakeMoEModel(), _FakeMoEModel()
        for model in (first, replacement):
            inference_utils.set_moe_metadata_sync(model)
            flags = [
                layer._inference_token_dispatcher._runs_metadata_sync for layer in model.layers
            ]
            assert flags == [True, False]
        assert inference_utils._moe_layer_cache_owner() is replacement
        assert inference_utils._cached_moe_layers() == list(replacement.layers)

        inference_utils.set_decode_expert_padding(replacement, set_to=True, capacity_factor=2)
        assert all(layer.token_dispatcher.drop_and_pad for layer in replacement.layers)
        assert not any(layer.token_dispatcher.drop_and_pad for layer in first.layers)

    def test_moe_cache_does_not_keep_a_dropped_model_alive(self, fake_moe_layers):
        """A dropped model's MoE layers and expert weights are freed, though the cache was built
        from them, and the next model's layers are still found."""
        model = _FakeMoEModel()
        inference_utils.set_moe_metadata_sync(model)
        inference_utils.set_decode_expert_padding(model, set_to=True, capacity_factor=2)
        # The cache was built from this model's layers: both were set through it.
        assert [layer.token_dispatcher.drop_and_pad for layer in model.layers] == [True, True]
        model_ref = weakref.ref(model)
        layer_refs = [weakref.ref(layer) for layer in model.layers]
        weight_ref = weakref.ref(model.layers[0].experts.weight)

        del model
        gc.collect()

        # Nothing else holds the model, so only the cache could keep its layers alive.
        assert model_ref() is None
        alive_layers = sum(layer_ref() is not None for layer_ref in layer_refs)
        assert alive_layers == 0, f"the MoE layer cache keeps {alive_layers} dropped layers alive"
        assert weight_ref() is None

        replacement = _FakeMoEModel()
        inference_utils.set_moe_metadata_sync(replacement)
        flags = [
            layer._inference_token_dispatcher._runs_metadata_sync for layer in replacement.layers
        ]
        assert flags == [True, False]
        assert inference_utils._cached_moe_layers() == list(replacement.layers)

    @staticmethod
    def _head_capabilities(monkeypatch, general_gemm, batch_invariant=False):
        monkeypatch.setattr(
            "megatron.core.extensions.transformer_engine.te_general_gemm",
            object() if general_gemm else None,
        )
        monkeypatch.setattr(
            "megatron.core.transformer.custom_layers.batch_invariant_kernels."
            "is_batch_invariant_mode_enabled",
            lambda: batch_invariant,
        )

    @pytest.mark.parametrize(
        "params_dtype, head_cls, general_gemm, batch_invariant, expected",
        [
            (torch.bfloat16, ColumnParallelLinear, True, False, True),  # general_gemm emits fp32
            (torch.float32, ColumnParallelLinear, False, False, True),  # an fp32 head needs nothing
            (torch.bfloat16, ColumnParallelLinear, False, False, False),  # no general_gemm
            (torch.bfloat16, _MXFP8Head, True, False, False),  # MXFP8 head emits its input dtype
            (torch.bfloat16, ColumnParallelLinear, True, True, False),  # BI keeps training's bf16
            (torch.float32, ColumnParallelLinear, False, True, True),  # fp32 short-circuit under BI
        ],
    )
    def test_lm_head_can_emit_fp32(
        self, monkeypatch, params_dtype, head_cls, general_gemm, batch_invariant, expected
    ):
        """The GEMM input dtype is always available; fp32 from a half-precision head needs TE
        general_gemm, which only the plain `ColumnParallelLinear` head routes through, and is
        skipped under batch-invariant mode (whose guarantee is bitwise parity with the training
        forward)."""
        self._head_capabilities(monkeypatch, general_gemm, batch_invariant)
        head = _lm_head(head_cls, params_dtype)
        assert lm_head_can_emit(head, torch.float32) is expected
        assert lm_head_can_emit(head, params_dtype) is True

    def test_lm_head_can_emit_fp32_follows_batch_invariant_mode(self, monkeypatch):
        """Enabling batch-invariant mode after a model's first inference step must switch the
        head back to training's bf16 logits, so the model-level property is read live."""
        self._head_capabilities(monkeypatch, general_gemm=True)
        mode = {"enabled": False}
        monkeypatch.setattr(
            "megatron.core.transformer.custom_layers.batch_invariant_kernels."
            "is_batch_invariant_mode_enabled",
            lambda: mode["enabled"],
        )
        model = object.__new__(LanguageModule)
        torch.nn.Module.__init__(model)
        model.output_layer = _lm_head(ColumnParallelLinear, torch.bfloat16)

        assert model.lm_head_can_emit_fp32 is True
        mode["enabled"] = True
        assert model.lm_head_can_emit_fp32 is False
        mode["enabled"] = False
        assert model.lm_head_can_emit_fp32 is True

    @pytest.mark.parametrize(
        "cuda_version, expected",
        [("13.0", "uv sync --extra inference"), ("12.9", "whl/cu129"), (None, "is not installed")],
    )
    def test_flashinfer_jit_cache_missing_hint(self, monkeypatch, cuda_version, expected):
        monkeypatch.setattr(inference_utils, "FLASHINFER_JIT_CACHE_VERSION", None)
        monkeypatch.setattr(torch.version, "cuda", cuda_version)
        with pytest.raises(RuntimeError, match="flashinfer-jit-cache") as excinfo:
            check_flashinfer_jit_cache_installed()
        assert expected in str(excinfo.value)
