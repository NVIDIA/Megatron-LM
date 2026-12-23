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

"""Bit-exact replay of the attention modes Gemma 4's Transformer Engine core attention selects.

Sliding layers pass Gemma's left window to TE causal attention, and global layers use plain TE
causal attention, which ``test_te_wrappers.py`` replays. Explicit masks run as TE arbitrary masks,
which TE runs only in its unfused attention: a vision-language model's sliding layers open image
blocks with the window composed in, and a caller's padding reaches global layers the same way.
DiffusionGemma's single pass gives every layer one complete mask per layer type, also unfused.
Dense models built with TE run Megatron Core's TE attention in the same two modes, with the
global layer at head_dim 512. Dense vision-language models run Gemma 4's TE core attention with the
same explicit masks.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaTransformerConfig,
)
from megatron.bridge.models.gemma.diffusion_gemma.joint_layout import joint_attention_mask
from megatron.bridge.models.gemma.gemma4_config import (
    Gemma4DenseTransformerConfig,
    Gemma4TransformerConfig,
)
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import (
    Gemma4DenseVLTransformerConfig,
    Gemma4VLTransformerConfig,
)
from megatron.bridge.models.gemma.modeling_gemma4.model import (
    Gemma4TEDotProductAttention,
    get_gemma4_layer_spec,
    stack_gemma4_layer_masks,
)
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import build_module
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE), reason="needs a GPU and Transformer Engine"
)

SEQ, BATCH, HEADS, KV_HEADS, HEAD_DIM, WINDOW = 512, 2, 8, 2, 64, 128
DENSE_GLOBAL_HEAD_DIM = 512
IMAGE_TOKENS = slice(192, 320)


@pytest.fixture(autouse=True)
def _model_parallel():
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


def _select_deterministic_backend(monkeypatch, backend):
    """Allow only ``backend`` and deterministic TE algorithms, and drop TE's cached choice."""
    # conftest forces both TE attention backends off per test; pick one explicitly.
    clear_nvte_env_vars()
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1" if backend == "fused" else "0")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1" if backend == "flash" else "0")
    # Otherwise TE falls back to unfused attention when the named backend cannot serve it.
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1" if backend == "unfused" else "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    # TE caches its backend choice per AttentionParams and only re-selects when the params
    # change, so an env flip alone would replay the previously chosen backend.
    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    monkeypatch.setattr(
        te_dpa,
        "_attention_backends",
        {
            "attention_params": None,
            "use_flash_attention": None,
            "flash_attention_backend": None,
            "use_fused_attention": None,
            "fused_attention_backend": None,
            "use_unfused_attention": None,
            "backend_selection_requires_update": False,
        },
    )


def _config(config_class=Gemma4TransformerConfig, **overrides):
    kwargs = dict(
        num_layers=6,
        hidden_size=HEADS * HEAD_DIM,
        num_attention_heads=HEADS,
        num_query_groups=KV_HEADS,
        kv_channels=HEAD_DIM,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        deterministic_mode=True,
        # Layers 1-5 of each six slide over WINDOW tokens; layer 6 is global.
        window_size=WINDOW,
        interleaved_attn_pattern=(5, 1),
    )
    kwargs.update(overrides)
    return config_class(**kwargs)


def _dense_config(config_class=Gemma4DenseTransformerConfig, **overrides):
    config = config_class(
        num_layers=6,
        hidden_size=HEADS * HEAD_DIM,
        num_attention_heads=HEADS,
        num_query_groups=KV_HEADS,
        kv_channels=HEAD_DIM,
        global_kv_channels=DENSE_GLOBAL_HEAD_DIM,
        num_global_query_groups=KV_HEADS,
        num_kv_shared_layers=0,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        deterministic_mode=True,
        # As the Gemma 4 bridge maps dense checkpoints: one flag per layer, True = sliding.
        window_size=(WINDOW - 1, 0),
        window_attn_skip_freq=[True] * 5 + [False],
        **overrides,
    )
    config.finalize()
    return config


def _dense_core_attention(config, layer_number):
    """The core attention of the dense TE layer spec, as the model builds it."""
    spec = get_gemma4_layer_spec(config, use_transformer_engine=True).submodules.self_attention
    return build_module(spec, config=config, layer_number=layer_number).cuda().core_attention


def _qkv(head_dim=HEAD_DIM):
    def tensor(heads):
        return torch.randn(
            SEQ, BATCH, heads, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    return tensor(HEADS), tensor(KV_HEADS), tensor(KV_HEADS)


def _replay_or_skip(fn, inputs, what):
    try:
        result = assert_replays_bit_exact(fn, inputs, replays=4, contention=True, what=what)
    # TE raises ValueError when it has no backend left for the input.
    except (RuntimeError, AssertionError, ValueError) as error:
        if "backend" in str(error).lower() and "avail" in str(error).lower():
            pytest.skip(f"{what}: {error}")
        raise
    outputs, grads = result
    assert len(grads) == 3  # dQ, dK and dV
    assert all(torch.isfinite(tensor).all() for tensor in (*outputs.values(), *grads.values()))


@pytest.mark.parametrize("backend", ["unfused", "fused", "flash"])
def test_sliding_window_attention_replays(monkeypatch, backend):
    """A text model's sliding layer: TE causal attention with Gemma's left window."""
    seeded()
    _select_deterministic_backend(monkeypatch, backend)
    module = Gemma4TEDotProductAttention(
        _config(), layer_number=1, attn_mask_type=AttnMaskType.causal, attention_type="self"
    ).cuda()
    assert module.config.window_size == (WINDOW - 1, 0)

    _replay_or_skip(
        lambda q, k, v: module(q, k, v, None, AttnMaskType.causal),
        _qkv(),
        f"Gemma4TEDotProductAttention[sliding,{backend}]",
    )


@pytest.mark.parametrize("backend", ["unfused", "fused", "flash"])
@pytest.mark.parametrize(
    "kind, layer_number, head_dim, window",
    [("sliding", 1, HEAD_DIM, (WINDOW - 1, 0)), ("global", 6, DENSE_GLOBAL_HEAD_DIM, (-1, 0))],
)
def test_dense_te_attention_replays(monkeypatch, backend, kind, layer_number, head_dim, window):
    """A dense model's layer built with TE: the core attention of its TE layer spec."""
    seeded()
    _select_deterministic_backend(monkeypatch, backend)
    module = _dense_core_attention(_dense_config(), layer_number)
    assert module.window_size == window

    _replay_or_skip(
        lambda q, k, v: module(q, k, v, None, AttnMaskType.causal),
        _qkv(head_dim),
        f"Gemma 4 dense TEDotProductAttention[{kind},{backend}]",
    )


def _image_block_mask():
    """The mask a vision-language model passes: causal, except inside the image block."""
    positions = torch.arange(SEQ, device="cuda")
    image = torch.zeros(SEQ, dtype=torch.bool, device="cuda")
    image[IMAGE_TOKENS] = True
    blocked = (positions[None, :] > positions[:, None]) & ~(image[:, None] & image[None, :])
    return blocked[None, None].repeat(BATCH, 1, 1, 1)


def _vision_language_mask(kind):
    """The image-block mask, plus left padding of the second sequence for global layers."""
    mask = _image_block_mask()
    if kind == "global":
        positions = torch.arange(SEQ, device="cuda")
        padding = torch.zeros(BATCH, 1, SEQ, SEQ, dtype=torch.bool, device="cuda")
        padding[1, 0] = (positions < 64)[None, :] & ~torch.eye(SEQ, dtype=torch.bool, device="cuda")
        future = positions[None, :] > positions[:, None]
        mask = stack_gemma4_layer_masks(mask, future | padding)
    return mask


@pytest.mark.parametrize("kind, layer_number", [("sliding", 1), ("global", 6)])
def test_vision_language_attention_replays(monkeypatch, kind, layer_number):
    """A vision-language model's layer under an explicit mask, which TE runs unfused.

    Sliding layers apply the image-block mask with the window composed in. Global layers apply a
    mask only when the caller restricts attention, here by left-padding the second sequence.
    """
    seeded()
    _select_deterministic_backend(monkeypatch, "unfused")
    config = _config(
        Gemma4VLTransformerConfig, text_config=SimpleNamespace(use_bidirectional_attention="vision")
    )
    module = Gemma4TEDotProductAttention(
        config, layer_number=layer_number, attn_mask_type=AttnMaskType.causal, attention_type="self"
    ).cuda()
    mask = _vision_language_mask(kind)

    _replay_or_skip(
        lambda q, k, v: module(q, k, v, mask, AttnMaskType.causal),
        _qkv(),
        f"Gemma4TEDotProductAttention[vision-language,{kind}]",
    )


@pytest.mark.parametrize(
    "kind, layer_number, head_dim", [("sliding", 1, HEAD_DIM), ("global", 6, DENSE_GLOBAL_HEAD_DIM)]
)
def test_dense_vision_language_attention_replays(monkeypatch, kind, layer_number, head_dim):
    """A dense vision-language model's layer from its TE layer spec, under the same masks."""
    seeded()
    _select_deterministic_backend(monkeypatch, "unfused")
    config = _dense_config(
        Gemma4DenseVLTransformerConfig,
        text_config=SimpleNamespace(use_bidirectional_attention="vision"),
    )
    module = _dense_core_attention(config, layer_number)
    assert isinstance(module, Gemma4TEDotProductAttention)
    mask = _vision_language_mask(kind)

    _replay_or_skip(
        lambda q, k, v: module(q, k, v, mask, AttnMaskType.causal),
        _qkv(head_dim),
        f"Gemma4TEDotProductAttention[dense vision-language,{kind}]",
    )


@pytest.mark.parametrize("kind, layer_number", [("sliding", 1), ("global", 6)])
def test_diffusion_gemma_per_layer_type_mask_replays(monkeypatch, kind, layer_number):
    """DiffusionGemma's single pass: each layer applies its layer type's mask as given, unfused.

    The mask covers a left-padded prompt with an image block, then a noisy canvas that sees the
    real prompt keys (the last window - 1 of them in sliding layers) and itself.
    """
    seeded()
    _select_deterministic_backend(monkeypatch, "unfused")
    config = _config(
        DiffusionGemmaTransformerConfig,
        text_config=SimpleNamespace(use_bidirectional_attention="vision"),
    )
    module = Gemma4TEDotProductAttention(
        config, layer_number=layer_number, attn_mask_type=AttnMaskType.causal, attention_type="self"
    ).cuda()
    prompt, canvas = SEQ - 128, 128
    prompt_valid = torch.ones(BATCH, prompt, dtype=torch.bool, device="cuda")
    prompt_valid[1, :64] = False
    encoder_blocked = _image_block_mask()[:, :, :prompt, :prompt] | ~prompt_valid[:, None, None, :]
    mask = joint_attention_mask(encoder_blocked, prompt_valid, canvas, WINDOW)

    _replay_or_skip(
        lambda q, k, v: module(q, k, v, mask, AttnMaskType.causal),
        _qkv(),
        f"Gemma4TEDotProductAttention[diffusion-gemma,{kind}]",
    )
