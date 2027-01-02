# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings import RotaryEmbedding
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
from megatron.core.models.hybrid.hybrid_layer_specs import (
    gated_delta_product_stack_spec,
    hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import dsa_layer_specs
from megatron.core.transformer.experimental_attention_variant.dsa import fused_qk_topk_naive
from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
    DSGQAAttentionSubmodules,
    DSGQACoreAttention,
    DSGroupedSelfAttention,
    SimplifiedDSGQAIndexer,
    SimplifiedDSGQAIndexerSubmodules,
    _dsa_caches_indexer_k,
    _dsa_caches_routing,
    _dsa_caches_selected_scores,
    _DSAZeroParamDependency,
    _simplified_index_scores,
    _simplified_indexer_input,
    _simplified_indexer_norm_spec,
    compute_gqa_dsa_indexer_loss,
    unfused_grouped_dsa_fn,
)
from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import (
    dsa_gqa_indexer_spec,
    dsa_stack_spec,
    gdp_dsa_stack_spec,
)
from megatron.core.transformer.experimental_attention_variant.dsa_logging import (
    DSAIndexerLossLoggingHelper,
    get_dsa_metric_tracker_size,
    initialize_dsa_metric_tracker,
)
from megatron.core.transformer.experimental_attention_variant.dsa_min_memory import (
    dsa_dense_indexer_loss,
    dsa_min_memory_gqa,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, make_flops_test_layer

pytestmark = pytest.mark.single_rank


@pytest.mark.parametrize(
    "backend, width, topk, warmup, mode, sparse_loss, include_backward, expected",
    [
        ("min-memory-torch", 2, 2, False, "eval", True, False, 4160),
        ("min-memory-triton", 2, 4, False, "eval", True, False, 4480),
        ("min-memory-torch", 4, 2, False, "eval", True, False, 4800),
        ("min-memory-torch", 2, 2, False, "train", True, True, 12048),
        ("min-memory-torch", 2, 2, False, "train", False, True, 14016),
        ("min-memory-torch", 2, 2, True, "eval", False, False, 4096),
        ("min-memory-torch", 2, 2, True, "no_grad", False, False, 4096),
        ("min-memory-torch", 2, 2, True, "no_grad", False, True, 15104),
        ("min-memory-torch", 2, 2, True, "train", False, False, 5888),
        ("min-memory-torch", 2, 2, True, "train", False, True, 15104),
        ("reference", 2, 2, False, "eval", True, False, 5888),
        ("reference", 2, 4, False, "eval", True, False, 5888),
        ("reference", 2, 2, False, "train", True, True, 18176),
    ],
)
def test_grouped_dsa_estimates_constructed_core(
    backend, width, topk, warmup, mode, sparse_loss, include_backward, expected
):
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        kv_channels=4,
        num_query_groups=1,
        attention_output_gate=False,
        dsa_kernel_backend=backend,
        dsa_fwd_use_dense_attn=warmup,
        dsa_indexer_loss_coeff=1.0,
        dsa_indexer_use_sparse_loss=sparse_loss,
    )
    indexer = make_flops_test_layer(
        SimplifiedDSGQAIndexer, config, index_head_dim=width, index_topk=topk
    )
    core = make_flops_test_layer(DSGQACoreAttention, config, indexer=indexer, layer_number=1)
    attention = make_flops_test_layer(DSGroupedSelfAttention, config, core_attention=core)
    attention.train(mode != "eval")

    # QKV/output cost 3072. For L=8, top-k=2 retains ~14 causal pairs, full
    # causal attention uses ~32, and dense KL computes all 64 (1024 teacher FLOPs).
    for ambient_grad_enabled in (False, True):
        with torch.set_grad_enabled(ambient_grad_enabled):
            assert (
                attention.estimate_flops(
                    total_real_tokens_in_batch=8,
                    seqlen_squared_sum_in_batch=64,
                    include_backward=include_backward,
                    forward_grad_enabled=False if mode == "no_grad" else None,
                )
                == expected
            )


@pytest.mark.parametrize("layer_number, expected", [(1, 3520), (2, 4096)])
def test_self_attention_estimates_each_layers_window(layer_number, expected):
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        kv_channels=4,
        num_query_groups=1,
        attention_output_gate=False,
        window_size=(1, 0),
        window_attn_skip_freq=2,
    )
    attention = make_flops_test_layer(SelfAttention, config, layer_number=layer_number)
    assert (
        attention.estimate_flops(total_real_tokens_in_batch=8, seqlen_squared_sum_in_batch=64)
        == expected
    )


class _DummyTPGroup:
    def size(self):
        return 1


class _DummyPGCollection:
    tp = _DummyTPGroup()


class _DummyRotary:
    def __init__(self, rotary_dim: int, rotary_interleaved: bool = False):
        self.inv_freq = 1.0 / (
            10000 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.rotary_interleaved = rotary_interleaved
        self.seq_len_interpolation_factor = None


@pytest.mark.parametrize("normalization", ["RMSNorm", "LayerNorm"])
def test_simplified_indexer_uses_fused_main_qkv_normalized_input(normalization):
    torch.manual_seed(123)
    hidden = torch.randn(5, 2, 8, requires_grad=True)
    weight = torch.randn(8)
    bias = torch.randn(8) if normalization == "LayerNorm" else None
    linear_qkv = SimpleNamespace(
        layer_norm_weight=weight, layer_norm_bias=bias, eps=1.0e-5, skip_norm_and_all_gather=False
    )
    config = SimpleNamespace(
        normalization=normalization, layernorm_epsilon=1.0e-5, layernorm_zero_centered_gamma=False
    )

    norm_spec = _simplified_indexer_norm_spec(linear_qkv, config)
    actual = _simplified_indexer_input(hidden, norm_spec)
    if normalization == "RMSNorm":
        hidden_float = hidden.detach().float()
        expected = (
            hidden_float
            * torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + 1.0e-5)
            * weight.float()
        ).to(hidden.dtype)
    else:
        expected = F.layer_norm(hidden.detach(), (8,), weight, bias, 1.0e-5)

    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad


def test_simplified_indexer_recomputes_norm_when_qkv_uses_fused_input_buffer():
    hidden = torch.randn(5, 2, 8, requires_grad=True)
    linear_qkv = SimpleNamespace(layer_norm_weight=torch.randn(8), skip_norm_and_all_gather=True)
    config = SimpleNamespace(
        normalization="RMSNorm", layernorm_epsilon=1.0e-5, layernorm_zero_centered_gamma=False
    )

    norm_spec = _simplified_indexer_norm_spec(linear_qkv, config)
    actual = _simplified_indexer_input(hidden, norm_spec)
    hidden_float = hidden.detach().float()
    expected = (
        hidden_float
        * torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + 1.0e-5)
        * linear_qkv.layer_norm_weight.float()
    ).to(hidden.dtype)

    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad


@pytest.mark.parametrize("normalization", ["RMSNorm", "LayerNorm"])
def test_simplified_indexer_input_honors_zero_centered_gamma_without_norm_grads(normalization):
    torch.manual_seed(321)
    hidden = torch.randn(4, 2, 6, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(6))
    bias = torch.nn.Parameter(torch.randn(6)) if normalization == "LayerNorm" else None
    linear_qkv = SimpleNamespace(
        layer_norm_weight=weight, layer_norm_bias=bias, eps=2.0e-5, skip_norm_and_all_gather=False
    )
    config = SimpleNamespace(
        normalization=normalization, layernorm_epsilon=2.0e-5, layernorm_zero_centered_gamma=True
    )

    norm_spec = _simplified_indexer_norm_spec(linear_qkv, config)
    actual = _simplified_indexer_input(hidden, norm_spec)
    effective_weight = weight.detach() + 1.0
    if normalization == "RMSNorm":
        hidden_float = hidden.detach().float()
        expected = (
            hidden_float
            * torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + 2.0e-5)
            * effective_weight.float()
        ).to(hidden.dtype)
    else:
        expected = F.layer_norm(hidden.detach(), (6,), effective_weight, bias.detach(), 2.0e-5)

    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
    assert weight.grad is None
    if bias is not None:
        assert bias.grad is None


def test_skip_dsa_zero_dependency_preserves_output_and_produces_zero_param_grads():
    output = torch.randn(4, 3, requires_grad=True)
    indexer_weight = torch.nn.Parameter(torch.randn(5, 7))

    attached = _DSAZeroParamDependency.apply(output, indexer_weight)
    attached.square().sum().backward()

    torch.testing.assert_close(attached, output)
    torch.testing.assert_close(output.grad, 2.0 * output.detach())
    torch.testing.assert_close(indexer_weight.grad, torch.zeros_like(indexer_weight))


def test_dsa_stack_spec_uses_dsa_grouped_self_attention():
    attention_module = dsa_stack_spec.submodules.attention_layer.submodules.self_attention.module
    assert attention_module is DSGroupedSelfAttention


def test_dsa_stack_spec_does_not_mutate_upstream_hybrid_spec():
    """Deriving the attention spec must leave upstream's shared spec untouched."""
    upstream_module = hybrid_stack_spec.submodules.attention_layer.submodules.self_attention.module
    assert upstream_module is not DSGroupedSelfAttention


def test_gdp_dsa_stack_spec_uses_dsa_grouped_self_attention():
    module = gdp_dsa_stack_spec.submodules.attention_layer.submodules.self_attention.module
    assert module is DSGroupedSelfAttention


def test_gdp_dsa_stack_spec_does_not_mutate_upstream_gdp_spec():
    """gated_delta_product_stack_spec shares hybrid_stack_spec's attention_layer object.

    Deriving either DSA stack must replace the attention spec nodes, or swapping the module
    on one would swap it on the other and on upstream's spec as well.
    """
    upstream = gated_delta_product_stack_spec.submodules.attention_layer
    assert upstream.submodules.self_attention.module is not DSGroupedSelfAttention


def test_the_two_dsa_stacks_keep_their_own_mamba_mixers():
    """Only the attention layer is DSA's to change; the mixers are what distinguish the stacks."""
    assert gdp_dsa_stack_spec.submodules.mamba_layer != dsa_stack_spec.submodules.mamba_layer


@pytest.mark.parametrize(
    "derived, upstream",
    [(dsa_stack_spec, hybrid_stack_spec), (gdp_dsa_stack_spec, gated_delta_product_stack_spec)],
)
def test_dsa_stack_spec_preserves_dense_attention(derived, upstream):
    derived_attention = derived.submodules.attention_layer.submodules.self_attention
    upstream_attention = upstream.submodules.attention_layer.submodules.self_attention
    assert derived_attention is not upstream_attention
    assert derived_attention.submodules is not upstream_attention.submodules
    core_attention = derived_attention.submodules.core_attention
    assert core_attention.module is DSGQACoreAttention
    assert (
        core_attention.submodules.dense_core_attention
        is upstream_attention.submodules.core_attention
    )


@pytest.mark.parametrize("training_spec", ["dsa_stack_spec", "gdp_dsa_stack_spec"])
@pytest.mark.parametrize("wide_residual", [False, True])
def test_inference_optimized_resolves_dsa_inference_stack(training_spec, wide_residual):
    """inference_optimized serving finds a DSA inference stack for each DSA training spec.

    Without one, the lookup returns None and the server falls back to a stack with Mamba
    mixers and plain attention, silently leaving the checkpoint's GDP and indexer weights
    unloaded.
    """
    from megatron.training.argument_utils import _hybrid_inference_stack_spec

    spec = _hybrid_inference_stack_spec(
        [dsa_layer_specs.__name__, training_spec], wide_residual=wide_residual
    )
    assert spec is not None
    expected = training_spec.removesuffix("_stack_spec") + "_inference_stack_spec"
    if wide_residual:
        expected = "wide_residual_" + expected
    assert spec is getattr(dsa_layer_specs, expected)
    layer_selections = [spec.submodules]
    if wide_residual:
        # MTP reuses the unwrapped layer selection; it must keep the indexer the checkpoint holds.
        layer_selections.append(spec.submodules.mtp_stack_submodules)
    for submodules in layer_selections:
        self_attention = submodules.attention_layer.submodules.self_attention
        assert self_attention.module is DSGroupedSelfAttention
        assert self_attention.submodules.core_attention.module is DSGQACoreAttention
    training_mixer = getattr(dsa_layer_specs, training_spec).submodules.mamba_layer
    assert (
        spec.submodules.mamba_layer.submodules.mixer.module
        is training_mixer.submodules.mixer.module
    )


def test_dsa_stacks_have_independent_indexer_specs():
    indexers = [
        spec.submodules.attention_layer.submodules.self_attention.submodules.core_attention.submodules.indexer
        for spec in (dsa_stack_spec, gdp_dsa_stack_spec)
    ]
    indexers.append(dsa_gqa_indexer_spec)
    assert len({id(indexer) for indexer in indexers}) == 3
    assert len({id(indexer.submodules) for indexer in indexers}) == 3
    for projection in ("linear_q", "linear_k"):
        assert len({id(getattr(indexer.submodules, projection)) for indexer in indexers}) == 3


def test_dsa_layer_specs_import_without_transformer_engine():
    """A basic installation must import specs even when optional TE/Apex are absent."""
    code = textwrap.dedent("""
        import sys

        sys.modules["transformer_engine"] = None
        sys.modules["apex"] = None

        from megatron.core.extensions.transformer_engine import HAVE_TE
        from megatron.core.transformer.experimental_attention_variant import dsa_layer_specs

        assert not HAVE_TE
        for spec in (dsa_layer_specs.dsa_stack_spec, dsa_layer_specs.gdp_dsa_stack_spec):
            attention = spec.submodules.attention_layer.submodules.self_attention
            assert attention.module is dsa_layer_specs.DSGroupedSelfAttention
        """)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=120,
    )


def _causal_mask(seqlen: int, device: torch.device):
    return torch.triu(
        torch.full((seqlen, seqlen), float("-inf"), dtype=torch.float32, device=device), diagonal=1
    )


def _causal_index_scores(index_scores: torch.Tensor):
    masked_scores = index_scores + _causal_mask(index_scores.size(1), index_scores.device).view(
        1, index_scores.size(1), index_scores.size(2)
    )
    return masked_scores.detach().requires_grad_(index_scores.requires_grad)


def _random_topk_indices(batch_size: int, seqlen: int, topk: int):
    return torch.randn(batch_size, seqlen, seqlen).topk(topk, dim=-1).indices


def _rotary_freqs(rotary, seqlen: int, rotary_dim: int):
    positions = torch.arange(seqlen, dtype=rotary.inv_freq.dtype, device=rotary.inv_freq.device)
    freqs = torch.outer(positions, rotary.inv_freq[: rotary_dim // 2])
    if not rotary.rotary_interleaved:
        freqs = torch.cat((freqs, freqs), dim=-1)
    else:
        freqs = torch.stack((freqs, freqs), dim=-1).flatten(start_dim=-2)
    return freqs[:, None, None, :]


def _apply_reference_indexer_rope(
    x: torch.Tensor, rotary, config_rotary_interleaved: bool, rotary_dim: int
):
    x_nope, x_pe = torch.split(x, [x.size(-1) - rotary_dim, rotary_dim], dim=-1)
    x_pe = _apply_rotary_pos_emb_bshd(
        x_pe,
        _rotary_freqs(rotary, x.size(0), rotary_dim),
        rotary_interleaved=config_rotary_interleaved,
        multi_latent_attention=False,
        mscale=1.0,
    )
    return torch.cat([x_nope, x_pe], dim=-1)


def test_transformer_config_accepts_min_memory_backend():
    for backend in ("min-memory-triton", "min-memory-torch"):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend=backend,
            dsa_indexer_loss_coeff=0.1,
            dsa_indexer_use_sparse_loss=True,
        )

        assert config.dsa_kernel_backend == backend


def _simplified_test_indexer(hidden_size, head_dim, topk):
    indexer = SimpleNamespace(
        index_n_heads=1,
        index_head_dim=head_dim,
        index_topk=topk,
        softmax_scale=head_dim**-0.5,
        index_rotary_dim=0,
        rotary_pos_emb=None,
        pg_collection=_DummyPGCollection(),
        config=SimpleNamespace(dsa_indexer_mode="simplified", rotary_interleaved=False),
    )
    indexer.linear_q = torch.nn.Linear(hidden_size, head_dim, bias=False)
    indexer.linear_k = torch.nn.Linear(hidden_size, head_dim, bias=False)
    return indexer


def test_transformer_config_accepts_simplified_dsa_and_derives_shape():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )

    assert config.dsa_indexer_n_heads == 1
    assert config.dsa_indexer_head_dim == 8


def test_simplified_dsa_turns_off_indexer_rotation():
    """Simplified DSA scores a plain dot product, so the rotation setting resolves to off.

    dsa_indexer_rotate_activation defaults True for the standard DeepSeek indexer. Rather than
    make every simplified config turn it off, __post_init__ resolves it -- there is no Hadamard
    rotation in the simplified scoring path for the flag to control.
    """
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_topk=4,
        # Required now that the unset backend resolves to min-memory-triton before the
        # min-memory checks run. Incidental to what this test is about.
        dsa_indexer_loss_coeff=0.1,
    )

    assert not config.dsa_indexer_rotate_activation


def test_transformer_config_accepts_simplified_learned_k_with_independent_dimension():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_head_dim=6,
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )

    assert config.dsa_indexer_n_heads == 1
    assert config.dsa_indexer_head_dim == 6


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"dsa_fwd_use_dense_attn": True}, "dsa_fwd_use_dense_attn requires"),
        ({"dsa_reset_indexer_on_load": True}, "dsa_reset_indexer_on_load requires"),
    ],
)
def test_transformer_config_rejects_simplified_only_options_in_standard_mode(overrides, message):
    with pytest.raises(AssertionError, match=message):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            kv_channels=8,
            experimental_attention_variant="dsa",
            add_bias_linear=False,
            dsa_indexer_mode="standard",
            dsa_indexer_n_heads=2,
            dsa_indexer_head_dim=8,
            dsa_indexer_topk=4,
            dsa_indexer_loss_coeff=0.1,
            **overrides,
        )


def test_transformer_config_rejects_simplified_mode_without_dsa_variant():
    with pytest.raises(AssertionError, match="requires experimental_attention_variant='dsa'"):
        TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=4, dsa_indexer_mode="simplified"
        )


def test_simplified_indexer_accepts_internal_tp_group_rewrite(monkeypatch):
    import megatron.core.transformer.experimental_attention_variant.dsa_gqa as dsa_gqa

    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )
    # The indexer reads its RoPE settings as dynamic attributes; megatron/training supplies them
    # from args, so a config built directly has to set them the same way.
    config.rotary_percent = 0.0
    # Attention performs this rewrite internally when the global KV-group count is below TP.
    config.num_query_groups = 2

    class _TP2Group:
        def size(self):
            return 2

    pg_collection = SimpleNamespace(tp=_TP2Group(), cp=None)

    def _build_linear(_spec, input_size, output_size, **_kwargs):
        return torch.nn.Linear(input_size, output_size, bias=False)

    monkeypatch.setattr(dsa_gqa, "build_module", _build_linear)
    indexer = SimplifiedDSGQAIndexer(
        config,
        SimplifiedDSGQAIndexerSubmodules(linear_q=torch.nn.Linear, linear_k=torch.nn.Linear),
        pg_collection=pg_collection,
    )

    assert indexer.linear_q.weight.shape == (8, 32)
    assert indexer.linear_k.weight.shape == (8, 32)
    assert set(indexer.state_dict()) == {"linear_q.weight", "linear_k.weight"}
    assert getattr(indexer.linear_q.weight, "average_gradients_across_tp_domain")


def test_simplified_learned_k_builds_replicated_independent_projection(monkeypatch):
    import megatron.core.transformer.experimental_attention_variant.dsa_gqa as dsa_gqa

    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_head_dim=6,
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )
    # The indexer reads its RoPE settings as dynamic attributes; megatron/training supplies them
    # from args, so a config built directly has to set them the same way.
    config.rotary_percent = 0.0
    config.num_query_groups = 2

    class _TP2Group:
        def size(self):
            return 2

    def _build_linear(_spec, input_size, output_size, **_kwargs):
        return torch.nn.Linear(input_size, output_size, bias=False)

    monkeypatch.setattr(dsa_gqa, "build_module", _build_linear)
    indexer = SimplifiedDSGQAIndexer(
        config,
        SimplifiedDSGQAIndexerSubmodules(linear_q=torch.nn.Linear, linear_k=torch.nn.Linear),
        pg_collection=SimpleNamespace(tp=_TP2Group(), cp=None),
    )

    assert indexer.linear_q.weight.shape == (6, 32)
    assert indexer.linear_k.weight.shape == (6, 32)
    assert set(indexer.state_dict()) == {"linear_q.weight", "linear_k.weight"}
    assert getattr(indexer.linear_q.weight, "average_gradients_across_tp_domain")
    assert getattr(indexer.linear_k.weight, "average_gradients_across_tp_domain")


def test_simplified_indexer_rope_matches_model_rotary_config(monkeypatch):
    import megatron.core.transformer.experimental_attention_variant.dsa_gqa as dsa_gqa

    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        rotary_interleaved=True,
        use_cpu_initialization=True,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )
    # The indexer reads its RoPE settings as dynamic attributes; megatron/training supplies them
    # from args, so a config built directly has to set them the same way. Setting them here is
    # the point of this test: the indexer's RoPE must track the model's.
    config.rotary_percent = 1.0
    config.rotary_seq_len_interpolation_factor = 2.0
    config.use_rope_scaling = True
    config.rope_scaling_factor = 4.0

    def _build_linear(_spec, input_size, output_size, **_kwargs):
        return torch.nn.Linear(input_size, output_size, bias=False)

    monkeypatch.setattr(dsa_gqa, "build_module", _build_linear)
    indexer = SimplifiedDSGQAIndexer(
        config,
        SimplifiedDSGQAIndexerSubmodules(linear_q=torch.nn.Linear),
        pg_collection=SimpleNamespace(tp=_DummyTPGroup(), cp=None),
    )

    assert indexer.rotary_pos_emb.rotary_interleaved
    assert indexer.rotary_pos_emb.seq_len_interpolation_factor == 2.0
    assert indexer.rotary_pos_emb.inv_freq.device.type == "cpu"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"num_query_groups": 2}, "num_query_groups == 1"),
        ({"dsa_indexer_n_heads": 2}, "one indexer Q head"),
    ],
)
def test_transformer_config_rejects_incompatible_simplified_dsa_options(kwargs, message):
    config_kwargs = dict(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        dsa_indexer_mode="simplified",
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-torch",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )
    config_kwargs.update(kwargs)
    with pytest.raises(AssertionError, match=message):
        TransformerConfig(**config_kwargs)


def test_simplified_learned_k_dense_loss_matches_reference_and_is_detached():
    torch.manual_seed(789)
    seqlen, batch_size, hidden_size = 7, 2, 12
    num_query_heads, attention_dim, index_dim = 4, 3, 5
    attention_scale = attention_dim**-0.5
    loss_coeff = 0.4
    query = torch.randn(seqlen, batch_size, num_query_heads, attention_dim)
    key = torch.randn(seqlen, batch_size, 1, attention_dim, requires_grad=True)
    hidden_states = torch.randn(seqlen, batch_size, hidden_size, requires_grad=True)
    indexer = _simplified_test_indexer(hidden_size, index_dim, topk=3)

    detached_hidden = hidden_states.detach()
    q_index = indexer.linear_q(detached_hidden).reshape(seqlen, batch_size, 1, index_dim)
    k_index = indexer.linear_k(detached_hidden).reshape(seqlen, batch_size, 1, index_dim)
    index_scores = _simplified_index_scores(q_index, k_index, indexer.softmax_scale)
    index_scores = index_scores + _causal_mask(seqlen, query.device)
    topk_indices = index_scores.topk(indexer.index_topk, dim=-1).indices
    reference_loss = compute_gqa_dsa_indexer_loss(
        index_scores,
        topk_indices,
        query.detach(),
        key.detach(),
        attention_scale,
        loss_coeff,
        False,
        indexer.pg_collection,
    )
    reference_grads = torch.autograd.grad(
        reference_loss, (indexer.linear_q.weight, indexer.linear_k.weight)
    )

    dense_loss = dsa_dense_indexer_loss(
        query.detach(),
        key.detach(),
        hidden_states.detach(),
        indexer,
        attention_scale,
        loss_coeff,
        False,
        key_chunk_size=4,
        use_triton=False,
    )
    dense_grads = torch.autograd.grad(
        dense_loss,
        (indexer.linear_q.weight, indexer.linear_k.weight, key, hidden_states),
        allow_unused=True,
    )

    torch.testing.assert_close(dense_loss, reference_loss)
    torch.testing.assert_close(dense_grads[0], reference_grads[0], atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(dense_grads[1], reference_grads[1], atol=3e-6, rtol=3e-5)
    assert dense_grads[2] is None
    assert dense_grads[3] is None


def test_simplified_learned_k_sparse_min_memory_matches_reference():
    torch.manual_seed(987)
    seqlen, batch_size, hidden_size = 8, 2, 12
    num_query_heads, attention_dim, index_dim, topk = 4, 3, 5, 4
    attention_scale = attention_dim**-0.5
    loss_coeff = 0.3
    query = torch.randn(seqlen, batch_size, num_query_heads, attention_dim, requires_grad=True)
    key = torch.randn(seqlen, batch_size, 1, attention_dim, requires_grad=True)
    value = torch.randn(seqlen, batch_size, 1, attention_dim, requires_grad=True)
    hidden_states = torch.randn(seqlen, batch_size, hidden_size, requires_grad=True)
    indexer = _simplified_test_indexer(hidden_size, index_dim, topk)

    q_index = indexer.linear_q(hidden_states.detach()).reshape(seqlen, batch_size, 1, index_dim)
    k_index = indexer.linear_k(hidden_states.detach()).reshape(seqlen, batch_size, 1, index_dim)
    index_scores = _simplified_index_scores(q_index, k_index, indexer.softmax_scale)
    index_scores = index_scores + _causal_mask(seqlen, query.device)
    topk_indices = index_scores.topk(topk, dim=-1).indices.sort(dim=-1).values
    reference_output = unfused_grouped_dsa_fn(query, key, value, topk_indices, attention_scale)
    reference_loss = compute_gqa_dsa_indexer_loss(
        index_scores,
        topk_indices,
        query.detach(),
        key.detach(),
        attention_scale,
        loss_coeff,
        True,
        indexer.pg_collection,
    )
    reference_grads = torch.autograd.grad(
        reference_output.float().sum() + reference_loss,
        (query, key, value, indexer.linear_q.weight, indexer.linear_k.weight),
    )

    min_query = query.detach().clone().requires_grad_(True)
    min_key = key.detach().clone().requires_grad_(True)
    min_value = value.detach().clone().requires_grad_(True)
    min_output, min_loss = dsa_min_memory_gqa(
        min_query,
        min_key,
        min_value,
        hidden_states,
        indexer,
        attention_scale,
        loss_coeff,
        False,
        key_chunk_size=seqlen,
        use_triton=False,
    )
    min_grads = torch.autograd.grad(
        min_output.float().sum() + min_loss,
        (
            min_query,
            min_key,
            min_value,
            indexer.linear_q.weight,
            indexer.linear_k.weight,
            hidden_states,
        ),
        allow_unused=True,
    )

    torch.testing.assert_close(min_output, reference_output)
    torch.testing.assert_close(min_loss, reference_loss)
    for actual, expected in zip(min_grads[:5], reference_grads):
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=5e-5)
    assert min_grads[5] is None

    cached_query = query.detach().clone().requires_grad_(True)
    cached_key = key.detach().clone().requires_grad_(True)
    cached_value = value.detach().clone().requires_grad_(True)
    cached_output, cached_loss = dsa_min_memory_gqa(
        cached_query,
        cached_key,
        cached_value,
        hidden_states,
        indexer,
        attention_scale,
        loss_coeff,
        False,
        key_chunk_size=seqlen,
        cache_routing=True,
        cache_indexer_k=True,
        cache_selected_scores=True,
        use_triton=False,
    )
    cached_grads = torch.autograd.grad(
        cached_output.float().sum() + cached_loss,
        (
            cached_query,
            cached_key,
            cached_value,
            indexer.linear_q.weight,
            indexer.linear_k.weight,
            hidden_states,
        ),
        allow_unused=True,
    )
    torch.testing.assert_close(cached_output, min_output)
    torch.testing.assert_close(cached_loss, min_loss)
    for actual, expected in zip(cached_grads[:5], min_grads[:5]):
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=5e-5)
    assert cached_grads[5] is None


def test_transformer_config_min_memory_accepts_sparse_loss_without_topk_only_flag():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        add_bias_linear=False,
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-triton",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )

    assert config.dsa_indexer_use_sparse_loss


def test_transformer_config_accepts_dense_warmup_min_memory_backend():
    for backend in ("min-memory-triton", "min-memory-torch"):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend=backend,
            dsa_fwd_use_dense_attn=True,
            dsa_indexer_loss_coeff=0.1,
        )

        assert config.dsa_fwd_use_dense_attn
        assert not config.dsa_indexer_use_sparse_loss


def test_transformer_config_dense_warmup_rejects_sparse_loss_and_caches():
    with pytest.raises(AssertionError, match="dsa_indexer_use_sparse_loss"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend="min-memory-triton",
            dsa_fwd_use_dense_attn=True,
            dsa_indexer_loss_coeff=0.1,
            dsa_indexer_use_sparse_loss=True,
        )


def test_transformer_config_dense_warmup_requires_min_memory_backend():
    with pytest.raises(AssertionError, match="dsa_fwd_use_dense_attn"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend="reference",
            dsa_fwd_use_dense_attn=True,
            dsa_indexer_loss_coeff=0.1,
        )


def test_transformer_config_dense_warmup_requires_positive_loss_coeff_and_dsa_variant():
    with pytest.raises(AssertionError, match="dsa_indexer_loss_coeff"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend="min-memory-triton",
            dsa_fwd_use_dense_attn=True,
            dsa_indexer_loss_coeff=0.0,
        )

    with pytest.raises(AssertionError, match="experimental_attention_variant='dsa'"):
        TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=4, dsa_fwd_use_dense_attn=True
        )


def test_min_memory_backend_supports_no_grad_validation_forward(monkeypatch):
    torch.manual_seed(123)

    calls = []
    indexer_input_norm = SimpleNamespace(
        normalization="RMSNorm",
        weight=torch.randn(8),
        bias=None,
        eps=1.0e-5,
        zero_centered_gamma=False,
    )

    def _fake_forward_only(**kwargs):
        calls.append(kwargs)
        query = kwargs["query"]
        value = kwargs["value"]
        return query.new_empty(query.size(0), query.size(1), query.size(2) * value.size(-1))

    monkeypatch.setattr(
        "megatron.core.transformer.experimental_attention_variant.dsa_gqa."
        "dsa_min_memory_gqa_forward_only",
        _fake_forward_only,
    )

    for backend in ("min-memory-torch", "min-memory-triton"):
        core = SimpleNamespace(
            config=SimpleNamespace(
                dsa_kernel_backend=backend,
                dsa_indexer_use_sparse_loss=True,
                dsa_indexer_rotate_activation=True,
                fp8=None,
                fp8_param=False,
                layernorm_zero_centered_gamma=False,
            ),
            indexer=object(),
            softmax_scale=4**-0.5,
            training=False,
            layer_number=1,
        )

        query = torch.randn(4, 2, 4, 4)
        key = torch.randn(4, 2, 2, 4)
        value = torch.randn(4, 2, 2, 4)
        hidden_states = torch.randn(4, 2, 8)

        with torch.no_grad():
            output = DSGQACoreAttention._forward_min_memory(
                core,
                query,
                key,
                value,
                None,
                hidden_states,
                indexer_input_norm=indexer_input_norm,
                attn_mask_type=AttnMaskType.causal,
            )

        assert output.shape == (4, 2, 16)
        assert not output.requires_grad

    assert [call["use_triton"] for call in calls] == [False, True]
    assert all(call["simplified_input_norm"] is indexer_input_norm for call in calls)


def test_dense_warmup_no_grad_validation_uses_dense_core_attention():
    torch.manual_seed(123)
    calls = []

    class _DenseCore:
        def __call__(self, query, key, value, attention_mask, **kwargs):
            calls.append((query, key, value, attention_mask, kwargs))
            return query.new_empty(query.size(0), query.size(1), query.size(2) * value.size(-1))

    core = SimpleNamespace(
        config=SimpleNamespace(
            dsa_kernel_backend="min-memory-triton",
            dsa_fwd_use_dense_attn=True,
            dsa_indexer_use_sparse_loss=False,
            dsa_indexer_rotate_activation=True,
            fp8=None,
            fp8_param=False,
            layernorm_zero_centered_gamma=False,
        ),
        dense_core_attention=_DenseCore(),
        indexer=object(),
        softmax_scale=4**-0.5,
        training=False,
        layer_number=1,
    )

    query = torch.randn(4, 2, 4, 4)
    key = torch.randn(4, 2, 2, 4)
    value = torch.randn(4, 2, 2, 4)
    attention_mask = torch.empty(1)
    hidden_states = torch.randn(4, 2, 8)

    with torch.no_grad():
        output = DSGQACoreAttention._forward_min_memory(
            core,
            query,
            key,
            value,
            attention_mask,
            hidden_states,
            attn_mask_type=AttnMaskType.causal,
        )

    assert output.shape == (4, 2, 16)
    assert len(calls) == 1
    assert calls[0][3] is attention_mask
    assert calls[0][4]["attn_mask_type"] == AttnMaskType.causal


def _routing_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        add_bias_linear=False,
        dsa_indexer_topk=4,
        dsa_kernel_backend="min-memory-triton",
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_dsa_routing_is_saved_by_default():
    assert _dsa_caches_routing(_routing_config())


def test_dsa_routing_is_recomputed_when_listed_in_recompute_modules():
    config = _routing_config(
        recompute_granularity="selective", recompute_modules=["dsa_simple_routing"]
    )
    assert not _dsa_caches_routing(config)


def test_dsa_routing_is_saved_when_other_modules_are_recomputed():
    config = _routing_config(recompute_granularity="selective", recompute_modules=["core_attn"])
    assert _dsa_caches_routing(config)


def test_dsa_indexer_k_and_selected_scores_are_saved_by_default():
    config = _routing_config()
    assert _dsa_caches_indexer_k(config)
    assert _dsa_caches_selected_scores(config)


def test_dsa_indexer_k_is_recomputed_when_listed_in_recompute_modules():
    config = _routing_config(recompute_granularity="selective", recompute_modules=["dsa_indexer_k"])
    assert not _dsa_caches_indexer_k(config)
    assert _dsa_caches_selected_scores(config)


def test_dsa_selected_scores_are_recomputed_when_listed_in_recompute_modules():
    config = _routing_config(
        recompute_granularity="selective", recompute_modules=["dsa_selected_scores"]
    )
    assert not _dsa_caches_selected_scores(config)
    assert _dsa_caches_indexer_k(config)


def test_dsa_selected_scores_are_unavailable_without_the_sparse_objective():
    config = _routing_config(dsa_indexer_use_sparse_loss=False)
    assert not _dsa_caches_selected_scores(config)
    assert _dsa_caches_indexer_k(config)


def test_dsa_routing_is_not_saved_for_dense_indexer_warmup():
    config = _routing_config(
        dsa_fwd_use_dense_attn=True, dsa_indexer_use_sparse_loss=False, dsa_indexer_loss_coeff=0.1
    )
    assert not _dsa_caches_routing(config)
    assert not _dsa_caches_indexer_k(config)
    assert not _dsa_caches_selected_scores(config)


def test_compute_gqa_dsa_indexer_loss_dense_and_sparse():
    torch.manual_seed(123)

    batch_size = 2
    seqlen = 8
    num_heads = 8
    num_query_groups = 2
    head_dim = 16
    topk = 4

    index_scores = _causal_index_scores(
        torch.randn(batch_size, seqlen, seqlen, dtype=torch.float32)
    )
    topk_indices = index_scores.topk(topk, dim=-1).indices
    query = torch.randn(seqlen, batch_size, num_heads, head_dim, dtype=torch.float32)
    key = torch.randn(seqlen, batch_size, num_query_groups, head_dim, dtype=torch.float32)
    pg_collection = _DummyPGCollection()

    dense_loss = compute_gqa_dsa_indexer_loss(
        index_scores=index_scores.clone(),
        topk_indices=topk_indices,
        query=query,
        key=key,
        softmax_scale=head_dim**-0.5,
        loss_coeff=0.7,
        sparse_loss=False,
        pg_collection=pg_collection,
    )
    sparse_loss = compute_gqa_dsa_indexer_loss(
        index_scores=index_scores.clone(),
        topk_indices=topk_indices,
        query=query,
        key=key,
        softmax_scale=head_dim**-0.5,
        loss_coeff=0.7,
        sparse_loss=True,
        pg_collection=pg_collection,
    )

    assert dense_loss.ndim == 0
    assert sparse_loss.ndim == 0
    assert torch.isfinite(dense_loss)
    assert torch.isfinite(sparse_loss)


def test_unfused_grouped_dsa_fn_output_shape():
    torch.manual_seed(123)

    seqlen = 6
    batch_size = 2
    num_heads = 8
    num_query_groups = 2
    head_dim = 16
    topk = 3

    query = torch.randn(seqlen, batch_size, num_heads, head_dim, dtype=torch.float32)
    key = torch.randn(seqlen, batch_size, num_query_groups, head_dim, dtype=torch.float32)
    value = torch.randn(seqlen, batch_size, num_query_groups, head_dim, dtype=torch.float32)
    topk_indices = _random_topk_indices(batch_size, seqlen, topk)

    output = unfused_grouped_dsa_fn(
        query=query, key=key, value=value, topk_indices=topk_indices, softmax_scale=head_dim**-0.5
    )

    assert output.shape == (seqlen, batch_size, num_heads * head_dim)
    assert output.dtype == query.dtype


def test_fused_qk_topk_naive_caps_topk_by_key_length():
    torch.manual_seed(123)

    q = torch.randn(2, 1, 4, 8, dtype=torch.float32)
    k = torch.randn(5, 1, 8, dtype=torch.float32)
    weights = torch.randn(2, 1, 4, dtype=torch.float32)

    _, topk_indices = fused_qk_topk_naive(q=q, k=k, weights=weights, index_topk=4)

    assert topk_indices.shape == (1, 2, 4)
    assert torch.all((topk_indices >= 0) & (topk_indices < 5))


def test_transformer_config_accepts_min_memory_sparse_forward_dense_loss():
    for backend in ("min-memory-triton", "min-memory-torch"):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=8,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            add_bias_linear=False,
            dsa_indexer_topk=4,
            dsa_kernel_backend=backend,
            dsa_indexer_loss_coeff=0.1,
        )

        assert not config.dsa_fwd_use_dense_attn
        assert not config.dsa_indexer_use_sparse_loss


class _PlainIndexerLinear(torch.nn.Linear):
    """Single-rank stand-in for the TE linear that the DSA-GQA layer spec builds."""

    def __init__(self, input_size, output_size, *, bias=False, **_kwargs):
        super().__init__(input_size, output_size, bias=bias)

    def forward(self, hidden_states):
        return super().forward(hidden_states), None


def _dsa_gqa_core_attention(indexer_loss_coeff, layer_number):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        add_bias_linear=False,
        dsa_indexer_topk=4,
        dsa_kernel_backend="reference",
        dsa_indexer_loss_coeff=indexer_loss_coeff,
    )
    # The indexer reads its RoPE settings as dynamic attributes that megatron/training copies from
    # args, so a config built directly has to provide them.
    config.rotary_percent = 0.0
    linear = ModuleSpec(module=_PlainIndexerLinear)
    indexer = ModuleSpec(
        module=SimplifiedDSGQAIndexer,
        submodules=SimplifiedDSGQAIndexerSubmodules(linear_q=linear, linear_k=linear),
    )
    return DSGQACoreAttention(
        config,
        DSGQAAttentionSubmodules(indexer=indexer),
        layer_number=layer_number,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        pg_collection=SimpleNamespace(tp=_DummyTPGroup(), cp=None),
    )


@pytest.mark.parametrize("kpool", [1, 4])
def test_dsa_gqa_core_attention_rejects_kpool(kpool):
    """The simplified indexer has no pool compression, so a KPool config must not reach it.

    TransformerConfig rejects simplified + KPool; this covers a config whose dsa_indexer_kpool
    changed after construction, which skips that validation.
    """
    config = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=8,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        add_bias_linear=False,
        dsa_indexer_topk=4,
        dsa_kernel_backend="reference",
    )
    config.rotary_percent = 0.0
    config.dsa_indexer_kpool = kpool
    linear = ModuleSpec(module=_PlainIndexerLinear)
    indexer = ModuleSpec(
        module=SimplifiedDSGQAIndexer,
        submodules=SimplifiedDSGQAIndexerSubmodules(linear_q=linear, linear_k=linear),
    )

    def build():
        return DSGQACoreAttention(
            config,
            DSGQAAttentionSubmodules(indexer=indexer),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            pg_collection=SimpleNamespace(tp=_DummyTPGroup(), cp=None),
        )

    if kpool > 1:
        with pytest.raises(ValueError, match="does not support KPool"):
            build()
    else:
        assert isinstance(build(), DSGQACoreAttention)


def _run_dsa_gqa_training_forward(core):
    seqlen, batch_size = 8, 2
    query = torch.randn(seqlen, batch_size, 4, 8, device="cuda")
    key = torch.randn(seqlen, batch_size, 1, 8, device="cuda")
    value = torch.randn(seqlen, batch_size, 1, 8, device="cuda")
    hidden_states = torch.randn(seqlen, batch_size, 32, device="cuda")
    core.train()
    with torch.enable_grad():
        return core(query, key, value, None, hidden_states, attn_mask_type=AttnMaskType.causal)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for DSA metric storage.")
def test_dsa_gqa_core_attention_writes_into_fixed_capacity_metric_tracker(monkeypatch):
    """Training fixes the metric capacity from discovered writers before the first GQA forward."""
    helper = DSAIndexerLossLoggingHelper
    helper.tracker.clear()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    torch.manual_seed(123)

    try:
        core = _dsa_gqa_core_attention(indexer_loss_coeff=0.1, layer_number=2).cuda()

        assert get_dsa_metric_tracker_size(core) == 2
        assert initialize_dsa_metric_tracker(core, SimpleNamespace(pp=object())) == 2

        output = _run_dsa_gqa_training_forward(core)

        assert output.shape == (8, 2, 32)
        values = helper.tracker["values"]
        assert values.shape == (2,)
        assert values[0].item() == 0.0
        assert values[1].item() != 0.0
        torch.testing.assert_close(helper.tracker["raw_values"][1], values[1] / 0.1)
    finally:
        helper.tracker.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for DSA metric storage.")
def test_dsa_gqa_core_attention_without_indexer_loss_keeps_zero_metric_capacity(monkeypatch):
    """A DSA-GQA layer with no indexer loss is not a metric writer and leaves no metric."""
    helper = DSAIndexerLossLoggingHelper
    helper.tracker.clear()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    torch.manual_seed(123)

    try:
        core = _dsa_gqa_core_attention(indexer_loss_coeff=0.0, layer_number=2).cuda()

        assert get_dsa_metric_tracker_size(core) == 0
        assert initialize_dsa_metric_tracker(core, SimpleNamespace(pp=object())) == 0

        output = _run_dsa_gqa_training_forward(core)

        assert output.shape == (8, 2, 32)
        assert helper.tracker["agreed_size"] == 0
        assert "values" not in helper.tracker
    finally:
        helper.tracker.clear()


def _dynamic_packed_seq_params(inference_context: DynamicInferenceContext) -> PackedSeqParams:
    request_count = inference_context.get_active_request_count()
    cu_seqlens_q, max_seqlen_q = inference_context.cu_query_lengths()
    cu_seqlens_kv, _, max_seqlen_kv = inference_context.cu_kv_lengths()
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens_q[: request_count + 1],
        cu_seqlens_kv=cu_seqlens_kv[: request_count + 1],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        total_tokens=inference_context.active_token_count,
    )


class TestDSGQADynamicInference:
    @pytest.fixture(scope="function", autouse=True)
    def setup_method(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("rope_variant", ["plain", "interleaved", "scaled", "yarn"])
    @pytest.mark.parametrize("rotary_percent", [0.5, 1.0])
    @pytest.mark.parametrize("capture_active", [0, 3])
    def test_indexer_rope_graph_replay(self, rope_variant, rotary_percent, capture_active):
        from megatron.core.extensions.transformer_engine import TELinear
        from megatron.core.models.common.embeddings import apply_rotary_pos_emb
        from megatron.core.transformer.spec_utils import ModuleSpec

        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=2,
            num_query_groups=1,
            kv_channels=64,
            params_dtype=torch.bfloat16,
            bf16=True,
            add_bias_linear=False,
            apply_rope_fusion=False,
            rotary_interleaved=rope_variant == "interleaved",
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            dsa_indexer_head_dim=64,
            dsa_indexer_topk=4,
            dsa_indexer_loss_coeff=0.1,
        )
        config.rope_type = "yarn" if rope_variant == "yarn" else "rope"
        config.rotary_percent = rotary_percent
        config.rotary_base = 10000.0
        config.rotary_seq_len_interpolation_factor = 2.0 if rope_variant == "scaled" else None
        config.use_rope_scaling = rope_variant == "scaled"
        config.rope_scaling_factor = 4.0
        config.rotary_scaling_factor = 8.0
        config.original_max_position_embeddings = 4096
        config.beta_fast = 32.0
        config.beta_slow = 1.0
        config.mscale = 1.0
        config.mscale_all_dim = 0.0
        indexer = SimplifiedDSGQAIndexer(
            config,
            SimplifiedDSGQAIndexerSubmodules(
                linear_q=ModuleSpec(module=TELinear), linear_k=ModuleSpec(module=TELinear)
            ),
        ).eval()
        context = DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=262144,
                max_requests=8,
                max_tokens=1024,
                block_size_tokens=256,
                buffer_size_gb=0.01,
                unified_memory_level=0,
                num_cuda_graphs=None,
                use_flashinfer_fused_rope=False,
            ),
        )
        hidden = torch.randn(8, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)

        def update_metadata(count, offset):
            context.active_token_count = count
            context.token_to_block_idx[:8] = context.kv_block_allocator.dummy_block_idx
            context.token_to_block_idx[:count] = 0
            context.token_to_pos_ids[:8] = 0
            context.token_to_position_in_request[:8] = 0
            positions = torch.arange(count) % 3 + offset
            context.token_to_position_in_request[:count] = positions
            context.token_to_pos_ids[:count] = positions + (7 if offset else 0)

            # This indexer-only test needs positions and padding, not attention metadata.
            gpu_view = context.gpu_view
            gpu_view.token_to_block_idx[:8].copy_(context.token_to_block_idx[:8])
            gpu_view.token_to_pos_ids[:8].copy_(context.token_to_pos_ids[:8])
            gpu_view.token_to_position_in_request[:8].copy_(
                context.token_to_position_in_request[:8]
            )

        update_metadata(capture_active, 0)
        with torch.no_grad():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    indexer.forward_qk_dynamic(hidden, True, context)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = indexer.forward_qk_dynamic(hidden, True, context)

            for count, offset in ((3, 0), (8, 0), (2, 4096), (0, 8192), (5, 200000)):
                update_metadata(count, offset)
                hidden.normal_()
                graph.replay()
                eager = indexer.forward_qk_dynamic(hidden, True, context)
                projected = indexer.forward_qk(hidden, use_rope=False)
                table = indexer.rotary_pos_emb(max(offset + 10, 3), packed_seq=False)
                frequencies, mscale = table if config.rope_type == "yarn" else (table, 1.0)
                positions = (context.token_to_pos_ids, context.token_to_position_in_request)
                for actual, dynamic, raw, position in zip(captured, eager, projected, positions):
                    torch.testing.assert_close(actual, dynamic, atol=0, rtol=0)
                    expected = torch.zeros_like(raw)
                    if count:
                        nope, pe = torch.split(
                            raw[:count],
                            [
                                indexer.index_head_dim - indexer.index_rotary_dim,
                                indexer.index_rotary_dim,
                            ],
                            dim=-1,
                        )
                        rotated = apply_rotary_pos_emb(
                            pe,
                            frequencies[position[:count].to(device="cuda")],
                            config=config,
                            cp_group=indexer.pg_collection.cp,
                            mscale=mscale,
                        )
                        expected[:count] = torch.cat((nope, rotated), dim=-1)
                    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)

    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("fused", [False, True])
    def test_dynamic_query_rope_uses_token_positions_with_padding(self, packed, fused):
        config = TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=2, apply_rope_fusion=fused
        )
        device = torch.device("cuda", torch.cuda.current_device())
        query = torch.randn(8, 1, 2, 64, device=device, dtype=torch.bfloat16)
        # Two decodes followed by a three-token prefill and three padding tokens.
        positions = torch.tensor([13, 9, 0, 1, 2, 0, 0, 0], device=device)
        cu_lengths = torch.tensor([0, 1, 2, 5], device=device, dtype=torch.int32)
        cp_group = parallel_state.get_context_parallel_group()
        rope = RotaryEmbedding(64, rotary_percent=1.0, cp_group=cp_group)
        frequencies = rope(16)
        selected = frequencies[positions]
        first, second = query.float().chunk(2, dim=-1)
        expected = (
            query.float() * selected.cos() + torch.cat((-second, first), dim=-1) * selected.sin()
        ).to(torch.bfloat16)
        context = SimpleNamespace(
            padded_active_token_count=8, gpu_view=SimpleNamespace(token_to_pos_ids=positions)
        )
        actual = DynamicInferenceContext.apply_rotary_emb_query(
            context,
            query.squeeze(1) if packed else query,
            frequencies,
            config,
            cu_lengths if packed else None,
            cp_group,
        )
        torch.testing.assert_close(
            actual, expected.squeeze(1) if packed else expected, atol=2e-2, rtol=2e-2
        )

    @pytest.mark.parametrize("backend", ["reference", "min-memory-triton"])
    @pytest.mark.parametrize("head_dim", [128, 256])
    # FlashInfer's DSA kernels need SM100/SM103, so the GB200 lane runs the flashinfer cases.
    @pytest.mark.parametrize(
        "dsa_backend", ["triton", pytest.param("flashinfer", marks=pytest.mark.launch_on_gb200)]
    )
    def test_decode_logprobs_match_training(self, monkeypatch, backend, head_dim, dsa_backend):
        """The same weights and token histories give close full-vocabulary logprobs."""
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            pytest.skip("Native DSA decode requires Blackwell")
        pytest.importorskip("cutlass.cute")
        from megatron.core.transformer.experimental_attention_variant import (
            dsa_gqa_flashinfer,
            dsa_gqa_inference,
        )

        if dsa_backend == "flashinfer" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA:
            pytest.skip("FlashInfer's DSA kernels are not installed")
        torch.manual_seed(53)
        vocab_size, decode_steps = 1024, 8
        prompt_lengths = (31, 63, 513)
        config = TransformerConfig(
            num_layers=4,
            hidden_size=512,
            ffn_hidden_size=1024,
            num_attention_heads=4,
            num_query_groups=1,
            kv_channels=head_dim,
            params_dtype=torch.bfloat16,
            bf16=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            is_hybrid_model=True,
            experimental_attention_variant="dsa",
            dsa_indexer_mode="simplified",
            dsa_kernel_backend=backend,
            dsa_indexer_n_heads=1,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=512,
            dsa_indexer_loss_coeff=0.1,
        )
        # Match the model-wide settings passed to the indexer by argument_utils.
        config.rope_type = "rope"
        rotary_base, rotary_percent = 10000, 1.0
        config.rotary_base = rotary_base
        config.rotary_percent = rotary_percent
        model = HybridModel(
            config=config,
            hybrid_stack_spec=dsa_stack_spec,
            vocab_size=vocab_size,
            max_sequence_length=640,
            hybrid_layer_pattern="*-*-",
            position_embedding_type="rope",
            rotary_base=rotary_base,
            rotary_percent=rotary_percent,
            parallel_output=False,
        ).cuda()
        tokens = [
            torch.randint(vocab_size, (length + decode_steps + 1,), device="cuda")
            for length in prompt_lengths
        ]

        # Exercise the actual training branch: gradients enabled, dropout disabled,
        # indexer loss enabled, and no inference context. Causal attention lets one
        # teacher-forced forward supply references for every later decode step.
        model.train()
        training_logprobs = []
        with torch.enable_grad():
            for sequence in tokens:
                inputs = sequence[:-1].unsqueeze(0)
                logits = model(
                    input_ids=inputs,
                    position_ids=torch.arange(inputs.size(1), device="cuda").unsqueeze(0),
                    attention_mask=None,
                    runtime_gather_output=True,
                )
                assert logits.requires_grad
                training_logprobs.append(logits.detach().float().log_softmax(-1)[0])
                del logits

        context = DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=640,
                max_requests=3,
                max_tokens=1024,
                block_size_tokens=256,
                buffer_size_gb=0.05,
                unified_memory_level=0,
                num_cuda_graphs=None,
                materialize_only_last_token_logits=True,
                use_flashinfer_fused_rope=False,
                dsa_backend=dsa_backend,
            ),
        )
        for request_id, length in enumerate(prompt_lengths):
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=tokens[request_id][:length].cpu(),
                    sampling_params=SamplingParams(num_tokens_to_generate=decode_steps + 1),
                )
            )

        decode_calls = []
        if dsa_backend == "flashinfer":
            decode_target, decode_name = dsa_gqa_flashinfer, "flashinfer_sparse_attention"
        else:
            decode_target, decode_name = dsa_gqa_inference, "dsa_gqa_decode"
        original_decode = getattr(decode_target, decode_name)

        def capture_decode(*args, **kwargs):
            decode_calls.append(1)
            return original_decode(*args, **kwargs)

        monkeypatch.setattr(decode_target, decode_name, capture_decode)
        model.eval()
        errors = []
        with torch.inference_mode(), InferenceMode.active():
            for step in range(decode_steps + 1):
                context.initialize_attention_state()
                input_ids, position_ids = context.current_input_and_position_ids()
                # Allocating a new KV page can reorder active requests. Align both
                # references and teacher-forced tokens with the current request IDs.
                assert context.paused_request_count == 0
                request_ids = context.request_ids[: context.total_request_count].tolist()
                if step:
                    expected_positions = torch.tensor(
                        [prompt_lengths[request_id] - 1 + step for request_id in request_ids],
                        device="cuda",
                    )
                    expected_inputs = torch.stack(
                        [
                            tokens[request_id][prompt_lengths[request_id] - 1 + step]
                            for request_id in request_ids
                        ]
                    )
                    torch.testing.assert_close(position_ids[0], expected_positions)
                    torch.testing.assert_close(input_ids[0], expected_inputs)
                logits = model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=None,
                    inference_context=context,
                    runtime_gather_output=True,
                )
                assert logits.shape == (1, len(prompt_lengths), vocab_size)
                actual = logits[0].float().log_softmax(-1)
                expected = torch.stack(
                    [
                        training_logprobs[request_id][prompt_lengths[request_id] - 1 + step]
                        for request_id in request_ids
                    ]
                )
                # The fused native backend has a different BF16 softmax rounding
                # order. Its uniform 0.02-nat budget permits about 2% probability
                # error; retain a separate aggregate mean-error budget.
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=0,
                    atol=2e-2,
                    msg=lambda message: f"Step {step}, request IDs {request_ids}:\n{message}",
                )
                delta = (actual - expected).abs()
                errors.append(delta)
                if step < decode_steps:
                    # Feed the training tokens, so sampling cannot change the histories.
                    targets = torch.stack(
                        [
                            tokens[request_id][prompt_lengths[request_id] + step]
                            for request_id in request_ids
                        ]
                    )
                    context.update_requests(
                        active_requests_mask=torch.ones(len(tokens), dtype=torch.int32),
                        new_tokens=targets.cpu(),
                    )

        # Both backends run once per attention layer and step; the native graph path also
        # launches empty decode rows during prefill.
        expected_calls = 2 * (decode_steps + 1)
        assert len(decode_calls) == expected_calls
        # Keep the aggregate error budget in addition to the elementwise checks above.
        all_errors = torch.stack(errors)
        mean_abs_error = all_errors.mean().item()
        logging.getLogger(__name__).info(
            "Model logprob parity: max_abs=%s mean_abs=%s", all_errors.max().item(), mean_abs_error
        )
        assert mean_abs_error <= 2.5e-3, f"Mean logprob error: {mean_abs_error} nats"
