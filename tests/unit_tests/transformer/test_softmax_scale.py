# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""
Tests for softmax_scale config propagation.

Verifies that TransformerConfig.softmax_scale is properly considered in every code path that
consumes a softmax scale:
- MLASelfAttention.__init__ (mscale^2 * config.softmax_scale),
- Attention.__init__ for YaRN with RoPE fusion (concentration factor^2 * the base scale),
- Attention.get_softmax_scale resolution order,
- Attention.flash_decode (FA2 kvcache),
- Attention.flash_decode_and_prefill for all kernel backends (prefill: FA2/FA3/FA4 varlen, decode:
  FA2/FA3 kvcache, FA4 varlen, FlashMLA).

FlashAttention kernels are mocked so the tests do not require any specific FA generation to be
installed and stay small-scale.
"""

import contextlib
import dataclasses
import math
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version as PkgVersion

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings import _yarn_get_mscale, rope_utils
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import (
    HAVE_FUSED_QKV_ROPE,
    CrossAttention,
    CrossAttentionSubmodules,
    SelfAttention,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import (
    Utils,
    clear_nvte_env_vars,
    nan_filled_uninitialized_memory,
)

pytestmark = pytest.mark.single_rank

_ATTN_MODULE = 'megatron.core.transformer.attention'
_TE_MODULE = "megatron.core.extensions.transformer_engine"


def _get_mla_submodules():
    submodules = get_gpt_layer_with_transformer_engine_submodules(
        multi_latent_attention=True
    ).self_attention.submodules
    assert isinstance(submodules, MLASelfAttentionSubmodules)
    return submodules


def _make_self_attention(softmax_scale=None):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=True,
        softmax_scale=softmax_scale,
    )
    submodules = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
    attn = SelfAttention(config, submodules, layer_number=1)
    attn.eval()
    attn.cuda()
    return attn


def _make_mla(softmax_scale=None, rotary_scaling_factor=40.0, mscale_all_dim=0.0):
    config = MLATransformerConfig(
        num_layers=2,
        hidden_size=12,
        num_attention_heads=4,
        use_cpu_initialization=True,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_head_dim=128,
        v_head_dim=128,
        qk_pos_emb_head_dim=64,
        rope_type='yarn',
        rotary_base=10000,
        original_max_position_embeddings=32,
        softmax_scale=softmax_scale,
        rotary_scaling_factor=rotary_scaling_factor,
        mscale_all_dim=mscale_all_dim,
    )
    attention = MLASelfAttention(
        config, _get_mla_submodules(), layer_number=1, attn_mask_type=AttnMaskType.causal
    )
    attention.eval()
    return config, attention


def _prefill_inputs(num_heads, head_dim):
    """Inputs for flash_decode_and_prefill with two 1-token prefills."""
    device, dtype = 'cuda', torch.float16
    return dict(
        # q: [total_tokens, 1, num_heads, head_dim] — squeezed to [total, heads, head_dim]
        q=torch.randn(2, 1, num_heads, head_dim, device=device, dtype=dtype),
        k=torch.randn(2, num_heads, head_dim, device=device, dtype=dtype),
        v=torch.randn(2, num_heads, head_dim, device=device, dtype=dtype),
        cu_seqlens_q=torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
        seqlens_k=torch.tensor([1, 1], device=device, dtype=torch.int32),
        block_table=torch.zeros(2, 1, device=device, dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=1,
    )


def _decode_inputs(num_heads, head_dim, num_requests=2, cache_len=8):
    """Inputs for flash_decode_and_prefill with `num_requests` 1-token decodes."""
    device, dtype = 'cuda', torch.float16
    return dict(
        # q: [num_requests * tokens_per_request, 1, num_heads, head_dim]
        q=torch.randn(num_requests, 1, num_heads, head_dim, device=device, dtype=dtype),
        k=torch.randn(num_requests, cache_len, num_heads, head_dim, device=device, dtype=dtype),
        v=torch.randn(num_requests, cache_len, num_heads, head_dim, device=device, dtype=dtype),
        cu_seqlens_q=torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, cache_len, 2 * cache_len], device=device, dtype=torch.int32),
        seqlens_k=torch.full((num_requests,), cache_len, device=device, dtype=torch.int32),
        block_table=torch.zeros(num_requests, 1, device=device, dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=cache_len,
    )


def _capture_factory(captured, output, with_lse=False):
    """Return a fake flash-attention kernel that records `softmax_scale`.

    Returns `output` (plus a `None` lse element if `with_lse`), matching the `(out, lse)` tuple
    expected by the FA4/FlashMLA call sites.
    """

    def fake_kernel(*args, **kwargs):
        captured['softmax_scale'] = kwargs.get('softmax_scale')
        return (output, None) if with_lse else output

    return fake_kernel


class _GpuTestFixtureBase:
    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self):
        if not torch.cuda.is_available():
            pytest.skip("GPU required")
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()


class TestAttentionSoftmaxScale(_GpuTestFixtureBase):
    """Tests that the FA2 prefill path of flash_decode_and_prefill respects softmax_scale."""

    def _call_and_capture_softmax_scale(self, attn):
        """Call flash_decode_and_prefill in prefill mode, capture softmax_scale from FA2."""
        head_dim = attn.config.kv_channels
        num_heads = attn.config.num_attention_heads
        inputs = _prefill_inputs(num_heads, head_dim)
        captured = {}

        fake_fa_varlen = _capture_factory(
            captured, torch.randn(2, num_heads, head_dim, device='cuda', dtype=torch.float16)
        )

        with (
            patch(f'{_ATTN_MODULE}.HAVE_FA4', False),
            patch(f'{_ATTN_MODULE}.HAVE_FA3', False),
            patch(f'{_ATTN_MODULE}.flash_attn_varlen_func', fake_fa_varlen),
        ):
            attn.batch_invariant_mode = False
            attn.flash_decode_and_prefill(**inputs, is_decode_only=False)

        return captured['softmax_scale']

    def test_config_softmax_scale_used(self):
        """When config.softmax_scale is set, flash_decode_and_prefill should use it."""
        attn = _make_self_attention(softmax_scale=0.042)
        assert not hasattr(attn, 'softmax_scale')
        scale = self._call_and_capture_softmax_scale(attn)
        assert scale == 0.042

    def test_default_softmax_scale(self):
        """When config.softmax_scale is None and no instance attr, use 1/sqrt(head_dim)."""
        attn = _make_self_attention(softmax_scale=None)
        assert not hasattr(attn, 'softmax_scale')
        scale = self._call_and_capture_softmax_scale(attn)
        head_dim = attn.config.kv_channels
        assert scale == pytest.approx(head_dim**-0.5)

    def test_instance_attr_takes_precedence(self):
        """When self.softmax_scale is set, it takes precedence over config.softmax_scale."""
        attn = _make_self_attention(softmax_scale=0.042)
        attn.softmax_scale = 0.123
        scale = self._call_and_capture_softmax_scale(attn)
        assert scale == 0.123


class TestPrefillKernelsSoftmaxScale(_GpuTestFixtureBase):
    """Tests that the FA3/FA4 prefill paths of flash_decode_and_prefill respect config.softmax_scale
    (the kernels are mocked, no FA3/FA4 install needed).
    """

    def test_prefill_fa4_uses_config_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=0.042)
        head_dim = attn.config.kv_channels
        num_heads = attn.config.num_attention_heads
        captured = {}

        fake_fa4 = _capture_factory(
            captured,
            torch.randn(2, num_heads, head_dim, device='cuda', dtype=torch.float16),
            with_lse=True,
        )

        with (
            patch(f'{_ATTN_MODULE}.HAVE_FA4', True),
            patch(f'{_ATTN_MODULE}.flash_attn4_varlen_func', fake_fa4),
        ):
            attn.flash_decode_and_prefill(
                **_prefill_inputs(num_heads, head_dim), is_decode_only=False
            )

        assert captured['softmax_scale'] == 0.042

    def test_prefill_fa3_uses_config_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=0.042)
        head_dim = attn.config.kv_channels
        num_heads = attn.config.num_attention_heads
        captured = {}

        # The FA3 wrapper filters kwargs by the kernel function's signature,
        # so the fake has to declare `softmax_scale` as a named parameter.
        def fake_fa3_forward(softmax_scale=None, **kwargs):
            captured['softmax_scale'] = softmax_scale
            return torch.randn(2, num_heads, head_dim, device='cuda', dtype=torch.float16)

        with (
            patch(f'{_ATTN_MODULE}.HAVE_FA4', False),
            patch(f'{_ATTN_MODULE}.HAVE_FA3', True),
            patch(f'{_ATTN_MODULE}._flash_attn_forward', fake_fa3_forward, create=True),
        ):
            attn.flash_decode_and_prefill(
                **_prefill_inputs(num_heads, head_dim), is_decode_only=False
            )

        assert captured['softmax_scale'] == 0.042


class TestDecodeKernelsSoftmaxScale(_GpuTestFixtureBase):
    """Tests that the decode paths of flash_decode_and_prefill respect softmax_scale."""

    def _run_decode(self, attn, patches, with_lse=False):
        head_dim = attn.config.kv_channels
        num_heads = attn.config.num_attention_heads
        captured = {}
        output = torch.randn(2, 1, num_heads, head_dim, device='cuda', dtype=torch.float16)
        fake_kernel = _capture_factory(captured, output, with_lse=with_lse)
        with contextlib.ExitStack() as stack:
            for p in patches(fake_kernel):
                stack.enter_context(p)
            attn.flash_decode_and_prefill(
                **_decode_inputs(num_heads, head_dim), is_decode_only=True
            )
        return captured['softmax_scale']

    def test_decode_fa2_uses_config_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=0.042)

        def patches(fake_kernel):
            return (
                patch(f'{_ATTN_MODULE}.HAVE_FA4', False),
                patch(f'{_ATTN_MODULE}.HAVE_FA3', False),
                patch(f'{_ATTN_MODULE}.flash_attn_with_kvcache', fake_kernel),
            )

        assert self._run_decode(attn, patches) == 0.042

    def test_decode_fa2_default_softmax_scale(self):
        """When config.softmax_scale is None, decode uses 1/sqrt(head_dim)."""
        attn = _make_self_attention(softmax_scale=None)

        def patches(fake_kernel):
            return (
                patch(f'{_ATTN_MODULE}.HAVE_FA4', False),
                patch(f'{_ATTN_MODULE}.HAVE_FA3', False),
                patch(f'{_ATTN_MODULE}.flash_attn_with_kvcache', fake_kernel),
            )

        head_dim = attn.config.kv_channels
        assert self._run_decode(attn, patches) == pytest.approx(head_dim**-0.5)

    def test_decode_fa3_uses_config_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=0.042)

        def patches(fake_kernel):
            return (
                patch(f'{_ATTN_MODULE}.HAVE_FA4', False),
                patch(f'{_ATTN_MODULE}.HAVE_FA3', True),
                patch(f'{_ATTN_MODULE}.flash_attn3_with_kvcache', fake_kernel, create=True),
            )

        assert self._run_decode(attn, patches) == 0.042

    def test_decode_fa4_uses_config_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=0.042)

        def patches(fake_kernel):
            return (
                patch(f'{_ATTN_MODULE}.HAVE_FA4', True),
                patch(f'{_ATTN_MODULE}.flash_attn4_varlen_func', fake_kernel),
            )

        assert self._run_decode(attn, patches, with_lse=True) == 0.042


class TestMLADecodeSoftmaxScale(_GpuTestFixtureBase):
    """Tests that the FlashMLA decode path uses the MLA softmax_scale."""

    def _run_mla_decode(self, config, attention):
        head_dim = config.kv_lora_rank
        num_heads = config.num_attention_heads
        captured = {}

        def fake_get_mla_metadata(*args, **kwargs):
            return torch.zeros(1, device='cuda', dtype=torch.int32), 1

        def fake_flash_mla(*args, **kwargs):
            captured['softmax_scale'] = kwargs.get('softmax_scale')
            return (
                torch.randn(2, 1, num_heads, head_dim, device='cuda', dtype=torch.float16),
                None,
            )

        with (
            patch(f'{_ATTN_MODULE}.get_mla_metadata', fake_get_mla_metadata),
            patch(f'{_ATTN_MODULE}.flash_mla_with_kvcache', fake_flash_mla),
        ):
            attention.flash_decode_and_prefill(
                **_decode_inputs(num_heads, head_dim), is_decode_only=True
            )
        return captured['softmax_scale']

    def test_decode_flash_mla_uses_mla_softmax_scale(self):
        """FlashMLA decode receives mscale^2 * config.softmax_scale (via self.softmax_scale)."""
        config, attention = _make_mla(softmax_scale=0.042)
        scale = self._run_mla_decode(config, attention)
        mscale = _yarn_get_mscale(config.rotary_scaling_factor, config.mscale_all_dim)
        assert scale == pytest.approx(mscale * mscale * 0.042)
        assert scale == pytest.approx(attention.softmax_scale)

    def test_decode_flash_mla_asserts_on_missing_softmax_scale(self):
        """The decode guard asserts when an MLA layer's softmax_scale is None."""
        config, attention = _make_mla(softmax_scale=0.042)
        attention.softmax_scale = None
        with pytest.raises(AssertionError):
            self._run_mla_decode(config, attention)


class TestFlashDecodeSoftmaxScale(_GpuTestFixtureBase):
    """Tests that Attention.flash_decode (FA2 kvcache) respects softmax_scale."""

    def _call_and_capture_softmax_scale(self, attn):
        head_dim = attn.config.kv_channels
        num_heads = attn.config.num_attention_heads
        captured = {}

        fake_kvcache = _capture_factory(
            captured, torch.randn(2, 1, num_heads, head_dim, device='cuda', dtype=torch.float16)
        )

        with patch(f'{_ATTN_MODULE}.flash_attn_with_kvcache', fake_kvcache):
            attn.flash_decode(
                sequence_len_offset=torch.tensor([4, 4], device='cuda', dtype=torch.int32),
                query_layer=torch.randn(
                    1, 2, num_heads, head_dim, device='cuda', dtype=torch.float16
                ),
                key_layer=torch.randn(
                    1, 2, num_heads, head_dim, device='cuda', dtype=torch.float16
                ),
                value_layer=torch.randn(
                    1, 2, num_heads, head_dim, device='cuda', dtype=torch.float16
                ),
                inference_key_memory=torch.randn(
                    8, 2, num_heads, head_dim, device='cuda', dtype=torch.float16
                ),
                inference_value_memory=torch.randn(
                    8, 2, num_heads, head_dim, device='cuda', dtype=torch.float16
                ),
                rotary_cos=None,
                rotary_sin=None,
            )

        return captured['softmax_scale']

    def test_config_softmax_scale_used(self):
        attn = _make_self_attention(softmax_scale=0.042)
        assert self._call_and_capture_softmax_scale(attn) == 0.042

    def test_default_softmax_scale(self):
        attn = _make_self_attention(softmax_scale=None)
        head_dim = attn.config.kv_channels
        assert self._call_and_capture_softmax_scale(attn) == pytest.approx(head_dim**-0.5)


class TestMLASoftmaxScale(_GpuTestFixtureBase):
    """Tests that MLASelfAttention.__init__ respects config.softmax_scale."""

    def test_config_softmax_scale_applied(self):
        """When config.softmax_scale is set, MLA uses mscale^2 * config.softmax_scale."""
        config, attention = _make_mla(softmax_scale=0.042)
        mscale = _yarn_get_mscale(config.rotary_scaling_factor, config.mscale_all_dim)
        expected = mscale * mscale * 0.042
        assert attention.softmax_scale == pytest.approx(expected)

    def test_default_softmax_scale(self):
        """When config.softmax_scale is None, MLA uses mscale^2 / sqrt(q_head_dim)."""
        config, attention = _make_mla(softmax_scale=None)
        q_head_dim = config.qk_head_dim + config.qk_pos_emb_head_dim
        mscale = _yarn_get_mscale(config.rotary_scaling_factor, config.mscale_all_dim)
        expected = mscale * mscale * (1 / math.sqrt(q_head_dim))
        assert attention.softmax_scale == pytest.approx(expected)

    def test_config_softmax_scale_with_yarn_scaling(self):
        """With rotary_scaling_factor > 1, mscale != 1, and config.softmax_scale is applied (not
        None).
        """
        config, attention = _make_mla(
            softmax_scale=0.042, rotary_scaling_factor=4.0, mscale_all_dim=1.0
        )
        mscale = _yarn_get_mscale(config.rotary_scaling_factor, config.mscale_all_dim)
        assert (
            mscale != 1.0
        ), "mscale should be nontrivial with scaling_factor > 1 and mscale_all_dim != 0"
        expected = mscale * mscale * 0.042
        assert attention.softmax_scale == pytest.approx(expected)

    def test_config_softmax_scale_with_trivial_scaling(self):
        """With rotary_scaling_factor and mscale = 0."""
        config, attention = _make_mla(softmax_scale=0.042, rotary_scaling_factor=4.0)
        mscale = _yarn_get_mscale(config.rotary_scaling_factor, config.mscale_all_dim)
        assert mscale == 1.0, "mscale should be trivial with mscale_all_dim == 0"
        expected = mscale * mscale * 0.042
        assert attention.softmax_scale == pytest.approx(expected)

    def test_softmax_scale_propagated_to_core_attention(self):
        """The computed softmax_scale should be passed to core_attention."""
        _, attention = _make_mla(softmax_scale=0.042)
        if isinstance(attention.core_attention, TEDotProductAttention):
            assert attention.core_attention.flash_attention.softmax_scale == attention.softmax_scale
            assert attention.core_attention.fused_attention.softmax_scale == attention.softmax_scale
            assert (
                attention.core_attention.unfused_attention.softmax_scale == attention.softmax_scale
            )
        else:
            assert attention.core_attention.softmax_scale == attention.softmax_scale


def _yarn_config(
    apply_rope_fusion,
    softmax_scale=None,
    softmax_type="vanilla",
    no_rope_freq=None,
    fused_single_qkv_rope=False,
    bf16=False,
):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=True,
        softmax_scale=softmax_scale,
        softmax_type=softmax_type,
        apply_rope_fusion=apply_rope_fusion,
        attention_dropout=0.0,
        no_rope_freq=no_rope_freq,
        fused_single_qkv_rope=fused_single_qkv_rope,
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    # gpt-oss YaRN settings: concentration factor 0.1 * ln(32) + 1.
    config.yarn_rotary_scaling_factor = 32.0
    config.yarn_mscale = None
    config.yarn_mscale_all_dim = None
    return config


def _make_yarn_self_attention(
    apply_rope_fusion,
    softmax_scale=None,
    softmax_type="vanilla",
    no_rope_freq=None,
    fused_single_qkv_rope=False,
    bf16=False,
):
    config = _yarn_config(
        apply_rope_fusion, softmax_scale, softmax_type, no_rope_freq, fused_single_qkv_rope, bf16
    )
    submodules = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
    attn = SelfAttention(config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal)
    return attn.cuda()


def _make_yarn_cross_attention(apply_rope_fusion):
    submodules = CrossAttentionSubmodules(
        linear_q=TEColumnParallelLinear,
        linear_kv=TEColumnParallelLinear,
        core_attention=TEDotProductAttention,
        linear_proj=TERowParallelLinear,
    )
    attn = CrossAttention(
        _yarn_config(apply_rope_fusion),
        submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.no_mask,
    )
    return attn.cuda()


def _te_version_check(installed):
    """Stand-in for is_te_min_version, as if TE `installed` were installed."""

    def is_te_min_version(version, check_equality=True):
        if check_equality:
            return PkgVersion(installed) >= PkgVersion(version)
        return PkgVersion(installed) > PkgVersion(version)

    return is_te_min_version


def _make_yarn_self_attention_with_te(te_version):
    """YaRN self-attention with RoPE fusion, where the layer and TEDotProductAttention see TE
    `te_version`. The other TE modules see the installed TE."""
    older_te = _te_version_check(te_version)
    submodules = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
    build_core_attention = submodules.core_attention

    def core_attention(*args, **kwargs):
        with patch(f"{_TE_MODULE}.is_te_min_version", older_te):
            return build_core_attention(*args, **kwargs)

    submodules = dataclasses.replace(submodules, core_attention=core_attention)
    with patch(f"{_ATTN_MODULE}.is_te_min_version", older_te):
        attn = SelfAttention(
            _yarn_config(True), submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        )
    return attn.cuda()


class _FakeCPGroup:
    def __init__(self, size, rank):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _assert_matches(got_all, ref_all, tol=1e-3):
    (out, dx, dw), (ref_out, ref_dx, ref_dw) = got_all, ref_all
    assert dw.keys() == ref_dw.keys()
    # Bound relative to each tensor's largest value. The paths round differently (TF32 GEMMs)
    # by well under it; dropping the factor squared from the softmax scale exceeds it >10x.
    for got, ref in [(out, ref_out), (dx, ref_dx)] + [(dw[n], ref_dw[n]) for n in dw]:
        torch.testing.assert_close(got, ref, rtol=0, atol=tol * ref.abs().max().item())


def _run(attn, x, **kwargs):
    inp = x.clone().requires_grad_(True)
    out, _ = attn(inp, None, **kwargs)
    out.backward(torch.ones_like(out))
    # linear_proj's bias is returned separately and gets no grad here.
    grads = {n: p.grad for n, p in attn.named_parameters() if p.grad is not None}
    return out, inp.grad, grads


class TestYarnRopeFusionSoftmaxScale(_GpuTestFixtureBase):
    """YaRN scales q and k by its concentration factor. TE's fused RoPE takes no scale, so with
    RoPE fusion Attention applies the factor squared through the softmax scale instead."""

    FACTOR = 0.1 * math.log(32.0) + 1.0

    @pytest.fixture(scope='class', autouse=True)
    def model_parallel(self):
        # Once per class: teardown keeps each init's NCCL groups alive (destroy_nccl_process_groups
        # is False), and the whole test bucket runs in one process.
        if not torch.cuda.is_available():
            pytest.skip("GPU required")
        Utils.initialize_model_parallel(1, 1)
        yield
        Utils.destroy_model_parallel()

    @pytest.fixture(scope='function', autouse=True)
    def setup_and_teardown(self, model_parallel):
        # conftest's set_env disables flash and fused attention for each test, which
        # Utils.initialize_model_parallel used to undo.
        clear_nvte_env_vars()
        model_parallel_cuda_manual_seed(123)
        yield

    @pytest.mark.parametrize("softmax_scale", [None, 0.042])
    def test_factor_moves_into_softmax_scale(self, softmax_scale):
        unfused = _make_yarn_self_attention(False, softmax_scale)
        assert not unfused._yarn_factor_in_softmax_scale
        assert unfused._rope_mscale == pytest.approx(self.FACTOR)
        assert not hasattr(unfused, "softmax_scale")

        fused = _make_yarn_self_attention(True, softmax_scale)
        base = softmax_scale if softmax_scale is not None else fused.config.kv_channels**-0.5
        assert fused._yarn_factor_in_softmax_scale
        assert fused._rope_mscale == 1.0
        assert fused.softmax_scale == pytest.approx(base * self.FACTOR**2)
        core = fused.core_attention
        if isinstance(core, TEDotProductAttention):
            assert core.flash_attention.softmax_scale == fused.softmax_scale
            assert core.fused_attention.softmax_scale == fused.softmax_scale
            assert core.unfused_attention.softmax_scale == fused.softmax_scale
        else:
            assert core.softmax_scale == fused.softmax_scale

    @pytest.mark.parametrize("softmax_type", ["vanilla", "learnable"])
    @pytest.mark.parametrize(
        ("rope", "fused_calls"),
        [("q_and_k", 2), ("q_only", 1), ("k_only", 1), ("none", 0), ("no_rope_layer", 0)],
    )
    def test_fused_rope_matches_unfused(self, softmax_type, rope, fused_calls):
        """Same outputs and grads (fp32) as scaling q and k in the unfused RoPE, whichever of q
        and k get RoPE. The learnable sink logit is not scaled either way."""
        no_rope_freq = [1, 0] if rope == "no_rope_layer" else None
        unfused = _make_yarn_self_attention(
            False, softmax_type=softmax_type, no_rope_freq=no_rope_freq
        )
        fused = _make_yarn_self_attention(
            True, softmax_type=softmax_type, no_rope_freq=no_rope_freq
        )
        fused.load_state_dict(unfused.state_dict())
        if rope == "no_rope_layer":
            # A declared no-RoPE layer keeps the plain softmax scale.
            assert fused._rope_mscale == pytest.approx(self.FACTOR)
            assert not hasattr(fused, "softmax_scale")
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        freqs = torch.rand(seq_len, 1, 1, head_dim, device="cuda") * 8
        rotary_pos_emb = {
            "q_and_k": freqs,
            "q_only": (freqs, None),
            "k_only": (None, freqs),
            "none": None,
            "no_rope_layer": freqs,
        }[rope]

        ref = _run(unfused, x, rotary_pos_emb=rotary_pos_emb)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got = _run(fused, x, rotary_pos_emb=rotary_pos_emb)
        assert fused_rope.call_count == fused_calls
        _assert_matches(got, ref)

    def test_strided_freqs_match_unfused(self):
        """TE's fused RoPE reads freqs rows from the data pointer and ignores strides. A strided
        fp32 view (positions 0, 2, 4, ...) gives the same outputs and grads as unfused RoPE."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention(True)
        fused.load_state_dict(unfused.state_dict())
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        table = torch.rand(2 * seq_len, 1, 1, head_dim, device="cuda") * 8
        freqs = table[::2]
        assert freqs.dtype == torch.float32 and not freqs.is_contiguous()

        ref = _run(unfused, x, rotary_pos_emb=freqs)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got = _run(fused, x, rotary_pos_emb=freqs)
        assert fused_rope.call_count == 2
        _assert_matches(got, ref)

    @pytest.mark.parametrize("qkv_format", ["sbhd", "thd"])
    def test_fused_rope_wrappers_take_strided_freqs(self, qkv_format):
        """Both fused RoPE wrappers pass TE a contiguous table, so a strided view matches unfused
        RoPE in either layout."""
        head_dim = 32
        freqs = (torch.rand(16, 1, 1, head_dim, device="cuda") * 8)[::2]
        if qkv_format == "sbhd":
            t = torch.randn(8, 2, 4, head_dim, device="cuda")
            kwargs = {}
            wrapper = "fused_apply_rotary_pos_emb"
        else:
            # Two packed sequences; each reads the shared position table from row 0.
            t = torch.randn(13, 4, head_dim, device="cuda")
            cu_seqlens = torch.tensor([0, 5, 13], dtype=torch.int32, device="cuda")
            kwargs = {"cu_seqlens": cu_seqlens, "max_seqlen": 8}
            wrapper = "fused_apply_rotary_pos_emb_thd"

        with patch.object(rope_utils, wrapper, wraps=getattr(rope_utils, wrapper)) as fused_rope:
            fused = rope_utils.apply_rotary_pos_emb(t, freqs, config=_yarn_config(True), **kwargs)
        assert fused_rope.call_count == 1
        unfused = rope_utils.apply_rotary_pos_emb(t, freqs, config=_yarn_config(False), **kwargs)
        torch.testing.assert_close(fused, unfused, rtol=0, atol=1e-3 * unfused.abs().max().item())

    def test_cross_attention_keeps_plain_scale(self):
        """Cross-attention gets no RoPE, so RoPE fusion leaves its scale alone."""
        unfused = _make_yarn_cross_attention(False)
        fused = _make_yarn_cross_attention(True)
        assert fused._rope_mscale == pytest.approx(self.FACTOR)
        assert not hasattr(fused, "softmax_scale")
        fused.load_state_dict(unfused.state_dict())
        seq_len, ctx_len, batch, hidden = 16, 24, 2, unfused.config.hidden_size
        x = torch.randn(seq_len, batch, hidden, device="cuda")
        context = torch.randn(ctx_len, batch, hidden, device="cuda")
        _assert_matches(
            _run(fused, x, key_value_states=context), _run(unfused, x, key_value_states=context)
        )

    @pytest.mark.parametrize("rope", ["q_and_k", "q_only", "k_only"])
    def test_partial_rotary_matches_unfused(self, rope):
        """Partial RoPE scales only the rotated dims, which the softmax scale can't express. The
        factor stays in the unfused RoPE and q takes the folded square back out, so outputs and
        grads (fp32) match the path without RoPE fusion."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention(True)
        fused.load_state_dict(unfused.state_dict())
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        freqs = torch.rand(seq_len, 1, 1, head_dim // 2, device="cuda") * 8
        rotary_pos_emb = {"q_and_k": freqs, "q_only": (freqs, None), "k_only": (None, freqs)}[rope]

        ref = _run(unfused, x, rotary_pos_emb=rotary_pos_emb)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got = _run(fused, x, rotary_pos_emb=rotary_pos_emb)
        assert fused_rope.call_count == 0
        _assert_matches(got, ref)

    @pytest.mark.parametrize("table", ["per_example", "trainable"])
    def test_tables_te_rope_cannot_take_match_unfused(self, table):
        """TE's fused RoPE takes only [s, 1, 1, d] tables and returns no gradient for them. A
        per-example [s, b, 1, d] table, or one that needs a gradient, keeps the factor in the
        unfused RoPE, so outputs and grads (fp32), the table's included, match the path without
        RoPE fusion."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention(True)
        fused.load_state_dict(unfused.state_dict())
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        table_batch = batch if table == "per_example" else 1
        values = torch.rand(seq_len, table_batch, 1, head_dim, device="cuda") * 8

        def run(attn):
            freqs = values.clone().requires_grad_(table == "trainable")
            return _run(attn, x, rotary_pos_emb=freqs), freqs.grad

        ref, ref_freqs_grad = run(unfused)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got, freqs_grad = run(fused)
        assert fused_rope.call_count == 0
        _assert_matches(got, ref)
        if table == "trainable":
            assert freqs_grad is not None
            torch.testing.assert_close(
                freqs_grad, ref_freqs_grad, rtol=0, atol=1e-3 * ref_freqs_grad.abs().max().item()
            )

    @pytest.mark.skipif(not is_te_min_version("2.11.0"), reason="FP32 THD attention needs TE 2.11")
    @pytest.mark.parametrize(
        ("freq_rows", "max_seqlen", "fused_calls", "fused_thd_calls"),
        [
            ("per_token", (None, None), 0, 0),
            # TE fills an unset THD max_seqlen with the longest sequence rounded up to 64, so
            # max_seqlen_q=64 keeps the two attention masks the same size.
            ("per_token", (64, None), 0, 0),
            ("per_token", (10, 10), 2, 0),
            ("per_position", (10, 10), 0, 2),
        ],
    )
    def test_packed_thd_matches_unfused(self, freq_rows, max_seqlen, fused_calls, fused_thd_calls):
        """Two packed sequences, tokens 0-5 and 6-15, with random frequency rows: same outputs
        and grads (fp32) as the unfused RoPE. With one row per token, the second sequence uses
        rows 6-15. Without max_seqlen only the unfused RoPE does that, so the factor stays there."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention(True)
        fused.load_state_dict(unfused.state_dict())
        cu_seqlens = torch.tensor([0, 6, 16], dtype=torch.int32, device="cuda")
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=max_seqlen[0],
            max_seqlen_kv=max_seqlen[1],
        )
        num_tokens, head_dim = 16, unfused.config.kv_channels
        x = torch.randn(num_tokens, 1, unfused.config.hidden_size, device="cuda")
        num_rows = num_tokens if freq_rows == "per_token" else 10
        freqs = torch.rand(num_rows, 1, 1, head_dim, device="cuda") * 8
        kwargs = dict(rotary_pos_emb=freqs, packed_seq_params=packed_seq_params)

        ref = _run(unfused, x, **kwargs)
        with (
            patch.object(
                rope_utils,
                "fused_apply_rotary_pos_emb",
                wraps=rope_utils.fused_apply_rotary_pos_emb,
            ) as fused_rope,
            patch.object(
                rope_utils,
                "fused_apply_rotary_pos_emb_thd",
                wraps=rope_utils.fused_apply_rotary_pos_emb_thd,
            ) as fused_rope_thd,
        ):
            got = _run(fused, x, **kwargs)
        assert (fused_rope.call_count, fused_rope_thd.call_count) == (fused_calls, fused_thd_calls)
        _assert_matches(got, ref)

    @pytest.mark.skipif(not HAVE_FUSED_QKV_ROPE, reason="needs TE's fused QKV RoPE")
    @pytest.mark.parametrize("partial", [False, True])
    def test_fused_single_qkv_rope(self, partial):
        """The fused QKV RoPE takes no scale. Over the whole head, it plus the factor squared in the
        softmax scale matches the unfused split path. Partial RoPE is refused there."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention(True, fused_single_qkv_rope=True)
        fused.load_state_dict(unfused.state_dict())
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        rot_dim = head_dim // 2 if partial else head_dim
        freqs = torch.rand(seq_len, 1, 1, rot_dim, device="cuda") * 8
        if partial:
            with pytest.raises(ValueError, match="fused_single_qkv_rope=False"):
                fused(x, None, rotary_pos_emb=freqs)
        else:
            _assert_matches(
                _run(fused, x, rotary_pos_emb=freqs), _run(unfused, x, rotary_pos_emb=freqs)
            )

    def test_packed_rows_past_last_sequence_get_zero_grads(self, monkeypatch):
        """10 packed rows, padded sequence boundaries [0, 4, 8], nonzero hidden states in the last
        two. TE's attention gives those rows zero gradients. TE's fused THD RoPE skips them in
        backward, leaving their gradient uninitialized (NaN-filled here); that must not reach the
        QKV projection's gradients, which must match the path without RoPE fusion."""
        te_rope = pytest.importorskip("transformer_engine.pytorch.attention.rope")
        te_rope_backward = te_rope.FusedRoPEFunc.backward

        def nan_filled_rope_backward(ctx, grad_output):
            # Only the RoPE backward's allocation is under test.
            with nan_filled_uninitialized_memory():
                return te_rope_backward(ctx, grad_output)

        monkeypatch.setattr(
            te_rope.FusedRoPEFunc, "backward", staticmethod(nan_filled_rope_backward)
        )

        # Attention on THD input needs BF16.
        unfused = _make_yarn_self_attention(False, bf16=True)
        fused = _make_yarn_self_attention(True, bf16=True)
        fused.load_state_dict(unfused.state_dict())
        num_rows, max_seqlen, head_dim = 10, 4, unfused.config.kv_channels

        def boundaries():
            return torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")

        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=boundaries(),
            cu_seqlens_kv=boundaries(),
            cu_seqlens_q_padded=boundaries(),
            cu_seqlens_kv_padded=boundaries(),
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
        )
        hidden_size = unfused.config.hidden_size
        x = torch.randn(num_rows, 1, hidden_size, device="cuda", dtype=torch.bfloat16)
        freqs = torch.rand(max_seqlen, 1, 1, head_dim, device="cuda") * 8
        kwargs = dict(rotary_pos_emb=freqs, packed_seq_params=packed_seq_params)

        ref = _run(unfused, x, **kwargs)
        with patch.object(
            rope_utils,
            "fused_apply_rotary_pos_emb_thd",
            wraps=rope_utils.fused_apply_rotary_pos_emb_thd,
        ) as fused_rope:
            got = _run(fused, x, **kwargs)
        assert fused_rope.call_count == 2  # q and k use TE's fused THD RoPE.
        dx = got[1]
        assert torch.equal(dx[8:], torch.zeros_like(dx[8:]))
        # The paths round q and k differently in BF16. A leaked NaN fails at any bound.
        _assert_matches(got, ref, tol=5e-2)

    @pytest.mark.parametrize("te_version", ["1.9.0", "1.11.0"])
    def test_older_te_keeps_factor_in_rope(self, te_version):
        """With TE before 1.12, the factor stays in the unfused RoPE, so outputs and grads (fp32)
        match the path without RoPE fusion. Before TE 1.10, TEDotProductAttention drops
        softmax_scale, so a factor folded into it would be lost."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention_with_te(te_version)
        assert not fused._yarn_factor_in_softmax_scale
        assert fused._rope_mscale == pytest.approx(self.FACTOR)
        assert not hasattr(fused, "softmax_scale")
        fused.load_state_dict(unfused.state_dict())
        seq_len, batch, head_dim = 32, 2, unfused.config.kv_channels
        x = torch.randn(seq_len, batch, unfused.config.hidden_size, device="cuda")
        freqs = torch.rand(seq_len, 1, 1, head_dim, device="cuda") * 8

        ref = _run(unfused, x, rotary_pos_emb=freqs)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got = _run(fused, x, rotary_pos_emb=freqs)
        assert fused_rope.call_count == 0
        _assert_matches(got, ref)

    def test_older_te_packed_cp_keeps_unfused_rope(self):
        """Before TE 1.12, the fused THD RoPE has no context parallelism, and Megatron asserts on
        it. With such TE, a packed input split over two CP ranks gets the unfused RoPE, with the
        factor, as without RoPE fusion."""
        unfused = _make_yarn_self_attention(False)
        fused = _make_yarn_self_attention_with_te("1.11.0")
        head_dim = unfused.config.kv_channels
        # Sequences of 8 and 16 tokens. This CP rank holds half of each.
        cu_seqlens = torch.tensor([0, 8, 24], device="cuda", dtype=torch.int32)
        t = torch.randn(12, 4, head_dim, device="cuda")
        freqs = torch.rand(16, 1, 1, head_dim, device="cuda") * 8

        def rope(attn):
            return rope_utils.apply_rotary_pos_emb(
                t,
                freqs,
                config=attn.config,
                cu_seqlens=cu_seqlens,
                mscale=attn._rope_mscale,
                cp_group=_FakeCPGroup(size=2, rank=1),
                max_seqlen=16,
            )

        with (
            patch(f"{_TE_MODULE}.is_te_min_version", _te_version_check("1.11.0")),
            patch.object(
                rope_utils,
                "fused_apply_rotary_pos_emb_thd",
                wraps=rope_utils.fused_apply_rotary_pos_emb_thd,
            ) as fused_thd,
        ):
            got = rope(fused)
        assert fused_thd.call_count == 0
        torch.testing.assert_close(got, rope(unfused), rtol=0, atol=0)
