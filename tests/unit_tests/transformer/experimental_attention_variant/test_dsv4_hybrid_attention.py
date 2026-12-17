# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from fast_hadamard_transform import hadamard_transform as _hadamard_transform

    HAVE_HADAMARD = True
except ImportError:
    HAVE_HADAMARD = False
    _hadamard_transform = None

_SEED = 42


def _mock_hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return x * scale


@pytest.fixture(autouse=True)
def patch_hadamard_if_needed():
    """Patch hadamard_transform in dsa/csa modules if the library is not installed."""
    if not HAVE_HADAMARD:
        with (
            patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.hadamard_transform',
                _mock_hadamard_transform,
            ),
            patch(
                'megatron.core.transformer.experimental_attention_variant.csa.rotate_activation',
                lambda x: x * (x.size(-1) ** -0.5),
            ),
        ):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Config / spec helpers
# ---------------------------------------------------------------------------


def _make_config(
    num_layers=4,
    hidden_size=256,
    num_attention_heads=16,
    v_head_dim=64,
    qk_pos_emb_head_dim=32,
    q_lora_rank=64,
    output_projection_groups=8,
    output_projection_lora_rank=64,
    csa_compress_ratios=None,
    csa_window_size=8,
    tensor_model_parallel_size=1,
    sequence_parallel=False,
    dsa_indexer_n_heads=8,
    dsa_indexer_head_dim=64,
    dsa_indexer_topk=8,
    dsa_indexer_loss_coeff=0.0,
    **extra_config_kwargs,
):
    """Create an MLATransformerConfig for DSv4 hybrid attention tests."""
    if csa_compress_ratios is None:
        csa_compress_ratios = [0, 4, 128, 4]
    extra_config_kwargs.setdefault('experimental_attention_variant', 'dsv4_hybrid')
    # Native attention fixtures opt out of the DSv4 fused backend default.
    extra_config_kwargs.setdefault('dsa_kernel_backend', 'none')
    return MLATransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        tensor_model_parallel_size=tensor_model_parallel_size,
        sequence_parallel=sequence_parallel,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=v_head_dim - qk_pos_emb_head_dim,
        qk_head_dim=v_head_dim - qk_pos_emb_head_dim,
        qk_pos_emb_head_dim=qk_pos_emb_head_dim,
        v_head_dim=v_head_dim,
        output_projection_groups=output_projection_groups,
        output_projection_lora_rank=output_projection_lora_rank,
        rope_type='rope',
        rotary_base=10000,
        rotary_percent=1.0,
        multi_latent_attention=True,
        csa_compress_ratios=csa_compress_ratios,
        csa_window_size=csa_window_size,
        dsa_indexer_n_heads=dsa_indexer_n_heads,
        dsa_indexer_head_dim=dsa_indexer_head_dim,
        dsa_indexer_topk=dsa_indexer_topk,
        dsa_indexer_loss_coeff=dsa_indexer_loss_coeff,
        **extra_config_kwargs,
    )


def _make_attention_spec(config):
    """Build the full DSv4HybridSelfAttention ModuleSpec using the canonical spec builder."""
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_experimental_attention_variant_module_spec,
    )

    return get_experimental_attention_variant_module_spec(config=config, backend=TESpecProvider())


def test_attention_latent_norm_epsilon_defaults_to_layernorm_epsilon():
    """Existing DSv4 configs inherit the model-wide norm epsilon."""
    config = _make_config(layernorm_epsilon=3e-6)

    assert config.attention_latent_norm_epsilon == pytest.approx(3e-6)


def test_attention_latent_norm_epsilon_accepts_override():
    """DSv4 latent norms can use the model recipe's dedicated epsilon."""
    config = _make_config(layernorm_epsilon=3e-6, attention_latent_norm_epsilon=1e-5)

    assert config.attention_latent_norm_epsilon == pytest.approx(1e-5)


def test_module_spec_is_built_from_explicit_backend():
    """The production selector should build DSv4 from its explicitly supplied backend."""
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_experimental_attention_variant_module_spec,
    )
    from megatron.core.transformer.experimental_attention_variant.csa import (
        CompressedSparseAttention,
        Compressor,
        CSAIndexer,
    )
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    class Linear:
        pass

    class ColumnParallelLinear:
        pass

    class RowParallelLinear:
        pass

    class Norm:
        pass

    class Backend:
        def linear(self):
            return Linear

        def column_parallel_linear(self):
            return ColumnParallelLinear

        def row_parallel_linear(self):
            return RowParallelLinear

        def layer_norm(self, rms_norm=False, for_qk=False, has_residual=False):
            return Norm

    spec = get_experimental_attention_variant_module_spec(_make_config(), Backend())

    assert spec.module is DSv4HybridSelfAttention
    assert spec.submodules.linear_q_down_proj is Linear
    assert spec.submodules.linear_q_up_proj is ColumnParallelLinear
    assert spec.submodules.linear_kv_proj is ColumnParallelLinear
    assert spec.submodules.linear_proj is RowParallelLinear
    core_attention_builder = spec.submodules.core_attention
    assert isinstance(core_attention_builder, partial)
    assert core_attention_builder.func is CompressedSparseAttention

    core_attention_submodules = core_attention_builder.keywords["submodules"]
    compressor_builder = core_attention_submodules.compressor
    assert isinstance(compressor_builder, partial)
    assert compressor_builder.func is Compressor

    indexer_builder = core_attention_submodules.indexer
    assert isinstance(indexer_builder, partial)
    assert indexer_builder.func is CSAIndexer
    assert indexer_builder.keywords["submodules"].compressor is compressor_builder


class _ReferenceBatchedLinear(torch.nn.Module):
    """Exercise the batched-weight contract even with a TE version predating BatchedLinear."""

    def __init__(
        self,
        groups,
        in_features,
        out_features,
        *,
        input_batch_dim,
        device,
        dtype,
        init_method,
        **kwargs,
    ):
        super().__init__()
        assert input_batch_dim == -2
        self.groups = groups
        self.out_features = out_features
        self.weight = torch.nn.Parameter(
            torch.empty(groups * out_features, in_features, device=device, dtype=dtype)
        )
        with torch.no_grad():
            init_method(self.weight)

    def forward(self, inputs):
        return torch.einsum(
            "...gd,grd->...gr", inputs, self.weight.view(self.groups, self.out_features, -1)
        )

    def get_extra_state(self):
        return None

    def set_extra_state(self, state):
        assert state is None


@pytest.mark.parametrize('batched_linear', [None, _ReferenceBatchedLinear])
def test_grouped_output_projection_respects_cpu_initialization(monkeypatch, batched_linear):
    """The custom grouped projection follows the standard CPU/no-init constructor contract."""
    from megatron.core.transformer import identity_op
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    class SizeOneGroup:
        def size(self) -> int:
            return 1

    def unexpected_cuda_device() -> None:
        raise AssertionError("CPU initialization must not query the current CUDA device")

    def unexpected_parameter_init(_tensor: torch.Tensor) -> None:
        raise AssertionError("perform_initialization=False must skip parameter initialization")

    monkeypatch.setattr(torch.cuda, "current_device", unexpected_cuda_device)
    monkeypatch.setattr(dsv4_attention, "RotaryEmbedding", identity_op.IdentityOp)
    monkeypatch.setattr(dsv4_attention, "TELinear", identity_op.IdentityOp)

    config = _make_config(perform_initialization=False, csa_compress_ratios=[0, 0, 0, 0])
    config.init_method = unexpected_parameter_init
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SizeOneGroup()
    pg_collection.cp = SizeOneGroup()
    submodules = dsv4_attention.DSv4HybridSelfAttentionSubmodules(
        q_layernorm=identity_op.IdentityOp,
        kv_layernorm=identity_op.IdentityOp,
        linear_q_down_proj=identity_op.IdentityOp,
        linear_q_up_proj=identity_op.IdentityOp,
        linear_kv_proj=identity_op.IdentityOp,
        core_attention=ModuleSpec(module=identity_op.IdentityOp),
        linear_o_group_proj=batched_linear,
        linear_proj=identity_op.IdentityOp,
    )

    attention = dsv4_attention.DSv4HybridSelfAttention(
        config=config,
        submodules=submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        pg_collection=pg_collection,
        compress_ratio=0,
    )

    assert attention._linear_o_group_proj_weight.device.type == "cpu"
    state = attention.state_dict()
    assert 'linear_o_group_proj' in state
    assert 'linear_o_group_proj.weight' not in state
    assert 'linear_o_group_proj._extra_state' not in state
    attention.load_state_dict(state, strict=True)


def test_config_includes_mtp_ratio_and_derives_dimensions():
    """DSv4 config should account for MTP and derive its shared Q/KV content width."""
    config = _make_config(num_layers=2, mtp_num_layers=1, csa_compress_ratios=[0, 4, 128])

    expected_content_dim = config.v_head_dim - config.qk_pos_emb_head_dim
    assert config.qk_head_dim == expected_content_dim
    assert config.kv_lora_rank == expected_content_dim
    assert config.hetereogenous_dist_checkpoint is True


def test_config_requires_contiguous_context_parallelism():
    """Static packed CP uses the main-owned contiguous layout contract."""
    with pytest.raises(ValueError, match="attention_cp_layout='contiguous'"):
        _make_config(context_parallel_size=2)
    config = _make_config(context_parallel_size=2, attention_cp_layout="contiguous")
    assert config.context_parallel_size == 2


def test_config_accepts_cudnn_backend_for_fused_sbhd():
    """DSv4 may select the CSA cuDNN adapter while ordinary DSA keeps its own router."""
    with (
        patch(
            'megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies'
        ),
        patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)),
    ):
        config = _make_config(dsa_kernel_backend="cudnn")

    assert config.dsa_kernel_backend == "cudnn"


def test_config_rejects_sm90_ratio4_dense_indexer_loss():
    """SM90 must use sparse indexer loss for the fused ratio-4 CSA path."""
    with (
        patch(
            'megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies'
        ),
        patch.object(torch.cuda, 'get_device_capability', return_value=(9, 0)),
        pytest.raises(ValueError, match="dense indexer loss is not supported on SM90"),
    ):
        _make_config(dsa_kernel_backend="cudnn", dsa_indexer_loss_coeff=0.1)


def test_config_rejects_tilelang_backend_for_dsv4():
    """The main-owned TileLang ordinary-DSA backend is not a CSA implementation."""
    with pytest.raises(ValueError, match="does not support.*tilelang"):
        _make_config(dsa_kernel_backend="tilelang")


@pytest.mark.parametrize(
    ("variant", "requested", "expected"),
    [("dsv4_hybrid", None, "cudnn"), ("dsv4_hybrid", "none", "none"), ("dsa", None, "none")],
)
def test_cli_backend_default_preserves_explicit_none(variant, requested, expected):
    """The generated CLI preserves omission for variant-aware config defaults."""
    from megatron.training.arguments import _add_network_size_args

    parser = _add_network_size_args(ArgumentParser())
    argv = [] if requested is None else ['--dsa-kernel-backend', requested]
    args = parser.parse_args(argv)
    assert args.dsa_kernel_backend == requested
    with (
        patch(
            'megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies'
        ),
        patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)),
    ):
        config = _make_config(
            experimental_attention_variant=variant, dsa_kernel_backend=args.dsa_kernel_backend
        )
    assert config.dsa_kernel_backend == expected


def test_config_accepts_hybrid_model_ratio_tail():
    """HybridModel may expand each MTP depth into multiple attention layers."""
    config = _make_config(num_layers=2, mtp_num_layers=1, csa_compress_ratios=[0, 4, 128, 4])
    assert config.csa_compress_ratios == [0, 4, 128, 4]


def test_hybrid_stack_spec_uses_static_ratio_agnostic_specs():
    """C/H/W use static norm/no-norm specs; layer configs provide their ratios."""
    from megatron.core.models.hybrid.hybrid_layer_specs import (
        hybrid_dsv4_stack_spec,
        hybrid_stack_spec,
    )
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    assert isinstance(hybrid_dsv4_stack_spec, ModuleSpec)
    assert hybrid_dsv4_stack_spec is hybrid_stack_spec
    attention = hybrid_stack_spec.submodules.csa_layer.submodules.self_attention
    assert attention.module is DSv4HybridSelfAttention
    assert "compress_ratio" not in attention.params
    assert attention.submodules.q_layernorm is IdentityOp
    assert attention.submodules.kv_layernorm is IdentityOp
    normalized = hybrid_stack_spec.submodules.csa_qk_layernorm_layer.submodules.self_attention
    assert normalized.module is DSv4HybridSelfAttention
    assert "compress_ratio" not in normalized.params
    assert normalized.submodules.q_layernorm is not IdentityOp
    assert normalized.submodules.kv_layernorm is not IdentityOp

    from megatron.core.transformer.experimental_attention_variant.dsv4_batched_linear import (
        DSv4BatchedLinear,
    )

    assert attention.submodules.linear_o_group_proj is DSv4BatchedLinear
    assert normalized.submodules.linear_o_group_proj is DSv4BatchedLinear
    from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
        csa2_attention_spec,
    )

    assert csa2_attention_spec.submodules.linear_o_group_proj is DSv4BatchedLinear


@pytest.mark.parametrize("variant", [None, "dsa"])
@pytest.mark.parametrize("entrypoint", ["hybrid_stack", "attention"])
def test_dsv4_construction_rejects_incompatible_variant_before_backend_work(variant, entrypoint):
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_dsv4_stack_spec
    from megatron.core.transformer.attention import Attention
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )
    from megatron.core.transformer.spec_utils import build_module

    config = replace(_make_config(), experimental_attention_variant=variant)
    with (
        patch.object(Attention, "__init__", return_value=None) as attention_init,
        pytest.raises(ValueError, match="DSv4 attention requires.*dsv4_hybrid"),
    ):
        if entrypoint == "hybrid_stack":
            build_module(
                hybrid_dsv4_stack_spec.submodules.csa_layer.submodules.self_attention,
                config=config,
                layer_number=1,
                pg_collection=ProcessGroupCollection(),
            )
        else:
            DSv4HybridSelfAttention(
                config=config,
                submodules=None,
                layer_number=1,
                pg_collection=ProcessGroupCollection(),
            )
    attention_init.assert_not_called()


def _build_cpu_attention_for_ratio_resolution(monkeypatch, config, explicit_ratio=None):
    """Build enough of DSv4 attention on CPU to exercise ratio selection."""
    from megatron.core.transformer import identity_op
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    class SizeOneGroup:
        def size(self) -> int:
            return 1

    monkeypatch.setattr(dsv4_attention, "RotaryEmbedding", identity_op.IdentityOp)
    monkeypatch.setattr(dsv4_attention, "YarnRotaryEmbedding", identity_op.IdentityOp)
    monkeypatch.setattr(dsv4_attention, "TELinear", identity_op.IdentityOp)

    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SizeOneGroup()
    pg_collection.cp = SizeOneGroup()
    submodules = dsv4_attention.DSv4HybridSelfAttentionSubmodules(
        q_layernorm=identity_op.IdentityOp,
        kv_layernorm=identity_op.IdentityOp,
        linear_q_down_proj=identity_op.IdentityOp,
        linear_q_up_proj=identity_op.IdentityOp,
        linear_kv_proj=identity_op.IdentityOp,
        core_attention=ModuleSpec(module=identity_op.IdentityOp),
        linear_proj=identity_op.IdentityOp,
    )
    kwargs = {}
    if explicit_ratio is not None:
        kwargs["compress_ratio"] = explicit_ratio
    return dsv4_attention.DSv4HybridSelfAttention(
        config=config,
        submodules=submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        pg_collection=pg_collection,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("config_ratio", "explicit_ratio", "expected_ratio"),
    [
        pytest.param(None, None, 4, id="global-list-fallback"),
        pytest.param(128, None, 128, id="layer-config-precedes-global-list"),
        pytest.param(128, 4, 4, id="explicit-argument-precedes-layer-config"),
    ],
)
def test_compress_ratio_resolution_precedence(
    monkeypatch, config_ratio, explicit_ratio, expected_ratio
):
    """Resolve explicit, per-layer, and legacy-list ratios in that priority order."""
    from megatron.core.transformer.experimental_attention_variant.dsv4_layer_config import (
        CSALayerConfig,
    )

    config = _make_config(perform_initialization=False, csa_compress_ratios=[4, 0, 0, 0])
    if config_ratio is not None:
        config = CSALayerConfig.from_config(config)
        config.compress_ratio = config_ratio

    attention = _build_cpu_attention_for_ratio_resolution(
        monkeypatch, config, explicit_ratio=explicit_ratio
    )

    assert attention._dsv4_compress_ratio == expected_ratio


def test_constructor_requires_explicit_process_groups():
    """Production DSv4 construction must not read process groups from global MPU state."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    with pytest.raises(ValueError, match="explicit ProcessGroupCollection"):
        DSv4HybridSelfAttention(config=None, submodules=None, layer_number=1)


def _build_attention(config, layer_number, pg_collection, **kwargs):
    """Instantiate DSv4 attention through HybridModel's static spec."""
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.transformer.spec_utils import build_module

    layer_spec = (
        hybrid_stack_spec.submodules.csa_qk_layernorm_layer
        if config.qk_layernorm
        else hybrid_stack_spec.submodules.csa_layer
    )
    spec = layer_spec.submodules.self_attention
    return build_module(
        spec, config=config, layer_number=layer_number, pg_collection=pg_collection, **kwargs
    )


# ===========================================================================
# Constructor tests
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4HybridAttentionConstructor:
    """Test construction of DSv4HybridSelfAttention in the supported TP=1 configuration."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        yield
        Utils.destroy_model_parallel()

    def test_basic_construction(self):
        """Verify the layer builds and has the expected sub-modules."""
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            DSv4HybridSelfAttention,
        )
        from megatron.core.transformer.identity_op import IdentityOp

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        config = _make_config()
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(config, layer_number=1, pg_collection=pg)

        assert isinstance(attn, DSv4HybridSelfAttention)
        assert hasattr(attn, 'linear_q_down_proj')
        assert hasattr(attn, 'linear_q_up_proj')
        assert hasattr(attn, 'linear_kv_proj')
        assert hasattr(attn, 'linear_proj')
        assert hasattr(attn, 'linear_o_group_proj')
        assert hasattr(attn, 'core_attention')
        assert isinstance(attn.q_layernorm, IdentityOp)
        assert isinstance(attn.kv_layernorm, IdentityOp)
        assert not any(
            key.startswith(("q_layernorm.", "kv_layernorm.")) for key in attn.state_dict()
        )

    def test_latent_norm_epsilon_is_scoped_to_q_and_kv_latents(self):
        """The dedicated epsilon must not change the compressor norm."""
        config = _make_config(
            layernorm_epsilon=1e-5,
            attention_latent_norm_epsilon=1e-6,
            qk_layernorm=True,
            csa_compress_ratios=[4, 4, 128, 4],
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(config, layer_number=1, pg_collection=pg)

        assert attn.q_layernorm.eps == pytest.approx(1e-6)
        assert attn.kv_layernorm.eps == pytest.approx(1e-6)
        assert attn.state_dict()["q_layernorm.weight"].shape == (config.q_lora_rank,)
        assert attn.state_dict()["kv_layernorm.weight"].shape == (config.v_head_dim,)
        assert attn.core_attention.compressor.norm.eps == pytest.approx(1e-5)

    def test_q_head_dim_equals_v_head_dim(self):
        """q_head_dim must equal v_head_dim for DSv4 hybrid."""
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        config = _make_config()
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(config, layer_number=1, pg_collection=pg)

        assert attn.q_head_dim == config.v_head_dim

    def test_current_main_constructor_kwargs(self):
        """Current TransformerLayer forwards module names and pipeline offsets."""
        config = _make_config()
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(
            config,
            layer_number=1,
            pg_collection=pg,
            pp_layer_offset=0,
            name="decoder.layers.0.self_attention",
        )

        assert attn._pp_layer_offset == 0

    def test_missing_hybrid_mtp_ratio_fails_with_layer_context(self):
        """A multi-layer MTP tail should fail clearly instead of raising a bare IndexError."""
        config = _make_config(num_layers=2, mtp_num_layers=1, csa_compress_ratios=[0, 4, 128])
        config.csa_compress_ratios = config.csa_compress_ratios[:2]
        pg = ProcessGroupCollection.use_mpu_process_groups()

        with pytest.raises(ValueError, match="MTP layer 1.*requires at least 3 entries"):
            _build_attention(config, layer_number=1, pg_collection=pg, is_mtp_layer=True)

    @pytest.mark.parametrize("layer_number", [1, 2, 3, 4])
    def test_rope_base_varies_with_compress_ratio(self, layer_number):
        """Layers with compress_ratio > 1 should use csa_compress_rotary_base."""
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        ratios = [0, 4, 128, 4]
        config = _make_config(csa_compress_ratios=ratios)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(config, layer_number=layer_number, pg_collection=pg)

        ratio = ratios[layer_number - 1]
        if ratio > 1:
            expected_base = config.csa_compress_rotary_base
        else:
            expected_base = config.rotary_base

        # inv_freq is derived from rotary_base; verify the correct base was used
        dim = config.qk_pos_emb_head_dim
        recomputed_inv_freq = 1.0 / (
            expected_base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        assert torch.allclose(
            attn.rotary_pos_emb.inv_freq.cpu(), recomputed_inv_freq, rtol=1e-5, atol=1e-5
        )


# ===========================================================================
# Forward / backward tests
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4HybridAttentionForwardBackward:
    """Test forward and backward passes of DSv4HybridSelfAttention."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        cls = request.cls
        cls.config = _make_config(dsa_indexer_loss_coeff=1.0)
        cls.pg = ProcessGroupCollection.use_mpu_process_groups()

        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("layer_number", [1, 2, 3, 4])
    def test_forward_output_shape(self, layer_number):
        """Forward should produce [sq, b, hidden_size] output."""
        seq_len = 256
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(
            self.config, layer_number=layer_number, pg_collection=self.pg
        ).cuda()

        hidden = torch.randn(
            seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
        ).cuda()

        output, bias = attn(hidden_states=hidden, attention_mask=None)

        assert output.shape == (seq_len, batch_size, self.config.hidden_size)
        assert output.dtype == torch.bfloat16
        assert not torch.isnan(output).any()

    @pytest.mark.parametrize("layer_number", [1, 2])
    def test_backward_gradient_flow(self, layer_number):
        """Backward should produce gradients for all trainable parameters."""
        seq_len = 256
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(
            self.config, layer_number=layer_number, pg_collection=self.pg
        ).cuda()
        attn.train()

        hidden = (
            torch.randn(seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16)
            .cuda()
            .requires_grad_(True)
        )

        output, bias = attn(hidden_states=hidden, attention_mask=None)
        loss = output.sum()
        loss.backward()

        assert hidden.grad is not None, "No gradient on hidden_states"
        for name, param in attn.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for parameter {name}"

    def test_eval_mode(self):
        """Forward should work in eval mode."""
        seq_len = 128
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(self.config, layer_number=1, pg_collection=self.pg).cuda()
        attn.eval()

        hidden = torch.randn(
            seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
        ).cuda()

        with torch.no_grad():
            output, bias = attn(hidden_states=hidden, attention_mask=None)

        assert output.shape == (seq_len, batch_size, self.config.hidden_size)
        assert not torch.isnan(output).any()

    def test_different_seq_lengths(self):
        """Forward should handle various sequence lengths."""
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(self.config, layer_number=2, pg_collection=self.pg).cuda()

        for seq_len in [64, 128, 256]:
            hidden = torch.randn(
                seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
            ).cuda()
            output, bias = attn(hidden_states=hidden, attention_mask=None)
            assert output.shape == (seq_len, batch_size, self.config.hidden_size)


# ===========================================================================
# get_query_key_value_tensors tests
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4HybridQKV:
    """Test get_query_key_value_tensors internals."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        cls = request.cls
        cls.config = _make_config()
        cls.pg = ProcessGroupCollection.use_mpu_process_groups()

        yield
        Utils.destroy_model_parallel()

    def test_qkv_shapes(self):
        """Query, key, value should have correct shapes."""
        seq_len = 64
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(self.config, layer_number=1, pg_collection=self.pg).cuda()
        hidden = torch.randn(
            seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
        ).cuda()

        q, k, v, q_compressed, kv_compressed = attn.get_query_key_value_tensors(hidden)

        n_heads = self.config.num_attention_heads
        v_dim = self.config.v_head_dim

        assert q.shape == (seq_len, batch_size, n_heads, v_dim)
        # key and value are single-head (MQA-style) with an extra head dim
        assert k.shape[-1] == v_dim
        assert v.shape[-1] == v_dim

    def test_key_equals_value(self):
        """In the wkv path, key and value should be the same tensor."""
        seq_len = 64
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(self.config, layer_number=1, pg_collection=self.pg).cuda()
        hidden = torch.randn(
            seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
        ).cuda()

        q, k, v, _, _ = attn.get_query_key_value_tensors(hidden)
        assert torch.equal(k, v), "key and value should be identical in wkv path"


# ===========================================================================
# Grouped output projection tests
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4HybridGroupedOutput:
    """Test that grouped output projection (wo_a) parameters are created."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        yield
        Utils.destroy_model_parallel()

    def test_o_group_proj_shape(self):
        """linear_o_group_proj should have the correct shape."""
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        output_projection_groups = 8
        output_projection_lora_rank = 64
        config = _make_config(
            output_projection_groups=output_projection_groups,
            output_projection_lora_rank=output_projection_lora_rank,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        attn = _build_attention(config, layer_number=1, pg_collection=pg)

        expected_out = output_projection_groups * output_projection_lora_rank
        expected_in = (config.v_head_dim * config.num_attention_heads) // output_projection_groups
        weight = attn._linear_o_group_proj_weight
        expected_shape = (expected_out, expected_in)
        assert weight.shape == expected_shape
        assert weight.requires_grad

    def test_grouped_projection_checkpoint_compatibility(self):
        """Native and batched storage share plain and distributed checkpoint keys/layouts."""
        from megatron.core.dist_checkpointing.mapping import ShardedTensor
        from megatron.core.optimizer.emerging_optimizers import _is_muon_excluded
        from megatron.core.optimizer.layer_wise_optimizer import is_managed_by_layer_wise_optimizer
        from megatron.core.transformer.spec_utils import build_module

        config = _make_config()
        pg = ProcessGroupCollection.use_mpu_process_groups()
        spec = _make_attention_spec(config)
        spec.submodules = replace(spec.submodules, linear_o_group_proj=None)
        native = build_module(spec, config=config, layer_number=1, pg_collection=pg)
        spec.submodules = replace(spec.submodules, linear_o_group_proj=_ReferenceBatchedLinear)
        batched = build_module(spec, config=config, layer_number=1, pg_collection=pg)
        legacy = native.state_dict()
        batched.load_state_dict(legacy, strict=True)
        restored = batched.state_dict()
        assert restored.keys() == legacy.keys()
        assert restored['linear_o_group_proj'].shape == legacy['linear_o_group_proj'].shape
        torch.testing.assert_close(restored['linear_o_group_proj'], legacy['linear_o_group_proj'])
        native.load_state_dict(restored, strict=True)
        assert (
            len([n for n, _ in batched.named_parameters() if n.startswith('linear_o_group_proj')])
            == 1
        )
        inputs = torch.randn(
            3,
            2,
            config.output_projection_groups,
            batched._linear_o_group_proj_weight.size(-1),
            dtype=config.params_dtype,
        )
        torch.testing.assert_close(
            batched._apply_linear_o_group_proj(inputs), native._apply_linear_o_group_proj(inputs)
        )

        sharded = batched.sharded_state_dict(
            'attn.', ((0, 2, 6),), metadata={'dp_cp_group': pg.dp_cp}
        )
        shard = sharded['attn.linear_o_group_proj']
        assert isinstance(shard, ShardedTensor)
        assert not _is_muon_excluded(batched._linear_o_group_proj_weight)
        assert is_managed_by_layer_wise_optimizer(batched._linear_o_group_proj_weight)
        assert shard.local_shape == legacy['linear_o_group_proj'].shape
        assert shard.global_shape == (6, *legacy['linear_o_group_proj'].shape)
        assert shard.global_offset == (2, 0, 0)
        torch.testing.assert_close(shard.data, batched._linear_o_group_proj_weight)

    def test_native_grouped_projection_bmm_matches_einsum(self, monkeypatch):
        """MCORE_DSV4_GROUP_PROJ_BMM: a built module's native (non-TE) grouped projection runs as
        strided-batched GEMMs with einsum's output and input/weight gradients, bit for bit."""
        from megatron.core.transformer.experimental_attention_variant import (
            deepseek_v4_hybrid_attention as dsv4_attention,
        )
        from megatron.core.transformer.spec_utils import build_module
        from tests.unit_tests.determinism.kernels.harness import bytes_equal

        torch.manual_seed(_SEED)
        config = _make_config()
        pg = ProcessGroupCollection.use_mpu_process_groups()
        spec = _make_attention_spec(config)
        spec.submodules = replace(spec.submodules, linear_o_group_proj=None)
        native = build_module(spec, config=config, layer_number=1, pg_collection=pg).cuda()
        weight = native._linear_o_group_proj_weight
        groups, rank = config.output_projection_groups, config.output_projection_lora_rank
        inputs = torch.randn(48, 2, groups, weight.size(-1), device='cuda', dtype=torch.bfloat16)
        upstream = torch.randn(48, 2, groups, rank, device='cuda', dtype=torch.bfloat16)
        calls = []
        apply = dsv4_attention._GroupedProjectionBMM.apply

        def counted_apply(*args):
            calls.append(args[0].shape)
            return apply(*args)

        monkeypatch.setattr(dsv4_attention._GroupedProjectionBMM, 'apply', counted_apply)
        results = []
        for switch in (False, True):
            monkeypatch.setattr(dsv4_attention, '_GROUP_PROJ_BMM', switch)
            x = inputs.clone().requires_grad_()
            weight.grad = None
            output = native._apply_linear_o_group_proj(x)
            output.backward(upstream)
            results.append((output.detach(), x.grad, weight.grad))
        assert len(calls) == 1
        einsum, bmm = results
        for name, got, want in zip(('output', 'input grad', 'weight grad'), bmm, einsum):
            assert bytes_equal(got, want), name

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize(
        "mxfp8,quantized_weight,accumulate",
        [(False, False, False), (False, False, True), (True, False, True), (True, True, True)],
    )
    def test_te_batched_projection_forward_backward(
        self, monkeypatch, mxfp8, quantized_weight, accumulate
    ):
        """Check the real TE operation, parameter layout, and repeated main-grad accumulation."""
        from megatron.core.transformer.experimental_attention_variant.dsv4_batched_linear import (
            DSv4BatchedLinear,
        )

        if DSv4BatchedLinear is None:
            pytest.skip('Installed TE does not provide BatchedLinear')
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import Format, MXFP8BlockScaling

        from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact

        monkeypatch.setenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', '0')
        recipe = (
            MXFP8BlockScaling(fp8_format=Format.E4M3, backward_override=None) if mxfp8 else None
        )
        if mxfp8:
            available, reason = te.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
        groups, width, rank = 8, 128, 64
        with te.quantized_model_init(
            enabled=quantized_weight,
            recipe=recipe,
            preserve_high_precision_init_val=quantized_weight,
        ):
            module = DSv4BatchedLinear(
                groups,
                width,
                rank,
                device='cuda',
                dtype=torch.bfloat16,
                bias=False,
                accumulate_into_main_grad=accumulate,
                save_original_input=True,
            )
        weight = module.weight
        assert weight.shape == (groups * rank, width)
        if quantized_weight:
            from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import (
                MXFP8TensorStorage,
            )

            from megatron.core.transformer.experimental_attention_variant.dsv4_batched_linear import (
                _GroupedWeightView,
            )

            # TE's operation fuser invokes op_forward with grad mode disabled.
            # Its MXFP8 custom view must retain the owner's trainability there.
            with torch.no_grad():
                grouped = _GroupedWeightView(module).weight
                assert grouped.requires_grad == weight.requires_grad
            assert isinstance(weight, MXFP8TensorStorage)
            assert weight.get_high_precision_init_val().shape == weight.shape
            assert isinstance(grouped, MXFP8TensorStorage)
            assert grouped.shape == (groups, rank, width)
            for field in (
                '_rowwise_data',
                '_columnwise_data',
                '_rowwise_scale_inv',
                '_columnwise_scale_inv',
            ):
                original, view = getattr(weight, field), getattr(grouped, field)
                assert (original is None) == (view is None)
                if original is not None:
                    assert original.data_ptr() == view.data_ptr()
        reference_weight = (
            torch.empty(groups, rank, width, device='cuda', dtype=torch.bfloat16)
            .uniform_(-0.25, 0.25)
            .requires_grad_(True)
        )
        with torch.no_grad():
            weight.copy_(reference_weight.reshape_as(weight))
        if accumulate:
            weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
            weight.grad_added_to_main_grad = False
        tolerances = dict(rtol=0.125, atol=0.0675) if mxfp8 else dict(rtol=0.016, atol=1e-5)
        for _ in range(2):
            inputs = (
                torch.empty(4, 8, groups, width, device='cuda', dtype=torch.bfloat16)
                .uniform_(-0.25, 0.25)
                .requires_grad_(True)
            )
            reference_inputs = inputs.detach().clone().requires_grad_(True)
            reference = torch.einsum('...gd,grd->...gr', reference_inputs, reference_weight)
            grad = torch.empty_like(reference).uniform_(-0.25, 0.25)
            reference.backward(grad)
            with te.autocast(enabled=mxfp8, recipe=recipe):
                output = module(inputs)
            output.backward(grad)
            assert module.weight is weight
            weight_grad = weight.main_grad if accumulate else weight.grad
            for actual, expected in (
                (output, reference),
                (inputs.grad, reference_inputs.grad),
                (weight_grad.view_as(reference_weight), reference_weight.grad),
            ):
                torch.testing.assert_close(actual, expected, check_dtype=False, **tolerances)

        class AutocastProjection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = module

            def forward(self, value):
                with te.autocast(enabled=mxfp8, recipe=recipe):
                    return self.projection(value)

        assert_module_replays_bit_exact(
            AutocastProjection(),
            (inputs.detach().requires_grad_(True),),
            replays=3,
            grad_output=grad,
            contention=True,
            what='DSv4 BatchedLinear',
        )


# ===========================================================================
# apply_rope_fusion tests
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4HybridRopeFusion:
    """Test that apply_rope_fusion=True works for both yarn and non-yarn layers.

    DSv4 Hybrid uses YarnRotaryEmbedding for layers with compress_ratio > 1
    and standard RotaryEmbedding for layers with compress_ratio <= 1. The
    fused RoPE path must obtain cos/sin from both embedding classes via
    get_cached_cos_sin.

    compress_ratios=[0, 4, 128, 4]: layer 1 has ratio 0 (standard
    RotaryEmbedding), layers 2-4 have ratio > 1 (YarnRotaryEmbedding).
    """

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        cls = request.cls
        cls.pg = ProcessGroupCollection.use_mpu_process_groups()

        yield
        Utils.destroy_model_parallel()

    def test_rope_fusion_forward_backward_parity(self):
        """Fused RoPE forward/backward succeeds and matches the unfused path."""
        seq_len = 128
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)
        fused_config = _make_config(apply_rope_fusion=True)
        attn_fused = _build_attention(fused_config, layer_number=4, pg_collection=self.pg).cuda()
        attn_fused.train()

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)
        unfused_config = _make_config(apply_rope_fusion=False)
        attn_unfused = _build_attention(
            unfused_config, layer_number=4, pg_collection=self.pg
        ).cuda()
        attn_unfused.train()

        hidden = torch.randn(
            seq_len, batch_size, fused_config.hidden_size, dtype=torch.bfloat16
        ).cuda()

        out_fused, _ = attn_fused(hidden_states=hidden, attention_mask=None)
        out_unfused, _ = attn_unfused(hidden_states=hidden, attention_mask=None)

        assert out_fused.shape == (seq_len, batch_size, fused_config.hidden_size)
        assert torch.isfinite(out_fused).all()
        # The remaining difference is bf16 accumulation order between the fused
        # Triton kernel and eager PyTorch operations.
        torch.testing.assert_close(out_fused, out_unfused, atol=3e-2, rtol=3e-2)

        hidden_fused = hidden.detach().clone().requires_grad_(True)
        hidden_unfused = hidden.detach().clone().requires_grad_(True)

        attn_fused(hidden_states=hidden_fused, attention_mask=None)[0].sum().backward()
        attn_unfused(hidden_states=hidden_unfused, attention_mask=None)[0].sum().backward()

        assert hidden_fused.grad is not None
        for name, param in attn_fused.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for parameter {name}"


class _PassThroughOffload:
    """Offloading interface stand-in: only the offload configuration flag matters here."""

    def __init__(self, _offload, tensor, _name):
        self.tensor = tensor

    def __enter__(self):
        return self.tensor

    def __exit__(self, *_args):
        return False

    def group_offload(self, tensor, **_kwargs):
        return tensor


@pytest.mark.parametrize("o_inplace", [False, True], ids=["o-inplace-off", "o-inplace-on"])
@pytest.mark.parametrize("projection", ["legacy", "batched_linear", "offloaded_core"])
@pytest.mark.parametrize("packed", [False, True])
def test_output_rope_is_delegated_to_fused_core_once(monkeypatch, packed, projection, o_inplace):
    """The fused core owns output rotation; the outer projection must not rotate twice.

    Only the legacy grouped projection without offloaded core attention lets the attention
    backward overwrite its saved output (MCORE_OUTPUT_ROPE_O_INPLACE). Elsewhere the switch
    keeps the default path and says why (once per process and reason).
    """
    from types import SimpleNamespace
    from unittest.mock import Mock

    from megatron.core.ops.attention.csa import output_rope as output_rope_ops
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as hybrid,
    )

    if projection == "offloaded_core":
        monkeypatch.setattr(hybrid, "off_interface", _PassThroughOffload)
    monkeypatch.setattr(output_rope_ops, "OUTPUT_ROPE_O_INPLACE", o_inplace)
    unused = []
    monkeypatch.setattr(hybrid, "_warn_output_rope_o_inplace_unused", unused.append)

    batch = 1 if packed else 2
    hidden = torch.randn(4, batch, 4, requires_grad=True)
    cu = torch.tensor([0, 1, 4], dtype=torch.int32) if packed else None
    params = (
        PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=3, max_seqlen_kv=3
        )
        if packed
        else None
    )
    cos, sin = torch.ones(4, 2), torch.zeros(4, 2)
    cache = Mock(return_value=(cos, sin))
    observed = []

    def core(query, *_args, out_rope, **_kwargs):
        observed.append(out_rope)
        # Sentinel output stands for a core that has already applied inverse RoPE.
        return query.reshape(4, batch, 4) * 3

    core.use_fused_kernels = True
    monkeypatch.setattr(hybrid, "apply_module", lambda module: module)
    outer_rope = Mock(side_effect=AssertionError("output RoPE applied twice"))
    monkeypatch.setattr(hybrid, "fused_mla_rope_out_of_place", outer_rope)
    model = SimpleNamespace(
        config=SimpleNamespace(
            apply_rope_fusion=True,
            v_head_dim=4,
            qk_pos_emb_head_dim=2,
            output_projection_lora_rank=4,
            dsa_kernel_backend="cudnn",
            deterministic_mode=False,
            attention_cp_layout="contiguous",
            dsv4_version="v4",
        ),
        pg_collection=SimpleNamespace(cp=SimpleNamespace(size=lambda: 1, rank=lambda: 0)),
        rotary_pos_emb=SimpleNamespace(get_cached_cos_sin=cache),
        get_query_key_value_tensors=lambda *_args, **_kwargs: (hidden, hidden, hidden, None, None),
        core_attention=core,
        offload_core_attention=projection == "offloaded_core",
        offload_attn_proj=False,
        training=True,
        recompute_up_proj=False,
        output_projection_local_groups=1,
        linear_o_group_proj=torch.eye(4),
        linear_proj=lambda x: (x, None),
    )
    model._uses_batched_linear = projection == "batched_linear"
    if model._uses_batched_linear:
        # A BatchedLinear stand-in with the identity weight's output.
        model._group_projection_high_precision = False
        model.linear_o_group_proj = torch.nn.Identity()
    model._linear_o_group_proj_weight = model.linear_o_group_proj
    model._apply_linear_o_group_proj = (
        hybrid.DSv4HybridAttention._apply_linear_o_group_proj.__get__(model)
    )
    model._output_projection = hybrid.DSv4HybridAttention._output_projection.__get__(model)
    output, _ = hybrid.DSv4HybridAttention.forward(model, hidden, None, packed_seq_params=params)
    torch.testing.assert_close(output, hidden * 3)
    output.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 3))
    assert len(observed) == 1
    rope = observed[0]
    assert rope.cos is cos and rope.sin is sin
    assert rope.cu_seqlens_q is cu
    assert rope.sbhd_batch_size == (None if packed else batch)
    assert (rope.nope_dim, rope.pos_dim, rope.cp_rank, rope.cp_size) == (2, 2, 0, 1)
    assert rope.backward_may_overwrite_output == (projection == "legacy")
    reasons = {
        "legacy": [],
        "batched_linear": ["the grouped output projection is TE BatchedLinear"],
        "offloaded_core": ["the core attention is offloaded"],
    }
    assert unused == (reasons[projection] if o_inplace else [])
    cache.assert_called_once_with(
        3 if packed else 4, dtype=hidden.dtype, packed_seq=packed, mscale=1.0
    )
    outer_rope.assert_not_called()


def test_output_rope_o_inplace_fallback_is_logged_once_per_reason():
    """MCORE_OUTPUT_ROPE_O_INPLACE's fallback message: one warning per process and reason."""
    import logging

    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as hybrid,
    )

    messages = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger(hybrid.__name__)
    handler, level = _Collect(level=logging.WARNING), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    hybrid._warn_output_rope_o_inplace_unused.cache_clear()
    try:
        for reason in ("first reason", "first reason", "second reason"):
            hybrid._warn_output_rope_o_inplace_unused(reason)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        hybrid._warn_output_rope_o_inplace_unused.cache_clear()
    assert len(messages) == 2
    assert all("MCORE_OUTPUT_ROPE_O_INPLACE has no effect" in message for message in messages)
    assert "first reason" in messages[0] and "second reason" in messages[1]


# ===========================================================================
# MCORE_DSV4_WQB_WGRAD_OVERLAP
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4WqbWgradOverlap:
    """With MCORE_DSV4_WQB_WGRAD_OVERLAP a built attention module opts in its query up-projection
    (wq_b) and nothing else: in its backward exactly one GEMM, wq_b's wgrad into its FP32
    main_grad, runs on te_wgrad_overlap's side stream, and its result is bit-identical to TE's
    GEMM on the same inputs on the backward stream. The module's backward is not deterministic
    run to run (its native attention core), so the module is not compared with the switch off as
    a whole; tests/unit_tests/extension/test_te_wgrad_overlap.py does that for TE layers."""

    @pytest.fixture(autouse=True)
    def setup_method(self, monkeypatch):
        import importlib

        from megatron.core.extensions import te_wgrad_overlap

        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
        # Records the current function, so that teardown removes the wrappers installed here.
        monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
        self.general_gemm = linear_module.general_gemm
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        yield
        Utils.destroy_model_parallel()

    def _run(self, monkeypatch, overlap):
        """Forward and backward of one attention layer. Returns the opted-in modules, the GEMM
        calls (layout, output buffer pointer, stream), copies of the operands and arguments of
        the side-stream GEMMs, and the module."""
        import importlib

        from megatron.core.extensions import te_wgrad_overlap
        from megatron.core.transformer.experimental_attention_variant import (
            deepseek_v4_hybrid_attention as dsv4_attention,
        )

        calls, side_operands = [], []
        linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
        # Each run spies on TE's own function (an earlier run's spy, or the wrapper enable()
        # installed around it, would record into that run's lists too).
        general_gemm = self.general_gemm

        def spy(A, B, *args, **kwargs):
            out = kwargs.get("out")
            stream = torch.cuda.current_stream()
            calls.append(
                (
                    kwargs.get("layout", "TN"),
                    out.data_ptr() if isinstance(out, torch.Tensor) else None,
                    stream,
                )
            )
            side = te_wgrad_overlap._SIDE_STREAMS.get(torch.cuda.current_device())
            if stream == side:
                side_operands.append((A.detach().clone(), B.detach().clone(), dict(kwargs)))
            return general_gemm(A, B, *args, **kwargs)

        monkeypatch.setattr(linear_module, "general_gemm", spy)
        monkeypatch.setattr(dsv4_attention, "_WQB_WGRAD_OVERLAP", overlap)
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)
        config = _make_config(gradient_accumulation_fusion=True)
        attn = _build_attention(
            config, layer_number=1, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        attn.train()
        enabled = [
            name
            for name, module in attn.named_modules()
            if getattr(module, te_wgrad_overlap.ENABLED_ATTR, None) is not None
        ]
        for param in attn.parameters():
            param.main_grad = torch.zeros(param.shape, dtype=torch.float32, device="cuda")
            param.grad_added_to_main_grad = False
        generator = torch.Generator(device="cuda").manual_seed(_SEED)
        hidden = (
            torch.randn(256, 2, config.hidden_size, device="cuda", generator=generator)
            .to(torch.bfloat16)
            .requires_grad_(True)
        )
        calls.clear()
        output, _ = attn(hidden_states=hidden, attention_mask=None)
        grad_output = torch.randn(output.shape, device="cuda", generator=generator)
        output.backward(grad_output.to(output.dtype))
        torch.cuda.synchronize()
        assert te_wgrad_overlap._current_scope() is None
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        return enabled, calls, side_operands, attn

    def test_off_leaves_every_gemm_on_the_backward_stream(self, monkeypatch):
        enabled, calls, side_operands, _ = self._run(monkeypatch, overlap=False)
        assert enabled == [] and side_operands == []
        main = torch.cuda.current_stream()
        assert calls and all(stream == main for _, _, stream in calls)

    def test_on_moves_only_the_wq_b_wgrad(self, monkeypatch):
        from megatron.core.extensions import te_wgrad_overlap

        enabled, calls, side_operands, attn = self._run(monkeypatch, overlap=True)
        assert enabled == ["linear_q_up_proj"]
        main = torch.cuda.current_stream()
        side = te_wgrad_overlap._SIDE_STREAMS[torch.cuda.current_device()]
        main_grad = attn.linear_q_up_proj.weight.main_grad
        moved = [(layout, out) for layout, out, stream in calls if stream == side]
        assert moved == [("NT", main_grad.data_ptr())]
        assert all(stream in (main, side) for _, _, stream in calls)
        # The side-stream wgrad accumulated into a zeroed main_grad; TE's GEMM on the same
        # operands on the backward stream gives the same bits.
        ((A, B, kwargs),) = side_operands
        reference = torch.zeros_like(main_grad)
        self.general_gemm(A, B, **{**kwargs, "out": reference})
        torch.cuda.synchronize()
        assert torch.count_nonzero(main_grad) > 0
        assert torch.equal(reference, main_grad)
