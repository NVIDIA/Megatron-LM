# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.dist_checkpointing.optimizer import get_param_id_to_sharded_param_map
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    import transformer_engine.common.recipe as te_recipe
    import transformer_engine.pytorch as te_pytorch
    from transformer_engine.pytorch.tensor import QuantizedTensor as TEQuantizedTensor
else:
    te_recipe = None
    te_pytorch = None
    TEQuantizedTensor = None

try:
    from fast_hadamard_transform import hadamard_transform as _hadamard_transform

    HAVE_HADAMARD = True
except ImportError:
    HAVE_HADAMARD = False
    _hadamard_transform = None

pytestmark = pytest.mark.single_rank

_SEED = 42


def _get_te_batched_linear():
    """Return TE's batched-linear operation when supported by the installed version."""
    te_ops = getattr(te_pytorch, "ops", None)
    return getattr(te_ops, "BatchedLinear", None)


class _CpuProjectionStub(IdentityOp):
    """Constructor-only linear stub with a weight for the fused-projection Muon tags."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = torch.nn.Parameter(torch.empty(1))
        self.pg_collection = kwargs.get("pg_collection")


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


def test_config_rejects_dynamic_context_parallel():
    """DSv4 has no dynamic context parallelism path yet."""
    with pytest.raises(ValueError, match="DSv4 dynamic context parallelism is not supported"):
        _make_config(dynamic_context_parallel=True, max_seqlen_per_dp_cp_rank=4096)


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


def test_grouped_output_projection_respects_cpu_initialization(monkeypatch):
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

    assert attention.linear_o_group_proj.device.type == "cpu"


def _einsum_grouped_output_projection(x, weight, groups):
    """Reference: the einsum formulation the copy-free projection replaces."""
    x4 = x.view(x.size(0), x.size(1), groups, -1)
    w3 = weight.view(groups, -1, x4.size(-1))
    y = torch.einsum("...gd,grd->...gr", x4, w3)
    return y.reshape(*y.shape[:-2], -1)


def _grouped_output_projection_and_grads(fn, x, weight, grad_y, groups):
    x = x.detach().clone().requires_grad_()
    weight = weight.detach().clone().requires_grad_()
    y = fn(x, weight, groups)
    y.backward(grad_y)
    return y.detach(), x.grad, weight.grad


@pytest.mark.parametrize("contiguous_x", [True, False])
@pytest.mark.parametrize("contiguous_grad", [True, False])
def test_grouped_output_projection_matches_einsum(contiguous_x, contiguous_grad):
    """Output and both gradients match the einsum path, including strided inputs."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )

    _GroupedOutputProjection = dsv4_attention._GroupedOutputProjection

    s, b, groups, d, r = 6, 2, 4, 5, 3
    gen = torch.Generator().manual_seed(0)
    if contiguous_x:
        x = torch.randn(s, b, groups * d, dtype=torch.float64, generator=gen)
    else:
        x = torch.randn(b, s, groups * d, dtype=torch.float64, generator=gen).transpose(0, 1)
    weight = torch.randn(groups * r, d, dtype=torch.float64, generator=gen)
    if contiguous_grad:
        grad_y = torch.randn(s, b, groups * r, dtype=torch.float64, generator=gen)
    else:
        grad_y = torch.randn(b, s, groups * r, dtype=torch.float64, generator=gen).transpose(0, 1)

    ref = _grouped_output_projection_and_grads(
        _einsum_grouped_output_projection, x, weight, grad_y, groups
    )
    out = _grouped_output_projection_and_grads(
        _GroupedOutputProjection.apply, x, weight, grad_y, groups
    )
    for name, got, want in zip(("y", "grad_x", "grad_w"), out, ref):
        assert got.shape == want.shape, name
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grouped_output_projection_bf16_cuda_accuracy_and_determinism():
    """BF16 GEMMs on GPU: as accurate as einsum against FP32, and bit-identical across runs."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )

    _GroupedOutputProjection = dsv4_attention._GroupedOutputProjection

    s, b, groups, d, r = 256, 1, 8, 512, 128
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(s, b, groups * d, device="cuda", generator=gen).to(torch.bfloat16)
    weight = (torch.randn(groups * r, d, device="cuda", generator=gen) * d**-0.5).to(torch.bfloat16)
    grad_y = torch.randn(s, b, groups * r, device="cuda", generator=gen).to(torch.bfloat16)

    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        fp32 = _grouped_output_projection_and_grads(
            _einsum_grouped_output_projection, x.float(), weight.float(), grad_y.float(), groups
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    ref = _grouped_output_projection_and_grads(
        _einsum_grouped_output_projection, x, weight, grad_y, groups
    )
    out = _grouped_output_projection_and_grads(
        _GroupedOutputProjection.apply, x, weight, grad_y, groups
    )
    again = _grouped_output_projection_and_grads(
        _GroupedOutputProjection.apply, x, weight, grad_y, groups
    )

    def rel_err(a, want):
        return ((a.float() - want).norm() / want.norm()).item()

    for name, got, base, want, rerun in zip(("y", "grad_x", "grad_w"), out, ref, fp32, again):
        assert torch.equal(got, rerun), f"{name} is not deterministic"
        assert rel_err(got, want) <= 1.05 * rel_err(base, want) + 1e-6, name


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
        _make_config(context_parallel_size=2, attention_cp_layout="zigzag")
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
@pytest.mark.parametrize("layer_number", [1, 2])
def test_mla_up_proj_recompute_replays_custom_recipe(layer_number):
    """mla_up_proj recompute must replay the up-projections under the forward's custom recipe.

    With only ``custom_recipe`` set, ``config.fp8`` and ``config.fp4`` are unset. If the
    up-projection checkpoint were configured from those flags, backward would replay the
    projections without the recipe, so the recomputed query/key/value would differ from the
    ones the forward pass used. Enabling mla_up_proj also changes the core-attention path,
    so instead of comparing against a model without recompute, compare each checkpointed
    projection's backward replay with its own forward output.
    """
    from megatron.core.quantization.context import get_quantization_context
    from tests.unit_tests.test_custom_recipe import TEST_FACTORY_PATH, _skip_unless_fp8_available

    _skip_unless_fp8_available()
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        config = _make_config(
            custom_recipe=TEST_FACTORY_PATH,
            recompute_granularity="selective",
            recompute_modules=["mla_up_proj"],
        )
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)
        attn = _build_attention(
            config,
            layer_number=layer_number,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attn = attn.cuda().train()
        assert attn.recompute_up_proj is True

        # These projections run inside the up-projection checkpoint: once in forward and
        # once more when backward rebuilds the discarded query/key/value.
        replayed = {"linear_q_up_proj": [], "linear_kv_proj": []}
        handles = [
            getattr(attn, name).register_forward_hook(
                lambda module, args, output, calls=calls: calls.append(
                    (output[0] if isinstance(output, tuple) else output).detach().clone()
                )
            )
            for name, calls in replayed.items()
        ]
        try:
            hidden = torch.randn(
                128, 2, config.hidden_size, dtype=torch.bfloat16, device="cuda"
            ).requires_grad_(True)
            # The enclosing transformer layer supplies the forward quantization context.
            with get_quantization_context(config):
                output, _ = attn(hidden_states=hidden, attention_mask=None)
            output.float().sum().backward()
        finally:
            for handle in handles:
                handle.remove()

        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        for name, calls in replayed.items():
            assert len(calls) == 2, f"{name} ran {len(calls)} times; expected forward + recompute"
            forward_output, recomputed_output = calls
            # Same inputs and the same quantizers, so the replay must be bitwise identical.
            torch.testing.assert_close(
                recomputed_output,
                forward_output,
                atol=0,
                rtol=0,
                msg=f"{name} was recomputed without the forward's custom recipe",
            )
    finally:
        Utils.destroy_model_parallel()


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

        expected_in = (config.v_head_dim * config.num_attention_heads) // output_projection_groups
        weight = attn._linear_o_group_proj_weight
        expected_shape = (output_projection_groups * output_projection_lora_rank, expected_in)
        assert weight.shape == expected_shape
        assert weight.requires_grad
        if attn._uses_te_batched_linear:
            assert attn.linear_o_group_proj.save_original_input

    @pytest.mark.parametrize(
        "quantized_weight", [False, True], ids=["bf16", "mxfp8_quantized_weight"]
    )
    def test_o_group_proj_legacy_checkpoint_compatibility(self, quantized_weight):
        """Legacy 2D checkpoints should load into BF16 and quantized weights."""
        if _get_te_batched_linear() is None:
            pytest.skip("Transformer Engine BatchedLinear is not available")

        recipe = None
        if quantized_weight:
            available, reason = te_pytorch.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
            recipe = te_recipe.MXFP8BlockScaling(
                fp8_format=te_recipe.Format.E4M3, backward_override=None
            )

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        config = _make_config(output_projection_groups=8, output_projection_lora_rank=64)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        legacy_attn = _build_attention(config, layer_number=1, pg_collection=pg)
        runtime_weight = legacy_attn._linear_o_group_proj_weight.detach().clone()
        checkpoint_shape = (
            config.output_projection_groups * config.output_projection_lora_rank,
            legacy_attn._linear_o_group_proj_weight.size(-1),
        )

        state_dict = legacy_attn.state_dict()
        assert state_dict["linear_o_group_proj"].shape == checkpoint_shape
        assert "linear_o_group_proj.weight" not in state_dict
        assert "linear_o_group_proj._extra_state" not in state_dict

        init_context = (
            te_pytorch.quantized_model_init(enabled=True, recipe=recipe)
            if quantized_weight
            else nullcontext()
        )
        with init_context:
            reloaded_attn = _build_attention(config, layer_number=1, pg_collection=pg)
        incompatible_keys = reloaded_attn.load_state_dict(state_dict)
        assert not incompatible_keys.missing_keys
        assert not incompatible_keys.unexpected_keys
        reloaded_weight = reloaded_attn._linear_o_group_proj_weight
        assert (isinstance(reloaded_weight, TEQuantizedTensor)) == quantized_weight
        assert reloaded_weight.shape == runtime_weight.shape
        tolerances = {"rtol": 0.125, "atol": 0.0675} if quantized_weight else {}
        # MXFP8 quantization runs on GPU, so a quantized reload lands on CUDA even though the
        # BF16 reference was built with use_cpu_initialization.
        torch.testing.assert_close(
            reloaded_weight, runtime_weight.to(reloaded_weight.device), **tolerances
        )
        reloaded_state_dict = reloaded_attn.state_dict()
        assert reloaded_state_dict["linear_o_group_proj"].shape == checkpoint_shape
        assert "linear_o_group_proj.weight" not in reloaded_state_dict
        assert "linear_o_group_proj._extra_state" not in reloaded_state_dict

        sharded_state_dict = reloaded_attn.sharded_state_dict()
        checkpoint_shard = sharded_state_dict["linear_o_group_proj"]
        assert isinstance(checkpoint_shard, ShardedTensor)
        assert checkpoint_shard.data is reloaded_weight
        optim_param_map = get_param_id_to_sharded_param_map(sharded_state_dict, [reloaded_weight])
        assert optim_param_map[0] is checkpoint_shard
        assert checkpoint_shard.local_shape == checkpoint_shape
        assert checkpoint_shard.global_shape == checkpoint_shape
        assert checkpoint_shard.global_offset == (0, 0)

        checkpoint_shard = reloaded_attn.sharded_state_dict(sharded_offsets=((0, 1, 2),))[
            "linear_o_group_proj"
        ]
        assert checkpoint_shard.global_shape == (2, *checkpoint_shape)
        assert checkpoint_shard.global_offset == (1, 0, 0)
        assert checkpoint_shard.prepend_axis_num == 1

    @pytest.mark.parametrize(
        ("use_mxfp8", "quantized_weight"),
        [(False, False), (True, False), (True, True)],
        ids=["bf16", "mxfp8", "mxfp8_quantized_weight"],
    )
    def test_o_group_proj_numerics_and_gradients(self, use_mxfp8, quantized_weight):
        """TE BatchedLinear should match einsum with BF16 and MXFP8 weights."""
        te_batched_linear = _get_te_batched_linear()
        if te_batched_linear is None:
            pytest.skip("Transformer Engine BatchedLinear is not available")
        if use_mxfp8:
            available, reason = te_pytorch.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
            recipe = te_recipe.MXFP8BlockScaling(
                fp8_format=te_recipe.Format.E4M3, backward_override=None
            )
        else:
            recipe = None

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        config = _make_config(output_projection_groups=8, output_projection_lora_rank=64)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        init_context = (
            te_pytorch.quantized_model_init(enabled=True, recipe=recipe)
            if quantized_weight
            else nullcontext()
        )
        with init_context:
            attn = _build_attention(config, layer_number=1, pg_collection=pg)
        # use_cpu_initialization leaves BF16 weights on CPU; training moves them to the GPU
        # before forward, and BatchedLinear requires input and weight on the same device.
        attn = attn.cuda()
        module = attn.linear_o_group_proj
        weight = module.weight
        assert isinstance(module, te_batched_linear)
        assert (isinstance(weight, TEQuantizedTensor)) == quantized_weight
        group_proj_param_names = [
            name for name, param in attn.named_parameters(remove_duplicate=False) if param is weight
        ]
        assert group_proj_param_names == ["linear_o_group_proj.weight"]

        seq_len, batch_size = 4, 8
        in_features = weight.size(-1)
        input_ref = torch.empty(
            seq_len,
            batch_size,
            config.output_projection_groups,
            in_features,
            device="cuda",
            dtype=torch.bfloat16,
        ).uniform_(-0.25, 0.25)
        input_ref.requires_grad_(True)
        input_test = input_ref.detach().clone().requires_grad_(True)

        weight_ref = torch.empty(weight.shape, device="cuda", dtype=torch.bfloat16).uniform_(
            -0.25, 0.25
        )
        with torch.no_grad():
            weight.copy_(weight_ref)
        weight_ref.requires_grad_(True)

        output_ref = torch.einsum(
            "...gd,grd->...gr",
            input_ref,
            weight_ref.view(
                config.output_projection_groups, config.output_projection_lora_rank, -1
            ),
        )
        grad_output = torch.empty_like(output_ref).uniform_(-0.25, 0.25)
        output_ref.backward(grad_output)

        if use_mxfp8:
            with te_pytorch.autocast(enabled=True, recipe=recipe):
                output_test = module(input_test)
        else:
            output_test = module(input_test)
        output_test.backward(grad_output)

        assert module is attn.linear_o_group_proj
        assert module.weight is weight
        assert output_test.shape == output_ref.shape
        if use_mxfp8:
            tolerances = {"rtol": 0.125, "atol": 0.0675}
        else:
            tolerances = {"rtol": 0.016, "atol": 1e-5}
        torch.testing.assert_close(output_test, output_ref, **tolerances)
        torch.testing.assert_close(input_test.grad, input_ref.grad, **tolerances)
        torch.testing.assert_close(weight.grad, weight_ref.grad, **tolerances)

    @pytest.mark.parametrize(
        "quantized_weight", [False, True], ids=["bf16", "mxfp8_quantized_weight"]
    )
    def test_o_group_proj_uses_config_init_method(self, quantized_weight):
        """TE BatchedLinear should initialize BF16 and quantized weights from the config."""
        if _get_te_batched_linear() is None:
            pytest.skip("Transformer Engine BatchedLinear is not available")

        recipe = None
        if quantized_weight:
            available, reason = te_pytorch.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
            recipe = te_recipe.MXFP8BlockScaling(
                fp8_format=te_recipe.Format.E4M3, backward_override=None
            )

        config = _make_config(output_projection_groups=8, output_projection_lora_rank=64)
        config.init_method = lambda weight: torch.nn.init.constant_(weight, 0.25)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        init_context = (
            te_pytorch.quantized_model_init(enabled=True, recipe=recipe)
            if quantized_weight
            else nullcontext()
        )
        with init_context:
            attn = _build_attention(config, layer_number=1, pg_collection=pg)

        weight = attn.linear_o_group_proj.weight
        assert (isinstance(weight, TEQuantizedTensor)) == quantized_weight
        expected = torch.full(weight.shape, 0.25, device=weight.device, dtype=torch.bfloat16)
        tolerances = {"rtol": 0.125, "atol": 0.0675} if quantized_weight else {}
        torch.testing.assert_close(weight, expected, **tolerances)

    @pytest.mark.parametrize("use_quantized_model_init", [False, True], ids=["bf16", "qmi"])
    def test_o_group_proj_falls_back_to_einsum(self, monkeypatch, use_quantized_model_init):
        """Missing TE BatchedLinear should retain a BF16 einsum path."""
        recipe = None
        if use_quantized_model_init:
            available, reason = te_pytorch.is_mxfp8_available(return_reason=True)
            if not available:
                pytest.skip(reason)
            recipe = te_recipe.MXFP8BlockScaling(
                fp8_format=te_recipe.Format.E4M3, backward_override=None
            )

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec

        te_ops = getattr(te_pytorch, "ops", None)
        if te_ops is not None:
            monkeypatch.delattr(te_ops, "BatchedLinear", raising=False)
        # HybridModel's static spec resolves BatchedLinear once at import time.
        for layer_spec in (
            hybrid_stack_spec.submodules.csa_layer,
            hybrid_stack_spec.submodules.csa_qk_layernorm_layer,
        ):
            monkeypatch.setattr(
                layer_spec.submodules.self_attention.submodules, "linear_o_group_proj", None
            )
        config = _make_config(output_projection_groups=8, output_projection_lora_rank=64)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        init_context = (
            te_pytorch.quantized_model_init(
                enabled=True, recipe=recipe, preserve_high_precision_init_val=True
            )
            if use_quantized_model_init
            else nullcontext()
        )
        with pytest.warns(UserWarning, match="upgrade Transformer Engine.*performance regression"):
            with init_context:
                attn = _build_attention(config, layer_number=1, pg_collection=pg)
        attn = attn.cuda()  # use_cpu_initialization leaves the weights on CPU
        assert not attn._uses_te_batched_linear
        weight = attn._linear_o_group_proj_weight
        assert weight is attn.linear_o_group_proj
        assert not isinstance(weight, TEQuantizedTensor)
        checkpoint_shape = (
            config.output_projection_groups * config.output_projection_lora_rank,
            (config.v_head_dim * config.num_attention_heads) // config.output_projection_groups,
        )
        assert weight.shape == checkpoint_shape
        assert "linear_o_group_proj" in attn.state_dict()
        assert "linear_o_group_proj.weight" not in attn.state_dict()
        sharded_weight = attn.sharded_state_dict()["linear_o_group_proj"]
        assert isinstance(sharded_weight, ShardedTensor)
        assert sharded_weight.data is weight
        assert sharded_weight.local_shape == checkpoint_shape
        assert sharded_weight.global_shape == checkpoint_shape

        seq_len, batch_size = 4, 8
        in_features = weight.size(-1)
        input_ref = torch.empty(
            seq_len,
            batch_size,
            config.output_projection_groups,
            in_features,
            device="cuda",
            dtype=torch.bfloat16,
        ).uniform_(-0.25, 0.25)
        input_ref.requires_grad_(True)
        input_test = input_ref.detach().clone().requires_grad_(True)
        weight_ref = weight.detach().clone().requires_grad_(True)

        output_ref = torch.einsum(
            "...gd,grd->...gr",
            input_ref,
            weight_ref.reshape(
                config.output_projection_groups, config.output_projection_lora_rank, -1
            ),
        )
        output_test = attn._apply_linear_o_group_proj(input_test)
        grad_output = torch.empty_like(output_ref).uniform_(-0.25, 0.25)
        output_ref.backward(grad_output)
        output_test.backward(grad_output)

        torch.testing.assert_close(output_test, output_ref)
        torch.testing.assert_close(input_test.grad, input_ref.grad)
        torch.testing.assert_close(weight.grad, weight_ref.grad)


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


@pytest.mark.parametrize("packed", [False, True])
def test_output_rope_is_delegated_to_fused_core_once(monkeypatch, packed):
    """The fused core owns output rotation; the outer projection must not rotate twice."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as hybrid,
    )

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
        ),
        pg_collection=SimpleNamespace(cp=SimpleNamespace(size=lambda: 1, rank=lambda: 0)),
        rotary_pos_emb=SimpleNamespace(get_cached_cos_sin=cache),
        get_query_key_value_tensors=lambda *_args, **_kwargs: (hidden, hidden, hidden, None, None),
        core_attention=core,
        offload_core_attention=False,
        offload_attn_proj=False,
        training=True,
        recompute_up_proj=False,
        output_projection_local_groups=1,
        # Identity grouped output projection, so the output is the core's sentinel.
        _apply_linear_o_group_proj=lambda x: x,
        linear_proj=lambda x: (x, None),
    )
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
    cache.assert_called_once_with(
        3 if packed else 4, dtype=hidden.dtype, packed_seq=packed, mscale=1.0
    )
    outer_rope.assert_not_called()


# ===========================================================================
# Fused q/kv down projection (mla_down_proj_fusion) tests
# ===========================================================================


def test_config_accepts_mla_down_proj_fusion():
    """DSv4 hybrid accepts mla_down_proj_fusion (fused q/kv down projection)."""
    config = _make_config(mla_down_proj_fusion=True)
    assert config.mla_down_proj_fusion


def test_fused_qkv_down_proj_replaces_q_down_and_kv_proj_on_cpu(monkeypatch):
    """The fused layer owns one [q_lora_rank + v_head_dim, hidden] projection with a Muon tag."""
    from megatron.core.transformer import identity_op
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    class SizeOneGroup:
        def size(self) -> int:
            return 1

    built = []

    class RecordingProjection(_CpuProjectionStub):
        def __init__(self, input_size, output_size, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append((kwargs.get("tp_comm_buffer_name"), input_size, output_size))

    monkeypatch.setattr(dsv4_attention, "RotaryEmbedding", identity_op.IdentityOp)
    monkeypatch.setattr(dsv4_attention, "TELinear", RecordingProjection)

    config = _make_config(
        perform_initialization=False, csa_compress_ratios=[0, 0, 0, 0], mla_down_proj_fusion=True
    )
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SizeOneGroup()
    pg_collection.cp = SizeOneGroup()
    submodules = dsv4_attention.DSv4HybridSelfAttentionSubmodules(
        q_layernorm=identity_op.IdentityOp,
        kv_layernorm=identity_op.IdentityOp,
        linear_q_down_proj=RecordingProjection,
        linear_q_up_proj=_CpuProjectionStub,
        linear_kv_proj=RecordingProjection,
        core_attention=ModuleSpec(module=identity_op.IdentityOp),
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

    assert hasattr(attention, "linear_qkv_down_proj")
    assert not hasattr(attention, "linear_q_down_proj")
    assert not hasattr(attention, "linear_kv_proj")
    assert built == [("qkv_down_proj", config.hidden_size, config.q_lora_rank + config.v_head_dim)]
    fused_weight = attention.linear_qkv_down_proj.weight
    assert fused_weight.is_qkv
    assert fused_weight.qkv_split_shapes == [config.q_lora_rank, config.v_head_dim]
    assert attention.unfused_down_proj_names == ("linear_q_down_proj", "linear_kv_proj")


def _bare_dsv4_attention(fused, q_lora_rank=2, v_head_dim=3, hidden_size=4):
    """A DSv4 attention shell with only what the checkpoint shims read."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    layer = DSv4HybridSelfAttention.__new__(DSv4HybridSelfAttention)
    torch.nn.Module.__init__(layer)
    layer._fuse_qkv_down_proj = fused
    # DSv4HybridAttention's own checkpoint hooks read this (einsum output-group fallback).
    layer._uses_te_batched_linear = False
    layer.config = SimpleNamespace(q_lora_rank=q_lora_rank, v_head_dim=v_head_dim)
    if fused:
        layer.linear_qkv_down_proj = torch.nn.Linear(
            hidden_size, q_lora_rank + v_head_dim, bias=False
        )
    return layer


@pytest.mark.parametrize("wrapper_prefix", ["", "module.", "module.language_model."])
def test_optimizer_materializes_fused_qkv_down_weight_from_unfused_keys(wrapper_prefix):
    """reload_model_params(state_dict=...) maps unfused q/kv tensors onto the fused weight."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    model = torch.nn.Module()
    model.add_module("attention", _bare_dsv4_attention(fused=True))
    prefix = wrapper_prefix + "attention."
    q = torch.arange(8, dtype=torch.float32).view(2, 4)
    kv = torch.arange(12, dtype=torch.float32).view(3, 4) + 20
    state = {prefix + "linear_q_down_proj.weight": q, prefix + "linear_kv_proj.weight": kv}

    DistributedOptimizer._synthesize_state_dict_params_for_model(state, model)

    key = prefix + "linear_qkv_down_proj.weight"
    assert set(state) == {key}
    torch.testing.assert_close(state[key], torch.cat([q, kv]), atol=0, rtol=0)


def test_unfused_dsv4_attention_leaves_checkpoint_keys_alone():
    """Without the fusion, the synthesis hook must not touch the q/kv keys."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    model = torch.nn.Module()
    model.add_module("attention", _bare_dsv4_attention(fused=False))
    state = {
        "attention.linear_q_down_proj.weight": torch.ones(2, 4),
        "attention.linear_kv_proj.weight": torch.ones(3, 4),
    }
    expected = dict(state)

    DistributedOptimizer._synthesize_state_dict_params_for_model(state, model)

    assert state == expected


def test_fused_qkv_down_load_state_dict_accepts_unfused_checkpoint():
    """A pre-fusion (unfused) state dict loads into the fused projection."""
    layer = _bare_dsv4_attention(fused=True)
    q = torch.randn(2, 4)
    kv = torch.randn(3, 4)
    layer.load_state_dict({"linear_q_down_proj.weight": q, "linear_kv_proj.weight": kv})
    torch.testing.assert_close(
        layer.linear_qkv_down_proj.weight.detach(), torch.cat([q, kv]), atol=0, rtol=0
    )


def test_fused_qkv_down_sharded_state_dict_uses_unfused_layout(monkeypatch):
    """Distributed checkpoints keep linear_q_down_proj / linear_kv_proj tensors."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )

    layer = _bare_dsv4_attention(fused=True)
    prefix = "decoder.layers.0.self_attention."
    fused_prefix = prefix + "linear_qkv_down_proj."
    base = {
        fused_prefix + "weight": layer.linear_qkv_down_proj.weight,
        fused_prefix + "_extra_state": "EXTRA",
        prefix + "other.weight": torch.ones(2),
    }
    monkeypatch.setattr(
        dsv4_attention.DSv4HybridAttention, "sharded_state_dict", lambda *_a, **_k: dict(base)
    )
    monkeypatch.setattr(
        dsv4_attention, "make_tp_sharded_tensor_for_checkpoint", lambda tensor, **_kw: tensor
    )

    state = layer.sharded_state_dict(prefix=prefix)

    q_prefix = prefix + "linear_q_down_proj."
    kv_prefix = prefix + "linear_kv_proj."
    assert set(state) == {
        q_prefix + "weight",
        kv_prefix + "weight",
        q_prefix + "_extra_state",
        kv_prefix + "_extra_state",
        prefix + "other.weight",
    }
    assert state[q_prefix + "_extra_state"] == "EXTRA"
    assert state[kv_prefix + "_extra_state"] == "EXTRA"
    torch.testing.assert_close(
        torch.cat([state[q_prefix + "weight"], state[kv_prefix + "weight"]]),
        layer.linear_qkv_down_proj.weight,
        atol=0,
        rtol=0,
    )


def test_fsdp_dtensor_checkpoint_maps_fused_dsv4_down_proj():
    """Megatron-FSDP checkpoints split the fused weight into DSv4's own unfused names."""
    from megatron.core.transformer.fsdp_dtensor_checkpoint import (
        get_mla_fused_down_proj_names,
        get_mla_fused_down_proj_splits,
    )

    model = torch.nn.Module()
    model.add_module("fused", _bare_dsv4_attention(fused=True, q_lora_rank=2, v_head_dim=3))
    model.add_module("unfused", _bare_dsv4_attention(fused=False))

    assert get_mla_fused_down_proj_splits(model) == {"fused": [2, 3]}
    assert get_mla_fused_down_proj_names(model) == {
        "fused": ("linear_q_down_proj", "linear_kv_proj")
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available")
class TestDSv4FusedQKVDownProj:
    """mla_down_proj_fusion must reproduce the unfused DSv4 attention numerically."""

    @pytest.fixture(scope='class', autouse=True)
    def setup_method(self, request):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        request.cls.pg = ProcessGroupCollection.use_mpu_process_groups()
        yield
        Utils.destroy_model_parallel()

    def _pair(self, layer_number, **config_kwargs):
        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)
        unfused = _build_attention(
            _make_config(**config_kwargs), layer_number=layer_number, pg_collection=self.pg
        ).cuda()
        fused = _build_attention(
            _make_config(mla_down_proj_fusion=True, **config_kwargs),
            layer_number=layer_number,
            pg_collection=self.pg,
        ).cuda()
        unfused_params = dict(unfused.named_parameters())
        with torch.no_grad():
            for name, param in fused.named_parameters():
                if name == "linear_qkv_down_proj.weight":
                    param.copy_(
                        torch.cat(
                            [
                                unfused_params["linear_q_down_proj.weight"],
                                unfused_params["linear_kv_proj.weight"],
                            ]
                        )
                    )
                else:
                    param.copy_(unfused_params[name])
        return unfused, fused

    # Layer 1 is sliding-window only (ratio 0) and layer 3 is HCA (ratio 128): neither
    # has a top-k indexer whose selection could flip on last-bit differences.
    @pytest.mark.parametrize("layer_number", [1, 3])
    @pytest.mark.parametrize("recompute_up_proj", [False, True])
    def test_forward_backward_matches_unfused(self, layer_number, recompute_up_proj):
        config_kwargs = {}
        if recompute_up_proj:
            config_kwargs = dict(
                recompute_granularity='selective', recompute_modules=['mla_up_proj']
            )
        unfused, fused = self._pair(layer_number, **config_kwargs)
        assert fused.recompute_up_proj == recompute_up_proj
        hidden = torch.randn(128, 2, unfused.config.hidden_size, dtype=torch.bfloat16).cuda()
        grad_out = torch.randn_like(hidden)

        results = []
        for attn in (unfused, fused):
            attn.train()
            x = hidden.detach().clone().requires_grad_(True)
            out, _ = attn(hidden_states=x, attention_mask=None)
            out.backward(grad_out)
            results.append((out.detach(), x.grad, dict(attn.named_parameters())))

        (out_ref, dx_ref, params_ref), (out_fused, dx_fused, params_fused) = results
        # Only the GEMM split and the dgrad accumulation order differ.
        torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dx_fused, dx_ref, atol=2e-2, rtol=2e-2)
        ref_down_grad = torch.cat(
            [params_ref["linear_q_down_proj.weight"].grad, params_ref["linear_kv_proj.weight"].grad]
        )
        torch.testing.assert_close(
            params_fused["linear_qkv_down_proj.weight"].grad, ref_down_grad, atol=2e-2, rtol=2e-2
        )
        for name, param in params_fused.items():
            if name != "linear_qkv_down_proj.weight" and param.grad is not None:
                torch.testing.assert_close(
                    param.grad, params_ref[name].grad, atol=2e-2, rtol=2e-2, msg=name
                )

    def test_backward_dw_flushes_fused_projection_once(self):
        """Delayed wgrad must flush the fused projection exactly once."""
        _, fused = self._pair(1)
        calls = []
        fused.linear_qkv_down_proj.backward_dw = lambda: calls.append("qkv_down")
        fused.linear_q_up_proj.backward_dw = lambda: calls.append("q_up")
        fused.core_attention.backward_dw = lambda: calls.append("core")
        fused.linear_proj.backward_dw = lambda: calls.append("proj")
        fused.backward_dw()
        assert calls == ["qkv_down", "q_up", "core", "proj"]
