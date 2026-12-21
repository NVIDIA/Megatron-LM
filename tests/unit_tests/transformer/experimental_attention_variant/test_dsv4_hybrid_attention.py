# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import sys
from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.dist_checkpointing.optimizer import get_param_id_to_sharded_param_map
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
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

_SEED = 42


def _get_te_batched_linear():
    """Return TE's batched-linear operation when supported by the installed version."""
    te_ops = getattr(te_pytorch, "ops", None)
    return getattr(te_ops, "BatchedLinear", None)


class _CpuProjectionStub(IdentityOp):
    """Constructor-only linear stub with a weight for dev's Muon QKV layout metadata."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = torch.nn.Parameter(torch.empty(1))
        self.pg_collection = kwargs.get("pg_collection")


@pytest.fixture
def cudnn_config_capability(monkeypatch):
    """Model the frontend signature only for config tests, without replacing GPU kernels."""

    def indexer_forward_top_k_wrapper(*, deterministic=False):
        raise AssertionError("Configuration validation must not execute kernels")

    cudnn = ModuleType("cudnn")
    cudnn.DSA = SimpleNamespace(indexer_forward_top_k_wrapper=indexer_forward_top_k_wrapper)
    monkeypatch.setitem(sys.modules, "cudnn", cudnn)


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
    output_projection_groups=None,
    output_projection_lora_rank=None,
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
    if output_projection_groups is None:
        output_projection_groups = extra_config_kwargs.get('o_groups', 8)
    if output_projection_lora_rank is None:
        output_projection_lora_rank = extra_config_kwargs.get('o_lora_rank', 64)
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
    """DSv4 has no dynamic context parallelism path without the balanced indexer."""
    # NOTE(nightly-sync 26_10_2026): dev rejects dsv4_hybrid under
    # cp_partition_mode='zigzag' (the default) earlier in __post_init__ than main's
    # dynamic-CP guard, so without an explicit contiguous layout this test never reached
    # the rejection it was written to pin and failed on the layout message instead. Dev
    # implements DSv4 dynamic CP for the balanced zigzag indexer, so main's guard is scoped
    # to the unbalanced path; satisfying the layout prerequisite here keeps this test
    # asserting main's limitation for the configurations main wrote it for. The supported
    # path is covered by test_cp_balanced_indexer_layout.py::
    # test_balanced_config_accepts_dynamic_context_parallelism.
    with pytest.raises(ValueError, match="DSv4 dynamic context parallelism is not supported"):
        _make_config(
            dynamic_context_parallel=True,
            max_seqlen_per_dp_cp_rank=4096,
            cp_partition_mode="contiguous",
        )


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
        linear_q_up_proj=_CpuProjectionStub,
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


def test_config_requires_contiguous_context_parallelism(monkeypatch):
    """Static CP needs contiguous layout, but THD metadata may be supplied directly."""
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config.is_te_min_version", lambda *_a, **_k: True
    )
    with pytest.raises(ValueError, match="cp_partition_mode='contiguous'"):
        _make_config(context_parallel_size=2)
    config = _make_config(context_parallel_size=2, attention_cp_layout="contiguous")
    assert config.sequence_packing_scheduler is None
    assert config.cp_partition_mode == "contiguous"
    assert config.linear_cp_layout == config.attention_cp_layout == "contiguous"
    with pytest.raises(ValueError, match="uniform attention/linear CP layout"):
        _make_config(
            context_parallel_size=2, attention_cp_layout="zigzag", linear_cp_layout="contiguous"
        )
    config = _make_config(
        context_parallel_size=2,
        attention_cp_layout="contiguous",
        sequence_packing_scheduler="dp_balanced",
        max_seqlen_per_dp_cp_rank=128,
    )
    assert config.context_parallel_size == 2


def test_config_accepts_cudnn_backend_for_fused_sbhd(cudnn_config_capability):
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
def test_cli_backend_default_preserves_explicit_none(
    variant, requested, expected, cudnn_config_capability
):
    """The generated CLI preserves omission for variant-aware config defaults."""
    from megatron.training.arguments import _add_experimental_attention_variant_args

    parser = _add_experimental_attention_variant_args(ArgumentParser())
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
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    assert isinstance(hybrid_stack_spec, ModuleSpec)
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


@pytest.mark.parametrize("qk_layernorm", [False, True])
def test_dev_hybrid_factory_preserves_static_stack_and_config_semantics(qk_layernorm):
    from megatron.core.models.hybrid.hybrid_layer_specs import (
        hybrid_dsv4_stack_spec,
        hybrid_stack_spec,
    )
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    original_dsa = hybrid_stack_spec.submodules.dsa_layer
    original_csa = hybrid_stack_spec.submodules.csa_layer
    original_csa_qk = hybrid_stack_spec.submodules.csa_qk_layernorm_layer
    stack_spec = hybrid_dsv4_stack_spec(_make_config(qk_layernorm=qk_layernorm))
    assert isinstance(stack_spec, ModuleSpec)
    assert stack_spec is not hybrid_stack_spec
    assert hybrid_stack_spec.submodules.dsa_layer is original_dsa
    assert hybrid_stack_spec.submodules.csa_layer is original_csa
    assert hybrid_stack_spec.submodules.csa_qk_layernorm_layer is original_csa_qk
    assert "compress_ratio" not in original_csa.submodules.self_attention.params

    # HybridStack builds 'C' layers from csa_qk_layernorm_layer when qk_layernorm is enabled,
    # so that slot must carry the same config-aware attention (incl. linear_o_group_proj).
    o_group_proj = stack_spec.submodules.csa_layer.submodules.self_attention.submodules
    o_group_proj = o_group_proj.linear_o_group_proj
    for layer_name, ratio in (
        ("dsa_layer", None),
        ("csa_layer", 4),
        ("csa_qk_layernorm_layer", 4),
        ("hca_layer", 128),
        ("window_layer", 0),
    ):
        attention = getattr(stack_spec.submodules, layer_name).submodules.self_attention
        assert attention.module is DSv4HybridSelfAttention
        if ratio is None:
            assert "compress_ratio" not in attention.params
        else:
            assert attention.params["compress_ratio"] == ratio
        assert (attention.submodules.q_layernorm is IdentityOp) is (not qk_layernorm)
        assert (attention.submodules.kv_layernorm is IdentityOp) is (not qk_layernorm)
        assert attention.submodules.linear_o_group_proj is o_group_proj


@pytest.mark.parametrize("variant", [None, "dsa"])
@pytest.mark.parametrize("entrypoint", ["hybrid_stack", "dev_hybrid_factory", "attention"])
def test_dsv4_construction_rejects_incompatible_variant_before_backend_work(variant, entrypoint):
    from megatron.core.models.hybrid.hybrid_layer_specs import (
        hybrid_dsv4_stack_spec,
        hybrid_stack_spec,
    )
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
        if entrypoint != "attention":
            stack_spec = (
                hybrid_dsv4_stack_spec(config)
                if entrypoint == "dev_hybrid_factory"
                else hybrid_stack_spec
            )
            build_module(
                stack_spec.submodules.csa_layer.submodules.self_attention,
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
        linear_q_up_proj=_CpuProjectionStub,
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
    assert attention.linear_q_up_proj.pg_collection is attention.pg_collection


def test_constructor_requires_explicit_process_groups():
    """Production DSv4 construction must not read process groups from global MPU state."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    with pytest.raises(ValueError, match="explicit ProcessGroupCollection"):
        DSv4HybridSelfAttention(config=None, submodules=None, layer_number=1)


class _CpuLinearStub(torch.nn.Module):
    """Bias-free CPU linear that returns ``(output, None)`` like Megatron's linear layers."""

    def __init__(self, input_size, output_size, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(output_size, input_size, dtype=torch.bfloat16) * input_size**-0.5
        )

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


class _CpuDoublingNormStub(IdentityOp):
    """Norm stub whose output differs from its input, so tests can tell the two apart."""

    def forward(self, x):
        return x * 2


class _CpuRotaryEmbeddingStub(IdentityOp):
    """RoPE stub with placeholder frequencies; the CPU forward tests patch out their use."""

    def get_rotary_seq_len(
        self, inference_context, transformer, transformer_input, *args, **kwargs
    ):
        return transformer_input.size(0)

    def forward(self, max_seq_len, packed_seq=False):
        return torch.zeros(max_seq_len, 1, 1, 1)


class _CpuCoreAttentionStub(IdentityOp):
    """Core-attention stub that flattens the query heads into the output channels."""

    def forward(self, query, key, value, attention_mask, **kwargs):
        return query.flatten(-2)


def _build_cpu_post_o_group_proj_attention(monkeypatch, attention_cls=None):
    """Build DSv4 attention on CPU with its real QKV dataflow and grouped output projection,
    and stubs for the linears, norms, RoPE, and core attention."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    class SizeOneGroup:
        def size(self) -> int:
            return 1

    monkeypatch.setattr(dsv4_attention, "RotaryEmbedding", _CpuRotaryEmbeddingStub)
    monkeypatch.setattr(dsv4_attention, "TELinear", _CpuLinearStub)
    # The RoPE values do not matter here, and the eager query norm avoids compiling on CPU.
    monkeypatch.setattr(dsv4_attention, "apply_rotary_pos_emb", lambda t, *args, **kwargs: t)
    monkeypatch.setattr(dsv4_attention, "_q_rms_norm", lambda q, eps: q)

    config = _make_config(csa_compress_ratios=[0, 0, 0, 0])
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SizeOneGroup()
    pg_collection.cp = SizeOneGroup()
    submodules = dsv4_attention.DSv4HybridSelfAttentionSubmodules(
        q_layernorm=_CpuDoublingNormStub,
        kv_layernorm=IdentityOp,
        linear_q_down_proj=_CpuLinearStub,
        linear_q_up_proj=_CpuLinearStub,
        linear_kv_proj=_CpuLinearStub,
        core_attention=ModuleSpec(module=_CpuCoreAttentionStub),
        linear_proj=_CpuLinearStub,
    )
    attention_cls = attention_cls or dsv4_attention.DSv4HybridSelfAttention
    return attention_cls(
        config=config,
        submodules=submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        pg_collection=pg_collection,
        compress_ratio=0,
    )


def _run_cpu_post_o_group_proj_forward(monkeypatch, attention, qkv_format):
    """Run a CPU forward in SBHD or THD layout and capture the tensors around the hook.

    Returns the output, the leading dims of the attention output, and a dict with the
    ``q_layernorm`` input and output, the input of each fine-grained offload group, the
    ``linear_proj`` input, and a reference grouped output projection (wo_a) of the core
    attention output.
    """
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface,
    )
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )

    config = attention.config
    # THD packs the tokens into one dim, so the attention output is [t, 1, channels].
    if qkv_format == "thd":
        # Packed input needs int32 cumulative lengths and host-known maximum lengths.
        cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
        out_dims = (6, 1)
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
    else:
        out_dims, packed_seq_params = (3, 2), None
    captured = {"offload_inputs": {}}
    attention.q_layernorm.register_forward_hook(
        lambda module, args, output: captured.update(q_norm_input=args[0], q_norm_output=output)
    )
    attention.core_attention.register_forward_hook(
        lambda module, args, output: captured.update(core_out=output)
    )
    attention.linear_proj.register_forward_pre_hook(
        lambda module, args: captured.update(proj_input=args[0])
    )

    def recording_off_interface(offload, tensor, name):
        captured["offload_inputs"][name] = tensor
        return FineGrainedActivationOffloadingInterface(offload, tensor, name)

    monkeypatch.setattr(dsv4_attention, "off_interface", recording_off_interface)

    hidden_states = torch.randn(*out_dims, config.hidden_size, dtype=torch.bfloat16)
    output, bias = attention(
        hidden_states=hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
    )
    assert bias is None

    groups = config.output_projection_groups
    core_out = captured["core_out"].reshape(*out_dims, groups, -1)
    wo_a = attention._linear_o_group_proj_weight.detach().view(
        groups, config.output_projection_lora_rank, -1
    )
    captured["wo_a_out"] = torch.einsum("...gd,grd->...gr", core_out, wo_a).reshape(*out_dims, -1)
    return output, out_dims, captured


@pytest.mark.parametrize("alignment", [1, 16, 32])
def test_zigzag_kv_projection_preserves_outputs_and_gradients(monkeypatch, alignment):
    """Packing adds no visible KV rows or gradients, even for rank-dependent halos."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attention,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils

    monkeypatch.setattr(dsv4_attention, "_kv_projection_alignment", lambda _: alignment)
    generator = torch.Generator().manual_seed(123)
    weight = torch.randn(4, 8, dtype=torch.float64, generator=generator, requires_grad=True)

    def project(rows):
        assert rows.shape[0] == logical_rows + (-logical_rows % alignment)
        assert torch.count_nonzero(rows[logical_rows:]) == 0
        return rows @ weight.T, None

    for rank, logical_rows in enumerate((391, 518, 519, 519)):
        layout = cp_utils.build_packed_zigzag_layout([0, 8, 1024], rank, 4, 256, 128, 128, "cpu")
        assert layout.halo_rows + 256 == logical_rows
        values = torch.randn(
            logical_rows, 8, dtype=torch.float64, generator=generator, requires_grad=True
        )
        halo, local = values.split((layout.halo_rows, 256))
        expected = values @ weight.T
        actual = dsv4_attention._project_zigzag_kv(project, halo, local)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn(expected.shape, dtype=expected.dtype, generator=generator)
        inputs = (values, weight)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
        )


def test_post_o_group_proj_defaults_to_identity(monkeypatch):
    """Without an override, the hook returns the grouped projection result itself."""
    attention = _build_cpu_post_o_group_proj_attention(monkeypatch)
    attn_out = torch.randn(3, 2, 8)
    q_compressed = torch.randn(3, 2, 4)

    assert attention._post_o_group_proj(attn_out, q_compressed) is attn_out


@pytest.mark.parametrize("qkv_format", ["sbhd", "thd"])
def test_post_o_group_proj_runs_between_grouped_projection_and_linear_proj(monkeypatch, qkv_format):
    """An override gets the grouped (wo_a) projection result and the q latent with matching
    leading dims, and ``linear_proj`` gets the override's result."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    class ZeroingAttention(DSv4HybridSelfAttention):
        """Records the hook inputs and replaces the grouped projection result with zeros."""

        def _post_o_group_proj(self, attn_out, q_compressed):
            self.hook_inputs = (attn_out, q_compressed)
            self.hook_result = torch.zeros_like(attn_out)
            return self.hook_result

    torch.manual_seed(_SEED)
    default = _build_cpu_post_o_group_proj_attention(monkeypatch)
    _, _, default_captured = _run_cpu_post_o_group_proj_forward(monkeypatch, default, qkv_format)
    override = _build_cpu_post_o_group_proj_attention(monkeypatch, attention_cls=ZeroingAttention)
    output, out_dims, captured = _run_cpu_post_o_group_proj_forward(
        monkeypatch, override, qkv_format
    )
    config = override.config

    # Without an override, linear_proj gets the grouped projection result.
    assert default_captured["wo_a_out"].abs().sum() > 0
    assert torch.equal(default_captured["proj_input"], default_captured["wo_a_out"])

    attn_out, q_compressed = override.hook_inputs
    attn_out_size = config.output_projection_groups * config.output_projection_lora_rank
    assert attn_out.shape == (*out_dims, attn_out_size)
    assert torch.equal(attn_out, captured["wo_a_out"])
    # The q latent is the q_layernorm output, not its input (the q down-projection output),
    # and it is still part of the autograd graph.
    q_latent_shape = (*out_dims, config.q_lora_rank)
    assert q_compressed.shape == q_latent_shape
    assert torch.equal(q_compressed, captured["q_norm_output"].reshape(q_latent_shape))
    assert not torch.equal(q_compressed, captured["q_norm_input"].reshape(q_latent_shape))
    assert q_compressed.requires_grad
    # The override's result is the input of the attn_proj offload group and of linear_proj.
    assert captured["offload_inputs"]["attn_proj"] is override.hook_result
    assert captured["proj_input"] is override.hook_result
    assert torch.count_nonzero(output) == 0


def test_post_o_group_proj_gate_gradient_reaches_q_down_proj(monkeypatch):
    """A gate on the q latent passed to the hook backpropagates into the q down-projection:
    gating with a detached copy of the q latent changes that projection's weight gradient."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridSelfAttention,
    )

    class SigmoidGatedAttention(DSv4HybridSelfAttention):
        """Multiplies the grouped projection result by sigmoid(gate_proj(q latent))."""

        detach_q_latent = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.gate_proj = torch.nn.Linear(
                self.config.q_lora_rank,
                self.config.output_projection_groups * self.config.output_projection_lora_rank,
                bias=False,
                dtype=self.config.params_dtype,
            )

        def _post_o_group_proj(self, attn_out, q_compressed):
            if self.detach_q_latent:
                q_compressed = q_compressed.detach()
            return attn_out * torch.sigmoid(self.gate_proj(q_compressed))

    q_down_proj_grads = []
    for detach_q_latent in (False, True):
        torch.manual_seed(_SEED)
        attention = _build_cpu_post_o_group_proj_attention(
            monkeypatch, attention_cls=SigmoidGatedAttention
        )
        attention.detach_q_latent = detach_q_latent
        hidden_states = torch.randn(3, 2, attention.config.hidden_size, dtype=torch.bfloat16)
        output, _ = attention(hidden_states=hidden_states, attention_mask=None)
        output.float().sum().backward()
        q_down_proj_grads.append(attention.linear_q_down_proj.weight.grad)

    gated_grad, detached_grad = q_down_proj_grads
    assert gated_grad is not None and detached_grad is not None
    assert not torch.equal(gated_grad, detached_grad)


def _build_attention(config, layer_number, pg_collection, *, attention_cls=None, **kwargs):
    """Instantiate DSv4 attention through HybridModel's static spec, optionally as
    ``attention_cls`` (a subclass of the spec's attention module)."""
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.transformer.spec_utils import build_module

    layer_spec = (
        hybrid_stack_spec.submodules.csa_qk_layernorm_layer
        if config.qk_layernorm
        else hybrid_stack_spec.submodules.csa_layer
    )
    spec = layer_spec.submodules.self_attention
    if attention_cls is not None:
        spec = replace(spec, module=attention_cls)
    return build_module(
        spec, config=config, layer_number=layer_number, pg_collection=pg_collection, **kwargs
    )


def _build_dsv4_moe_layer(config, layer_number, pg_collection):
    """Build the complete DSv4 layer used by dev's CP and MoE graph tests."""
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_transformer_layer_with_experimental_attention_variant_spec,
    )
    from megatron.core.transformer.spec_utils import build_module

    layer_specs = get_transformer_layer_with_experimental_attention_variant_spec(
        config=config, backend=TESpecProvider()
    )
    return build_module(
        layer_specs[layer_number - 1],
        config=config,
        layer_number=layer_number,
        pg_collection=pg_collection,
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
        assert hasattr(attn, 'q_layernorm')
        assert hasattr(attn, 'kv_layernorm')
        assert attn.linear_q_up_proj.weight.qkv_layout.num_groups == config.num_attention_heads
        assert attn.linear_q_up_proj.weight.qkv_layout.projection_split_shapes == (
            config.qk_head_dim,
            config.qk_pos_emb_head_dim,
        )
        assert getattr(attn.linear_kv_proj.weight, 'qkv_layout', None) is None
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

    def test_post_o_group_proj_default_matches_baseline_bitwise(self):
        """Without an override, linear_proj gets the grouped projection result unchanged, so
        the output equals linear_proj applied to that result, bitwise."""
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            DSv4HybridSelfAttention,
        )

        seq_len = 256
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        attn = _build_attention(self.config, layer_number=2, pg_collection=self.pg).cuda()
        hook_calls = []

        def observe_default_hook(attn_out, q_compressed):
            result = DSv4HybridSelfAttention._post_o_group_proj(attn, attn_out, q_compressed)
            hook_calls.append((attn_out, result))
            return result

        # Observe the default implementation without changing what it returns.
        attn._post_o_group_proj = observe_default_hook

        hidden = torch.randn(
            seq_len, batch_size, self.config.hidden_size, dtype=torch.bfloat16
        ).cuda()
        output, _ = attn(hidden_states=hidden, attention_mask=None)

        ((attn_out, result),) = hook_calls
        assert result is attn_out
        baseline, _ = attn.linear_proj(attn_out)
        assert torch.equal(output, baseline)

    def test_post_o_group_proj_override_gates_grouped_output(self):
        """A subclass can gate the grouped projection result with the q latent; the gate gets
        the q_layernorm output, and backward reaches the gate, the grouped projection, the q
        down-projection, and linear_proj."""
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            DSv4HybridSelfAttention,
        )

        class SigmoidGatedAttention(DSv4HybridSelfAttention):
            """Multiplies the grouped projection result by sigmoid(gate_proj(q latent))."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.gate_proj = torch.nn.Linear(
                    self.config.q_lora_rank,
                    self.config.output_projection_groups * self.config.output_projection_lora_rank,
                    bias=False,
                    dtype=self.config.params_dtype,
                )
                self.gate_inputs = []

            def _post_o_group_proj(self, attn_out, q_compressed):
                self.gate_inputs.append(q_compressed.detach().clone())
                return attn_out * torch.sigmoid(self.gate_proj(q_compressed))

        seq_len = 256
        batch_size = 2

        torch.manual_seed(_SEED)
        model_parallel_cuda_manual_seed(_SEED)

        # qk_layernorm=True builds a real q_layernorm, so its output differs from its input.
        config = _make_config(dsa_indexer_loss_coeff=1.0, qk_layernorm=True)
        attn = _build_attention(
            config, layer_number=2, pg_collection=self.pg, attention_cls=SigmoidGatedAttention
        ).cuda()
        attn.train()
        q_norm_calls = []
        attn.q_layernorm.register_forward_hook(
            lambda module, args, output: q_norm_calls.append(
                (args[0].detach().clone(), output.detach().clone())
            )
        )

        hidden = (
            torch.randn(seq_len, batch_size, config.hidden_size, dtype=torch.bfloat16)
            .cuda()
            .requires_grad_(True)
        )
        output, _ = attn(hidden_states=hidden, attention_mask=None)
        output.sum().backward()

        (gate_input,) = attn.gate_inputs
        ((q_norm_input, q_norm_output),) = q_norm_calls
        assert gate_input.shape == (seq_len, batch_size, config.q_lora_rank)
        assert torch.equal(gate_input, q_norm_output)
        assert not torch.equal(gate_input, q_norm_input)
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        # The grouped output projection is a raw parameter on the einsum fallback and a TE
        # BatchedLinear weight otherwise.
        for name, param in (
            ("gate_proj.weight", attn.gate_proj.weight),
            ("linear_o_group_proj", attn._linear_o_group_proj_weight),
            ("linear_q_down_proj.weight", attn.linear_q_down_proj.weight),
            ("linear_proj.weight", attn.linear_proj.weight),
        ):
            grad = param.grad
            assert grad is not None, f"No gradient for parameter {name}"
            assert torch.isfinite(grad).all(), f"Non-finite gradient for parameter {name}"
            assert grad.abs().sum() > 0, f"Zero gradient for parameter {name}"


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
        expected_shape = (
            (output_projection_groups, output_projection_lora_rank, expected_in)
            if attn._uses_te_batched_linear
            else (output_projection_groups * output_projection_lora_rank, expected_in)
        )
        assert weight.shape == expected_shape
        assert weight.requires_grad
        if attn._uses_te_batched_linear:
            assert attn.linear_o_group_proj.save_original_input
            assert weight.muon_matrix_shape == (
                output_projection_groups * output_projection_lora_rank,
                expected_in,
            )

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
        factory = sharded_state_dict["linear_o_group_proj"]
        assert isinstance(factory, ShardedTensorFactory)
        assert factory.data is reloaded_weight
        optim_param_map = get_param_id_to_sharded_param_map(sharded_state_dict, [reloaded_weight])
        assert optim_param_map[0] is factory
        checkpoint_shard = factory.build()
        assert checkpoint_shard.data.shape == checkpoint_shape
        assert checkpoint_shard.local_shape == checkpoint_shape
        assert checkpoint_shard.global_shape == checkpoint_shape
        assert checkpoint_shard.global_offset == (0, 0)
        restored_weight = factory.merge_fn(checkpoint_shard.data)
        assert restored_weight.shape == runtime_weight.shape
        torch.testing.assert_close(restored_weight, reloaded_weight, **tolerances)

        factory_with_offset = reloaded_attn.sharded_state_dict(sharded_offsets=((0, 1, 2),))[
            "linear_o_group_proj"
        ]
        checkpoint_shard = factory_with_offset.build()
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
        convert_module_to_dtype_except_fp32_marked(attn, torch.bfloat16)
        module = attn.linear_o_group_proj
        weight = module.weight
        assert weight.muon_matrix_shape == attn._linear_o_group_proj_checkpoint_shape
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

        output_ref = torch.einsum("...gd,grd->...gr", input_ref, weight_ref)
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
    """The core owns output rotation; the outer projection must not rotate twice.

    The core attention builds and applies the output inverse RoPE itself, so
    the hybrid wrapper must call it exactly once, must not hand it a second
    rotation, and must not rotate or rebuild RoPE tables after it returns.
    """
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
    cache = Mock(side_effect=AssertionError("output RoPE tables built outside the core"))
    observed = []

    def core(query, *_args, **kwargs):
        observed.append(kwargs)
        # Sentinel output stands for a core that has already applied inverse RoPE.
        return query.reshape(4, batch, 4) * 3

    core.use_fused_kernels = True
    outer_rope = Mock(side_effect=AssertionError("output RoPE applied twice"))
    for name in ("fused_mla_rope_out_of_place", "fused_mla_rope_inplace"):
        monkeypatch.setattr(hybrid, name, outer_rope, raising=False)
    model = SimpleNamespace(
        config=SimpleNamespace(
            apply_rope_fusion=True,
            v_head_dim=4,
            qk_pos_emb_head_dim=2,
            o_lora_rank=4,
            dsa_kernel_backend="cudnn",
            deterministic_mode=False,
            attention_cp_layout="contiguous",
        ),
        pg_collection=SimpleNamespace(cp=SimpleNamespace(size=lambda: 1, rank=lambda: 0)),
        rotary_pos_emb=SimpleNamespace(get_cached_cos_sin=cache),
        get_query_key_value_tensors=lambda *_args, **_kwargs: (
            hidden,
            hidden,
            hidden,
            torch.zeros(4, batch, 2),
            None,
        ),
        core_attention=core,
        offload_core_attention=False,
        offload_attn_proj=False,
        training=True,
        recompute_up_proj=False,
        o_local_groups=1,
        # Identity grouped output projection, so the output is the core's sentinel.
        _apply_linear_o_group_proj=lambda x: x,
        _post_o_group_proj=lambda attn_out, _q_compressed: attn_out,
        linear_proj=lambda x: (x, None),
    )
    output, _ = hybrid.DSv4HybridAttention.forward(model, hidden, None, packed_seq_params=params)
    torch.testing.assert_close(output, hidden * 3)
    output.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 3))
    assert len(observed) == 1
    assert "out_rope" not in observed[0]
    assert observed[0]["packed_seq_params"] is params
    cache.assert_not_called()
    outer_rope.assert_not_called()
