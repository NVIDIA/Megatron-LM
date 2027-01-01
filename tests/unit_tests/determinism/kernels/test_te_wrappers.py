# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the Transformer Engine wrappers in ``megatron/core/extensions/``.

These are the kernels that carry almost every FLOP of a training step: cuBLASLt GEMMs (with
heuristic algorithm selection under the pinned workspace), fused LayerNorm/RMSNorm forward
and backward (cross-row dgamma reduction), grouped GEMMs over uneven expert loads, fused
attention with GQA (dK/dV accumulate across query groups), fused RoPE, and the DSA indexer's
BF16-input/FP32-output projection. Each wrapper is replayed standalone under side-stream
contention; the bare TE modules are what the model-level suite composes, so a regression here
localises to one kernel family. Runtime CP head-geometry and MLA projection/RoPE
replays live in ``context_parallel/runtime/test_te_replay.py`` and
``context_parallel/runtime/test_mla_replay.py`` so their distributed cases have a dedicated CI bucket.
"""

import os
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import megatron.core.extensions.transformer_engine as te_ext
import megatron.core.transformer.custom_layers.batch_invariant_kernels as bik
from megatron.core import parallel_state
from megatron.core.enums import Fp8Recipe
from megatron.core.extensions.transformer_engine import HAVE_TE, TEFusedMLP, mark_grouped_tensor
from megatron.core.fp8_utils import get_fp8_context, is_mxfp8tensor, prepare_model_for_fp8_inference
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    BatchInvariantTEGemmFn,
    set_batch_invariant_mode,
    te_supports_batch_invariant_grouped_gemm,
)
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.experimental_attention_variant.dsa import (
    _compute_index_scores,
    _dsa_index_share_carrier_scope,
    _dsa_weights_proj_forward_gemm,
    _DSAIndexShareCarrier,
    _DSAWeightsProjection,
)
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal, is_te_min_version
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)
from tests.unit_tests.determinism.kernels.softmax_offset import (
    assert_softmax_offset_clipping_replays,
)
from tests.unit_tests.grouped_mlp_test_utils import (
    assert_canonical_fused,
    canonical_config,
    canonical_experts,
    canonical_recipe,
)
from tests.unit_tests.test_utilities import (
    Utils,
    clear_nvte_env_vars,
    require_canonical_grouped_glu,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE), reason="needs a GPU and Transformer Engine"
)

if HAVE_TE:
    import transformer_engine.pytorch as te

    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TEColumnParallelLinear,
        TEDotProductAttention,
        TEGroupedLinear,
        TELayerNormColumnParallelLinear,
        TELMHeadColumnParallelLinear,
        TENorm,
        TERowParallelGroupedLinear,
        TERowParallelLinear,
        te_cross_entropy,
    )

HIDDEN, FFN, TOKENS = 2048, 8192, 8192
_IS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.mark.parametrize("grouped", [False, True])
def test_fused_dense_mlp_lora_replays(grouped):
    from tests.unit_tests.training.test_peft_backends import make_fused_lora_mlp

    Utils.initialize_model_parallel()
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        module = make_fused_lora_mlp(groups, grouped=grouped)
        x = torch.randn(256, 1, 64, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(module, (x,), contention=True, what="dense MLP LoRA")
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.single_rank
def test_te_gemm_batched_operands_match_flattened_replay(layout):
    """TE flattens sequence and batch before its NT weight-gradient transpose."""
    seeded()
    tokens, batch, inputs, outputs = 4, 3, 96, 64
    if layout == "TN":
        a_shape, b_shape = (outputs, inputs), (tokens, batch, inputs)
    elif layout == "NN":
        a_shape, b_shape = (inputs, outputs), (tokens, batch, inputs)
    else:
        a_shape, b_shape = (tokens, batch, inputs), (tokens, batch, outputs)
    a = torch.randn(a_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(b_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    flat_a = a.detach().reshape(-1, a.shape[-1]).requires_grad_()
    flat_b = b.detach().reshape(-1, b.shape[-1]).requires_grad_()

    def gemm(a, b):
        return BatchInvariantTEGemmFn.apply(a, b, None, a.dtype, layout)

    with set_batch_invariant_mode(True, backend="triton"):
        actual = gemm(a, b)
        expected = gemm(flat_a, flat_b)
        assert bytes_equal(actual.reshape_as(expected), expected)
        gradient = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (a, b), gradient)
        expected_grads = torch.autograd.grad(
            expected, (flat_a, flat_b), gradient.reshape_as(expected)
        )
        for got, want in zip(actual_grads, expected_grads):
            assert bytes_equal(got.reshape_as(want), want)
        assert_replays_bit_exact(
            gemm,
            (a.detach().requires_grad_(), b.detach().requires_grad_()),
            replays=3,
            what=f"TE GEMM {layout} with sequence/batch operands",
        )


@pytest.mark.single_rank
def test_te_wgrad_preserves_fp32_main_grad_accumulation():
    """Two NT backward GEMMs must preserve TE's FP32 accumulator semantics."""
    from transformer_engine.pytorch import cpp_extensions as te_cpp

    seeded()
    native_gemm = te_cpp.general_gemm
    actual = torch.full((64, 96), 0.75, device="cuda", dtype=torch.float32)
    expected = actual.clone()
    with set_batch_invariant_mode(True, backend="triton"):
        for _ in range(2):
            x = torch.randn(4, 3, 96, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(4, 3, 64, device="cuda", dtype=torch.bfloat16)
            options = dict(layout="NT", out_dtype=torch.float32, grad=True, accumulate=True)
            native_gemm(x, dy, out=expected, **options)
            te_cpp.general_gemm(x, dy, out=actual, **options)
            assert bytes_equal(actual, expected)


def test_learnable_softmax_offset_clipping_replays():
    """Every TE-attention head shard contributes to repeatable TP norm/clipping."""
    if not is_te_min_version("2.8.0"):
        pytest.skip("learnable softmax requires Transformer Engine >= 2.8")
    assert_softmax_offset_clipping_replays(TEDotProductAttention)


@pytest.fixture
def aux_loss_capability_cache():
    """Keep mocked TE APIs from changing subsequent integration-test dispatch."""
    helper = te_ext.te_supports_deterministic_moe_aux_loss
    helper.cache_clear()
    yield helper
    helper.cache_clear()


@pytest.mark.internal
@pytest.mark.parametrize(
    "api,expected",
    [
        pytest.param(None, False, id="missing"),
        pytest.param(lambda probs: None, False, id="legacy"),
        pytest.param(lambda **kwargs: None, False, id="kwargs_only"),
        pytest.param(lambda deterministic=False: None, True, id="explicit"),
        pytest.param(lambda *, deterministic=False: None, True, id="keyword_only"),
        pytest.param(lambda deterministic=False, /: None, False, id="positional_only"),
    ],
)
@pytest.mark.single_rank
def test_moe_aux_loss_deterministic_capability(
    monkeypatch, aux_loss_capability_cache, api, expected
):
    monkeypatch.setattr(te_ext, "fused_moe_aux_loss", api)
    assert aux_loss_capability_cache() is expected


@pytest.mark.internal
@pytest.mark.parametrize("error", [TypeError, ValueError])
@pytest.mark.single_rank
def test_moe_aux_loss_uninspectable_api(monkeypatch, aux_loss_capability_cache, error):
    def unavailable_signature():
        raise error("signature unavailable")

    class Uninspectable:
        __signature__ = property(lambda self: unavailable_signature())

        def __call__(self, **kwargs):
            pass

    monkeypatch.setattr(te_ext, "fused_moe_aux_loss", Uninspectable())
    assert not aux_loss_capability_cache()


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=FFN,
        num_attention_heads=16,
        num_query_groups=4,
        kv_channels=128,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        deterministic_mode=True,
        moe_token_dispatcher_type="alltoall",
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


@pytest.mark.parametrize("parallel_mode", ["column", "row"])
@pytest.mark.parametrize("singleton_local_shards", [False, True])
@pytest.mark.parametrize(
    "quantized",
    [
        False,
        pytest.param(
            True,
            marks=[
                pytest.mark.internal,
                pytest.mark.launch_on_gb200,
                pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 parameters need Blackwell"),
            ],
        ),
    ],
    ids=["bf16", "mxfp8"],
)
def test_te_grouped_linear_virtual_expert_checkpoint(
    parallel_mode, singleton_local_shards, quantized
):
    """Runtime replicas preserve owned initialization and the upstream checkpoint layout."""
    Utils.initialize_distributed()
    if torch.distributed.get_world_size() % 2:
        pytest.skip("requires a world size divisible by EP=2")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    pg = ProcessGroupCollection.use_mpu_process_groups()
    config = _config(
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_grouped_gemm=True,
        moe_single_grouped_weight=False,
        fp8="e4m3" if quantized else None,
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=quantized,
    )
    linear = (
        TEColumnParallelGroupedLinear if parallel_mode == "column" else TERowParallelGroupedLinear
    )

    def build(num_virtual_experts):
        with get_fp8_context(config, 0, is_init=True):
            return linear(
                2,
                128,
                256,
                num_virtual_experts=num_virtual_experts,
                config=config,
                init_method=init_method_normal(0.02),
                bias=False,
                skip_bias_add=False,
                is_expert=True,
                pg_collection=pg,
            ).cuda()

    def assert_weight_equal(actual, expected):
        if is_mxfp8tensor(actual):
            actual = actual.dequantize()
        if is_mxfp8tensor(expected):
            expected = expected.dequantize()
        assert bytes_equal(actual, expected)

    try:
        model_parallel_cuda_manual_seed(123)
        owned, following_owned = build(0), build(0)
        model_parallel_cuda_manual_seed(123)
        virtual, following_virtual = build(2), build(0)
        for module in (owned, following_owned, virtual, following_virtual):
            assert is_mxfp8tensor(module.weight0) is quantized
        assert virtual.num_gemms == 4
        assert set(dict(virtual.named_parameters())) == {"weight0", "weight1"}
        assert virtual.state_dict().keys() == owned.state_dict().keys()
        for index in range(2):
            assert_weight_equal(
                getattr(virtual, f"weight{index}"), getattr(owned, f"weight{index}")
            )
            assert_weight_equal(
                getattr(following_virtual, f"weight{index}"),
                getattr(following_owned, f"weight{index}"),
            )

        metadata = {"dp_cp_group": pg.dp_cp, "singleton_local_shards": singleton_local_shards}
        expected = owned.sharded_state_dict(prefix="experts.", metadata=metadata)
        actual = virtual.sharded_state_dict(prefix="experts.", metadata=metadata)
        assert actual.keys() == expected.keys()
        for index in range(2):
            global_expert = torch.distributed.get_rank(pg.ep) * 2 + index
            shard = actual[f"experts.weight{index}"]
            reference = expected[f"experts.weight{index}"]
            assert shard.key == reference.key
            assert shard.global_shape == reference.global_shape
            assert shard.global_offset == reference.global_offset
            assert_weight_equal(shard.data, reference.data)
            if singleton_local_shards:
                assert shard.key == f"{global_expert}.experts.weight"
                assert shard.global_shape == (256, 128)
                assert shard.global_offset == (0, 0)
            else:
                assert shard.global_shape == (4, 256, 128)
                assert shard.global_offset == (global_expert, 0, 0)

        # Distributed checkpoint loading presents one extra-state object per owned expert.
        restored = build(2)
        restored.load_state_dict(
            {name.removeprefix("experts."): shard.data for name, shard in actual.items()},
            strict=True,
        )
        for index in range(2):
            assert_weight_equal(
                getattr(restored, f"weight{index}"), getattr(virtual, f"weight{index}")
            )
        if quantized:
            assert restored.fp8_meta["num_gemms"] == restored.num_gemms

        # Loading in either direction must work regardless of the runtime slot count.
        with torch.no_grad():
            for index, parameter in enumerate(virtual.parameters()):
                parameter.fill_(torch.distributed.get_rank(pg.ep) * 2 + index + 1)
        owned.load_state_dict(virtual.state_dict(), strict=True)
        for index in range(2):
            assert_weight_equal(
                getattr(owned, f"weight{index}"), getattr(virtual, f"weight{index}")
            )
        with torch.no_grad():
            for parameter in virtual.parameters():
                parameter.zero_()
        virtual.load_state_dict(owned.state_dict(), strict=True)
        for index in range(2):
            assert_weight_equal(
                getattr(virtual, f"weight{index}"), getattr(owned, f"weight{index}")
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
class TestTEWrappers:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not _IS_BLACKWELL, reason="canonical grouped GLU requires Blackwell")
    @pytest.mark.parametrize("precision", ["bf16", "mxfp8", "nvfp4"])
    def test_canonical_grouped_mlp_replays(self, monkeypatch, grouped_mlp_fusions, precision):
        """Canonical dispatch replays without packing weights or silently losing fusion.

        The quantized dGLU uses cuDNN's deterministic probability-gradient reduction.
        BF16 has no such reduction: its forward is exact and its backward must reject
        the determinism request explicitly, rather than claim atomic dprob is exact.
        """
        require_canonical_grouped_glu(precision)

        monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        seeded()
        config = replace(canonical_config(precision), moe_ffn_hidden_size=1024)
        experts = canonical_experts(config, ProcessGroupCollection.use_mpu_process_groups())
        assert isinstance(experts, TEGroupedMLP)
        for param in experts.parameters():
            param.main_grad = torch.zeros_like(param, dtype=torch.float32)
            param.grad_added_to_main_grad = False
        recipe = canonical_recipe(precision)
        splits = torch.tensor([256, 0, 1536], device="cuda", dtype=torch.int64)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = experts

            def forward(self, inputs, probs):
                with te.autocast(enabled=recipe is not None, recipe=recipe):
                    output, _ = self.experts(inputs, splits, probs)
                assert_canonical_fused(self.experts, precision)
                return output

        module = Block()
        inputs = torch.randn(1792, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(1792, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(
            module,
            (inputs, probs),
            replays=3,
            backward=precision != "bf16",
            contention=True,
            what=f"canonical cuDNN grouped MLP[{precision}]",
        )
        if precision == "bf16":
            with pytest.raises(RuntimeError, match="BF16 fused grouped MLP.*nondeterministic"):
                module(inputs, probs).sum().backward()

    def test_mark_grouped_tensor_is_numerically_transparent(self):
        """The paged-stash marker must not change activation values or gradients."""
        if te_ext._te_mark_grouped_tensor is None:
            pytest.skip("Transformer Engine does not provide mark_grouped_tensor")

        seeded()
        x = torch.randn(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def fn(x):
            mark_grouped_tensor(x)
            assert x.grouped_tensor_scale_inv is False
            return x.square()

        assert_replays_bit_exact(fn, (x,), replays=3, what="mark_grouped_tensor")

    def test_te_column_parallel_linear_replays(self):
        seeded()
        module = TEColumnParallelLinear(
            HIDDEN,
            FFN,
            config=_config(),
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=True,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        x = torch.randn(
            TOKENS // 2, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            module, (x,), replays=3, contention=True, what="TEColumnParallelLinear"
        )

    @pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell")
    def test_te_lm_head_two_uses_replays(self):
        """The MXFP8 LM head used twice in one backward pass, as by the main and MTP heads,
        with its weight gradient accumulated into main_grad."""
        seeded()
        config = _config(
            fp8="hybrid",
            fp8_recipe="mxfp8",
            fp8_output_proj=True,
            gradient_accumulation_fusion=True,
        )
        head = TELMHeadColumnParallelLinear(
            HIDDEN, 4096, config=config, init_method=init_method_normal(0.02), bias=False
        ).cuda()
        # Called twice per microbatch: as for MTP's repeated layers, TE gets no
        # is_first_microbatch, so neither call overwrites main_grad.
        head.is_repeated_layer = True
        head.weight.main_grad = torch.zeros_like(head.weight, dtype=torch.float32)
        head.weight.grad_added_to_main_grad = False

        class TwoUses(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = head

            def forward(self, x, y):
                return self.head(x)[0] + self.head(y)[0]

        x, y = (
            torch.randn(1024, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)
        )
        module = TwoUses()
        _, grads = assert_module_replays_bit_exact(
            module, (x, y), replays=3, contention=True, what="TELMHeadColumnParallelLinear x2"
        )
        assert "chunk0.head.weight" in grads
        assert torch.count_nonzero(grads["chunk0.head.weight"]) > 0

    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 and NVFP4 require Blackwell")
    @pytest.mark.parametrize("fp8_param", [False, True], ids=["bf16-param", "mxfp8-param"])
    def test_fp4_model_mxfp8_linear_replays(self, fp8_param):
        """A non-expert linear of an FP4 model that quant_recipe runs in MXFP8 inside the NVFP4
        autocast (examples/quantization/fp4_experts_mxfp8_other_linears.yaml)."""
        from megatron.core.fp4_utils import get_fp4_context
        from megatron.core.quantization.quant_config import RecipeConfig

        training_recipe = {"fp8_quantization_recipe": "mxfp8"}
        if fp8_param:
            training_recipe.update(fp8_param=True, param_storage_follows_model_init=True)
        recipe = RecipeConfig.from_config_dict(
            {
                "configs": {
                    "mxfp8": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": training_recipe,
                    }
                },
                "matchers": {
                    "all": {"type": "glob", "enabled": True, "pattern": "*", "config": "mxfp8"}
                },
            }
        )
        seeded()
        config = _config(fp4="e2m1", fp4_param=fp8_param, quant_recipe=recipe)
        with get_fp4_context(config, is_init=True):
            module = TELayerNormColumnParallelLinear(
                HIDDEN,
                FFN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                name="decoder.layers.0.self_attention.linear_qkv",
            ).cuda()
        assert is_mxfp8tensor(module.weight) is fp8_param

        class UnderFp4Autocast(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = module

            def forward(self, x):
                with get_fp4_context(config):
                    return self.linear(x)[0]

        x = torch.randn(
            TOKENS // 2, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            UnderFp4Autocast(), (x,), replays=3, contention=True, what="FP4-model MXFP8 linear"
        )
        assert module.fp8_meta["recipe"].mxfp8()

    @pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell")
    def test_te_lm_head_fp4_replays(self):
        """The LM head of an FP4 model, which runs under its own MXFP8 autocast."""
        seeded()
        config = _config(fp4="e2m1", fp8_output_proj=True)
        head = TELMHeadColumnParallelLinear(
            HIDDEN, 4096, config=config, init_method=init_method_normal(0.02), bias=False
        ).cuda()
        x = torch.randn(1024, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            head, (x,), replays=3, contention=True, what="TELMHeadColumnParallelLinear fp4"
        )
        assert head.fp8_meta["recipe"].mxfp8()

    @pytest.mark.parametrize(
        "backend", ["te", "torch"], ids=["te-general-gemm", "torch-mm-fallback"]
    )
    def test_dsa_indexer_fp32_weights_projection_replays_fwd_bwd(self, backend):
        """Projection outputs and gradients must be independent of the forward's carrier."""
        seeded()
        x = torch.randn(4096, 2, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad_output = torch.randn(4096, 2, 64, device="cuda", dtype=torch.float32)
        linear = SimpleNamespace()

        te_gemm_supported = False
        if backend == "te":
            with torch.no_grad():
                _, te_gemm_supported = _dsa_weights_proj_forward_gemm(
                    x.detach(), weight.detach(), None
                )
            if te_gemm_supported is not True:
                pytest.skip("TE BF16-input/FP32-output general_gemm is not supported")
        indexer = SimpleNamespace(_weights_proj_te_gemm_supported=te_gemm_supported)

        def project(actual_x, actual_weight):
            return _DSAWeightsProjection.apply(actual_x, actual_weight, linear, indexer)

        reference = None
        # Scope creation and teardown must not change the GEMM dispatch or its numerics.
        for carrier in (None, _DSAIndexShareCarrier(), _DSAIndexShareCarrier(), None):
            scope = nullcontext() if carrier is None else _dsa_index_share_carrier_scope(carrier)
            with scope:
                outputs, gradients = assert_replays_bit_exact(
                    project,
                    (x, weight),
                    replays=3,
                    backward=True,
                    grad_outputs={"out": grad_output},
                    contention=True,
                    what=f"DSA weights projection[{backend}, scoped={carrier is not None}]",
                )
            assert outputs["out"].dtype is torch.float32
            assert gradients["in[0]"].dtype is torch.bfloat16
            assert gradients["in[1]"].dtype is torch.bfloat16
            if reference is None:
                reference = outputs, gradients
            for expected, actual in zip(reference, (outputs, gradients)):
                assert actual.keys() == expected.keys()
                for name in expected:
                    assert bytes_equal(expected[name], actual[name]), name
        assert indexer._weights_proj_te_gemm_supported is te_gemm_supported

    @pytest.mark.parametrize("use_relu", [False, True], ids=["no-relu", "relu"])
    @pytest.mark.parametrize("grad", [False, True], ids=["no-grad", "grad"])
    def test_dsa_indexer_compute_index_scores_replays(self, grad, use_relu):
        """Replay the chunked DSA index-score path (no-grad in-place vs grad-collect)."""
        seeded()
        sq, batch, n_heads, head_dim, sk = 9, 2, 4, 8, 7
        q = torch.randn(sq, batch, n_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(sk, batch, head_dim, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(sq, batch, n_heads, device="cuda", dtype=torch.bfloat16)
        if grad:
            q.requires_grad_(True)
            weights.requires_grad_(True)
            k.requires_grad_(True)

        def score(query, head_w, key):
            return _compute_index_scores(query, head_w, key, use_relu=use_relu)

        if grad:
            grad_output = torch.randn(batch, sq, sk, device="cuda", dtype=torch.float32)
            outputs, gradients = assert_replays_bit_exact(
                score,
                (q, weights, k),
                replays=3,
                backward=True,
                grad_outputs={"out": grad_output},
                contention=True,
                what=f"DSA index scores[relu={use_relu}, grad={grad}]",
            )
            assert outputs["out"].dtype is torch.float32
            assert gradients["in[0]"].dtype is torch.bfloat16
            assert gradients["in[1]"].dtype is torch.bfloat16
            assert gradients["in[2]"].dtype is torch.bfloat16
        else:
            outputs, _ = assert_replays_bit_exact(
                score,
                (q, weights, k),
                replays=3,
                backward=False,
                contention=True,
                what=f"DSA index scores[relu={use_relu}, grad={grad}]",
            )
            assert outputs["out"].dtype is torch.float32

    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "mxfp8"])
    @pytest.mark.parametrize(
        "k,n", [(256, 512), (2048, 1536), (768, 2048), (2688, 1856), (1856, 2688)]
    )
    def test_device_metadata_batch_invariant_training(self, monkeypatch, quantized, k, n):
        """Exercise actual grouped TN/NN/NT dispatch, co-batches, and graph replay."""
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import MXFP8BlockScaling
        from transformer_engine.pytorch.module import grouped_linear

        from megatron.core.extensions.transformer_engine import (
            _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR,
        )

        if (
            not _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR
            or not te_supports_batch_invariant_grouped_gemm()
        ):
            pytest.skip("Requires TE grouped-tensor API, SM100, and cuBLASLt 13.5.1")
        monkeypatch.delenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", raising=False)
        calls = set()
        original_mm = grouped_linear.general_grouped_gemm_for_grouped_tensor

        def counted_mm(*args, **kwargs):
            calls.add(kwargs.get("layout", "TN"))
            return original_mm(*args, **kwargs)

        monkeypatch.setattr(grouped_linear, "general_grouped_gemm_for_grouped_tensor", counted_mm)
        seeded()
        config = _config(
            moe_use_grouped_tensor=True,
            moe_grouped_gemm=True,
            num_moe_experts=4,
            fp8="hybrid" if quantized else None,
            fp8_recipe=Fp8Recipe.mxfp8,
            fp8_param=quantized,
        )
        with get_fp8_context(config, 0, is_init=True):
            module = (
                TEGroupedLinear(
                    4,
                    k,
                    n,
                    parallel_mode=None,
                    config=config,
                    init_method=init_method_normal(0.02),
                    bias=False,
                    skip_bias_add=False,
                    is_expert=True,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                )
                .cuda()
                .train()
            )
        target = torch.randn(k, device="cuda", dtype=torch.bfloat16)
        baseline = None

        def check(fn, sizes, row, *, single_token=False):
            nonlocal baseline
            x = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
            if single_token:
                x.zero_()
            offset = 0
            for size in sizes:
                if size:
                    x[offset + size - 32 : offset + size].zero_()
                offset += size
            x[row] = target
            x.requires_grad_(True)
            splits = torch.tensor(sizes, device="cuda", dtype=torch.int64)
            with get_fp8_context(config, 0):
                output, _ = fn(x, splits)
                actual = output[row].detach().clone()
                output[row].float().sum().backward()
            if baseline is None:
                baseline = actual
            torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
            assert torch.isfinite(x.grad).all()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()
            )
            module.zero_grad(set_to_none=True)
            return actual

        with set_batch_invariant_mode(True, backend="te_native"):
            check(module, [256, 256, 256, 256], 0, single_token=True)
            check(module, [512, 256, 0, 768], 73)
            check(module, [1024, 2048, 256, 0], 17)
            sample = torch.randn(2048, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            splits = torch.tensor([512, 512, 512, 512], device="cuda", dtype=torch.int64)
            with get_fp8_context(config, 0):
                assert_module_replays_bit_exact(
                    module,
                    (sample, splits),
                    replays=3,
                    contention=True,
                    what="TE device-metadata fixed-batch forward/backward",
                )
            graphed = te.make_graphed_callables(
                module,
                (sample, splits),
                num_warmup_iters=3,
                enabled=quantized,
                recipe=MXFP8BlockScaling(),
            )
            for sizes, row in (
                ([512, 512, 512, 512], 0),
                ([256, 1024, 768, 0], 73),
                ([1024, 256, 0, 768], 17),
            ):
                assert_replays_bit_exact(
                    lambda: check(graphed, sizes, row),
                    (),
                    replays=3,
                    backward=False,
                    contention=True,
                    what="TE device-metadata co-batch",
                )
        assert calls == {"TN", "NN", "NT"}

    def test_te_row_parallel_linear_replays(self):
        seeded()
        module = TERowParallelLinear(
            FFN,
            HIDDEN,
            config=_config(),
            init_method=init_method_normal(0.02),
            bias=True,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        x = torch.randn(
            TOKENS // 2, 2, FFN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            module, (x,), replays=3, contention=True, what="TERowParallelLinear"
        )

    @pytest.mark.parametrize(
        "layer_name", ["TEColumnParallelLinear", "TELayerNormColumnParallelLinear"]
    )
    def test_unsupported_buffer_name_disables_tp_comm_overlap_for_that_layer_only(self, layer_name):
        """A layer whose userbuffer name TE does not know must not change overlap elsewhere."""
        config = _config(tp_comm_overlap=True)

        def build(tp_comm_buffer_name: str) -> torch.nn.Module:
            return getattr(te_ext, layer_name)(
                HIDDEN,
                FFN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name=tp_comm_buffer_name,
            )

        with pytest.warns(UserWarning, match="q_up_proj"):
            unsupported = build("q_up_proj")
        supported = build("fc1")

        assert config.tp_comm_overlap is True
        assert unsupported.ub_name is None
        assert supported.ub_name == "fc1"

    @pytest.mark.parametrize(
        "layer_name", ["TEColumnParallelLinear", "TELayerNormColumnParallelLinear"]
    )
    @pytest.mark.parametrize(
        "precision",
        [dict(fp4="e2m1"), dict(fp8="hybrid", fp8_recipe="blockwise")],
        ids=["fp4", "blockwise_fp8"],
    )
    def test_precision_without_userbuffers_builds_without_tp_comm_overlap(
        self, layer_name, precision
    ):
        """TE userbuffers do not support FP4 or blockwise FP8, so the layer runs without overlap."""
        config = _config(tp_comm_overlap=True, **precision)

        with pytest.warns(UserWarning, match="FP4 or blockwise FP8"):
            layer = getattr(te_ext, layer_name)(
                HIDDEN,
                FFN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="fc1",
            )

        assert config.tp_comm_overlap is True
        assert layer.ub_name is None

    @pytest.mark.parametrize(
        "layer_name", ["TEColumnParallelLinear", "TELayerNormColumnParallelLinear"]
    )
    @pytest.mark.parametrize("bf16_last_layer", [False, True])
    def test_bf16_layer_in_fp8_model_overlaps_only_with_bf16_user_buffers(
        self, layer_name, bf16_last_layer
    ):
        """A layer the quantization recipe keeps in BF16 needs BF16 userbuffers to overlap."""
        recipe = RecipeConfig.from_config_dict(
            {
                "configs": {
                    "bf16": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": {},
                    }
                },
                "matchers": {
                    "fc1": {
                        "config": "bf16",
                        "type": "glob",
                        "pattern": "*mlp.linear_fc1",
                        "enabled": True,
                    }
                },
            }
        )
        config = _config(
            tp_comm_overlap=True,
            fp8="hybrid",
            fp8_recipe="tensorwise",
            quant_recipe=recipe,
            first_last_layers_bf16=bf16_last_layer,
            num_layers_at_start_in_bf16=0,
            num_layers_at_end_in_bf16=1 if bf16_last_layer else 0,
        )
        warning = (
            nullcontext()
            if bf16_last_layer
            else pytest.warns(UserWarning, match="registers no BF16 user buffers")
        )

        with warning:
            layer = getattr(te_ext, layer_name)(
                HIDDEN,
                FFN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="fc1",
                name="decoder.layers.0.mlp.linear_fc1",
            )

        assert config.tp_comm_overlap is True
        assert layer.ub_name == ("fc1" if bf16_last_layer else None)

    def test_delay_wgrad_compute_builds_without_bulk_wgrad_overlap(self):
        """TE rejects bulk wgrad overlap with delayed wgrad, so the layer overlaps without it."""
        config = _config(
            tp_comm_overlap=True,
            delay_wgrad_compute=True,
            overlap_moe_expert_parallel_comm=True,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            expert_model_parallel_size=4,
            add_bias_linear=False,
        )

        with pytest.warns(UserWarning, match="Disabling tp_comm_bulk_wgrad"):
            layer = te_ext.TELayerNormColumnParallelLinear(
                HIDDEN,
                FFN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="fc1",
            )

        assert config.tp_comm_bulk_wgrad is True
        assert layer.ub_name == "fc1"
        assert layer.ub_bulk_wgrad is False

    def test_lm_head_without_buffer_name_builds_while_tp_comm_overlap_is_on(self):
        """The TE LM head has no userbuffer, so it runs without overlap and changes no other layer."""
        config = _config(
            tp_comm_overlap=True, fp8="hybrid", fp8_recipe="mxfp8", fp8_output_proj=True
        )

        def build(input_size: int, tp_comm_buffer_name: str) -> torch.nn.Module:
            return te_ext.TEColumnParallelLinear(
                input_size,
                HIDDEN,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name=tp_comm_buffer_name,
            )

        with pytest.warns(UserWarning, match="mtp_eh_proj"):
            build(2 * HIDDEN, "mtp_eh_proj")
        lm_head = te_ext.TELMHeadColumnParallelLinear(
            HIDDEN, FFN, config=config, init_method=init_method_normal(0.02), bias=False
        )
        supported = build(HIDDEN, "fc1")

        assert config.tp_comm_overlap is True
        assert lm_head.ub_name is None
        assert supported.ub_name == "fc1"

    @pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
    @pytest.mark.parametrize("zero_centered_gamma", [False, True])
    def test_te_layernorm_column_parallel_linear_replays(self, normalization, zero_centered_gamma):
        seeded()
        config = _config(
            normalization=normalization, layernorm_zero_centered_gamma=zero_centered_gamma
        )
        module = TELayerNormColumnParallelLinear(
            HIDDEN,
            3 * HIDDEN,
            config=config,
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=True,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        assert getattr(module.layer_norm_weight, "is_rmsnorm_weight", False) == (
            normalization == "RMSNorm"
        )
        assert not getattr(module.weight, "is_rmsnorm_weight", False)
        assert not getattr(module.bias, "is_rmsnorm_weight", False)
        # 16k rows stress the cross-row dgamma/dbeta reduction of the norm backward.
        x = torch.randn(TOKENS, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            module,
            (x,),
            replays=3,
            contention=True,
            what=f"TELayerNormColumnParallelLinear[{normalization}]",
        )

    @pytest.mark.parametrize("fused_norm", [False, True], ids=["linear", "layernorm-linear"])
    def test_batch_invariant_linear_3d_input_replays(self, monkeypatch, fused_norm):
        """The GEMM and RMSNorm replacements replay a 3-D input and match its flattened rows."""
        seeded()
        layer_cls = TELayerNormColumnParallelLinear if fused_norm else TEColumnParallelLinear
        module = layer_cls(
            HIDDEN,
            3 * HIDDEN,
            config=_config(normalization="RMSNorm"),
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=True,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        # 2000 rows leave a partial row tile in the persistent GEMM.
        x = torch.randn(1000, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad_output = torch.randn(1000, 2, 3 * HIDDEN, device="cuda", dtype=torch.bfloat16)

        # Count TE's calls into the replacements, so a replay of native TE cannot pass for one.
        calls = {"_te_general_gemm_patched": 0, "_te_apply_normalization_patched": 0}

        def counted(name):
            replacement = getattr(bik, name)

            def wrapper(*args, **kwargs):
                calls[name] += 1
                return replacement(*args, **kwargs)

            return wrapper

        for name in calls:
            monkeypatch.setattr(bik, name, counted(name))

        replays = 3
        with set_batch_invariant_mode(True, backend="triton"):
            outputs, grads = assert_module_replays_bit_exact(
                module,
                (x,),
                grad_output=grad_output,
                replays=replays,
                contention=True,
                what=f"batch-invariant {layer_cls.__name__}[3-D]",
            )
            # The same rows as a 2-D input: the operands' rank must not change a bit.
            module.zero_grad(set_to_none=True)
            x_flat = x.detach().reshape(-1, HIDDEN).requires_grad_(True)
            out_flat, _ = module(x_flat)
            out_flat.backward(grad_output.reshape(-1, 3 * HIDDEN))

        passes = replays + 1
        assert calls["_te_general_gemm_patched"] >= 3 * passes  # forward, dgrad and wgrad
        if fused_norm:
            assert calls["_te_apply_normalization_patched"] >= passes
        else:
            assert calls["_te_apply_normalization_patched"] == 0

        names = ("weight", "bias", "layer_norm_weight") if fused_norm else ("weight", "bias")
        assert set(grads) == {"in[0]"} | {f"chunk0.{name}" for name in names}
        assert outputs["out[0]"].shape == (1000, 2, 3 * HIDDEN)
        assert bytes_equal(out_flat.detach(), outputs["out[0]"].reshape(out_flat.shape))
        assert bytes_equal(x_flat.grad, grads["in[0]"].reshape(x_flat.shape))
        for name in names:
            assert bytes_equal(getattr(module, name).grad, grads[f"chunk0.{name}"]), name

    @pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
    def test_te_norm_replays(self, normalization):
        seeded()
        module = TENorm(_config(normalization=normalization), HIDDEN, eps=1e-5).cuda()
        assert getattr(module.weight, "is_rmsnorm_weight", False) == (normalization == "RMSNorm")
        x = torch.randn(TOKENS, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            module, (x,), replays=3, contention=True, what=f"TENorm[{normalization}]"
        )

    @pytest.mark.skipif(TEFusedMLP is None, reason="TE operation-based MLP is unavailable")
    @pytest.mark.parametrize("hash_threshold", [None, 0])
    def test_te_fused_mlp_builder_replays(self, hash_threshold):
        seeded()
        module = TEFusedMLP.as_mlp_submodule(
            submodules=MLPSubmodules(
                linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
            ),
            config=_config(normalization="RMSNorm", gradient_accumulation_fusion=False),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"]),
            is_mtp_layer=False,
            hash_moe_layer_threshold=hash_threshold,
        ).cuda()
        x = torch.randn(
            TOKENS // 2, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            module, (x,), replays=3, contention=True, what=f"TEFusedMLP[hash={hash_threshold}]"
        )

    @pytest.mark.skipif(TEFusedMLP is None, reason="TE operation-based MLP is unavailable")
    @pytest.mark.parametrize(
        "activation_func", [torch.nn.functional.silu, torch.nn.functional.gelu]
    )
    def test_te_fused_mlp_with_te_activation_op_replays(self, activation_func):
        """TEFusedMLP built with the spec's TE activation op (use_te_activation_func)."""
        seeded()
        module = TEFusedMLP.as_mlp_submodule(
            submodules=MLPSubmodules(
                linear_fc1=TELayerNormColumnParallelLinear,
                linear_fc2=TERowParallelLinear,
                activation_func=te_ext.TEActivationOp,
            ),
            config=_config(
                normalization="RMSNorm",
                gradient_accumulation_fusion=False,
                activation_func=activation_func,
                gated_linear_unit=True,
                add_bias_linear=False,
                bias_activation_fusion=False,
                use_te_activation_func=True,
            ),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"]),
            is_mtp_layer=False,
        ).cuda()
        x = torch.randn(
            TOKENS // 2, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            module,
            (x,),
            replays=3,
            contention=True,
            what=f"TEFusedMLP[te_activation={activation_func.__name__}]",
        )

    def test_te_grouped_linear_replays_on_uneven_splits(self):
        seeded()
        module = TEGroupedLinear(
            8,
            HIDDEN,
            FFN,
            parallel_mode=None,
            config=_config(),
            init_method=init_method_normal(0.02),
            bias=False,
            skip_bias_add=False,
            is_expert=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        m_splits = [4096, 13, 0, 2048, 1, 8191, 33, 1999]
        x = torch.randn(
            sum(m_splits), HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        assert_module_replays_bit_exact(
            module, (x, m_splits), replays=3, contention=True, what="TEGroupedLinear"
        )

    @pytest.mark.launch_on_gb200
    def test_te_grouped_linear_bf16_override_replays_under_mxfp8(self):
        """The per-module autocast override also preserves deterministic gradients."""
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        from megatron.core.extensions.transformer_engine import (
            TEQuantizationParams,
            TEQuantizationRecipe,
        )

        available, reason = FP8GlobalStateManager.is_mxfp8_available()
        if not available:
            pytest.skip(reason)
        seeded()
        config = _config(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8)
        module = TEGroupedLinear(
            4,
            256,
            512,
            parallel_mode=None,
            config=config,
            init_method=init_method_normal(0.02),
            bias=False,
            skip_bias_add=False,
            is_expert=True,
        ).cuda()
        module.te_quant_params = TEQuantizationParams(
            training_recipe=TEQuantizationRecipe(), evaluation_recipe=None
        )
        splits = [256, 768, 0, 3072]
        hidden = torch.randn(
            sum(splits), 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        with get_fp8_context(config):
            assert FP8GlobalStateManager.is_fp8_enabled()
            assert_module_replays_bit_exact(
                module,
                (hidden, splits),
                replays=3,
                contention=True,
                what="TEGroupedLinear[BF16 override under MXFP8]",
            )
            assert FP8GlobalStateManager.is_fp8_enabled()
        assert not module.fp8

    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 parameter storage needs Blackwell")
    @pytest.mark.parametrize(
        ("recipe_storage", "global_recipe", "transformer_impl", "middle_uses_mxfp8"),
        [
            ({}, Fp8Recipe.mxfp8, "inference_optimized", True),
            ({"inherit_model_init_context": True}, Fp8Recipe.mxfp8, "inference_optimized", True),
            ({"fp8_param": False}, Fp8Recipe.mxfp8, "inference_optimized", False),
            ({"inherit_model_init_context": False}, Fp8Recipe.mxfp8, "inference_optimized", False),
            ({"fp4_param": False}, Fp8Recipe.mxfp8, "inference_optimized", False),
            ({}, Fp8Recipe.tensorwise, "inference_optimized", False),
            ({}, Fp8Recipe.mxfp8, "transformer_engine", False),
            ({"inherit_model_init_context": True}, Fp8Recipe.mxfp8, "transformer_engine", True),
        ],
        ids=[
            "automatic-inheritance",
            "explicit-inheritance",
            "explicit-bf16-override",
            "explicit-no-inheritance",
            "explicit-fp4-storage-option",
            "mismatched-global-recipe",
            "training-default-unchanged",
            "training-explicit-inheritance",
        ],
    )
    def test_per_module_mxfp8_recipe_model_init_policy(
        self, recipe_storage, global_recipe, transformer_impl, middle_uses_mxfp8
    ):
        """Only inference inherits MXFP8 storage automatically; explicit choices win."""
        training_recipe = {"fp8_quantization_recipe": "mxfp8", "override_quantized_autocast": True}
        training_recipe.update(recipe_storage)
        recipe = RecipeConfig.from_config_dict(
            {
                "configs": {
                    "mxfp8": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": training_recipe,
                    },
                    "bf16": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": {},
                    },
                },
                "matchers": {
                    "routed_expert_fc1": {
                        "config": "mxfp8",
                        "type": "glob",
                        "pattern": "*mlp.experts.linear_fc1",
                        "enabled": True,
                    },
                    "all_other_modules": {
                        "config": "bf16",
                        "type": "glob",
                        "pattern": "*",
                        "enabled": True,
                    },
                },
            }
        )
        config = _config(
            num_layers=3,
            hidden_size=128,
            ffn_hidden_size=256,
            num_attention_heads=4,
            num_query_groups=4,
            kv_channels=32,
            num_moe_experts=2,
            moe_router_topk=2,
            moe_grouped_gemm=True,
            add_bias_linear=False,
            fp8="hybrid",
            fp8_recipe=global_recipe,
            fp8_param=True,
            transformer_impl=transformer_impl,
            normalization="RMSNorm",
            moe_router_dtype="fp32",
            quant_recipe=recipe,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=1,
        )

        def build(layer_number, module_path="mlp.experts.linear_fc1"):
            name = f"decoder.layers.{layer_number}.{module_path}"
            with get_fp8_context(config, layer_number, is_init=True):
                return TEGroupedLinear(
                    2,
                    128,
                    256,
                    parallel_mode=None,
                    config=config,
                    init_method=init_method_normal(0.02),
                    bias=False,
                    skip_bias_add=False,
                    is_expert=True,
                    name=name,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                )

        edge = build(0)
        middle = build(1)
        assert not is_mxfp8tensor(edge.weight0)
        assert is_mxfp8tensor(middle.weight0) is middle_uses_mxfp8

        # The catch-all recipe allocates BF16 directly even inside an MXFP8 layer.
        # Checkpoint loading must preserve the parameter object and its exact BF16 values.
        other = build(1, "mlp.shared_experts.linear_fc1")
        for module in (edge, build(2), other):
            parameter = module.weight0
            assert not is_mxfp8tensor(parameter)
            checkpoint = module.state_dict()
            expected = torch.randn_like(parameter)
            checkpoint["weight0"] = expected
            module.load_state_dict(checkpoint)
            assert module.weight0 is parameter
            assert torch.equal(module.weight0, expected)

    @pytest.mark.parametrize("return_argmax", [False, True])
    def test_te_fused_cross_entropy_replays(self, return_argmax):
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        tokens = TOKENS // 2
        logits = torch.randn(
            tokens, 1, 32768, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        target = torch.randint(0, 32768 * tp_group.size(), (tokens, 1), device="cuda")
        assert_replays_bit_exact(
            lambda l, t: te_cross_entropy(l, t, tp_group, return_argmax=return_argmax),
            (logits, target),
            replays=4,
            what="te_fused_cross_entropy",
        )

    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 needs Blackwell")
    @pytest.mark.parametrize("grad_fp8_format", ["e4m3", "e5m2"])
    def test_te_fused_cross_entropy_mxfp8_grad_replays(self, grad_fp8_format):
        """The MXFP8 gradient of the logits (cross_entropy_mxfp8_grad) replays bit-exactly."""
        if not getattr(te_ext, "_TE_FUSED_PARALLEL_CE_GRAD_QUANTIZER", False):
            pytest.skip(
                "Transformer Engine's parallel_cross_entropy does not accept grad_quantizer"
            )
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        tokens = TOKENS // 2
        logits = torch.randn(tokens, 1, 32768, device="cuda", dtype=torch.bfloat16)
        target = torch.randint(0, 32768 * tp_group.size(), (tokens, 1), device="cuda")
        buffers = (
            "_rowwise_data",
            "_rowwise_scale_inv",
            "_columnwise_data",
            "_columnwise_scale_inv",
        )
        ref = None
        for replay in range(4):
            x = logits.clone().requires_grad_()
            loss = te_cross_entropy(x, target, tp_group, grad_fp8_format=grad_fp8_format)
            (grad,) = torch.autograd.grad(loss, x, torch.ones_like(loss))
            out = [loss.detach().clone()] + [getattr(grad, name).clone() for name in buffers]
            if ref is None:
                ref = out
                continue
            for name, a, b in zip(("loss",) + buffers, out, ref):
                assert bytes_equal(a, b), f"replay {replay}: {name} differs"

    @pytest.mark.parametrize("backend", ["fused", "flash"])
    def test_te_dot_product_attention_replays(self, backend, monkeypatch):
        """GQA causal attention; TE must pick a deterministic backward (NVTE_ALLOW_NONDETERMINISTIC_ALGO=0)."""
        seeded()
        # conftest forces both TE attention backends off per test; pick one explicitly.
        clear_nvte_env_vars()
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1" if backend == "fused" else "0")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "1" if backend == "flash" else "0")
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        # TE caches its backend choice per AttentionParams and only re-selects when the
        # params change, so an env flip alone would replay the previously chosen backend.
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
        config = _config()
        module = TEDotProductAttention(
            config, layer_number=1, attn_mask_type=AttnMaskType.causal, attention_type="self"
        ).cuda()
        s, b, h, hkv, d = 4096, 2, 16, 4, 128
        q = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        cp_group = parallel_state.get_context_parallel_group()
        assert cp_group.size() == 1
        runtime_cp1 = PackedSeqParams(
            qkv_format="sbhd",
            cp_group=cp_group,
            local_cp_size=1,
            cp_partition_mode="contiguous",
            cp_layout_views=None,
        )
        runtime_cp1._gdp_packed_plan = object()
        assert module.cp_group is None
        reference = None

        try:
            # Runtime CP1 retains its singleton metadata but must dispatch the same
            # CP-off kernels as the legacy path, including after metadata is removed.
            for packed_seq_params in (None, runtime_cp1, None):

                def fn(q, k, v):
                    output = module(
                        q, k, v, None, AttnMaskType.causal, packed_seq_params=packed_seq_params
                    )
                    assert module.cp_group is None
                    return output

                result = assert_replays_bit_exact(
                    fn,
                    (q, k, v),
                    replays=4,
                    contention=True,
                    what=f"TEDotProductAttention[{backend},runtime_cp1={packed_seq_params is not None}]",
                )
                assert len(result[1]) == 3  # Replay covers dQ, dK, and dV.
                assert runtime_cp1.cp_group is cp_group
                assert runtime_cp1.local_cp_size == 1
                assert module.cp_group is None
                if reference is None:
                    reference = result
                for expected, actual in zip(reference, result):
                    assert actual.keys() == expected.keys()
                    for name in expected:
                        assert torch.isfinite(actual[name]).all()
                        assert bytes_equal(expected[name], actual[name]), name
        except (RuntimeError, AssertionError) as error:
            if "backend" in str(error).lower() and "avail" in str(error).lower():
                pytest.skip(f"TE has no {backend} attention backend here: {error}")
            raise

    @pytest.mark.parametrize("backend", ["fused", "flash"])
    def test_te_dot_product_attention_softmax_scale_replays(self, backend, monkeypatch):
        """The config-derived scale MLA hands to its core attention replays bit-exactly."""
        seeded()
        # conftest forces both TE attention backends off per test; pick one explicitly.
        clear_nvte_env_vars()
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1" if backend == "fused" else "0")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "1" if backend == "flash" else "0")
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

        def build(softmax_scale):
            return TEDotProductAttention(
                _config(),
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
                softmax_scale=softmax_scale,
            ).cuda()

        s, b, h, hkv, d = 512, 2, 16, 4, 128
        q = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def fn(module):

            def run(q, k, v):
                return module(q, k, v, None, AttnMaskType.causal)

            return run

        try:
            default = assert_replays_bit_exact(
                fn(build(None)),
                (q, k, v),
                replays=3,
                contention=True,
                what=f"TEDotProductAttention[{backend}, default softmax_scale]",
            )
            scaled = assert_replays_bit_exact(
                fn(build(0.25)),
                (q, k, v),
                replays=3,
                contention=True,
                what=f"TEDotProductAttention[{backend}, config softmax_scale]",
            )
        except (RuntimeError, AssertionError) as error:
            if "backend" in str(error).lower() and "avail" in str(error).lower():
                pytest.skip(f"TE has no {backend} attention backend here: {error}")
            raise
        assert len(scaled[1]) == 3  # Replay covers dQ, dK, and dV.
        assert not bytes_equal(default[0]["out"], scaled[0]["out"])


@pytest.mark.single_rank
class TestBatchInvariantPerModuleFP8:
    """Which dense TE linears batch-invariant mode refuses to build. The cases only build
    layers, so they share one model-parallel setup."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def setup_method(self, method):
        model_parallel_cuda_manual_seed(123)

    @pytest.mark.parametrize(
        "backend,precision,rejected",
        [
            ("triton", "fp8", True),
            ("triton", "fp8-eval", True),
            ("triton", "bf16", False),
            ("te_native", "fp8", False),
        ],
        ids=["triton-fp8", "triton-fp8-eval", "triton-bf16", "te-native-fp8"],
    )
    @pytest.mark.parametrize("layer", ["linear", "layernorm-linear"])
    def test_batch_invariant_triton_rejects_per_module_fp8(
        self, backend, precision, rejected, layer
    ):
        """The triton batch-invariant backend replaces TE's dense GEMM with a BF16 kernel, so a
        dense TE linear that quant_recipe makes FP8 fails when it is built, not at its first
        GEMM. A module that trains in BF16 but evaluates in FP8 (fp8-eval) fails the same way."""
        fp8_recipe = {"fp8_quantization_recipe": "mxfp8", "override_nonquantized_autocast": True}
        params = {
            "transformer_engine_config_type": "TEQuantizationParams",
            "training_recipe": fp8_recipe if precision == "fp8" else {},
        }
        if precision == "fp8-eval":
            params["evaluation_recipe"] = fp8_recipe
        recipe = RecipeConfig.from_config_dict(
            {
                "configs": {"fc1": params},
                "matchers": {
                    "fc1": {
                        "config": "fc1",
                        "type": "glob",
                        "pattern": "*linear_fc1",
                        "enabled": True,
                    }
                },
            }
        )
        config = _config(
            batch_invariant_mode=True,
            batch_invariant_backend=backend,
            attention_backend=AttnBackend.flash,
            flash_attention_version=3,
            normalization="RMSNorm",
            quant_recipe=recipe,
        )
        layer_cls = TEColumnParallelLinear if layer == "linear" else TELayerNormColumnParallelLinear

        def build():
            return layer_cls(
                128,
                256,
                config=config,
                init_method=init_method_normal(0.02),
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                name="decoder.layers.0.mlp.linear_fc1",
            )

        if rejected:
            with pytest.raises(ValueError, match="batch_invariant_backend='triton'"):
                build()
        else:
            build()


@pytest.mark.launch_on_gb200
def test_delayed_fp8_amax_replays_on_collection_group():
    """Use the scales from an interleaved pair on the second forward and backward."""
    world_size = Utils.world_size
    if world_size < 4 or world_size % 2:
        pytest.skip("requires at least two pairs of ranks")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires FP8 support")

    # The global amax group spans WORLD. The collection pairs i with i + world_size // 2.
    Utils.initialize_model_parallel()
    try:
        seeded()
        config = _config(fp8="e4m3", fp8_recipe=Fp8Recipe.delayed, fp8_amax_history_len=1)
        rank = torch.distributed.get_rank()
        stride = world_size // 2
        first = rank % stride
        # The higher rank supplies the largest input, the lower rank the largest gradient.
        values = torch.linspace(-1, 1, 32 * 64, device="cuda", dtype=torch.bfloat16).view(32, 64)
        x = (values * (rank + 1)).requires_grad_()
        dy = values * (world_size - rank)

        with Utils.interleaved_group(2) as group:
            groups = ProcessGroupCollection(tp_dp_cp=group)

            def replay(inp):
                # Reset both TE's reduction buffers and the module's local amax history.
                te_ext.FP8GlobalStateManager.reset()
                layer = te.Linear(64, 64, bias=False, params_dtype=torch.bfloat16)

                def step():
                    with get_fp8_context(config, pg_collection=groups):
                        out = layer(inp)
                    dx, dw = torch.autograd.grad(out, (inp, layer.weight), dy)
                    return out, dx, dw

                # Delayed scaling uses each step's reduced amax for the next step.
                step()
                input_scale = layer.fp8_meta["scaling_fwd"].scale[0].clone()
                grad_scale = layer.fp8_meta["scaling_bwd"].scale[0].clone()
                out, dx, dw = step()
                return dict(
                    output=out, dx=dx, dw=dw, input_scale=input_scale, grad_scale=grad_scale
                )

            try:
                result, _ = assert_replays_bit_exact(
                    replay,
                    (x,),
                    backward=False,
                    restore_rng=True,
                    contention=True,
                    what="delayed FP8 amax on a collection group",
                )
            finally:
                # TE retains the group until reset, even after the autocast exits.
                te_ext.FP8GlobalStateManager.reset()

        # E4M3 with margin zero scales the maximum magnitude to 448.
        assert result["out.input_scale"].item() == pytest.approx(448 / (first + stride + 1))
        assert result["out.grad_scale"].item() == pytest.approx(448 / (world_size - first))
        for name in ("out.output", "out.dx", "out.dw"):
            assert torch.isfinite(result[name]).all() and result[name].any()
    finally:
        Utils.destroy_model_parallel()


# --- fused MLP on a module tensor-parallel group ------------------------------------------------


@pytest.mark.parametrize(
    "fused_mlp_class_name",
    [
        pytest.param("TEFusedMLP", id="TEFusedMLP"),
        pytest.param(
            "TEFusedMLPWithGroupedLinear",
            marks=pytest.mark.skipif(
                not is_te_min_version("2.14.0"),
                reason="TEFusedMLPWithGroupedLinear requires Transformer Engine >= 2.14.0",
            ),
            id="TEFusedMLPWithGroupedLinear",
        ),
    ],
)
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_te_fused_mlp_on_a_module_tp_group_replays(
    fused_mlp_class_name, tp_size, sequence_parallel
):
    """The fused MLP replays over its own TP group when the global grid has TP=1.

    The TE ops reduce FC2 over the module's group, so the AllReduce (or ReduceScatter with
    sequence parallelism) runs on a custom group, not on the global TP group. The group is
    strided when the world size exceeds the TP size. Every case checks bit-exact replay; only
    the cases without sequence parallelism also check that FC2 reduced over the group.
    """
    from megatron.core.hyper_comm_grid import HyperCommGrid

    fused_mlp_class = getattr(te_ext, fused_mlp_class_name, None)
    if fused_mlp_class is None:
        pytest.skip(f"{fused_mlp_class_name} is unavailable")
    if Utils.world_size < tp_size or Utils.world_size % tp_size:
        pytest.skip(f"needs a world size divisible by {tp_size}, got {Utils.world_size}")

    Utils.initialize_model_parallel()
    tp_group = None
    try:
        model_parallel_cuda_manual_seed(123)
        # The first grid dimension varies fastest. When the world size exceeds tp_size,
        # consecutive ranks fall in different TP groups, unlike in the global grid.
        grid = HyperCommGrid([Utils.world_size // tp_size, tp_size], ["dp", "tp"])
        tp_group = grid.create_pg("tp")
        assert torch.distributed.get_world_size(tp_group) == tp_size
        # gtp_remat=None stops the linear layers from looking up GTP groups in the global grid.
        pg_collection = ProcessGroupCollection(tp=tp_group, gtp_remat=None)
        config = _config(
            tensor_model_parallel_size=tp_size,
            sequence_parallel=sequence_parallel,
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            gradient_accumulation_fusion=False,
        )
        seeded()
        module = fused_mlp_class(
            config,
            MLPSubmodules(
                linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
            ),
            ffn_hidden_size=config.ffn_hidden_size,
            tp_group=tp_group,
            pg_collection=pg_collection,
        ).cuda()
        # The global grid has TP=1, so every rank built the same weights. Each rank of the module
        # group then holds identical partial sums, and a missing FC2 reduction goes unseen.
        # Distinct weights per rank make each partial sum differ.
        weight_noise = torch.Generator(device="cuda").manual_seed(1000 + tp_group.rank())
        with torch.no_grad():
            for param in module.parameters():
                noise = torch.randn(
                    param.shape, generator=weight_noise, device=param.device, dtype=torch.float32
                )
                param.add_(noise.to(param.dtype), alpha=0.02)

        # Reseeding after the build gives every rank the same full input, whatever RNG the
        # build consumed; sequence parallelism keeps this rank's chunk of its own TP group.
        seeded()
        x = torch.randn(TOKENS // 2, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
        if sequence_parallel:
            x = x.chunk(tp_size)[tp_group.rank()]
        x = x.contiguous().requires_grad_(True)
        outputs, grads = assert_module_replays_bit_exact(
            module,
            (x,),
            replays=3,
            contention=True,
            what=(
                f"{fused_mlp_class_name}[module TP{tp_size}, global TP1, "
                f"sp={sequence_parallel}]"
            ),
        )
        assert "in[0]" in grads
        for tensor in list(outputs.values()) + list(grads.values()):
            assert torch.isfinite(tensor).all()
        if not sequence_parallel:
            # FC2 sums the partial products of the whole TP group, so every rank of the group
            # holds the same output. Without that reduction each rank keeps its own partial sum,
            # which differs per rank because the weights differ.
            out = outputs["out[0]"].contiguous()
            gathered = [torch.empty_like(out) for _ in range(tp_size)]
            torch.distributed.all_gather(gathered, out, group=tp_group)
            for peer in gathered:
                assert bytes_equal(peer, out)
    finally:
        if tp_group is not None:
            # The module ran collectives on this group, so every rank finishes them before the
            # communicator goes away. Utils.destroy_model_parallel does not destroy it.
            torch.cuda.synchronize()
            torch.distributed.barrier()
            torch.distributed.destroy_process_group(tp_group)
        Utils.destroy_model_parallel()


# --- batch-invariant all-gather context parallelism -------------------------------------------


# 8 query heads with 8, 2 and 1 K/V groups.
@pytest.mark.parametrize("cp_size,num_query_groups", [(2, 8), (4, 8), (2, 1), (4, 2)])
@pytest.mark.parametrize("qkv_format", ["sbhd", "thd"])
def test_te_dot_product_attention_batch_invariant_all_gather_cp_replays(
    cp_size, num_query_groups, qkv_format, monkeypatch
):
    """TE's all-gather CP attention on FA4 replays at a fixed CP size."""
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        te_supports_batch_invariant_attention,
    )
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.utils import set_attention_backend

    try:
        from flash_attn.cute import flash_attn_varlen_func  # noqa: F401
    except ImportError:
        pytest.skip("requires FlashAttention-4")
    if not te_supports_batch_invariant_attention():
        pytest.skip("requires TE batch-invariant attention")
    if not is_te_min_version("2.20.0"):
        pytest.skip("all-gather CP with FlashAttention 4 requires Transformer-Engine >= 2.20.0")
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks, got {Utils.world_size}")

    clear_nvte_env_vars()
    # set_attention_backend writes os.environ directly; registering the names here lets
    # monkeypatch restore them after the test.
    for name in (
        "NVTE_FLASH_ATTN",
        "NVTE_FUSED_ATTN",
        "NVTE_UNFUSED_ATTN",
        "NVTE_FLASH_ATTN_V2",
        "NVTE_FLASH_ATTN_V3",
        "NVTE_FLASH_ATTN_V4",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    monkeypatch.setattr(
        te_dpa, "_attention_backends", dict(te_dpa._attention_backends, attention_params=None)
    )
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        seeded()
        heads, head_dim = 8, 128
        config = _config(
            hidden_size=heads * head_dim,
            num_attention_heads=heads,
            num_query_groups=num_query_groups,
            batch_invariant_mode=True,
            flash_attention_version=4,
            attention_backend=AttnBackend.flash,
            context_parallel_size=cp_size,
            cp_comm_type="all_gather",
        )
        # The FA version flags come from the config only through set_attention_backend; without
        # it TE picks FA3 over FA4 when both are installed.
        set_attention_backend(config)
        module = TEDotProductAttention(
            config,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            cp_comm_type="all_gather",
        ).cuda()
        assert module.cp_comm_type == "all_gather"
        assert torch.distributed.get_world_size(module.cp_group) == cp_size

        # Each rank holds its load-balanced share of the sequence for every head.
        lengths = (768, 256, 512, 512)  # Each divisible by 2 * CP4.
        tokens = sum(lengths) // cp_size
        if qkv_format == "thd":
            cu_seqlens = torch.tensor((0,) + lengths, device="cuda").cumsum(0).int()
            # TE reads padded boundaries that are not the unpadded tensor itself as padding
            # between sequences and then disables FA4, so all four share one tensor.
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                cu_seqlens_q_padded=cu_seqlens,
                cu_seqlens_kv_padded=cu_seqlens,
                max_seqlen_q=max(lengths),
                max_seqlen_kv=max(lengths),
            )
            q_shape, kv_shape = (tokens, heads, head_dim), (tokens, num_query_groups, head_dim)
        else:
            packed_seq_params = None
            q_shape, kv_shape = (tokens, 2, heads, head_dim), (
                tokens,
                2,
                num_query_groups,
                head_dim,
            )
        q, k, v = (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for shape in (q_shape, kv_shape, kv_shape)
        )

        def fn(q, k, v):
            return module(q, k, v, None, AttnMaskType.causal, packed_seq_params=packed_seq_params)

        out, grads = assert_replays_bit_exact(
            fn,
            (q, k, v),
            replays=3,
            contention=True,
            what=f"batch-invariant all-gather CP{cp_size}[groups={num_query_groups},{qkv_format}]",
        )
        assert len(grads) == 3  # Replay covers dQ, dK, and dV.
        for tensor in list(out.values()) + list(grads.values()):
            assert torch.isfinite(tensor).all()
        assert te_dpa._attention_backends["use_flash_attention"]
        assert te_dpa._attention_backends["flash_attention_backend"].major == 4
    finally:
        Utils.destroy_model_parallel()


# --- FP8 inference padding under sequence parallelism ------------------------------------------


@pytest.mark.parametrize("parallel_mode", ["column", "row"])
def test_te_linear_fp8_inference_padding_sequence_parallel_replays(parallel_mode):
    """prepare_model_for_fp8_inference pads each rank's sequence chunk and leaves the
    sequence-parallel all-gather (column) or reduce-scatter (row) to TE. Replay that path at
    TP=2 with tensorwise FP8 on chunks that need padding."""
    Utils.initialize_distributed()
    if torch.distributed.get_world_size() % 2:
        pytest.skip("requires a world size divisible by TP=2")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 needs SM 8.9 or newer")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        seeded()
        config = _config(
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            fp8="e4m3",
            fp8_recipe=Fp8Recipe.tensorwise,
        )
        common = dict(
            config=config,
            init_method=init_method_normal(0.02),
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=parallel_state.get_tensor_model_parallel_group(),
        )
        # Rows per rank: not a multiple of the 16-row FP8 alignment, so every chunk is padded.
        chunk = TOKENS // 4 + 4
        if parallel_mode == "column":
            module = TEColumnParallelLinear(HIDDEN, FFN, gather_output=False, **common)
            x = torch.randn(chunk, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
            out_shape = (2 * chunk, 2, FFN // 2)
        else:
            module = TERowParallelLinear(FFN, HIDDEN, input_is_parallel=True, **common)
            x = torch.randn(2 * chunk, 2, FFN // 2, device="cuda", dtype=torch.bfloat16)
            out_shape = (chunk, 2, HIDDEN)

        # The wrapper pads the input of TE's own forward, which TELinear.forward runs first.
        te_rows = []
        te_forward = module._te_forward

        def recording_forward(inp, *args, **kwargs):
            te_rows.append(inp.shape[0])
            return te_forward(inp, *args, **kwargs)

        module._te_forward = recording_forward
        prepare_model_for_fp8_inference(module.eval())

        def fn(x):
            with torch.no_grad(), get_fp8_context(config):
                return module(x)[0]

        outputs, _ = assert_replays_bit_exact(
            fn,
            (x,),
            replays=3,
            backward=False,
            contention=True,
            what=f"FP8-padded TE {parallel_mode}-parallel linear",
        )
        assert te_rows and min(te_rows) > x.shape[0], "the wrapper did not pad the FP8 input"
        assert outputs["out"].shape == out_shape
    finally:
        Utils.destroy_model_parallel()


# --- fused RoPE --------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["sbhd", "thd", "thd_per_token"])
@pytest.mark.parametrize("rotary_interleaved", [False, True])
@pytest.mark.single_rank
def test_te_fused_rope_replays_fwd_bwd(layout, rotary_interleaved, monkeypatch):
    from megatron.core.models.common.embeddings import rope_utils
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

    kernel_name = (
        "fused_apply_rotary_pos_emb_thd" if layout == "thd" else "fused_apply_rotary_pos_emb"
    )
    kernel = getattr(rope_utils, kernel_name)
    if kernel is None:
        pytest.skip("TE fused RoPE unavailable")
    calls = []

    def checked_kernel(t, *args, **kwargs):
        calls.append(t.shape)
        return kernel(t, *args, **kwargs)

    monkeypatch.setattr(rope_utils, kernel_name, checked_kernel)
    Utils.initialize_model_parallel()
    try:
        seeded()
        config = _config(apply_rope_fusion=True, rotary_interleaved=rotary_interleaved)
        s, b, h, d = 4096, 2, 32, 128
        max_seqlen = None if layout == "sbhd" else 2048
        freq_rows = max_seqlen if layout == "thd" else s
        freqs = RotaryEmbedding(
            kv_channels=d, rotary_percent=1.0, rotary_interleaved=rotary_interleaved
        )(freq_rows)
        if layout == "sbhd":
            t = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cu_seqlens = None
        else:
            t = torch.randn(s, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cu_seqlens = torch.tensor([0, 1000, 1500, 2048, 4096], dtype=torch.int32, device="cuda")

        def fn(t):
            return rope_utils.apply_rotary_pos_emb(
                t, freqs, config, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
            )

        outputs, gradients = assert_replays_bit_exact(
            fn,
            (t,),
            replays=3,
            grad_outputs={"out": torch.randn_like(t)},
            contention=True,
            what=f"TE fused RoPE[{layout}, interleaved={rotary_interleaved}]",
        )
        expected_shape = (s, 1, h, d) if layout == "thd_per_token" else t.shape
        assert calls == [expected_shape] * 3
        assert outputs["out"].shape == t.shape
        assert gradients["in[0]"].shape == t.shape
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_te_fused_mla_kv_rope_mxfp8_replays():
    """The fused MLA key/value split + key RoPE + MXFP8 quantization that MLA dispatches with
    use_fused_mla_kv_rope_quant (its backward is the replayed Triton key/value split RoPE)."""
    from megatron.core.transformer import multi_latent_attention as mla

    if not _IS_BLACKWELL or mla.fused_mla_kv_rope_mxfp8 is None:
        pytest.skip("needs Transformer Engine's fused_mla_kv_rope_mxfp8 on SM100+")
    seeded()
    s, b, h = 2048, 2, 16
    kv = torch.randn(s, b, h, 256, device="cuda", dtype=torch.bfloat16)
    kv_down = torch.randn(s, b, 512 + 64, device="cuda", dtype=torch.bfloat16)
    k_pos_emb = kv_down[..., 512:].unsqueeze(-2)
    cos = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def fn(kv, k_pos_emb, cos, sin):
        key, value = mla.fused_mla_kv_rope_mxfp8(kv, k_pos_emb, cos, sin, 128)
        return tuple(
            getattr(t, name)
            for t in (key, value)
            for name in (
                "_rowwise_data",
                "_rowwise_scale_inv",
                "_columnwise_data",
                "_columnwise_scale_inv",
            )
        )

    assert_replays_bit_exact(
        fn,
        (kv, k_pos_emb, cos, sin),
        replays=3,
        backward=False,
        contention=True,
        what="TE fused MLA key/value RoPE + MXFP8",
    )


def test_te_fused_mla_qkv_rope_mxfp8_attn_layout_replays():
    """The query RoPE + MXFP8 kernel and the key/value kernel writing attention's scale layout,
    which use_fused_mla_kv_rope_quant dispatches when TE has them, and the query RoPE backward
    kernel (in place) that is their backward."""
    from megatron.core.transformer import multi_latent_attention as mla

    if not _IS_BLACKWELL or mla.fused_mla_q_rope_mxfp8 is None:
        pytest.skip("needs Transformer Engine's fused_mla_q_rope_mxfp8 on SM100+")
    seeded()
    s, b, h = 2048, 2, 16
    q = torch.randn(s, b, h, 192, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s, b, h, 256, device="cuda", dtype=torch.bfloat16)
    kv_down = torch.randn(s, b, 512 + 64, device="cuda", dtype=torch.bfloat16)
    k_pos_emb = kv_down[..., 512:].unsqueeze(-2)
    dq = torch.randn(s, b, h, 192, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def fn(q, kv, k_pos_emb, dq, cos, sin):
        query = mla.fused_mla_q_rope_mxfp8(q, cos, sin)
        key, value = mla.fused_mla_kv_rope_mxfp8(
            kv, k_pos_emb, cos, sin, 128, transpose_swizzle_scales=True
        )
        dq_rope = mla.fused_mla_q_rope_backward_(dq.clone(), cos, sin)
        return (dq_rope,) + tuple(
            getattr(t, name)
            for t in (query, key, value)
            for name in (
                "_rowwise_data",
                "_rowwise_scale_inv",
                "_columnwise_data",
                "_columnwise_scale_inv",
            )
        )

    assert_replays_bit_exact(
        fn,
        (q, kv, k_pos_emb, dq, cos, sin),
        replays=3,
        backward=False,
        contention=True,
        what="TE fused MLA q/kv RoPE + MXFP8 (attention scale layout)",
    )


def test_te_fused_mla_rope_backward_mxfp8_replays():
    """The query RoPE backward and the key/value split backward that write the up-projection
    gradients in MXFP8, which use_fused_mla_kv_rope_quant dispatches when TE has them."""
    from megatron.core.transformer import multi_latent_attention as mla

    if not _IS_BLACKWELL or mla.fused_mla_q_rope_backward_mxfp8 is None:
        pytest.skip("needs Transformer Engine's fused_mla_q_rope_backward_mxfp8 on SM100+")
    seeded()
    s, b, h = 2048, 2, 16
    dq = torch.randn(s, b, h, 192, device="cuda", dtype=torch.bfloat16)
    dk = torch.randn(s, b, h, 192, device="cuda", dtype=torch.bfloat16)
    dv = torch.randn(s, b, h, 128, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(s, 1, 1, 64, device="cuda", dtype=torch.bfloat16)

    def fn(dq, dk, dv, cos, sin):
        grads = (
            mla.fused_mla_q_rope_backward_mxfp8(dq, cos, sin),
            mla.fused_mla_kv_split_backward_mxfp8(dk, dv, 128),
        )
        return tuple(
            getattr(t, name)
            for t in grads
            for name in (
                "_rowwise_data",
                "_rowwise_scale_inv",
                "_columnwise_data",
                "_columnwise_scale_inv",
            )
        )

    assert_replays_bit_exact(
        fn,
        (dq, dk, dv, cos, sin),
        replays=3,
        backward=False,
        contention=True,
        what="TE fused MLA RoPE backward + MXFP8",
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("space", ["score", "logit"])
@pytest.mark.parametrize("indices_dtype", [None, torch.int64, torch.int16])
@pytest.mark.single_rank
def test_te_quantile_balancing_histogram_replays(dtype, space, indices_dtype):
    """Exercise the QB-capable TE dispatch, including its atomic histogram output."""
    from megatron.core.transformer.moe import moe_utils

    if not moe_utils.fused_topk_with_score_function_supports_qb:
        pytest.skip("requires the Transformer Engine QB fused-router API")
    if space == "logit" and not moe_utils.fused_topk_with_score_function_supports_logit_bias:
        pytest.skip("requires the Transformer Engine logit-bias fused-router API")
    if (
        indices_dtype is not None
        and not moe_utils.fused_topk_with_score_function_supports_topk_indices
    ):
        pytest.skip("requires Transformer Engine dense top-k indices")
    seeded()
    num_tokens, num_experts, topk = 8192, 64, 8
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=dtype, requires_grad=True)
    bias = torch.linspace(-0.1, 0.1, num_experts, device="cuda")
    bounds = torch.tensor([-16.0, 16.0] if space == "logit" else [-1.0, 1.0], device="cuda")
    histogram = torch.zeros(num_experts, 128, device="cuda", dtype=torch.int32)
    span = torch.zeros((), device="cuda")
    dense_output = indices_dtype is not None

    def fn(logits, histogram, span):
        outputs = []
        for microbatch in logits.chunk(2):
            indices = (
                torch.empty(microbatch.shape[0], topk, device="cuda", dtype=indices_dtype)
                if dense_output
                else None
            )
            outputs.append(
                moe_utils.topk_routing_with_score_function(
                    microbatch,
                    topk=topk,
                    score_function="sigmoid",
                    expert_bias=bias,
                    fused=True,
                    dense_output=dense_output,
                    topk_indices=indices,
                    qb_bias_space=space,
                    qb_histogram=histogram,
                    qb_bin_bounds=bounds,
                    qb_logit_span=span if space == "logit" else None,
                )
            )
        return (
            torch.cat([output[0] for output in outputs]),
            torch.cat([output[1] for output in outputs]),
            histogram,
            span,
        )

    outputs, grads = assert_replays_bit_exact(
        fn,
        (logits, histogram, span),
        grad_outputs={
            "out[0]": torch.randn(num_tokens, topk if dense_output else num_experts, device="cuda")
        },
        replays=3,
        contention=True,
        what=f"TE quantile balancing[{space}, {dtype}, {indices_dtype}]",
    )
    assert torch.all(outputs["out[2]"].sum(dim=-1) == num_tokens)
    if dense_output:
        ids = outputs["out[1]"]
        assert ids.shape == (num_tokens, topk) and ids.dtype == indices_dtype
        assert torch.all((ids >= 0) & (ids < num_experts))
        assert torch.all(ids.sort(dim=-1).values.diff(dim=-1) != 0)
    else:
        assert outputs["out[1]"].dtype == torch.bool
        assert torch.all(outputs["out[1]"].sum(dim=-1) == topk)
    if space == "logit":
        raw = logits.detach().float()
        torch.testing.assert_close(outputs["out[3]"], (raw.amax(-1) - raw.amin(-1)).amax())
    assert grads["in[0]"].abs().sum() > 0


@pytest.mark.parametrize("output_mode", ["map", "allocate", "int64", "int16"])
def test_te_logit_quantile_balancing_reference(output_mode):
    """Check real TE selection, unbiased weights, and gradients against an independent oracle."""
    from megatron.core.transformer.moe import moe_utils

    if not (
        moe_utils.fused_topk_with_score_function_supports_qb
        and moe_utils.fused_topk_with_score_function_supports_logit_bias
    ):
        pytest.skip("requires the Transformer Engine logit-bias QB fused-router API")
    dense_output = output_mode != "map"
    if dense_output and not moe_utils.fused_topk_with_score_function_supports_topk_indices:
        pytest.skip("requires Transformer Engine dense top-k indices")
    logits = torch.tensor(
        [[0.0, -2.0, 1.0, 2.0], [-4.0, -1.0, 0.5, 1.5], [2.0, -3.0, 0.0, -1.0]],
        device="cuda",
        requires_grad=True,
    )
    bias = torch.tensor([0.2, 2.5, 0.0, 0.0], device="cuda")
    reference_logits = logits.detach().clone().requires_grad_()
    expected_ids = (reference_logits.detach() + bias).topk(2, dim=-1).indices
    selected = reference_logits.sigmoid().gather(1, expected_ids)
    expected_probs = 2.5 * selected / (selected.sum(-1, keepdim=True) + 1e-20)
    expected = torch.zeros_like(reference_logits).scatter(1, expected_ids, expected_probs)
    indices_dtype = {"int64": torch.int64, "int16": torch.int16}.get(output_mode)
    indices = (
        torch.empty(3, 2, device="cuda", dtype=indices_dtype) if indices_dtype is not None else None
    )
    histogram = torch.zeros(4, 128, device="cuda", dtype=torch.int32)
    span = torch.zeros((), device="cuda")
    probs, routes = moe_utils.topk_routing_with_score_function(
        logits,
        2,
        score_function="sigmoid",
        scaling_factor=2.5,
        expert_bias=bias,
        fused=True,
        dense_output=dense_output,
        topk_indices=indices,
        qb_bias_space="logit",
        qb_histogram=histogram,
        qb_bin_bounds=torch.tensor([-16.0, 16.0], device="cuda"),
        qb_logit_span=span,
    )
    expected_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, expected_ids, True)
    if dense_output:
        assert probs.shape == routes.shape == expected_ids.shape
        assert routes.dtype == (indices_dtype or torch.int64)
        if indices is not None:
            assert routes.data_ptr() == indices.data_ptr()
        actual_map = torch.zeros_like(expected_map).scatter(1, routes.long(), True)
        actual = torch.zeros_like(logits).scatter(1, routes.long(), probs)
    else:
        actual_map, actual = routes, probs
    assert torch.equal(actual_map, expected_map)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
    upstream = torch.arange(logits.numel(), device="cuda", dtype=torch.float32).view_as(logits)
    actual_grad = torch.autograd.grad((actual * upstream).sum(), logits)[0]
    expected_grad = torch.autograd.grad((expected * upstream).sum(), reference_logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-7, rtol=2e-5)
    assert torch.all(histogram.sum(-1) == logits.shape[0])
    torch.testing.assert_close(span, (logits.detach().amax(-1) - logits.detach().amin(-1)).amax())


# --- fused top-k router with dense indices ------------------------------------------------------


@pytest.mark.parametrize("indices_dtype", [torch.int64, torch.int16], ids=["int64", "int16"])
@pytest.mark.single_rank
def test_te_fused_topk_dense_indices_replays(indices_dtype):
    """The fused router wrapper can write dense [tokens, topk] expert ids into a caller-provided
    tensor (flex deepep/ncclep: int64, HybridEP: int16) instead of the bool routing map."""
    from megatron.core.extensions.transformer_engine import (
        fused_topk_with_score_function,
        fused_topk_with_score_function_supports_topk_indices,
    )

    if fused_topk_with_score_function is None:
        pytest.skip("TE fused router unavailable")
    if not fused_topk_with_score_function_supports_topk_indices:
        pytest.skip("TE fused router does not support topk_indices")
    seeded()
    num_tokens, num_experts, topk = 8192, 256, 8
    logits = torch.randn(num_tokens, num_experts, device="cuda", requires_grad=True)
    expert_bias = torch.randn(num_experts, device="cuda") * 0.01

    def fn(logits):
        topk_indices = torch.empty(num_tokens, topk, dtype=indices_dtype, device="cuda")
        probs, routing_map = fused_topk_with_score_function(
            logits=logits,
            topk=topk,
            use_pre_softmax=False,
            num_groups=None,
            group_topk=None,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=expert_bias,
            topk_indices=topk_indices,
        )
        assert routing_map.dtype == indices_dtype and routing_map.shape == (num_tokens, topk)
        return probs, routing_map

    assert_replays_bit_exact(
        fn, (logits,), replays=3, what=f"TE fused topk dense indices[{indices_dtype}]"
    )


@pytest.mark.parametrize(
    "tp,shards,sequence_parallel,mxfp8",
    [
        (2, 4, True, False),
        (4, None, False, False),
        (4, None, True, False),
        pytest.param(4, None, False, True, marks=pytest.mark.launch_on_gb200),
        pytest.param(4, None, True, True, marks=pytest.mark.launch_on_gb200),
    ],
    ids=["tp2-4shards-sp", "tp4-ordered", "tp4-ordered-sp", "tp4-mxfp8", "tp4-mxfp8-sp"],
)
def test_te_row_parallel_linear_batch_invariant_replays(tp, shards, sequence_parallel, mxfp8):
    """Batch-invariant row-parallel forward: ordered TP reduction (TP >= 3) and fixed shards.

    With several shards per rank the forward computes the shard partials itself and the
    backward is the stock row-parallel one; both must replay bit-exactly. MXFP8 with one
    partial per rank keeps TE quantization and autograd before the ordered reduction.
    """
    if Utils.world_size < tp or Utils.world_size % tp != 0:
        pytest.skip(f"needs a multiple of {tp} GPUs")
    if mxfp8:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        available, reason = FP8GlobalStateManager.is_mxfp8_available()
        if not available:
            pytest.skip(reason)
    Utils.initialize_model_parallel(tp, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        seeded()
        config = _config(
            fp8="e4m3" if mxfp8 else None,
            fp8_recipe=Fp8Recipe.mxfp8,
            tensor_model_parallel_size=tp,
            sequence_parallel=sequence_parallel,
            batch_invariant_mode=True,
            batch_invariant_backend="te_native",
            batch_invariant_peer_tp_size=shards,
            add_bias_linear=False,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4 if _IS_BLACKWELL else 3,
        )
        module = TERowParallelLinear(
            FFN,
            HIDDEN,
            config=config,
            init_method=init_method_normal(0.02),
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        x = torch.randn(
            TOKENS // 2, 2, FFN // tp, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        with set_batch_invariant_mode(True, backend="te_native"), get_fp8_context(config):
            assert_module_replays_bit_exact(
                module,
                (x,),
                replays=3,
                contention=True,
                what=f"TERowParallelLinear batch-invariant tp={tp} shards={shards} mxfp8={mxfp8}",
            )
            if mxfp8:
                module.eval()
                prepare_model_for_fp8_inference(module)
                with torch.no_grad():
                    assert_replays_bit_exact(
                        lambda inputs: module(inputs)[0],
                        (x[:12].detach().contiguous(),),
                        replays=3,
                        contention=True,
                        what="MXFP8 padded inference before ordered TP reduction",
                    )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.usefixtures("run_config")
@pytest.mark.parametrize("mode", ["padded", "one_shot_rs", "symmetric_buffers"])
@pytest.mark.parametrize("storage", ["bf16", "mxfp8"])
def test_whole_matrix_lm_loss(mode, monkeypatch, storage):
    """whole_matrix matches row_shard across padded shapes, one-shot RS, and symmetric buffers."""
    import megatron.core.distributed.reduce_scatter_with_fp32_accumulation as rs_fp32
    from megatron.core.tensor_parallel import gtp_symmetric_memory
    from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import _requires_mxfp8
    from tests.unit_tests.generalized_tensor_parallel.gtp_whole_matrix_test_utils import (
        _assert_state_close,
        _case_kwargs,
        _expert_state,
        _owner_harness,
    )

    if Utils.world_size != 4:
        pytest.skip("requires four ranks")
    if storage == "mxfp8":
        _requires_mxfp8()

    mode_overrides = {
        "padded": (
            dict(hidden_size=384, ffn_hidden_size=1280, moe_ffn_hidden_size=1280)
            if storage == "mxfp8"
            else dict(
                hidden_size=144, num_attention_heads=9, ffn_hidden_size=80, moe_ffn_hidden_size=80
            )
        ),
        "one_shot_rs": dict(
            expert_tensor_parallel_num_weight_shards=4,
            tensor_parallel_num_weight_shards=2,
            gtp_remat_reduce_scatter_with_fp32_accumulation=True,
            grad_reduce_in_bf16=True,
        ),
        "symmetric_buffers": dict(
            gtp_expert_remat_nccl_ub=["ag", "rs"],
            num_layers=6,
            hybrid_layer_pattern="*E*E*E",
            hidden_size=1024,
            ffn_hidden_size=1024,
            moe_ffn_hidden_size=1024,
            num_experts=16,
        ),
    }[mode]

    hook_hits = []
    if mode == "one_shot_rs":
        orig = rs_fp32.reduce_scatter_with_fp32_accumulation
        monkeypatch.setattr(
            rs_fp32,
            "reduce_scatter_with_fp32_accumulation",
            lambda *a, **k: hook_hits.append(1) or orig(*a, **k),
        )
    elif mode == "symmetric_buffers":
        orig_ctx = gtp_symmetric_memory.gtp_symm_pool_ctx
        monkeypatch.setattr(
            gtp_symmetric_memory,
            "gtp_symm_pool_ctx",
            lambda group: hook_hits.append(group.size()) or orig_ctx(group),
        )

    losses, states, norms = [], [], []
    fields = ("gradient", "master", "momentum") if mode == "one_shot_rs" else ("master", "momentum")
    for placement in ("row_shard", "whole_matrix"):
        hook_hits.clear()
        kwargs = _case_kwargs(
            placement, expert_model_parallel_size=1 if mode == "one_shot_rs" else 2, storage=storage
        )
        kwargs.update(mode_overrides)
        with _owner_harness() as harness:
            losses.append(harness._run_test_helper(1, "mxfp8", num_steps=4, **kwargs))
            if mode != "symmetric_buffers":
                states.append(_expert_state(harness, fields=fields))
                norms.append(torch.tensor(harness.step_norms))
        if mode != "padded":
            assert hook_hits, f"{placement} did not exercise {mode}"

    if mode == "symmetric_buffers":
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-3, atol=1e-3)
        return
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(norms[0], norms[1], rtol=1e-6, atol=0)
    _assert_state_close(states[0], states[1])
