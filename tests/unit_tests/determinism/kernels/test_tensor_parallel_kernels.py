# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the local (non-TE) tensor-parallel layers and the apex CUDA extensions.

* ``VocabParallelEmbedding``: the deterministic branch (``weight[ids]``) and the default
  ``F.embedding`` path, with heavily duplicated ids so the backward accumulates thousands of
  rows into the same embedding row; with ``gradient_accumulation_fusion`` the weight gradient
  goes straight into ``main_grad`` (``fused_embedding_wgrad``).
* ``vocab_parallel_cross_entropy``: the unfused path deterministic mode relies on.
* ``ColumnParallelLinear`` / ``RowParallelLinear``: cuBLAS GEMMs under the pinned workspace,
  with and without apex ``fused_weight_gradient_mlp_cuda`` gradient-accumulation fusion.
* ``ColumnParallelLinear`` with BF16 inputs and FP32 output: Transformer Engine
  ``general_gemm`` forward plus the corresponding input- and weight-gradient paths.
* apex ``FusedLayerNorm`` (persistent and non-persistent) and ``FusedScaleMaskSoftmax``
  (causal and padding CUDA kernels).
"""

import importlib.util

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import te_general_gemm
from megatron.core.fusions.fused_embedding_wgrad import accumulate_embedding_wgrad
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.ops.loss.cross_entropy import (
    VocabParallelCrossEntropy,
    vocab_parallel_cross_entropy,
)
from megatron.core.ops.norm import fused_layer_norm
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import attention_mask_func
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)
from tests.unit_tests.determinism.kernels.softmax_offset import (
    assert_softmax_offset_clipping_replays,
)
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HAVE_WGRAD_ACCUM_EXT = importlib.util.find_spec("fused_weight_gradient_mlp_cuda") is not None
HAVE_SCALED_SOFTMAX_EXT = importlib.util.find_spec("scaled_masked_softmax_cuda") is not None and (
    importlib.util.find_spec("scaled_upper_triang_masked_softmax_cuda") is not None
)


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=4096,
        num_attention_heads=32,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        deterministic_mode=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_learnable_softmax_offset_clipping_replays():
    """Every local-attention head shard contributes to repeatable TP norm/clipping."""
    assert_softmax_offset_clipping_replays(DotProductAttention)


class TestTensorParallelLayers:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("declare_boundary", [False, True])
    def test_gtp_dynamic_accumulation_replays(self, declare_boundary, monkeypatch):
        """Changing accumulation windows replay both widened GEMMs and reduced grads exactly."""
        from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
        from megatron.core.tensor_parallel.layers import (
            linear_with_grad_accumulation_and_async_allreduce,
        )

        group = torch.distributed.group.WORLD
        if not gtp.HAVE_TE or group.size() < 2:
            pytest.skip("Requires GTP and at least two ranks")
        seeded(1234 + group.rank())
        monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", False)
        monkeypatch.setattr(gtp.GTP_CONFIG, "weight_prefetch", False)
        model = torch.nn.Module()
        # Keep every shard nonempty under GTP's 16-row alignment.
        model.output_layer = torch.nn.Linear(
            64, 16 * group.size(), bias=False, device="cuda", dtype=torch.bfloat16
        )
        gtp.wrap_module_params_gtp(model.output_layer, ["weight"], group)
        gtp.classify_gtp_remat_chains(model)
        weight = model.output_layer.weight
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        x = torch.randn(16, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def run_windows(inputs):
            results = []
            for count in (2, 4, 1):
                weight.main_grad.zero_()
                weight.grad = None
                for index in range(count):
                    output = linear_with_grad_accumulation_and_async_allreduce(
                        inputs * (index + 1),
                        weight,
                        None,
                        False,
                        False,
                        False,
                        tp_group=group,
                        gtp_remat_size=group.size(),
                    )
                    if declare_boundary and index == count - 1:
                        gtp.finalize_gtp_forward_counts(model)
                    output.sum().backward()
                gtp.wait_for_gtp_grad_reduction_on_current_stream()
                results.append(weight.main_grad.detach().clone())
            return results

        try:
            outputs, _ = assert_replays_bit_exact(
                run_windows, (x,), backward=False, replays=3, what="GTP dynamic accumulation"
            )
            assert all(torch.count_nonzero(value) > 0 for value in outputs.values())
        finally:
            gtp.reset_gtp_state()
            gtp._GTP_PARAMS.clear()

    def test_gtp_vocab_parallel_embedding_lookup_replays(self, monkeypatch):
        """GTP VocabParallelEmbedding accumulates duplicate-ID fused embedding wgrads across
        repeated uses and replays bit-exactly."""
        from megatron.core.fusions.fused_embedding_wgrad import can_accumulate_embedding_wgrad
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

        group = torch.distributed.group.WORLD
        if not gtp.HAVE_TE or group.size() < 2:
            pytest.skip("Requires GTP and at least two ranks")
        seeded(4321 + group.rank())
        monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", False)
        monkeypatch.setattr(gtp.GTP_CONFIG, "weight_prefetch", False)

        vocab_size = 128 * group.size()
        hidden_size = 64
        config = _config(deterministic_mode=False)
        pg_collection = ProcessGroupCollection(
            tp=parallel_state.get_tensor_model_parallel_group(), gtp_remat=group
        )
        model = torch.nn.Module()
        model.word_embeddings = VocabParallelEmbedding(
            vocab_size,
            hidden_size,
            init_method=init_method_normal(0.02),
            config=config,
            pg_collection=pg_collection,
        ).cuda()
        gtp.classify_gtp_remat_chains(model)
        weight = model.word_embeddings.weight
        assert weight._wgrad_accum_enabled
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)

        # 4096 tokens with 8 distinct IDs per rank exercises fused accumulate_embedding_wgrad
        # with heavy duplicates across every GTP shard.
        ids = torch.randint(0, 8 * group.size(), (1, 4096), device="cuda") * 16
        upstream = torch.randn(1, 4096, hidden_size, device="cuda", dtype=torch.bfloat16)
        assert can_accumulate_embedding_wgrad(
            ids, upstream, torch.empty(vocab_size, hidden_size, device="cuda", dtype=torch.float32)
        )

        def run_lookup(token_ids, grad_out):
            weight.main_grad.zero_()
            weight.grad = None
            outputs = []
            for scale in (1.0, 2.0):
                out = model.word_embeddings(token_ids)
                outputs.append(out.detach().clone())
                if scale == 2.0:
                    gtp.finalize_gtp_forward_counts(model)
                out.backward(grad_out * scale)
            gtp.wait_for_gtp_grad_reduction_on_current_stream()
            outputs.append(weight.main_grad.detach().clone())
            return outputs

        try:
            outputs, _ = assert_replays_bit_exact(
                run_lookup,
                (ids, upstream),
                backward=False,
                replays=3,
                contention=True,
                what="GTP VocabParallelEmbedding lookup",
            )
            assert all(torch.count_nonzero(value) > 0 for value in outputs.values())
        finally:
            gtp.reset_gtp_state()
            gtp._GTP_PARAMS.clear()
            gtp.get_global_GTP_cache().clear()

    @pytest.mark.parametrize(
        "deterministic_branch", [True, False], ids=["weight_index", "F.embedding"]
    )
    @pytest.mark.single_rank
    def test_vocab_parallel_embedding_backward_replays(self, deterministic_branch):
        """64 distinct ids over 32k positions: ~500 duplicate rows accumulate per embedding row."""
        seeded()
        config = _config(deterministic_mode=deterministic_branch)
        module = VocabParallelEmbedding(
            8192, 1024, init_method=init_method_normal(0.02), config=config
        ).cuda()
        ids = torch.randint(0, 64, (8, 4096), device="cuda") * 100
        with deterministic_algorithms(deterministic_branch):
            assert_module_replays_bit_exact(
                module,
                (ids,),
                replays=4,
                what=f"VocabParallelEmbedding[det={deterministic_branch}]",
            )

    @pytest.mark.single_rank
    def test_vocab_parallel_embedding_wgrad_fusion_replays(self):
        """gradient_accumulation_fusion: 64 distinct ids over 4096 positions accumulate into
        main_grad through the sorted partial sums of ``fused_embedding_wgrad``."""
        seeded()
        config = _config(deterministic_mode=False, gradient_accumulation_fusion=True)
        module = VocabParallelEmbedding(
            8192, 1024, init_method=init_method_normal(0.02), config=config
        ).cuda()
        module.weight.main_grad = torch.zeros_like(module.weight, dtype=torch.float32)
        module.weight.grad_added_to_main_grad = False
        ids = torch.randint(0, 64, (1, 4096), device="cuda") * 100
        assert_module_replays_bit_exact(
            module,
            (ids,),
            replays=4,
            contention=True,
            what="VocabParallelEmbedding[gradient_accumulation_fusion]",
        )
        assert module.weight.grad_added_to_main_grad

    @pytest.mark.single_rank
    def test_accumulate_embedding_wgrad_replays(self):
        seeded()
        ids = torch.randint(0, 64, (1, 4096), device="cuda") * 100
        grad = torch.randn(1, 4096, 1024, device="cuda", dtype=torch.bfloat16)
        main_grad = torch.randn(8192, 1024, device="cuda")

        def accumulate(ids, grad, main_grad):
            accumulate_embedding_wgrad(ids, grad, main_grad)
            return main_grad

        assert_replays_bit_exact(
            accumulate,
            (ids, grad, main_grad),
            replays=3,
            backward=False,
            contention=True,
            what="accumulate_embedding_wgrad",
        )

    @pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
    @pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "bi"])
    @pytest.mark.single_rank
    def test_vocab_parallel_cross_entropy_replays(self, label_smoothing, batch_invariant):
        """batch_invariant: the fixed-order vocab-shard sum and the ordered TP fold."""
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        logits = torch.randn(4096, 32768, device="cuda", dtype=torch.float32, requires_grad=True)
        target = torch.randint(0, 32768 * tp_group.size(), (4096,), device="cuda")
        with set_batch_invariant_mode(batch_invariant):
            assert_replays_bit_exact(
                lambda l, t: vocab_parallel_cross_entropy(l, t, label_smoothing, tp_group),
                (logits, target),
                replays=3,
                what="vocab_parallel_cross_entropy",
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    @pytest.mark.single_rank
    def test_vocab_parallel_cross_entropy_staged_helpers_match_composite(self, dtype):
        """The fused path calls the read-only gather, the in-place exp and the in-place gradient
        scaling as separate steps (each compiled on its own); they must produce exactly the
        bytes of the composite ``calculate_predicted_logits`` / ``calculate_gradients``."""
        seeded()
        vocab = 32768
        logits = torch.randn(4096, vocab, device="cuda", dtype=dtype)
        target = torch.randint(0, vocab, (4096,), device="cuda")
        grad_output = torch.rand(4096, device="cuda", dtype=torch.float32)

        composite, logits_max = VocabParallelCrossEntropy.calculate_logits_max(logits.clone())
        staged, staged_max = VocabParallelCrossEntropy.calculate_logits_max(logits.clone())
        assert torch.equal(logits_max, staged_max)

        target_mask, masked_target_1d, predicted, sum_exp, exp_logits = (
            VocabParallelCrossEntropy.calculate_predicted_logits(
                composite, target, logits_max, 0, vocab
            )
        )
        s_mask, s_masked_target_1d, s_predicted = VocabParallelCrossEntropy.gather_predicted_logits(
            staged, target, staged_max, 0, vocab
        )
        assert torch.equal(staged, logits), "gather_predicted_logits must not modify logits"
        VocabParallelCrossEntropy.exp_logits_inplace(staged, staged_max)
        for name, a, b in (
            ("target_mask", target_mask, s_mask),
            ("masked_target_1d", masked_target_1d, s_masked_target_1d),
            ("predicted_logits", predicted, s_predicted),
            ("exp_logits", exp_logits, staged),
            ("sum_exp_logits", sum_exp, staged.sum(dim=-1)),
        ):
            assert torch.equal(a, b), f"{name} differs between staged and composite forward"

        softmax = exp_logits / sum_exp.unsqueeze(dim=-1)
        grad_2d, arange_1d, softmax_update, grad_input = (
            VocabParallelCrossEntropy.prepare_gradient_calculation_operands(
                softmax.clone(), target_mask
            )
        )
        composite_grad = VocabParallelCrossEntropy.calculate_gradients(
            grad_2d, arange_1d, masked_target_1d, softmax_update, grad_input, grad_output
        )
        grad_2d, arange_1d, softmax_update, grad_input = (
            VocabParallelCrossEntropy.prepare_gradient_calculation_operands(
                softmax.clone(), target_mask
            )
        )
        grad_2d[arange_1d, masked_target_1d] -= softmax_update
        VocabParallelCrossEntropy.scale_gradients_inplace(grad_input, grad_output)
        assert torch.equal(composite_grad, grad_input), "staged backward differs from composite"

    @pytest.mark.parametrize(
        "grad_accum_fusion",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.skipif(
                    not HAVE_WGRAD_ACCUM_EXT, reason="apex fused_weight_gradient_mlp_cuda missing"
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("layer", ["column", "row"])
    @pytest.mark.single_rank
    def test_local_linear_layers_replay(self, layer, grad_accum_fusion):
        seeded()
        config = _config(gradient_accumulation_fusion=grad_accum_fusion)
        if layer == "column":
            module = ColumnParallelLinear(
                4096, 16384, config=config, init_method=init_method_normal(0.02), bias=True
            ).cuda()
            x = torch.randn(4096, 2, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        else:
            module = RowParallelLinear(
                16384,
                4096,
                config=config,
                init_method=init_method_normal(0.02),
                bias=True,
                input_is_parallel=True,
                skip_bias_add=False,
            ).cuda()
            x = torch.randn(4096, 2, 16384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        if grad_accum_fusion:
            # The fused wgrad kernel accumulates into a caller-owned fp32 buffer.
            module.weight.main_grad = torch.zeros_like(module.weight, dtype=torch.float32)
        assert_module_replays_bit_exact(
            module,
            (x,),
            replays=3,
            contention=True,
            what=f"{layer} linear[fusion={grad_accum_fusion}]",
        )

    @pytest.mark.skipif(
        te_general_gemm is None, reason="Transformer Engine general_gemm is not available"
    )
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.single_rank
    def test_column_parallel_linear_fp32_output_replays(self, bias):
        """Replay the mixed-output GEMM used by FP32 language-model logits."""
        seeded()
        config = _config(hidden_size=512, num_attention_heads=8)
        module = ColumnParallelLinear(
            512,
            1024,
            config=config,
            init_method=init_method_normal(0.02),
            bias=bias,
            output_dtype=torch.float32,
        ).cuda()
        if bias:
            # The bias is zero-initialized; give the GEMM epilogue values to add.
            torch.nn.init.normal_(module.bias, std=0.02)
        x = torch.randn(2048, 2, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        outputs, _ = assert_module_replays_bit_exact(
            module,
            (x,),
            replays=3,
            contention=True,
            what=f"column linear[bf16 input, fp32 output, bias={bias}]",
        )
        assert outputs["out[0]"].dtype is torch.float32


# --- apex fused layer norm ------------------------------------------------------------------


@pytest.mark.skipif(
    not (fused_layer_norm.HAVE_PERSIST_LAYER_NORM or fused_layer_norm.HAVE_FUSED_LAYER_NORM),
    reason="apex fused layer norm unavailable",
)
@pytest.mark.parametrize("hidden", [4096, 4000], ids=["persistent", "non-persistent"])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
@pytest.mark.single_rank
def test_fused_layer_norm_replays(hidden, zero_centered_gamma):
    """dgamma/dbeta reduce over 8192 rows -- the cross-row reduction apex has to order."""
    seeded()
    config = _config(
        hidden_size=hidden,
        normalization="LayerNorm",
        layernorm_zero_centered_gamma=zero_centered_gamma,
    )
    module = (
        fused_layer_norm.FusedLayerNorm(
            config,
            hidden,
            eps=1e-5,
            persist_layer_norm=True,
            zero_centered_gamma=zero_centered_gamma,
        )
        .cuda()
        .to(torch.bfloat16)
    )
    x = torch.randn(8192, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert_module_replays_bit_exact(
        module, (x,), replays=3, contention=True, what=f"FusedLayerNorm[{hidden}]"
    )


# --- apex fused scale-mask softmax -------------------------------------------------------


@pytest.mark.skipif(not HAVE_SCALED_SOFTMAX_EXT, reason="apex scaled softmax extensions missing")
@pytest.mark.parametrize("mask_type", [AttnMaskType.causal, AttnMaskType.padding])
@pytest.mark.single_rank
def test_fused_scale_mask_softmax_replays(mask_type):
    seeded()
    module = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=True,
        attn_mask_type=mask_type,
        scaled_masked_softmax_fusion=True,
        mask_func=attention_mask_func,
        softmax_in_fp32=True,
        scale=None,
    )
    b, np_, sq, sk = 4, 16, 2048, 2048
    scores = torch.randn(b, np_, sq, sk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if mask_type == AttnMaskType.causal:
        mask = None
    else:
        mask = torch.rand(b, 1, sq, sk, device="cuda") < 0.2
    assert module.is_kernel_available(mask, b, np_, sq, sk), "fused softmax kernel not selected"
    assert_replays_bit_exact(
        lambda s: module(s, mask),
        (scores,),
        replays=3,
        what=f"FusedScaleMaskSoftmax[{mask_type.name}]",
    )


@pytest.mark.parametrize("with_caller_mask", [False, True], ids=["swa", "swa+padding"])
@pytest.mark.single_rank
def test_sliding_window_softmax_torch_path_replays(with_caller_mask):
    """The torch fallback path behind ``window_size``: the sliding-window mask alone, and
    composed with a caller-provided padding mask (which used to be silently discarded).
    ``window_size`` never routes to the apex kernel, so this covers ``forward_torch_softmax``
    for both fwd and bwd, with and without the composed mask."""
    seeded()
    module = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=True,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=False,
        mask_func=attention_mask_func,
        softmax_in_fp32=True,
        scale=None,
        window_size=(128, 0),
    )
    b, np_, sq, sk = 2, 8, 512, 512
    scores = torch.randn(b, np_, sq, sk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = (torch.rand(b, 1, sq, sk, device="cuda") < 0.2) if with_caller_mask else None
    assert not module.is_kernel_available(mask, b, np_, sq, sk), "expected the torch path"
    assert_replays_bit_exact(
        lambda s: module(s, mask),
        (scores,),
        replays=3,
        what=f"FusedScaleMaskSoftmax[torch, swa{'+padding' if with_caller_mask else ''}]",
    )


@pytest.mark.skipif(not HAVE_SCALED_SOFTMAX_EXT, reason="apex scaled softmax extensions missing")
@pytest.mark.parametrize("with_caller_mask", [False, True], ids=["swa", "swa+padding"])
@pytest.mark.single_rank
def test_windowed_config_with_fusion_uses_torch_path_replays(with_caller_mask):
    """A windowed config must not route to the apex fused kernels (issue #7847).

    The fused kernels have no window parameter, so selecting them for a
    windowed config silently computes full-causal attention. Windowed configs
    must therefore fall through to ``forward_torch_softmax`` even when every
    shape/dtype gate would admit the kernel; this covers that routed path for
    both fwd and bwd, with and without a composed caller mask.
    """
    seeded()
    module = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=True,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=True,
        mask_func=attention_mask_func,
        softmax_in_fp32=True,
        scale=None,
        window_size=(128, 0),
    )
    b, np_, sq, sk = 2, 8, 512, 512
    scores = torch.randn(b, np_, sq, sk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = (torch.rand(b, 1, sq, sk, device="cuda") < 0.2) if with_caller_mask else None
    assert not module.is_kernel_available(mask, b, np_, sq, sk), "windowed config took fused path"
    assert_replays_bit_exact(
        lambda s: module(s, mask),
        (scores,),
        replays=3,
        what=f"FusedScaleMaskSoftmax[torch, swa-fusion{'+padding' if with_caller_mask else ''}]",
    )
