# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DSv4 backend, packed-layout and CP parity; run on at least 4 GPUs."""

import inspect
import json
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.extensions.te_batched_linear import TEBatchedLinear
from megatron.core.extensions.transformer_engine import HAVE_TE, TELinear
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import mappings
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
    packed_sparse_attention,
    shared_prefix,
    shared_prefix_cp,
)
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
    HAVE_HADAMARD,
    _build_attention,
    _make_config,
)

pytestmark = pytest.mark.launch_on_gb200


@pytest.fixture(autouse=True)
def fresh_packed_compile_cache():
    """Isolate independent layouts without changing the production recompile limit."""
    # Keep compiled state shared between CP/reference or replay arms within one case.
    # Carrying every parameterized layout into the next case can exhaust Dynamo's limit.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires compiled CUDA metadata")
@pytest.mark.parametrize("cu_values", [(0, 128, 256), (0, 0, 128, 128, 256), (0, 96, 256)])
@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("torch_deterministic", [False, True])
def test_compiled_packed_metadata_matches_document_positions(cu_values, ratio, torch_deterministic):
    """Compiled metadata must preserve real document positions, including empty segments."""
    cu = torch.tensor(cu_values, dtype=torch.int32, device="cuda")
    capacity = 40 if ratio == 4 else 2
    halo = 8 if ratio == 4 else ratio
    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(torch_deterministic)
    try:
        for start in (0, 128):
            hidden = torch.arange(start, start + 128, device="cuda").float().view(128, 1, 1)
            boundary = (
                torch.arange(start - 128, start, device="cuda").float().view(128, 1, 1)
                if start
                else hidden[:0]
            )
            args = (hidden, boundary, cu, start, ratio, halo, capacity, 2)
            expected = packed_layout._compact_compressor_input(*args)
            actual = packed_layout._compiled_compactor(*args)
            for reference, result in zip(expected, actual):
                assert torch.equal(reference, result)
            # An independent integer oracle also protects the eager reference.
            ids, positions, source_rows = [], [], []
            for begin, end in zip(cu_values, cu_values[1:]):
                first = (max(start - halo - begin, 0) + ratio - 1) // ratio
                stop = (min(end, start + 128) - begin) // ratio
                if begin < start + 128 and end > start:
                    for group in range(first, max(first, stop)):
                        ids.append(group)
                        positions.append(group * ratio)
                        assert 0 <= group * ratio < end - begin
                        source_rows.extend(
                            range(begin + group * ratio, begin + (group + 1) * ratio)
                        )
            valid_groups = len(ids)
            ids.extend([-1] * (capacity - valid_groups))
            positions.extend([0] * (capacity - valid_groups))
            source_rows.extend([0] * ((capacity - valid_groups) * ratio))
            assert actual[1].tolist() == ids
            assert actual[2].tolist() == positions
            assert actual[0].flatten().tolist() == source_rows
            # The other compiled bucketize consumer must retain every window row.
            index_args = (cu, start, 128, boundary.shape[0], 128, ratio, 0)
            index_expected = packed_layout._build_attention_indices(*index_args)
            index_actual = packed_layout._compiled_attention_indices(*index_args)
            for reference, result in zip(index_expected, index_actual):
                if reference is None:
                    assert result is None
                else:
                    assert torch.equal(reference, result)
            assert (index_actual[1] > 0).all()
    finally:
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn)


class _CP1:
    @staticmethod
    def size():
        return 1

    @staticmethod
    def rank():
        return 0


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.single_rank
def test_packed_deterministic_mode_preserves_layout_validation(deterministic):
    """The deterministic path supports packed inputs without weakening layout checks."""
    cu = torch.tensor([0, 4], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=4, max_seqlen_kv=4
    )
    config = SimpleNamespace(
        dsa_kernel_backend="cudnn",
        deterministic_mode=deterministic,
        attention_cp_layout="contiguous",
    )
    cp_utils.validate_packed_inputs(packed, config, _CP1())
    packed.qkv_format = "sbhd"
    with pytest.raises(ValueError, match="qkv_format='thd'"):
        cp_utils.validate_packed_inputs(packed, config, _CP1())
    packed.qkv_format = "thd"
    config.dsa_kernel_backend = "none"
    with pytest.raises(ValueError, match="requires dsa_kernel_backend='cudnn'"):
        cp_utils.validate_packed_inputs(packed, config, _CP1())


def _similarities(actual, expected):
    a, b = actual.flatten().double(), expected.flatten().double()
    cosine = 1.0 if torch.equal(a, b) else torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    denominator = (a.square() + b.square()).sum()
    tensor_sim = (2 * (a * b).sum() / denominator).item() if denominator else 1.0
    return cosine, tensor_sim


def _assert_match(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    # Match dev's CP criteria: direction and magnitude, reduced in FP64.
    cosine, tensor_sim = _similarities(actual, expected)
    assert cosine > 0.999, f"cosine similarity {cosine:.8f} must exceed 0.999"
    assert tensor_sim > 0.999, f"tensor similarity {tensor_sim:.8f} must exceed 0.999"


def _forward_per_document(model, hidden, physical, real):
    """Run the configured SBHD backend without packed layout or CP helpers."""
    outputs = []
    for i, (start, end) in enumerate(zip(physical, physical[1:])):
        length = real[i + 1] - real[i]
        if length:
            output, _ = model(hidden[start : start + length], attention_mask=None)
            outputs.append(output)
        if start + length < end:
            # Keep padding gradients explicitly zero in the reference input.
            outputs.append(hidden[start + length : end] * 0)
    return torch.cat(outputs, dim=0)


def _run_attention(model, hidden, grad, packed, *, documents=None, cp_group=None):
    """Collect real TE FP32 wgrads, or ordinary grads when fusion is disabled."""
    fused_weights = set()
    for module in model.modules():
        fused = (isinstance(module, TELinear) and module.fuse_wgrad_accumulation) or (
            TEBatchedLinear is not None
            and isinstance(module, TEBatchedLinear)
            and module._accumulate_into_main_grad
        )
        if fused:
            module.weight.main_grad = torch.zeros_like(module.weight, dtype=torch.float32)
            fused_weights.add(id(module.weight))
    hidden = hidden.detach().clone().requires_grad_()
    if documents is None:
        output, _ = model(hidden, attention_mask=None, packed_seq_params=packed)
    else:
        output = _forward_per_document(model, hidden, *documents)
    output.backward(grad)
    result = {"output": output.detach(), "input_grad": hidden.grad.detach()}
    for name, param in model.named_parameters():
        value = param.main_grad if id(param) in fused_weights else param.grad
        assert value is not None, f"Missing gradient: {name}"
        value = value.detach().to(dtype=torch.float32, copy=True)
        if cp_group is not None:
            dist.all_reduce(value, group=cp_group)
        result[f"param:{name}"] = value
    return result


@pytest.mark.parametrize("fused", [False, True])
def test_attention_gradient_collection_includes_batched_linear(monkeypatch, fused):
    """Collect and reset both TE linear owners' wgrads without requiring CUDA."""

    class _Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight):
            ctx.save_for_backward(inputs, weight)
            return inputs @ weight.t()

        @staticmethod
        def backward(ctx, grad_output):
            inputs, weight = ctx.saved_tensors
            grad_weight = grad_output.flatten(0, -2).t() @ inputs.flatten(0, -2)
            if fused:
                weight.main_grad.add_(grad_weight)
                grad_weight = None
            return grad_output @ weight, grad_weight

    class _Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))

        def forward(self, inputs):
            return _Linear.apply(inputs, self.weight)

    class _TELinear(_Projection):
        fuse_wgrad_accumulation = fused

    class _TEBatchedLinear(_Projection):
        _accumulate_into_main_grad = fused

    class _Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = _TELinear()
            self.batched = _TEBatchedLinear()

        def forward(self, inputs, **_kwargs):
            return self.linear(inputs) + self.batched(inputs), None

    monkeypatch.setitem(_run_attention.__globals__, "TELinear", _TELinear)
    monkeypatch.setitem(_run_attention.__globals__, "TEBatchedLinear", _TEBatchedLinear)
    model = _Attention()
    hidden = torch.arange(12, dtype=torch.float32).view(4, 1, 3)
    grad = torch.arange(8, dtype=torch.float32).view(4, 1, 2)
    expected_weight_grad = grad.flatten(0, -2).t() @ hidden.flatten(0, -2)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        result = _run_attention(model, hidden, grad, None)
        for name in ("linear", "batched"):
            actual = result[f"param:{name}.weight"]
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, expected_weight_grad, rtol=0, atol=0)
        torch.testing.assert_close(
            result["input_grad"],
            grad @ (model.linear.weight + model.batched.weight),
            rtol=0,
            atol=0,
        )


def _compare_results(actual, expected, label, failures, rows=None):
    """Report every tensor before failing either of dev's similarity gates."""
    assert actual.keys() == expected.keys(), label
    for name, value in actual.items():
        reference = expected[name]
        if rows is not None and not name.startswith("param:"):
            reference = reference[rows]
        a, b = value.float(), reference.float()
        delta = a - b
        energy = b.square().sum().clamp_min(1e-12)
        cosine, tensor_sim = _similarities(value, reference)
        stats = {
            "comparison": label,
            "tensor": name,
            "dtype": str(value.dtype),
            "reference_dtype": str(reference.dtype),
            "relative_l2": (delta.square().sum() / energy).sqrt().item(),
            "max_abs": delta.abs().max().item(),
            "mismatch_fraction": (delta.abs() > 0.06 + 0.06 * b.abs()).float().mean().item(),
            "reference_norm": b.norm().item(),
            "actual_norm": a.norm().item(),
            "cosine": cosine,
            "tensor_sim": tensor_sim,
        }
        try:
            _assert_match(value, reference)
        except AssertionError as error:
            failures.append(f"{label}/{name}: {error}")
            stats["passed"] = False
        else:
            stats["passed"] = True
        print("DSV4_CP_PARITY " + json.dumps(stats), flush=True)


@pytest.mark.flaky
@pytest.mark.flaky_in_dev
@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE and HAVE_HADAMARD),
    reason="needs CUDA, TE and the real Hadamard kernel",
)
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize(
    "ratio,sparse,coeff,recompute,rope_fusion",
    [
        (0, True, 0.0, False, True),
        (4, True, 0.2, True, True),
        (4, False, 0.0, False, True),
        (4, False, 0.2, False, True),
        (128, True, 0.0, True, True),
        (4, True, 0.2, False, False),
    ],
)
def test_packed_cp_matches_full_attention_and_gradients(
    cp_size, ratio, sparse, coeff, recompute, rope_fusion
):
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    pytest.importorskip("flash_mla")
    pytest.importorskip("cudnn.deepseek_sparse_attention")
    # CI builds FlashMLA with FLASH_MLA_DISABLE_SM90=1.
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Fused CSA CP tests require the SM100 kernels included in the CI image")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=cp_size
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = copy(pg)
        ref_pg.cp = _CP1()
        torch.manual_seed(198)
        model_parallel_cuda_manual_seed(198)
        # A rank boundary cuts a document and a ratio-4 group. Real lengths
        # exclude internal padding; a repeated prefix exercises empty documents.
        physical_cu = [0, 133, 133, 1157, 2048]
        real_cu = [0, 129, 129, 1141, 2016]
        cfg = _make_config(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=64,
            v_head_dim=512,
            qk_pos_emb_head_dim=64,
            q_lora_rank=128,
            csa_compress_ratios=[ratio],
            csa_window_size=128,
            dsa_indexer_n_heads=64,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=512,
            dsa_indexer_loss_coeff=coeff,
            dsa_indexer_use_sparse_loss=sparse,
            dsa_kernel_backend="cudnn",
            context_parallel_size=cp_size,
            attention_cp_layout="contiguous",
            linear_cp_layout="contiguous",
            qk_layernorm=True,
            apply_rope_fusion=rope_fusion,
            gradient_accumulation_fusion=True,
            recompute_granularity="selective" if recompute else None,
            recompute_modules=["mla_up_proj"] if recompute else [],
        )
        # Isolate CP: keep the packed layout, backend and recompute settings identical.
        ref_cfg = replace(cfg, context_parallel_size=1)
        model = _build_attention(cfg, 1, pg).cuda()
        reference = _build_attention(ref_cfg, 1, ref_pg).cuda()
        reference.load_state_dict(model.state_dict())
        physical = torch.tensor(physical_cu, dtype=torch.int32, device="cuda")
        real = torch.tensor(real_cu, dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=real,
            cu_seqlens_kv=real,
            cu_seqlens_q_padded=physical,
            cu_seqlens_kv_padded=physical,
            max_seqlen_q=1024,
            max_seqlen_kv=1024,
        )
        whole = torch.randn(2048, 1, 256, dtype=torch.bfloat16, device="cuda")
        grad = torch.randn_like(whole)
        count = whole.shape[0] // cp_size
        rows = slice(pg.cp.rank() * count, (pg.cp.rank() + 1) * count)
        actual = _run_attention(model, whole[rows], grad[rows], packed, cp_group=pg.cp)
        expected = _run_attention(reference, whole, grad, packed)
        failures = []
        label = f"ratio={ratio}:cp={cp_size}:rope_fusion={rope_fusion}:fp32_wgrad"
        _compare_results(actual, expected, f"{label}:cp_vs_fused_cp1", failures, rows)
        if ratio == 4 and coeff == 0:
            for name, value in actual.items():
                if ".indexer." in name:
                    assert torch.count_nonzero(value) == 0, name

        # Check the preceding stages once per configuration, not again for CP4.
        if cp_size == 2:
            state = model.state_dict()

            def run_control(config, *, packed_params=packed, documents=None):
                attention = _build_attention(config, 1, ref_pg).cuda()
                attention.load_state_dict(state)
                return _run_attention(attention, whole, grad, packed_params, documents=documents)

            # The SBHD indexer requires S_q <= S_k * ratio. Use complete ratio-4
            # groups for this comparison, while retaining partial groups in the
            # original THD/CP case above. Both fixtures have 2016 real tokens.
            sbhd_real_cu = [0, 128, 128, 1140, 2016] if ratio == 4 else real_cu
            thd_reference = expected
            if ratio == 4:
                sbhd_real = real.new_tensor(sbhd_real_cu)
                sbhd_packed = replace(packed, cu_seqlens_q=sbhd_real, cu_seqlens_kv=sbhd_real)
                thd_reference = run_control(ref_cfg, packed_params=sbhd_packed)
            documents = (physical_cu, sbhd_real_cu)
            # Sum each document's auxiliary loss using the packed global real-token count.
            sbhd_cfg = replace(
                ref_cfg,
                calculate_per_token_loss=True,
                dsa_indexer_loss_coeff=coeff / sbhd_real_cu[-1],
            )
            native_sbhd = run_control(
                replace(sbhd_cfg, dsa_kernel_backend="none"), documents=documents
            )
            fused_sbhd = run_control(sbhd_cfg, documents=documents)
            _compare_results(fused_sbhd, native_sbhd, f"{label}:sbhd_fused_vs_native", failures)
            _compare_results(thd_reference, fused_sbhd, f"{label}:thd_cp1_vs_fused_sbhd", failures)
            if recompute:
                eager = run_control(
                    replace(ref_cfg, recompute_granularity=None, recompute_modules=[])
                )
                _compare_results(expected, eager, f"{label}:recompute_vs_eager", failures)
        assert not failures, "\n\n".join(failures)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("with_indexer", [False, True])
def test_packed_output_rope_backward_contract(monkeypatch, rotate, deterministic, with_indexer):
    """Packed autograd restores backend inputs without changing the saved output or dO."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        packed_sparse_attention as packed_attention,
    )

    query = torch.randn(4, 2, 4, requires_grad=True)
    kv = torch.randn(4, 4, requires_grad=True)
    sink = torch.zeros(2, requires_grad=True)
    indices = torch.zeros(4, 1, dtype=torch.int32)
    signs = torch.tensor([1.0, 1.0, -1.0, -1.0])
    rope = (
        SimpleNamespace(apply_=lambda x: x.mul_(signs), undo=lambda x, out: out.copy_(x * signs))
        if rotate
        else None
    )
    monkeypatch.setattr(packed_attention, "get_flash_mla_topk_alignment", lambda: 1)
    monkeypatch.setattr(packed_attention, "_ensure_dsa_namespace", lambda: None)
    monkeypatch.setattr(
        packed_attention,
        "_csa_fwd_flash_mla",
        lambda q, *_args, **_kwargs: (q * 2, torch.zeros(4, 2), None),
    )
    seen = []

    def backward(q, k, out, grad, *_args, **_kwargs):
        assert _kwargs["deterministic"] is deterministic
        torch.testing.assert_close(out, q * 2)
        seen.append(grad.clone())
        return grad * 2, torch.zeros_like(k), torch.zeros_like(sink)

    monkeypatch.setattr(packed_attention, "_csa_sparse_attention_backward", backward)
    if with_indexer:
        q_indexer = torch.zeros(4, 1, 2)
        k_indexer = torch.zeros(1, 2)
        weights = torch.ones(4, 1)
        fake_dsa = SimpleNamespace(
            sparse_indexer_score_recompute_wrapper=lambda _q, _k, _w, ids, **_kw: {
                "predict": torch.ones_like(ids, dtype=torch.float32)
            },
            indexer_backward_wrapper=lambda q, w, k, *_args, **_kw: {
                "d_index_q": torch.zeros_like(q),
                "d_index_k": torch.zeros_like(k),
                "d_weights": torch.zeros_like(w),
            },
        )
        monkeypatch.setattr(packed_attention, "_DSA", fake_dsa)
        monkeypatch.setattr(
            packed_attention, "_compute_attn_target", lambda *_args, **_kwargs: torch.zeros(4, 1)
        )
        monkeypatch.setattr(
            packed_attention.csa_indexer_loss_kernels,
            "sparse_kl_loss",
            lambda *_args, **_kwargs: torch.tensor(0.0),
        )
        monkeypatch.setattr(
            packed_attention,
            "async_reduce_scatter_along_first_dim",
            lambda tensor, **_kwargs: SimpleNamespace(tensor=tensor),
        )
        args = (
            query,
            kv,
            sink,
            indices,
            q_indexer,
            k_indexer,
            weights,
            indices,
            kv[3:],
            1.0,
            1.0,
            0.3,
            4,
            True,
            1,
            4,
            (None, None, None),
            None,
            k_indexer,
            kv[3:],
            SimpleNamespace(size=lambda: 1),
            3,
            None,
            SimpleNamespace(handle=None),
            SimpleNamespace(handle=None),
            0,
            None,
        )
        attention_func = packed_attention.FusedCSAIndexerSparseAttnFromTopkFunc
    else:
        args = (query, kv, sink, indices, None, 1.0, 0, None, None)
        attention_func = packed_attention.CSASparseAttnFunc
    if rotate or deterministic:
        args += (rope,)
    if deterministic:
        args += (deterministic,)
    output = attention_func.apply(*args)[0].reshape_as(query)
    saved = output.detach().clone()
    upstream = torch.ones(1, 1, 4).expand_as(output)
    output.backward(upstream)
    expected = torch.ones_like(query) * (signs if rotate else 1)
    torch.testing.assert_close(seen[0], expected)
    torch.testing.assert_close(query.grad, expected * 2)
    torch.testing.assert_close(output, saved)
    assert torch.equal(upstream, torch.ones_like(upstream))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE and HAVE_HADAMARD),
    reason="needs CUDA, TE and the real Hadamard kernel",
)
@pytest.mark.parametrize("ratio", [0, 4, 128])
def test_packed_cp2_full_width_deterministic_replay(ratio, monkeypatch):
    """Real CP2 collectives/kernels: replay attention outputs and every gradient exactly."""
    if Utils.world_size < 2:
        pytest.skip("requires at least two ranks")
    pytest.importorskip("flash_mla")
    dsa = pytest.importorskip("cudnn.deepseek_sparse_attention")
    backward_parameters = inspect.signature(dsa.DSA.sparse_attention_backward_wrapper).parameters
    if "deterministic" not in backward_parameters:
        pytest.skip("deterministic sparse-attention backward needs nvidia-cudnn-frontend >= 1.29")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("deterministic cuDNN sparse attention requires SM10x")
    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=2
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(193)
        model_parallel_cuda_manual_seed(193)
        # Full Flash attention projection/indexer geometry; S256 is only a focused probe.
        cfg = _make_config(
            num_layers=1,
            hidden_size=4096,
            num_attention_heads=64,
            v_head_dim=512,
            qk_pos_emb_head_dim=64,
            q_lora_rank=1024,
            output_projection_groups=8,
            output_projection_lora_rank=1024,
            csa_compress_ratios=[ratio],
            csa_window_size=128,
            dsa_indexer_n_heads=64,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=512,
            dsa_indexer_loss_coeff=0.01 if ratio == 4 else 0.0,
            dsa_indexer_use_sparse_loss=True,
            dsa_kernel_backend="cudnn",
            context_parallel_size=2,
            attention_cp_layout="contiguous",
            linear_cp_layout="contiguous",
            qk_layernorm=True,
            apply_rope_fusion=True,
            gradient_accumulation_fusion=True,
            deterministic_mode=True,
            recompute_granularity="selective",
            recompute_modules=["mla_up_proj"],
        )
        model = _build_attention(cfg, 1, pg).cuda()
        projection_weight = model._linear_o_group_proj_weight
        projection_key = next(
            f"param:{name}"
            for name, parameter in model.named_parameters()
            if parameter is projection_weight
        )
        # One document spans both ranks: rank 1 must differentiate rank 0's keys.
        cu = torch.tensor([0, 256], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu,
            cu_seqlens_kv_padded=cu,
            max_seqlen_q=256,
            max_seqlen_kv=256,
        )
        whole = torch.randn(256, 1, 4096, dtype=torch.bfloat16, device="cuda")
        grad = torch.randn_like(whole)
        rows = slice(pg.cp.rank() * 128, (pg.cp.rank() + 1) * 128)
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        observations = {}
        coverage = []
        real_forward = packed_sparse_attention._csa_fwd_flash_mla
        real_boundary_backward = cp_utils._LeftBoundaryExchange.backward
        real_reduce_scatter = mappings.dist_reduce_scatter_func

        def record_gradient(name, gradient):
            # Record device scalars before communication, but assert only after all
            # ranks have finished both backwards; do not interrupt a peer's collective.
            observations.setdefault(name, []).append(
                torch.isfinite(gradient).all() & (gradient != 0).any()
            )

        def capture_forward(query, kv, indices, scale, **kwargs):
            if pg.cp.rank() == 1:
                observations.setdefault("window_indices", []).append(
                    ((indices >= 0) & (indices < 128)).any()
                )
                if ratio:
                    # KV is [128 halo | 128 local | rank-major compressed rows].
                    # For this document rank 0 owns the first 128/ratio valid groups;
                    # exclude its extra capacity/halo-copy slots from this check.
                    observations.setdefault("compressed_indices", []).append(
                        ((indices >= 256) & (indices < 256 + 128 // ratio)).any()
                    )
            return real_forward(query, kv, indices, scale, **kwargs)

        def capture_boundary_backward(ctx, gradient):
            if pg.cp.rank() == 1:
                record_gradient("halo_grad", gradient)
            return real_boundary_backward(ctx, gradient)

        def capture_reduce_scatter(output, input_, **kwargs):
            if ratio and pg.cp.rank() == 1 and kwargs.get("group") is pg.cp:
                names = {
                    cfg.v_head_dim: "compressed_kv_grad",
                    cfg.dsa_indexer_head_dim: "indexer_k_grad",
                }
                if input_.ndim == 2 and input_.shape[1] in names:
                    # This is rank 1's *unreduced* contribution destined for rank 0,
                    # not a post-reduction gradient that could be entirely rank-local.
                    record_gradient(names[input_.shape[1]], input_[: 128 // ratio])
            return real_reduce_scatter(output, input_, **kwargs)

        monkeypatch.setattr(packed_sparse_attention, "_csa_fwd_flash_mla", capture_forward)
        monkeypatch.setattr(
            cp_utils._LeftBoundaryExchange, "backward", staticmethod(capture_boundary_backward)
        )
        # Observe both the ratio-4 deferred reductions and ratio-128 gather backward.
        monkeypatch.setattr(mappings, "dist_reduce_scatter_func", capture_reduce_scatter)
        results = []
        for _ in range(2):
            observations = {}
            model.zero_grad(set_to_none=True)
            results.append(_run_attention(model, whole[rows], grad[rows], packed, cp_group=pg.cp))
            coverage.append(observations)
        # The grouped projection participates in the packed replay, not only the
        # standalone TE test. Collect the same matrix owner on both backends.
        assert model._linear_o_group_proj_weight is projection_weight
        for result in results:
            projection_grad = result[projection_key]
            assert projection_grad.ndim == 2 and projection_grad.shape == projection_weight.shape
            assert (projection_grad != 0).any(), projection_key
        assert results[0].keys() == results[1].keys()
        for name, first in results[0].items():
            second = results[1][name]
            assert torch.isfinite(first).all() and torch.isfinite(second).all(), name
            assert torch.equal(
                first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)
            ), name
        if pg.cp.rank() == 1:
            required = {"window_indices", "halo_grad"}
            if ratio:
                required.update(("compressed_indices", "compressed_kv_grad"))
            if ratio == 4:
                required.add("indexer_k_grad")
            for replay, observed in enumerate(coverage):
                assert required <= observed.keys(), (ratio, replay, observed.keys())
                checked = {name: all(value.item() for value in observed[name]) for name in required}
                print(
                    "DSV4_CP_REMOTE_BACKWARD "
                    + json.dumps(
                        {
                            "ratio": ratio,
                            "replay": replay,
                            "projection_backend": type(model.linear_o_group_proj).__name__,
                            "checks": checked,
                        }
                    ),
                    flush=True,
                )
                assert all(checked.values()), (ratio, replay, checked)
    finally:
        Utils.destroy_model_parallel()
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE and HAVE_HADAMARD),
    reason="needs CUDA, TE and the real Hadamard kernel",
)
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("loss_coeff", [0.0, 0.3])
def test_packed_deterministic_forward_grad_mode_parity(cp_size, loss_coeff, monkeypatch):
    """Real packed attention preserves key order and output bytes across grad modes."""
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    pytest.importorskip("flash_mla")
    pytest.importorskip("cudnn.deepseek_sparse_attention")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("deterministic cuDNN sparse attention requires SM10x")
    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=cp_size
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(193)
        model_parallel_cuda_manual_seed(193)
        cfg = _make_config(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=64,
            v_head_dim=512,
            qk_pos_emb_head_dim=64,
            q_lora_rank=128,
            csa_compress_ratios=[4],
            csa_window_size=128,
            dsa_indexer_n_heads=64,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=512,
            dsa_indexer_loss_coeff=loss_coeff,
            dsa_indexer_use_sparse_loss=True,
            dsa_kernel_backend="cudnn",
            context_parallel_size=cp_size,
            attention_cp_layout="contiguous",
            linear_cp_layout="contiguous",
            qk_layernorm=True,
            apply_rope_fusion=True,
            gradient_accumulation_fusion=True,
            deterministic_mode=True,
        )
        model = _build_attention(cfg, 1, pg).cuda().train()
        # Include an empty document, internal padding and boundaries that split
        # a document/compression group across CP ranks.
        physical = torch.tensor([0, 0, 133, 512], dtype=torch.int32, device="cuda")
        real = torch.tensor([0, 0, 129, 504], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=real,
            cu_seqlens_kv=real,
            cu_seqlens_q_padded=physical,
            cu_seqlens_kv_padded=physical,
            max_seqlen_q=379,
            max_seqlen_kv=379,
        )
        whole = torch.randn(512, 1, 256, dtype=torch.bfloat16, device="cuda")
        count = whole.shape[0] // cp_size
        start = pg.cp.rank() * count
        hidden = whole[start : start + count].detach().requires_grad_()
        positions = torch.arange(start, start + count, device="cuda")
        padding = ((positions >= 129) & (positions < 133)) | (positions >= 508)
        launches = []
        real_forward = packed_sparse_attention._csa_fwd_flash_mla

        def capture_forward(query, kv, indices, scale, **kwargs):
            lengths = kwargs["topk_length"]
            assert lengths is not None
            launches.append((indices.clone(), lengths.clone()))
            assert (indices[padding] == -1).all(), "padded rows must be sink-only"
            assert (lengths[padding] == 0).all(), "padded rows must have no valid keys"
            return real_forward(query, kv, indices, scale, **kwargs)

        monkeypatch.setattr(packed_sparse_attention, "_csa_fwd_flash_mla", capture_forward)
        outputs = []
        for grad_enabled in (False, True, False, True):
            with torch.set_grad_enabled(grad_enabled):
                output, _ = model(hidden, attention_mask=None, packed_seq_params=packed)
            outputs.append(output.detach().clone())
            assert torch.isfinite(output).all()
            assert torch.count_nonzero(output[padding]) == 0
        assert len(launches) == len(outputs)
        for indices, lengths in launches[1:]:
            assert torch.equal(indices, launches[0][0]), "grad mode changed packed key order"
            assert torch.equal(lengths, launches[0][1]), "grad mode changed packed key lengths"
        for output in outputs[1:]:
            assert torch.equal(
                output.contiguous().view(torch.uint8), outputs[0].contiguous().view(torch.uint8)
            ), "grad mode changed packed forward bytes"
    finally:
        Utils.destroy_model_parallel()
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_TE), reason="requires CUDA and TE")
@pytest.mark.parametrize(
    "ratio,prompt,tail,alignment",
    [
        (0, 5, 5, 1),
        (4, 5, 5, 1),  # Rank 2 has queries but owns no completed group.
        (4, 5, 5, 5),  # Rank 3 is entirely padding while the others exchange rows.
        (128, 129, 131, 1),
    ],
)
def test_shared_prefix_cp4_matches_independent_trajectories(ratio, prompt, tail, alignment):
    """Compare path-local SBHD with a fork inside a compression group and a CP shard."""
    if Utils.world_size < 4:
        pytest.skip("requires 4 ranks")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=4
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = copy(pg)
        ref_pg.cp = _CP1()
        torch.manual_seed(198)
        model_parallel_cuda_manual_seed(198)
        cfg = _make_config(
            num_layers=1,
            csa_compress_ratios=[ratio],
            csa_dense_mode=True,
            csa_window_size=4,
            context_parallel_size=4,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=False,
        )
        layer = _build_attention(cfg, 1, pg).core_attention.cuda()
        ref = _build_attention(
            replace(cfg, context_parallel_size=1), 1, ref_pg
        ).core_attention.cuda()
        ref.load_state_dict(layer.state_dict())

        # Token IDs directly index the input table. Neither reference path uses
        # the planner to choose ancestors, compression groups or gradient edges.
        prefix, first, second = torch.arange(prompt + 2 * tail).split([prompt, tail, tail])
        paths = [torch.cat((prefix, suffix)) for suffix in (first, second)]
        plan = shared_prefix.build_shared_prefix_plan(
            paths,
            [torch.arange(len(path)) for path in paths],
            [prompt, prompt],
            routes=None,
            media=None,
            cp_size=4,
            alignment=alignment,
        )
        rank = pg.cp.rank()
        context = shared_prefix_cp.build_shared_prefix_context(
            plan, rank, window_size=cfg.csa_window_size, ratio=ratio
        ).to("cuda")
        start = rank * plan.local_rows
        rows = slice(start, start + plan.local_rows)
        shapes = [
            (cfg.num_attention_heads, cfg.v_head_dim),
            (1, cfg.v_head_dim),
            (cfg.hidden_size,),
        ]
        inputs = [
            torch.randn(
                plan.padded_rows, 1, *shape, dtype=torch.bfloat16, device="cuda", requires_grad=True
            )
            for shape in shapes
        ]
        local = [t[rows].detach().requires_grad_() for t in inputs]
        paths = [p.cuda() for p in paths]
        expected = []
        for path in paths:
            q, k, x = (t[path] for t in inputs)
            expected.append(ref(q, k, k, attention_mask=None, x=x))
        expected = torch.cat(expected)
        grad = torch.randn_like(expected)
        expected.backward(grad)

        # Two distinct cotangents land on each prompt row. Even a padding-only
        # rank must traverse all collective adjoints with empty selections.
        output = layer.forward_shared_prefix(*local, context, chunk_size=3)
        slots = torch.cat(paths) - start
        owned = (slots >= 0) & (slots < plan.local_rows)
        actual = output.index_select(0, slots[owned])
        actual.backward(grad[owned])
        for name, param in layer.named_parameters():
            reduced = param.grad.float()
            dist.all_reduce(reduced, group=pg.cp)
            _assert_match(reduced, ref.get_parameter(name).grad.float())
        _assert_match(actual, expected[owned])
        assert output[context.shard.rows < 0].count_nonzero() == 0
        for part, full in zip(local, inputs):
            if full.grad is None:
                assert part.grad is None
            else:
                _assert_match(part.grad, full.grad[rows])

        if ratio == 4:
            layer.indexer = torch.nn.Identity()
            with pytest.raises(ValueError, match="learned indexer"):
                layer.forward_shared_prefix(*local, context)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shared_prefix_cp4_local_hybrid_model():
    """Check all three attention types, embeddings, MLPs and output projection against SBHD."""
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.models.hybrid.local_dsv4_spec import local_dsv4_stack_spec

    if Utils.world_size < 4:
        pytest.skip("requires 4 ranks")

    def build_decoder(config, groups):
        return HybridModel(
            config=config,
            hybrid_stack_spec=local_dsv4_stack_spec,
            hybrid_layer_pattern="WCH",
            vocab_size=512,
            max_sequence_length=512,
            position_embedding_type="rope",
            pg_collection=groups,
        ).cuda()

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=4
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = copy(pg)
        ref_pg.cp = pg.tp
        torch.manual_seed(198)
        model_parallel_cuda_manual_seed(198)
        cfg = _make_config(
            num_layers=3,
            csa_compress_ratios=[0, 4, 128],
            csa_dense_mode=True,
            csa_window_size=4,
            transformer_impl="local",
            normalization="RMSNorm",
            qk_layernorm=True,
            context_parallel_size=4,
            global_cp_layout="contiguous",
            linear_cp_layout="contiguous",
            hidden_dropout=0.0,
            attention_dropout=0.0,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=False,
        )
        cfg = replace(cfg, bf16=False, params_dtype=torch.float32)
        model = build_decoder(cfg, pg)
        reference = build_decoder(replace(cfg, context_parallel_size=1), ref_pg)
        reference.load_state_dict(model.state_dict())

        # Local TP1 uses the entire duplicated projections and the same 2D
        # grouped output checkpoint as the TE implementation.
        for layer, factor in zip(model.decoder.layers[1:], (2, 1)):
            state = layer.self_attention.state_dict()
            assert state["linear_q_down_proj.weight"].shape == (cfg.q_lora_rank, cfg.hidden_size)
            assert state["linear_o_group_proj"].shape == (
                cfg.output_projection_groups * cfg.output_projection_lora_rank,
                cfg.num_attention_heads * cfg.v_head_dim // cfg.output_projection_groups,
            )
            for key in ("linear_wkv", "linear_wgate"):
                weight = state[f"core_attention.compressor.{key}.weight"]
                assert weight.shape == (factor * cfg.v_head_dim, cfg.hidden_size)

        # Both the HCA group and the CSA overlap straddle the fork.
        prefix, a, b = torch.arange(391).split([129, 131, 131])
        paths = [torch.cat((prefix, tail)) for tail in (a, b)]
        positions = [torch.arange(len(path)) for path in paths]
        plan = shared_prefix.build_shared_prefix_plan(
            paths, positions, [129, 129], routes=None, media=None, cp_size=4
        )
        params = shared_prefix_cp.build_shared_prefix_params(
            plan, pg.cp.rank(), ratios=cfg.csa_compress_ratios, window_size=4, device="cuda"
        )
        start = pg.cp.rank() * plan.local_rows
        tokens = plan.pack(torch.cat(paths))[start : start + plan.local_rows]
        logits = model(tokens[None].cuda(), params.positions[None], None, packed_seq_params=params)
        expected = reference(torch.stack(paths).cuda(), torch.stack(positions).cuda(), None)
        expected = expected.flatten(0, 1)
        grad = torch.randn_like(expected)
        dist.broadcast(grad, src=dist.get_global_rank(pg.cp, 0), group=pg.cp)
        expected.backward(grad)

        slots = torch.cat(paths).cuda() - start
        owned = (slots >= 0) & (slots < plan.local_rows)
        actual = logits[0].index_select(0, slots[owned])
        actual.backward(grad[owned])
        _assert_match(actual, expected[owned])
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            dist.all_reduce(param.grad, group=pg.cp)
            _assert_match(param.grad, reference.get_parameter(name).grad)

        # Both compressor ratios have active AdamW moments after the long batch.
        # Each short path has three tokens, even though the physical pack has four.
        compressors = {n: p for n, p in model.named_parameters() if ".compressor." in n}
        assert compressors
        optimizer = torch.optim.AdamW(compressors.values(), lr=0.01)
        optimizer.step()
        before = {name: p.detach().clone() for name, p in compressors.items()}
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        paths = [torch.tensor([0, 1, 2]), torch.tensor([0, 1, 3])]
        positions = [torch.arange(3), torch.arange(3)]
        short = shared_prefix.build_shared_prefix_plan(
            paths, positions, [2, 2], routes=None, media=None, cp_size=4
        )
        params = shared_prefix_cp.build_shared_prefix_params(
            short, pg.cp.rank(), ratios=cfg.csa_compress_ratios, window_size=4, device="cuda"
        )
        local = short.pack(torch.cat(paths))[pg.cp.rank()].reshape(1, 1).cuda()
        actual = model(local, params.positions[None], None, packed_seq_params=params)
        expected = reference(torch.stack(paths).cuda(), torch.stack(positions).cuda(), None)
        actual.sum().backward()
        expected.sum().backward()
        optimizer.step()
        for name, param in compressors.items():
            assert reference.get_parameter(name).grad is None
            assert param.grad is None, name
            assert optimizer.state[param]["step"].item() == 1
            assert torch.equal(param, before[name])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_local_dsv4_checks_effective_compression_ratio():
    """A per-layer override takes precedence over the global ratios."""
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention_module_specs import (
        get_dsv4_hybrid_module_spec_for_backend,
    )
    from megatron.core.transformer.spec_utils import build_module

    config = _make_config(
        num_layers=1, csa_compress_ratios=[0], transformer_impl="local", apply_rope_fusion=False
    )
    spec = get_dsv4_hybrid_module_spec_for_backend(config, LocalSpecProvider())
    groups = ProcessGroupCollection(tp=_CP1(), cp=_CP1())
    with pytest.raises(ValueError, match="dense unfused attention"):
        build_module(spec, config=config, layer_number=1, pg_collection=groups, compress_ratio=4)
