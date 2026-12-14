# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for per-microbatch MTP auxiliary-loss normalization factor (#10434)."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import multi_token_prediction as mtp
from megatron.core.transformer.multi_token_prediction import (
    MTPLossAutoScaler,
    MultiTokenPredictionBlock,
    process_mtp_loss,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(autouse=True)
def _restore_mtp_loss_scale(monkeypatch):
    """Do not leak MTPLossAutoScaler class state across tests."""
    monkeypatch.setattr(MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


def _make_simple_config(
    *,
    num_layers: int = 2,
    scaling_factor: float = 0.3,
    per_token: bool = True,
    normalize_by_main_tokens: bool = False,
    early_backward: bool = False,
    layout: str = "zigzag",
):
    return SimpleNamespace(
        mtp_num_layers=num_layers,
        mtp_loss_scaling_factor=scaling_factor,
        mtp_detach_heads=False,
        calculate_per_token_loss=per_token,
        mtp_normalize_loss_by_main_tokens=normalize_by_main_tokens,
        cross_entropy_loss_fusion=False,
        attention_cp_layout=layout,
        mtp_loss_early_backward=early_backward,
        context_parallel_size=1,
    )


def test_mtp_loss_normalization_factor_validation():
    """Invalid factor types or host values fail fast without mutating state."""
    hidden = torch.randn(2, 4, 1, 4, requires_grad=True)
    labels = torch.zeros(1, 4, dtype=torch.long)
    cfg = _make_simple_config(num_layers=1)

    def _call(factor):
        return process_mtp_loss(
            hidden_states=hidden.reshape(-1, 1, 4),
            labels=labels,
            loss_mask=torch.ones(1, 4),
            output_layer=lambda x, **kw: (x, None),
            output_weight=None,
            is_training=False,
            compute_language_model_loss=lambda t, v: v.mean(dim=-1).transpose(0, 1),
            config=cfg,
            mtp_loss_normalization_factor=factor,
        )

    for bad_type in (True, False, "2.0", [1.0], torch.tensor(True), torch.tensor(1.0 + 2.0j)):
        with pytest.raises(TypeError):
            _call(bad_type)

    for bad_val in (
        -0.1,
        -3,
        float("nan"),
        float("inf"),
        float("-inf"),
        torch.tensor(-1.0),
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor([1.0, 2.0]),
        torch.empty(0),
    ):
        with pytest.raises(ValueError):
            _call(bad_val)


@pytest.mark.parametrize(
    ("per_token", "normalize_by_main_tokens"),
    [
        pytest.param(False, False, id="legacy-dp-cp-avg"),
        pytest.param(True, False, id="per-token-default"),
        pytest.param(True, True, id="per-token-main-tokens"),
    ],
)
@pytest.mark.parametrize("early_backward", [False, True])
def test_process_mtp_loss_default_is_bit_exact_and_keeps_metrics_unscaled(
    monkeypatch, per_token, normalize_by_main_tokens, early_backward
):
    """Default, explicit 1.0, and None are bit-exact; non-unit factor leaves logged metrics raw."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    hidden_base = torch.randn(3, 12, 1, 6, device=device, dtype=torch.float64)
    weight_base = torch.randn(9, 6, device=device, dtype=torch.float64)
    labels = torch.randint(0, 9, (1, 12), device=device)
    loss_mask = torch.tensor([[0] * 8 + [1] * 4], device=device, dtype=torch.float64)
    cfg = _make_simple_config(
        num_layers=2,
        per_token=per_token,
        normalize_by_main_tokens=normalize_by_main_tokens,
        early_backward=early_backward,
    )
    cfg_snapshot = copy.deepcopy(cfg)
    logged_runs = []

    def _run(factor_kwarg):
        logged = []
        monkeypatch.setattr(
            mtp.MTPLossLoggingHelper,
            "save_metrics_to_tracker",
            lambda loss_val, correct, total, layer_idx, num_layers, **kw: logged.append(
                (
                    layer_idx,
                    loss_val.detach().clone(),
                    correct.detach().clone(),
                    total.detach().clone(),
                    kw["num_tokens"].detach().clone() if kw["num_tokens"] is not None else None,
                )
            ),
        )
        h = hidden_base.clone().requires_grad_(True)
        w = weight_base.clone().requires_grad_(True)
        MTPLossAutoScaler.set_loss_scale(torch.ones((), device=device, dtype=torch.float64))
        extra = {} if factor_kwarg == "OMIT" else {"mtp_loss_normalization_factor": factor_kwarg}
        out = process_mtp_loss(
            hidden_states=h.reshape(-1, 1, 6),
            labels=labels,
            loss_mask=loss_mask,
            output_layer=lambda x, **kw: (F.linear(x, w), None),
            output_weight=None,
            is_training=True,
            compute_language_model_loss=lambda t, v: F.cross_entropy(
                v.permute(1, 2, 0), t, reduction="none"
            ),
            config=cfg,
            metric_avg_group=object(),
            **extra,
        )
        (out.sum() * 0).backward()
        logged_runs.append(logged)
        return out.detach(), h.grad.detach(), w.grad.detach()

    out_omit, h_omit, w_omit = _run("OMIT")
    out_one, h_one, w_one = _run(1.0)
    out_none, h_none, w_none = _run(None)
    assert torch.equal(out_omit, out_one) and torch.equal(out_omit, out_none)
    assert torch.equal(h_omit, h_one) and torch.equal(h_omit, h_none)
    assert torch.equal(w_omit, w_one) and torch.equal(w_omit, w_none)

    # Non-unit factor scales gradients by 3.0 without changing main output, config, or raw metrics.
    factor_tensor = torch.tensor(3.0, device=device, dtype=torch.float32, requires_grad=True)
    out_scaled, h_scaled, w_scaled = _run(factor_tensor)
    assert factor_tensor.grad is None
    assert cfg.__dict__ == cfg_snapshot.__dict__
    assert torch.equal(out_scaled, out_omit)
    torch.testing.assert_close(h_scaled, h_omit * 3.0, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(w_scaled, w_omit * 3.0, atol=1e-11, rtol=1e-9)

    for base_entry, scaled_entry in zip(logged_runs[0], logged_runs[-1]):
        assert base_entry[0] == scaled_entry[0]
        torch.testing.assert_close(scaled_entry[1], base_entry[1], atol=0.0, rtol=0.0)
        assert torch.equal(scaled_entry[2], base_entry[2])
        assert torch.equal(scaled_entry[3], base_entry[3])
        if base_entry[4] is None:
            assert scaled_entry[4] is None
        else:
            assert torch.equal(scaled_entry[4], base_entry[4])


@pytest.mark.parametrize("early_backward", [False, True])
@pytest.mark.parametrize("normalize_by_main_tokens", [False, True])
def test_multi_microbatch_unequal_routed_response_and_empty_microbatch_reference(
    early_backward, normalize_by_main_tokens
):
    """Compare multi-microbatch accumulation (with unequal counts and an empty MB) to reference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(29)
    num_layers = 2
    scaling_factor = 0.3
    cfg = _make_simple_config(
        num_layers=num_layers,
        scaling_factor=scaling_factor,
        per_token=True,
        normalize_by_main_tokens=normalize_by_main_tokens,
        early_backward=early_backward,
    )
    weight = torch.nn.Parameter(torch.randn(11, 6, device=device, dtype=torch.float64))

    # Three packed rollout microbatches:
    # MB0: 12 routed tokens, 4 response tokens -> factor = 12 / 4 = 3.0
    # MB1: 12 routed tokens, 6 response tokens -> factor = 12 / 6 = 2.0
    # MB2: 12 routed tokens, 0 response tokens (empty) -> factor = 0.0
    mb_specs = [([0] * 8 + [1] * 4, 3.0), ([0] * 6 + [1] * 6, 2.0), ([0] * 12, 0.0)]
    total_routed_tokens = 36.0

    # Also verify an explicit non-zero factor on an all-masked microbatch produces finite 0 grad.
    all_zero_h = torch.randn(num_layers + 1, 12, 1, 6, device=device, dtype=torch.float64)
    all_zero_h.requires_grad_(True)
    w_zero = weight.detach().clone().requires_grad_(True)
    MTPLossAutoScaler.set_loss_scale(torch.ones((), device=device, dtype=torch.float64))
    out_empty = process_mtp_loss(
        hidden_states=all_zero_h.reshape(-1, 1, 6),
        labels=torch.randint(0, 11, (1, 12), device=device),
        loss_mask=torch.zeros(1, 12, device=device, dtype=torch.float64),
        output_layer=lambda x, **kw: (F.linear(x, w_zero), None),
        output_weight=None,
        is_training=False,
        compute_language_model_loss=lambda t, v: F.cross_entropy(
            v.permute(1, 2, 0), t, reduction="none"
        ),
        config=cfg,
        mtp_loss_normalization_factor=3.0,
    )
    (out_empty.sum() * 0).backward()
    assert torch.isfinite(all_zero_h.grad).all() and torch.count_nonzero(all_zero_h.grad) == 0
    assert torch.isfinite(w_zero.grad).all() and torch.count_nonzero(w_zero.grad) == 0

    def backward(hidden, head, labels, mask, main_target, factor):
        MTPLossAutoScaler.set_loss_scale(torch.ones((), device=device, dtype=torch.float64))
        out = process_mtp_loss(
            hidden_states=hidden.reshape(-1, 1, 6),
            labels=labels,
            loss_mask=mask,
            output_layer=lambda x, **kw: (F.linear(x, head), None),
            output_weight=None,
            is_training=False,
            compute_language_model_loss=lambda t, v: F.cross_entropy(
                v.permute(1, 2, 0), t, reduction="none"
            ),
            config=cfg,
            mtp_loss_normalization_factor=factor,
        )
        (out * main_target).sum().backward()
        torch.testing.assert_close(hidden.grad[0], main_target, atol=0, rtol=0)
        return hidden.grad[1:]

    # Accumulate the scaled microbatches on a shared head. For comparison, scale
    # each independent unit-factor gradient only after backward has finished.
    expected_weight_grad = torch.zeros_like(weight)
    for mask_vals, factor in mb_specs:
        hidden = torch.randn(num_layers + 1, 12, 1, 6, device=device, dtype=torch.float64)
        labels = torch.randint(0, 11, (1, 12), device=device)
        mask = torch.tensor([mask_vals], device=device, dtype=torch.float64)
        main_target = torch.randn_like(hidden[0])
        unit_weight = weight.detach().clone().requires_grad_(True)
        unit_grad = backward(
            hidden.clone().requires_grad_(True), unit_weight, labels, mask, main_target, 1.0
        )
        actual_grad = backward(
            hidden.requires_grad_(True), weight, labels, mask, main_target, factor
        )
        torch.testing.assert_close(actual_grad, unit_grad * factor, atol=1e-11, rtol=1e-9)
        expected_weight_grad.add_(unit_weight.grad, alpha=factor)
        if factor == 0.0:
            assert torch.count_nonzero(actual_grad) == 0

    torch.testing.assert_close(
        weight.grad / total_routed_tokens,
        expected_weight_grad / total_routed_tokens,
        atol=1e-11,
        rtol=1e-9,
    )


def test_hybrid_model_forward_forwards_factor_and_preserves_scoring_and_metadata(monkeypatch):
    """HybridModel.forward threads factor across standard/RL/output_processor/cp_batch paths."""
    if not torch.cuda.is_available():
        pytest.skip("HybridModel forward test requires CUDA")

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=2,
            hidden_size=32,
            ffn_hidden_size=64,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            mtp_num_layers=1,
            mtp_loss_scaling_factor=0.3,
            calculate_per_token_loss=True,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=64,
            max_sequence_length=16,
            hybrid_layer_pattern="*-/*",
            pg_collection=pg_collection,
        ).cuda()
        model.train()

        seq_len = 8
        mbs = 2
        input_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).repeat(mbs, 1)
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).repeat(mbs, 1)
        attention_mask = torch.ones((mbs, 1, seq_len, seq_len), dtype=torch.bool, device="cuda")
        labels = (input_ids + 1) % 64
        loss_mask = torch.tensor(
            [[0, 0, 0, 0, 1, 1, 1, 1]] * mbs, dtype=torch.float32, device="cuda"
        )

        # 1. compute_mtp_loss=False scoring path skips MTP completely even when factor is supplied.
        def _fail_if_called(**kwargs):
            raise AssertionError("process_mtp_loss must not be called when compute_mtp_loss=False")

        with monkeypatch.context() as mp:
            mp.setattr("megatron.core.models.hybrid.hybrid_model.process_mtp_loss", _fail_if_called)
            logits_default = model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                compute_mtp_loss=False,
            )
            logits_with_factor = model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                compute_mtp_loss=False,
                mtp_loss_normalization_factor=3.0,
            )
            torch.testing.assert_close(logits_with_factor, logits_default, atol=0.0, rtol=0.0)

        # 2. output_processor + RL (labels=None) packed THD path: main logits unchanged,
        # MTP gradients scale by 3.0x, and config / PackedSeqParams remain unmutated.
        cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        packed_cu_q_before = packed.cu_seqlens_q.clone()
        packed_keys_before = set(packed.__dict__.keys())
        orig_cfg_scale = model.config.mtp_loss_scaling_factor
        thd_input_ids = torch.arange(seq_len, device="cuda").unsqueeze(0)
        thd_position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device="cuda")
        thd_loss_mask = torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1]], dtype=torch.float32, device="cuda")

        def _output_processor(**kwargs):
            logits, _ = kwargs["output_layer"](
                kwargs["hidden_states"],
                weight=kwargs["output_weight"],
                runtime_gather_output=kwargs["runtime_gather_output"],
            )
            return logits.transpose(0, 1).contiguous()

        def _run_rl_step(factor):
            model.zero_grad(set_to_none=True)
            MTPLossAutoScaler.set_loss_scale(torch.ones((), device="cuda"))
            logits = model(
                input_ids=thd_input_ids,
                position_ids=thd_position_ids,
                attention_mask=None,
                labels=None,
                loss_mask=thd_loss_mask,
                packed_seq_params=packed,
                mtp_loss_normalization_factor=factor,
                output_processor=_output_processor,
            )
            # Zero-weight main loss isolates the MTP gradient cleanly.
            (logits.sum() * 0.0).backward()
            mtp_grads = {
                name: p.grad.detach().float().clone()
                for name, p in model.mtp.named_parameters()
                if p.grad is not None
            }
            return logits.detach().float().clone(), mtp_grads

        logits_1, mtp_grads_1 = _run_rl_step(1.0)
        logits_3, mtp_grads_3 = _run_rl_step(3.0)
        logits_0, mtp_grads_0 = _run_rl_step(0.0)

        assert model.config.mtp_loss_scaling_factor == orig_cfg_scale
        assert set(packed.__dict__.keys()) == packed_keys_before
        assert torch.equal(packed.cu_seqlens_q, packed_cu_q_before)
        torch.testing.assert_close(logits_3, logits_1, atol=0.0, rtol=0.0)
        torch.testing.assert_close(logits_0, logits_1, atol=0.0, rtol=0.0)
        assert mtp_grads_1 and mtp_grads_1.keys() == mtp_grads_3.keys() == mtp_grads_0.keys()
        for name, grad_1 in mtp_grads_1.items():
            torch.testing.assert_close(mtp_grads_3[name], grad_1 * 3.0, atol=2e-2, rtol=2e-2)
            assert torch.count_nonzero(mtp_grads_0[name]) == 0

        # 3. Real main LM loss path: main LM loss value is identical across factors.
        model.zero_grad(set_to_none=True)
        lm_loss_1 = model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            mtp_loss_normalization_factor=1.0,
        )
        model.zero_grad(set_to_none=True)
        lm_loss_3 = model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            mtp_loss_normalization_factor=3.0,
        )
        torch.testing.assert_close(lm_loss_3, lm_loss_1, atol=0.0, rtol=0.0)

        # 4. cp_batch layout-conversion path forwards mtp_loss_normalization_factor unchanged.
        captured = {}

        def _spy_process_mtp_loss(**kwargs):
            captured.update(kwargs)
            return kwargs["main_hidden_states"]

        with monkeypatch.context() as mp:
            mp.setattr(
                "megatron.core.models.hybrid.hybrid_model.process_mtp_loss", _spy_process_mtp_loss
            )
            mp.setattr(
                MultiTokenPredictionBlock,
                "prepare_cp_layout",
                lambda self, **kw: SimpleNamespace(**kw),
            )
            cp_batch = ContextParallelBatch(
                boundary_layout="zigzag",
                batches_by_layout={"zigzag": {"tokens": thd_input_ids}},
                packed_seq_params_by_layout={"zigzag": packed},
                thd_plan=None,
            )
            model(
                input_ids=thd_input_ids,
                position_ids=thd_position_ids,
                attention_mask=None,
                labels=(thd_input_ids + 1) % 64,
                loss_mask=thd_loss_mask,
                packed_seq_params=packed,
                cp_batch=cp_batch,
                mtp_loss_normalization_factor=2.5,
            )
        assert captured["mtp_loss_normalization_factor"] == 2.5
    finally:
        Utils.destroy_model_parallel()
