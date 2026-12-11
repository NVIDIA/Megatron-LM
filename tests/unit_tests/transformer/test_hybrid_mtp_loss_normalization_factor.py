# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for per-microbatch MTP auxiliary-loss normalization factor (#10434)."""

import copy
import os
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


def _reference_mtp_gradients(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    num_layers: int,
    scaling_factor: float,
    per_token: bool,
    normalize_by_main_tokens: bool,
    factor: float,
    derive_labels: bool = False,
    packed_seq_params: PackedSeqParams | None = None,
    mtp_input_mask: torch.Tensor | None = None,
    finalizer_divisor: float | None = None,
):
    """Independent analytical gradient reference for a full (unpartitioned) logical microbatch."""
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    cur_labels = labels.clone()
    cur_mask = loss_mask.clone()
    cur_input_mask = mtp_input_mask.clone().bool() if mtp_input_mask is not None else None
    if derive_labels:
        cur_labels, _ = mtp.roll_tensor(
            cur_labels, shifts=-1, dims=-1, packed_seq_params=packed_seq_params, return_sum=False
        )
        cur_mask, _ = mtp.roll_tensor(
            cur_mask, shifts=-1, dims=-1, packed_seq_params=packed_seq_params, return_sum=False
        )

    orig_tokens = cur_mask.sum()
    cum_input_mask = None
    total_loss = h_ref.new_zeros(())
    base_scale = (scaling_factor / num_layers) * factor

    for depth in range(num_layers):
        cur_labels, _ = mtp.roll_tensor(
            cur_labels, shifts=-1, dims=-1, packed_seq_params=packed_seq_params, return_sum=False
        )
        cur_mask, _ = mtp.roll_tensor(
            cur_mask, shifts=-1, dims=-1, packed_seq_params=packed_seq_params, return_sum=False
        )
        layer_mask = cur_mask
        if cur_input_mask is not None:
            rolled_in, _ = mtp.roll_tensor(
                cur_input_mask.to(dtype=cur_mask.dtype),
                shifts=-1,
                dims=-1,
                packed_seq_params=packed_seq_params,
                return_sum=False,
            )
            cur_input_mask = rolled_in.bool()
            cum_input_mask = (
                cur_input_mask if cum_input_mask is None else (cum_input_mask & cur_input_mask)
            )
            layer_mask = cur_mask * cum_input_mask

        logits = F.linear(h_ref[depth + 1], w_ref)
        ce = (
            F.cross_entropy(logits.permute(1, 2, 0), cur_labels, reduction="none") * layer_mask
        ).sum()
        denom = layer_mask.sum().clamp(min=1)
        if per_token and normalize_by_main_tokens:
            scaled = base_scale * ce
        elif per_token:
            scaled = base_scale * ce * (orig_tokens / denom)
        else:
            scaled = base_scale * ce / denom
        total_loss = total_loss + scaled

    total_loss.backward()
    divisor = finalizer_divisor if finalizer_divisor is not None else 1.0
    h_grad = h_ref.grad[1:] if h_ref.grad is not None else torch.zeros_like(h_ref[1:])
    w_grad = w_ref.grad if w_ref.grad is not None else torch.zeros_like(w_ref)
    return h_grad / divisor, w_grad / divisor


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

    accum_ref_w = torch.zeros_like(weight)
    h_actual_grads = []
    h_ref_grads = []

    for mb_idx, (mask_vals, factor) in enumerate(mb_specs):
        gen = torch.Generator(device=device).manual_seed(100 + mb_idx)
        hidden = torch.randn(
            num_layers + 1, 12, 1, 6, device=device, dtype=torch.float64, generator=gen
        ).requires_grad_(True)
        labels = torch.randint(0, 11, (1, 12), device=device, generator=gen)
        loss_mask = torch.tensor([mask_vals], device=device, dtype=torch.float64)
        # Main LM objective on position 0..11 must remain invariant to MTP factor.
        main_target = torch.randn(12, 1, 6, device=device, dtype=torch.float64, generator=gen)

        MTPLossAutoScaler.set_loss_scale(torch.ones((), device=device, dtype=torch.float64))
        out = process_mtp_loss(
            hidden_states=hidden.reshape(-1, 1, 6),
            labels=labels,
            loss_mask=loss_mask,
            output_layer=lambda x, **kw: (F.linear(x, weight), None),
            output_weight=None,
            is_training=False,
            compute_language_model_loss=lambda t, v: F.cross_entropy(
                v.permute(1, 2, 0), t, reduction="none"
            ),
            config=cfg,
            mtp_loss_normalization_factor=factor,
        )
        main_loss = (out * main_target).sum()
        main_loss.backward()

        # Main hidden slice gradient must equal main_target exactly (unchanged by MTP factor).
        torch.testing.assert_close(hidden.grad[0], main_target, atol=1e-12, rtol=1e-12)
        h_actual_grads.append(hidden.grad[1:] / total_routed_tokens)

        ref_h, ref_w = _reference_mtp_gradients(
            hidden,
            weight,
            labels,
            loss_mask,
            num_layers=num_layers,
            scaling_factor=scaling_factor,
            per_token=True,
            normalize_by_main_tokens=normalize_by_main_tokens,
            factor=factor,
            finalizer_divisor=total_routed_tokens,
        )
        h_ref_grads.append(ref_h)
        accum_ref_w = accum_ref_w + ref_w

    actual_finalized_w = weight.grad / total_routed_tokens
    torch.testing.assert_close(actual_finalized_w, accum_ref_w, atol=1e-11, rtol=1e-9)
    for actual_h, ref_h in zip(h_actual_grads, h_ref_grads):
        torch.testing.assert_close(actual_h, ref_h, atol=1e-11, rtol=1e-9)
    # Empty microbatch (MB2) must produce exact zero MTP hidden gradients.
    assert torch.count_nonzero(h_actual_grads[2]) == 0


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


@pytest.fixture(scope="module")
def _cp_groups():
    """Create CP1/2/4 process groups on distributed GPU runs."""
    if int(os.environ.get("WORLD_SIZE", "1")) < 4:
        pytest.skip("Distributed CP1/2/4 MTP factor parity requires at least 4 ranks")
    if not torch.distributed.is_initialized():
        Utils.initialize_distributed()
    world_size = torch.distributed.get_world_size()
    assert world_size % 4 == 0
    rank = torch.distributed.get_rank()
    local_groups = {}
    for cp_size in (1, 2, 4):
        for first_rank in range(0, world_size, cp_size):
            ranks = list(range(first_rank, first_rank + cp_size))
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                local_groups[cp_size] = group
    try:
        yield local_groups
    finally:
        torch.cuda.synchronize()
        torch.distributed.barrier()
        for group in reversed(list(local_groups.values())):
            torch.distributed.destroy_process_group(group)


def _cp_indices(cp_size: int, cp_rank: int, layout: str, boundaries: list[int], device):
    if layout == "contiguous":
        chunk = 16 // cp_size
        return torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk, device=device)
    indices = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunk = (end - start) // (2 * cp_size)
        indices.extend(range(start + cp_rank * chunk, start + (cp_rank + 1) * chunk))
        indices.extend(
            range(
                start + (2 * cp_size - cp_rank - 1) * chunk, start + (2 * cp_size - cp_rank) * chunk
            )
        )
    return torch.tensor(indices, device=device)


@pytest.mark.parametrize("layout", ["zigzag", "contiguous"])
@pytest.mark.parametrize("runtime_cp", [False, True])
@pytest.mark.parametrize("early_backward", [False, True])
@pytest.mark.parametrize("normalize_by_main_tokens", [False, True])
@pytest.mark.parametrize(
    ("mask_case", "factor"),
    [
        pytest.param("unequal_routed_response", 4.0, id="unequal-4x"),
        pytest.param("empty_local_rank", 2.0, id="empty-local-cp-rank"),
        pytest.param("all_zero_empty_mb", 0.0, id="empty-mb-zero-factor"),
    ],
)
def test_distributed_static_and_runtime_cp_factor_matches_reference(
    _cp_groups, layout, runtime_cp, early_backward, normalize_by_main_tokens, mask_case, factor
):
    """Static and runtime CP2/CP4 with early/deferred backward match unpartitioned reference."""
    device = torch.device("cuda", torch.cuda.current_device())
    boundaries = [0, 8, 16]
    num_layers = 2
    scaling_factor = 0.3
    routed_divisor = 16.0

    gen = torch.Generator(device=device).manual_seed(9001)
    hidden_full = torch.randn(
        num_layers + 1, 16, 1, 4, device=device, dtype=torch.float64, generator=gen
    )
    weight_full = torch.randn(7, 4, device=device, dtype=torch.float64, generator=gen)
    labels_full = torch.randint(0, 7, (1, 16), device=device, generator=gen)

    if mask_case == "unequal_routed_response":
        # 16 routed tokens, 4 response tokens -> factor = 16 / 4 = 4.0
        mask_full = torch.tensor(
            [[0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]], device=device, dtype=torch.float64
        )
    elif mask_case == "empty_local_rank":
        # Under CP2/CP4, rank 0 has 0 local main response tokens while peers own valid tokens
        # and rolling transfers targets across the CP boundary.
        mask_full = torch.tensor(
            [[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]], device=device, dtype=torch.float64
        )
    else:
        mask_full = torch.zeros(1, 16, device=device, dtype=torch.float64)

    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32, device=device)
    ref_packed = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens
    )
    ref_h_grad, ref_w_grad = _reference_mtp_gradients(
        hidden_full,
        weight_full,
        labels_full,
        mask_full,
        num_layers=num_layers,
        scaling_factor=scaling_factor,
        per_token=True,
        normalize_by_main_tokens=normalize_by_main_tokens,
        factor=factor,
        packed_seq_params=ref_packed,
        finalizer_divisor=routed_divisor,
    )

    for cp_size in (2, 4):
        cp_group = _cp_groups[cp_size]
        cp_rank = cp_group.rank()
        indices = _cp_indices(cp_size, cp_rank, layout, boundaries, device)

        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            local_cp_size=cp_size if runtime_cp else None,
            cp_group=cp_group if runtime_cp else None,
        )
        cfg = _make_simple_config(
            num_layers=num_layers,
            scaling_factor=scaling_factor,
            per_token=True,
            normalize_by_main_tokens=normalize_by_main_tokens,
            early_backward=early_backward,
            layout=layout,
        )
        local_hidden = hidden_full[:, indices].clone().requires_grad_(True)
        local_weight = weight_full.clone().requires_grad_(True)
        MTPLossAutoScaler.set_loss_scale(torch.ones((), device=device, dtype=torch.float64))

        # Alternate between Python float (CP2) and CUDA scalar tensor (CP4) to cover both paths.
        factor_arg = (
            torch.tensor(factor, device=device, dtype=torch.float64) if cp_size == 4 else factor
        )
        out = process_mtp_loss(
            hidden_states=local_hidden.reshape(-1, 1, 4),
            labels=labels_full[:, indices],
            loss_mask=mask_full[:, indices],
            output_layer=lambda x, **kw: (F.linear(x, local_weight), None),
            output_weight=None,
            is_training=False,
            compute_language_model_loss=lambda t, v: F.cross_entropy(
                v.permute(1, 2, 0), t, reduction="none"
            ),
            config=cfg,
            cp_group=_cp_groups[1] if runtime_cp else cp_group,
            packed_seq_params=params,
            mtp_loss_normalization_factor=factor_arg,
        )
        (out.sum() * 0.0).backward()

        torch.distributed.all_reduce(local_weight.grad, group=cp_group)
        actual_w_grad = local_weight.grad / routed_divisor
        reconstructed_h = torch.zeros_like(ref_h_grad)
        reconstructed_h[:, indices] = local_hidden.grad[1:]
        torch.distributed.all_reduce(reconstructed_h, group=cp_group)
        actual_h_grad = reconstructed_h / routed_divisor

        assert torch.isfinite(actual_w_grad).all()
        assert torch.isfinite(actual_h_grad).all()
        torch.testing.assert_close(actual_w_grad, ref_w_grad, atol=1e-11, rtol=1e-9)
        torch.testing.assert_close(actual_h_grad, ref_h_grad, atol=1e-11, rtol=1e-9)
        if mask_case == "all_zero_empty_mb":
            assert torch.count_nonzero(actual_w_grad) == 0
            assert torch.count_nonzero(actual_h_grad) == 0


@pytest.mark.parametrize("early_backward", [False, True])
def test_hybrid_model_pp_cp_accepts_and_scales_mtp_factor(early_backward):
    """Real HybridModel across PP=2 x CP=2: stage 0 accepts factor, stage 1 scales MTP grads."""
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 4:
        pytest.skip("PP=2 x CP=2 HybridModel test requires at least 4 CUDA ranks")

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=2, context_parallel_size=2
    )
    try:
        model_parallel_cuda_manual_seed(321)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = torch.distributed.get_rank(pg_collection.pp)
        cp_rank = torch.distributed.get_rank(pg_collection.cp)
        is_first = pp_rank == 0
        is_last = pp_rank == 1

        cfg = TransformerConfig(
            num_layers=4,
            hidden_size=32,
            ffn_hidden_size=64,
            num_attention_heads=4,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            mtp_num_layers=1,
            mtp_loss_scaling_factor=0.3,
            mtp_loss_early_backward=early_backward,
            calculate_per_token_loss=True,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=64,
            max_sequence_length=16,
            hybrid_layer_pattern="*-|*-/*",
            pre_process=is_first,
            post_process=is_last,
            pg_collection=pg_collection,
        ).cuda()
        model.train()

        seq_len_local = 8
        mbs = 2
        input_ids = (
            (torch.arange(seq_len_local, device="cuda") + cp_rank * seq_len_local)
            .unsqueeze(0)
            .repeat(mbs, 1)
        )
        position_ids = (
            (torch.arange(seq_len_local, device="cuda") + cp_rank * seq_len_local)
            .unsqueeze(0)
            .repeat(mbs, 1)
        )
        attention_mask = None
        labels = (input_ids + 1) % 64
        # Only CP rank 1 owns non-zero main response tokens; CP rank 0 has empty local loss_mask.
        loss_mask = (
            torch.ones((mbs, seq_len_local), dtype=torch.float32, device="cuda")
            if cp_rank == 1
            else torch.zeros((mbs, seq_len_local), dtype=torch.float32, device="cuda")
        )

        def _run_stage(factor):
            model.zero_grad(set_to_none=True)
            MTPLossAutoScaler.set_loss_scale(torch.ones((), device="cuda"))
            if not is_first:
                # Deterministic stage-0 activation passed via set_input_tensor.
                gen = torch.Generator(device="cuda").manual_seed(777 + cp_rank)
                stage_in = torch.randn(
                    seq_len_local,
                    mbs,
                    cfg.hidden_size,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                ).requires_grad_(True)
                model.set_input_tensor(stage_in)
            out = model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels if is_last else None,
                loss_mask=loss_mask,
                mtp_loss_normalization_factor=factor,
            )
            if is_last:
                # Zero main-loss weight isolates MTP gradients on stage 1.
                (out.sum() * 0.0).backward()
                mtp_grads = {
                    name: p.grad.detach().float().clone()
                    for name, p in model.mtp.named_parameters()
                    if p.grad is not None
                }
                return out.detach().float().clone(), mtp_grads
            return out.detach().float().clone(), {}

        out_1, grads_1 = _run_stage(1.0)
        out_3, grads_3 = _run_stage(3.0)
        out_0, grads_0 = _run_stage(0.0)

        torch.testing.assert_close(out_3, out_1, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_0, out_1, atol=0.0, rtol=0.0)
        if is_last:
            assert grads_1 and grads_1.keys() == grads_3.keys() == grads_0.keys()
            for name, grad_1 in grads_1.items():
                # Reduce across CP to verify CP-aggregated gradients scale by exact 3.0x.
                g1 = grad_1.clone()
                g3 = grads_3[name].clone()
                g0 = grads_0[name].clone()
                torch.distributed.all_reduce(g1, group=pg_collection.cp)
                torch.distributed.all_reduce(g3, group=pg_collection.cp)
                torch.distributed.all_reduce(g0, group=pg_collection.cp)
                torch.testing.assert_close(g3, g1 * 3.0, atol=2e-2, rtol=2e-2)
                assert torch.count_nonzero(g0) == 0
    finally:
        Utils.destroy_model_parallel()
