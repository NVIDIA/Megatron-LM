# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Soft-MTP gradient routing in process_mtp_loss.

Expected gradients come from an explicit FP64 objective with fixed NTP teacher targets. The
reference indexes targets itself; it calls neither the production roll nor the router.
"""

import copy
from contextlib import contextmanager
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer import multi_token_prediction as mtp
from megatron.core.transformer.soft_mtp import SoftMTPGradientRouter, validate_soft_mtp_config
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

# These tests patch and call private MTP helpers.
pytestmark = pytest.mark.internal

Reduction = Literal["mean", "per_token", "summed"]
BatchCase = Literal["holes", "fractional", "empty_head"]
Segments = Sequence[Tuple[int, int]]

GRADIENT_SCALE = 2.75  # Stands in for the pipeline's loss scale.
LOGIT_SCALE = 0.8  # Stands in for MuP output scaling.
VOCAB_SIZE = 9


class Batch(NamedTuple):
    """Labels, loss mask and MTP input mask, each [batch, sequence]."""

    labels: Tensor
    loss_mask: Tensor
    input_mask: Tensor


class MTPForward(NamedTuple):
    """process_mtp_loss output and the caller's main next-token loss computed from it."""

    hidden_states: Tensor
    main_loss: Tensor


class TinySequentialMTP(nn.Module):
    """A backbone and D sequential MTP steps that share one output projection."""

    def __init__(self, depth: int, repeated: bool = False, tied: bool = False) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 4)
        self.backbone = nn.Linear(4, 4)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(1 if repeated else depth))
        self.norms = nn.ModuleList(nn.LayerNorm(4) for _ in range(depth + 1))
        self.weight = (
            self.embedding.weight if tied else nn.Parameter(torch.randn(VOCAB_SIZE, 4) / 3)
        )
        self.depth, self.repeated = depth, repeated

    def states(self, tokens: Tensor) -> List[Tensor]:
        """The main hidden states followed by each MTP step's, each [sequence, batch, 4]."""
        hidden = self.backbone(self.embedding(tokens)).tanh()
        states = [self.norms[0](hidden)]
        for step in range(self.depth):
            hidden = self.layers[0 if self.repeated else step](hidden).tanh()
            states.append(self.norms[step + 1](hidden))
        return states

    def project(self, hidden: Tensor, **kwargs: Any) -> Tuple[Tensor, None]:
        """Output layer with the production call signature."""
        return F.linear(hidden, self.weight), None


class ProjectionGradients:
    """An output layer that records each call's weight-gradient contribution separately."""

    def __init__(self, weight: Tensor) -> None:
        self.weight = weight
        self.grads: List[Optional[Tensor]] = []

    def __call__(self, hidden: Tensor, **kwargs: Any) -> Tuple[Tensor, None]:
        # A per-call view of W gets its own gradient, so each call can be compared.
        weight = self.weight.view_as(self.weight)
        weight.register_hook(partial(self._record, len(self.grads)))
        self.grads.append(None)
        return F.linear(hidden, weight), None

    def _record(self, call: int, grad: Tensor) -> None:
        self.grads[call] = grad


class AttachedHeadLosses:
    """Wraps MTPLossAutoScaler.apply and keeps each normalized head loss it attaches."""

    def __init__(self, attach: Callable[[Tensor, Tensor], Tensor]) -> None:
        self.attach = attach
        self.values: List[Tensor] = []

    def __call__(self, hidden_states: Tensor, head_loss: Tensor) -> Tensor:
        self.values.append(head_loss.detach().clone())
        return self.attach(hidden_states, head_loss)


def cross_entropy(labels: Tensor, logits: Tensor) -> Tensor:
    """Per-token cross-entropy: labels [b, s], logits [s, b, v] -> [b, s]."""
    flat = F.cross_entropy(logits.flatten(0, 1), labels.t().flatten(), reduction="none")
    return flat.view(logits.shape[:2]).t()


def linear_loss(labels: Optional[Tensor], logits: Tensor) -> Tensor:
    """A loss whose gradient is one per position, for closed-form checks."""
    return logits.sum(dim=-1).transpose(0, 1)


def identity_projection(hidden: Tensor, **kwargs: Any) -> Tuple[Tensor, None]:
    """Output layer that returns its input as logits."""
    return hidden, None


def scale_logits(logits: Tensor) -> Tensor:
    """Stands in for MuP output scaling."""
    return logits * LOGIT_SCALE


def soft_mtp_config(
    alpha: float,
    reduction: Reduction = "per_token",
    depth: int = 3,
    loss_weight: float = 0.7,
    **fields: Any,
) -> TransformerConfig:
    """A CPU-initialized config for ``depth`` MTP heads with the given loss reduction."""
    return TransformerConfig(
        num_layers=2,
        hidden_size=4,
        num_attention_heads=2,
        use_cpu_initialization=True,
        mtp_num_layers=depth,
        mtp_loss_scaling_factor=loss_weight,
        soft_mtp_weight=alpha,
        calculate_per_token_loss=reduction != "mean",
        mtp_normalize_loss_by_main_tokens=reduction == "summed",
        **fields,
    )


def make_batch(case: BatchCase) -> Batch:
    """Two sequences of 12 random labels with the masks for ``case``."""
    labels = torch.randint(0, VOCAB_SIZE, (2, 12))
    loss_mask = torch.ones(2, 12, dtype=torch.float64)
    input_mask = torch.ones(2, 12, dtype=torch.bool)
    if case in ("holes", "fractional"):
        loss_mask[0, [0, 4, 7]] = 0
        loss_mask[1, 6:] = 0
        input_mask[:, [3, 8]] = False
    if case == "fractional":
        loss_mask[0, [1, 5]] = 0.5
        loss_mask[1, [2, 3]] = 0.25
    elif case == "empty_head":
        # Two NTP targets; deeper MTP heads have no supported position at all.
        loss_mask.zero_()
        loss_mask[:, 1] = 1
    return Batch(labels, loss_mask, input_mask)


def head_loss_weight(config: TransformerConfig, main_tokens: Tensor, head_tokens: Tensor) -> Tensor:
    """c_k from the MTP loss contract; test_head_gradient_closed_form pins its values."""
    base = config.mtp_loss_scaling_factor / config.mtp_num_layers
    if config.mtp_normalize_loss_by_main_tokens:
        return torch.tensor(base, dtype=torch.float64)
    if config.calculate_per_token_loss:
        return base * main_tokens / head_tokens.clamp(min=1)
    return base / head_tokens.clamp(min=1)


def expected_loss(
    states: Sequence[Tensor],
    weight: Tensor,
    batch: Batch,
    config: TransformerConfig,
    segments: Segments,
    logit_scale: float,
    alpha: float,
) -> Tensor:
    """Explicit objective whose gradients are the expected Soft-MTP gradients.

    Representation terms hold W fixed; the output projection receives hard-label CE only.
    ``segments`` lists each document's logical [start, end) positions.
    """
    labels, mask, input_mask = batch
    logits = F.linear(states[0], weight) * logit_scale
    loss = (cross_entropy(labels, logits) * mask).sum()
    if not config.calculate_per_token_loss:
        loss = loss / mask.sum().clamp(min=1)
    for depth, hidden in enumerate(states[1:], 1):
        positions, sources = [], []
        support = torch.zeros_like(mask)
        for start, end in segments:
            for position in range(start, max(start, end - depth)):
                positions.append(position)
                sources.append(position + depth)
                conditioning = input_mask[:, position + 1 : position + depth + 1].all(dim=-1)
                support[:, position] = mask[:, position + depth] * conditioning
        target = torch.zeros_like(labels)
        target[:, positions] = labels[:, sources]
        teacher = torch.zeros_like(logits)
        teacher[positions] = logits.detach()[sources].softmax(dim=-1)
        student = F.linear(hidden, weight.detach()) * logit_scale
        hard = cross_entropy(target, student)
        soft = -(teacher * student.log_softmax(dim=-1)).sum(dim=-1).t()
        projection = cross_entropy(target, F.linear(hidden.detach(), weight) * logit_scale)
        objective = (1 - alpha) * hard + alpha * soft + projection
        coefficient = head_loss_weight(config, mask.sum(), support.sum())
        loss = loss + (objective * support).sum() * coefficient
    return loss


def forward_with_main_loss(
    model: nn.Module,
    states: List[Tensor],
    batch: Batch,
    config: TransformerConfig,
    is_training: bool = True,
    soft_mtp_compatible_loss: bool = True,
) -> MTPForward:
    """Run process_mtp_loss as a caller with a compatible main loss, then that loss."""
    hidden_states = mtp.process_mtp_loss(
        torch.cat(states),
        batch.labels,
        batch.loss_mask,
        model.project,
        None,
        is_training,
        cross_entropy,
        config,
        mtp_input_mask=batch.input_mask,
        metric_avg_group=object(),
        main_hidden_states=states[0],
        scale_logits_fn=scale_logits,
        soft_mtp_compatible_loss=soft_mtp_compatible_loss,
    )
    logits = scale_logits(model.project(hidden_states)[0])
    main_loss = (cross_entropy(batch.labels, logits) * batch.loss_mask).sum()
    if not config.calculate_per_token_loss:
        main_loss = main_loss / batch.loss_mask.sum().clamp(min=1)
    return MTPForward(hidden_states, main_loss)


def assert_gradients_close(model: nn.Module, reference: nn.Module, **kwargs: Any) -> None:
    """Compare parameter gradients by name; ``kwargs`` go to torch.testing.assert_close."""
    for (name, actual), (_, expected) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        torch.testing.assert_close(
            actual.grad, expected.grad, msg=partial("{}: {}".format, name), **kwargs
        )


def use_backward_scale(
    monkeypatch: pytest.MonkeyPatch, scale: float, device: Optional[torch.device] = None
) -> None:
    """Set the pipeline's class-level MTP backward scale for one test."""
    monkeypatch.setattr(
        mtp.MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(scale, device=device)
    )


@pytest.fixture(autouse=True)
def isolated_backward_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the shared MTP backward scale so other test modules cannot leak into these."""
    use_backward_scale(monkeypatch, GRADIENT_SCALE)


@pytest.fixture(autouse=True)
def silent_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip metric logging and acceptance counts, which need process groups."""
    monkeypatch.setattr(
        mtp.MTPLossLoggingHelper, "save_metrics_to_tracker", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(mtp, "_compute_mtp_acceptance_counts", lambda *args, **kwargs: (None, None))


@pytest.mark.parametrize(
    "reduction,data,alpha,repeated,tied",
    [
        pytest.param("mean", "holes", 0.35, False, False, id="mean-holes"),
        pytest.param("mean", "empty_head", 0.35, False, False, id="mean-empty_head"),
        pytest.param("per_token", "fractional", 0.35, False, False, id="per_token-fractional"),
        pytest.param("per_token", "empty_head", 0.35, False, False, id="per_token-empty_head"),
        pytest.param("summed", "fractional", 0.35, False, False, id="summed-fractional"),
        pytest.param("per_token", "holes", 1.0, True, True, id="pure_teacher-repeated-tied"),
    ],
)
def test_gradients_match_stopped_teacher_objective(
    reduction: Reduction, data: BatchCase, alpha: float, repeated: bool, tied: bool
) -> None:
    torch.manual_seed(123)
    model = TinySequentialMTP(3, repeated, tied).double()
    reference = copy.deepcopy(model)
    tokens = torch.randint(0, VOCAB_SIZE, (12, 2))
    batch = make_batch(data)
    config = soft_mtp_config(alpha, reduction)

    forward = forward_with_main_loss(model, model.states(tokens), batch, config)
    (forward.main_loss * GRADIENT_SCALE).backward()
    expected = expected_loss(
        reference.states(tokens), reference.weight, batch, config, [(0, 12)], LOGIT_SCALE, alpha
    )
    (expected * GRADIENT_SCALE).backward()
    assert_gradients_close(model, reference, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize(
    "reduction,head_weight",
    [("mean", 1 / 3), ("per_token", 4 / 3), ("summed", 1.0)],
    ids=["mean", "per_token", "summed"],
)
def test_head_gradient_closed_form(
    reduction: Reduction, head_weight: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identity projection and a linear loss: the head gradient is (1 - α) * c_k.

    Four tokens and one head give N0 = 4 and N1 = 3, so c_1 is 1/3 for mean reduction,
    N0 / N1 = 4/3 per token, and 1 for losses summed over main-loss tokens.
    For the standard MTP loss, see test_process_mtp_loss_main_token_normalization_is_opt_in.
    """
    use_backward_scale(monkeypatch, 1.0)
    alpha = 0.5
    hidden = torch.ones(2 * 4, 1, 1, dtype=torch.float64, requires_grad=True)
    output = mtp.process_mtp_loss(
        hidden,
        torch.zeros(1, 4, dtype=torch.long),
        torch.ones(1, 4, dtype=torch.float64),
        identity_projection,
        None,
        True,
        linear_loss,
        soft_mtp_config(alpha, reduction, depth=1, loss_weight=1.0),
        metric_avg_group=object(),
        soft_mtp_compatible_loss=True,
    )
    main_loss = linear_loss(None, output).sum()
    if reduction == "mean":
        main_loss = main_loss / 4
    main_loss.backward()
    head = torch.tensor([head_weight * (1 - alpha)] * 3 + [0.0], dtype=torch.float64)
    torch.testing.assert_close(hidden.grad[4:, 0, 0], head)
    main_gradient = 0.25 if reduction == "mean" else 1.0
    torch.testing.assert_close(hidden.grad[:4, 0, 0], torch.full((4,), main_gradient).double())


@pytest.mark.parametrize("reduction", ["mean", "per_token"])
def test_pure_teacher_reuses_head_counts_with_bf16_mask(
    reduction: Reduction, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At α = 1 a linear loss leaves the head no gradient, if both sides use one c_k.

    A BF16 mask gives N0 = 857 and N1 = 856, and BF16 rounds N0 to 856. The correction must
    reuse the head's own rounded counts, and mean reduction must undo the caller's exact N0.
    """
    use_backward_scale(monkeypatch, 1.0)
    sequence = 1000
    mask = torch.ones(1, sequence, dtype=torch.bfloat16)
    mask[:, 3::7] = 0
    hidden = torch.ones(2 * sequence, 1, 1, dtype=torch.float64, requires_grad=True)
    output = mtp.process_mtp_loss(
        hidden,
        torch.zeros(1, sequence, dtype=torch.long),
        mask,
        identity_projection,
        None,
        True,
        linear_loss,
        soft_mtp_config(1.0, reduction, depth=1),
        metric_avg_group=object(),
        soft_mtp_compatible_loss=True,
    )
    main_loss = (linear_loss(None, output) * mask.double()).sum()
    if reduction == "mean":
        main_loss = main_loss / 857  # The pipeline divides by the caller's integer token count.
    main_loss.backward()
    torch.testing.assert_close(
        hidden.grad[sequence:, 0, 0], torch.zeros(sequence, dtype=torch.float64), rtol=0, atol=1e-12
    )


class StandardObservables(NamedTuple):
    """What Soft-MTP must leave unchanged, plus the MTP layer gradient it must change."""

    returned_states: Tensor
    head_losses: List[Tensor]
    projection_grads: List[Optional[Tensor]]
    layer_grad: Tensor


def observe_training_step(alpha: float, reduction: Reduction) -> StandardObservables:
    """One training step of the same TinySequentialMTP and batch at the given α."""
    torch.manual_seed(5)
    tokens = torch.randint(0, VOCAB_SIZE, (12, 2))
    batch = make_batch("holes")
    model = TinySequentialMTP(3).double()
    model.project = ProjectionGradients(model.weight)
    head_losses = AttachedHeadLosses(mtp.MTPLossAutoScaler.apply)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mtp.MTPLossAutoScaler, "apply", head_losses)
        forward = forward_with_main_loss(
            model, model.states(tokens), batch, soft_mtp_config(alpha, reduction)
        )
    (forward.main_loss * GRADIENT_SCALE).backward()
    return StandardObservables(
        forward.hidden_states.detach(),
        head_losses.values,
        model.project.grads,
        model.layers[0].weight.grad,
    )


# Summed losses are omitted: their head-loss weight has no count factor that could round.
@pytest.mark.parametrize("reduction", ["mean", "per_token"])
def test_only_head_representation_gradients_change(reduction: Reduction) -> None:
    """Returned states, head losses and each projection call's weight gradient match α = 0
    bit for bit, with a non-power-of-two loss scale and counts so reordered arithmetic shows.
    """
    soft = observe_training_step(0.35, reduction)
    standard = observe_training_step(0.0, reduction)
    assert not torch.equal(soft.layer_grad, standard.layer_grad), "Soft-MTP did not route"
    torch.testing.assert_close(soft.returned_states, standard.returned_states, rtol=0, atol=0)
    torch.testing.assert_close(soft.head_losses, standard.head_losses, rtol=0, atol=0)
    torch.testing.assert_close(soft.projection_grads, standard.projection_grads, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_router_scales_low_precision_gradients_in_fp32(dtype: torch.dtype) -> None:
    """Undo the mean in FP32 and round once, to each head's own dtype.

    BF16 or FP16 gradients, a count of 7 and dyadic coefficients keep every FP32 product
    exact, so the expected values are the exact FP64 products rounded once.
    """
    torch.manual_seed(4)
    main_grad = torch.randn(6, 2, 3).to(dtype)
    coefficients = (0.375, 0.625)
    corrections = torch.tensor(coefficients).view(2, 1, 1).expand(2, 2, 6).contiguous()
    main = torch.zeros(6, 2, 3, dtype=dtype, requires_grad=True)
    heads = [
        torch.zeros(6, 2, 3, dtype=head_dtype, requires_grad=True)
        for head_dtype in (dtype, torch.float32)
    ]
    roll = partial(
        mtp._roll_soft_mtp_gradient, cp_group=None, packed_seq_params=None, cp_layout="zigzag"
    )
    SoftMTPGradientRouter.apply(main, corrections, torch.tensor(7.0), roll, None, *heads).backward(
        main_grad
    )
    torch.testing.assert_close(main.grad, main_grad, rtol=0, atol=0)
    undone_mean = main_grad.double() * 7
    for step, (head, coefficient) in enumerate(zip(heads, coefficients), 1):
        aligned = torch.zeros_like(undone_mean)
        aligned[:-step] = undone_mean[step:]
        expected = (-coefficient * aligned).to(head.dtype)
        torch.testing.assert_close(head.grad, expected, rtol=0, atol=0)


class ReceivedGradients:
    """A tensor hook that keeps each gradient as autograd delivers it, before accumulation."""

    def __init__(self) -> None:
        self.values: List[Tensor] = []

    def __call__(self, grad: Tensor) -> None:
        self.values.append(grad)


def test_router_corrections_own_contiguous_storage() -> None:
    """Each head receives a contiguous correction that owns its storage.

    Accumulation may keep a received gradient as the head's .grad, so a view would pin a
    larger buffer. The hook sees the router's tensor; .grad can be a contiguous copy of it.
    """
    main = torch.zeros(6, 2, 3, requires_grad=True)
    heads = [torch.zeros(6, 2, 3, requires_grad=True) for _ in range(2)]
    received = ReceivedGradients()
    for head in heads:
        head.register_hook(received)
    roll = partial(
        mtp._roll_soft_mtp_gradient, cp_group=None, packed_seq_params=None, cp_layout="zigzag"
    )
    corrections = torch.full((2, 2, 6), 0.5)
    SoftMTPGradientRouter.apply(main, corrections, None, roll, None, *heads).backward(
        torch.ones(6, 2, 3)
    )
    assert len(received.values) == len(heads)
    for grad in received.values:
        assert grad.is_contiguous()
        assert grad.untyped_storage().nbytes() == grad.numel() * grad.element_size()


def test_each_microbatch_keeps_its_own_weight() -> None:
    """Two microbatches with different α; the config changes before either backward."""
    torch.manual_seed(27)
    model = TinySequentialMTP(3, repeated=True).double()
    reference = copy.deepcopy(model)
    config = soft_mtp_config(0.3, "mean")
    losses, expected = [], []
    for alpha in (0.3, 0.7):
        config.soft_mtp_weight = alpha
        tokens = torch.randint(0, VOCAB_SIZE, (12, 2))
        batch = make_batch("holes")
        losses.append(forward_with_main_loss(model, model.states(tokens), batch, config).main_loss)
        expected.append(
            expected_loss(
                reference.states(tokens),
                reference.weight,
                batch,
                config,
                [(0, 12)],
                LOGIT_SCALE,
                alpha,
            )
        )
    config.soft_mtp_weight = 0.9
    for actual, wanted in zip(losses, expected):
        (actual * GRADIENT_SCALE).backward()
        (wanted * GRADIENT_SCALE).backward()
    assert_gradients_close(model, reference, rtol=1e-10, atol=1e-10)


class InactiveForward(NamedTuple):
    """A forward that must not route: α, training mode and grad mode."""

    alpha: float
    is_training: bool
    grad_enabled: bool


@pytest.mark.parametrize(
    "forward",
    [
        pytest.param(InactiveForward(0.0, True, True), id="zero_weight"),
        pytest.param(InactiveForward(1.0, False, True), id="evaluation"),
        pytest.param(InactiveForward(1.0, True, False), id="no_grad"),
    ],
)
def test_inactive_soft_mtp_skips_its_checks(forward: InactiveForward) -> None:
    """A forward without active routing may use settings that active Soft-MTP rejects."""
    torch.manual_seed(2)
    model = TinySequentialMTP(2).double()
    config = soft_mtp_config(forward.alpha, depth=2, freeze_base_model_for_mtp=True)
    with torch.set_grad_enabled(forward.grad_enabled):
        forward_with_main_loss(
            model,
            model.states(torch.randint(0, VOCAB_SIZE, (12, 2))),
            make_batch("holes"),
            config,
            is_training=forward.is_training,
            soft_mtp_compatible_loss=False,
        )


def evaluation_gradients(alpha: float) -> List[Tensor]:
    """Parameter gradients of one evaluation forward and backward at the given α."""
    torch.manual_seed(3)
    model = TinySequentialMTP(2).double()
    tokens = torch.randint(0, VOCAB_SIZE, (12, 2))
    config = soft_mtp_config(alpha, depth=2)
    forward = forward_with_main_loss(
        model, model.states(tokens), make_batch("holes"), config, is_training=False
    )
    forward.main_loss.backward()
    return [parameter.grad for parameter in model.parameters()]


def test_evaluation_does_not_route() -> None:
    torch.testing.assert_close(evaluation_gradients(1.0), evaluation_gradients(0.0), rtol=0, atol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("mtp_loss_early_backward", True, id="early_backward"),
        pytest.param("mtp_detach_heads", True, id="detached_heads"),
        pytest.param("freeze_base_model_for_mtp", True, id="frozen_base"),
        pytest.param("overlap_moe_expert_parallel_comm", True, id="expert_overlap"),
        pytest.param("fp8_output_proj", True, id="fp8_output_projection"),
        pytest.param("cuda_graph_impl", "local", id="cuda_graphs"),
        pytest.param("quant_recipe", object(), id="quantization_recipe"),
        pytest.param("mtp_grad_scale_func", lambda scale: scale, id="separate_mtp_scale"),
        pytest.param("mtp_num_layers", 0, id="no_mtp_layers"),
        pytest.param("mtp_loss_scaling_factor", float("nan"), id="nan_loss_weight"),
        pytest.param("mtp_loss_scaling_factor", float("inf"), id="infinite_loss_weight"),
        pytest.param("mtp_loss_scaling_factor", -0.1, id="negative_loss_weight"),
        pytest.param("mtp_loss_scaling_factor", None, id="missing_loss_weight"),
        pytest.param("mtp_ce_loss_weight", 0.5, id="ce_loss_weight"),
        pytest.param("mtp_kl_loss_weight", 0.5, id="kl_loss_weight"),
    ],
)
def test_validator_rejects_unsupported_settings(field: str, value: object) -> None:
    config = soft_mtp_config(0.35)
    # Set after construction: several of these settings need other options to construct.
    setattr(config, field, value)
    with pytest.raises(ValueError, match=f"soft_mtp_weight > 0 .*{field}"):
        validate_soft_mtp_config(config)


@pytest.mark.parametrize(
    "field,value",
    [("context_parallel_size", 2), ("dynamic_context_parallel", True)],
    ids=["fixed", "dynamic"],
)
def test_validator_requires_one_cp_layout(field: str, value: object) -> None:
    """Compare MTP with the main states' boundary layout, even if linear attention differs."""
    config = soft_mtp_config(0.35, global_cp_layout="contiguous", attention_cp_layout="zigzag")
    validate_soft_mtp_config(config)
    setattr(config, field, value)
    with pytest.raises(ValueError, match="global_cp_layout == attention_cp_layout"):
        validate_soft_mtp_config(config)
    config = soft_mtp_config(
        0.35,
        global_cp_layout="zigzag",
        linear_attention_cp_layout="contiguous",
        attention_cp_layout="zigzag",
    )
    setattr(config, field, value)
    validate_soft_mtp_config(config)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")], ids=["negative", "above_one", "nan"])
def test_config_rejects_weight_outside_unit_interval(weight: float) -> None:
    with pytest.raises(ValueError, match=r"soft_mtp_weight must be in \[0, 1\]"):
        soft_mtp_config(weight)


def test_validator_accepts_default_settings_at_full_weight() -> None:
    validate_soft_mtp_config(soft_mtp_config(1.0))


@pytest.mark.parametrize(
    "reduction,fields,arguments,message",
    [
        pytest.param(
            "per_token",
            {"freeze_base_model_for_mtp": True},
            {},
            "freeze_base_model_for_mtp",
            id="unsupported_setting",
        ),
        pytest.param(
            "per_token",
            {},
            {"soft_mtp_compatible_loss": False},
            "soft_mtp_compatible_loss=True",
            id="unconfirmed_main_loss",
        ),
        pytest.param("per_token", {}, {"labels": None}, "requires labels", id="no_labels"),
        pytest.param("per_token", {}, {"loss_mask": None}, "requires a loss mask", id="no_mask"),
        pytest.param(
            "per_token",
            {"sequence_parallel": True, "tensor_model_parallel_size": 2},
            {},
            "tp_group",
            id="sequence_parallel_without_tp_group",
        ),
        pytest.param(
            "mean",
            {},
            {"loss_mask": torch.full((1, 4), 0.5)},
            "binary loss mask",
            id="mean_with_fractional_mask",
        ),
    ],
)
def test_process_mtp_loss_rejects_unsupported_inputs(
    reduction: Reduction, fields: Dict[str, Any], arguments: Dict[str, Any], message: str
) -> None:
    """Each call would otherwise run, so a missing check fails as 'DID NOT RAISE'."""
    call = {
        "labels": torch.zeros(1, 4, dtype=torch.long),
        "loss_mask": torch.ones(1, 4),
        "soft_mtp_compatible_loss": True,
        **arguments,
    }
    with pytest.raises(ValueError, match=message):
        mtp.process_mtp_loss(
            hidden_states=torch.ones(8, 1, 1, requires_grad=True),
            output_layer=identity_projection,
            output_weight=None,
            is_training=True,
            compute_language_model_loss=linear_loss,
            config=soft_mtp_config(0.35, reduction, depth=1, **fields),
            metric_avg_group=object(),
            **call,
        )


class RankGroups(NamedTuple):
    """Groups holding this rank: pairs [2i, 2i + 1] and stripes [4i + j, 4i + j + 2]."""

    rank: int
    device: torch.device
    pair: torch.distributed.ProcessGroup
    stripe: torch.distributed.ProcessGroup


@pytest.fixture(scope="module")
def rank_groups() -> Iterator[RankGroups]:
    if Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("Soft-MTP routing across ranks needs a multiple of four ranks")
    Utils.initialize_distributed()
    rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    # Every rank creates every group in the same order.
    pairs = [torch.distributed.new_group([first, first + 1]) for first in range(0, world_size, 2)]
    stripes = [
        torch.distributed.new_group([first + offset, first + offset + 2])
        for first in range(0, world_size, 4)
        for offset in range(2)
    ]
    groups = RankGroups(
        rank,
        torch.device("cuda", torch.cuda.current_device()),
        pairs[rank // 2],
        stripes[2 * (rank // 4) + rank % 2],
    )
    try:
        yield groups
    finally:
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.distributed.destroy_process_group(groups.pair)
        torch.distributed.destroy_process_group(groups.stripe)


def zigzag_indices(sequence: int, documents: int, cp_rank: int) -> Tensor:
    """Token indices a CP2 rank holds: chunks r and 3 - r of each document."""
    chunks = torch.arange(sequence).view(documents, 4, -1)
    return chunks[:, [cp_rank, 3 - cp_rank]].reshape(-1)


def test_mean_reduction_rejects_context_parallel(rank_groups: RankGroups) -> None:
    """The call would otherwise run on this real CP2 group, so a missing check fails cleanly."""
    device = rank_groups.device
    with pytest.raises(ValueError, match="calculate_per_token_loss=True"):
        mtp.process_mtp_loss(
            torch.ones(8, 1, 1, device=device, requires_grad=True),
            torch.zeros(1, 4, dtype=torch.long, device=device),
            torch.ones(1, 4, device=device),
            identity_projection,
            None,
            True,
            linear_loss,
            soft_mtp_config(0.35, "mean", depth=1),
            cp_group=rank_groups.pair,
            metric_avg_group=object(),
            soft_mtp_compatible_loss=True,
        )


class ContextParallelCase(NamedTuple):
    """Per-rank token indices with physical and logical document boundaries."""

    partitions: List[Tensor]
    boundaries: List[int]
    logical: List[int]


def context_parallel_case(layout: str, packing: Optional[str]) -> ContextParallelCase:
    """The CP2 partition of 16 tokens for a layout and packing."""
    if layout == "contiguous":
        # The boundary sits inside rank 0's shard. Lengths divisible by 2 * CP keep a zigzag
        # roll applied by mistake from raising, so a wrong layout fails as a gradient mismatch.
        return ContextParallelCase(list(torch.arange(16).view(2, -1)), [0, 4, 16], [0, 4, 16])
    documents = 1 if packing is None else 2
    partitions = [zigzag_indices(16, documents, cp_rank) for cp_rank in range(2)]
    # Padded: logical documents of 6 and 7 tokens in two 8-slot physical documents.
    logical = [0, 6, 13] if packing == "padded" else [0, 8, 16]
    return ContextParallelCase(partitions, [0, 8, 16], logical)


@pytest.mark.parametrize(
    "layout,packing,reduction",
    [
        ("zigzag", None, "per_token"),
        ("zigzag", "packed", "per_token"),
        ("zigzag", "padded", "summed"),
        ("contiguous", None, "per_token"),
        ("contiguous", "packed", "per_token"),
    ],
)
def test_context_parallel_gradients(
    rank_groups: RankGroups,
    layout: str,
    packing: Optional[str],
    reduction: Reduction,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP2 ranks with uneven NTP counts and live cross-rank MTP targets."""
    device, cp_group = rank_groups.device, rank_groups.pair
    use_backward_scale(monkeypatch, GRADIENT_SCALE, device)
    torch.manual_seed(13)
    sequence, depth = 16, 3
    config = soft_mtp_config(
        0.25,
        reduction,
        depth,
        context_parallel_size=cp_group.size(),
        global_cp_layout=layout,
        attention_cp_layout=layout,
    )
    case = context_parallel_case(layout, packing)
    labels = torch.arange(sequence, device=device).remainder(7).view(1, -1)
    mask = torch.ones(1, sequence, dtype=torch.float64, device=device)
    mask[:, case.partitions[0][:2]] = 0
    mask[:, case.partitions[1][-1]] = 0
    input_mask = torch.ones_like(mask, dtype=torch.bool)
    input_mask[:, [5, 11]] = False
    segments: Segments = [(0, sequence)]
    packed = None
    if packing is not None:
        if packing == "padded":
            mask[:, [6, 7, 15]] = 0
        segments = [
            (start, start + end - logical_start)
            for start, logical_start, end in zip(
                case.boundaries[:-1], case.logical[:-1], case.logical[1:]
            )
        ]
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=torch.tensor(case.logical, dtype=torch.int32, device=device),
            cu_seqlens_q_padded=(
                torch.tensor(case.boundaries, dtype=torch.int32, device=device)
                if packing == "padded"
                else None
            ),
            local_cp_size=2,
            cp_group=cp_group,
        )
    owner = torch.empty(sequence, dtype=torch.long)
    for cp_rank, indices in enumerate(case.partitions):
        owner[indices] = cp_rank
    crossing = [
        (position, step)
        for step in range(1, depth + 1)
        for start, end in segments
        for position in range(start, end - step)
        if owner[position] != owner[position + step]
        and bool(mask[0, position + step])
        and bool(input_mask[0, position + 1 : position + step + 1].all())
    ]
    assert crossing, "the data must route some gradient across the CP boundary"

    hidden = torch.randn(
        depth + 1, sequence, 1, 4, dtype=torch.float64, device=device, requires_grad=True
    )
    weight = torch.randn(7, 4, dtype=torch.float64, device=device, requires_grad=True)
    local = case.partitions[rank_groups.rank % 2].to(device)
    output = mtp.process_mtp_loss(
        hidden[:, local].reshape(-1, 1, 4),
        labels[:, local],
        mask[:, local],
        lambda value, **kwargs: (F.linear(value, weight), None),
        None,
        True,
        cross_entropy,
        config,
        cp_group=cp_group,
        packed_seq_params=packed,
        mtp_input_mask=input_mask[:, local],
        metric_avg_group=object(),
        soft_mtp_compatible_loss=True,
    )
    loss = (cross_entropy(labels[:, local], F.linear(output, weight)) * mask[:, local]).sum()
    (loss * GRADIENT_SCALE).backward()
    torch.distributed.all_reduce(hidden.grad, group=cp_group)
    torch.distributed.all_reduce(weight.grad, group=cp_group)

    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    expected = expected_loss(
        list(reference_hidden),
        reference_weight,
        Batch(labels, mask, input_mask),
        config,
        segments,
        1.0,
        config.soft_mtp_weight,
    )
    (expected * GRADIENT_SCALE).backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(weight.grad, reference_weight.grad, atol=1e-10, rtol=1e-10)


class GatherSequence(torch.autograd.Function):
    """Sequence all-gather before a replicated output layer; backward keeps this rank's slice."""

    @staticmethod
    def forward(ctx: Any, local: Tensor, group: torch.distributed.ProcessGroup) -> Tensor:
        ctx.group = group
        gathered = local.new_empty((group.size() * local.shape[0], *local.shape[1:]))
        torch.distributed.all_gather_into_tensor(gathered, local.contiguous(), group=group)
        return gathered

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tuple[Tensor, None]:
        return grad.chunk(ctx.group.size())[ctx.group.rank()].contiguous(), None


class SequenceParallelProjection:
    """A replicated output layer that gathers sequence-parallel shards, as SP does with TP = 2."""

    def __init__(self, weight: Tensor, group: torch.distributed.ProcessGroup) -> None:
        self.weight = weight
        self.group = group

    def __call__(self, hidden: Tensor, **kwargs: Any) -> Tuple[Tensor, None]:
        return F.linear(GatherSequence.apply(hidden, self.group), self.weight), None


@pytest.mark.parametrize("reduction", ["mean", "per_token"])
def test_sequence_parallel_gradients(
    rank_groups: RankGroups, reduction: Reduction, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SP2 ranks: process_mtp_loss hands the router its tp_group, which gathers and slices.

    [mean] also covers the router multiplying the gathered gradient by N0, the main loss
    mask's sum over the full sequence; per-token mode has no count to undo.
    """
    device, tp_group = rank_groups.device, rank_groups.pair
    use_backward_scale(monkeypatch, GRADIENT_SCALE, device)
    torch.manual_seed(17)
    sequence, depth = 12, 2
    config = soft_mtp_config(
        0.4, reduction, depth, sequence_parallel=True, tensor_model_parallel_size=2
    )
    labels = torch.randint(0, 7, (1, sequence), device=device)
    mask = torch.ones(1, sequence, dtype=torch.float64, device=device)
    mask[:, [2, 9]] = 0
    hidden = torch.randn(
        depth + 1, sequence, 1, 4, dtype=torch.float64, device=device, requires_grad=True
    )
    weight = torch.randn(7, 4, dtype=torch.float64, device=device, requires_grad=True)
    projection = SequenceParallelProjection(weight, tp_group)
    output = mtp.process_mtp_loss(
        hidden.chunk(2, dim=1)[tp_group.rank()].reshape(-1, 1, 4),
        labels,
        mask,
        projection,
        None,
        True,
        cross_entropy,
        config,
        tp_group=tp_group,
        metric_avg_group=object(),
        soft_mtp_compatible_loss=True,
    )
    loss = (cross_entropy(labels, projection(output)[0]) * mask).sum()
    if reduction == "mean":
        loss = loss / mask.sum()
    (loss * GRADIENT_SCALE).backward()
    # Each rank holds the gradient of its own sequence shard; the projection is replicated.
    torch.distributed.all_reduce(hidden.grad, group=tp_group)

    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    expected = expected_loss(
        list(reference_hidden),
        reference_weight,
        Batch(labels, mask, torch.ones_like(mask, dtype=torch.bool)),
        config,
        [(0, sequence)],
        1.0,
        config.soft_mtp_weight,
    )
    (expected * GRADIENT_SCALE).backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(weight.grad, reference_weight.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("with_context_parallel", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=["fp64", "bf16"])
def test_router_alignment_across_ranks(
    rank_groups: RankGroups, with_context_parallel: bool, dtype: torch.dtype
) -> None:
    """Local SP products must match slicing the full correction bit for bit, also with CP2."""
    device = rank_groups.device
    cp_rank, tp_rank = divmod(rank_groups.rank % 4, 2)
    sequence, batch, hidden = 16, 2, 3
    if with_context_parallel:
        indices, cp_group, count = zigzag_indices(sequence, 1, cp_rank), rank_groups.stripe, None
    else:
        indices, cp_group, count = torch.arange(sequence), None, torch.tensor(5.0, device=device)
    indices = indices.to(device)
    local = indices.chunk(2)[tp_rank]
    values = torch.arange(sequence * batch * hidden, device=device).view(sequence, batch, hidden)
    values = values.to(dtype) / 13
    donor = values[local]
    main = torch.zeros_like(donor, requires_grad=True)
    heads = [torch.zeros_like(main, requires_grad=True) for _ in range(3)]
    # Give every batch row and SP shard distinct coefficients, including masked positions.
    corrections = torch.arange(3 * batch * len(indices), device=device)
    corrections = corrections.view(3, batch, len(indices)) / 100
    corrections[:, :, 2] = 0
    roll = partial(
        mtp._roll_soft_mtp_gradient, cp_group=cp_group, packed_seq_params=None, cp_layout="zigzag"
    )
    result = SoftMTPGradientRouter.apply(main, corrections, count, roll, rank_groups.pair, *heads)
    result.backward(donor)
    torch.testing.assert_close(main.grad, donor, atol=0, rtol=0)
    # Align in global token order, then multiply the entire CP-local sequence before slicing.
    if dtype == torch.bfloat16:
        values = values.float()
    if count is not None:
        values = values * count
    for step, head in enumerate(heads, 1):
        aligned = torch.zeros_like(values)
        aligned[:-step] = values[step:]
        expected = aligned[indices] * (-corrections[step - 1]).t().unsqueeze(-1)
        expected = expected.chunk(2)[tp_rank].to(dtype)
        assert torch.equal(head.grad.view(torch.uint8), expected.view(torch.uint8))


class _RouterMemorySample(NamedTuple):
    """CUDA allocated bytes for one backward pass, with peak measured above resting."""

    resting: int
    peak: int
    after_cleanup: int


@contextmanager
def _cuda_memory_window() -> Iterator[int]:
    """Start at the current device's resting allocation and wait for the measured work."""
    torch.cuda.synchronize()
    resting = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    yield resting
    torch.cuda.synchronize()


def _measure_router_backward(
    output: Tensor, states: Sequence[Tensor], donor: Tensor
) -> _RouterMemorySample:
    """Measure only backward. autograd.grad leaves the reused inputs' .grad fields empty."""
    with _cuda_memory_window() as resting:
        gradients = torch.autograd.grad(output, states, donor)
    peak = torch.cuda.max_memory_allocated() - resting
    del gradients
    return _RouterMemorySample(resting, peak, torch.cuda.memory_allocated())


def test_router_backward_peak_memory(rank_groups: RankGroups) -> None:
    """SP2 corrections must fit locally and release each product before the next roll."""
    group, device = rank_groups.pair, rank_groups.device
    sequence, hidden, depth = 8192, 1024, 3
    donor = torch.ones(sequence // group.size(), 1, hidden, dtype=torch.bfloat16, device=device)
    states = tuple(torch.zeros_like(donor, requires_grad=True) for _ in range(depth + 1))
    corrections = torch.full((depth, 1, sequence), 0.25, device=device, dtype=torch.float32)
    roll = partial(
        mtp._roll_soft_mtp_gradient, cp_group=None, packed_seq_params=None, cp_layout="zigzag"
    )
    route = partial(
        SoftMTPGradientRouter.apply, states[0], corrections, None, roll, group, *states[1:]
    )

    # Warm up the real SP gather and roll. Finish all collectives before asserting on any rank.
    for _ in range(2):
        torch.autograd.grad(route(), states, donor)
    samples = [_measure_router_backward(route(), states, donor) for _ in range(2)]

    # The last roll overlaps two full FP32 buffers and two completed local BF16 outputs
    # (80 MiB). Allow half an output of slack. A full product during the last copy needs
    # 88 MiB, and retaining the previous local product across the roll needs 96 MiB.
    roll_bytes = sequence * hidden * torch.float32.itemsize
    output_bytes = donor.numel() * donor.element_size()
    peak_limit = 2 * roll_bytes + (depth - 1) * output_bytes + output_bytes // 2
    for sample in samples:
        assert sample.resting == samples[0].resting, samples
        assert sample.after_cleanup == sample.resting, samples
        # All three returned corrections coexist, so an empty measurement must fail.
        assert sample.peak >= depth * output_bytes, samples
        assert sample.peak <= peak_limit, samples
