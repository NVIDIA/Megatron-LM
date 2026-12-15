# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tests for native full-width stream read and write operations."""

import math

import pytest
import torch

from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.streamwise_residual_ops import (
    _STREAMWISE_MAX_REDUCTION_BLOCK,
    _STREAMWISE_MAX_STREAMS,
    HAVE_STREAMWISE_TRITON,
    _can_use_streamwise_triton,
    _num_gradient_partials,
    _streamwise_backward_block_config,
    _streamwise_block_config,
    streamwise_read,
    streamwise_sigmoid_read,
    streamwise_sigmoid_writeback,
    streamwise_writeback,
)

pytestmark = pytest.mark.single_rank


def _reference_accumulation_dtype(*tensors: torch.Tensor) -> torch.dtype:
    return (
        torch.float64 if any(tensor.dtype == torch.float64 for tensor in tensors) else torch.float32
    )


def _reference_read(
    residual: torch.Tensor, factors: torch.Tensor, *, output_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Apply the streamwise read equation with FP32 controller arithmetic."""

    num_streams = factors.numel()
    stream_width = residual.shape[-1] // num_streams
    accumulation_dtype = _reference_accumulation_dtype(residual, factors)
    streams = residual.reshape(*residual.shape[:-1], num_streams, stream_width).to(
        accumulation_dtype
    )
    factors = factors.to(device=residual.device, dtype=accumulation_dtype)
    factor_shape = (1,) * (residual.ndim - 1) + (num_streams, 1)
    output = (streams * factors.reshape(factor_shape)).sum(dim=-2)
    return output.to(residual.dtype if output_dtype is None else output_dtype)


def _reference_writeback(
    residual: torch.Tensor,
    update: torch.Tensor,
    write_factors: torch.Tensor,
    retention_factors: torch.Tensor | None,
) -> torch.Tensor:
    """Apply the retained write equation with FP32 controller arithmetic."""

    num_streams = write_factors.numel()
    stream_width = residual.shape[-1] // num_streams
    accumulation_inputs = [residual, update, write_factors]
    if retention_factors is not None:
        accumulation_inputs.append(retention_factors)
    accumulation_dtype = _reference_accumulation_dtype(*accumulation_inputs)
    streams = residual.reshape(*residual.shape[:-1], num_streams, stream_width).to(
        accumulation_dtype
    )
    update = update.to(accumulation_dtype)
    write_factors = write_factors.to(accumulation_dtype)
    factor_shape = (1,) * (residual.ndim - 1) + (num_streams, 1)
    output = (
        streams
        if retention_factors is None
        else streams * retention_factors.to(accumulation_dtype).reshape(factor_shape)
    )
    output = output + update.unsqueeze(-2) * write_factors.reshape(factor_shape)
    return output.to(residual.dtype).reshape_as(residual)


@pytest.mark.parametrize("stream_width", [5, 10, 20])
def test_native_streamwise_forward_matches_equation(stream_width):
    torch.manual_seed(123)
    num_streams = 3
    residual = torch.randn(2, 3, num_streams * stream_width, dtype=torch.float64)
    update = torch.randn(2, 3, stream_width, dtype=torch.float64)
    read_factors = torch.sigmoid(torch.randn(num_streams, dtype=torch.float64))
    write_factors = 2.0 * torch.sigmoid(torch.randn(num_streams, dtype=torch.float64))
    retention = torch.sigmoid(torch.randn(num_streams, dtype=torch.float64))

    native_read = streamwise_read(residual, read_factors)
    native_write = streamwise_writeback(
        residual, update, write_factors, retention_factors=retention
    )

    reference_read = _reference_read(residual, read_factors)
    reference_write = _reference_writeback(residual, update, write_factors, retention)

    assert torch.allclose(native_read, reference_read, atol=1.0e-12, rtol=1.0e-12)
    assert torch.allclose(native_write, reference_write, atol=1.0e-12, rtol=1.0e-12)


def test_native_bf16_keeps_controller_arithmetic_in_fp32_until_output_store():
    """BF16 activations must not force intermediate controller-factor rounding."""

    torch.manual_seed(0)
    residual = torch.randn(4, 3 * 8, dtype=torch.bfloat16)
    update = torch.randn(4, 8, dtype=torch.bfloat16)
    read_factors = torch.sigmoid(torch.randn(3, dtype=torch.float32))
    write_factors = 2.0 * torch.sigmoid(torch.randn(3, dtype=torch.float32))
    retention_factors = 1.0 - 0.2 * torch.sigmoid(-torch.randn(3, dtype=torch.float32))

    read = streamwise_read(residual, read_factors)
    write = streamwise_writeback(
        residual, update, write_factors, retention_factors=retention_factors
    )
    reference_read = _reference_read(residual, read_factors)
    reference_write = _reference_writeback(residual, update, write_factors, retention_factors)
    rounded_read = _reference_read(residual, read_factors.to(torch.bfloat16))
    rounded_write = _reference_writeback(
        residual, update, write_factors.to(torch.bfloat16), retention_factors.to(torch.bfloat16)
    )

    assert torch.equal(read, reference_read)
    assert torch.equal(write, reference_write)
    assert not torch.equal(read, rounded_read)
    assert not torch.equal(write, rounded_write)


@pytest.mark.parametrize("stream_width", [4, 8])
def test_native_streamwise_gradients_match_equation(stream_width):
    torch.manual_seed(456)
    num_streams = 3

    native_inputs = [
        torch.randn(2, num_streams * stream_width, dtype=torch.float64, requires_grad=True),
        torch.randn(num_streams, dtype=torch.float64, requires_grad=True),
        torch.randn(num_streams, dtype=torch.float64, requires_grad=True),
        torch.randn(num_streams, dtype=torch.float64, requires_grad=True),
    ]
    reference_inputs = [value.detach().clone().requires_grad_() for value in native_inputs]

    def run_native(residual, read_logits, write_logits, retention_logits):
        read = streamwise_read(residual, torch.sigmoid(read_logits))
        return streamwise_writeback(
            residual,
            read.square(),
            2.0 * torch.sigmoid(write_logits),
            retention_factors=torch.sigmoid(retention_logits),
        )

    def run_reference(residual, read_logits, write_logits, retention_logits):
        read_factors = torch.sigmoid(read_logits)
        write_factors = 2.0 * torch.sigmoid(write_logits)
        retention = torch.sigmoid(retention_logits)
        read = _reference_read(residual, read_factors)
        return _reference_writeback(residual, read.square(), write_factors, retention)

    native_output = run_native(*native_inputs)
    reference_output = run_reference(*reference_inputs)
    native_grads = torch.autograd.grad(native_output.square().sum(), native_inputs)
    reference_grads = torch.autograd.grad(reference_output.square().sum(), reference_inputs)

    assert torch.allclose(native_output, reference_output, atol=1.0e-12, rtol=1.0e-12)
    for native_grad, reference_grad in zip(native_grads, reference_grads):
        assert torch.allclose(native_grad, reference_grad, atol=1.0e-10, rtol=1.0e-10)


def test_native_streamwise_autograd_gradcheck():
    torch.manual_seed(789)
    residual = torch.randn(2, 12, dtype=torch.float64, requires_grad=True)
    update = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    write = torch.randn(3, dtype=torch.float64, requires_grad=True)
    retention = torch.randn(3, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda x, u, w, gamma: streamwise_writeback(x, u, w, retention_factors=gamma),
        (residual, update, write, retention),
    )


def test_native_streamwise_rejects_incompatible_shapes():
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        streamwise_read(torch.randn(2, 12), torch.empty(0))

    with pytest.raises(ValueError, match="not divisible"):
        streamwise_read(torch.randn(2, 10), torch.randn(3))

    with pytest.raises(ValueError, match="branch_update"):
        streamwise_writeback(torch.randn(2, 12), torch.randn(2, 5), torch.randn(3))

    with pytest.raises(ValueError, match="same device"):
        streamwise_writeback(torch.randn(2, 12), torch.empty(2, 4, device="meta"), torch.randn(3))

    with pytest.raises(ValueError, match="must either match"):
        streamwise_writeback(
            torch.randn(2, 12, dtype=torch.float32),
            torch.randn(2, 4, dtype=torch.float64),
            torch.randn(3),
        )

    with pytest.raises(ValueError, match="same number of streams"):
        streamwise_writeback(
            torch.randn(2, 12), torch.randn(2, 4), torch.randn(3), retention_factors=torch.randn(2)
        )


def _padded_logits(values: torch.Tensor, padded_size: int = 128) -> torch.Tensor:
    logits = torch.zeros(padded_size, device=values.device, dtype=values.dtype)
    logits[: values.numel()] = values
    return logits.requires_grad_()


def test_raw_logit_cpu_fallback_matches_factor_reference_and_padding_gradients():
    torch.manual_seed(2026)
    num_streams = 3
    stream_width = 5
    max_forget = 0.2
    fused_inputs = [
        torch.randn(2, num_streams * stream_width, dtype=torch.float64, requires_grad=True),
        torch.randn(2, stream_width, dtype=torch.float64, requires_grad=True),
        _padded_logits(torch.tensor([-0.7, -0.4, -0.1], dtype=torch.float64)),
        _padded_logits(torch.tensor([-0.2, 0.0, 0.2], dtype=torch.float64)),
        _padded_logits(torch.tensor([4.8, 4.9, 5.0], dtype=torch.float64)),
    ]
    reference_inputs = [value.detach().clone().requires_grad_() for value in fused_inputs]

    def fused(residual, update, read_logits, write_logits, retention_logits):
        read = streamwise_sigmoid_read(residual, read_logits, num_streams)
        return streamwise_sigmoid_writeback(
            residual,
            update + read,
            write_logits,
            num_streams,
            retention_logits=retention_logits,
            retention_max_forget=max_forget,
        )

    def reference(residual, update, read_logits, write_logits, retention_logits):
        read = streamwise_read(residual, torch.sigmoid(read_logits[:num_streams].float()))
        return streamwise_writeback(
            residual,
            update + read,
            2.0 * torch.sigmoid(write_logits[:num_streams].float()),
            retention_factors=(
                1.0 - max_forget * torch.sigmoid(-retention_logits[:num_streams].float())
            ),
        )

    fused_output = fused(*fused_inputs)
    reference_output = reference(*reference_inputs)
    fused_gradients = torch.autograd.grad(fused_output.square().sum(), fused_inputs)
    reference_gradients = torch.autograd.grad(reference_output.square().sum(), reference_inputs)

    assert torch.allclose(fused_output, reference_output, atol=1.0e-12, rtol=1.0e-12)
    for fused_gradient, reference_gradient in zip(fused_gradients, reference_gradients):
        assert torch.allclose(fused_gradient, reference_gradient, atol=1.0e-10, rtol=1.0e-10)
    for gradient in fused_gradients[2:]:
        assert torch.count_nonzero(gradient[num_streams:]) == 0


def test_raw_logit_cpu_fallback_read_output_dtype_matches_fp32_reference():
    """The fallback accumulates in FP32 before storing the requested output dtype."""

    torch.manual_seed(1357)
    num_streams = 3
    residual = torch.randn(4, 15, dtype=torch.float32, requires_grad=True)
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], dtype=torch.float32))
    reference_residual = residual.detach().clone().requires_grad_()
    reference_logits = read_logits.detach().clone().requires_grad_()
    grad_output = torch.randn(4, 5, dtype=torch.bfloat16)

    output = streamwise_sigmoid_read(
        residual, read_logits, num_streams, output_dtype=torch.bfloat16
    )
    reference = _reference_read(
        reference_residual,
        torch.sigmoid(reference_logits[:num_streams].float()),
        output_dtype=torch.bfloat16,
    )
    gradients = torch.autograd.grad(output, (residual, read_logits), grad_output)
    reference_gradients = torch.autograd.grad(
        reference, (reference_residual, reference_logits), grad_output
    )

    assert output.dtype == torch.bfloat16
    assert torch.equal(output, reference)
    assert torch.equal(gradients[0], reference_gradients[0])
    assert gradients[1].dtype == reference_gradients[1].dtype
    assert _relative_l2(gradients[1], reference_gradients[1]) <= 1.0e-6


def test_raw_logit_cpu_fallback_mixed_write_matches_fp32_reference():
    """The fallback promotes a lower-precision update only for FP32 arithmetic."""

    torch.manual_seed(2468)
    num_streams = 3
    residual = torch.randn(4, 15, dtype=torch.float32, requires_grad=True)
    update = torch.randn(4, 5, dtype=torch.bfloat16, requires_grad=True)
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], dtype=torch.float32))
    reference_residual = residual.detach().clone().requires_grad_()
    reference_update = update.detach().clone().requires_grad_()
    reference_logits = write_logits.detach().clone().requires_grad_()
    grad_output = torch.randn_like(residual)

    output = streamwise_sigmoid_writeback(residual, update, write_logits, num_streams)
    reference = _reference_writeback(
        reference_residual,
        reference_update,
        2.0 * torch.sigmoid(reference_logits[:num_streams].float()),
        None,
    )
    gradients = torch.autograd.grad(output, (residual, update, write_logits), grad_output)
    reference_gradients = torch.autograd.grad(
        reference, (reference_residual, reference_update, reference_logits), grad_output
    )

    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, rtol=1.0e-6, atol=1.0e-6)
    for gradient, reference_gradient in zip(gradients, reference_gradients):
        assert gradient.dtype == reference_gradient.dtype
    assert torch.equal(gradients[0], reference_gradients[0])
    assert _relative_l2(gradients[1], reference_gradients[1]) <= 0.02
    assert _relative_l2(gradients[2], reference_gradients[2]) <= 1.0e-6


def test_raw_logit_api_validates_padded_controllers():
    residual = torch.randn(2, 12)
    update = torch.randn(2, 4)

    with pytest.raises(ValueError, match="num_streams must be positive"):
        streamwise_sigmoid_read(residual, torch.randn(128), 0)
    with pytest.raises(ValueError, match="at least 3"):
        streamwise_sigmoid_read(residual, torch.randn(2), 3)
    with pytest.raises(TypeError, match="floating-point dtype"):
        streamwise_sigmoid_read(residual, torch.ones(128, dtype=torch.int64), 3)
    with pytest.raises(ValueError, match="non-empty hidden dimension"):
        streamwise_sigmoid_read(torch.empty(2, 0), torch.randn(128), 3)
    with pytest.raises(ValueError, match="not divisible"):
        streamwise_sigmoid_read(torch.randn(2, 10), torch.randn(128), 3)
    with pytest.raises(ValueError, match="same device"):
        streamwise_sigmoid_read(residual, torch.empty(128, device="meta"), 3)
    with pytest.raises(ValueError, match="branch_update"):
        streamwise_sigmoid_writeback(residual, torch.randn(2, 5), torch.randn(128), 3)
    with pytest.raises(ValueError, match="same device"):
        streamwise_sigmoid_writeback(
            residual, torch.empty(2, 4, device="meta"), torch.randn(128), 3
        )
    with pytest.raises(ValueError, match="match residual_stream dtype"):
        streamwise_sigmoid_writeback(residual, update.double(), torch.randn(128), 3)
    with pytest.raises(ValueError, match="retention_logits and residual_stream"):
        streamwise_sigmoid_writeback(
            residual,
            update,
            torch.randn(128),
            3,
            retention_logits=torch.empty(128, device="meta"),
            retention_max_forget=0.1,
        )
    with pytest.raises(ValueError, match="retention_max_forget"):
        streamwise_sigmoid_writeback(
            residual,
            update,
            torch.randn(128),
            3,
            retention_logits=torch.randn(128),
            retention_max_forget=0.0,
        )
    with pytest.raises(TypeError, match="output_dtype"):
        streamwise_sigmoid_read(residual, torch.randn(128), 3, output_dtype=torch.int32)
    invalid_mixed_pairs = [
        (residual.to(torch.bfloat16), update),
        (residual.to(torch.float16), update.to(torch.bfloat16)),
    ]
    for invalid_residual, invalid_update in invalid_mixed_pairs:
        with pytest.raises(ValueError, match="must either match"):
            streamwise_sigmoid_writeback(invalid_residual, invalid_update, torch.randn(128), 3)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denominator = expected.float().norm().clamp_min(1.0e-12)
    return ((actual.float() - expected.float()).norm() / denominator).item()


def _run_fused_cuda_case(
    residual: torch.Tensor,
    update: torch.Tensor,
    read_logits: torch.Tensor,
    write_logits: torch.Tensor,
    retention_logits: torch.Tensor | None,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    num_streams = 3
    read = streamwise_sigmoid_read(residual, read_logits, num_streams)
    output = streamwise_sigmoid_writeback(
        residual,
        update + 0.125 * read,
        write_logits,
        num_streams,
        retention_logits=retention_logits,
        retention_max_forget=0.2 if retention_logits is not None else 0.0,
    )
    grad_inputs = (residual, update, read_logits, write_logits)
    if retention_logits is not None:
        grad_inputs = (*grad_inputs, retention_logits)
    gradients = torch.autograd.grad(output, grad_inputs, grad_output)
    return output, gradients


def _run_reference_cuda_case(
    residual: torch.Tensor,
    update: torch.Tensor,
    read_logits: torch.Tensor,
    write_logits: torch.Tensor,
    retention_logits: torch.Tensor | None,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    num_streams = 3
    read_factors = torch.sigmoid(read_logits[:num_streams].float())
    write_factors = 2.0 * torch.sigmoid(write_logits[:num_streams].float())
    retention_factors = (
        None
        if retention_logits is None
        else 1.0 - 0.2 * torch.sigmoid(-retention_logits[:num_streams].float())
    )
    read = _reference_read(residual, read_factors)
    output = _reference_writeback(residual, update + 0.125 * read, write_factors, retention_factors)
    grad_inputs = (residual, update, read_logits, write_logits)
    if retention_logits is not None:
        grad_inputs = (*grad_inputs, retention_logits)
    gradients = torch.autograd.grad(output, grad_inputs, grad_output)
    return output, gradients


def _run_native_reference_cuda_case(
    residual: torch.Tensor,
    update: torch.Tensor,
    read_logits: torch.Tensor,
    write_logits: torch.Tensor,
    retention_logits: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run the allocation-efficient PyTorch reference at production geometries."""

    num_streams = 3
    read = streamwise_read(residual, torch.sigmoid(read_logits[:num_streams].float()))
    output = streamwise_writeback(
        residual,
        update + 0.125 * read,
        2.0 * torch.sigmoid(write_logits[:num_streams].float()),
        retention_factors=(1.0 - 0.2 * torch.sigmoid(-retention_logits[:num_streams].float())),
    )
    gradients = torch.autograd.grad(
        output, (residual, update, read_logits, write_logits, retention_logits), grad_output
    )
    return output, gradients


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
def test_streamwise_triton_fp32_selector_respects_geometry_and_layout():
    """FP32 should use Triton only when all existing fast-path constraints are satisfied."""

    num_streams = 3
    stream_width = 64
    logits = torch.zeros(128, device="cuda", dtype=torch.float32)
    eligible = torch.empty(256, num_streams * stream_width, device="cuda", dtype=torch.float32)

    assert _can_use_streamwise_triton(eligible, logits, num_streams, stream_width)
    assert not _can_use_streamwise_triton(eligible[:255], logits, num_streams, stream_width)

    narrow = torch.empty(256, num_streams * 32, device="cuda", dtype=torch.float32)
    assert not _can_use_streamwise_triton(narrow, logits, num_streams, 32)

    noncontiguous = torch.empty(
        256, num_streams * stream_width * 2, device="cuda", dtype=torch.float32
    )[:, ::2]
    assert noncontiguous.shape == eligible.shape
    assert not noncontiguous.is_contiguous()
    assert not _can_use_streamwise_triton(noncontiguous, logits, num_streams, stream_width)

    fp64 = eligible.to(dtype=torch.float64)
    assert not _can_use_streamwise_triton(fp64, logits, num_streams, stream_width)


@pytest.mark.parametrize("stream_width", [64, 512, 768, 3072, 5120])
@pytest.mark.parametrize("batch", [256, 4095, 4096, 24_576, 24_600])
def test_backward_tile_writes_no_more_partials_than_forward_tile(batch, stream_width):
    """The backward tile must not push a shape past the partial reduction limit."""

    def partials(config):
        block_batch, block_width, _ = config
        return math.ceil(batch / block_batch) * math.ceil(stream_width / block_width)

    forward_config = _streamwise_block_config(batch, stream_width)
    backward_config = _streamwise_backward_block_config(batch, stream_width)
    assert partials(backward_config) <= partials(forward_config)
    if stream_width % 512 != 0:
        assert backward_config == forward_config


def test_backward_tile_halves_rows_at_production_width():
    """At width 3,072 the backward tile is 16 x 512, where FP32 streams barely spill."""

    assert _streamwise_backward_block_config(24_576, 3072) == (16, 512, 4)


@pytest.mark.parametrize("batch", [1, 4096])
def test_tiles_are_powers_of_two_at_every_eligible_width(batch):
    """Triton builds only power-of-two tiles, and the dispatch accepts every width from 64."""

    for stream_width in range(64, 2049):
        for config in (
            _streamwise_block_config(batch, stream_width),
            _streamwise_backward_block_config(batch, stream_width),
        ):
            block_batch, block_width, _ = config
            assert block_batch & (block_batch - 1) == 0, (stream_width, config)
            assert block_width & (block_width - 1) == 0, (stream_width, config)
            # The column mask never skips more than half a tile.
            assert block_width < 2 * stream_width, (stream_width, config)


def test_training_limits_keep_backward_offsets_below_int32():
    """The backward kernels index rows in int32. The training limits cap the gradient
    partials, which bounds ``rows * K * W`` by 2**31 at the largest K and every width."""

    def accepted(batch, stream_width):
        partials = _num_gradient_partials(batch, stream_width)
        return 1 << (partials - 1).bit_length() <= _STREAMWISE_MAX_REDUCTION_BLOCK

    for stream_width in range(64, 16385):
        low, high = 1, 1 << 27
        while low < high:  # the largest batch the training limits accept
            middle = (low + high + 1) // 2
            low, high = (middle, high) if accepted(middle, stream_width) else (low, middle - 1)
        assert low * _STREAMWISE_MAX_STREAMS * stream_width <= 2**31, stream_width


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize(
    ("input_dtype", "output_dtype"),
    [
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ],
    ids=("fp32_to_bf16", "fp32_to_fp16", "bf16_to_fp32", "bf16_to_fp16", "fp16_to_bf16"),
)
def test_fused_cuda_read_output_dtype_matches_fp32_reference(input_dtype, output_dtype):
    """The fused read accumulates in FP32 before its terminal output conversion."""

    torch.manual_seed(9753)
    num_streams = 3
    stream_width = 64
    residual = torch.randn(
        256, num_streams * stream_width, device="cuda", dtype=input_dtype, requires_grad=True
    )
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    reference_residual = residual.detach().clone().requires_grad_()
    reference_logits = read_logits.detach().clone().requires_grad_()
    grad_output = torch.randn(256, stream_width, device="cuda", dtype=output_dtype)

    output = streamwise_sigmoid_read(residual, read_logits, num_streams, output_dtype=output_dtype)
    reference = _reference_read(
        reference_residual,
        torch.sigmoid(reference_logits[:num_streams].float()),
        output_dtype=output_dtype,
    )
    rounded_reference = _reference_read(
        reference_residual.detach(),
        torch.sigmoid(reference_logits[:num_streams].float()).to(input_dtype),
        output_dtype=input_dtype,
    ).to(output_dtype)
    gradients = torch.autograd.grad(output, (residual, read_logits), grad_output)
    reference_gradients = torch.autograd.grad(
        reference, (reference_residual, reference_logits), grad_output
    )

    assert output.dtype == output_dtype
    assert type(output.grad_fn).__name__ == "_StreamwiseSigmoidReadBackward"
    torch.testing.assert_close(output, reference)
    if input_dtype != torch.float32:
        assert _relative_l2(output, reference) < _relative_l2(output, rounded_reference)
    for gradient, reference_gradient in zip(gradients, reference_gradients):
        assert gradient.dtype == reference_gradient.dtype
    # Triton and PyTorch use different sigmoid implementations, and their controller-gradient
    # reductions have different schedules, so both gradients are numerically rather than
    # bitwise equivalent.
    assert _relative_l2(gradients[0], reference_gradients[0]) <= 1.0e-6
    assert _relative_l2(gradients[1], reference_gradients[1]) <= 1.0e-6
    assert torch.count_nonzero(gradients[1][num_streams:]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize("update_dtype", [torch.bfloat16, torch.float16], ids=("bf16", "fp16"))
@pytest.mark.parametrize("use_retention", [False, True], ids=("identity", "retention"))
def test_fused_cuda_mixed_write_matches_fp32_reference(update_dtype, use_retention):
    """The mixed write promotes its update in registers for FP32 residual arithmetic."""

    torch.manual_seed(8642)
    num_streams = 3
    stream_width = 64
    residual = torch.randn(
        256, num_streams * stream_width, device="cuda", dtype=torch.float32, requires_grad=True
    )
    update = torch.randn(256, stream_width, device="cuda", dtype=update_dtype, requires_grad=True)
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda"))
    reference_residual = residual.detach().clone().requires_grad_()
    reference_update = update.detach().clone().requires_grad_()
    reference_write_logits = write_logits.detach().clone().requires_grad_()
    reference_retention_logits = retention_logits.detach().clone().requires_grad_()
    grad_output = torch.randn_like(residual)

    output = streamwise_sigmoid_writeback(
        residual,
        update,
        write_logits,
        num_streams,
        retention_logits=retention_logits if use_retention else None,
        retention_max_forget=0.2 if use_retention else 0.0,
    )
    reference = _reference_writeback(
        reference_residual,
        reference_update,
        2.0 * torch.sigmoid(reference_write_logits[:num_streams].float()),
        (
            1.0 - 0.2 * torch.sigmoid(-reference_retention_logits[:num_streams].float())
            if use_retention
            else None
        ),
    )
    inputs = (residual, update, write_logits)
    reference_inputs = (reference_residual, reference_update, reference_write_logits)
    if use_retention:
        inputs = (*inputs, retention_logits)
        reference_inputs = (*reference_inputs, reference_retention_logits)
    gradients = torch.autograd.grad(output, inputs, grad_output)
    reference_gradients = torch.autograd.grad(reference, reference_inputs, grad_output)

    assert output.dtype == torch.float32
    assert type(output.grad_fn).__name__ == "_StreamwiseSigmoidWritebackBackward"
    torch.testing.assert_close(output, reference, rtol=1.0e-6, atol=1.0e-6)
    for index, (gradient, reference_gradient) in enumerate(zip(gradients, reference_gradients)):
        assert gradient.dtype == reference_gradient.dtype
        if index == 0:
            torch.testing.assert_close(gradient, reference_gradient, rtol=0.0, atol=0.0)
        elif index == 1:
            assert _relative_l2(gradient, reference_gradient) <= 0.02
        else:
            assert _relative_l2(gradient, reference_gradient) <= 1.0e-6
    assert gradients[0].dtype == torch.float32
    assert gradients[1].dtype == update_dtype
    for gradient in gradients[2:]:
        assert torch.count_nonzero(gradient[num_streams:]) == 0
    if not use_retention:
        assert torch.equal(gradients[0], grad_output)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
def test_fused_cuda_fp16_same_dtype_forward_backward_matches_reference():
    """The generalized pointer-dtype conversions preserve the existing FP16 path."""

    torch.manual_seed(5317)
    num_streams = 3
    stream_width = 64
    source_inputs = [
        torch.randn(
            256, num_streams * stream_width, device="cuda", dtype=torch.float16, requires_grad=True
        ),
        torch.randn(256, stream_width, device="cuda", dtype=torch.float16, requires_grad=True),
        _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda", dtype=torch.float32)),
        _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda", dtype=torch.float32)),
        _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda", dtype=torch.float32)),
    ]
    reference_inputs = [value.detach().clone().requires_grad_() for value in source_inputs]
    grad_output = torch.randn_like(source_inputs[0])

    assert _can_use_streamwise_triton(source_inputs[0], source_inputs[2], num_streams, stream_width)
    output, gradients = _run_fused_cuda_case(*source_inputs, grad_output)
    reference, reference_gradients = _run_reference_cuda_case(*reference_inputs, grad_output)

    assert output.dtype == torch.float16
    assert type(output.grad_fn).__name__ == "_StreamwiseSigmoidWritebackBackward"
    assert _relative_l2(output, reference) <= 0.02
    for gradient, reference_gradient in zip(gradients, reference_gradients):
        assert gradient.dtype == reference_gradient.dtype
        assert _relative_l2(gradient, reference_gradient) <= 0.02
    for gradient in gradients[2:]:
        assert torch.count_nonzero(gradient[num_streams:]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize(
    ("batch_tokens", "stream_width"),
    [(24_576, 768), (8_192, 5_120)],
    ids=("1b_geometry", "nt4_geometry"),
)
def test_fused_cuda_production_geometry_gradients_signs_and_determinism(batch_tokens, stream_width):
    torch.manual_seed(1234)
    num_streams = 3
    device = torch.device("cuda")
    residual = torch.randn(
        batch_tokens, num_streams * stream_width, device=device, dtype=torch.bfloat16
    )
    update = torch.randn(batch_tokens, stream_width, device=device, dtype=torch.bfloat16)
    read_logits = _padded_logits(
        torch.tensor([-0.8, -0.7, -0.6], device=device, dtype=torch.float32)
    )
    write_logits = _padded_logits(
        torch.tensor([-0.01, 0.0, 0.01], device=device, dtype=torch.float32)
    )
    retention_logits = _padded_logits(
        torch.tensor([4.8, 4.9, 5.0], device=device, dtype=torch.float32)
    )
    grad_output = torch.randn_like(residual)

    assert _can_use_streamwise_triton(residual, read_logits, num_streams, stream_width)
    fused_leaves = [
        value.detach().clone().requires_grad_()
        for value in (residual, update, read_logits, write_logits, retention_logits)
    ]
    reference_leaves = [value.detach().clone().requires_grad_() for value in fused_leaves]
    fused_output, fused_gradients = _run_fused_cuda_case(*fused_leaves, grad_output)
    reference_output, reference_gradients = _run_native_reference_cuda_case(
        *reference_leaves, grad_output
    )

    assert fused_output.dtype == torch.bfloat16
    assert _relative_l2(fused_output, reference_output) <= 0.02
    for fused_gradient, reference_gradient in zip(fused_gradients, reference_gradients):
        assert _relative_l2(fused_gradient, reference_gradient) <= 0.02
    for fused_gradient, reference_gradient in zip(fused_gradients[2:], reference_gradients[2:]):
        assert torch.equal(
            torch.sign(fused_gradient[:num_streams]), torch.sign(reference_gradient[:num_streams])
        )
        assert torch.count_nonzero(fused_gradient[num_streams:]) == 0

    repeated_leaves = [value.detach().clone().requires_grad_() for value in fused_leaves]
    repeated_output, repeated_gradients = _run_fused_cuda_case(*repeated_leaves, grad_output)
    assert torch.equal(fused_output, repeated_output)
    for first, repeated in zip(fused_gradients[2:], repeated_gradients[2:]):
        assert torch.equal(first, repeated)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize(
    ("use_retention", "controller_dtype", "stream_width"),
    [
        (False, torch.float32, 64),
        (True, torch.float32, 64),
        (False, torch.bfloat16, 64),
        (True, torch.bfloat16, 64),
        (False, torch.float16, 64),
        (True, torch.float16, 64),
        (True, torch.bfloat16, 512),
    ],
    ids=(
        "identity_fp32_controllers",
        "retention_fp32_controllers",
        "identity_bf16_controllers",
        "retention_bf16_controllers",
        "identity_fp16_controllers",
        "retention_fp16_controllers",
        "retention_bf16_controllers_wide_tile",
    ),
)
def test_fused_cuda_fp32_training_covers_mixed_controller_dtypes(
    use_retention, controller_dtype, stream_width
):
    """FP32 dispatch must support mixed controllers, both carry modes, and block widths."""

    torch.manual_seed(2468)
    num_streams = 3
    residual = torch.randn(256, num_streams * stream_width, device="cuda", dtype=torch.float32)
    update = torch.randn(256, stream_width, device="cuda", dtype=torch.float32)
    read_logits = _padded_logits(
        torch.tensor([-0.8, -0.7, -0.6], device="cuda", dtype=controller_dtype)
    )
    write_logits = _padded_logits(
        torch.tensor([-0.01, 0.0, 0.01], device="cuda", dtype=controller_dtype)
    )
    retention_logits = _padded_logits(
        torch.tensor([4.8, 4.9, 5.0], device="cuda", dtype=controller_dtype)
    )
    grad_output = torch.randn_like(residual)

    assert _can_use_streamwise_triton(residual, read_logits, num_streams, stream_width)
    source_inputs = [residual, update, read_logits, write_logits]
    if use_retention:
        source_inputs.append(retention_logits)
    fused_leaves = [value.detach().clone().requires_grad_() for value in source_inputs]
    reference_leaves = [value.detach().clone().requires_grad_() for value in source_inputs]
    fused_retention = fused_leaves[4] if use_retention else None
    reference_retention = reference_leaves[4] if use_retention else None

    fused_output, fused_gradients = _run_fused_cuda_case(
        *fused_leaves[:4], fused_retention, grad_output
    )
    reference_output, reference_gradients = _run_reference_cuda_case(
        *reference_leaves[:4], reference_retention, grad_output
    )

    assert fused_output.dtype == torch.float32
    assert type(fused_output.grad_fn).__name__ == "_StreamwiseSigmoidWritebackBackward"
    assert _relative_l2(fused_output, reference_output) <= 2.0e-5
    for index, (fused_gradient, reference_gradient) in enumerate(
        zip(fused_gradients, reference_gradients)
    ):
        tolerance = 2.0e-5 if index < 2 else 5.0e-4
        expected_dtype = torch.float32 if index < 2 else controller_dtype
        if controller_dtype != torch.float32 and index >= 2:
            tolerance = 0.02
        assert fused_gradient.dtype == expected_dtype
        assert _relative_l2(fused_gradient, reference_gradient) <= tolerance
    for gradient in fused_gradients[2:]:
        assert torch.count_nonzero(gradient[num_streams:]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize(
    ("context_factory", "use_retention"),
    [
        (torch.no_grad, False),
        (torch.no_grad, True),
        (torch.inference_mode, False),
        (torch.inference_mode, True),
    ],
    ids=("no_grad", "no_grad_retention", "inference", "inference_retention"),
)
@pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_fused_cuda_forward_only_context_matches_reference(
    context_factory, use_retention, activation_dtype
):
    """Forward-only execution must not construct custom-autograd backward state."""

    torch.manual_seed(4321)
    num_streams = 3
    stream_width = 64
    max_forget = 0.2
    residual_source = torch.randn(
        256, num_streams * stream_width, device="cuda", dtype=activation_dtype
    )
    update_source = torch.randn(256, stream_width, device="cuda", dtype=activation_dtype)
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda"))

    with context_factory():
        # Cloning inside inference_mode reproduces the inference tensors from the
        # dynamic generation runtime that custom autograd Functions cannot save.
        residual = residual_source.clone()
        update = update_source.clone()
        assert _can_use_streamwise_triton(residual, read_logits, num_streams, stream_width)

        read = streamwise_sigmoid_read(residual, read_logits, num_streams)
        output = streamwise_sigmoid_writeback(
            residual,
            update + 0.125 * read,
            write_logits,
            num_streams,
            retention_logits=retention_logits if use_retention else None,
            retention_max_forget=max_forget if use_retention else 0.0,
        )

        reference_read = _reference_read(residual, torch.sigmoid(read_logits[:num_streams].float()))
        retention_factors = None
        if use_retention:
            retention_factors = 1.0 - max_forget * torch.sigmoid(
                -retention_logits[:num_streams].float()
            )
        reference_output = _reference_writeback(
            residual,
            update + 0.125 * reference_read,
            2.0 * torch.sigmoid(write_logits[:num_streams].float()),
            retention_factors,
        )
        read_error = _relative_l2(read, reference_read)
        output_error = _relative_l2(output, reference_output)

    assert not output.requires_grad
    assert output.dtype == activation_dtype
    tolerance = 0.02 if activation_dtype == torch.bfloat16 else 2.0e-5
    assert read_error <= tolerance
    assert output_error <= tolerance


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_fused_cuda_profile_has_no_map_construction_or_map_gradient_gemm(activation_dtype):
    torch.manual_seed(5678)
    num_streams = 3
    stream_width = 256
    residual = torch.randn(
        2048, num_streams * stream_width, device="cuda", dtype=activation_dtype, requires_grad=True
    )
    update = torch.randn(
        2048, stream_width, device="cuda", dtype=activation_dtype, requires_grad=True
    )
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda"))
    grad_output = torch.randn_like(residual)

    assert _can_use_streamwise_triton(residual, read_logits, num_streams, stream_width)
    _run_fused_cuda_case(residual, update, read_logits, write_logits, retention_logits, grad_output)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        _run_fused_cuda_case(
            residual, update, read_logits, write_logits, retention_logits, grad_output
        )
    torch.cuda.synchronize()

    event_names = {event.key for event in profile.key_averages()}
    forbidden = {
        "aten::bmm",
        "aten::matmul",
        "aten::mm",
        "aten::repeat_interleave",
        "aten::sigmoid",
    }
    assert event_names.isdisjoint(forbidden), sorted(event_names & forbidden)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
def test_streamwise_triton_selector_allows_small_forward_only_batches():
    """Decode-sized batches are eligible when the training-only limits are lifted."""

    num_streams = 3
    stream_width = 64
    logits = torch.zeros(128, device="cuda", dtype=torch.float32)
    decode_sized = torch.empty(128, num_streams * stream_width, device="cuda", dtype=torch.float32)

    # The minimum batch bounds the backward pass's gradient partials only.
    assert not _can_use_streamwise_triton(decode_sized, logits, num_streams, stream_width)
    assert _can_use_streamwise_triton(
        decode_sized, logits, num_streams, stream_width, enforce_training_limits=False
    )

    # Geometry and layout constraints still apply for an inference forward.
    narrow = torch.empty(128, num_streams * 32, device="cuda", dtype=torch.float32)
    assert not _can_use_streamwise_triton(
        narrow, logits, num_streams, 32, enforce_training_limits=False
    )

    noncontiguous = torch.empty(
        128, num_streams * stream_width * 2, device="cuda", dtype=torch.float32
    )[:, ::2]
    assert not _can_use_streamwise_triton(
        noncontiguous, logits, num_streams, stream_width, enforce_training_limits=False
    )

    fp64 = decode_sized.to(dtype=torch.float64)
    assert not _can_use_streamwise_triton(
        fp64, logits, num_streams, stream_width, enforce_training_limits=False
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize(
    "context_factory", [torch.no_grad, torch.inference_mode], ids=("no_grad", "inference")
)
@pytest.mark.parametrize("batch", [96, 128, 130], ids=("block_aligned", "pow2", "ragged_tail"))
def test_decode_sized_forward_only_fuses_and_matches_reference(context_factory, batch):
    """A decode-sized forward must take the fused path, not the eager factor kernels.

    The batch sizes cover a block-aligned count, a power of two, and a count whose
    tail partially fills the final BLOCK_BATCH tile, which is what the runtime
    ``BATCH`` kernel argument masks off.
    """

    torch.manual_seed(2718)
    num_streams = 3
    stream_width = 64
    max_forget = 0.2
    # All are below _STREAMWISE_MIN_BATCH: realistic decode steps.
    residual_source = torch.randn(
        batch, num_streams * stream_width, device="cuda", dtype=torch.bfloat16
    )
    update_source = torch.randn(batch, stream_width, device="cuda", dtype=torch.bfloat16)
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda"))

    def run(residual, update):
        read = streamwise_sigmoid_read(residual, read_logits, num_streams)
        output = streamwise_sigmoid_writeback(
            residual,
            update + 0.125 * read,
            write_logits,
            num_streams,
            retention_logits=retention_logits,
            retention_max_forget=max_forget,
        )
        return read, output

    with InferenceMode.active(), context_factory():
        residual = residual_source.clone()
        update = update_source.clone()
        run(residual, update)  # Warm up the Triton JIT outside the profiled region.
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            read, output = run(residual, update)
        torch.cuda.synchronize()
        read_value = read.clone()
        output_value = output.clone()

    # The eager fallback materializes the factors with these ops; the fused
    # kernels form them in registers from the raw logits.
    event_names = {event.key for event in profile.key_averages()}
    forbidden = {"aten::sigmoid", "aten::matmul", "aten::mm", "aten::addcmul_", "aten::neg"}
    assert event_names.isdisjoint(forbidden), sorted(event_names & forbidden)

    reference_read = _reference_read(
        residual_source, torch.sigmoid(read_logits[:num_streams].float())
    )
    reference_output = _reference_writeback(
        residual_source,
        update_source + 0.125 * reference_read,
        2.0 * torch.sigmoid(write_logits[:num_streams].float()),
        1.0 - max_forget * torch.sigmoid(-retention_logits[:num_streams].float()),
    )
    assert _relative_l2(read_value, reference_read) <= 0.02
    assert _relative_l2(output_value, reference_output) <= 0.02


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize("mode", ["inference", "training"])
@pytest.mark.parametrize("stream_width", [65, 96, 127])
def test_fused_cuda_widths_below_column_tile_match_reference(stream_width, mode):
    """Widths between 64 and the 128-column tile that are not powers of two run fused.

    The dispatch accepts every width from 64, for a decode-sized inference forward and for
    training, whose backward kernels share the forward tile at these widths.
    """

    torch.manual_seed(1618)
    num_streams = 3
    max_forget = 0.2
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    write_logits = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 4.9, 5.0], device="cuda"))

    if mode == "inference":
        residual_source = torch.randn(
            33, num_streams * stream_width, device="cuda", dtype=torch.bfloat16
        )
        update_source = torch.randn(33, stream_width, device="cuda", dtype=torch.bfloat16)
        with InferenceMode.active(), torch.inference_mode():
            residual = residual_source.clone()
            update = update_source.clone()
            assert _can_use_streamwise_triton(
                residual, read_logits, num_streams, stream_width, enforce_training_limits=False
            )
            read = streamwise_sigmoid_read(residual, read_logits, num_streams)
            output = streamwise_sigmoid_writeback(
                residual,
                update,
                write_logits,
                num_streams,
                retention_logits=retention_logits,
                retention_max_forget=max_forget,
            )
            read_value = read.clone()
            output_value = output.clone()

        reference_read = _reference_read(
            residual_source, torch.sigmoid(read_logits[:num_streams].float())
        )
        reference_output = _reference_writeback(
            residual_source,
            update_source,
            2.0 * torch.sigmoid(write_logits[:num_streams].float()),
            1.0 - max_forget * torch.sigmoid(-retention_logits[:num_streams].float()),
        )
        torch.testing.assert_close(read_value, reference_read.detach())
        torch.testing.assert_close(output_value, reference_output.detach())
        return

    residual = torch.randn(256, num_streams * stream_width, device="cuda", dtype=torch.float32)
    update = torch.randn(256, stream_width, device="cuda", dtype=torch.float32)
    grad_output = torch.randn_like(residual)
    source_inputs = (residual, update, read_logits, write_logits, retention_logits)
    assert _can_use_streamwise_triton(residual, read_logits, num_streams, stream_width)
    fused_leaves = [value.detach().clone().requires_grad_() for value in source_inputs]
    reference_leaves = [value.detach().clone().requires_grad_() for value in source_inputs]

    fused_output, fused_gradients = _run_fused_cuda_case(*fused_leaves, grad_output)
    reference_output, reference_gradients = _run_reference_cuda_case(*reference_leaves, grad_output)

    assert type(fused_output.grad_fn).__name__ == "_StreamwiseSigmoidWritebackBackward"
    assert _relative_l2(fused_output, reference_output) <= 2.0e-5
    for index, (fused_gradient, reference_gradient) in enumerate(
        zip(fused_gradients, reference_gradients)
    ):
        assert _relative_l2(fused_gradient, reference_gradient) <= (2.0e-5 if index < 2 else 5.0e-4)
    for gradient in fused_gradients[2:]:
        assert torch.count_nonzero(gradient[num_streams:]) == 0


_INT32_FIT_ROWS = 2**31 // (2 * 8192)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
@pytest.mark.parametrize("op", ["read", "write"])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(33, id="small"),
        pytest.param(_INT32_FIT_ROWS, id="int32-fits", marks=pytest.mark.large),
        pytest.param(_INT32_FIT_ROWS + 1, id="int32-crosses", marks=pytest.mark.large),
    ],
)
def test_fused_forward_addresses_rows_past_int32_offsets(rows, op):
    """Forward-only reads and writes reach rows whose element offsets pass 2**31.

    With two 8192-wide streams, row 131,072 of the full-width stream starts at element 2**31.
    Inference lifts the training limits, so a batch of any size runs the fused kernels. The
    rows on both sides of the limit and the last row are checked against the reference.
    """

    num_streams, stream_width = 2, 8192
    row_elems = num_streams * stream_width
    needed = 3 * rows * row_elems * torch.bfloat16.itemsize + (1 << 30)
    if torch.cuda.mem_get_info()[0] < needed:
        pytest.skip(f"needs {needed / 2**30:.1f} GiB of free device memory")
    generator = torch.Generator(device="cuda").manual_seed(31)
    residual = torch.randn(
        rows, row_elems, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    update = torch.randn(
        rows, stream_width, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    read_logits = _padded_logits(torch.tensor([-0.8, -0.6], device="cuda"))
    write_logits = _padded_logits(torch.tensor([-0.01, 0.01], device="cuda"))
    retention_logits = _padded_logits(torch.tensor([4.8, 5.0], device="cuda"))
    first_past = 2**31 // row_elems
    sample = sorted({0, 1, first_past - 1, first_past, rows - 1} & set(range(rows)))

    with InferenceMode.active(), torch.inference_mode():
        if op == "read":
            output = streamwise_sigmoid_read(residual, read_logits, num_streams)
        else:
            output = streamwise_sigmoid_writeback(
                residual,
                update,
                write_logits,
                num_streams,
                retention_logits=retention_logits,
                retention_max_forget=0.2,
            )
        actual = output[sample].clone()
    del output

    if op == "read":
        reference = _reference_read(
            residual[sample], torch.sigmoid(read_logits[:num_streams].float())
        )
    else:
        reference = _reference_writeback(
            residual[sample],
            update[sample],
            2.0 * torch.sigmoid(write_logits[:num_streams].float()),
            1.0 - 0.2 * torch.sigmoid(-retention_logits[:num_streams].float()),
        )
    torch.testing.assert_close(actual, reference.detach())


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
def test_small_batch_training_forward_stays_eager_without_inference_mode():
    """Grad state must not change which kernel a training forward selects.

    Residual-stream recompute replays the forward under torch.no_grad() during
    backward. If the replay fused while the original grad-enabled forward did
    not, the recomputed activations would disagree with the ones backward was
    built on -- which is what broke the hybrid-block wide-residual replay test.
    """

    torch.manual_seed(31415)
    num_streams = 3
    stream_width = 64
    batch = 32  # Below _STREAMWISE_MIN_BATCH, as in the hybrid-block recompute test.
    residual = torch.randn(batch, num_streams * stream_width, device="cuda", dtype=torch.float32)
    read_logits = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))

    # Be explicit rather than relying on ambient state: StaticInferenceEngine sets
    # this flag without clearing it, and conftest's autouse fixture only clears it
    # after each test.
    InferenceMode.unset_active()

    # The training limits hold regardless of grad state.
    for grad_enabled in (True, False):
        with torch.set_grad_enabled(grad_enabled):
            assert not _can_use_streamwise_triton(
                residual, read_logits, num_streams, stream_width, enforce_training_limits=True
            )

    original = streamwise_sigmoid_read(residual, read_logits, num_streams)
    with torch.no_grad():
        streamwise_sigmoid_read(residual, read_logits, num_streams)  # warm up
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            replayed = streamwise_sigmoid_read(residual, read_logits, num_streams)
        torch.cuda.synchronize()

    # The eager fallback materializes the factors with aten ops; the fused kernel
    # forms them in registers. Seeing the aten ops proves the replay did not fuse.
    event_names = {event.key for event in profile.key_averages()}
    assert "aten::sigmoid" in event_names, sorted(event_names)

    torch.testing.assert_close(replayed, original.detach())


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_STREAMWISE_TRITON,
    reason="Direct streamwise Triton kernels require CUDA and Triton.",
)
def test_fused_cuda_primitive_mixed_read_write_profile_has_no_cast_kernel():
    """Eligible primitive read/write boundaries must not materialize an aten cast."""

    torch.manual_seed(7531)
    num_streams = 3
    stream_width = 256
    residual_source = torch.randn(
        2048, num_streams * stream_width, device="cuda", dtype=torch.float32
    )
    update_source = torch.randn(2048, stream_width, device="cuda", dtype=torch.bfloat16)
    read_logits_source = _padded_logits(torch.tensor([-0.8, -0.7, -0.6], device="cuda"))
    write_logits_source = _padded_logits(torch.tensor([-0.01, 0.0, 0.01], device="cuda"))
    grad_output = torch.randn_like(residual_source)

    def make_inputs():
        return tuple(
            source.detach().clone().requires_grad_()
            for source in (residual_source, update_source, read_logits_source, write_logits_source)
        )

    def run_case(residual, update, read_logits, write_logits):
        read = streamwise_sigmoid_read(
            residual, read_logits, num_streams, output_dtype=torch.bfloat16
        )
        output = streamwise_sigmoid_writeback(residual, update + read, write_logits, num_streams)
        assert type(read.grad_fn).__name__ == "_StreamwiseSigmoidReadBackward"
        assert type(output.grad_fn).__name__ == "_StreamwiseSigmoidWritebackBackward"
        return torch.autograd.grad(
            output, (residual, update, read_logits, write_logits), grad_output
        )

    run_case(*make_inputs())
    torch.cuda.synchronize()
    profiled_inputs = make_inputs()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        run_case(*profiled_inputs)
    torch.cuda.synchronize()

    event_names = {event.key for event in profile.key_averages()}
    assert "aten::_to_copy" not in event_names, sorted(event_names)
