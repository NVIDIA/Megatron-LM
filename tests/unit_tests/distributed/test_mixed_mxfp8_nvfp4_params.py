# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A model that stores some weights as MXFP8 and the rest as NVFP4.

This is an NVFP4 run (``fp4_param_gather``) in which a per-module recipe sets ``fp8_param``
for a few modules, together with ``reuse_grad_buf_for_mxfp8_param_ag``. The two formats are
synchronized differently:

- MXFP8 params keep their own quantized storage. Their all-gather moves BF16 values through
  the gradient buffer, and ``_post_param_sync`` casts the gathered values afterwards.
- NVFP4 params are mapped into a packed parameter buffer. The optimizer quantizes its shard
  into that buffer and the all-gather moves the NVFP4 bytes in place.

So the reuse is decided per buffer, not per run. The format predicates are mocked, as in
``TestNVFP4IndexMaps``, so none of this needs a GPU or Transformer Engine.
"""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer
from megatron.core.optimizer.param_layout import BufferKey

_PGB = 'megatron.core.distributed.param_and_grad_buffer'
_DISTOPT = 'megatron.core.optimizer.distrib_optimizer'


def _param(shape=(4, 4)):
    return torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))


def _is_one_of(params):
    return lambda tensor: any(tensor is param for param in params)


@contextmanager
def _storage_formats(mxfp8=(), nvfp4=(), fp8=()):
    """Make the buffer code see ``mxfp8`` / ``nvfp4`` as params stored in that format.

    ``fp8`` are params stored in another quantized format, such as a per-module tensorwise or
    blockwise override that sets ``fp8_param``.
    """
    with ExitStack() as stack:
        for name, params in (
            ('is_mxfp8tensor', mxfp8),
            ('is_nvfp4tensor', nvfp4),
            # In TE2 this checks QuantizedTensor, so it holds for every quantized format.
            ('is_float8tensor', tuple(mxfp8) + tuple(nvfp4) + tuple(fp8)),
        ):
            stack.enter_context(mock.patch(f'{_PGB}.{name}', side_effect=_is_one_of(params)))
        yield


def test_nvfp4_params_get_a_buffer_of_their_own():
    """All quantized formats report uint8 storage, but only NVFP4 keeps a packed param buffer.

    The other quantized formats (MXFP8 and per-module FP8 overrides) stay in one buffer, as
    without NVFP4 params next to them.
    """
    mxfp8, fp8, nvfp4, bf16 = _param(), _param(), _param(), _param()

    with _storage_formats(mxfp8=[mxfp8], nvfp4=[nvfp4], fp8=[fp8]):
        groups = pgb.group_params_for_buffers([mxfp8, fp8, nvfp4, bf16], grad_reduce_in_fp32=False)

    owner = {key: [id(param) for param in params] for key, (params, _) in groups.items()}
    assert owner == {
        BufferKey(torch.uint8, torch.bfloat16, False, False, is_nvfp4=False): [id(mxfp8), id(fp8)],
        BufferKey(torch.uint8, torch.bfloat16, False, False, is_nvfp4=True): [id(nvfp4)],
        BufferKey(torch.bfloat16, torch.bfloat16, False, False, is_nvfp4=False): [id(bf16)],
    }


def _make_buffer(param, *, mxfp8, nvfp4, fp8=(), fp4_param_gather=True):
    """Build the buffer of one quantized param under reuse_grad_buf_for_mxfp8_param_ag."""
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        fp4_param_gather=fp4_param_gather,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        bucket_size=None,
    )
    layout = DistributedOptimizer._compute_per_buffer_param_layout(
        [param], None, 1, ddp_config, [0]
    )
    dp_group = mock.MagicMock()
    dp_group.size.return_value = 1
    remap = SimpleNamespace()
    with ExitStack() as stack:
        stack.enter_context(_storage_formats(mxfp8=mxfp8, nvfp4=nvfp4, fp8=fp8))
        stack.enter_context(
            mock.patch(
                f'{_PGB}.get_nvfp4_rowwise_packed_shape',
                side_effect=lambda shape: torch.Size([shape[0], shape[1] // 2]),
            )
        )
        remap.nvfp4 = stack.enter_context(mock.patch(f'{_PGB}.modify_nvfp4_rowwise_storage'))
        remap.fp8 = stack.enter_context(mock.patch(f'{_PGB}.modify_underlying_storage'))
        stack.enter_context(mock.patch('torch.cuda.current_device', return_value='cpu'))
        buffer = pgb._ParamAndGradBuffer(
            ddp_config=ddp_config,
            param_dtype=torch.uint8,
            grad_dtype=torch.bfloat16,
            params_with_names=[(param, 'weight')],
            data_parallel_group=dp_group,
            bucket_size=None,
            param_to_name={param: 'weight'},
            gradient_scaling_factor=1.0,
            param_indices=[0],
            nccl_ub=False,
            pg_collection=mock.MagicMock(),
            param_layout=layout,
        )
    return buffer, remap


def test_nvfp4_param_keeps_its_packed_buffer_when_mxfp8_reuses_the_grad_buffer():
    """The reuse must not stop an NVFP4 param from being mapped into its param buffer."""
    param = _param((8, 8))
    buffer, remap = _make_buffer(param, mxfp8=[], nvfp4=[param])

    remap.nvfp4.assert_called_once()
    assert remap.nvfp4.call_args.args[0] is param
    assert buffer.param_data.dtype == torch.uint8
    # Two FP4 values per byte, and storage of its own: zeroing the grads leaves it alone.
    packed_start, packed_end, _ = buffer.nvfp4_packed_param_index_map[param]
    assert packed_end - packed_start == param.numel() // 2
    assert buffer.param_data.data_ptr() != buffer.grad_data.data_ptr()
    assert all(bucket.has_nvfp4_params for bucket in buffer.buckets)


def test_mxfp8_param_shares_the_grad_buffer_and_keeps_its_own_storage():
    param = _param((8, 8))
    buffer, remap = _make_buffer(param, mxfp8=[param], nvfp4=[])

    remap.fp8.assert_not_called()
    remap.nvfp4.assert_not_called()
    assert buffer.param_data.data_ptr() == buffer.grad_data.data_ptr()
    assert not any(bucket.has_nvfp4_params for bucket in buffer.buckets)


@pytest.mark.parametrize("fp4_param_gather", [False, True], ids=["mxfp8_run", "nvfp4_run"])
def test_fp8_override_alone_in_its_buffer_keeps_high_precision_staging(fp4_param_gather):
    """A per-module tensorwise/blockwise FP8 override that is the only quantized format in its
    buffer follows the reuse path like MXFP8: the optimizer stages its high-precision master
    values into the buffer and _post_param_sync quantizes them after the gather. A uint8
    buffer would truncate them (1.5 -> 1, -2.25 -> 254) before that quantization."""
    param = _param((8, 8))
    buffer, remap = _make_buffer(
        param, mxfp8=[], nvfp4=[], fp8=[param], fp4_param_gather=fp4_param_gather
    )

    remap.fp8.assert_not_called()
    assert buffer.param_data.data_ptr() == buffer.grad_data.data_ptr()
    assert buffer.param_data.is_floating_point()
    masters = torch.tensor([1.5, -2.25, 0.375, -0.0625], dtype=torch.float32)
    buffer.param_data[: masters.numel()].copy_(masters)
    torch.testing.assert_close(
        buffer.param_data[: masters.numel()].float(), masters, rtol=0, atol=0
    )


def test_post_param_sync_casts_mxfp8_and_leaves_nvfp4_bytes_in_place():
    """One bucket group, one bucket per format, grad-buffer reuse on."""
    mxfp8, nvfp4 = _param(), _param()
    mxfp8_bucket = SimpleNamespace(
        params=[mxfp8],
        param_data=torch.ones(16, dtype=torch.bfloat16),
        param_to_index={mxfp8: (0, 16)},
        has_nvfp4_params=False,
    )
    nvfp4_bucket = SimpleNamespace(
        params=[nvfp4],
        param_data=torch.ones(8, dtype=torch.uint8),
        param_to_index={nvfp4: (0, 16)},
        has_nvfp4_params=True,
    )
    group = SimpleNamespace(
        buckets=[nvfp4_bucket, mxfp8_bucket],
        ddp_config=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True),
        # A distributed-optimizer layout: one shard per data-parallel rank.
        num_optimizer_shards=2,
    )

    with (
        _storage_formats(mxfp8=[mxfp8], nvfp4=[nvfp4]),
        mock.patch(f'{_PGB}.copy_tensors_to_quantized_params') as cast,
        mock.patch(f'{_PGB}.post_all_gather_processing') as post,
    ):
        pgb._ParamAndGradBucketGroup._post_param_sync(group)

    # MXFP8: cast from the gathered BF16 values, then hand the buffer back to the grads.
    cast.assert_called_once()
    cast_params, cast_sources = cast.call_args.args
    assert [id(param) for param in cast_params] == [id(mxfp8)]
    assert cast_sources[0].numel() == 16
    assert not mxfp8_bucket.param_data.any()
    # NVFP4: the gathered bytes are the weights. Zeroing them would erase the weights.
    assert nvfp4_bucket.param_data.all()
    post.assert_called_once()
    assert [id(param) for param in post.call_args.args[0]] == [id(nvfp4)]


def _fake_buffer(name, param_dtype, param, num_buckets=1):
    return SimpleNamespace(
        params=[param],
        param_dtype=param_dtype,
        buckets=[f'{name}{i}' for i in range(num_buckets)],
        ddp_config=None,
        data_parallel_group=None,
        data_parallel_world_size=1,
        num_optimizer_shards=None,
    )


def test_partition_buckets_accepts_one_quantized_buffer_per_format():
    mxfp8, nvfp4, bf16 = _param(), _param(), _param()
    buffers = [
        _fake_buffer('mxfp8_', torch.uint8, mxfp8, num_buckets=2),
        _fake_buffer('nvfp4_', torch.uint8, nvfp4),
        _fake_buffer('bf16_', torch.bfloat16, bf16),
    ]

    with (
        _storage_formats(mxfp8=[mxfp8], nvfp4=[nvfp4]),
        mock.patch(
            f'{_PGB}._ParamAndGradBucketGroup', side_effect=lambda buckets, *_, **__: buckets
        ),
    ):
        groups = pgb.partition_buckets(buffers)
        # A second buffer of the same format would mean the grouping let one format split.
        with pytest.raises(AssertionError):
            pgb.partition_buckets(buffers + [_fake_buffer('dup_', torch.uint8, nvfp4)])

    # The non-quantized bucket joins the last quantized bucket, as with a single format.
    assert groups == [['mxfp8_0'], ['mxfp8_1'], ['nvfp4_0', 'bf16_0']]


def test_staging_for_the_reused_grad_buffer_skips_nvfp4_params():
    """An NVFP4 param buffer holds packed bytes: BF16 master values must not land there."""
    mxfp8, nvfp4 = _param(), _param()
    mxfp8_bucket = SimpleNamespace(param_data=torch.zeros(16, dtype=torch.bfloat16))
    nvfp4_bucket = SimpleNamespace(param_data=torch.zeros(8, dtype=torch.uint8))
    model_chunk = mock.MagicMock()
    optimizer = SimpleNamespace(
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        shard_fp32_from_float16_groups=[[torch.full((16,), 3.0), torch.full((16,), 5.0)]],
        model_float16_groups=[[nvfp4, mxfp8]],
        _get_model_param_range_map=lambda param: {
            "gbuf_world_in_bucket": SimpleNamespace(start=0, end=16)
        },
        model_param_gbuf_map={nvfp4: (0, None, 0), mxfp8: (1, None, 0)},
        buffers=[SimpleNamespace(buckets=[nvfp4_bucket]), SimpleNamespace(buckets=[mxfp8_bucket])],
        model_chunks=[model_chunk],
        _is_grouped_nvfp4_param=lambda param: False,
    )

    with mock.patch(f'{_DISTOPT}.is_nvfp4tensor', side_effect=_is_one_of([nvfp4])):
        DistributedOptimizer._copy_main_params_to_param_buffer(optimizer)

    assert not nvfp4_bucket.param_data.any()
    assert (mxfp8_bucket.param_data == 5.0).all()
    model_chunk.reset_param_sync_dispatch_state.assert_called_once()


@pytest.mark.parametrize("overlap_param_gather", [False, True])
def test_optimizer_step_quantizes_nvfp4_params_under_grad_buffer_reuse(overlap_param_gather):
    """The reuse defers MXFP8 staging to the training loop; NVFP4 must still follow the step."""
    optimizer = mock.MagicMock()
    optimizer.is_stub_optimizer = False
    optimizer.config.timers = None
    optimizer.config.reuse_grad_buf_for_mxfp8_param_ag = True
    optimizer.config.overlap_param_gather = overlap_param_gather

    MixedPrecisionOptimizer.step_with_ready_grads(optimizer)

    optimizer._quantize_nvfp4_model_params_from_main_params.assert_called_once()
    assert optimizer._copy_main_params_to_param_buffer.called == (not overlap_param_gather)
    optimizer._copy_main_params_to_model_params.assert_not_called()


def test_explicit_restaging_quantizes_nvfp4_before_staging_the_reused_buffer():
    optimizer = mock.MagicMock()
    optimizer.is_stub_optimizer = False
    optimizer.config.reuse_grad_buf_for_mxfp8_param_ag = True

    DistributedOptimizer._stage_model_params_from_main_params(optimizer)

    assert [call[0] for call in optimizer.method_calls] == [
        '_quantize_nvfp4_model_params_from_main_params',
        '_copy_main_params_to_param_buffer',
    ]


@pytest.mark.parametrize("fp8_recipe", ["delayed", "mxfp8", None])
def test_mxfp8_param_is_never_flat_viewed_by_the_optimizer(fp8_recipe):
    """In an NVFP4 run the run-wide fp8_recipe stays "delayed", yet these params are MXFP8.

    Taking ``view(-1)`` of one dequantizes it into a BF16 copy that nothing reads.
    """
    mxfp8, delayed_fp8 = _param(), _param()

    with (
        mock.patch(f'{_DISTOPT}.is_mxfp8tensor', side_effect=_is_one_of([mxfp8])),
        mock.patch(f'{_DISTOPT}.is_float8tensor', side_effect=_is_one_of([mxfp8, delayed_fp8])),
    ):
        assert DistributedOptimizer._model_param_has_no_flat_view(mxfp8, fp8_recipe)
        # Delayed-scaling FP8 tensors do share viewable storage; that case is unchanged.
        assert DistributedOptimizer._model_param_has_no_flat_view(delayed_fp8, fp8_recipe) == (
            fp8_recipe != "delayed"
        )


class _Linear(torch.nn.Module):
    """A layer with one weight and, optionally, a per-module quantization recipe."""

    def __init__(self, *, recipe=None, gtp=True):
        super().__init__()
        self.weight = _param()
        self.weight.is_gtp_weight_remat = gtp
        if recipe is not None:
            self.te_quant_params = SimpleNamespace(
                training_recipe=SimpleNamespace(
                    fp8_quantization_recipe=recipe, fp4_quantization_recipe=None
                )
            )


def test_gtp_weights_quantized_only_at_compute_are_reported():
    """Only a GTP weight left in high precision by a quantized per-module recipe qualifies."""
    model = torch.nn.Module()
    model.bf16_stored = _Linear(recipe="mxfp8")
    model.mxfp8_stored = _Linear(recipe="mxfp8")
    model.bf16_recipe = _Linear(recipe=None)
    model.bf16_recipe.te_quant_params = SimpleNamespace(
        training_recipe=SimpleNamespace(fp8_quantization_recipe=None, fp4_quantization_recipe=None)
    )
    model.no_recipe = _Linear()
    model.not_gtp = _Linear(recipe="mxfp8", gtp=False)

    with _storage_formats(mxfp8=[model.mxfp8_stored.weight]):
        names = DistributedDataParallel._gtp_weights_quantized_only_at_compute(model)

    assert names == ["bf16_stored.weight"]


def _ddp_config(**overrides):
    fields = dict(
        fp8_param_gather=False,
        fp4_param_gather=False,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        use_distributed_optimizer=True,
        use_megatron_fsdp=False,
        grad_buffer_offload=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_grad_buffer_reuse_is_accepted_next_to_nvfp4_params():
    model_config = SimpleNamespace(moe_virtual_expert_load_balance=False, fp8=None)

    DistributedDataParallel._validate_config(
        model_config, _ddp_config(fp4_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=True)
    )
    with pytest.raises(AssertionError):
        DistributedDataParallel._validate_config(
            model_config, _ddp_config(reuse_grad_buf_for_mxfp8_param_ag=True)
        )


def test_mxfp8_params_next_to_nvfp4_require_grad_buffer_reuse():
    """Without the reuse nothing would ever refresh the MXFP8 weights from their masters."""
    mxfp8, nvfp4 = _param(), _param()
    groups = {
        BufferKey(torch.uint8, torch.bfloat16, False): ([mxfp8], [0]),
        BufferKey(torch.uint8, torch.bfloat16, False, is_nvfp4=True): ([nvfp4], [1]),
    }
    nvfp4_only = {key: value for key, value in groups.items() if key.is_nvfp4}

    with _storage_formats(mxfp8=[mxfp8], nvfp4=[nvfp4]):
        with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag"):
            DistributedDataParallel._validate_buffer_storage_formats(
                _ddp_config(fp4_param_gather=True), groups
            )
        DistributedDataParallel._validate_buffer_storage_formats(
            _ddp_config(fp4_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=True), groups
        )
        DistributedDataParallel._validate_buffer_storage_formats(
            _ddp_config(fp4_param_gather=True), nvfp4_only
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_post_gather_mxfp8_cast_replays_bit_exactly():
    """The cast that _post_param_sync runs on staged BF16 values, with real TE MXFP8 storage.

    The same staged values give the same quantized bytes and scales on every replay, into the
    same storage, and new master values are picked up by the next replay.
    """
    te = pytest.importorskip("transformer_engine.pytorch")
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.fp8_utils import copy_tensors_to_quantized_params

    available, reason = te.fp8.FP8GlobalStateManager.is_mxfp8_available()
    if not available:
        pytest.skip(reason)
    generator = torch.Generator(device="cuda").manual_seed(0)
    masters = torch.randn(128, 256, device="cuda", generator=generator)
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    param = torch.nn.Parameter(quantizer(torch.zeros_like(masters, dtype=torch.bfloat16)))

    def cast(values):
        staged = values.to(torch.bfloat16).view(-1)
        copy_tensors_to_quantized_params([param], [staged])
        torch.cuda.synchronize()
        return param._rowwise_data.clone(), param._rowwise_scale_inv.clone()

    data_ptr = param._rowwise_data.data_ptr()
    first = cast(masters)
    for _ in range(3):
        replay = cast(masters)
        assert all(torch.equal(a, b) for a, b in zip(first, replay))
    assert param._rowwise_data.data_ptr() == data_ptr

    updated = masters * -1.5 + 0.25
    changed = cast(updated)
    assert not torch.equal(changed[0], first[0])
    expected = quantizer(updated.to(torch.bfloat16))
    assert torch.equal(changed[0], expected._rowwise_data)
    assert torch.equal(changed[1], expected._rowwise_scale_inv)
