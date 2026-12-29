# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Parameter readiness: ``ensure_params_ready`` and DDP's ``_BucketParamReadyCallback``.

The GPU test in ``generalized_tensor_parallel/`` runs one configuration: healthy DDP, pre-hooks
enabled, ``align_param_gather=False``. These cover the branches it never exercises --
``align_param_gather=True``, pre-hooks removed mid-sequence, a collected DDP or bucket group,
CUDA-graph capture deferral, and out-of-order bucket dedup -- which would be contrived to set up
on real GPUs.
"""

from types import SimpleNamespace

import pytest
import torch

import megatron.core.distributed.distributed_data_parallel as ddp_module
from megatron.core.distributed.distributed_data_parallel import (
    DistributedDataParallel,
    _BucketParamReadyCallback,
)
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV1
from megatron.core.transformer import hyper_connection
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.experimental_attention_variant import csa
from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention
from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR, ensure_params_ready


class _FakeBucketGroup:
    def __init__(self):
        self.finished = []
        self.param_gather_dispatched = False
        self.param_gather_handle = None

    def finish_param_sync(self, skip_next_bucket_dispatch=False):
        self.finished.append(skip_next_bucket_dispatch)
        self.param_gather_dispatched = True
        self.param_gather_handle = None


def _fake_ddp(align_param_gather=False, hooks_enabled=True):
    ddp = object.__new__(DistributedDataParallel)
    ddp.ddp_config = SimpleNamespace(align_param_gather=align_param_gather)
    ddp.overlap_param_gather_with_optimizer_step = False
    ddp.remove_forward_pre_hook_handles = {object(): object()} if hooks_enabled else {}
    return ddp


class TestParamReadinessProtocol:
    def test_no_marker_is_a_noop(self):
        """A parameter no backend owns must be readable without any callback."""
        param = torch.nn.Parameter(torch.zeros(2))
        assert not hasattr(param, PARAM_READY_CALLBACK_ATTR)
        ensure_params_ready([param])  # must not raise

    def test_callbacks_are_deduplicated_per_bucket(self):
        """Backends share one callback per bucket, so it must fire once per call, in order."""
        calls = []
        shared = lambda: calls.append("shared")  # noqa: E731
        other = lambda: calls.append("other")  # noqa: E731

        first, second, third = (torch.nn.Parameter(torch.zeros(1)) for _ in range(3))
        setattr(first, PARAM_READY_CALLBACK_ATTR, shared)
        setattr(second, PARAM_READY_CALLBACK_ATTR, shared)
        setattr(third, PARAM_READY_CALLBACK_ATTR, other)
        plain = torch.nn.Parameter(torch.zeros(1))

        ensure_params_ready([first, second, plain, first, third])

        assert calls == ["shared", "other"]


class TestBucketParamReadiness:
    """Each test must hold a strong reference to the fake DDP.

    The callback stores DDP weakly, so letting ``_fake_ddp()`` stay a temporary would collect it
    immediately and make every callback early-return -- turning these into vacuous passes.
    """

    def test_cuda_graph_capture_defers_publication_until_replay(self, monkeypatch):
        ddp = _fake_ddp()
        bucket_group = _FakeBucketGroup()
        ready_callback = _BucketParamReadyCallback(ddp, bucket_group)
        param = torch.nn.Parameter(torch.zeros(1))
        setattr(param, PARAM_READY_CALLBACK_ATTR, ready_callback)
        capturing = [True]
        monkeypatch.setattr(ddp_module, "is_graph_capturing", lambda: capturing[0])

        ensure_params_ready([param])
        assert bucket_group.finished == []
        assert not bucket_group.param_gather_dispatched

        capturing[0] = False
        ensure_params_ready([param])
        assert bucket_group.finished == [False]
        assert bucket_group.param_gather_dispatched

    def test_cuda_graph_capture_defers_publication(self, monkeypatch):
        ddp = _fake_ddp()
        bucket_group = _FakeBucketGroup()
        ready_callback = _BucketParamReadyCallback(ddp, bucket_group)
        capturing = [True]
        monkeypatch.setattr(ddp_module, "is_graph_capturing", lambda: capturing[0])

        ready_callback()
        assert bucket_group.finished == []

        capturing[0] = False
        ready_callback()
        assert bucket_group.finished == [False]

    def test_publishes_once_then_is_idempotent(self):
        ddp = _fake_ddp()
        bucket_group = _FakeBucketGroup()
        ready_callback = _BucketParamReadyCallback(ddp, bucket_group)

        ready_callback()
        assert bucket_group.finished == [False]

        # Already published this iteration: no second collective.
        ready_callback()
        assert bucket_group.finished == [False]

    def test_in_flight_gather_is_drained(self):
        ddp = _fake_ddp()
        bucket_group = _FakeBucketGroup()
        bucket_group.param_gather_dispatched = True
        bucket_group.param_gather_handle = object()

        _BucketParamReadyCallback(ddp, bucket_group)()
        assert bucket_group.finished == [False]

    def test_align_param_gather_skips_next_bucket_dispatch(self):
        ddp = _fake_ddp(align_param_gather=True)
        bucket_group = _FakeBucketGroup()
        _BucketParamReadyCallback(ddp, bucket_group)()
        assert bucket_group.finished == [True]

    def test_disabled_forward_hooks_do_not_start_a_gather(self):
        """With the pre-hooks removed the caller drives param sync; starting one here could
        gather into a buffer it is actively using."""
        ddp = _fake_ddp(hooks_enabled=False)
        bucket_group = _FakeBucketGroup()
        _BucketParamReadyCallback(ddp, bucket_group)()
        assert bucket_group.finished == []

    def test_in_flight_gather_is_drained_even_with_hooks_disabled(self):
        """``disable_forward_pre_hook(param_sync=False)`` leaves hooks removed without a force
        sync, so an outstanding all-gather still has to be drained before the buffer is read --
        but without chaining the next bucket's dispatch, which is the caller's schedule now."""
        ddp = _fake_ddp(hooks_enabled=False)
        bucket_group = _FakeBucketGroup()
        bucket_group.param_gather_dispatched = True
        bucket_group.param_gather_handle = object()

        _BucketParamReadyCallback(ddp, bucket_group)()
        assert bucket_group.finished == [True]  # drained, next dispatch skipped

    def test_dead_bucket_group_is_a_noop(self):
        """The bucket group is held weakly so the callback, which lives on parameters that
        outlive DDP, cannot retain the bucket-group graph."""
        ddp = _fake_ddp()
        ready_callback = _BucketParamReadyCallback(ddp, _FakeBucketGroup())
        assert ready_callback._bucket_group() is None
        ready_callback()  # must not raise

    def test_dead_ddp_is_a_noop(self):
        """The callback holds DDP weakly, so a collected DDP must not resurrect work."""
        bucket_group = _FakeBucketGroup()
        ready_callback = _BucketParamReadyCallback(_fake_ddp(), bucket_group)
        # No strong reference above, so the referent is already gone.
        assert ready_callback._ddp() is None
        ready_callback()
        assert bucket_group.finished == []


class TestDSAFineGrainedReadiness:
    def test_fp32_projection_gathers_at_called_dsattention_boundary(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            dsa_kernel_backend="none",
            dsa_indexer_weights_proj_use_quantization=False,
            dsa_indexer_weights_proj_output_dtype="fp32",
        )

        recurse_types = FullyShardedDataParallelV1._fine_grained_recurse_module_types(
            config, DistributedDataParallelConfig()
        )

        assert DSAttention in recurse_types

    def test_bf16_projection_keeps_leaf_level_gather(self):
        config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=1)

        recurse_types = FullyShardedDataParallelV1._fine_grained_recurse_module_types(
            config, DistributedDataParallelConfig()
        )

        assert DSAttention not in recurse_types


class _StopAtReadiness(Exception):
    pass


def _stop_at_readiness(monkeypatch, module):
    """Replace ``module.ensure_params_ready`` with a recorder that ends the call there."""
    calls = []

    def ensure_params_ready(params):
        calls.append(list(params))
        raise _StopAtReadiness

    monkeypatch.setattr(module, "ensure_params_ready", ensure_params_ready)
    return calls


class TestReadsOutsideForwardPublishFirst:
    """Call sites that read a parameter without calling its owning module must publish it first.

    The owning module's forward pre-hook is what waits for an overlapped all-gather, so a read
    that bypasses ``__call__`` would otherwise see the pre-update values. Each test stops at the
    readiness call; without it the method runs on into the stub and fails differently.
    """

    def test_mhc_projection_publishes_mapping_proj(self, monkeypatch):
        weight = torch.nn.Parameter(torch.zeros(1))
        stub = SimpleNamespace(mapping_proj=SimpleNamespace(weight=weight))
        calls = _stop_at_readiness(monkeypatch, hyper_connection)

        with pytest.raises(_StopAtReadiness):
            hyper_connection.HyperConnectionModule._projection_and_get_norm(
                stub, torch.zeros(2, 1, 4)
            )

        assert len(calls) == 1 and len(calls[0]) == 1 and calls[0][0] is weight

    def test_fused_mhc_mappings_publish_mapping_proj_before_kernel(self, monkeypatch):
        def fused_kernel(*args, **kwargs):
            raise AssertionError("fused kernel read mapping_proj.weight before it was published")

        weight = torch.nn.Parameter(torch.zeros(1))
        stub = SimpleNamespace(
            mapping_proj=SimpleNamespace(weight=weight),
            _proj_rms_compute_h_op=fused_kernel,
            n=2,
            hidden_size=2,
        )
        calls = _stop_at_readiness(monkeypatch, hyper_connection)

        with pytest.raises(_StopAtReadiness):
            hyper_connection.HyperConnectionModule.compute_mappings(stub, torch.zeros(2, 1, 4))

        assert len(calls) == 1 and len(calls[0]) == 1 and calls[0][0] is weight

    def test_compressor_context_parallel_path_publishes_ape(self, monkeypatch):
        ape = torch.nn.Parameter(torch.zeros(1))
        calls = _stop_at_readiness(monkeypatch, csa)

        with pytest.raises(_StopAtReadiness):
            csa.Compressor._forward_thd_cp(
                SimpleNamespace(ape=ape),
                torch.zeros(1),
                boundary_hidden=None,
                cu_seqlens=None,
                layout=None,
                max_seqlen_q=0,
            )

        assert len(calls) == 1 and len(calls[0]) == 1 and calls[0][0] is ape


def test_packed_compressor_uses_updated_ape(monkeypatch):
    """A direct forward_packed call must pool with the gathered positional bias."""
    ape = torch.nn.Parameter(torch.zeros(2, 1))
    updated = torch.tensor([[1.0], [3.0]]).log()
    setattr(ape, PARAM_READY_CALLBACK_ATTR, lambda: ape.data.copy_(updated))
    # Isolate pooling from RoPE; the real pooling and parameter readiness paths run.
    monkeypatch.setattr(csa, "_apply_unfused_rope", lambda x, *args, **kwargs: x)
    module = SimpleNamespace(
        ape=ape,
        compress_ratio=2,
        _project=lambda x: (x, torch.zeros_like(x)),
        overlap=False,
        norm=torch.nn.Identity(),
        config=SimpleNamespace(apply_rope_fusion=False),
        rotary_pos_emb=lambda *args, **kwargs: torch.zeros(2, 1, 1, 1),
        head_dim=1,
        qk_pos_emb_head_dim=0,
        pg_collection=SimpleNamespace(cp=None),
        rotate=False,
    )
    output = csa.Compressor.forward_packed(
        module,
        torch.tensor([1.0, 3.0, 5.0, 7.0]).reshape(4, 1, 1),
        torch.tensor([0, 4], dtype=torch.int32),
        max_seqlen_q=2,
        compressed_group_ids=torch.tensor([0, 1]),
        compressed_position_ids=torch.tensor([0, 1]),
    )

    torch.testing.assert_close(output, torch.tensor([2.5, 6.5]).reshape(2, 1, 1))


class TestFusedQKNormRoPEFineGrainedReadiness:
    def test_fused_qk_norm_rope_gathers_at_called_self_attention_boundary(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            qk_layernorm=True,
            fused_single_qkv_rope=True,
        )

        recurse_types = FullyShardedDataParallelV1._fine_grained_recurse_module_types(
            config, DistributedDataParallelConfig()
        )

        assert SelfAttention in recurse_types

    def test_unfused_qk_norm_keeps_leaf_level_gather(self):
        config = TransformerConfig(
            num_layers=1, hidden_size=16, num_attention_heads=1, qk_layernorm=True
        )

        recurse_types = FullyShardedDataParallelV1._fine_grained_recurse_module_types(
            config, DistributedDataParallelConfig()
        )

        assert SelfAttention not in recurse_types


class TestHyperConnectionReadiness:
    def test_mapping_projection_is_published_before_it_is_read(self):
        """compute_mappings reads mapping_proj.weight without calling mapping_proj."""
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            enable_mhc_connections=True,
            mhc_num_residual_streams=2,
            mhc_sinkhorn_iterations=2,
        )
        module = HyperConnectionModule(config=config, layer_number=1)
        weight = module.mapping_proj.weight
        published = weight.detach().clone()
        with torch.no_grad():
            weight.fill_(float("nan"))
        calls = []

        def publish():
            with torch.no_grad():
                weight.copy_(published)
            calls.append("mapping_proj")

        setattr(weight, PARAM_READY_CALLBACK_ATTR, publish)
        mappings = module.compute_mappings(torch.randn(3, 2, 2 * config.hidden_size))

        assert calls == ["mapping_proj"]
        assert all(torch.isfinite(mapping).all() for mapping in mappings)
