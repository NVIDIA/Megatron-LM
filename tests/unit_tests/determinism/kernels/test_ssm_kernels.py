# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the in-repo SSM Triton kernels (``megatron/core/ssm/ops/``) and the
gated-delta-net code paths.

The Mamba training mixer is covered by ``correctness/test_ssm_conv1d.py``; this module drives
the kernels Megatron ships itself: the Mamba2 varlen chunked scan (``ssd_*`` kernels behind
``mamba_chunk_scan_combined_varlen``), the cuDNN Mamba-2 training op behind
``mamba_kernel_backend='cudnn'``, the decode-time ``selective_state_update`` and
``causal_conv1d_update``, the ReplaySSM speculative-decode kernels, the varlen causal conv,
the Gated Delta Product varlen chunk scan
(``gdp/*`` kernels) and its decode kernels -- single-token and speculative, where a step
carries several draft tokens and the kernels snapshot the conv and recurrent state after
each of them -- and the torch gated-delta-rule path that ``--deterministic-mode`` selects
instead of FLA.

The cuDNN GDP training dispatch is replayed with forward/backward for CP=1 and packed
CP=4, including the CP adapter's summary preparation and saved-context reuse.

Autotuning is the mechanism that can break replay here: ``megatron.core.tuning`` pins a
single config, while ``ops/common/determinism.py`` selects a zero-initialised, ordered-sum
workspace when the explicit deterministic policy (or ``torch.use_deterministic_algorithms``) is on.
Each kernel is replayed in that mode, including with Triton's autotune cache enabled.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.ssm import mamba_mixer as mamba_mixer_module
from megatron.core.ssm.ops.common import determinism as ssm_determinism
from megatron.core.ssm.ops.mamba2.cudnn_ssd import (
    cudnn_mamba2_unsupported_reason,
    cudnn_mamba_split_conv1d_scan_combined,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.tuning import autotune_configs, choice_log
from megatron.core.tuning import policy as tuning_policy
from tests.unit_tests.determinism.correctness.test_ssm_conv1d import (
    _build_mixer,
    requires_deterministic_conv1d,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)
from tests.unit_tests.test_utilities import Utils

try:
    import triton  # noqa: F401

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
)


@pytest.mark.parametrize("backend", ["torch", "transformer_engine"])
def test_gdn_chunkwise_cp_requires_supported_backend(backend):
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    module = SimpleNamespace(
        cp_size=2, config=SimpleNamespace(linear_cp_mode="chunkwise", gdn_kernel_backend=backend)
    )
    with pytest.raises(ValueError, match="requires FLA"):
        GatedDeltaNet._setup_variant_attrs(module)


@pytest.fixture
def chunkwise_gdn_pair():
    """The real CP2 FLA dispatch and a CP1 reference with identical weights."""
    pytest.importorskip("fla.ops.cp")
    if Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("Requires an even GPU world size for CP2")
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_gated_delta_net_module_spec,
    )
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.transformer import TransformerConfig

    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        seeded()
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_conv_kernel_dim=2,
            context_parallel_size=2,
            linear_cp_mode="chunkwise",
            gdn_kernel_backend="fla",
            activation_func=torch.nn.functional.silu,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
        )
        spec = get_gated_delta_net_module_spec(config)

        def build(pg):
            return (
                GatedDeltaNet(config, spec.submodules, layer_number=1, pg_collection=pg)
                .cuda()
                .bfloat16()
            )

        local = build(groups)
        reference = build(ProcessGroupCollection(tp=groups.tp, cp=groups.tp, tp_cp=groups.tp))
        reference.load_state_dict(local.state_dict())
        cu = torch.tensor([0, 37, 128], device="cuda", dtype=torch.int32)
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=91,
            max_seqlen_kv=91,
            cp_partition_mode="contiguous",
        )
        full = torch.sin(torch.arange(128 * 128, device="cuda").float() / 31)
        full = full.reshape(128, 1, 128).bfloat16().requires_grad_()
        shard = full.detach().chunk(2)[groups.cp.rank()].clone().requires_grad_()
        yield local, reference, shard, full, params, groups
    finally:
        Utils.destroy_model_parallel()


def test_fla_chunkwise_cp_unaligned_documents(chunkwise_gdn_pair):
    """Documents may cross contiguous rank boundaries; outputs and gradients match CP1."""
    local, reference, shard, full, params, groups = chunkwise_gdn_pair
    actual, _ = local(shard, attention_mask=None, packed_seq_params=params)
    expected, _ = reference(full, attention_mask=None, packed_seq_params=params)
    (actual.float().square().sum() / expected.numel()).backward()
    expected.float().square().mean().backward()
    for parameter in local.parameters():
        if parameter.grad is not None:
            torch.distributed.all_reduce(parameter.grad, group=groups.cp)
    rank = groups.cp.rank()
    torch.testing.assert_close(actual, expected.chunk(2)[rank], atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(shard.grad, full.grad.chunk(2)[rank], atol=5e-3, rtol=5e-3)
    for name, parameter in local.named_parameters():
        torch.testing.assert_close(
            parameter.grad,
            reference.get_parameter(name).grad,
            atol=5e-3,
            rtol=5e-3,
            msg=lambda msg: f"{name}: {msg}",
        )


def test_fla_chunkwise_cp_replays_fwd_bwd(chunkwise_gdn_pair):
    """Replay the distributed convolution and recurrence, including all parameter grads."""
    local, _, shard, _, params, _ = chunkwise_gdn_pair
    assert_module_replays_bit_exact(
        local,
        dict(hidden_states=shard, attention_mask=None, packed_seq_params=params),
        replays=3,
        what="FLA chunkwise CP2 convolution and recurrence",
    )


@pytest.fixture(autouse=True)
def ssm_deterministic(monkeypatch):
    """Pin the SSM autotuner / workspace path like ``--deterministic-mode`` does."""
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)


def _autotuner(kernel):
    """The ``Autotuner`` under ``kernel``; ``@triton.heuristics`` wraps it in another object."""
    from triton.runtime.autotuner import Autotuner

    while not isinstance(kernel, Autotuner):
        kernel = kernel.fn
    return kernel


def _forbid_benchmarks(monkeypatch, *tuners, cache_results=False):
    """Fail if any tuner times a config, including through Triton's autotune disk cache."""

    def forbid_benchmark(*args, **kwargs):
        raise AssertionError("deterministic SSM execution benchmarked a config")

    for tuner in tuners:
        # Training imports these kernels before determinism is enabled, so they keep every
        # candidate and only the runtime adapter stands between them and timed selection.
        assert len(tuner.configs) > 1, "expected the full candidate list at import"
        monkeypatch.setattr(tuner, "_bench", forbid_benchmark)
        # Triton < 3.4 has no autotune disk cache.
        monkeypatch.setattr(tuner, "cache_results", cache_results, raising=False)


def _assert_pinned(*tuners):
    for tuner in tuners:
        name = tuner.base_fn.__name__
        choices = [value for key, value in choice_log().items() if f".{name}|" in key]
        assert choices and all(value.endswith(";pinned") for value in choices), choices


# --- Mamba2 --------------------------------------------------------------------------------


@pytest.mark.parametrize("mixer_type", ["mamba", "gdp"])
@pytest.mark.single_rank
def test_mixer_rmsnorm_gamma_replays(mixer_type):
    """Actual mixer constructors mark gamma without changing gated norm forward/backward."""
    if mamba_mixer_module.mamba_chunk_scan_combined is None:
        pytest.skip("needs mamba_ssm")
    if mixer_type == "gdp":
        from tests.unit_tests.ssm.test_gated_delta_product import HAVE_GDP_DEPS
        from tests.unit_tests.ssm.test_gated_delta_product import _build_mixer as build_gdp
        from tests.unit_tests.ssm.test_gated_delta_product import _make_config

        if not HAVE_GDP_DEPS:
            pytest.skip("needs GDP dependencies")

    seeded()
    try:
        if mixer_type == "mamba":
            mixer = _build_mixer(deterministic_mode=False)
        else:
            Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
            model_parallel_cuda_manual_seed(123)
            mixer = build_gdp(_make_config([]))
        norm = mixer.norm
        assert norm.weight.is_rmsnorm_weight
        x = torch.randn(
            4096, 2, norm.weight.numel(), device="cuda", dtype=norm.weight.dtype, requires_grad=True
        )
        gate = torch.randn_like(x, requires_grad=True)
        assert_module_replays_bit_exact(
            norm, (x, gate), replays=3, contention=True, what=f"{mixer_type} RMSNorm gamma"
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("clamp_value", [None, 2.0])
@pytest.mark.single_rank
def test_gdp_gating_replays(clamp_value):
    """GDP's beta and log-decay gating, with and without the optional decay clamp."""
    from tests.unit_tests.ssm.test_gated_delta_product import HAVE_GDP_DEPS
    from tests.unit_tests.ssm.test_gated_delta_product import _build_mixer as build_gdp
    from tests.unit_tests.ssm.test_gated_delta_product import _make_config

    if not HAVE_GDP_DEPS:
        pytest.skip("needs GDP dependencies")

    seeded()
    try:
        Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
        model_parallel_cuda_manual_seed(123)
        config = _make_config([])
        config.gdp_g_clamp_value = clamp_value
        mixer = build_gdp(config)
        runtime_cp = mixer._resolve_runtime_cp(None)
        width = runtime_cp.nheads * (mixer.num_householder + 1)
        # Wide logits so some decays fall below the clamp and its gradient mask is exercised.
        ba = (8 * torch.randn(2, 4096, width, device="cuda")).to(torch.bfloat16)
        ba.requires_grad_(True)
        assert_replays_bit_exact(
            lambda ba: mixer._compute_gating(ba, runtime_cp=runtime_cp),
            (ba,),
            replays=3,
            contention=True,
            what=f"GDP gating (clamp {clamp_value})",
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_mamba_chunk_scan_combined_varlen_replays():
    from megatron.core.ssm.ops.mamba2.ssd_combined import mamba_chunk_scan_combined_varlen

    seeded()
    seqlen, nheads, headdim, ngroups, dstate, chunk = 4096, 32, 64, 1, 128, 256
    nchunks = seqlen // chunk
    x = torch.randn(seqlen, nheads, headdim, device="cuda", dtype=torch.bfloat16)
    dt = torch.rand(seqlen, nheads, device="cuda") * 0.1
    A = -torch.rand(nheads, device="cuda") - 1.0
    B = torch.randn(seqlen, ngroups, dstate, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(seqlen, ngroups, dstate, device="cuda", dtype=torch.bfloat16)
    D = torch.randn(nheads, device="cuda")
    dt_bias = torch.rand(nheads, device="cuda")
    cu_chunk_seqlens = torch.arange(0, seqlen + 1, chunk, dtype=torch.int32, device="cuda")
    # Two sequences of eight chunks each.
    last_chunk_indices = torch.tensor(
        [nchunks // 2 - 1, nchunks - 1], dtype=torch.int64, device="cuda"
    )
    seq_idx = torch.repeat_interleave(
        torch.arange(2, dtype=torch.int32, device="cuda"), nchunks // 2
    )
    out = torch.empty_like(x)

    def fn(x, dt, A, B, C, D, dt_bias, out):
        states = mamba_chunk_scan_combined_varlen(
            x,
            dt,
            A,
            B,
            C,
            chunk,
            cu_chunk_seqlens,
            last_chunk_indices,
            seq_idx,
            out,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
        )
        return out, states

    assert_replays_bit_exact(
        fn,
        (x, dt, A, B, C, D, dt_bias, out),
        replays=4,
        backward=False,
        what="mamba_chunk_scan_combined_varlen",
    )


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "batch-invariant"])
@pytest.mark.parametrize("packed", [False, True], ids=["batched", "packed"])
@pytest.mark.single_rank
def test_cudnn_mamba_split_conv1d_scan_combined_replays(monkeypatch, packed, batch_invariant):
    """The ``mamba_kernel_backend='cudnn'`` training op: conv, cuDNN scan and their backward.

    The dt_bias, A and D gradients reduce over every token, and the conv weight and bias
    gradients over ``batch * ceil(seqlen / 128)`` blocks, so the shapes put many blocks on each.
    """
    reason = cudnn_mamba2_unsupported_reason(64, 128)
    if reason is not None:
        pytest.skip(reason)
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    seeded()
    batch, seqlen = (1, 8192) if packed else (2, 4096)
    nheads, headdim, ngroups, dstate, d_conv = 32, 64, 4, 128, 4
    d_inner = nheads * headdim
    conv_dim = d_inner + 2 * ngroups * dstate
    zxBCdt = torch.randn(
        batch, seqlen, d_inner + conv_dim + nheads, device="cuda", dtype=torch.bfloat16
    )
    conv1d_weight = (0.5 * torch.randn(conv_dim, d_conv, device="cuda")).to(torch.bfloat16)
    conv1d_bias = (0.1 * torch.randn(conv_dim, device="cuda")).to(torch.bfloat16)
    dt_bias = torch.rand(nheads, device="cuda") - 4.0
    A = -torch.rand(nheads, device="cuda") - 1.0
    D = torch.randn(nheads, device="cuda").to(torch.bfloat16)
    for t in (zxBCdt, conv1d_weight, conv1d_bias, dt_bias, A, D):
        t.requires_grad_(True)
    if packed:
        cu_seqlens = torch.tensor([0, 1000, 3000, 6500, seqlen], dtype=torch.int32, device="cuda")
        seq_idx = torch.repeat_interleave(
            torch.arange(4, dtype=torch.int32, device="cuda"), cu_seqlens.diff()
        ).unsqueeze(0)
    else:
        cu_seqlens = torch.arange(0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device="cuda")
        seq_idx = None
    dy = torch.randn(batch, seqlen, d_inner, device="cuda", dtype=torch.bfloat16)

    def fn(zxBCdt, conv1d_weight, conv1d_bias, dt_bias, A, D):
        return cudnn_mamba_split_conv1d_scan_combined(
            zxBCdt,
            conv1d_weight,
            conv1d_bias,
            dt_bias,
            A,
            D,
            cu_seqlens,
            headdim,
            ngroups,
            seq_idx=seq_idx,
            batch_invariant=batch_invariant,
        )

    assert_replays_bit_exact(
        fn,
        (zxBCdt, conv1d_weight, conv1d_bias, dt_bias, A, D),
        replays=4,
        grad_outputs={"out": dy},
        contention=True,
        what=f"cudnn_mamba_split_conv1d_scan_combined ({'packed' if packed else 'batched'})",
    )


@pytest.mark.single_rank
def test_batch_invariant_decode_step_replays():
    """One buffered batch-invariant decode step (chunk scan in target-rows mode, gated by the
    current token's z) replays bit-exact, including a slot that crosses a chunk boundary."""
    from megatron.core.ssm.ops.mamba2.batch_invariant_decode import (
        BatchInvariantDecodeBuffers,
        batch_invariant_decode_buffered_scan,
    )

    seeded()
    slots, nheads, headdim, ngroups, dstate, chunk = 8, 16, 64, 2, 128, 128
    bufs = BatchInvariantDecodeBuffers.allocate(
        slots, chunk, nheads, headdim, ngroups, dstate, torch.device("cuda"), torch.float32
    )
    rows = (bufs.x, bufs.dt, bufs.B, bufs.C)
    for t in rows:
        t.normal_()
    num_buffered = torch.randint(0, chunk, (slots,), dtype=torch.int32, device="cuda")
    num_buffered[0] = chunk - 1  # this step fills slot 0's chunk
    batch_indices = torch.arange(slots, dtype=torch.int32, device="cuda")
    step = [
        torch.randn(slots, 1, *shape, device="cuda")
        for shape in ((nheads, headdim), (nheads, headdim), (nheads,), (ngroups, dstate))
    ]
    C = torch.randn(slots, 1, ngroups, dstate, device="cuda")
    A = -torch.rand(nheads, device="cuda") - 0.5
    D = torch.randn(nheads, device="cuda")
    dt_bias = torch.rand(nheads, device="cuda")
    ssm_state = torch.randn(slots, nheads, headdim, dstate, device="cuda")

    def fn(x_buf, dt_buf, B_buf, C_buf, num_buffered, x, z, dt, B, C, ssm_state):
        buffers = BatchInvariantDecodeBuffers(
            x=x_buf,
            dt=dt_buf,
            B=B_buf,
            C=C_buf,
            num_buffered=num_buffered,
            out=torch.empty(slots, nheads, headdim, device="cuda"),
            target_rows=torch.empty(slots, dtype=torch.int32, device="cuda"),
            chunk_flags=torch.empty(slots, dtype=torch.int32, device="cuda"),
            chunk_starts=torch.empty(slots, dtype=torch.int32, device="cuda"),
        )
        y = batch_invariant_decode_buffered_scan(
            buffers, x, z, dt, B, C, A, D, dt_bias, batch_indices, ssm_state
        )
        return y, ssm_state, num_buffered

    assert_replays_bit_exact(
        fn,
        (*rows, num_buffered, *step, C, ssm_state),
        replays=4,
        backward=False,
        what="batch_invariant_decode_buffered_scan",
    )


@pytest.mark.parametrize(
    "seq_len,state_dtype", [(1, torch.float32), (4, torch.bfloat16)], ids=["fp32-step", "bf16-spec"]
)
@pytest.mark.single_rank
def test_selective_state_update_replays(seq_len, state_dtype):
    from megatron.core.ssm.ops.mamba2.mamba_ssm import selective_state_update

    seeded()
    batch, nheads, headdim, dstate, ngroups = 256, 32, 64, 128, 1
    state = torch.randn(batch, nheads, headdim, dstate, device="cuda", dtype=state_dtype)
    step_shape = (batch,) if seq_len == 1 else (batch, seq_len)
    snapshots = (
        torch.zeros(batch, seq_len, nheads, headdim, dstate, device="cuda", dtype=state_dtype)
        if seq_len > 1
        else None
    )
    x = torch.randn(*step_shape, nheads, headdim, device="cuda", dtype=torch.bfloat16)
    dt = (
        torch.rand(*step_shape, nheads, device="cuda")
        .unsqueeze(-1)
        .expand(*step_shape, nheads, headdim)
    )
    A = (
        (-torch.rand(nheads, device="cuda") - 1.0)
        .view(nheads, 1, 1)
        .expand(nheads, headdim, dstate)
    )
    Bm = torch.randn(*step_shape, ngroups, dstate, device="cuda", dtype=torch.bfloat16)
    Cm = torch.randn(*step_shape, ngroups, dstate, device="cuda", dtype=torch.bfloat16)
    D = torch.randn(nheads, device="cuda").unsqueeze(-1).expand(nheads, headdim)
    dt_bias = (torch.rand(nheads, device="cuda") - 4.0).unsqueeze(-1).expand(nheads, headdim)

    def fn(state, x, dt, A, Bm, Cm, D, dt_bias, snapshots):
        # The kernel picks its TIE_HDIM specialisation from these stride-0 broadcasts, the
        # layout the Mamba mixer dispatches; the harness must hand them over unchanged.
        assert dt.stride(-1) == 0 and A.stride(-1) == 0 and dt_bias.stride(-1) == 0
        out = selective_state_update(
            state,
            x,
            dt,
            A,
            Bm,
            Cm,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
            intermediate_ssm_states=snapshots,
        )
        return (out, state, snapshots) if snapshots is not None else (out, state)

    assert_replays_bit_exact(
        fn,
        (state, x, dt, A, Bm, Cm, D, dt_bias, snapshots),
        replays=4,
        backward=False,
        what="selective_state_update",
    )


@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.single_rank
def test_replayssm_spec_step_replays(act_dtype):
    """One ReplaySSM speculative step: the fused scatter + B.C precompute, the verify and flush
    launches, and the cursor commit, with verify, flush, and padding rows in one batch."""
    from megatron.core.ssm.ops.mamba2.mamba_ssm_replay import (
        commit_replayssm_spec,
        selective_state_update_replayssm_spec,
    )

    seeded()
    nheads, headdim, dstate, ngroups = 32, 64, 128, 4
    window, buffer_len = 3, 16  # W, B
    max_cache_len = buffer_len + window  # L
    buf = 1 << (max_cache_len - 1).bit_length()
    batch, num_slots = 64, 96
    d_inner = nheads * headdim

    # Sparse slots with padding rows, and half the live rows flushing. Fill levels follow the
    # early-flush invariant: verify rows hold wp + W <= B, flush rows wp + 2W > L.
    slots = torch.randperm(num_slots, device="cuda")[:batch].to(torch.int32)
    slots[::8] = -1
    is_flush = torch.zeros(num_slots, dtype=torch.int8, device="cuda")
    is_flush[slots[slots >= 0].long()[::2]] = 1
    verify_wp = torch.randint(0, buffer_len - window + 1, (num_slots,), device="cuda")
    flush_wp = torch.randint(buffer_len - window + 1, buffer_len + 1, (num_slots,), device="cuda")
    write_pos = torch.where(is_flush.bool(), flush_wp, verify_wp).to(torch.int32)
    origin = torch.randint(0, buf, (num_slots,), dtype=torch.int32, device="cuda")

    state = torch.randn(num_slots, nheads, headdim, dstate, device="cuda") * 0.1
    post_conv_cache = torch.randn(
        num_slots, buf, d_inner + ngroups * dstate, device="cuda", dtype=act_dtype
    )
    dt_cache = torch.randn(num_slots, nheads, buf, device="cuda") * 0.5
    bc_pre = torch.zeros(batch, ngroups, buf, 1 << (window - 1).bit_length(), device="cuda")
    conv_out = torch.randn(
        batch * window, d_inner + 2 * ngroups * dstate, device="cuda", dtype=act_dtype
    )
    dt_spec = torch.randn(batch * window, nheads, device="cuda", dtype=act_dtype)
    A = (
        (-torch.rand(nheads, device="cuda") - 1.0)
        .view(nheads, 1, 1)
        .expand(nheads, headdim, dstate)
    )
    D = torch.randn(nheads, device="cuda").unsqueeze(-1).expand(nheads, headdim)
    dt_bias = torch.rand(nheads, device="cuda") - 4.0
    qsl = torch.arange(0, (batch + 1) * window, window, dtype=torch.int32, device="cuda")
    accepted = torch.randint(0, window, (batch,), device="cuda")
    prefill = torch.zeros(batch, dtype=torch.int32, device="cuda")

    def fn(
        state,
        post_conv_cache,
        dt_cache,
        bc_pre,
        write_pos,
        origin,
        is_flush,
        conv_out,
        dt_spec,
        A,
        D,
        dt_bias,
        qsl,
        slots,
        accepted,
        prefill,
    ):
        # The per-head scalar A (TIE_HDIM) and the broadcast D are the layouts the Mamba mixer
        # dispatches; the harness must hand them over unchanged.
        assert A.stride(-1) == 0 and A.stride(-2) == 0 and D.stride(-1) == 0
        out = selective_state_update_replayssm_spec(
            state,
            post_conv_cache,
            dt_cache,
            conv_out,
            dt_spec,
            A,
            write_pos=write_pos,
            post_conv_state_pos=origin,
            is_flush=is_flush,
            query_start_loc=qsl,
            state_batch_indices=slots,
            max_cache_len=max_cache_len,
            max_spec_len=window,
            d_inner=d_inner,
            ngroups=ngroups,
            dstate=dstate,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
            bc_pre=bc_pre,
        )
        commit_replayssm_spec(
            write_pos=write_pos,
            post_conv_state_pos=origin,
            is_flush=is_flush,
            accepted_draft_counts=accepted,
            prefill_status=prefill,
            state_batch_indices=slots,
            max_cache_len=max_cache_len,
            max_spec_len=window,
            cache_buf_len=buf,
        )
        # Everything the step updates in place: the flushed checkpoint, the ring caches, the
        # B.C scratch, and the committed cursors.
        return out, state, post_conv_cache, dt_cache, bc_pre, write_pos, origin, is_flush

    assert_replays_bit_exact(
        fn,
        (
            state,
            post_conv_cache,
            dt_cache,
            bc_pre,
            write_pos,
            origin,
            is_flush,
            conv_out,
            dt_spec,
            A,
            D,
            dt_bias,
            qsl,
            slots,
            accepted,
            prefill,
        ),
        replays=4,
        backward=False,
        contention=True,
        what="replayssm_spec_step",
    )


# --- causal conv (Megatron Triton variants) ---------------------------------------------------


@pytest.mark.single_rank
def test_causal_conv1d_update_replays():
    from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update

    seeded()
    batch, dim, width = 256, 4096, 4
    x = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(batch, dim, width - 1, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16)

    def fn(x, conv_state, weight, bias):
        out = causal_conv1d_update(x, conv_state, weight, bias, True, None)
        return out, conv_state

    assert_replays_bit_exact(
        fn, (x, conv_state, weight, bias), replays=4, backward=False, what="causal_conv1d_update"
    )


@pytest.mark.single_rank
def test_mixer_inference_param_caches_match_per_call_casts():
    """Inference reads the FP32 conv weight/bias and A from the mixer's caches.

    They must equal the per-call casts of the current parameters bit for bit, also after a
    dtype conversion of an eval-mode module, so the conv update on FP32 conv states reads
    the same operands and replays bit-exact.
    """
    from einops import rearrange

    from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update

    seeded()
    mixer = _build_mixer(deterministic_mode=False)
    try:
        mixer.float()
        with torch.no_grad():
            # Values that BF16 cannot represent, so a stale FP32 cache would show.
            for param in (mixer.conv1d_weight, mixer.conv1d_bias, mixer.A_log):
                param.copy_(torch.randn_like(param) * 0.1 + 1.001)
        mixer.eval()
        mixer.bfloat16()  # converts the parameters after the caches were filled

        def per_call():
            weight = rearrange(mixer.conv1d_weight, "d 1 w -> d w").float()
            return weight, mixer.conv1d_bias.float(), -torch.exp(mixer.A_log.float())

        with torch.no_grad():
            weight, bias = mixer._get_conv_params(
                mixer.conv1d_weight, mixer.conv1d_bias, torch.float32
            )
            assert weight.data_ptr() == mixer._inference_cache.conv_weight.data_ptr()
            for got, want in zip((weight, bias, mixer._inference_cache.A_neg_exp), per_call()):
                assert torch.equal(got, want)

            batch, dim, width = 64, weight.shape[0], weight.shape[1]
            x = torch.randn(batch, dim, device="cuda", dtype=torch.float32)
            conv_state = torch.randn(batch, dim, width - 1, device="cuda", dtype=torch.float32)

            def fn(x, conv_state):
                return causal_conv1d_update(x, conv_state, weight, bias, True, None), conv_state

            assert_replays_bit_exact(
                fn,
                (x, conv_state),
                replays=4,
                backward=False,
                what="causal_conv1d_update on cached FP32 conv params",
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_causal_conv1d_update_spec_decode_replays():
    """Speculative decode: several tokens per request, with the rollback snapshots.

    ``intermediate_conv_states`` receives the conv state after each draft token so
    that verification can roll a request back to its accepted prefix. GDP caches
    ``d_conv`` positions per request (``state_len == width``), the branch that
    writes the snapshot from the shifted registers rather than re-reading HBM --
    the single-token test above covers the ``state_len > width`` branch.
    """
    from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update

    seeded()
    batch, seq_len, dim, width = 256, 4, 4096, 4
    slots = batch + 8
    x = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(slots, dim, width, device="cuda", dtype=torch.bfloat16)
    intermediate = torch.zeros(slots, seq_len, dim, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    # Dynamic batching hands out shuffled slots; -1 marks a padding request, whose
    # output is zeroed and whose state and snapshots are left untouched.
    state_indices = torch.randperm(slots, device="cuda")[:batch].to(torch.int32)
    state_indices[::16] = -1

    def fn(x, conv_state, intermediate, weight, bias, state_indices):
        out = causal_conv1d_update(
            x,
            conv_state,
            weight,
            bias,
            "silu",
            state_indices,
            intermediate_conv_states=intermediate,
        )
        return out, conv_state, intermediate

    assert_replays_bit_exact(
        fn,
        (x, conv_state, intermediate, weight, bias, state_indices),
        replays=4,
        backward=False,
        contention=True,
        what="causal_conv1d_update (speculative decode)",
    )


@pytest.mark.parametrize("cache_autotuning", [False, True], ids=["no_cache", "autotune_cache"])
@pytest.mark.single_rank
def test_causal_conv1d_varlen_replays(monkeypatch, cache_autotuning):
    from megatron.core.ssm.ops.common import causal_conv1d_varlen

    monkeypatch.setenv("TRITON_CACHE_AUTOTUNING", "1" if cache_autotuning else "0")
    assert ssm_determinism.autotune_configs is autotune_configs
    assert ssm_determinism.use_deterministic_mode()
    # Kernels decorated under deterministic mode are reduced to one config at import,
    # whatever the autotune cache setting.
    decorated = autotune_configs(
        [
            triton.Config({"BLOCK_T": 8, "BLOCK_C": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_T": 128, "BLOCK_C": 128}, num_warps=4),
        ]
    )
    assert len(decorated) == 1

    # Replay the real module-level autotuner, which keeps every candidate because it was
    # imported before determinism was enabled, as in training.
    tuner = _autotuner(causal_conv1d_varlen._causal_conv1d_varlen_kernel)
    _forbid_benchmarks(monkeypatch, tuner, cache_results=cache_autotuning)

    seeded()
    dim, width = 2048, 4
    bounds = [0, 1000, 1500, 2048, 4096, 8192]
    x = torch.randn(bounds[-1], dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    initial_states = torch.randn(
        len(bounds) - 1, dim, width - 1, device="cuda", dtype=torch.bfloat16
    )
    assert_replays_bit_exact(
        lambda x, w, b, s: causal_conv1d_varlen.causal_conv1d_varlen_fn(x, w, b, cu_seqlens, s),
        (x, weight, bias, initial_states),
        replays=4,
        backward=False,
        what="causal_conv1d_varlen_fn",
    )
    _assert_pinned(tuner)


# --- Gated Delta Product ----------------------------------------------------------------------


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "cp_size", [pytest.param(1, marks=pytest.mark.single_rank), 4], ids=["non-cp", "packed-cp4"]
)
def test_cudnn_gdp_forward_backward_replays(cp_size):
    """Replay the real cuDNN dispatch with strided Q/K/V and all five input gradients."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("cuDNN GDP requires an SM100-class GPU")
    if Utils.world_size < cp_size or Utils.world_size % cp_size:
        pytest.skip(f"CP={cp_size} requires a world size divisible by {cp_size}")
    pytest.importorskip("cudnn", minversion="1.33.0")

    from megatron.core import parallel_state
    from megatron.core.ssm import gated_delta_product as gdp
    from megatron.core.ssm.context_parallel.chunkwise import build_packed_sequence_cp_metadata

    if not gdp.HAVE_CUDNN_GDP or not gdp.HAVE_CUDNN_GDP_CP:
        pytest.skip("cuDNN Frontend GDP training APIs are unavailable")

    try:
        Utils.initialize_model_parallel(context_parallel_size=cp_size)
        cp_group = parallel_state.get_context_parallel_group()
        seeded(1234 + cp_group.rank())
        T, H, K, V, R = 4096 // cp_size, 8, 128, 64, 3

        # At CP=4 the middle sequence spans ranks 0-2; rank 3 starts a new sequence.
        seq_lens = torch.tensor([512, 2560, 1024], dtype=torch.int32, device="cuda")
        seq_idx = torch.repeat_interleave(
            torch.arange(3, dtype=torch.int32, device="cuda"), seq_lens
        ).unsqueeze(0)
        metadata = build_packed_sequence_cp_metadata(seq_idx, cp_group.rank(), cp_size)

        # Match the noncontiguous views into the mixer's fused V/K/Q convolution output.
        widths = [R * H * V, R * H * K, H * K]
        vkq = torch.randn(1, T, sum(widths), device="cuda", dtype=torch.bfloat16)
        v, k, q = vkq[0].split(widths, dim=-1)
        inputs = {
            "q": q.view(T, H, K).requires_grad_(),
            "k": k.view(T, R, H, K).requires_grad_(),
            "v": v.view(T, R, H, V).requires_grad_(),
            "g": (-0.01 * torch.rand(T, H, device="cuda", dtype=torch.float32)).requires_grad_(),
            "beta": torch.rand(T, R, H, device="cuda", dtype=torch.bfloat16).requires_grad_(),
        }
        mixer = gdp.GatedDeltaProductMixer.__new__(gdp.GatedDeltaProductMixer)
        torch.nn.Module.__init__(mixer)
        mixer.config = SimpleNamespace(gdp_checkpoint_every_n_tokens=192)
        mixer.gdp_backend = "cudnn"
        mixer.d_state, mixer.num_householder = K, R
        mixer.chunkwise_cp_backend = (
            gdp.CuDNNGatedDeltaProductCPBackend(
                checkpoint_every_n_tokens=mixer.config.gdp_checkpoint_every_n_tokens
            )
            if cp_size > 1
            else None
        )
        runtime_cp = gdp._GDPRuntimeCP(
            group=cp_group, helper=None, chunkwise=cp_size > 1, d_inner=H * V, nheads=H, ngroups=H
        )

        def forward(q, k, v, g, beta):
            output, _ = mixer._run_gdp_kernel(
                q,
                k,
                v,
                g,
                beta,
                vkq,
                output_final_state=False,
                cu_seqlens=metadata.local_cu_seqlens,
                preceding_rank_start=metadata.preceding_rank_start,
                following_rank_stop=metadata.following_rank_stop,
                runtime_cp=runtime_cp,
            )
            return output

        output_grad = torch.randn(1, T, H, V, device="cuda", dtype=torch.bfloat16)
        _, grads = assert_replays_bit_exact(
            forward,
            inputs,
            replays=3,
            backward=True,
            grad_outputs={"out": output_grad},
            contention=True,
            what=f"cuDNN GDP CP={cp_size}",
        )
        assert set(grads) == {"in.q", "in.k", "in.v", "in.g", "in.beta"}
    finally:
        Utils.destroy_model_parallel()


def _gdp_case(M=2):
    from megatron.core.ssm.ops.gdp.chunk import chunk_gated_delta_product_varlen

    seeded()
    T, H, K, V = 4096, 16, 128, 128
    bounds = [0, 1000, 2500, 4096]
    q = torch.randn(1, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, T * M, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, T * M, H, V, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(1, T, H, device="cuda") * 0.1
    beta = torch.rand(1, T * M, H, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    initial_state = torch.randn(len(bounds) - 1, H, K, V, device="cuda")

    def fn(q, k, v, g, beta, initial_state):
        return chunk_gated_delta_product_varlen(
            q,
            k,
            v,
            g,
            beta,
            M,
            cu_seqlens,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    return fn, (q, k, v, g, beta, initial_state)


@pytest.mark.single_rank
def test_chunk_gated_delta_product_varlen_is_pinned(monkeypatch):
    """Runtime pinning covers the GDP autotuners, which training imports before determinism."""
    from megatron.core.ssm.ops.gdp import chunk_h, chunk_o

    tuners = (
        _autotuner(chunk_h.chunk_gated_delta_product_fwd_kernel_h_blockdim64),
        _autotuner(chunk_o.chunk_fwd_kernel_o),
    )
    _forbid_benchmarks(monkeypatch, *tuners)
    fn, args = _gdp_case()
    fn(*args)
    torch.cuda.synchronize()
    _assert_pinned(*tuners)


@pytest.mark.xfail(
    strict=False,
    raises=AssertionError,
    reason="GDP varlen chunk scan replays differ on GB300 / Triton 3.7 even with the autotune "
    "pinned to one config and the ordered workspace (measured 2026-09-04: ~0.15% of output "
    "elements, max |diff| 3.6e-2 bf16; final state ~0.13%, 2.9e-4). Recorded for the hybrid "
    "model owners; not gated until root-caused.",
)
@pytest.mark.parametrize("M", [1, 2])  # M=1 is GDN's dynamic-inference prefill
@pytest.mark.single_rank
def test_chunk_gated_delta_product_varlen_replays(M):
    fn, args = _gdp_case(M)
    assert_replays_bit_exact(
        fn, args, replays=4, backward=False, what=f"chunk_gated_delta_product_varlen (M={M})"
    )


@pytest.mark.parametrize("gate_in_kernel", [False, True])
@pytest.mark.single_rank
def test_fused_recurrent_gated_delta_rule_update_replays(gate_in_kernel):
    from megatron.core.ssm.ops.gdp.fused_recurrent import fused_recurrent_gated_delta_rule_update

    seeded()
    B, H, K, V = 128, 16, 128, 128
    q = torch.randn(B, 1, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, 1, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, 1, H, V, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(B, 1, H, device="cuda") * 0.1
    beta = torch.rand(B, 1, H, device="cuda", dtype=torch.bfloat16)
    initial_state = torch.randn(B, H, K, V, device="cuda")
    # The GDN decode form: raw gate and beta logits, with the decay formed in-kernel.
    gate_kwargs = (
        dict(
            A_log=torch.randn(H, device="cuda"),
            dt_bias=torch.randn(H, device="cuda"),
            use_beta_sigmoid_in_kernel=True,
        )
        if gate_in_kernel
        else {}
    )

    def fn(q, k, v, g, beta, initial_state):
        return fused_recurrent_gated_delta_rule_update(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            **gate_kwargs,
        )

    assert_replays_bit_exact(
        fn,
        (q, k, v, g, beta, initial_state),
        replays=4,
        backward=False,
        what="fused_recurrent_gated_delta_rule_update",
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("M", [2, 3])
@pytest.mark.parametrize("compact_output", [False, True])
@pytest.mark.single_rank
def test_fused_recurrent_gated_delta_rule_update_spec_decode_replays(
    M, compact_output, state_dtype
):
    """Speculative decode: ``S`` draft tokens of ``M`` Householder steps each.

    Exercises the slot-indexed state cache and ``intermediate_states``, which the
    kernel writes on the last step of every draft token so that verification can
    roll the recurrence back to an accepted prefix. The snapshot buffer is an
    output here, so its contents are compared across replays like any other.
    """
    from megatron.core.ssm.ops.gdp.fused_recurrent import fused_recurrent_gated_delta_rule_update

    seeded()
    B, S, H, K, V = 64, 4, 8, 128, 128
    T = S * M
    slots = B + 8
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(B, T, H, device="cuda") * 0.1
    beta = torch.rand(B, T, H, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, H, K, V, device="cuda", dtype=state_dtype)
    intermediate = torch.zeros(slots, S, H, K, V, device="cuda", dtype=state_dtype)
    # Dynamic batching hands out shuffled slots; -1 marks a padding request, whose
    # output is zeroed and whose state and snapshots are left untouched.
    state_indices = torch.randperm(slots, device="cuda")[:B].to(torch.int32)
    state_indices[::16] = -1

    def fn(q, k, v, g, beta, state, intermediate, state_indices):
        o, final_state = fused_recurrent_gated_delta_rule_update(
            q,
            k,
            v,
            g=g,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            state=state,
            state_indices=state_indices,
            intermediate_states=intermediate,
            steps_per_token=M,
            compact_output=compact_output,
        )
        return o, final_state, intermediate

    assert_replays_bit_exact(
        fn,
        (q, k, v, g, beta, state, intermediate, state_indices),
        replays=4,
        backward=False,
        contention=True,
        what=f"fused_recurrent_gated_delta_rule_update (speculative decode, compact={compact_output})",
    )


@pytest.mark.single_rank
def test_fused_recurrent_gated_delta_rule_update_padding_replays():
    """Single-token decode whose ``-1`` padding rows hold NaN/Inf inputs.

    The kernel zeroes padding rows in its output store, so they must come out as ``+0.0``
    bytes on every replay while real rows and the slot-indexed state cache replay exactly.
    """
    from megatron.core.ssm.ops.gdp.fused_recurrent import fused_recurrent_gated_delta_rule_update

    seeded()
    B, H, K, V = 128, 16, 128, 128
    slots = B + 8
    q = torch.randn(B, 1, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, 1, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, 1, H, V, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(B, 1, H, device="cuda") * 0.1
    beta = torch.rand(B, 1, H, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, H, K, V, device="cuda")
    state_indices = torch.randperm(slots, device="cuda")[:B].to(torch.int32)
    state_indices[::16] = -1
    padding = state_indices < 0
    q[padding] = float("nan")
    v[padding] = float("inf")

    def fn(q, k, v, g, beta, state, state_indices):
        return fused_recurrent_gated_delta_rule_update(
            q,
            k,
            v,
            g=g,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            state=state,
            state_indices=state_indices,
        )

    ref_out, _ = assert_replays_bit_exact(
        fn,
        (q, k, v, g, beta, state, state_indices),
        replays=4,
        backward=False,
        contention=True,
        what="fused_recurrent_gated_delta_rule_update (padding rows)",
    )
    padded_out = ref_out["out[0]"][padding]
    assert torch.equal(padded_out, torch.zeros_like(padded_out))
    assert not torch.signbit(padded_out).any()


@pytest.mark.single_rank
def test_gdp_decode_fused_replays():
    """One token per request through the single fused launch, some rows padded: the output
    and both slot-indexed caches replay exactly."""
    from megatron.core.ssm.ops.gdp.decode_fused import gdp_decode_fused

    seeded()
    n, H, K, V, M, W = 128, 16, 128, 64, 3, 4
    slots = n + 8
    conv_dim = M * H * V + (M + 1) * H * K
    zx = torch.randn(n, 1, H * V + conv_dim + (M + 1) * H, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(slots, conv_dim, W, device="cuda")
    ssm_state = torch.randn(slots, H, K, V, device="cuda")
    state_indices = torch.randperm(slots, device="cuda")[:n].to(torch.int32)
    state_indices[::16] = -1
    conv_w = torch.randn(conv_dim, W, device="cuda", dtype=torch.bfloat16)
    conv_b = torch.randn(conv_dim, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda")
    dt_bias = torch.randn(H, device="cuda")
    norm_w = torch.randn(H * V, device="cuda", dtype=torch.bfloat16)

    def fn(zx, conv_state, ssm_state, state_indices, conv_w, conv_b, A_log, dt_bias, norm_w):
        out = gdp_decode_fused(
            zx, conv_state, ssm_state, state_indices, conv_w, conv_b, A_log, dt_bias, norm_w, 1e-5,
            num_householder=M, num_heads=H, head_dim=V, state_dim=K,
        )  # fmt: skip
        return out, conv_state, ssm_state

    ref_out, _ = assert_replays_bit_exact(
        fn,
        (zx, conv_state, ssm_state, state_indices, conv_w, conv_b, A_log, dt_bias, norm_w),
        replays=4,
        backward=False,
        contention=True,
        what="gdp_decode_fused",
    )
    padded_out = ref_out["out[0]"][state_indices < 0]
    assert torch.equal(padded_out, torch.zeros_like(padded_out))


@pytest.mark.parametrize(
    "g_clamp, conv_state_dtype, ssm_state_dtype",
    [
        (None, torch.bfloat16, torch.float32),
        (0.05, torch.bfloat16, torch.float32),
        (None, torch.float32, torch.float32),
        (None, torch.bfloat16, torch.bfloat16),
    ],
    ids=["no_clamp", "clamp_bites", "fp32_conv_state", "bf16_ssm_state"],
)
@pytest.mark.single_rank
def test_gdp_decode_fused_stays_within_three_steps_of_the_chain(
    g_clamp, conv_state_dtype, ssm_state_dtype
):
    """Against the kernels it fuses, on a conv state of activation values: the conv state bit for
    bit, the SSM state to the last fp32 places or one step of a bfloat16 state, and each output
    within three bfloat16 steps or 1e-4 of its head's RMS (the chain rounds before the norm)."""
    from megatron.core.ssm import gated_delta_product as gdp

    if not gdp.HAVE_MAMBA_SSM:
        pytest.skip("needs mamba_ssm")
    seeded()
    n, H, K, V, M, W = 65, 4, 128, 64, 3, 4
    slots = n + 2
    conv_dim = M * H * V + (M + 1) * H * K
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    order = torch.randperm(slots, device="cuda")
    idx = torch.cat([order[: n - 1], order.new_tensor([-1])])  # the last request is padding
    free = order[n - 1 :]
    conv_w = 0.5 * torch.randn(conv_dim, W, **bf16)
    conv_b = 0.1 * torch.randn(conv_dim, **bf16)
    A_log = torch.log(0.05 + 0.2 * torch.rand(H, device="cuda"))
    dt_bias = torch.randn(H, device="cuda")
    norm = gdp.ExtendedRMSNorm(H * V, eps=1e-5, group_size=V, norm_before_gate=False, **bf16)
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    conv_init = torch.randn(slots, conv_dim, W, **bf16).to(conv_state_dtype)
    ssm_init = (0.1 * torch.randn(slots, H, K, V, device="cuda")).to(ssm_state_dtype)
    (conv_c, ssm_c), (conv_f, ssm_f) = [(conv_init.clone(), ssm_init.clone()) for _ in range(2)]
    geometry = dict(num_householder=M, num_heads=H, head_dim=V, state_dim=K)

    def chain(zx):
        z, vkq, ba = torch.split(zx, [H * V, conv_dim, H * (M + 1)], dim=-1)
        x = gdp.causal_conv1d_update(vkq, conv_c, conv_w, conv_b, "silu", conv_state_indices=idx)
        q, k, v, beta, g = gdp.gdp_decode_prepare(
            x, ba, A_log=A_log, dt_bias=dt_bias, num_groups=H, **geometry
        )
        o, _ = gdp.fused_recurrent_gated_delta_rule_update(
            q, k, v, state=ssm_c, g=g if g_clamp is None else g.clamp_min(-g_clamp), beta=beta,
            state_indices=idx, use_qk_l2norm_in_kernel=True, steps_per_token=M, compact_output=True,
        )  # fmt: skip
        return norm(o.reshape(n, 1, H * V), z)

    with torch.inference_mode():
        for _ in range(6):
            zx = torch.randn(n, 1, H * V + conv_dim + H * (M + 1), **bf16)
            expected = chain(zx)
            out = gdp.gdp_decode_fused(
                zx, conv_f, ssm_f, idx, conv_w, conv_b, A_log, dt_bias, norm.weight, norm.eps,
                g_clamp=g_clamp, **geometry,
            )  # fmt: skip
            steps = (out.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
            by_head = expected.float().reshape(n, H, V)
            gap = (out.float().reshape(n, H, V) - by_head).abs()
            small = gap <= 1e-4 * by_head.pow(2).mean(-1, keepdim=True).sqrt()
            assert bool(((steps.reshape(n, H, V) <= 3) | small).all())
            assert not out[-1].any()  # the padding request
            if ssm_state_dtype == torch.bfloat16:
                # A bfloat16 state turns a last-place gap into a whole step that the next token
                # reads, so every token starts the chain from the fused kernel's state.
                steps = (ssm_f.view(torch.int16).int() - ssm_c.view(torch.int16).int()).abs()
                gap = (ssm_f.float() - ssm_c.float()).abs()
                small = gap <= 1e-4 * ssm_c.float().pow(2).mean((-2, -1), keepdim=True).sqrt()
                assert bool(((steps <= 1) | small).all())
                ssm_c.copy_(ssm_f)
    assert torch.equal(conv_f, conv_c)
    if ssm_state_dtype == torch.float32:
        assert (ssm_f - ssm_c).abs().max() <= 1e-5 * ssm_c.abs().max()
    # The slots of no request are untouched.
    assert torch.equal(conv_f[free], conv_init[free]) and torch.equal(ssm_f[free], ssm_init[free])


@pytest.mark.parametrize("S", [1, 4])
@pytest.mark.parametrize("M", [1, 2, 3])
@pytest.mark.single_rank
def test_gdp_decode_prepare_replays(S, M):
    """Replay all copy-index paths in plain and speculative decode."""
    from megatron.core.ssm.ops.gdp.prepare import gdp_decode_prepare

    seeded()
    n, H, G, P, N = 256, 16, 4, 128, 128
    x = torch.randn(n, S, M * H * P + M * G * N + G * N, device="cuda", dtype=torch.bfloat16)
    # `ba` reaches the kernel as a slice of the input projection, so only its last
    # dimension is contiguous and the token stride comes from the view, not the width.
    ba = torch.randn(n, S, 2 * (M * H + H), device="cuda", dtype=torch.bfloat16)[..., : M * H + H]
    A_log = torch.randn(H, device="cuda")
    dt_bias = torch.randn(H, device="cuda")
    assert_replays_bit_exact(
        lambda x, ba, A_log, dt_bias: gdp_decode_prepare(x, ba, A_log, dt_bias, M, H, G, P, N),
        (x, ba, A_log, dt_bias),
        replays=4,
        backward=False,
        what=f"gdp_decode_prepare (S={S}, M={M})",
    )


@pytest.mark.parametrize("T", [1, 4096])
@pytest.mark.single_rank
def test_gdp_prefill_prepare_replays(T):
    """``T`` is the packed token count of a prefill step."""
    from megatron.core.ssm.ops.gdp.prepare import gdp_prefill_prepare

    seeded()
    M, H, G, P, N = 3, 12, 12, 64, 128
    x = torch.randn(1, T, M * H * P + M * G * N + G * N, device="cuda", dtype=torch.bfloat16)
    # `ba` reaches the kernel as a slice of the input projection, so only its last
    # dimension is contiguous and the token stride comes from the view, not the width.
    ba = torch.randn(1, T, 2 * (M * H + H), device="cuda", dtype=torch.bfloat16)[..., : M * H + H]
    A_log = torch.randn(H, device="cuda")
    dt_bias = torch.randn(H, device="cuda")
    assert_replays_bit_exact(
        lambda x, ba, A_log, dt_bias: gdp_prefill_prepare(x, ba, A_log, dt_bias, M, H, G, P, N),
        (x, ba, A_log, dt_bias),
        replays=4,
        backward=False,
        what=f"gdp_prefill_prepare (T={T})",
    )


@pytest.mark.single_rank
def test_gdp_l2norm_and_cumsum_replay():
    from megatron.core.ssm.ops.gdp.common import l2norm_fwd
    from megatron.core.ssm.ops.gdp.cumsum import chunk_local_cumsum

    seeded()
    x = torch.randn(65536, 128, device="cuda", dtype=torch.bfloat16)
    assert_replays_bit_exact(l2norm_fwd, (x,), replays=4, backward=False, what="l2norm_fwd")
    g = torch.randn(1, 8192, 16, device="cuda")
    assert_replays_bit_exact(
        lambda g: chunk_local_cumsum(g, 64),
        (g,),
        replays=4,
        backward=False,
        what="chunk_local_cumsum",
    )


# --- Gated Delta Net (deterministic torch path vs FLA) ---------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.single_rank
def test_gdn_torch_l2norm_matches_fla_and_replays(dtype, head_dim, compiled):
    """Preserve FLA's output/gradient contract while removing autotune-dependent rounding."""
    from fla.modules.l2norm import l2norm

    from megatron.core.ssm.gated_delta_net.common import torch_l2norm

    seeded()
    x = torch.randn(2, 256, head_dim, device="cuda", dtype=dtype)
    # A zero row distinguishes additive epsilon from clamping the norm itself.
    x[0, 0].zero_()
    dy = torch.randn_like(x)
    if dtype == torch.bfloat16:
        # With an exactly parallel upstream gradient, differentiating an
        # unrounded norm would erase FLA's saved-rounded-output contribution.
        x[0, 1].fill_(0.5)
        dy[0, 1].fill_(32.0)
    actual_input = x.clone().requires_grad_(True)
    expected_input = x.clone().requires_grad_(True)
    normalize = torch.compile(torch_l2norm) if compiled else torch_l2norm
    actual = normalize(actual_input)
    expected = l2norm(expected_input)
    actual.backward(dy)
    expected.backward(dy)
    if dtype == torch.bfloat16:
        assert expected_input.grad[0, 1].abs().min().item() > 1e-4
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    assert_replays_bit_exact(
        normalize, (x.requires_grad_(True),), replays=3, contention=True, what="GDN torch L2 norm"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sequence_length", [64, 65])
@pytest.mark.parametrize("with_initial_state", [False, True])
@pytest.mark.parametrize("output_final_state", [False, True])
@pytest.mark.single_rank
def test_torch_chunk_gated_delta_rule_cuda_graph(
    dtype, sequence_length, with_initial_state, output_final_state
):
    """Capture forward/backward and replay changed inputs without a CPU state allocation."""
    from megatron.core.ssm.gated_delta_net.gdn import torch_chunk_gated_delta_rule

    def make_inputs(seed):
        seeded(seed)
        shape = (2, sequence_length, 2, 8)
        q = torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(torch.randn_like(q).float(), dim=-1).to(dtype)
        v = torch.randn(2, sequence_length, 2, 12, device="cuda", dtype=dtype) * 0.1
        g = -torch.rand(2, sequence_length, 2, device="cuda") * 0.1
        beta = torch.rand_like(g).to(dtype)
        values = [q, k, v, g, beta]
        if with_initial_state:
            values.append(torch.randn(2, 2, 8, 12, device="cuda") * 0.1)
        return tuple(value.detach().requires_grad_(True) for value in values)

    def forward_backward(values):
        output, state = torch_chunk_gated_delta_rule(
            *values[:5],
            initial_state=values[5] if with_initial_state else None,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=False,
        )
        outputs = (output,) if state is None else (output, state)
        loss = sum(value.float().sum() for value in outputs)
        return (*outputs, *torch.autograd.grad(loss, values))

    static_inputs = make_inputs(42)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward_backward(static_inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward_backward(static_inputs)

    for seed in (101, 102, 103):
        inputs = make_inputs(seed)
        expected = forward_backward(inputs)
        with torch.no_grad():
            for destination, source in zip(static_inputs, inputs):
                destination.copy_(source)
        graph.replay()
        for actual, reference in zip(captured, expected):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        previous = tuple(value.detach().clone() for value in captured)
        graph.replay()
        for actual, reference in zip(captured, previous):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def _gdn_rule_inputs(B, T, H, K, V=None):
    """Seeded bf16 q/k/v and fp32 g/beta leaves for a gated-delta-rule kernel, [B, T, H, ...]."""
    seeded()
    V = K if V is None else V
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = (-torch.rand(B, T, H, device="cuda") * 0.1).requires_grad_(True)
    beta = torch.rand(B, T, H, device="cuda").requires_grad_(True)
    return q, k, v, g, beta


@pytest.mark.single_rank
def test_torch_chunk_gated_delta_rule_replays_fwd_bwd():
    """The path ``--deterministic-mode`` selects for GDN (FLA is not deterministic)."""
    from megatron.core.ssm.gated_delta_net.gdn import torch_chunk_gated_delta_rule

    q, k, v, g, beta = _gdn_rule_inputs(2, 2048, 16, 128)

    def fn(q, k, v, g, beta):
        # use_qk_l2norm_in_kernel routes through FLA's l2norm, whose signature differs across
        # FLA releases; normalise outside so the test only depends on the torch path.
        o, state = torch_chunk_gated_delta_rule(
            torch.nn.functional.normalize(q, dim=-1),
            torch.nn.functional.normalize(k, dim=-1),
            v,
            g,
            beta,
            chunk_size=64,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        return o, state

    assert_replays_bit_exact(fn, (q, k, v, g, beta), replays=3, what="torch_chunk_gated_delta_rule")


@pytest.mark.single_rank
def test_kda_gate_jit_path_replays_fwd_bwd():
    """KDA's jit-fused gate reshaping and beta activation replay bit-exactly."""
    from types import SimpleNamespace

    from megatron.core.ssm.gated_delta_net.kda import KimiDeltaAttention

    seeded()
    batch, seq_len, heads, head_dim = 2, 256, 4, 32
    dummy = SimpleNamespace(key_head_dim=head_dim)
    A_log = torch.randn(heads, device="cuda")
    dt_bias = torch.randn(heads, device="cuda")
    raw_g = torch.randn(
        batch * seq_len * heads * head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    beta = torch.randn(
        batch * seq_len * heads, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    def fn(raw_g, beta):
        raw_g, gates = KimiDeltaAttention._compute_gates(
            dummy, A_log, dt_bias, batch, seq_len, raw_g, beta
        )
        return raw_g, gates["beta"]

    assert_replays_bit_exact(fn, (raw_g, beta), replays=3, what="KDA gate JIT path")


@pytest.mark.single_rank
def test_kda_fp8_opt_out_scope_is_replay_safe():
    """KDA-only FP8 initialization selection remains stable across the dispatch path."""
    from megatron.core.ssm.gated_delta_net.common import _kda_fp8_disabled
    from megatron.core.ssm.gdn_layer_config import GDNLayerConfig
    from megatron.core.ssm.kda_layer_config import KDALayerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    config.kda_disable_fp8 = True
    assert _kda_fp8_disabled(KDALayerConfig.from_config(config))
    assert not _kda_fp8_disabled(GDNLayerConfig.from_config(config))


@pytest.mark.xfail(
    strict=False, reason="FLA chunk_gated_delta_rule is documented non-deterministic; recorded"
)
@pytest.mark.single_rank
def test_fla_chunk_gated_delta_rule_replays_fwd_bwd():
    fla_ops = pytest.importorskip("fla.ops.gated_delta_rule")
    q, k, v, g, beta = _gdn_rule_inputs(2, 2048, 16, 128)

    def fn(q, k, v, g, beta):
        o, state = fla_ops.chunk_gated_delta_rule(
            q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        return o, state

    assert_replays_bit_exact(fn, (q, k, v, g, beta), replays=4, what="fla chunk_gated_delta_rule")


@pytest.mark.parametrize("packed", [False, True], ids=["bshd", "thd"])
def test_te_gated_delta_net_replays_fwd_bwd(packed):
    """The fused path ``--deterministic-mode`` accepts for GDN: TE's GatedDeltaNetAttention over
    the cuDNN frontend kernel, replayed under side-stream contention. The ``thd`` case is
    kernel-level evidence for packed sequences, which the GDN mixer does not yet enable under
    deterministic_mode (``GatedDeltaNet.forward_pre_attn_and_core_attn`` asserts)."""
    pytest.importorskip("transformer_engine.pytorch")
    from megatron.core.extensions.transformer_engine import HAVE_TE_GDN, TEGatedDeltaNetAttention

    if not HAVE_TE_GDN:
        pytest.skip("Transformer Engine GatedDeltaNetAttention is unavailable")
    from tests.unit_tests.determinism.kernels.harness import (
        deterministic_algorithms,
        skip_unless_deterministic_te_gdn,
    )

    skip_unless_deterministic_te_gdn()

    H, K, V = 16, 128, 128
    if packed:
        lengths = (2051, 3, 1024, 1018)
        B, T = 1, sum(lengths)
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()]).int().cuda()
    else:
        B, T = 2, 2048
        cu_seqlens = None
    q, k, v, g, beta = _gdn_rule_inputs(B, T, H, K, V)
    module = TEGatedDeltaNetAttention(
        num_attention_heads=H, qk_head_dim=K, value_head_dim=V, layer_number=1
    ).cuda()

    def fn(q, k, v, g, beta):
        # the same call ``GatedDeltaNet.forward_pre_attn_and_core_attn`` makes; q/k are normalised
        # outside so the recurrence stays finite (bytes_equal would accept matching NaNs)
        o, _ = module(
            torch.nn.functional.normalize(q, dim=-1),
            torch.nn.functional.normalize(k, dim=-1),
            v,
            g,
            beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
        )
        assert torch.isfinite(o).all(), "TE GDN output is not finite"
        return o

    with deterministic_algorithms(True):
        assert_replays_bit_exact(
            fn,
            (q, k, v, g, beta),
            replays=4,
            contention=True,
            what=f"TE GatedDeltaNetAttention ({'thd' if packed else 'bshd'})",
        )


# --- Mamba mixer: the batch-invariant unfused training path (_static_prefill) ----------------


@pytest.mark.skipif(mamba_mixer_module.mamba_chunk_scan_combined is None, reason="needs mamba_ssm")
@pytest.mark.parametrize("batch_invariant", [True, False], ids=["batch-invariant", "default"])
@pytest.mark.single_rank
def test_unfused_mixer_applies_the_gate_exactly_once(monkeypatch, batch_invariant):
    """Batch-invariant mode gates inside the scan (as ssm_prefill does), else in the norm.

    The kernel tests above call the scan with ``z`` supplied, so they cannot see which side of
    the mixer applies it.
    """
    mixer = _build_mixer(deterministic_mode=False)
    try:
        mixer.use_mem_eff_path = False  # dispatch to _static_prefill
        mixer.config.batch_invariant_mode = batch_invariant
        assert mixer.rmsnorm, "the gate placement under test only exists with an RMSNorm"

        scan_gates, norm_gates = [], []
        real_scan = mamba_mixer_module.mamba_chunk_scan_combined
        real_norm_forward = mixer.norm.forward

        def scan(*args, **kwargs):
            scan_gates.append(kwargs.get("z"))
            return real_scan(*args, **kwargs)

        def norm_forward(x, z=None):
            norm_gates.append(z)
            return real_norm_forward(x, z)

        monkeypatch.setattr(mamba_mixer_module, "mamba_chunk_scan_combined", scan)
        monkeypatch.setattr(mixer.norm, "forward", norm_forward)

        with torch.no_grad():
            mixer(torch.randn(256, 2, mixer.config.hidden_size, device="cuda"))

        assert len(scan_gates) == 1 and len(norm_gates) == 1
        gated_in_scan, gated_in_norm = scan_gates[0] is not None, norm_gates[0] is not None
        assert gated_in_scan != gated_in_norm, "the gate must be applied exactly once"
        assert gated_in_scan == batch_invariant, (
            f"batch_invariant_mode={batch_invariant}: the gate went "
            f"{'into the scan' if gated_in_scan else 'into the norm'}"
        )
    finally:
        Utils.destroy_model_parallel()


@requires_deterministic_conv1d
@pytest.mark.single_rank
def test_batch_invariant_unfused_mixer_replays_bit_exactly(monkeypatch):
    """Forward and backward through the batch-invariant unfused training path replay bitwise."""
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1")
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    mixer = _build_mixer()
    try:
        mixer.use_mem_eff_path = False  # dispatch to _static_prefill
        mixer.config.batch_invariant_mode = True
        hidden_states = torch.randn(1024, 4, mixer.config.hidden_size, device="cuda")
        hidden_states.requires_grad_()
        assert_module_replays_bit_exact(
            mixer,
            (hidden_states,),
            replays=3,
            contention=True,
            what="batch-invariant Mamba mixer (_static_prefill)",
        )
    finally:
        Utils.destroy_model_parallel()


@requires_deterministic_conv1d
def test_conv_decode_bias_matches_training():
    """Adding bias after the tap sum changes BF16 rounding near cancellation."""
    from causal_conv1d import causal_conv1d_fn

    from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update

    x = (
        torch.tensor(
            [-0.298828125, 0.6875, -0.1533203125, 1.1015625], device="cuda", dtype=torch.bfloat16
        )[None, :, None]
        .expand(1, 4, 8)
        .contiguous()
    )
    weight = (
        torch.tensor(
            [0.244140625, -0.10986328125, -0.00089263916015625, 0.0123291015625],
            device="cuda",
            dtype=torch.bfloat16,
        )[None]
        .expand(8, 4)
        .contiguous()
    )
    bias = torch.full((8,), 0.134765625, device="cuda", dtype=torch.bfloat16)
    expected = causal_conv1d_fn(x.transpose(1, 2), weight, bias, activation="silu").transpose(1, 2)

    def forward(values):
        state = torch.zeros(1, 8, 4, device="cuda", dtype=values.dtype)
        return torch.cat(
            [
                causal_conv1d_update(
                    values[:, i : i + 1], state, weight, bias, "silu", None, batch_invariant=True
                )
                for i in range(4)
            ],
            dim=1,
        )

    actual = forward(x)
    assert torch.equal(actual.view(torch.int16), expected.contiguous().view(torch.int16))
    assert_replays_bit_exact(forward, (x,), contention=True, what="shared conv bias order")
