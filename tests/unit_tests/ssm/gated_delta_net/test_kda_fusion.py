# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import replace

import pytest
import torch

from megatron.core.fp8_utils import get_fp8_context, is_mxfp8tensor
from megatron.core.fusions import fused_pre_kda as fused_pre_kda_module
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net import HAVE_FLA_KDA, KimiDeltaAttention
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.ssm.gated_delta_net.test_kda import _build_kda as build_kda
from tests.unit_tests.ssm.gated_delta_net.test_kda import _make_config
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.test_attention import _test_parallel_attention_correctness

try:
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function
except ImportError:
    HAVE_FUSED_PRE_KDA = False
else:
    HAVE_FUSED_PRE_KDA = callable(causal_conv1d_bwd_function)


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.skipif(not HAVE_FUSED_PRE_KDA, reason="causal-conv1d backward is not installed.")
class TestFusedPreKDA:
    """Validate KDA's fused preprocessing against the unfused module path."""

    @pytest.fixture(scope="function", autouse=True)
    def setup_method(self):
        """Initialize the single-rank model-parallel test environment."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)
        yield
        Utils.destroy_model_parallel()

    def _build_kda(
        self,
        *,
        fusion: bool,
        f_lora_rank: int | None,
        gate_lora_rank: int | None,
        deterministic_mode: bool | None = None,
    ) -> KimiDeltaAttention:
        if deterministic_mode is None:
            deterministic_mode = not fusion
        config = replace(
            _make_config(f_lora_rank=f_lora_rank, gate_lora_rank=gate_lora_rank),
            deterministic_mode=deterministic_mode,
            gdn_pre_gated_delta_rule_fusion=fusion,
        )
        return build_kda(config)

    @staticmethod
    def _compare_forward_backward(reference, fused, hidden_states, packed_seq_params=None):
        reference_input = hidden_states.detach().clone().requires_grad_(True)
        fused_input = hidden_states.detach().clone().requires_grad_(True)
        reference.zero_grad(set_to_none=True)
        fused.zero_grad(set_to_none=True)

        reference_output, reference_bias = reference(
            reference_input, None, packed_seq_params=packed_seq_params
        )
        fused_output, fused_bias = fused(fused_input, None, packed_seq_params=packed_seq_params)
        # The fused and the unfused preprocessing round Q/K/V, the decay gate and beta to
        # adjacent BF16 values, and the delta-rule recurrence accumulates that along the
        # sequence: on H100 the outputs differ by up to 2.5 BF16 ulps of their ~0.4 range
        # (4.9e-3 at most over 2500 random inputs, packed and unpacked), so a 4e-3 tolerance
        # had no margin and failed on single ranks in CI.
        torch.testing.assert_close(fused_output, reference_output, atol=8e-3, rtol=8e-3)
        assert fused_bias == reference_bias

        grad_output = torch.linspace(
            -0.1, 0.1, reference_output.numel(), device=reference_output.device, dtype=torch.float32
        ).reshape(reference_output.shape)
        (reference_output.float() * grad_output).sum().backward()
        (fused_output.float() * grad_output).sum().backward()

        torch.testing.assert_close(fused_input.grad, reference_input.grad, atol=4e-2, rtol=4e-2)
        reference_params = dict(reference.named_parameters())
        fused_params = dict(fused.named_parameters())
        assert fused_params.keys() == reference_params.keys()
        for name in reference_params:
            reference_grad = reference_params[name].grad
            fused_grad = fused_params[name].grad
            assert (fused_grad is None) == (reference_grad is None), name
            if reference_grad is not None:
                torch.testing.assert_close(
                    fused_grad,
                    reference_grad,
                    atol=4e-2,
                    rtol=4e-2,
                    msg=lambda msg, param_name=name: f"{param_name} grad mismatch: {msg}",
                )

    @pytest.mark.parametrize(
        ("f_lora_rank", "gate_lora_rank"),
        [(None, None), (16, None), (None, 12), (8, 12)],
        ids=[
            "legacy-fused",
            "low-rank-f-full-rank-gate",
            "full-rank-f-low-rank-gate",
            "low-rank-f-low-rank-gate",
        ],
    )
    def test_fused_and_unfused_forward_backward_match(self, f_lora_rank, gate_lora_rank):
        """Match all legacy, full-rank, and low-rank projection combinations."""

        reference = self._build_kda(
            fusion=False, f_lora_rank=f_lora_rank, gate_lora_rank=gate_lora_rank
        )
        fused = self._build_kda(fusion=True, f_lora_rank=f_lora_rank, gate_lora_rank=gate_lora_rank)
        fused.load_state_dict(reference.state_dict())
        hidden_states = torch.randn(
            (32, 2, reference.config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )

        self._compare_forward_backward(reference, fused, hidden_states)

    def test_activation_recompute_initial_forward_skips_backward_state(self, monkeypatch):
        """Allocate Q/K SiLU state only in the backward-triggered recomputation."""

        config = replace(
            _make_config(f_lora_rank=8, gate_lora_rank=12),
            deterministic_mode=False,
            gdn_pre_gated_delta_rule_fusion=True,
            recompute_granularity="selective",
            recompute_modules=["gdn"],
        )
        kda = build_kda(config)
        hidden_states = torch.randn(
            (32, 2, config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        save_silu_calls = []
        original_forward = fused_pre_kda_module._triton_pre_kda_forward

        def record_save_silu(*args, **kwargs):
            save_silu = kwargs["save_silu"]
            save_silu_calls.append(save_silu)
            result = original_forward(*args, **kwargs)
            if not save_silu:
                assert result[6] is None
            return result

        monkeypatch.setattr(fused_pre_kda_module, "_triton_pre_kda_forward", record_save_silu)

        output, _ = kda(hidden_states, None)
        assert save_silu_calls == [False]

        output.float().sum().backward()

        assert save_silu_calls == [False, True]
        assert hidden_states.grad is not None
        assert kda.conv1d.weight.grad is not None

    def test_fused_and_unfused_packed_low_rank_forward_backward_match(self):
        """Match packed THD forward and backward with an independent F projection."""

        reference = self._build_kda(
            fusion=False, f_lora_rank=16, gate_lora_rank=None, deterministic_mode=False
        )
        fused = self._build_kda(
            fusion=True, f_lora_rank=16, gate_lora_rank=None, deterministic_mode=False
        )
        fused.load_state_dict(reference.state_dict())
        hidden_states = torch.randn(
            (32, 1, reference.config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        cu_seqlens = torch.tensor(
            [0, 1, 5, 13, 32], device=torch.cuda.current_device(), dtype=torch.int32
        )
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=19,
            max_seqlen_kv=19,
            total_tokens=hidden_states.shape[0],
        )

        self._compare_forward_backward(
            reference, fused, hidden_states, packed_seq_params=packed_seq_params
        )

    def test_fusion_rejects_deterministic_mode(self):
        """Reject the nondeterministic fusion when deterministic execution is required."""

        with pytest.raises(ValueError, match="Pre-GDR fusion is non-deterministic"):
            self._build_kda(
                fusion=True, f_lora_rank=16, gate_lora_rank=None, deterministic_mode=True
            )


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.skipif(not HAVE_FUSED_PRE_KDA, reason="causal-conv1d backward is not installed.")
@pytest.mark.parametrize("linear_cp_mode", ["headwise", "chunkwise"])
def test_fused_low_rank_kda_parallel_correctness(tmp_path_dist_ckpt, linear_cp_mode, run_config):
    """Cover independent low-rank tensors across both KDA CP communication modes."""

    # dev's chunkwise linear CP now requires a contiguous layout (GDP CP support, #6815); the
    # default (zigzag) is rejected. headwise is unconstrained, so only override it for chunkwise.
    layout_override = {"linear_cp_layout": "contiguous"} if linear_cp_mode == "chunkwise" else {}
    config = replace(
        _make_config(linear_cp_mode=linear_cp_mode, f_lora_rank=8, gate_lora_rank=12),
        deterministic_mode=False,
        gdn_pre_gated_delta_rule_fusion=True,
        **layout_override,
    )
    _test_parallel_attention_correctness(
        transformer_config=config,
        transformer_layer_spec=hybrid_stack_spec.submodules.kda_layer,
        tmp_path_dist_ckpt=tmp_path_dist_ckpt,
        atol=1e-2,
        rtol=1e-2,
        input_grad_atol=3.2e-2,
        input_grad_rtol=1e-2,
        cosine_similarity_threshold=0.9999,
        compare_param_grads=True,
        tp=1,
        cp=2,
        seed=42,
        sequence_length=128,
        micro_batch_size=2,
        sequence_packing=True,
    )


def test_kda_pre_gdr_mode_cli():
    """The CLI and Python config expose the same three modes and default."""
    from argparse import ArgumentParser
    from dataclasses import fields

    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.argument_utils import ArgumentGroupFactory

    parser = ArgumentParser()
    excluded = [f.name for f in fields(TransformerConfig) if f.name != "kda_pre_gdr_mode"]
    ArgumentGroupFactory(TransformerConfig, exclude=excluded).build_group(parser)
    config = _make_config()
    assert parser.parse_args([]).kda_pre_gdr_mode == config.kda_pre_gdr_mode == "regular"
    for mode in ("regular", "fast", "memory-efficient"):
        args = parser.parse_args(["--kda-pre-gdr-mode", mode])
        fused = replace(config, gdn_pre_gated_delta_rule_fusion=True, **vars(args))
        assert fused.kda_pre_gdr_mode == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["--kda-pre-gdr-mode", "unknown"])
    with pytest.raises(ValueError, match="kda_pre_gdr_mode"):
        replace(config, gdn_pre_gated_delta_rule_fusion=True, kda_pre_gdr_mode="unknown")


@pytest.mark.parametrize("mode", ["fast", "memory-efficient"])
def test_kda_pre_gdr_mode_requires_fusion(mode):
    """Non-default modes require the fused KDA implementation."""
    with pytest.raises(ValueError, match="gdn_pre_gated_delta_rule_fusion"):
        replace(_make_config(), kda_pre_gdr_mode=mode)
    with pytest.raises(ValueError, match="kda_pre_gdr_mode"):
        replace(
            _make_config(),
            experimental_attention_variant="gdn",
            gdn_pre_gated_delta_rule_fusion=True,
            kda_pre_gdr_mode=mode,
        )


def test_kda_f_proj_recompute_validation():
    """Local expansion requires a low-rank F projection and excludes whole KDA replay."""
    with pytest.raises(ValueError, match="low-rank"):
        replace(_make_config(), recompute_granularity="selective", recompute_modules=["kda_f_proj"])
    with pytest.raises(ValueError, match="gdn already includes"):
        replace(
            _make_config(f_lora_rank=16),
            recompute_granularity="selective",
            recompute_modules=["gdn", "kda_f_proj"],
        )


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA or not HAVE_FUSED_PRE_KDA, reason="requires fused KDA")
@pytest.mark.parametrize(
    "cp_size,rank,me,modules,mxfp8",
    [
        (1, None, True, (), False),
        (1, 16, True, ("gdn_norm_out",), False),
        (1, 16, True, ("gdn",), False),
        (2, 16, True, (), False),
        (2, 16, True, ("kda_f_proj", "gdn_norm_out"), False),
        (1, 32, False, (), True),
        (1, 32, False, ("kda_f_proj",), True),
        (1, 32, False, ("gdn_norm_out",), True),
        (1, 32, True, (), True),
        (1, 32, True, ("kda_f_proj",), True),
        (1, 32, True, ("gdn_norm_out",), True),
        (1, 32, True, ("kda_f_proj", "gdn_norm_out"), True),
        (1, 32, False, ("gdn",), True),
    ],
)
def test_memory_efficient_pre_kda(cp_size, rank, me, modules, mxfp8, monkeypatch):
    """Check output and all gradients, alias lifetime, replay count and halo reuse."""
    whole = "gdn" in modules
    replay_f = "kda_f_proj" in modules
    replay_norm = "gdn_norm_out" in modules
    if mxfp8:
        te = pytest.importorskip("transformer_engine.pytorch")
        available, reason = te.is_mxfp8_available(return_reason=True)
        if not available:
            pytest.skip(reason)
    if Utils.world_size % cp_size:
        pytest.skip("requires a multiple of the CP size")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        model_parallel_cuda_manual_seed(42)
        config = replace(
            _make_config(f_lora_rank=rank),
            context_parallel_size=cp_size,
            linear_cp_mode="chunkwise",
            linear_cp_layout="contiguous",
            cp_partition_mode="contiguous",
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=256 // cp_size,
            gdn_pre_gated_delta_rule_fusion=True,
        )
        if mxfp8:
            # Align the duplicated beta projection for MXFP8.
            config = replace(
                config,
                fp8="e4m3",
                fp8_recipe="mxfp8",
                gdn_gated_output_norm_fusion=True,
                linear_num_key_heads=32,
                linear_num_value_heads=32,
            )
        # A whole-KDA checkpoint sums the projection gradients before adding the
        # residual. Match this BF16 accumulation order on both sides when testing
        # that the memory policy is inactive under whole-KDA recomputation.
        reference_config = (
            replace(config, recompute_granularity="selective", recompute_modules=["gdn"])
            if whole
            else config
        )
        base = build_kda(reference_config)
        efficient = build_kda(
            replace(
                config,
                kda_pre_gdr_mode="memory-efficient" if me else "regular",
                recompute_granularity="selective" if modules else None,
                recompute_modules=list(modules),
            )
        )
        efficient.load_state_dict(base.state_dict())
        from megatron.core.distributed.fsdp.fsdp_unit_collector import FsdpUnitCollector

        collector = FsdpUnitCollector()
        collector.collect(efficient)
        assert collector.is_partially_recomputed(efficient) == (me or bool(modules))
        # A document straddles the rank boundary with only two tokens on the left.
        cu = torch.tensor([0, 126, 256], device="cuda", dtype=torch.int32)
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=130,
            max_seqlen_kv=130,
            cp_partition_mode="contiguous",
            total_tokens=256,
        )
        states = torch.randn(
            256 // cp_size, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        x = states.detach().requires_grad_()
        with get_fp8_context(config):
            expected, _ = base(x, None, packed_seq_params=packed)
        expected = x + expected
        grad = torch.randn_like(expected)
        expected.backward(grad)

        calls, buffers, exchanges, norms = [], [], [], []
        norm = efficient._apply_gated_norm

        def record_norm(*args, **kwargs):
            norms.append(1)
            return norm(*args, **kwargs)

        monkeypatch.setattr(efficient, "_apply_gated_norm", record_norm)
        expansions = []
        if rank is not None:
            efficient.f_b_proj.register_forward_pre_hook(
                lambda module, args: expansions.append(args[0].shape[-1])
            )
        original = fused_pre_kda_module._triton_pre_kda_forward
        exchange = fused_pre_kda_module._start_left_boundary_exchange

        def record(*args, **kwargs):
            outputs = original(*args, **kwargs)
            calls.append(kwargs["save_silu"])
            if len(calls) == 1:
                buffers.extend(t.untyped_storage() for t in outputs[:6])
                if rank is not None:
                    # Both paths use views for compatible projection inputs.
                    assert outputs[3].data_ptr() == args[2].data_ptr()
                    assert outputs[5].data_ptr() == args[1].data_ptr()
            return outputs

        def count_exchange(*args, **kwargs):
            exchanges.append(1)
            return exchange(*args, **kwargs)

        monkeypatch.setattr(fused_pre_kda_module, "_triton_pre_kda_forward", record)
        monkeypatch.setattr(fused_pre_kda_module, "_start_left_boundary_exchange", count_exchange)
        y = states.detach().requires_grad_()
        if mxfp8:
            seen = []
            for proj in efficient._projections_reading_hidden_states():
                proj.register_forward_pre_hook(
                    lambda module, args: seen.append(is_mxfp8tensor(args[0]))
                )
        with get_fp8_context(config):
            actual, _ = efficient(y, None, packed_seq_params=packed)
        actual = y + actual
        if mxfp8:
            assert seen == [True] * 4
            assert efficient.out_proj.save_original_input == replay_norm
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if not whole:
            released = {0, 1, 2, 4} if me else set()
            if rank is None and me:
                released.update((3, 5))
            if replay_f:
                released.add(5)
            assert {i for i, storage in enumerate(buffers) if not storage.nbytes()} == released
        actual.backward(grad)
        assert calls == ([False, True] if me or whole else [True])
        assert len(norms) == (2 if replay_norm or whole else 1)
        if rank is not None:
            assert expansions == [rank] * (2 if replay_f or whole else 1)
        assert len(exchanges) == (1 if cp_size > 1 else 0)
        torch.testing.assert_close(y.grad, x.grad, atol=1e-3, rtol=1e-3)
        for name, param in efficient.named_parameters():
            torch.testing.assert_close(
                param.grad,
                base.get_parameter(name).grad,
                atol=1e-3,
                rtol=1e-3,
                msg=lambda msg, key=name: f"{key}: {msg}",
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FUSED_PRE_KDA, reason="requires fused KDA")
@pytest.mark.parametrize(
    "cp_size,local_tokens,dim,packed,expected",
    [
        (1, 128, 128, True, True),
        (2, 128, 128, True, True),
        (1, 128, 128, False, True),
        (1, 127, 128, True, False),
        (1, 128, 64, True, False),
    ],
)
def test_fast_kda_preprocessing(cp_size, local_tokens, dim, packed, expected, monkeypatch):
    """Compare every output and gradient including short documents across a CP split."""
    from megatron.core import parallel_state
    from megatron.core.fusions import kda_fast

    if Utils.world_size % cp_size:
        pytest.skip("requires a multiple of the CP size")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        group = parallel_state.get_context_parallel_group()
        generator = torch.Generator(device="cuda").manual_seed(49 + group.rank())

        def sample(*shape):
            return torch.randn(*shape, device="cuda", generator=generator, dtype=torch.bfloat16)

        heads = 4
        c = heads * dim
        inputs = [sample(local_tokens, 1, k) for k in (3 * c, c, c, heads)]
        inputs.append(sample(3 * c, 1, 4) * 0.1)
        for value in inputs:
            value.requires_grad_()
        bounds = [0]
        if packed:
            bounds.extend([1, 31, 32, 33, 67])
            if cp_size == 2:
                bounds.extend([126, 129, 130, 161])
        bounds.append(local_tokens * cp_size)
        cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")

        def apply(fast):
            return fused_pre_kda_module.fused_streamed_pre_kda(
                *inputs,
                None,
                num_heads=heads,
                head_dim=dim,
                cp_group=group,
                cu_seqlens=cu,
                replay_state=fused_pre_kda_module.KDAReplayState(
                    reuse_views=True, prefer_speed=fast
                ),
            )

        baseline = apply(False)
        grad = [sample(*v.shape).to(v.dtype) * 0.01 for v in baseline]
        reference = torch.autograd.grad(baseline, inputs, grad)
        calls = []
        launch = kda_fast.rolling_conv

        def record(*args, **kwargs):
            calls.append(kwargs.get("dx") is not None)
            return launch(*args, **kwargs)

        monkeypatch.setattr(kda_fast, "rolling_conv", record)
        actual = apply(True)
        torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
        grads = torch.autograd.grad(actual, inputs, grad)
        assert calls == ([False, True] if expected else [])
        torch.testing.assert_close(grads, reference, atol=1e-3, rtol=1e-3)
    finally:
        Utils.destroy_model_parallel()
