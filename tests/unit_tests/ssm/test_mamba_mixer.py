# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
from einops import rearrange

from megatron.core.inference.contexts.static_context import StaticInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayerSubmodules
from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.internal
class TestMambaMixer:

    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def get_mixer(
        self,
        tp_size=1,
        cp_size=1,
        use_mem_eff_path=True,
        batch_invariant=False,
        params_dtype=torch.float32,
    ):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            hidden_size=256,  # The Mamba layer places several constraints on this
            # Need to specify num_attention_heads and num_layers or TransformerConfig
            # will generate errors.
            num_layers=1,
            num_attention_heads=1,
            use_cpu_initialization=True,
            use_mamba_mem_eff_path=use_mem_eff_path,
            params_dtype=params_dtype,
        )
        # Only the mixer's decode caches depend on it; skip the full mode validation.
        transformer_config.batch_invariant_mode = batch_invariant
        assert isinstance(hybrid_stack_spec.submodules, HybridStackSubmodules)
        assert isinstance(hybrid_stack_spec.submodules.mamba_layer.submodules, MambaLayerSubmodules)
        assert isinstance(
            hybrid_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
            MambaMixerSubmodules,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        mixer = MambaMixer(
            transformer_config,
            hybrid_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
            transformer_config.hidden_size,
            layer_number=1,
            pg_collection=pg_collection,
        )
        mixer.cuda()
        return mixer

    @pytest.mark.parametrize(
        "tp_size,cp_size,use_mem_eff_path",
        [
            (1, 1, True),
            (1, 1, False),
            (8, 1, True),
            (4, 2, True),
            (2, 4, True),
            (1, 8, True),
            (1, 8, False),
        ],
    )
    def test_gpu_forward(self, tp_size, cp_size, use_mem_eff_path):
        mixer = self.get_mixer(1, 1, use_mem_eff_path)
        micro_batch_size = 2
        sequence_length = 32
        hidden_states = torch.ones((sequence_length, micro_batch_size, mixer.config.hidden_size))
        hidden_states = hidden_states.cuda()
        output, bias = mixer(hidden_states)
        assert mixer.config.mamba_num_heads == None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == mixer.config.hidden_size
        assert output.dtype == torch.float32

    @pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
    @pytest.mark.parametrize("two_stage", [False, True], ids=["forward", "two_stage"])
    def test_batch_first_ssm_matches_sequence_first(self, two_stage, tp_size, monkeypatch):
        """Both training layouts, and the gated default, give the same outputs and gradients."""
        if Utils.world_size < tp_size:
            pytest.skip(f"needs {tp_size} GPUs")
        mixer = self.get_mixer(tp_size=tp_size)
        gate = mixer._use_batch_first_ssm
        # TF32 would make the two GEMM layouts differ by more than the layout change itself.
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        # mamba_ssm accumulates the A_log and dt_bias gradients with atomics unless
        # MAMBA_DETERMINISTIC is set, which would vary them between the two runs.
        monkeypatch.setenv("MAMBA_DETERMINISTIC", "1")
        # causal_conv1d does the same for the conv1d weight and bias gradients; its switch
        # takes effect from causal_conv1d 1.6.0 and is a no-op on older builds.
        monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")

        # Two SSM chunks and a batch that differs from both other dims, so a swapped
        # sequence/batch dim fails loudly.
        sequence_length, micro_batch_size = 2 * mixer.chunk_size, 3
        generator = torch.Generator(device="cuda").manual_seed(0)
        shape = (sequence_length, micro_batch_size, mixer.config.hidden_size)
        hidden_states = torch.randn(shape, device="cuda", generator=generator)
        output_grad = torch.randn(shape, device="cuda", generator=generator)

        def run(batch_first):
            # None keeps the real gate, so every call site must agree on the layout.
            patched = gate if batch_first is None else (lambda inference_mode: batch_first)
            monkeypatch.setattr(mixer, "_use_batch_first_ssm", patched)
            mixer.zero_grad(set_to_none=True)
            x = hidden_states.clone().requires_grad_()
            if two_stage:
                output, _ = mixer.forward_post_core_attn(mixer.forward_pre_attn_and_core_attn(x))
            else:
                output, _ = mixer(x)
            output.backward(output_grad)
            param_grads = {name: param.grad.clone() for name, param in mixer.named_parameters()}
            return output.detach(), x.grad, param_grads

        ref_output, ref_input_grad, ref_param_grads = run(batch_first=False)
        output, input_grad, param_grads = run(batch_first=True)

        assert output.shape == shape
        torch.testing.assert_close(output, ref_output)
        torch.testing.assert_close(input_grad, ref_input_grad)
        gated_output, gated_input_grad, _ = run(batch_first=None)
        torch.testing.assert_close(gated_output, ref_output)
        torch.testing.assert_close(gated_input_grad, ref_input_grad)
        # Weight gradients reduce over tokens, which the batch-first layout visits in a
        # different order, so they match only up to fp32 summation error (~1e-6 of the max).
        assert param_grads.keys() == ref_param_grads.keys()
        for name, grad in param_grads.items():
            ref_grad = ref_param_grads[name]
            torch.testing.assert_close(
                grad,
                ref_grad,
                rtol=0,
                atol=1e-5 * ref_grad.abs().max().item(),
                msg=lambda m: f"{name}: {m}",
            )

    @pytest.mark.parametrize("tp_size,expected", [(1, True), (4, True), (8, False)])
    def test_batch_first_ssm_needs_narrower_copies(self, tp_size, expected):
        """Batch-first is used only while the full-width input and output are the smaller copies."""
        if Utils.world_size < tp_size:
            pytest.skip(f"needs {tp_size} GPUs")
        mixer = self.get_mixer(tp_size=tp_size)
        # hidden 256 -> d_inner 512 and in_proj 3080 (8 heads, 8 groups of state 128): the old
        # layout copies 6672 / tp elements per token (834 at TP 8), batch-first up to 4 * 256.
        assert mixer._use_batch_first_ssm(inference_mode=False) == expected
        assert not mixer._use_batch_first_ssm(inference_mode=True)

    @pytest.mark.parametrize(
        "cp_size,use_mem_eff_path,fp8_wrapped",
        [(2, True, False), (1, False, False), (1, True, True)],
        ids=["cp2", "no_mem_eff_path", "fp8_inference_wrapped"],
    )
    def test_batch_first_ssm_falls_back(self, cp_size, use_mem_eff_path, fp8_wrapped):
        """Context parallel, the non-mem-eff path and FP8 inference padding stay sequence-first."""
        if Utils.world_size < cp_size:
            pytest.skip(f"needs {cp_size} GPUs")
        mixer = self.get_mixer(cp_size=cp_size, use_mem_eff_path=use_mem_eff_path)
        if fp8_wrapped:
            fp8_utils = pytest.importorskip("megatron.core.fp8_utils")
            if fp8_utils.Fp8Padding is None:
                pytest.skip("needs TE FP8 padding")
            fp8_utils.prepare_model_for_fp8_inference(mixer)
        assert not mixer._use_batch_first_ssm(inference_mode=False)

    @pytest.mark.parametrize(
        "config_overrides",
        [
            {"sequence_parallel": True},
            {"dynamic_context_parallel": True},
            {"recompute_granularity": "selective", "recompute_modules": ["mhc"]},
            {"recompute_granularity": "selective", "recompute_modules": ["residual_stream"]},
        ],
        ids=[
            "sequence_parallel",
            "dynamic_context_parallel",
            "mhc_recompute",
            "residual_stream_recompute",
        ],
    )
    def test_batch_first_ssm_config_fallbacks(self, config_overrides):
        """SP, dynamic CP and replay of the mixer input by recompute stay sequence-first."""
        mixer = self.get_mixer()
        assert mixer._use_batch_first_ssm(inference_mode=False)
        # Set after construction: the gate reads them per call, and SP needs TP > 1 to validate.
        for name, value in config_overrides.items():
            setattr(mixer.config, name, value)
        assert not mixer._use_batch_first_ssm(inference_mode=False)

    def test_variable_batch_size_inference(self):
        mixer = self.get_mixer()

        # Test cases where batch size decreases, remains the same, and increases
        micro_batch_sizes = [4, 2, 2, 8]
        sequence_length = 32
        inference_context = StaticInferenceContext(
            max_batch_size=max(micro_batch_sizes), max_sequence_length=sequence_length
        )

        with InferenceMode.active():
            for micro_batch_size in micro_batch_sizes:
                inference_context.max_seqlen = inference_context.max_sequence_length
                inference_context.seqlen_offset = inference_context.sequence_len_offset
                hidden_states = torch.ones(
                    (sequence_length, micro_batch_size, mixer.config.hidden_size)
                )
                hidden_states = hidden_states.cuda()
                output, bias = mixer(hidden_states, inference_context=inference_context)
                assert mixer.config.mamba_num_heads == None
                assert output.shape[0] == sequence_length
                assert output.shape[1] == micro_batch_size
                assert output.shape[2] == mixer.config.hidden_size
                assert output.dtype == torch.float32

    @staticmethod
    def _ssm_decode_one_request_at_a_time(mixer, zxBCdt, conv_state, ssm_state):
        """Decode a batch-first (b, 1, proj) input with one single-request ssm_decode call per
        request, updating that request's slot of the conv/SSM states in place."""
        return torch.cat(
            [
                mixer.ssm_decode(
                    zxBCdt[i : i + 1],
                    conv_state=conv_state[i : i + 1],
                    ssm_state=ssm_state[i : i + 1],
                )
                for i in range(zxBCdt.shape[0])
            ]
        )

    def test_ssm_decode_is_batch_separable(self):
        """ssm_decode on a batch-first input decodes each request on its own state slot."""
        mixer = self.get_mixer()
        batch_size = 2
        zxBCdt = torch.randn(batch_size, 1, mixer.in_proj.weight.shape[0], device="cuda")
        conv_shape, ssm_shape = mixer.mamba_state_shapes_per_request()
        conv_state = torch.randn(batch_size, *conv_shape, device="cuda")
        ssm_state = torch.randn(batch_size, *ssm_shape, device="cuda")
        conv_ref, ssm_ref = conv_state.clone(), ssm_state.clone()

        with torch.no_grad(), InferenceMode.active():
            y = mixer.ssm_decode(zxBCdt, conv_state=conv_state, ssm_state=ssm_state)
            y_ref = self._ssm_decode_one_request_at_a_time(mixer, zxBCdt, conv_ref, ssm_ref)

        torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(conv_state, conv_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ssm_state, ssm_ref, atol=1e-5, rtol=1e-5)

    def test_ssm_decode_rejects_sequence_first_input(self):
        """Without batch_indices, a (1, b, proj) input would decode b requests on one slot."""
        mixer = self.get_mixer()
        batch_size = 2
        zxBCdt = torch.randn(1, batch_size, mixer.in_proj.weight.shape[0], device="cuda")
        conv_shape, ssm_shape = mixer.mamba_state_shapes_per_request()
        conv_state = torch.zeros(batch_size, *conv_shape, device="cuda")
        ssm_state = torch.zeros(batch_size, *ssm_shape, device="cuda")

        with torch.no_grad(), InferenceMode.active():
            with pytest.raises(AssertionError, match="one state slot per request"):
                mixer.ssm_decode(zxBCdt, conv_state=conv_state, ssm_state=ssm_state)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_static_decode_is_per_request(self, batch_size):
        """A static-batching decode step advances each request on its own state slot."""
        mixer = self.get_mixer()
        inference_context = StaticInferenceContext(
            max_batch_size=batch_size, max_sequence_length=16
        )
        # Allocate the static state cache and give each request distinct states, as a prefill
        # of `batch_size` requests would.
        conv_state, ssm_state = mixer._get_states_from_cache(inference_context, batch_size)
        conv_state.normal_()
        ssm_state.normal_()
        conv_ref, ssm_ref = conv_state.clone(), ssm_state.clone()

        inference_context.sequence_len_offset = 8
        inference_context.max_seqlen = inference_context.max_sequence_length
        inference_context.seqlen_offset = inference_context.sequence_len_offset
        hidden_states = torch.randn(1, batch_size, mixer.config.hidden_size, device="cuda")
        with torch.no_grad(), InferenceMode.active():
            output, _ = mixer(hidden_states, inference_context=inference_context)

            # Reference: the same projections around one single-request decode per state slot.
            zxBCdt, _ = mixer.in_proj(hidden_states)
            y_ref = self._ssm_decode_one_request_at_a_time(
                mixer, zxBCdt.transpose(0, 1), conv_ref, ssm_ref
            )
            output_ref, _ = mixer.out_proj(y_ref.transpose(0, 1))

        torch.testing.assert_close(output, output_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(conv_state, conv_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ssm_state, ssm_ref, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("refresh_on_eval", [False, True], ids=["direct", "eval"])
    def test_refreshes_decode_cache_in_place(self, refresh_on_eval):
        mixer = self.get_mixer()
        cache_ptr = mixer._inference_cache.A_neg_exp.data_ptr()

        with torch.no_grad():
            mixer.A_log.add_(1.0)
        if refresh_on_eval:
            mixer.train()
            mixer.eval()
        else:
            mixer.refresh_cache()

        torch.testing.assert_close(
            mixer._inference_cache.A_neg_exp, -torch.exp(mixer.A_log.float())
        )
        assert mixer._inference_cache.A_neg_exp.data_ptr() == cache_ptr
        assert not mixer._inference_cache.stale

    @pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "bi"])
    @pytest.mark.parametrize("refresh_on_eval", [False, True], ids=["direct", "eval"])
    def test_refreshes_fp32_param_caches_in_place(self, refresh_on_eval, batch_invariant):
        """Inference reads FP32 conv weight/bias (and, in batch-invariant mode, A and
        dt_bias) from caches that hold exactly the per-step values and refresh in place."""
        mixer = self.get_mixer(batch_invariant=batch_invariant, params_dtype=torch.bfloat16)
        caches = [mixer._inference_cache.conv_weight, mixer._inference_cache.conv_bias]
        if batch_invariant:
            caches += [mixer._inference_cache.A_neg_exp, mixer._inference_cache.dt_bias]
        ptrs = [c.data_ptr() for c in caches]

        with torch.no_grad():
            for p in (mixer.A_log, mixer.dt_bias, mixer.conv1d_weight, mixer.conv1d_bias):
                p.add_(0.5)
        if refresh_on_eval:
            mixer.train()
            mixer.eval()
        else:
            mixer.refresh_cache()
            mixer.eval()  # already refreshed: eval() must not need to refresh again

        with torch.no_grad():
            got = list(
                mixer._get_conv_params(mixer.conv1d_weight, mixer.conv1d_bias, torch.float32)
            )
            bi = mixer._get_batch_invariant_decode_params()
        expected = [
            rearrange(mixer.conv1d_weight, "d 1 w -> d w").float(),
            mixer.conv1d_bias.float(),
        ]
        if batch_invariant:
            got += [bi.A_neg_exp, bi.dt_bias]
            expected += [-torch.exp(mixer.A_log.float()), mixer.dt_bias.float()]
        else:
            assert bi is None
        for g, e in zip(got, expected):
            assert torch.equal(g, e)
        assert [c.data_ptr() for c in got] == ptrs
        # Grad mode (and training) computes the values per call instead.
        weight, _ = mixer._get_conv_params(mixer.conv1d_weight, mixer.conv1d_bias, torch.float32)
        assert weight.data_ptr() != ptrs[0]
        assert mixer._get_batch_invariant_decode_params() is None

    def test_no_batch_invariant_caches_by_default(self):
        mixer = self.get_mixer().eval()
        assert mixer._inference_cache.dt_bias is None
        with torch.no_grad():
            assert mixer._get_batch_invariant_decode_params() is None
            # FP32 parameters need no cast, so the conv kernels read them directly.
            weight, bias = mixer._get_conv_params(
                mixer.conv1d_weight, mixer.conv1d_bias, torch.float32
            )
        assert weight.data_ptr() == mixer.conv1d_weight.data_ptr()
        assert bias.data_ptr() == mixer.conv1d_bias.data_ptr()


class TestMambaMixerErrorChecks:

    @pytest.mark.parametrize(
        "hidden_size, ngroups, tp_size, expected_error_message",
        [
            (65, 8, 1, "d_inner must be evenly divisible by headdim"),
            (96, 8, 2, "nheads must be evenly divisble by tp_size"),  # nheads = 3
            (128, 2, 4, "ngroups must be evenly divisible by tp_size"),
            (128, 8, 4, "nheads must be evenly divisible by ngroups"),  # nheads = 4
        ],
    )
    def test_error_check(self, hidden_size, ngroups, tp_size, expected_error_message):
        Utils.initialize_model_parallel(tp_size)
        transformer_config = TransformerConfig(
            hidden_size=hidden_size,
            num_layers=1,
            num_attention_heads=1,
            use_cpu_initialization=True,
            mamba_num_groups=ngroups,
        )
        assert isinstance(hybrid_stack_spec.submodules, HybridStackSubmodules)
        assert isinstance(hybrid_stack_spec.submodules.mamba_layer.submodules, MambaLayerSubmodules)
        assert isinstance(
            hybrid_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
            MambaMixerSubmodules,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        with pytest.raises(AssertionError, match=expected_error_message):
            MambaMixer(
                transformer_config,
                hybrid_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
                transformer_config.hidden_size,
                pg_collection=pg_collection,
            )
        Utils.destroy_model_parallel()
