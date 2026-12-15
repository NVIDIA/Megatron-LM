# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Gate GDP output-norm replay, dependency order, stale state, and live memory."""

import json
import os
from pathlib import Path

import pytest
import torch

from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_product import (
    HAVE_EINOPS,
    HAVE_FLA,
    HAVE_MAMBA_SSM,
    GatedDeltaProductMixer,
    causal_conv1d_fn,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(
    not (HAVE_MAMBA_SSM and HAVE_EINOPS and HAVE_FLA and causal_conv1d_fn is not None),
    reason='requires mamba-ssm, einops, causal-conv1d and FLA',
)
@pytest.mark.parametrize('qkv_recompute', [False, True])
@pytest.mark.parametrize('two_stage', [False, True])
def test_norm_out_recompute_exact_three_updates_and_reduces_memory(
    monkeypatch, qkv_recompute, two_stage, tmp_path
):
    monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '1')
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        modules = ['gdp_in_proj'] + (['gdp_qkv'] if qkv_recompute else [])

        def build(extra):
            config = TransformerConfig(
                num_layers=1,
                hidden_size=2688,
                num_attention_heads=32,
                mamba_num_heads=16,
                mamba_head_dim=64,
                mamba_num_groups=16,
                mamba_state_dim=128,
                params_dtype=torch.bfloat16,
                bf16=True,
                init_method_std=0.0173,
                gdp_backend='fla',
                recompute_granularity='selective',
                recompute_modules=modules + extra,
            )
            pg = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
            module = GatedDeltaProductMixer(
                config,
                gdp_stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
                2688,
                layer_number=1,
                pg_collection=pg,
            ).cuda()
            return Float16Module(config, module).module

        baseline = build([])
        candidate = build(['gdp_norm_out'])
        candidate.load_state_dict(baseline.state_dict())
        assert baseline.supports_two_stage_attention()
        assert candidate.supports_two_stage_attention()
        source = torch.randn(8192, 4, 2688, device='cuda', dtype=torch.bfloat16)
        upstream = torch.randn_like(source)
        named = [dict(m.named_parameters()) for m in [baseline, candidate]]
        masters = [
            {n: torch.nn.Parameter(p.detach().float()) for n, p in values.items()}
            for values in named
        ]
        optimizers = [
            torch.optim.AdamW(
                list(values.values()),
                lr=2.16e-4,
                betas=(0.9, 0.95),
                weight_decay=0.1,
                foreach=False,
            )
            for values in masters
        ]
        comparisons = 0
        saved_bytes = []

        def run(module):
            module.zero_grad(set_to_none=True)
            x = source.clone().requires_grad_()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state().clone()
            if two_stage:
                intermediate = module.forward_pre_attn_and_core_attn(x)
                out, _ = module.forward_post_core_attn(intermediate)
            else:
                out, _ = module(x)
            torch.cuda.synchronize()
            forward_live = torch.cuda.memory_allocated() - before
            out.backward(upstream)
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
            values = {'output': out.detach().clone(), 'input_gradient': x.grad.clone()}
            values.update({n: p.grad.clone() for n, p in module.named_parameters()})
            return values, forward_live

        for step in range(3):
            expected, reference_bytes = run(baseline)
            actual, candidate_bytes = run(candidate)
            assert expected.keys() == actual.keys()
            for name in expected:
                assert torch.equal(expected[name], actual[name]), f'step{step} {name}'
                comparisons += 1
            saved_bytes.append(reference_bytes - candidate_bytes)
            # This specifically exercises repeated checkpoint objects after real
            # parameter changes, rather than three reuses of a single gradient.
            for master, optimizer, parameters, gradients in zip(
                masters, optimizers, named, [expected, actual]
            ):
                for name, parameter in master.items():
                    parameter.grad = gradients[name].float()
                optimizer.step()
                with torch.no_grad():
                    for name, parameter in parameters.items():
                        parameter.copy_(master[name].to(parameter.dtype))
            for name in masters[0]:
                assert torch.equal(masters[0][name], masters[1][name]), name
                for key, state in optimizers[0].state[masters[0][name]].items():
                    assert torch.equal(state, optimizers[1].state[masters[1][name]][key])
        payload = 8192 * 4 * 1024 * 2
        assert min(saved_bytes) >= 1.5 * payload, saved_bytes
        record = {
            'passed': True,
            'qkv_recompute': qkv_recompute,
            'two_stage': two_stage,
            'updates': 3,
            'bitwise_tensor_comparisons': comparisons,
            'saved_forward_live_bytes_per_pass': saved_bytes,
            'expected_norm_payload_bytes': payload,
            'precision': 'Actual BF16 trainer wrapper incl A_log/dt_bias; FP32 AdamW reference masters',
            'scope': 'One full-width GDP mixer, not whole-model or convergence proof',
        }
        root = Path(os.environ.get('MFU_GATE_REPORT_ROOT', tmp_path))
        root.mkdir(parents=True, exist_ok=True)
        (
            root / f'rank{torch.distributed.get_rank()}-qkv{qkv_recompute}-staged{two_stage}.json'
        ).write_text(json.dumps(record, indent=2) + '\n')
    finally:
        Utils.destroy_model_parallel()
