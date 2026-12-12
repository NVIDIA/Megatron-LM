# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_logging import (
    destroy_moe_metrics_tracker,
    get_moe_metrics_tracker,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        yield
    finally:
        destroy_moe_metrics_tracker()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "chunks, per_token, lengths, recompute",
    [
        (2, False, None, None),
        (4, True, (7, 5), None),
        (4, False, (7, 3), "full"),
        (2, True, (6, 4), "selective"),
    ],
    ids=["unmasked", "padded_with_z_loss", "full_recompute", "moe_recompute"],
)
def test_chunked_seq_aux_loss(model_parallel, chunks, per_token, lengths, recompute):
    """Splitting expert work preserves the unchunked sequence loss and its gradients."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=1,
        num_moe_experts=4,
        moe_ffn_hidden_size=8,
        moe_router_topk=2,
        moe_router_pre_softmax=True,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=0.25,
        moe_z_loss_coeff=0.125 if per_token else None,
        calculate_per_token_loss=per_token,
        recompute_granularity=recompute,
        recompute_method="uniform" if recompute == "full" else None,
        recompute_num_layers=1 if recompute == "full" else None,
        recompute_modules=["moe"] if recompute == "selective" else None,
        use_cpu_initialization=True,
        add_bias_linear=False,
        bias_activation_fusion=False,
        hidden_dropout=0.0,
    )
    local = get_gpt_layer_local_submodules(num_experts=4, moe_grouped_gemm=False)
    spec = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(mlp=local.mlp, mlp_bda=local.mlp_bda),
    )
    device = torch.cuda.current_device()
    block = TransformerBlock(config, spec, post_layer_norm=False).to(device)
    moe = block.layers[0].mlp
    with torch.no_grad():
        moe.router.weight.copy_(torch.eye(4, device=device))

    # Different parts of each sample favor different expert pairs.
    first_pair = torch.tensor([2.0, 1.0, -1.0, -2.0], device=device)
    first_sample = torch.stack([first_pair] * 4 + [-first_pair] * 3)
    hidden = torch.stack((first_sample, -first_sample.roll(2, dims=0)), dim=1)
    mask = None
    if lengths is not None:
        valid_lengths = torch.tensor(lengths, device=device)[:, None]
        mask = torch.arange(hidden.size(0), device=device) >= valid_lengths

    def run(num_chunks):
        block.config.mlp_chunks_for_training = num_chunks
        block.zero_grad(set_to_none=True)
        destroy_moe_metrics_tracker()
        inputs = hidden.detach().requires_grad_()
        expert_rows = []
        with moe.experts.register_forward_pre_hook(
            lambda module, args: expert_rows.append(args[0].size(0))
        ):
            output = block(inputs, attention_mask=None, padding_mask=mask)
        # The zero seed isolates the sequence loss. The nonzero seed includes the main gradient.
        output.backward(torch.ones_like(output) if per_token else torch.zeros_like(output))
        seq_loss = get_moe_metrics_tracker().metrics["seq_load_balancing_loss"].values
        return max(expert_rows), {
            "output": output.detach(),
            "router_gradient": moe.router.weight.grad.detach(),
            "input_gradient": inputs.grad,
            "seq_load_balancing_loss": seq_loss.clone(),
        }

    full_rows, reference = run(1)
    chunk_rows, actual = run(chunks)
    assert chunk_rows < full_rows
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    # Different chunk sizes may change reduction order. Replaying the same chunks
    # must preserve the output, logged loss, and both gradients bit for bit.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        _, first = run(chunks)
        for _ in range(2):
            _, replay = run(chunks)
            for name, expected in first.items():
                assert torch.equal(
                    expected.contiguous().reshape(-1).view(torch.uint8),
                    replay[name].contiguous().reshape(-1).view(torch.uint8),
                ), name
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
