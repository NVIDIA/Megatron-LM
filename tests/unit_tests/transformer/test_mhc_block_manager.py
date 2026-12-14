# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from unittest.mock import patch

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    CheckpointWithoutOutputManager,
    initialize_rng_tracker,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock, TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class TestCheckpointWithoutOutputManagerAPI:
    """Test CheckpointWithoutOutput integration with CheckpointWithoutOutputManager."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()
        initialize_rng_tracker(force_reset=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_auto_register(self):
        """CheckpointWithoutOutput auto-registers to manager when ckpt_manager is provided."""
        manager = CheckpointWithoutOutputManager()

        def func(x):
            return x * 2 + 1

        input_t = torch.randn(4, 4, device='cuda', requires_grad=True)

        ckpt = CheckpointWithoutOutput(ckpt_manager=manager)
        y = ckpt.checkpoint(func, input_t)

        assert len(manager.checkpoints) == 1
        assert manager.checkpoints[0] is ckpt

        ckpt2 = CheckpointWithoutOutput(ckpt_manager=manager)
        y2 = ckpt2.checkpoint(torch.nn.functional.gelu, y)

        assert len(manager.checkpoints) == 2
        assert manager.checkpoints[1] is ckpt2

        loss = y2.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss)
        loss.backward()

        assert input_t.grad is not None

    def test_discard_is_noop_with_manager(self):
        """discard_output_and_register_recompute is a NO-OP when ckpt_manager is set."""
        manager = CheckpointWithoutOutputManager()

        def func1(x):
            return x * 2

        def func2(x):
            return torch.nn.functional.gelu(x)

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        y1_ref = func1(input_ref)
        y2_ref = func2(y1_ref)
        loss_ref = y2_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        ckpt1 = CheckpointWithoutOutput(ckpt_manager=manager)
        y1 = ckpt1.checkpoint(func1, input_ckpt)
        ckpt1.discard_output_and_register_recompute(y1)

        ckpt2 = CheckpointWithoutOutput(ckpt_manager=manager)
        y2 = ckpt2.checkpoint(func2, y1)
        ckpt2.discard_output_and_register_recompute(y2)

        assert y1.untyped_storage().size() > 0, "y1 should NOT be discarded yet"
        assert y2.untyped_storage().size() > 0, "y2 should NOT be discarded yet"

        loss_ckpt = y2.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        assert y1.untyped_storage().size() == 0, "y1 should be discarded after manager call"
        assert y2.untyped_storage().size() == 0, "y2 should be discarded after manager call"

        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(grad_ckpt, grad_ref, atol=1e-6)

    def test_backward_compat_without_manager(self):
        """CheckpointWithoutOutput without ckpt_manager should work exactly as before."""

        def func(x):
            return torch.nn.functional.gelu(x)

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        y_ref = func(input_ref)
        z_ref = y_ref * 2
        loss_ref = z_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        ckpt = CheckpointWithoutOutput()
        y = ckpt.checkpoint(func, input_ckpt)
        z = y * 2
        ckpt.discard_output_and_register_recompute(z)

        assert y.untyped_storage().size() == 0

        loss_ckpt = z.sum()
        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(grad_ckpt, grad_ref, atol=1e-6)

    def test_error_handling(self):
        """CheckpointWithoutOutputManager rejects invalid add_checkpoint calls."""
        manager = CheckpointWithoutOutputManager()

        with pytest.raises(TypeError):
            manager.add_checkpoint("not a checkpoint")

        ckpt = CheckpointWithoutOutput()
        with pytest.raises(ValueError):
            manager.add_checkpoint(ckpt)


class TestCheckpointManagerSequentialChain:
    """Test CheckpointWithoutOutputManager with sequential checkpoint chains."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()
        initialize_rng_tracker(force_reset=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_basic_sequential_chain(self):
        """Three sequential checkpoints: gradients match non-checkpointed version."""

        def func1(x):
            return x * 2 + 1

        def func2(x):
            return torch.nn.functional.gelu(x)

        def func3(x):
            return x * x + x

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        y1_ref = func1(input_ref)
        y2_ref = func2(y1_ref)
        y3_ref = func3(y2_ref)
        loss_ref = y3_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        manager = CheckpointWithoutOutputManager()

        y1 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func1, input_ckpt)
        y2 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func2, y1)
        y3 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func3, y2)

        loss_ckpt = y3.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        assert y1.untyped_storage().size() == 0, "y1 storage should be released"
        assert y2.untyped_storage().size() == 0, "y2 storage should be released"
        assert y3.untyped_storage().size() == 0, "y3 storage should be released"

        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(
            grad_ckpt, grad_ref, atol=1e-6
        ), f"Gradients mismatch!\nWith manager: {grad_ckpt}\nReference: {grad_ref}"

    def test_sequential_chain_with_dropout(self):
        """RNG state is restored during recompute so dropout gradients match."""

        def func_with_dropout(x):
            return torch.nn.functional.dropout(x, p=0.3, training=True)

        def func2(x):
            return torch.nn.functional.gelu(x)

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        torch.manual_seed(42)
        torch.cuda.manual_seed(42)

        y1_ref = func_with_dropout(input_ref)
        y2_ref = func2(y1_ref)
        loss_ref = y2_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        torch.manual_seed(42)
        torch.cuda.manual_seed(42)

        manager = CheckpointWithoutOutputManager()

        y1 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func_with_dropout, input_ckpt)
        y2 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func2, y1)

        loss_ckpt = y2.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(
            grad_ckpt, grad_ref, atol=1e-6
        ), f"Gradients with dropout mismatch!\nWith manager: {grad_ckpt}\nReference: {grad_ref}"

    def test_multiple_outputs(self):
        """CheckpointWithoutOutputManager handles functions that return multiple outputs."""

        def func_multi_output(x):
            return x * 2, x + 1

        def func_combine(a, b):
            return a + b

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        y1a_ref, y1b_ref = func_multi_output(input_ref)
        y2_ref = func_combine(y1a_ref, y1b_ref)
        loss_ref = y2_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        manager = CheckpointWithoutOutputManager()

        y1a, y1b = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
            func_multi_output, input_ckpt
        )
        y2 = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func_combine, y1a, y1b)

        loss_ckpt = y2.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(grad_ckpt, grad_ref, atol=1e-6), (
            f"Gradients mismatch with multiple outputs!\n"
            f"With manager: {grad_ckpt}\nReference: {grad_ref}"
        )


class TestCheckpointManagerPartialCheckpoint:
    """Test CheckpointWithoutOutputManager with partial checkpointing (some ops not checkpointed)."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()
        initialize_rng_tracker(force_reset=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_partial_checkpoint(self):
        """
        Only f and h are checkpointed; g is a regular operation.

        Computation chain:
            a --[f]--> b --[g]--> c --[h]--> d --[sum]--> loss
        """

        def func_f(x):
            return torch.nn.functional.gelu(x * 2 + 1)

        def func_g(x):
            return x * 3 - 2

        def func_h(x):
            return torch.sigmoid(x) + x

        input_ref = torch.randn(4, 4, device='cuda', requires_grad=True)

        b_ref = func_f(input_ref)
        c_ref = func_g(b_ref)
        d_ref = func_h(c_ref)
        loss_ref = d_ref.sum()
        loss_ref.backward()
        grad_ref = input_ref.grad.clone()

        input_ckpt = input_ref.detach().clone().requires_grad_(True)

        manager = CheckpointWithoutOutputManager()

        b = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func_f, input_ckpt)
        c = func_g(b)
        d = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(func_h, c)

        loss_ckpt = d.sum()
        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        assert b.untyped_storage().size() == 0, "b storage should be released"
        assert d.untyped_storage().size() == 0, "d storage should be released"
        assert c.untyped_storage().size() > 0, "c storage should NOT be released (not checkpointed)"

        loss_ckpt.backward()
        grad_ckpt = input_ckpt.grad.clone()

        assert torch.allclose(grad_ckpt, grad_ref, atol=1e-6), (
            f"Gradients mismatch with partial checkpoint!\n"
            f"With manager: {grad_ckpt}\nReference: {grad_ref}"
        )

    def test_partial_checkpoint_with_tuple_output(self):
        """
        Mimics HyperConnection's computation pattern with tuple outputs.

        - compute_mappings: checkpointed, returns tuple (h_pre, h_post, h_res)
        - aggregate: NOT checkpointed
        - apply_h_res: checkpointed
        - apply_h_post: checkpointed
        """

        def compute_mappings(x):
            h_pre = torch.sigmoid(x.mean(dim=-1, keepdim=True).expand_as(x))
            h_post = torch.tanh(x.sum(dim=-1, keepdim=True).expand_as(x))
            h_res = torch.relu(x)
            return h_pre, h_post, h_res

        def aggregate(x, h_pre):
            return x * h_pre

        def apply_h_res(h_res, residual):
            return h_res + residual * 0.5

        def apply_h_post(y, h_post):
            return y * h_post + y

        x_ref = torch.randn(4, 4, device='cuda', requires_grad=True)
        residual_ref = torch.randn(4, 4, device='cuda', requires_grad=True)

        h_pre_ref, h_post_ref, h_res_ref = compute_mappings(x_ref)
        agg_ref = aggregate(x_ref, h_pre_ref)
        y_ref = torch.nn.functional.gelu(agg_ref)
        mixed_ref = apply_h_res(h_res_ref, residual_ref)
        output_ref = apply_h_post(y_ref, h_post_ref)
        final_ref = output_ref + mixed_ref
        loss_ref = final_ref.sum()
        loss_ref.backward()
        grad_x_ref = x_ref.grad.clone()
        grad_residual_ref = residual_ref.grad.clone()

        x_ckpt = x_ref.detach().clone().requires_grad_(True)
        residual_ckpt = residual_ref.detach().clone().requires_grad_(True)

        manager = CheckpointWithoutOutputManager()

        h_pre, h_post, h_res = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
            compute_mappings, x_ckpt
        )
        agg = aggregate(x_ckpt, h_pre)
        y = torch.nn.functional.gelu(agg)
        mixed = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
            apply_h_res, h_res, residual_ckpt
        )
        output = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(apply_h_post, y, h_post)

        final = output + mixed
        loss_ckpt = final.sum()

        manager.discard_all_outputs_and_register_unified_recompute(loss_ckpt)

        assert h_pre.untyped_storage().size() == 0, "h_pre storage should be released"
        assert h_post.untyped_storage().size() == 0, "h_post storage should be released"
        assert h_res.untyped_storage().size() == 0, "h_res storage should be released"
        assert mixed.untyped_storage().size() == 0, "mixed storage should be released"
        assert output.untyped_storage().size() == 0, "output storage should be released"

        assert agg.untyped_storage().size() > 0, "agg storage should NOT be released"
        assert y.untyped_storage().size() > 0, "y storage should NOT be released"

        loss_ckpt.backward()
        grad_x_ckpt = x_ckpt.grad.clone()
        grad_residual_ckpt = residual_ckpt.grad.clone()

        assert torch.allclose(
            grad_x_ckpt, grad_x_ref, atol=1e-6
        ), f"Gradients for x mismatch!\nWith manager: {grad_x_ckpt}\nReference: {grad_x_ref}"
        assert torch.allclose(grad_residual_ckpt, grad_residual_ref, atol=1e-6), (
            f"Gradients for residual mismatch!\n"
            f"With manager: {grad_residual_ckpt}\nReference: {grad_residual_ref}"
        )


# ============================================================================
# Block-level mHC recompute coverage
# ============================================================================
#
# These tests instantiate a full ``TransformerBlock`` with mHC enabled to
# exercise:
#   * the replay contexts the real block passes to its real layers, including
#     the ``mhc_recompute_layer_num`` boundary case,
#   * the ``HyperConnectionModule.input_expand`` / ``output_contract`` calls
#     in ``TransformerBlock.forward`` for ``pre_process`` / ``post_process``
#     stages.
#
# Single-process (no PP) so they can run on a single-GPU CI lane.


class TestTransformerBlockMHCRecompute:
    """End-to-end ``TransformerBlock`` forward with mHC selective recompute."""

    def setup_method(self, method):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _make_mhc_block(num_layers, num_streams=4, mhc_recompute_layer_num=None, **config_kwargs):
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.transformer.hyper_connection import HyperConnectionModule
        from megatron.core.transformer.hyper_connection_transformer_layer import (
            HyperConnectionTransformerLayer,
        )
        from megatron.core.transformer.transformer_block import TransformerBlock
        from megatron.core.transformer.transformer_config import TransformerConfig

        config = TransformerConfig(
            num_layers=num_layers,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_mhc_connections=True,
            mhc_num_residual_streams=num_streams,
            mhc_sinkhorn_iterations=5,
            mhc_init_gating_factor=0.01,
            mhc_recompute_layer_num=mhc_recompute_layer_num,
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            hidden_dropout=0.0,
            attention_dropout=0.0,
            **config_kwargs,
        )
        spec = get_gpt_layer_with_transformer_engine_spec()
        spec.module = HyperConnectionTransformerLayer
        spec.submodules.self_attention_hyper_connection = HyperConnectionModule
        spec.submodules.mlp_hyper_connection = HyperConnectionModule
        return TransformerBlock(config, spec, pre_process=True, post_process=True).cuda(), config

    def _check_recompute_plan(self, block, expected_block_ends):
        """Run the real block and check the replay context each real layer receives."""
        from megatron.core.transformer.hyper_connection_transformer_layer import (
            HyperConnectionTransformerLayer,
        )

        contexts = []
        layer_call = HyperConnectionTransformerLayer.__call__

        def record_context(layer, *args, **kwargs):
            # Pass-through spy: each real layer still runs with the real context.
            contexts.append(kwargs.get("residual_stream_recompute_context"))
            return layer_call(layer, *args, **kwargs)

        block.train()
        seq_len, batch_size = 8, 2
        hidden_states = torch.randn(
            seq_len, batch_size, block.config.hidden_size, device="cuda", requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device="cuda")
        with patch.object(HyperConnectionTransformerLayer, "__call__", record_context):
            output = block(hidden_states=hidden_states, attention_mask=attention_mask)
        output.sum().backward()

        assert [context.is_block_end for context in contexts] == expected_block_ends
        # Layers in one replay block share a manager; each new block gets a new one.
        for previous, current in zip(contexts, contexts[1:]):
            assert (current.manager is previous.manager) == (not previous.is_block_end)
        assert all(context.manager.checkpoints for context in contexts)
        assert hidden_states.grad is not None and torch.isfinite(hidden_states.grad).all()

    def test_recompute_plan_no_layer_num(self):
        """Without ``mhc_recompute_layer_num`` only the final layer ends a recompute block."""
        block, _ = self._make_mhc_block(num_layers=4)
        self._check_recompute_plan(block, expected_block_ends=[False, False, False, True])

    def test_recompute_plan_with_layer_num(self):
        """With ``mhc_recompute_layer_num=2`` every other layer ends a recompute block."""
        block, _ = self._make_mhc_block(num_layers=4, mhc_recompute_layer_num=2)
        self._check_recompute_plan(block, expected_block_ends=[False, True, False, True])

    def test_recompute_enablement_initialized(self):
        """TransformerBlock records static mHC recompute enablement during initialization."""
        block, _ = self._make_mhc_block(num_layers=2)
        assert block.mhc_recompute_enabled

    def test_plain_transformer_layer_still_fails_fast_in_transformer_block(self):
        """The Hybrid ownership exception must not weaken ordinary TransformerBlock wiring."""
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.transformer.transformer_block import TransformerBlock
        from megatron.core.transformer.transformer_config import TransformerConfig

        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_mhc_connections=True,
        )

        with pytest.raises(ValueError, match="HyperConnectionTransformerLayer"):
            TransformerBlock(config, get_gpt_layer_with_transformer_engine_spec())

    def test_block_with_activation_offloading_matches(self):
        """mHC recompute with fine-grained activation offloading matches the same block without it."""
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        ref_block, config = self._make_mhc_block(num_layers=4, mhc_recompute_layer_num=2)
        block, _ = self._make_mhc_block(
            num_layers=4,
            mhc_recompute_layer_num=2,
            fine_grained_activation_offloading=True,
            offload_modules=["attn_norm", "qkv_linear", "mlp_norm"],
            min_offloaded_tensor_size=0,
        )
        block.load_state_dict(ref_block.state_dict())
        seq_len, batch_size = 8, 2
        hidden_states = torch.randn(seq_len, batch_size, config.hidden_size, device="cuda")
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device="cuda")

        results = []
        for current in (ref_block, block):
            PipelineOffloadManager.reset_instance()
            if current is block:
                PipelineOffloadManager.get_instance().init_model_chunk_offload_handler(
                    pp_rank=0, vp_size=1, vp_stage=0, min_offloaded_tensor_size=0
                )
            current.train()
            inputs = hidden_states.clone().requires_grad_(True)
            output = current(hidden_states=inputs, attention_mask=attention_mask)
            output.sum().backward()
            results.append((output.detach(), inputs.grad, [p.grad for p in current.parameters()]))
        PipelineOffloadManager.reset_instance()

        (ref_output, ref_input_grad, ref_grads), (output, input_grad, grads) = results
        torch.testing.assert_close(output, ref_output, rtol=0, atol=0)
        torch.testing.assert_close(input_grad, ref_input_grad, rtol=0, atol=0)
        for grad, ref_grad in zip(grads, ref_grads):
            torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)

    def test_legacy_mhc_manager_disables_norm_offload(self):
        """Legacy mhc_recompute_manager disables norm offload and marks norm outputs resident."""
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
        from megatron.core.transformer.transformer_layer import TransformerLayer

        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            enable_mhc_connections=True,
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            fine_grained_activation_offloading=True,
            offload_modules=["attn_norm", "mlp_norm"],
            min_offloaded_tensor_size=0,
        )
        layer = TransformerLayer(config, get_gpt_layer_local_spec().submodules).cuda()
        assert layer.offload_attn_norm and layer.offload_mlp_norm

        manager = CheckpointWithoutOutputManager()
        hidden_states = torch.randn(4, 2, config.hidden_size, device="cuda", requires_grad=True)
        attn_norm_out, _, _ = layer._run_input_layernorm(
            hidden_states, mhc_recompute_manager=manager
        )
        assert not layer.attn_norm_manager.offload
        assert getattr(attn_norm_out, "_do_not_offload", False)

        mlp_norm_out = layer._forward_pre_mlp_layernorm(
            hidden_states, mhc_recompute_manager=manager
        )
        assert not layer.mlp_norm_manager.offload
        assert getattr(mlp_norm_out, "_do_not_offload", False)

    def test_block_forward_input_expand_output_contract(self):
        """Forward exercises ``input_expand`` (pre) and ``output_contract`` (post)."""
        block, config = self._make_mhc_block(num_layers=2, mhc_recompute_layer_num=2)
        block.train()

        seq_len = 8
        batch_size = 2
        # Input is [s, b, hidden_size]; the block must expand to [s, b, n*hidden_size]
        # internally, then contract back to [s, b, hidden_size] before final layernorm.
        hidden_states = torch.randn(
            seq_len, batch_size, config.hidden_size, device='cuda', requires_grad=True
        )
        attention_mask = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device='cuda')

        out = block(hidden_states=hidden_states, attention_mask=attention_mask)
        assert out.shape == hidden_states.shape, (
            f"output_contract should restore original shape, got {tuple(out.shape)} "
            f"vs expected {tuple(hidden_states.shape)}"
        )
        # Backward should flow through the recompute path without error.
        out.sum().backward()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()


class _RecordingMHCLayer(torch.nn.Module):
    """Inert layer arithmetic isolates the real block's context and finalization protocol."""

    supports_mhc_connections = True

    def __init__(self, config, layer_number, events, **kwargs) -> None:
        super().__init__()
        self.config = config
        self.layer_number = layer_number
        self.events = events
        self.calls = []
        self.outputs = []

    def forward(self, hidden_states, context, **kwargs):
        assert "mhc_recompute_manager" not in kwargs
        self.calls.append(kwargs)
        self.events.append("layer")
        output = hidden_states + self.layer_number
        self.outputs.append(output)
        return output, context


def _make_recording_mhc_block(events, *, enabled=True):
    config = TransformerConfig(
        num_layers=3,
        hidden_size=8,
        num_attention_heads=2,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_num_residual_streams=2,
        mhc_recompute_layer_num=2,
        recompute_granularity="selective",
        recompute_modules=["mhc"] if enabled else ["core_attn"],
    )
    groups = ProcessGroupCollection()
    groups.tp = groups.pp = None
    spec = TransformerBlockSubmodules(
        layer_specs=[ModuleSpec(module=_RecordingMHCLayer, params={"events": events})] * 3
    )
    # Offloading is disabled; avoid constructing an external TE offload context.
    with patch("megatron.core.transformer.transformer_block.get_cpu_offload_context", None):
        return TransformerBlock(config, spec, post_process=False, pg_collection=groups)


def test_block_forward_transports_fresh_contexts_and_finalizes_each_boundary_once(monkeypatch):
    events, finalized = [], []
    block = _make_recording_mhc_block(events)

    def finalize(manager, hidden_states):
        events.append("finalize")
        finalized.append((manager, hidden_states))

    monkeypatch.setattr(
        CheckpointWithoutOutputManager,
        "discard_all_outputs_and_register_unified_recompute",
        finalize,
    )
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_block.observe_layer_residuals",
        lambda *args: events.append("observe"),
    )
    inputs = torch.randn(2, 1, block.config.hidden_size, requires_grad=True)
    plans = []
    for pass_index in range(2):
        events.clear()
        output = block(hidden_states=inputs, attention_mask=None)
        contexts = [layer.calls[-1]["residual_stream_recompute_context"] for layer in block.layers]
        assert all(isinstance(context, ResidualStreamRecomputeContext) for context in contexts)
        assert [context.is_block_end for context in contexts] == [False, True, True]
        assert contexts[0].manager is contexts[1].manager
        assert contexts[2].manager is not contexts[1].manager
        # The dedicated caller must not mutate the flag still used by legacy Hybrid callers.
        assert all(not context.manager.is_last_layer_in_recompute_block for context in contexts)
        assert events == [
            "layer",
            "observe",
            "layer",
            "observe",
            "finalize",
            "layer",
            "observe",
            "finalize",
        ]
        assert len(finalized) == 2 * (pass_index + 1)
        for (manager, boundary), layer_index in zip(finalized[-2:], (1, 2)):
            assert manager is contexts[layer_index].manager
            assert boundary is block.layers[layer_index].outputs[-1]
        assert output is block.layers[-1].outputs[-1]
        plans.append(contexts)
    assert all(new.manager is not old.manager for new in plans[1] for old in plans[0])
    # Later layers and the next forward cannot change an earlier layer's boundary view.
    assert [context.is_block_end for context in plans[0]] == [False, True, True]


def test_block_forward_omits_inactive_contexts_and_preserves_extraction_guard():
    events = []
    block = _make_recording_mhc_block(events)
    inputs = torch.randn(2, 1, block.config.hidden_size, requires_grad=True)
    with pytest.raises(NotImplementedError, match="extract_layer_indices"):
        block(hidden_states=inputs, attention_mask=None, extract_layer_indices={0})
    assert not events

    block.eval()
    output, extracted = block(hidden_states=inputs, attention_mask=None, extract_layer_indices={0})
    assert extracted[0] is block.layers[0].outputs[-1]
    assert output is block.layers[-1].outputs[-1]
    assert all("residual_stream_recompute_context" not in layer.calls[-1] for layer in block.layers)

    disabled = _make_recording_mhc_block([], enabled=False)
    disabled(hidden_states=inputs, attention_mask=None)
    assert disabled.training and not disabled.mhc_recompute_enabled
    assert all(
        "residual_stream_recompute_context" not in layer.calls[-1] for layer in disabled.layers
    )
