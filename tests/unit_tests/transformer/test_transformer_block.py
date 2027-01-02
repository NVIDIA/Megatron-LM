# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import copy
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
from packaging import version

from megatron.core import mpu, parallel_state
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_observation import capture_tensor_observations
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import transformer_block
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import ModelType
from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlock, get_num_layers_to_build
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    BaseTransformerLayer,
    HyperConnectionTransformerLayer,
    TransformerLayer,
)
from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(Utils.world_size < 2, reason="Requires at least two GPUs for TP=2")
def test_mhc_full_recompute_distributed_saved_activations_tp2():
    """Full recompute must accept view-producing mHC boundaries with distributed activations."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=4,
            kv_channels=16,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            transformer_impl="transformer_engine",
            tensor_model_parallel_size=2,
            sequence_parallel=False,
            distribute_saved_activations=True,
            recompute_granularity="full",
            recompute_method="block",
            recompute_num_layers=1,
            enable_mhc_connections=True,
            mhc_num_residual_streams=2,
            mhc_sinkhorn_iterations=2,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        layer_submodules = replace(
            get_gpt_layer_with_transformer_engine_submodules(),
            self_attention_hyper_connection=HyperConnectionModule,
            mlp_hyper_connection=HyperConnectionModule,
        )
        block = TransformerBlock(
            config,
            ModuleSpec(module=HyperConnectionTransformerLayer, submodules=layer_submodules),
            post_process=False,
        ).cuda()

        hidden_states = torch.randn(
            8, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        attention_mask = torch.zeros((1, 1, 8, 8), device="cuda", dtype=torch.bool)
        output = block(hidden_states=hidden_states, attention_mask=attention_mask)
        output.float().sum().backward()

        assert output.shape == (8, 1, config.hidden_size * config.mhc_num_residual_streams)
        assert hidden_states.grad is not None
    finally:
        Utils.destroy_model_parallel()


class _ResidualObservationLayer(torch.nn.Module, BaseTransformerLayer):
    """Minimal layer for testing TransformerBlock residual observation plumbing."""

    def __init__(self, config, layer_number, **kwargs):
        super().__init__()
        self.config = config
        self.layer_number = layer_number

    def forward(self, hidden_states, **kwargs):
        return hidden_states + 1, None


@pytest.mark.parametrize("te_registers_bf16_buffers", [True, False])
def test_bf16_last_layer_in_fp8_model_overlaps_only_with_bf16_user_buffers(
    monkeypatch, te_registers_bf16_buffers
):
    """Transformer Engine before 2.7 has FP8 user buffers only, so a BF16 layer skips overlap."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    monkeypatch.setattr(
        transformer_block, "is_te_min_version", lambda version: te_registers_bf16_buffers
    )
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=8,
        tensor_model_parallel_size=2,
        tp_comm_overlap=True,
        fp8="hybrid",
        fp8_recipe="tensorwise",
        first_last_layers_bf16=True,
        num_layers_at_start_in_bf16=0,
        num_layers_at_end_in_bf16=1,
    )
    try:
        block = TransformerBlock(config, get_gpt_layer_with_transformer_engine_spec())
        fp8_layer, bf16_layer = block.layers

        assert config.tp_comm_overlap is True
        assert fp8_layer.mlp.linear_fc1.ub_name == "fc1"
        assert fp8_layer.self_attention.linear_proj.ub_name == "proj"
        expected = ("fc1", "proj") if te_registers_bf16_buffers else (None, None)
        assert bf16_layer.mlp.linear_fc1.ub_name == expected[0]
        assert bf16_layer.self_attention.linear_proj.ub_name == expected[1]
    finally:
        Utils.destroy_model_parallel()


class TestParallelTransformerBlock:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True
        )
        self.parallel_transformer_block = TransformerBlock(
            self.transformer_config, get_gpt_layer_with_transformer_engine_spec()
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    def test_constructor(self):
        parallel_transformer_block = self.parallel_transformer_block
        assert isinstance(parallel_transformer_block, TransformerBlock)
        num_weights = sum([p.numel() for p in parallel_transformer_block.parameters()])
        assert num_weights == 100096
        assert parallel_transformer_block.num_layers_per_pipeline_rank == 2
        assert len(parallel_transformer_block.layers) == 2
        layer_0: TransformerLayer = parallel_transformer_block._get_layer(0)
        assert layer_0.layer_number == 1
        layer_1: TransformerLayer = parallel_transformer_block._get_layer(1)
        assert layer_1.layer_number == 2

    @pytest.mark.single_rank
    @pytest.mark.parametrize("recompute_method", [None, "uniform", "block"])
    def test_layer_backward_hooks_receive_activation_gradients(self, recompute_method):
        """Both eager and recomputed layer calls expose input-gradient completion."""
        block = self.parallel_transformer_block.cuda()
        if recompute_method is not None:
            block.config.recompute_granularity = "full"
            block.config.recompute_method = recompute_method
            block.config.recompute_num_layers = 1
        seen = []

        def check_input_gradient(_module, grad_input, _grad_output):
            assert grad_input and grad_input[0] is not None
            seen.append(True)

        for layer in block.layers:
            layer.register_full_backward_hook(check_input_gradient)
        x = torch.randn(8, 2, block.config.hidden_size, device="cuda", requires_grad=True)
        block(x, attention_mask=None).float().square().mean().backward()
        assert seen == [True] * block.config.num_layers

    @pytest.mark.single_rank
    def test_gpu_forward(self):
        parallel_transformer_block = self.parallel_transformer_block
        config: TransformerConfig = parallel_transformer_block.config

        sequence_length = 32
        micro_batch_size = 2
        parallel_transformer_block.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        hidden_states = parallel_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask
        )
        assert hidden_states.shape[0] == sequence_length
        assert hidden_states.shape[1] == micro_batch_size
        assert hidden_states.shape[2] == config.hidden_size

    @pytest.mark.single_rank
    def test_gpu_forward_full_checkpoint(self):
        self._run_full_checkpoint_test(fp8=None)

    @pytest.mark.single_rank
    def test_gpu_forward_full_checkpoint_fp8(self):
        self._run_full_checkpoint_test(fp8="e4m3")

    @pytest.mark.single_rank
    def test_gpu_forward_full_checkpoint_dual_rope(self):
        kv_channels = self.transformer_config.kv_channels
        sequence_length = 32
        rotary_pos_emb = (
            torch.ones(sequence_length, 1, 1, kv_channels, device='cuda'),
            torch.ones(sequence_length, 1, 1, kv_channels, device='cuda'),
        )

        def modify_arg_and_forward(
            target_func, args, kwargs, target_name, target_index, arg_modifier_func
        ):
            args_list = list(args)

            if target_name in kwargs:
                kwargs[target_name] = arg_modifier_func(kwargs[target_name])
            elif len(args_list) > target_index:
                args_list[target_index] = arg_modifier_func(args_list[target_index])
            else:
                raise RuntimeError(
                    f"Argument '{target_name}' at index {target_index} was not provided in args or kwargs."
                )

            return target_func(*args_list, **kwargs)

        class MockSelfAttentionWithDualRope(SelfAttention):
            def forward(self, *args, **kwargs):
                """Switch to either local or global RoPE embedding before forward."""

                def arg_modifier_func(rotary_pos_emb):
                    assert isinstance(rotary_pos_emb, (tuple, list)) and len(rotary_pos_emb) == 2

                    if self.dual_rope_kind == "local_and_global":
                        assert rotary_pos_emb[0] is not None
                        assert rotary_pos_emb[1] is not None

                        if self.layer_number % 2 == 0:
                            final_rotary_pos_emb = rotary_pos_emb[0]
                        else:
                            final_rotary_pos_emb = rotary_pos_emb[1]
                    elif self.dual_rope_kind == "local_only":
                        assert rotary_pos_emb[0] is not None
                        assert rotary_pos_emb[1] is None

                        final_rotary_pos_emb = rotary_pos_emb[0]
                    elif self.dual_rope_kind == "global_only":
                        assert rotary_pos_emb[0] is None
                        assert rotary_pos_emb[1] is not None

                        final_rotary_pos_emb = rotary_pos_emb[1]
                    else:
                        assert False, f"Unknown dual_rope_kind: {self.dual_rope_kind}"

                    return final_rotary_pos_emb

                return modify_arg_and_forward(
                    super().forward, args, kwargs, "rotary_pos_emb", 5, arg_modifier_func
                )

        # Test non-Dual RoPE
        self._run_full_checkpoint_test(
            fp8=None, seq_len=sequence_length, rotary_pos_emb=rotary_pos_emb[0]
        )

        # Test Dual RoPE
        self._run_full_checkpoint_test(
            fp8=None,
            seq_len=sequence_length,
            attn_class=MockSelfAttentionWithDualRope,
            rotary_pos_emb=rotary_pos_emb,
            dual_rope_kind="local_and_global",
        )
        self._run_full_checkpoint_test(
            fp8=None,
            seq_len=sequence_length,
            attn_class=MockSelfAttentionWithDualRope,
            rotary_pos_emb=(rotary_pos_emb[0], None),
            dual_rope_kind="local_only",
        )
        self._run_full_checkpoint_test(
            fp8=None,
            seq_len=sequence_length,
            attn_class=MockSelfAttentionWithDualRope,
            rotary_pos_emb=(None, rotary_pos_emb[1]),
            dual_rope_kind="global_only",
        )

    @pytest.mark.single_rank
    def test_gpu_forward_selective_checkpoint(self):
        self._run_selective_checkpoint_test(fp8=None)

    @pytest.mark.single_rank
    def test_gpu_forward_selective_checkpoint_fp8(self):
        self._run_selective_checkpoint_test(fp8="e4m3")

    def _run_full_checkpoint_test(
        self, fp8, seq_len=None, attn_class=None, rotary_pos_emb=None, dual_rope_kind=None
    ):
        transformer_config = self.transformer_config
        config = transformer_config
        config.recompute_granularity = 'full'
        config.recompute_method = 'block'
        config.fp8 = fp8
        config.recompute_num_layers = config.num_layers
        full_transformer_block = TransformerBlock(
            config, get_gpt_layer_with_transformer_engine_spec()
        )
        if attn_class is not None:
            for layer in full_transformer_block.layers:
                layer.self_attention.__class__ = attn_class
                assert not hasattr(layer.self_attention, "dual_rope_kind")
                layer.self_attention.dual_rope_kind = dual_rope_kind

        assert full_transformer_block.config.recompute_granularity == 'full'
        assert full_transformer_block.config.recompute_method == 'block'
        assert full_transformer_block.config.fp8 == fp8

        sequence_length = 32 if seq_len is None else seq_len
        micro_batch_size = 2
        full_transformer_block.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        hidden_states = full_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
        )
        assert hidden_states.shape[0] == sequence_length
        assert hidden_states.shape[1] == micro_batch_size
        assert hidden_states.shape[2] == config.hidden_size

    def _run_selective_checkpoint_test(self, fp8):
        transformer_config = self.transformer_config
        config = transformer_config
        config.recompute_granularity = 'selective'
        config.fp8 = fp8
        selective_transformer_block = TransformerBlock(
            config, get_gpt_layer_with_transformer_engine_spec()
        )
        assert selective_transformer_block.config.recompute_granularity == 'selective'
        assert "core_attn" in selective_transformer_block.config.recompute_modules
        assert selective_transformer_block.checkpoint_core_attention
        assert selective_transformer_block.config.fp8 == fp8

        sequence_length = 32
        micro_batch_size = 2
        selective_transformer_block.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        hidden_states = selective_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask
        )
        assert hidden_states.shape[0] == sequence_length
        assert hidden_states.shape[1] == micro_batch_size
        assert hidden_states.shape[2] == config.hidden_size

    @pytest.mark.single_rank
    def test_feature_extraction_without_checkpoint(self):
        """Test feature extraction in normal forward mode (no checkpointing)."""
        parallel_transformer_block = self.parallel_transformer_block
        config = parallel_transformer_block.config

        sequence_length = 32
        micro_batch_size = 2
        parallel_transformer_block.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        # Test with None (should return just hidden_states)
        output = parallel_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask, extract_layer_indices=None
        )
        assert isinstance(output, torch.Tensor)
        assert output.shape == (sequence_length, micro_batch_size, config.hidden_size)

        # Test with single layer extraction
        extract_indices = {0}
        result = parallel_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            extract_layer_indices=extract_indices,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        output_hidden_states, intermediate_hidden_states = result
        assert output_hidden_states.shape == (sequence_length, micro_batch_size, config.hidden_size)
        assert len(intermediate_hidden_states) == 1
        assert intermediate_hidden_states[0].shape == (
            sequence_length,
            micro_batch_size,
            config.hidden_size,
        )

        # Test with multiple layer extraction (config has 2 layers: indices 0, 1)
        extract_indices = {0, 1}
        result = parallel_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            extract_layer_indices=extract_indices,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        output_hidden_states, intermediate_hidden_states = result
        assert output_hidden_states.shape == (sequence_length, micro_batch_size, config.hidden_size)
        assert len(intermediate_hidden_states) == 2
        for intermediate in intermediate_hidden_states:
            assert intermediate.shape == (sequence_length, micro_batch_size, config.hidden_size)

    @pytest.mark.single_rank
    def test_feature_extraction_full_checkpoint_block(self):
        """Test feature extraction with full checkpoint using block method."""
        transformer_config = self.transformer_config
        config = transformer_config
        config.recompute_granularity = 'full'
        config.recompute_method = 'block'
        config.recompute_num_layers = config.num_layers  # checkpoint all layers
        block_transformer_block = TransformerBlock(
            config, get_gpt_layer_with_transformer_engine_spec()
        )
        block_transformer_block.cuda()

        sequence_length = 32
        micro_batch_size = 2

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()
        hidden_states.requires_grad = True

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        # Test with None (should return just hidden_states)
        output = block_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask, extract_layer_indices=None
        )
        assert isinstance(output, torch.Tensor)
        assert output.shape == (sequence_length, micro_batch_size, config.hidden_size)

        # Test with single layer extraction
        extract_indices = {0}
        result = block_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            extract_layer_indices=extract_indices,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        output_hidden_states, intermediate_hidden_states = result
        assert output_hidden_states.shape == (sequence_length, micro_batch_size, config.hidden_size)
        assert len(intermediate_hidden_states) == 1
        assert intermediate_hidden_states[0].shape == (
            sequence_length,
            micro_batch_size,
            config.hidden_size,
        )

        # Test with multiple layer extraction (config has 2 layers: indices 0, 1)
        # Unlike uniform, block method supports extraction at every layer
        extract_indices = {0, 1}
        result = block_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            extract_layer_indices=extract_indices,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        output_hidden_states, intermediate_hidden_states = result
        assert output_hidden_states.shape == (sequence_length, micro_batch_size, config.hidden_size)
        assert len(intermediate_hidden_states) == 2
        for intermediate in intermediate_hidden_states:
            assert intermediate.shape == (sequence_length, micro_batch_size, config.hidden_size)

    @pytest.mark.single_rank
    def test_feature_extraction_full_checkpoint_uniform(self):
        """Test feature extraction with full checkpoint using uniform method.

        With recompute_num_layers=2 (chunk size 2) and num_layers=2, all layers
        fall into a single chunk [0, 1]. The uniform method can only extract
        features at chunk boundaries (the last layer of each chunk), so
        requesting {0, 1} returns only 1 embedding (layer 1's output).
        Layer 0's activation is discarded during the forward pass.
        """
        transformer_config = self.transformer_config
        config = transformer_config
        config.recompute_granularity = 'full'
        config.recompute_method = 'uniform'
        config.recompute_num_layers = 2  # chunk size 2: single chunk [0, 1]
        uniform_transformer_block = TransformerBlock(
            config, get_gpt_layer_with_transformer_engine_spec()
        )
        uniform_transformer_block.cuda()

        sequence_length = 32
        micro_batch_size = 2

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones((sequence_length, micro_batch_size, config.hidden_size))
        hidden_states = hidden_states.cuda()
        hidden_states.requires_grad = True

        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        # Test with None (should return just hidden_states)
        output = uniform_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask, extract_layer_indices=None
        )
        assert isinstance(output, torch.Tensor)
        assert output.shape == (sequence_length, micro_batch_size, config.hidden_size)

        # With chunk size 2, layers [0, 1] form one chunk.
        # Only the chunk boundary (layer 1) can be extracted; layer 0 is inside the chunk.
        extract_indices = {0, 1}
        result = uniform_transformer_block(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            extract_layer_indices=extract_indices,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        output_hidden_states, intermediate_hidden_states = result
        assert output_hidden_states.shape == (sequence_length, micro_batch_size, config.hidden_size)
        # Only 1 embedding returned: layer 1 (the chunk boundary). Layer 0 is skipped.
        assert len(intermediate_hidden_states) == 1
        assert intermediate_hidden_states[0].shape == (
            sequence_length,
            micro_batch_size,
            config.hidden_size,
        )

    @pytest.mark.single_rank
    def test_gpu_forward_uniform_checkpoint_non_divisible_layers(self):
        """Test that uniform recompute works when num_layers is not evenly
        divisible by recompute_num_layers.

        With num_layers=5 and recompute_num_layers=3 the chunks should be
        [0, 1, 2] and [3, 4].  Before the fix the last chunk would attempt
        to access layers 3, 4, **5** which is out of bounds.

        Regression test for https://github.com/NVIDIA/Megatron-LM/issues/2294
        """
        transformer_config = TransformerConfig(
            num_layers=5,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            recompute_granularity='full',
            recompute_method='uniform',
            recompute_num_layers=3,
        )
        uniform_block = TransformerBlock(
            transformer_config, get_gpt_layer_with_transformer_engine_spec()
        )
        uniform_block.cuda()

        sequence_length = 32
        micro_batch_size = 2

        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, transformer_config.hidden_size), device='cuda'
        )
        hidden_states.requires_grad = True

        attention_mask = torch.ones(
            (1, 1, sequence_length, sequence_length), dtype=bool, device='cuda'
        )

        # This should not raise an IndexError
        output = uniform_block(hidden_states=hidden_states, attention_mask=attention_mask)
        assert output.shape == (sequence_length, micro_batch_size, transformer_config.hidden_size)


@pytest.mark.single_rank
class TestPipelineParallelTransformerBlock:
    @pytest.mark.parametrize(
        "num_layers, pipeline_model_parallel_size, virtual_pipeline_model_parallel_size, "
        "account_for_embedding_in_pipeline_split, account_for_loss_in_pipeline_split, "
        "first_pipeline_num_layers, last_pipeline_num_layers, should_assert_error",
        [
            # Last pipeline stage has specified layers
            (60, 5, None, False, False, None, 4, False),
            # Uneven PP 6*[8]+[6]+[6]=60
            (60, 8, None, False, False, 6, 6, False),
            # Even PP
            (64, 4, None, False, False, None, None, False),
            # Even VPP
            (64, 4, 8, False, False, None, None, False),
            # First pipeline stage has specified layers
            # Should distribute remaining layers evenly among other stages
            (60, 6, None, False, False, 5, None, False),
            # Uneven distribution leading to assertion error
            (101, 8, None, False, False, 13, 13, True),
            # Include embedding in pipeline split without virtual PP
            (63, 4, None, True, False, None, None, False),
            # Include loss in pipeline split without virtual PP
            (63, 4, None, False, True, None, None, False),
            # Include embedding and loss in pipeline split without virtual PP
            (62, 4, None, True, True, None, None, False),
            # Include embedding and loss with virtual PP
            (62, 4, 2, True, True, None, None, False),
            # num_layers not divisible by pipeline size without embedding/loss
            (65, 4, None, False, False, None, None, True),
            # num_layers not divisible by pipeline size with embedding/loss
            (65, 4, None, True, True, None, None, True),
            # Uneven distribution with specified first pipeline layers causing error
            (61, 4, None, False, False, 12, None, True),
            # Too few layers for the number of pipeline stages
            (2, 4, None, False, False, None, None, True),
            # Uneven PP with embedding included (should assert per code)
            (60, 6, None, True, False, 5, 5, True),
            # Virtual PP where num_layers not divisible by total virtual stages
            (50, 2, 7, False, False, None, None, True),
            # Edge case where num_layers per virtual rank is zero
            (4, 4, 4, False, False, None, None, True),
        ],
    )
    def test_layer_builder(
        self,
        num_layers,
        pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size,
        account_for_embedding_in_pipeline_split,
        account_for_loss_in_pipeline_split,
        first_pipeline_num_layers,
        last_pipeline_num_layers,
        should_assert_error,
    ):
        Utils.fake_initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
        )
        context = (
            pytest.raises((AssertionError, ValueError)) if should_assert_error else nullcontext()
        )
        with context:
            transformer_config = TransformerConfig(
                num_layers=num_layers,
                pipeline_model_parallel_size=pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
                account_for_embedding_in_pipeline_split=account_for_embedding_in_pipeline_split,
                account_for_loss_in_pipeline_split=account_for_loss_in_pipeline_split,
                num_layers_in_first_pipeline_stage=first_pipeline_num_layers,
                num_layers_in_last_pipeline_stage=last_pipeline_num_layers,
                pipeline_dtype=torch.bfloat16,
                hidden_size=128,
                num_attention_heads=16,
            )
            total_build_layers = 0
            for i in range(pipeline_model_parallel_size):
                if virtual_pipeline_model_parallel_size is not None:
                    for j in range(virtual_pipeline_model_parallel_size):
                        num_layers_to_build = get_num_layers_to_build(
                            transformer_config, vp_stage=j, pp_rank=i
                        )

                        total_build_layers += num_layers_to_build
                else:
                    num_layers_to_build = get_num_layers_to_build(transformer_config, pp_rank=i)
                    total_build_layers += num_layers_to_build
        if not should_assert_error:
            assert (
                total_build_layers == num_layers
            ), f"total build layers {total_build_layers} should be equal to num_layers {num_layers}"
        Utils.destroy_model_parallel()


class TestProcessGroupTransformerBlock:
    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ("sequence_parallel", "expected_tp_shard_dim"), ((False, None), (True, 0))
    )
    def test_residual_observations_with_tensor_and_context_parallelism(
        self, sequence_parallel, expected_tp_shard_dim
    ):
        if Utils.world_size % 4 != 0:
            pytest.skip("Test requires a world size divisible by TP=2 and CP=2")

        Utils.initialize_model_parallel(tensor_model_parallel_size=2, context_parallel_size=2)
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            tensor_model_parallel_size=2,
            context_parallel_size=2,
            sequence_parallel=sequence_parallel,
        )
        block = TransformerBlock(
            config, ModuleSpec(module=_ResidualObservationLayer), post_process=False
        ).cuda()
        assert block.pg_collection.tp.size() == 2
        assert block.pg_collection.cp.size() == 2

        cp_rank = block.pg_collection.cp.rank()
        hidden_states = torch.full((8, 1, config.hidden_size), cp_rank + 1.0, device="cuda")
        observed = []
        with capture_tensor_observations(
            lambda *args: observed.append(args),
            frozenset({"residual_accumulator", "residual_contribution"}),
        ):
            output = block(hidden_states=hidden_states, attention_mask=None)

        torch.testing.assert_close(output, hidden_states + 1)
        assert [(value[1], value[2]) for value in observed] == [
            ("residual_accumulator", "residual_accumulator"),
            ("residual_contribution", "residual_contribution"),
        ]
        assert all(value[0] is block.layers[0] for value in observed)
        assert [value[4] for value in observed] == [expected_tp_shard_dim, expected_tp_shard_dim]
        assert [value[5:] for value in observed] == [(0, 1), (0, 1)]
        torch.testing.assert_close(observed[0][3], hidden_states)
        torch.testing.assert_close(observed[1][3], torch.ones_like(hidden_states))

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Device mesh feature requires PyTorch 2.3 or later",
    )
    @pytest.mark.parametrize(
        "tp_size,cp_size,dp_size,use_custom_pg",
        [(2, 2, 2, True), (2, 4, 1, True), (2, 2, 2, False), (2, 4, 1, False)],
    )
    def test_pg_input_args(self, tp_size, cp_size, dp_size, use_custom_pg):
        """
        Test TransformerBlock with custom process groups.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)
        if use_custom_pg:
            # Initialize torch.distributed if not already initialized
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend='nccl')

            # Create HyperCommGrid with dimensions cp, tp, dp (reversed from device mesh order)
            grid = HyperCommGrid([cp_size, tp_size, dp_size, 1], ["cp", "tp", "dp", "pp"])

            # Get process groups from HyperCommGrid
            tp_group = grid.create_pg("tp")
            cp_group = grid.create_pg("cp")
            pp_group = grid.create_pg("pp")

            # Create ProcessGroupCollection with custom process groups
            pg_collection = ProcessGroupCollection(tp=tp_group, cp=cp_group, pp=pp_group)
        else:
            # Rely on TransformerBlock to create default process groups
            pg_collection = None

        self.transformer_config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True
        )
        self.transformer_block = TransformerBlock(
            self.transformer_config,
            get_gpt_layer_with_transformer_engine_spec(),
            pg_collection=pg_collection,
        )
        self.transformer_block.cuda()

        sequence_length = 128
        micro_batch_size = 1

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.transformer_block.config.hidden_size),
            device="cuda",
        )

        hidden_states = self.transformer_block(hidden_states=hidden_states, attention_mask=None)

        assert hidden_states.shape[0] == sequence_length
        assert hidden_states.shape[1] == micro_batch_size
        assert hidden_states.shape[2] == self.transformer_block.config.hidden_size


class TestMixedProcessGroups:
    def setup_method(self, method):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Device mesh feature requires PyTorch 2.3 or later",
    )
    @pytest.mark.parametrize("tp_size,cp_size", [(2, 4)])
    def test_mixed_pg_transformer_block(self, tp_size, cp_size, monkeypatch):
        """
        Test TransformerBlock with custom process groups.
        """
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)

        # Create a new build_layers method that uses interleaved attention
        def _build_layers_with_interleaved_attention(self):
            def build_layer(layer_spec, layer_number):
                fp8_init_context = get_fp8_context(self.config, layer_number - 1, is_init=True)
                if layer_number % 4 == 0:
                    config = self.local_attn_config
                    pg_collection = self.local_pgs
                else:
                    config = self.config
                    pg_collection = self.pg_collection
                with fp8_init_context:
                    module = build_module(
                        layer_spec,
                        config=config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                    )
                return module

            # Modify TransformerConfig and ProcessGroupCollection for local attention
            self.local_attn_config = copy.deepcopy(self.config)
            self.local_pgs = ProcessGroupCollection.use_mpu_process_groups()
            self.local_attn_config.context_parallel_size = 1
            self.local_pgs.cp = torch.distributed.new_group(ranks=[torch.distributed.get_rank()])

            # offset is implicit in TransformerLayer
            self.layers = torch.nn.ModuleList(
                [
                    build_layer(layer_spec, i + 1)
                    for i, layer_spec in enumerate(self.submodules.layer_specs)
                ]
            )

            # Copied from TransformerBlock.build_layers
            if self.submodules.layer_norm and self.post_process and self.post_layer_norm:
                self.final_layernorm = build_module(
                    self.submodules.layer_norm,
                    config=self.config,
                    hidden_size=self.config.hidden_size,
                    eps=self.config.layernorm_epsilon,
                )
            else:
                self.final_layernorm = None  # Either this or nn.Identity

        # Replace the default build_layers method
        monkeypatch.setattr(
            TransformerBlock, "_build_layers", _build_layers_with_interleaved_attention
        )

        self.transformer_config = TransformerConfig(
            num_layers=4,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            context_parallel_size=cp_size,
            bf16=True,
        )
        self.transformer_block = TransformerBlock(
            self.transformer_config, get_gpt_layer_with_transformer_engine_spec()
        )
        self.transformer_block.cuda().bfloat16()

        sequence_length = 128
        micro_batch_size = 1

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.transformer_block.config.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
        )

        hidden_states = self.transformer_block(hidden_states=hidden_states, attention_mask=None)

        assert hidden_states.shape[0] == sequence_length
        assert hidden_states.shape[1] == micro_batch_size
        assert hidden_states.shape[2] == self.transformer_block.config.hidden_size


class TestPipelineParallelLayoutTransformerBlock:
    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "num_layers, pp_size, vpp_size, pipeline_model_parallel_layout, should_assert_error",
        [
            # No embedding layer provided
            (7, 2, 1, [["decoder"] * 6, ["decoder", "loss"]], True),
            # No loss layer provided
            (7, 2, 1, [["embedding"] + ["decoder"] * 6, ["decoder"]], True),
            # Invalid layer type
            (7, 2, 1, [["embedding"], ["invalid_type"] * 7 + ["loss"]], True),
            # Invalid pp size
            (7, 2, 2, [["embedding"], ["decoder"] * 7, ["loss"]], True),
            # Invalid layout
            (
                7,
                2,
                2,
                [[["embedding", "decoder"], ["decoder"] * 4], ["decoder"], ["decoder", "loss"]],
                True,
            ),
            # Invalid layout
            (
                7,
                2,
                1,
                [[["embedding", "decoder"], ["decoder"] * 4], ["decoder"] * 2 + ["loss"]],
                True,
            ),
            # Invalid layout
            (7, 2, 1, [[["embedding"] + ["decoder"] * 5], ["decoder"] * 2 + ["loss"]], True),
            # Usual pp case
            (
                7,
                2,
                2,
                [
                    [["embedding", "decoder"], ["decoder"] * 3],
                    [["decoder"] * 2, ["decoder", "loss"]],
                ],
                True,
            ),
            # Usual pp case
            (
                7,
                2,
                2,
                [["embedding", "decoder"], ["decoder"] * 4, ["decoder"], ["decoder", "loss"]],
                False,
            ),
            # Empty stage
            (7, 2, 2, [["embedding"], ["decoder"] * 7, [], ["loss"]], False),
            # Usual uneven vpp case with standalone embedding and loss layer
            (7, 2, 2, [["embedding"], ["decoder"] * 6, ["decoder"], ["loss"]], False),
        ],
    )
    def test_layer_builder(
        self, num_layers, pp_size, vpp_size, pipeline_model_parallel_layout, should_assert_error
    ):
        Utils.fake_initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vpp_size,
        )
        context = (
            pytest.raises((AssertionError, ValueError)) if should_assert_error else nullcontext()
        )
        with context:
            transformer_config = TransformerConfig(
                num_layers=num_layers,
                pipeline_model_parallel_layout=pipeline_model_parallel_layout,
                pipeline_model_parallel_size=pp_size,
                pipeline_dtype=torch.bfloat16,
                hidden_size=128,
                num_attention_heads=16,
            )
            total_build_layers = 0
            for i in range(pp_size):
                parallel_state.set_pipeline_model_parallel_rank(i)
                for j in range(vpp_size):
                    total_build_layers += get_num_layers_to_build(transformer_config, vp_stage=j)
        if not should_assert_error:
            assert (
                total_build_layers == num_layers
            ), f"total build layers {total_build_layers} should be equal to num_layers {num_layers}"
        parallel_state.set_pipeline_model_parallel_world_size(None)
        parallel_state.set_virtual_pipeline_model_parallel_world_size(None)

    @pytest.mark.parametrize(
        ('pipeline_model_parallel_layout', 'layer_number_golden_answer'),
        [
            (
                [
                    ["embedding"],
                    ["decoder"],
                    ["decoder"] * 2,
                    ["decoder"],
                    [],
                    ["decoder"],
                    ["decoder"],
                    ["decoder"] * 2 + ["loss"],
                ],
                [[[], []], [[1], [5]], [[2, 3], [6]], [[4], [7, 8]]],
            )
        ],
    )
    def test_layout_layer_number(self, pipeline_model_parallel_layout, layer_number_golden_answer):
        tp_size = 1
        pp_size = 4
        vpp_size = 2
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vpp_size,
        )
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)

        # Initialize GPT model
        default_config_kwargs = dict(
            num_layers=8,
            hidden_size=8,
            num_attention_heads=8,
            use_cpu_initialization=True,
            pipeline_dtype=torch.bfloat16,
            bf16=True,
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vpp_size,
            pipeline_model_parallel_layout=pipeline_model_parallel_layout,
        )
        transformer_config = TransformerConfig(**default_config_kwargs)
        gpt_model = []
        for i in range(vpp_size):
            pre_process = mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=i)
            post_process = mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=i)
            this_model = GPTModel(
                config=transformer_config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=128,
                max_sequence_length=4,
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=i,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            this_model.model_type = ModelType.encoder_or_decoder
            gpt_model.append(this_model)

        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        for vpp_rank in range(vpp_size):
            layers = gpt_model[vpp_rank].decoder.layers
            layer_numbers = [l.layer_number for l in layers]
            golden_answer_curr_stage = layer_number_golden_answer[pp_rank][vpp_rank]
            assert len(layers) == len(
                golden_answer_curr_stage
            ), f"{pp_rank=}, {vpp_rank=}, {len(layers)=}, {len(golden_answer_curr_stage)=}"
            assert (
                layer_numbers == golden_answer_curr_stage
            ), f"{pp_rank=}, {vpp_rank=}, {layer_numbers=}, {golden_answer_curr_stage=}"
        Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "pp_size, input_layout_str, input_layout_list",
        [
            (
                2,
                "Et|t*4|t|tL",
                [["embedding", "decoder"], ["decoder"] * 4, ["decoder"], ["decoder", "loss"]],
            ),
            (2, "E|t*6|t|L", [["embedding"], ["decoder"] * 6, ["decoder"], ["loss"]]),
            (
                4,
                "E|t|t*2|t||(t|)*2,t*2,L",
                [
                    ["embedding"],
                    ["decoder"],
                    ["decoder"] * 2,
                    ["decoder"],
                    [],
                    ["decoder"],
                    ["decoder"],
                    ["decoder"] * 2 + ["loss"],
                ],
            ),
            (
                8,
                "Et*3|(tt|)*29,m|L",
                [["embedding"] + ["decoder"] * 3] + [["decoder"] * 2] * 29 + [["mtp"], ["loss"]],
            ),
            (
                16,
                "Et*2|(tt|)*29,t|mL",
                [["embedding"] + ["decoder"] * 2]
                + [["decoder"] * 2] * 29
                + [["decoder"]]
                + [["mtp", "loss"]],
            ),
        ],
    )
    def test_parsing_layout_from_str(self, pp_size, input_layout_str, input_layout_list):
        parsed_layout_from_str = PipelineParallelLayerLayout.from_str(input_layout_str, pp_size)
        parsed_layout_baseline = PipelineParallelLayerLayout(input_layout_list, pp_size)
        assert parsed_layout_from_str.layout == parsed_layout_baseline.layout
        assert (
            parsed_layout_from_str.virtual_pipeline_model_parallel_size
            == parsed_layout_baseline.virtual_pipeline_model_parallel_size
        )

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "pp_size, layout, should_assert_error",
        [
            # MTP in the last virtual stage of the first PP rank (PP2, VPP2)
            (2, "Et|t|tm|L", True),
            # MTP on the first PP rank without VPP (PP2, VPP1)
            (2, "Etttm|L", True),
            # MTP with the loss on the last PP rank (PP2, VPP2)
            (2, "Et|t|t|mL", False),
            # Standalone MTP stage on a middle PP rank (PP4)
            (4, "Et|t|tm|L", False),
            # Without pipeline parallelism the only rank holds MTP
            (1, "EtttmL", False),
        ],
    )
    def test_mtp_not_on_first_pp_rank(self, pp_size, layout, should_assert_error):
        context = (
            pytest.raises(AssertionError, match="first pp rank")
            if should_assert_error
            else nullcontext()
        )
        with context:
            PipelineParallelLayerLayout.from_str(layout, pp_size).validate_layer_layout(
                num_layers=3, mtp_num_layers=1
            )

    @pytest.mark.parametrize(
        "pp_size, input_layout",
        [
            (2, "Et|t*4|t|tL"),
            (2, [["embedding", "decoder"], ["decoder"] * 4, ["decoder"], ["decoder", "loss"]]),
            (8, [["embedding"] + ["decoder"] * 3] + [["decoder"] * 2] * 29 + [["mtp"], ["loss"]]),
        ],
    )
    def test_repr_returns_string(self, pp_size, input_layout):
        """Test that __repr__ always returns a string for both str and list inputs."""
        layout = PipelineParallelLayerLayout(input_layout, pp_size)
        repr_result = repr(layout)

        # Assert that repr returns a string
        assert isinstance(
            repr_result, str
        ), f"__repr__ must return a string, but got {type(repr_result).__name__}"

        # Assert that the returned string matches the expected value
        if isinstance(input_layout, str):
            # For string input, repr should return the exact same string
            assert repr_result == input_layout, (
                f"For string input, repr should return the original string.\n"
                f"Expected: {input_layout!r}\n"
                f"Got: {repr_result!r}"
            )
        else:
            # For list input, repr should return str(input_layout)
            expected_repr = str(input_layout)
            assert repr_result == expected_repr, (
                f"For list input, repr should return str(input_layout).\n"
                f"Expected: {expected_repr!r}\n"
                f"Got: {repr_result!r}"
            )
